//! Channels of a model with several inputs or outputs: reading them (`G(1,2)`), changing them
//! (`G(1,2) = H`, `G(:,2) = []`) and putting models together (`[G1 G2]`, `[G1; G2]`, `append` and
//! `blkdiag`).
//!
//! Reading and removing work on the properties of the object, and no root or polynomial is
//! computed. All the models put together are joined at once, instead of two at a time.

use super::class::{is_model, is_ss, is_zpk, model_from, model_value, props, ss_value, to_value, zpk_value};
use super::construct::gain;
use super::convert::{ss_of, tf_of, zpk_of};
use super::interconnect::{self, domain};
use super::model::{Model, Ss, Tf, Variable, Zpk, ONE, ZERO};
use super::ss_interconnect::{self, blocks};
use super::zpk_interconnect;
use crate::class::Object;
use crate::error::{rt, rt_id, LangError};
use crate::indexing;
use crate::nd::{self, IndexArg};
use crate::value::*;
use std::cell::RefCell;
use std::rc::Rc;

/// The methods implemented here.
pub(crate) const METHODS: &[&str] = &["append", "blkdiag"];

type R<T> = Result<T, LangError>;

/// `append(G1,G2,...)` and `blkdiag(G1,G2,...)`: each model with its own inputs and outputs.
pub(crate) fn method(a: &[Value]) -> R<Vec<Value>> {
    Ok(vec![together(a, Layout::Diagonal)?])
}

// ---- reading -------------------------------------------------------------------------------

/// The numbers of outputs and inputs, for `end` in a subscript.
pub fn size(o: &Object) -> Vec<usize> {
    // Each of these properties has one entry per channel.
    let table = match o.class.name.as_str() {
        "zpk" => "K",
        "ss" => "D",
        _ => "Numerator",
    };
    // `Object::get` would copy the whole table.
    o.class.prop_index(table).map_or(vec![0, 0], |at| o.props.borrow()[at].dims())
}

/// Whether a subscript is 1, or a colon.
fn is_first(k: &IndexArg) -> bool {
    matches!(k, IndexArg::All) || matches!(k, IndexArg::List { ix, .. } if ix == &[0])
}

/// The outputs and the inputs that the subscripts of a model stand for.
fn subscripts(o: &Object, idx: &[IndexArg]) -> R<[IndexArg; 2]> {
    match idx {
        [k] if size(o).iter().all(|&n| n <= 1) => Ok([k.clone(), IndexArg::scalar(0)]),
        [_] => rt("A model with several channels needs two subscripts, the outputs and the inputs."),
        [i, j, rest @ ..] if rest.iter().all(is_first) => Ok([i.clone(), j.clone()]),
        _ => rt("Arrays of models are not supported yet."),
    }
}

/// The object with each property that depends on the channels changed by `f(value, subscripts)`.
fn each_table(o: &Object, [outputs, inputs]: &[IndexArg; 2], f: impl Fn(&Value, &[IndexArg]) -> R<Value>) -> R<Value> {
    let values = o.props.borrow();
    let changed = props(&o.class.name).iter().zip(values.iter()).map(|(name, v)| match *name {
        "Numerator" | "Denominator" | "Z" | "P" | "K" | "D" => f(v, &[outputs.clone(), inputs.clone()]),
        "B" => f(v, &[IndexArg::All, inputs.clone()]),
        "C" => f(v, &[outputs.clone(), IndexArg::All]),
        _ => Ok(v.clone()),
    });
    Ok(Value::Object(Object { class: o.class.clone(), props: Rc::new(RefCell::new(changed.collect::<R<_>>()?)) }))
}

/// `G(outputs,inputs)`. An ss keeps all its states.
pub fn index(o: &Object, idx: &[IndexArg]) -> R<Value> {
    if idx.is_empty() {
        return Ok(Value::Object(o.clone()));
    }
    each_table(o, &subscripts(o, idx)?, indexing::index)
}

// ---- changing ------------------------------------------------------------------------------

/// Whether `base(...) = rhs` changes the channels of a model, or starts one from nothing.
pub fn assigns_channels(base: Option<&Value>, rhs: &Value) -> bool {
    let is_model = |v: &Value| matches!(v, Value::Object(o) if is_model(o));
    match base {
        None => is_model(rhs),
        // An error, also for `[]`: a numeric array does not become a model.
        Some(Value::Num(_)) => is_model(rhs),
        Some(v) => is_model(v),
    }
}

/// `G(outputs,inputs) = rhs`, when `assigns_channels` holds. The model keeps its class, and grows
/// with channels of zeros. `[]` removes whole outputs or whole inputs.
pub fn assign(base: Option<Value>, idx: &[IndexArg], rhs: &Value) -> R<Value> {
    let base = match (base, rhs) {
        (Some(Value::Object(o)), _) => o,
        (Some(v), _) => return rt(format!("Unable to perform assignment because value of type '{}' is not convertible to '{}'.", rhs.class_name(), v.class_name())),
        (None, Value::Object(o)) => match index(o, &[no_channel(), no_channel()])? {
            Value::Object(o) => o,
            _ => unreachable!("a part of a model is a model"),
        },
        _ => return rt("Only a model or a numeric matrix can be assigned to the channels of a model."),
    };
    let to = subscripts(&base, idx)?;
    if indexing::is_delete_rhs(rhs) {
        return removed(&base, &to);
    }
    if idx.len() == 1 && !is_first(&to[0]) {
        return rt("Arrays of models are not supported yet.");
    }
    let new = match rhs {
        Value::Object(o) if is_model(o) => model_from(o)?,
        Value::Num(k) if k.kind != Kind::Char => Model::Tf(gain(k)?),
        _ => return rt("Only a model or a numeric matrix can be assigned to the channels of a model."),
    };
    Ok(model_value(&match model_from(&base)? {
        Model::Tf(m) => Model::Tf(tf_assigned(m, &to, tf_of(new)?)?),
        Model::Zpk(m) => Model::Zpk(zpk_assigned(m, &to, zpk_of(new)?)?),
        // One channel is replaced as a whole, states included.
        Model::Ss(m) if to.iter().all(is_first) && size(&base).iter().all(|&n| n <= 1) && new.size() == (1, 1) => {
            let mut new = ss_of(new)?;
            new.ts = ss_domain([&m, &new].into_iter())?;
            Model::Ss(new)
        }
        Model::Ss(_) => return rt("Changing the channels of an ss model is not supported yet. Use a tf or a zpk, or put the channels together with brackets."),
    }))
}

/// The subscript `[]`.
fn no_channel() -> IndexArg {
    IndexArg::List { ix: Vec::new(), dims: vec![0, 0], from_mask: false }
}

fn removed(o: &Object, from: &[IndexArg; 2]) -> R<Value> {
    let [outputs, inputs] = from;
    if !matches!(outputs, IndexArg::All) && !matches!(inputs, IndexArg::All) {
        return rt("Only whole outputs, G(i,:) = [], or whole inputs, G(:,j) = [], can be removed from a model.");
    }
    if matches!((outputs, inputs), (IndexArg::All, IndexArg::All)) {
        return index(o, &[no_channel(), IndexArg::All]);
    }
    // The table that does not depend on what is removed has a colon in both places.
    let is_whole = |idx: &[IndexArg]| idx.iter().all(|k| matches!(k, IndexArg::All));
    each_table(o, from, |v, idx| if is_whole(idx) { Ok(v.clone()) } else { indexing::assign(Some(v.clone()), idx, Value::empty()) })
}

/// Writes the entries of one table over those of another one, which may grow.
fn place<T: Clone>(table: &mut Vec<T>, (ny, nu): (usize, usize), to: &[IndexArg; 2], new: Vec<T>, (y, u): (usize, usize), fill: T) -> R<(usize, usize)> {
    let mut dims = vec![ny, nu];
    nd::assign(&mut dims, table, to, &[y, u], new, fill)?;
    Ok((dims[0], dims[1]))
}

fn tf_assigned(mut m: Tf, to: &[IndexArg; 2], new: Tf) -> R<Tf> {
    let (size, from) = ((m.ny, m.nu), (new.ny, new.nu));
    (m.variable, m.ts) = domain(m.setting(), new.setting())?;
    place(&mut m.num, size, to, new.num, from, vec![ZERO])?;
    (m.ny, m.nu) = place(&mut m.den, size, to, new.den, from, vec![ONE])?;
    Ok(m)
}

fn zpk_assigned(mut m: Zpk, to: &[IndexArg; 2], new: Zpk) -> R<Zpk> {
    let (size, from) = ((m.ny, m.nu), (new.ny, new.nu));
    (m.variable, m.ts) = domain(m.setting(), new.setting())?;
    place(&mut m.z, size, to, new.z, from, Vec::new())?;
    place(&mut m.p, size, to, new.p, from, Vec::new())?;
    (m.ny, m.nu) = place(&mut m.k, size, to, new.k, from, ZERO)?;
    Ok(m)
}

// ---- putting models together ----------------------------------------------------------------

/// Where each model goes.
#[derive(Clone, Copy, PartialEq)]
enum Layout {
    /// One above the other, with the same inputs.
    Column,
    /// Side by side, with the same outputs.
    Row,
    /// With inputs and outputs of its own.
    Diagonal,
}

/// Whether a concatenation of these values gives a model.
pub fn any_model(items: &[Value]) -> bool {
    items.iter().any(|v| matches!(v, Value::Object(o) if is_model(o)))
}

/// `[G1 G2 ...]` (`dim` 1) or `[G1; G2; ...]` (`dim` 0).
pub fn concat(items: &[Value], dim: usize) -> R<Value> {
    if items.iter().any(|v| matches!(v, Value::Cell(_))) {
        return rt_id("Control:general:InvalidOperand", "Invalid operand. Variables of type \"cell\" cannot be combined with other models.");
    }
    match dim {
        0 => together(items, Layout::Column),
        1 => together(items, Layout::Row),
        _ => rt("Arrays of models are not supported yet."),
    }
}

/// One model with all these. A numeric matrix is a static gain. The result is an ss if one of the
/// models is, and otherwise a zpk if one of them is.
fn together(items: &[Value], layout: Layout) -> R<Value> {
    let any = |is: fn(&Object) -> bool| items.iter().any(|v| matches!(v, Value::Object(o) if is(o)));
    if any(is_ss) {
        return Ok(ss_value(&ss_joined(&operands(items, ss_interconnect::operand)?, layout)?));
    }
    if any(is_zpk) {
        return Ok(zpk_value(&zpk_joined(operands(items, zpk_interconnect::operand)?, layout)?));
    }
    Ok(to_value(&tf_joined(operands(items, interconnect::operand)?, layout)?))
}

fn operands<T>(items: &[Value], operand: fn(&Value) -> R<T>) -> R<Vec<T>> {
    items.iter().map(operand).collect()
}

/// The size of the models together. Like `[]`, a model without inputs and outputs fits anywhere.
fn joined_size(sizes: &[(usize, usize)], layout: Layout) -> R<(usize, usize)> {
    let sizes: Vec<_> = sizes.iter().copied().filter(|s| *s != (0, 0)).collect();
    let (ny, nu) = sizes.first().copied().unwrap_or((0, 0));
    if layout == Layout::Column && sizes.iter().any(|s| s.1 != nu) {
        return rt("Models one above the other must have the same number of inputs.");
    }
    if layout == Layout::Row && sizes.iter().any(|s| s.0 != ny) {
        return rt("Models side by side must have the same number of outputs.");
    }
    let (all_ny, all_nu) = sizes.iter().fold((0, 0), |(y, u), s| (y + s.0, u + s.1));
    Ok((if layout == Layout::Row { ny } else { all_ny }, if layout == Layout::Column { nu } else { all_nu }))
}

/// The variable and the sample time of the models together, from those of each one and whether it
/// is static.
fn joined_domain(mut settings: impl Iterator<Item = (Variable, f64, bool)>) -> R<(Variable, f64)> {
    let first = settings.next().unwrap_or((Variable::S, 0.0, true));
    let (variable, ts, _) = settings.try_fold(first, |all, one| domain(all, one).map(|(v, ts)| (v, ts, all.2 && one.2)))?;
    Ok((variable, ts))
}

/// One table, by columns, from those of the models, given with their sizes. `(ny, nu)` is the size
/// of the result, and `fill` the entry outside the models of a diagonal.
fn joined<T: Clone>(tables: Vec<Vec<T>>, sizes: &[(usize, usize)], (ny, nu): (usize, usize), layout: Layout, fill: T) -> Vec<T> {
    if layout == Layout::Row {
        return tables.into_iter().flatten().collect();
    }
    let mut out = Vec::with_capacity(ny * nu);
    let mut tables: Vec<_> = tables.into_iter().map(Vec::into_iter).collect();
    if layout == Layout::Column {
        for _ in 0..nu {
            for (t, size) in tables.iter_mut().zip(sizes) {
                out.extend(t.by_ref().take(size.0));
            }
        }
        return out;
    }
    let mut above = 0;
    for (t, size) in tables.iter_mut().zip(sizes) {
        for _ in 0..size.1 {
            out.extend(std::iter::repeat(&fill).take(above).cloned());
            out.extend(t.by_ref().take(size.0));
            out.extend(std::iter::repeat(&fill).take(ny - above - size.0).cloned());
        }
        above += size.0;
    }
    out
}

fn tf_joined(models: Vec<Tf>, layout: Layout) -> R<Tf> {
    let sizes: Vec<_> = models.iter().map(|m| (m.ny, m.nu)).collect();
    let (ny, nu) = joined_size(&sizes, layout)?;
    let (variable, ts) = joined_domain(models.iter().map(|m| m.setting()))?;
    let (num, den) = models.into_iter().map(|m| (m.num, m.den)).unzip();
    Ok(Tf { ny, nu, num: joined(num, &sizes, (ny, nu), layout, vec![ZERO]), den: joined(den, &sizes, (ny, nu), layout, vec![ONE]), variable, ts })
}

fn zpk_joined(mut models: Vec<Zpk>, layout: Layout) -> R<Zpk> {
    let sizes: Vec<_> = models.iter().map(|m| (m.ny, m.nu)).collect();
    let (ny, nu) = joined_size(&sizes, layout)?;
    let (variable, ts) = joined_domain(models.iter().map(|m| m.setting()))?;
    let k = joined(models.iter_mut().map(|m| std::mem::take(&mut m.k)).collect(), &sizes, (ny, nu), layout, ZERO);
    let (z, p) = models.into_iter().map(|m| (m.z, m.p)).unzip();
    Ok(Zpk { ny, nu, z: joined(z, &sizes, (ny, nu), layout, Vec::new()), p: joined(p, &sizes, (ny, nu), layout, Vec::new()), k, variable, ts })
}

/// The sample time of state-space models together.
fn ss_domain<'a>(models: impl Iterator<Item = &'a Ss>) -> R<f64> {
    Ok(joined_domain(models.map(|m| (Variable::default_for(m.ts), m.ts, m.order() == 0)))?.1)
}

/// The states of the models follow each other.
fn ss_joined(models: &[Ss], layout: Layout) -> R<Ss> {
    let sizes: Vec<_> = models.iter().map(|m| (m.d.rows(), m.d.cols())).collect();
    let (ny, nu) = joined_size(&sizes, layout)?;
    let ts = ss_domain(models.iter())?;
    let (mut a, mut b, mut c, mut d) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    // The first state, output and input of each model.
    let (mut n, mut row, mut col) = (0, 0, 0);
    for m in models {
        a.push((n, n, &m.a));
        b.push((n, col, &m.b));
        c.push((row, n, &m.c));
        d.push((row, col, &m.d));
        n += m.order();
        if layout != Layout::Row {
            row += m.d.rows();
        }
        if layout != Layout::Column {
            col += m.d.cols();
        }
    }
    Ok(Ss { a: blocks(n, n, &a), b: blocks(n, nu, &b), c: blocks(ny, n, &c), d: blocks(ny, nu, &d), ts })
}
