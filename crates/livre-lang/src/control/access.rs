//! The methods that read and change a model: `get`, `set`, `size`, `order` and the questions
//! `isct`, `isdt`, `isempty`, `isproper`, `issiso`, `isstatic`, `isreal` and `isfinite`.
//!
//! They are methods of the class, not builtins, so the functions of the same name for other types
//! are left alone. `class::call` runs them.

use super::class::{cell_of, gains, is_model, model_from, model_value, props, roots_cell};
use super::construct::{check_roots, check_variable, from_coefficients, from_matrices, from_roots, sample_time, variable_named};
use super::model::{Model, Variable};
use crate::ast::Expr;
use crate::class::Object;
use crate::display::{summary, NumFormat};
use crate::error::{rt, rt_id, LangError};
use crate::interp::{Interpreter, OutputKind};
use crate::value::*;

type R<T> = Result<T, LangError>;

/// The methods implemented here.
pub(crate) const METHODS: &[&str] = &["get", "set", "size", "ndims", "order", "isct", "isdt", "isempty", "isproper", "issiso", "isstatic", "isreal", "isfinite"];

/// The properties of the data of a tf, of a zpk and of an ss.
const TF_DATA: &[&str] = &["Numerator", "Denominator"];
const ZPK_DATA: &[&str] = &["Z", "P", "K", "DisplayFormat"];
const SS_DATA: &[&str] = &["A", "B", "C", "D", "E", "Scaled", "StateName", "StatePath", "StateUnit", "InternalDelay"];
/// The other properties MATLAB gives a model, except that an ss has neither of the first two. All of them are listed, supported or not, so that an
/// abbreviation is ambiguous here when it is there.
const SHARED_PROPS: &[&str] = &[
    "Variable", "IODelay", "InputDelay", "OutputDelay", "InputName", "InputUnit", "InputGroup", "OutputName", "OutputUnit",
    "OutputGroup", "Notes", "UserData", "Name", "Ts", "TimeUnit", "SamplingGrid",
];

/// The full name of a property of a model, given in any case or abbreviated (`num`, `den`), if the
/// class has it.
fn find_property(class: &str, name: &str) -> R<Option<&'static str>> {
    let (data, shared) = match class {
        "zpk" => (ZPK_DATA, SHARED_PROPS),
        "ss" => (SS_DATA, &SHARED_PROPS[2..]),
        _ => (TF_DATA, SHARED_PROPS),
    };
    let all = || data.iter().chain(shared);
    let lower = name.to_ascii_lowercase();
    let full = match all().find(|p| p.to_ascii_lowercase() == lower) {
        Some(p) => p,
        None => {
            let mut found = all().filter(|p| !lower.is_empty() && p.to_ascii_lowercase().starts_with(&lower));
            match (found.next(), found.next()) {
                (Some(p), None) => p,
                (Some(_), Some(_)) => return rt_id("MATLAB:class:AmbiguousProperty", format!("Ambiguous {class} property: '{name}'.")),
                _ => return Ok(None),
            }
        }
    };
    if props(class).contains(full) { Ok(Some(full)) } else { rt(format!("The property '{full}' of {class} is not supported yet.")) }
}

/// The property that `G.name` reads.
pub fn property(class: &str, name: &str) -> R<&'static str> {
    match find_property(class, name)? {
        Some(full) => Ok(full),
        None => rt_id("MATLAB:noSuchMethodOrField", format!("Unrecognized method, property, or field '{name}' for class '{class}'.")),
    }
}

/// The property that `G.name = value` changes.
pub fn assigned_property(class: &str, name: &str) -> R<&'static str> {
    match find_property(class, name)? {
        Some(full) => Ok(full),
        None => rt_id("MATLAB:noPublicFieldForClass", format!("Unrecognized property '{name}' for class '{class}'.")),
    }
}

/// The names and values in `'Name',value,...`, the arguments of `set` and the options of `tf`, `zpk`
/// and `ss`.
pub(crate) fn named_values<'a>(class: &str, a: &'a [Value]) -> R<Vec<(&'static str, &'a Value)>> {
    if a.len() % 2 != 0 || a.iter().step_by(2).any(|name| !name.is_text()) {
        return rt_id("Control:general:OptionHelper1", "Invalid syntax. Use name/value pairs to specify options and property values.");
    }
    a.chunks(2).map(|p| {
        let name = p[0].text()?;
        match find_property(class, &name)? {
            Some(full) => Ok((full, &p[1])),
            None => rt_id("Control:utility:pnmatch4", format!("No property of the class \"{class}\" matches the identifier \"{name}\". Use PROPERTIES to get the list of properties for this class.")),
        }
    }).collect()
}

/// `G.name = value`, for a full property name.
pub fn assign_property(o: &Object, name: &str, value: Value) -> R<Value> {
    Ok(model_value(&changed(&model_from(o)?, &[(name, value)])?))
}

/// Whether `set(G,...)` is about to change the variable `G`, whose name it then needs.
pub fn set_names_variable(it: &Interpreter, name: &str, args: &[Expr]) -> bool {
    name == "set" && matches!(args.first(), Some(Expr::Ident(v)) if matches!(it.get_var(v), Some(Value::Object(o)) if is_model(o)))
}

pub(crate) fn method(it: &mut Interpreter, which: &str, m: &Model, rest: &[Value], nargout: usize) -> R<Vec<Value>> {
    match which {
        "get" => return get(it, m, rest, nargout),
        "set" => return set(it, m, rest, nargout),
        "size" => return size(it, m, rest, nargout),
        _ => {}
    }
    // 'elem' asks about each model of an array, and a single model is an array of one.
    let elem = matches!(which, "isproper" | "isstatic" | "isreal" | "isfinite") && matches!(rest, [v] if v.is_text() && v.text()? == "elem");
    if !rest.is_empty() && !elem {
        return rt_id("MATLAB:TooManyInputs", "Too many input arguments.");
    }
    let (ny, nu) = m.size();
    let answer = match which {
        "ndims" => return Ok(vec![Value::num(2.0)]),
        "order" => return Ok(vec![Value::num(m.order() as f64)]),
        // A gain without a sample time counts as both.
        "isct" => m.ts() == 0.0,
        "isdt" => m.ts() != 0.0 || m.is_static(),
        "isempty" => ny * nu == 0,
        "isproper" => return Ok(vec![Value::bool(m.is_proper()), model_value(m)]),
        "issiso" => (ny, nu) == (1, 1),
        "isstatic" => m.is_static(),
        "isreal" => m.is_real(),
        "isfinite" => m.is_finite(),
        _ => return rt(format!("Unrecognized method '{which}' for a model.")),
    };
    Ok(vec![Value::bool(answer)])
}

/// `size(G)` shows a sentence; with outputs it gives the numbers of outputs and inputs.
fn size(it: &mut Interpreter, m: &Model, rest: &[Value], nargout: usize) -> R<Vec<Value>> {
    let (ny, nu) = m.size();
    let dim = |k: usize| [ny, nu].get(k).copied().unwrap_or(1) as f64;
    match (rest, nargout) {
        ([], 0) => {
            let kind = match m {
                Model::Tf(_) => "Transfer function",
                Model::Zpk(_) => "Zero/pole/gain model",
                Model::Ss(m) => {
                    it.emit(OutputKind::Text(format!("State-space model with {ny} outputs, {nu} inputs, and {} states.\n", m.order())));
                    return Ok(Vec::new());
                }
            };
            it.emit(OutputKind::Text(format!("{kind} with {ny} outputs and {nu} inputs.\n")));
            Ok(Vec::new())
        }
        ([], 1) => Ok(vec![Value::Num(Matrix::row(vec![dim(0), dim(1)]))]),
        ([], n) => Ok((0..n).map(|k| Value::num(dim(k))).collect()),
        ([Value::Num(ks)], _) if ks.kind != Kind::Char && ks.data.iter().all(|&k| k >= 1.0 && k.fract() == 0.0) => {
            Ok(vec![Value::Num(Matrix::row(ks.data.iter().map(|&k| dim(k as usize - 1)).collect()))])
        }
        ([_], _) => rt_id("Control:ltiobject:size2", "The second input argument of the \"size\" command must be a positive integer."),
        _ => rt("Too many input arguments."),
    }
}

/// `get(G)` lists the properties, `s = get(G)` gives them as a structure and `get(G,name)` one of
/// them.
fn get(it: &mut Interpreter, m: &Model, rest: &[Value], nargout: usize) -> R<Vec<Value>> {
    let Value::Object(o) = model_value(m) else { unreachable!("a model is an object") };
    let values: Vec<(&str, Value)> = props(&o.class.name).iter().map(|p| (*p, o.get(p).unwrap_or_else(Value::empty))).collect();
    match rest {
        [] if nargout == 0 => {
            let lines: String = values.iter().map(|(n, v)| format!("{n:>16}: {}\n", listed(v, it.format, false))).collect();
            it.emit(OutputKind::Text(lines + "\n"));
            Ok(Vec::new())
        }
        [] => {
            let mut s = StructArray::scalar();
            for (n, v) in values {
                s.set(n, v);
            }
            Ok(vec![Value::Struct(s)])
        }
        [name] if name.is_text() => {
            let name = property(&o.class.name, &name.text()?)?;
            Ok(values.into_iter().filter(|(n, _)| *n == name).map(|(_, v)| v).collect())
        }
        [_] => rt("The name of a property must be text."),
        _ => rt("Too many input arguments."),
    }
}

/// The value of a property in the list `get(G)` shows.
fn listed(v: &Value, f: NumFormat, in_cell: bool) -> String {
    let text = match v {
        Value::Cell(c) if c.data.len() == 1 => return format!("{{{}}}", listed(&c.data[0], f, true)),
        Value::Cell(_) => format!("{{{}}}", summary(v, f)),
        Value::Num(m) if in_cell && m.is_scalar() => format!("[{}]", summary(v, f)),
        Value::Num(m) if m.numel() > 1 && m.kind != Kind::Char && !summary(v, f).starts_with('[') => format!("[{}]", summary(v, f)),
        _ => summary(v, f),
    };
    text.replace('\u{d7}', "x").replace("complex ", "")
}

/// `H = set(G,name,value,...)` gives the changed model; without an output, the variable itself is
/// changed.
fn set(it: &mut Interpreter, m: &Model, rest: &[Value], nargout: usize) -> R<Vec<Value>> {
    let variable = std::mem::take(&mut it.arg_names).into_iter().next().flatten();
    if rest.is_empty() {
        return rt("The properties to set and their values must be given.");
    }
    let class = match m {
        Model::Tf(_) => "tf",
        Model::Zpk(_) => "zpk",
        Model::Ss(_) => "ss",
    };
    let pairs: Vec<_> = named_values(class, rest)?.into_iter().map(|(name, v)| (name, v.clone())).collect();
    let new = model_value(&changed(m, &pairs)?);
    if nargout > 0 {
        return Ok(vec![new]);
    }
    let Some(variable) = variable else {
        return rt("The first argument of set must be a variable when there is no output.");
    };
    // The caller of the class method that forwarded the call here.
    it.in_workspace("caller", |it| {
        it.set_var(&variable, new);
        Ok(())
    })?;
    Ok(Vec::new())
}

/// The model with some properties replaced. They are taken together, because the sample time and
/// the variable decide how the coefficients of a tf are read.
fn changed(m: &Model, pairs: &[(&str, Value)]) -> R<Model> {
    let given = |p: &str| pairs.iter().rev().find(|(n, _)| *n == p).map(|(_, v)| v);
    let ts = given("Ts").map_or(Ok(m.ts()), sample_time)?;
    let new = |p: &str, old: &dyn Fn() -> Value| given(p).cloned().unwrap_or_else(old);
    let own = match m {
        Model::Tf(m) => m.variable,
        Model::Zpk(m) => m.variable,
        Model::Ss(m) => {
            let of = |p: &str, m: &Matrix| new(p, &|| Value::Num(m.clone()));
            let e = new("E", &|| m.e.clone().map_or_else(Value::empty, Value::Num));
            return Ok(Model::Ss(from_matrices(&of("A", &m.a), &of("B", &m.b), &of("C", &m.c), &of("D", &m.d), ts)?.with_e(&e)?));
        }
    };
    let variable = match given("Variable") {
        Some(v) => variable_named(v)?,
        None if own.is_continuous() == (ts == 0.0) => own,
        None => Variable::default_for(ts),
    };
    check_variable(variable, ts)?;
    Ok(match m {
        Model::Tf(m) => {
            let (num, den) = (new("Numerator", &|| cell_of(m, &m.num)), new("Denominator", &|| cell_of(m, &m.den)));
            Model::Tf(from_coefficients(&num, &den, variable, ts)?)
        }
        Model::Zpk(m) => {
            for v in ["Z", "P"].into_iter().filter_map(given) {
                check_roots(v)?;
            }
            let (z, p, k) = (new("Z", &|| roots_cell(m, &m.z)), new("P", &|| roots_cell(m, &m.p)), new("K", &|| gains(m)));
            Model::Zpk(from_roots(&z, &p, &k, variable, ts)?)
        }
        Model::Ss(_) => unreachable!("changed above"),
    })
}
