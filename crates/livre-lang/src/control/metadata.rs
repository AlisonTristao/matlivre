//! The properties that describe a model without being its data: its name, its notes, the unit of
//! time, and the delays, names, units and groups of its channels and states.
//!
//! An object keeps those that are not at their defaults in one structure after its data. A model
//! usually has none, and then it has no structure either and costs nothing more. The modules that
//! compute never see them: `class::call` and the few functions that make objects from others pass
//! them on with the functions of this module.

use super::access::has_property;
use super::channels::size;
use super::class::{is_model, is_ss, props};
use super::interconnect::shared_channels;
use crate::class::Object;
use crate::error::{rt, LangError};
use crate::nd::IndexArg;
use crate::value::*;

type R<T> = Result<T, LangError>;

const DEFAULT_UNIT: &str = "seconds";
const DISPLAY_FORMATS: &[&str] = &["roots", "frequency", "time constant"];
const TIME_UNITS: &[&str] = &["nanoseconds", "microseconds", "milliseconds", "seconds", "minutes", "hours", "days", "weeks", "months", "years"];

/// The properties of an object that are not at their defaults, if there are any.
pub(crate) fn of(o: &Object) -> Option<StructArray> {
    match o.props.borrow().get(props(&o.class.name).len()) {
        Some(Value::Struct(s)) => Some(s.clone()),
        _ => None,
    }
}

/// Whether some of the values are models with such properties.
fn any_in(values: &[Value]) -> bool {
    values.iter().any(|v| matches!(v, Value::Object(o) if is_model(o) && o.props.borrow().len() > props(&o.class.name).len()))
}

/// The object with these properties besides its data, instead of those it had.
fn attached(o: &Object, info: StructArray) -> Value {
    let mut values = o.props.borrow().clone();
    values.truncate(props(&o.class.name).len());
    if !info.fields.is_empty() {
        values.push(Value::Struct(info));
    }
    Value::Object(Object { class: o.class.clone(), props: std::rc::Rc::new(std::cell::RefCell::new(values)) })
}

/// A property that is not data.
pub(crate) fn value(o: &Object, name: &str) -> Value {
    let set = of(o).and_then(|s| s.get(name).cloned());
    set.unwrap_or_else(|| default(name, &size(o), order(o)))
}

/// The texts in a property like `InputName`, empty where there is none.
pub(crate) fn names(o: &Object, name: &str) -> Vec<String> {
    match value(o, name) {
        Value::Cell(c) => c.data.iter().map(|t| t.text().unwrap_or_default()).collect(),
        _ => Vec::new(),
    }
}

/// The outputs (`side` 0) or the inputs (1) that have this name, or that are in the group with it.
pub(crate) fn channels_named(o: &Object, side: usize, name: &str) -> Option<Vec<usize>> {
    if let Some(k) = names(o, &format!("{}Name", SIDES[side])).iter().position(|n| n == name) {
        return Some(vec![k]);
    }
    let groups = Side::of(&of(o)?, SIDES[side], size(o)[side]).groups;
    groups.into_iter().find(|(n, _)| n == name).map(|(_, at)| at)
}

/// The unit of time.
pub(crate) fn time_unit(o: &Object) -> String {
    value(o, "TimeUnit").text().unwrap_or_default()
}

/// The number of states of an ss, and 0 for the other classes.
fn order(o: &Object) -> usize {
    o.class.prop_index("A").map_or(0, |at| o.props.borrow()[at].dims()[0])
}

fn default(name: &str, size: &[usize], order: usize) -> Value {
    let (ny, nu) = (size[0], size[1]);
    let zeros = |rows: usize, cols: usize| Value::Num(Matrix::zeros(rows, cols));
    match name {
        "IODelay" => zeros(ny, nu),
        "InputDelay" => zeros(nu, 1),
        "OutputDelay" => zeros(ny, 1),
        "InternalDelay" => zeros(0, 1),
        "InputName" | "InputUnit" => texts(vec![String::new(); nu]),
        "OutputName" | "OutputUnit" => texts(vec![String::new(); ny]),
        "StateName" | "StatePath" | "StateUnit" => texts(vec![String::new(); order]),
        "InputGroup" | "OutputGroup" | "SamplingGrid" => Value::Struct(StructArray::scalar()),
        "Notes" => Value::Str(StrArray { dims: vec![0, 1], data: Vec::new() }),
        "Name" => Value::chars(""),
        "TimeUnit" => Value::chars(DEFAULT_UNIT),
        "DisplayFormat" => Value::chars("roots"),
        "Scaled" => Value::bool(false),
        // E, Offsets and UserData.
        _ => Value::empty(),
    }
}

/// A cell array of text, one below the other.
fn texts(v: Vec<String>) -> Value {
    Value::Cell(CellArray::new(v.len(), 1, v.iter().map(|t| Value::chars(t)).collect()))
}

/// `new`, made from the model `old`, with the properties of that model except those in `pairs`.
pub(crate) fn changed(new: &Object, old: Option<&Object>, pairs: &[(&str, Value)]) -> R<Value> {
    let mut info = old.and_then(of).unwrap_or_default();
    // With other numbers of channels, the names of the old ones have no meaning.
    if let Some(old) = old.filter(|o| size(o) != size(new)) {
        for (which, (before, now)) in SIDES.into_iter().zip(size(old).into_iter().zip(size(new))) {
            if before != now {
                Side::default().store(which, &mut info);
            }
        }
    }
    let (size, order) = (size(new), order(new));
    if old.is_some_and(|o| self::order(o) != order) {
        Side::default().store("State", &mut info);
    }
    for (name, v) in pairs {
        let v = checked(name, v, &size, order)?;
        let no_delay = name.ends_with("Delay") && matches!(&v, Value::Num(m) if m.kind != Kind::Char && !m.is_complex() && m.data.iter().all(|&d| d == 0.0));
        if no_delay || v == default(name, &size, order) {
            info.remove_field(name);
        } else if !can_change(name) {
            return rt(format!("Values of the property '{name}' other than its default are not supported yet."));
        } else {
            info.set(name, v);
        }
    }
    if info.get("DisplayFormat").is_some() && new.get("Variable").is_some_and(|v| v.text().is_ok_and(|v| v.ends_with("^-1"))) {
        return rt("Models in z^-1 or q^-1 can only be displayed in the format 'roots'.");
    }
    Ok(attached(new, info))
}

/// The other properties are listed, with the only value they can have.
fn can_change(name: &str) -> bool {
    matches!(name, "Name" | "Notes" | "UserData" | "TimeUnit" | "DisplayFormat") || ["Output", "Input", "State"].iter().any(|side| name.starts_with(side) && !name.ends_with("Delay"))
}

/// The value of a property of a model with this size and this number of states, as it is stored.
fn checked(name: &str, v: &Value, size: &[usize], order: usize) -> R<Value> {
    let count = if name.starts_with("State") { order } else { size[usize::from(name.starts_with("Input"))] };
    match name {
        "Name" if v.is_text() => Ok(Value::chars(&v.text()?)),
        "Name" => rt("The name of a model must be text."),
        "Notes" if v.is_text() || matches!(v, Value::Str(_)) => Ok(v.clone()),
        "Notes" if matches!(v, Value::Cell(c) if c.data.iter().all(|t| t.is_text())) => Ok(v.clone()),
        "Notes" => rt("The notes of a model must be text or a cell array of text."),
        "TimeUnit" | "DisplayFormat" => {
            let choices = if name == "TimeUnit" { TIME_UNITS } else { DISPLAY_FORMATS };
            match v.is_text().then(|| v.text()).transpose()?.and_then(|t| choices.iter().find(|c| **c == t)) {
                Some(choice) => Ok(Value::chars(choice)),
                None => rt(format!("The property '{name}' must be one of these: {}.", choices.join(", "))),
            }
        }
        "InputName" | "OutputName" | "InputUnit" | "OutputUnit" | "StateName" | "StatePath" | "StateUnit" => one_each(name, v, count),
        "InputGroup" | "OutputGroup" => match v {
            Value::Struct(s) if s.elems.len() == 1 && s.elems[0].iter().all(|k| are_channels(k, count)) => Ok(v.clone()),
            _ => rt(format!("The property '{name}' must be a structure whose fields are vectors of channel numbers from 1 to {count}.")),
        },
        _ => Ok(v.clone()),
    }
}

fn are_channels(v: &Value, count: usize) -> bool {
    matches!(v, Value::Num(m) if m.kind != Kind::Char && m.data.iter().all(|&k| k >= 1.0 && k <= count as f64 && k.fract() == 0.0))
}

/// One text for each of `count` channels or states. A single name `u` for several of them becomes `u(1)`,
/// `u(2)`..., and a single unit is that of all.
fn one_each(property: &str, v: &Value, count: usize) -> R<Value> {
    let given = match v {
        Value::Cell(c) if c.data.iter().all(|t| t.is_text()) => c.data.iter().map(|t| t.text()).collect::<R<Vec<_>>>()?,
        Value::Str(s) => s.data.iter().map(|t| t.clone().unwrap_or_default()).collect(),
        Value::Num(m) if m.is_empty() => vec![String::new(); count],
        v if v.is_text() && count > 1 => {
            let text = v.text()?;
            (1..=count).map(|k| if property.ends_with("Name") { format!("{text}({k})") } else { text.clone() }).collect()
        }
        v if v.is_text() => vec![v.text()?],
        _ => return rt(format!("The property '{property}' must be text or a cell array of text.")),
    };
    if given.len() != count {
        return rt(format!("The property '{property}' needs one text for each of its {count} channels or states."));
    }
    Ok(texts(given))
}

// ---- the channels of one side --------------------------------------------------------------

/// The two sides of a model, in the order of its size.
const SIDES: [&str; 2] = ["Output", "Input"];

/// What the inputs, the outputs or the states are called.
#[derive(Clone, Default)]
struct Side {
    count: usize,
    names: Option<Vec<Value>>,
    units: Option<Vec<Value>>,
    /// Only states have them.
    paths: Option<Vec<Value>>,
    /// The positions of the channels in each group.
    groups: Vec<(String, Vec<usize>)>,
}

impl Side {
    fn of(info: &StructArray, which: &str, count: usize) -> Side {
        let list = |p: &str| match info.get(&format!("{which}{p}")) {
            Some(Value::Cell(c)) => Some(c.data.clone()),
            _ => None,
        };
        let groups = match info.get(&format!("{which}Group")) {
            Some(Value::Struct(s)) => s.fields.iter().zip(&s.elems[0]).filter_map(|(name, v)| match v {
                Value::Num(m) => Some((name.clone(), m.data.iter().map(|&k| k as usize - 1).collect())),
                _ => None,
            }).collect(),
            _ => Vec::new(),
        };
        Side { count, names: list("Name"), units: list("Unit"), paths: list("Path"), groups }
    }

    /// Writes them over those of `info`.
    fn store(self, which: &str, info: &mut StructArray) {
        let mut groups = StructArray::scalar();
        for (name, at) in self.groups {
            groups.set(&name, Value::Num(Matrix::row(at.into_iter().map(|k| k as f64 + 1.0).collect())));
        }
        let list = |v: Option<Vec<Value>>| v.filter(|v| v.iter().any(|t| t.dims() != [0, 0])).map(|v| Value::Cell(CellArray::new(v.len(), 1, v)));
        let groups = (!groups.fields.is_empty()).then_some(Value::Struct(groups));
        for (p, v) in [("Name", list(self.names)), ("Unit", list(self.units)), ("Path", list(self.paths)), ("Group", groups)] {
            let name = format!("{which}{p}");
            match v {
                Some(v) => info.set(&name, v),
                None => { info.remove_field(&name); }
            }
        }
    }

    /// The channels at these positions, with new ones where there is none.
    fn picked(&self, at: &[Option<usize>]) -> Side {
        let list = |v: &Option<Vec<Value>>| v.as_ref().map(|v| at.iter().map(|k| k.map_or_else(|| Value::chars(""), |k| v[k].clone())).collect());
        let groups = self.groups.iter().map(|(name, members)| {
            let now = (0..at.len()).filter(|&i| at[i].is_some_and(|k| members.contains(&k))).collect::<Vec<_>>();
            (name.clone(), now)
        });
        Side { count: at.len(), names: list(&self.names), units: list(&self.units), paths: list(&self.paths), groups: groups.filter(|(_, now)| !now.is_empty()).collect() }
    }

    /// The channels that two models share. Where one of them has no name the other gives it, and
    /// names, units or groups that conflict are left out.
    fn agreed(a: Side, b: Side) -> Side {
        let is_none = |t: &Value| t.dims() == [0, 0];
        let list = |a: Option<Vec<Value>>, b: Option<Vec<Value>>| match (a, b) {
            (Some(a), Some(b)) => {
                let clash = a.iter().zip(&b).any(|(x, y)| !is_none(x) && !is_none(y) && x != y);
                (!clash).then(|| a.into_iter().zip(b).map(|(x, y)| if is_none(&x) { y } else { x }).collect())
            }
            (a, b) => a.or(b),
        };
        let mut groups = a.groups;
        for (name, at) in b.groups {
            match groups.iter().position(|(n, _)| *n == name) {
                None => groups.push((name, at)),
                Some(k) if groups[k].1 != at => { groups.remove(k); }
                Some(_) => {}
            }
        }
        Side { count: a.count, names: list(a.names, b.names), units: list(a.units, b.units), paths: None, groups }
    }

    /// The channels of all the sides, one after the other.
    fn joined(sides: &[Side]) -> Side {
        let mut all = Side { count: sides.iter().map(|s| s.count).sum(), ..Side::default() };
        let list = |of: fn(&Side) -> &Option<Vec<Value>>| {
            sides.iter().any(|s| of(s).is_some()).then(|| sides.iter().flat_map(|s| of(s).clone().unwrap_or_else(|| vec![Value::chars(""); s.count])).collect())
        };
        (all.names, all.units, all.paths) = (list(|s| &s.names), list(|s| &s.units), list(|s| &s.paths));
        let mut before = 0;
        for s in sides {
            for (name, at) in &s.groups {
                let at = at.iter().map(|k| k + before);
                match all.groups.iter_mut().find(|(n, _)| n == name) {
                    Some((_, members)) => members.extend(at),
                    None => all.groups.push((name.clone(), at.collect())),
                }
            }
            before += s.count;
        }
        all
    }
}

/// The outputs and the inputs of a model, or of a matrix, whose channels have no names.
fn sides(v: &Value) -> [Side; 2] {
    let (size, info) = match v {
        Value::Object(o) if is_model(o) => (size(o), of(o).unwrap_or_default()),
        v => (v.dims(), StructArray::scalar()),
    };
    [0, 1].map(|k| Side::of(&info, SIDES[k], size[k]))
}

/// The states of an ss made from these models, whose states follow each other; `None` when their
/// numbers do not add up.
fn states<'a>(models: impl Iterator<Item = &'a Value>, new: &Object) -> Option<Side> {
    let of_model = |v: &Value| match v {
        Value::Object(o) if is_ss(o) => Some(Side::of(&of(o).unwrap_or_default(), "State", order(o))),
        // The realization of a model of another class has states without names.
        Value::Object(_) => None,
        _ => Some(Side::default()),
    };
    let mut all: Vec<Option<Side>> = models.map(of_model).collect();
    let rest = order(new).checked_sub(all.iter().flatten().map(|s| s.count).sum())?;
    if let Some(one) = all.iter_mut().find(|s| s.is_none()) {
        *one = Some(Side { count: rest, ..Side::default() });
    }
    let joined = Side::joined(&all.into_iter().collect::<Option<Vec<_>>>()?);
    (joined.count == order(new)).then_some(joined)
}

// ---- results of operations -----------------------------------------------------------------

/// `new`, the result of converting the model `from`, with the properties of that model that its
/// class has too.
pub(crate) fn kept(from: &Object, new: Value) -> Value {
    with_channels(from, new, |_, _| None)
}

/// `new`, the model `from` in other states.
pub(crate) fn with_new_states(from: &Object, new: Value) -> Value {
    let Value::Object(o) = kept(from, new) else { unreachable!("a model stays an object") };
    let mut info = of(&o).unwrap_or_default();
    Side::default().store("State", &mut info);
    attached(&o, info)
}

/// `new`, the channels of the model `from` at these subscripts.
pub(crate) fn selected(from: &Object, new: Value, at: &[IndexArg; 2]) -> Value {
    with_channels(from, new, |k, _| match &at[k] {
        IndexArg::All => None,
        IndexArg::List { ix, .. } => Some(ix.iter().copied().map(Some).collect()),
    })
}

/// `new`, the model `from` without the channels at these subscripts.
pub(crate) fn without(from: &Object, new: Value, at: &[IndexArg; 2]) -> Value {
    with_channels(from, new, |k, count| match &at[k] {
        IndexArg::All => None,
        IndexArg::List { ix, .. } => Some((0..count).filter(|i| !ix.contains(i)).map(Some).collect()),
    })
}

/// `new`, the model `from` with some channels replaced, and perhaps new ones after the old ones.
pub(crate) fn grown(from: &Object, new: Value) -> Value {
    let Value::Object(o) = &new else { return new };
    let now = size(o);
    with_channels(from, new, |k, count| (now[k] != count).then(|| (0..now[k]).map(|i| (i < count).then_some(i)).collect()))
}

/// `new` with the properties of `from`. For each side and its number of channels, `at` gives the
/// old position of each channel, or `None` when they are the same.
fn with_channels(from: &Object, new: Value, at: impl Fn(usize, usize) -> Option<Vec<Option<usize>>>) -> Value {
    let (Some(mut info), Value::Object(o)) = (of(from), &new) else { return new };
    for name in info.fields.clone() {
        if !has_property(&o.class.name, &name) {
            info.remove_field(&name);
        }
    }
    for (k, count) in size(from).into_iter().enumerate() {
        if let Some(at) = at(k, count) {
            Side::of(&info, SIDES[k], count).picked(&at).store(SIDES[k], &mut info);
        }
    }
    if order(from) != order(o) {
        Side::default().store("State", &mut info);
    }
    attached(o, info)
}

/// `new`, the result of the operation `which` of `interconnect` on these arguments, with the names,
/// units and groups that its inputs and outputs have there. Its name and notes are not taken from them.
pub(crate) fn combined(which: &str, a: &[Value], new: Value) -> R<Value> {
    if !any_in(a) {
        return Ok(new);
    }
    let two = a.get(1).filter(|_| which != "mpower");
    let [y1, u1] = sides(&a[0]);
    let [y2, u2] = two.map(sides).unwrap_or_default();
    let ends = match which {
        "uplus" | "uminus" | "feedback" => [y1, u1],
        "inv" => [u1, y1],
        "mpower" if a[1].scalar()? < 0.0 => [u1, y1],
        "mpower" => [y1, u1],
        "series" => [y2, u1],
        "mtimes" => product([y1, u1], [y2, u2], &a[..2]),
        "mrdivide" => product([y1, u1], [u2, y2], &a[..2]),
        "mldivide" => product([u1, y1], [y2, u2], &a[..2]),
        "parallel" if a.len() > 2 => match shared_channels((y1.count, u1.count), (y2.count, u2.count), &a[2..])? {
            Some([rows1, cols1, rows2, cols2]) => [Side::agreed(y1.picked(&rows1), y2.picked(&rows2)), Side::agreed(u1.picked(&cols1), u2.picked(&cols2))],
            None => return Ok(new),
        },
        // One channel is added to all of the other model, whose names stay.
        "plus" | "minus" | "parallel" => match ((y1.count, u1.count), (y2.count, u2.count)) {
            (one, two) if one == two => [Side::agreed(y1, y2), Side::agreed(u1, u2)],
            ((1, 1), _) => [y2, u2],
            _ => [y1, u1],
        },
        // The names of a transpose are left out.
        _ => <[Side; 2]>::default(),
    };
    let models = &a[..if two.is_some() { a.len().min(2) } else { 1 }];
    let Value::Object(o) = &new else { return Ok(new) };
    // series(G1,G2) is G2*G1. A transpose has other states.
    let states = match which {
        _ if !is_ss(o) => None,
        "transpose" | "ctranspose" => None,
        "series" => states(models.iter().rev(), o),
        _ => states(models.iter(), o),
    };
    finished(models, new, ends, states)
}

/// The outputs of the first factor and the inputs of the second one. A number, or one channel next
/// to several, scales the other factor and leaves its names.
fn product([y1, u1]: [Side; 2], [y2, u2]: [Side; 2], factors: &[Value]) -> [Side; 2] {
    let is_one = |y: &Side, u: &Side| (y.count, u.count) == (1, 1);
    let is_number = |v: &Value| matches!(v, Value::Num(m) if m.is_scalar());
    let (one1, one2) = (is_one(&y1, &u1), is_one(&y2, &u2));
    if is_number(&factors[0]) || (one1 && !one2) {
        [y2, u2]
    } else if is_number(&factors[1]) || (one2 && !one1) {
        [y1, u1]
    } else {
        [y1, u2]
    }
}

/// `new`, these models put together, sharing their outputs or their inputs unless they are joined.
pub(crate) fn together(models: &[Value], new: Value, joined: [bool; 2]) -> R<Value> {
    if !any_in(models) {
        return Ok(new);
    }
    let all: Vec<_> = models.iter().map(sides).filter(|[y, u]| (y.count, u.count) != (0, 0)).collect();
    let ends = [0, 1].map(|k| {
        let mut sides = all.iter().map(|s| s[k].clone());
        if joined[k] { Side::joined(&sides.collect::<Vec<_>>()) } else { sides.next().map_or_else(Side::default, |first| sides.fold(first, Side::agreed)) }
    });
    let states = match &new {
        Value::Object(o) if is_ss(o) => states(models.iter(), o),
        _ => None,
    };
    finished(models, new, ends, states)
}

/// `new` with these outputs, inputs and states, and the unit of time of the models it was made from.
fn finished(models: &[Value], new: Value, ends: [Side; 2], states: Option<Side>) -> R<Value> {
    let mut units = models.iter().filter_map(|v| if let Value::Object(o) = v { is_model(o).then(|| time_unit(o)) } else { None });
    let unit = units.next().unwrap_or_default();
    if units.any(|u| u != unit) {
        return rt("The models must have the same unit of time (TimeUnit).");
    }
    let Value::Object(o) = &new else { return Ok(new) };
    let mut info = StructArray::scalar();
    for ((which, count), side) in SIDES.into_iter().zip(size(o)).zip(ends) {
        if side.count == count {
            side.store(which, &mut info);
        }
    }
    if let Some(states) = states {
        states.store("State", &mut info);
    }
    if unit != DEFAULT_UNIT {
        info.set("TimeUnit", Value::chars(&unit));
    }
    Ok(attached(o, info))
}
