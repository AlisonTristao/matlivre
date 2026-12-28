//! The properties that describe a model without being its data: its name, its notes, the unit of
//! time, and the delays, names, units and groups of its channels.
//!
//! An object keeps those that are not at their defaults in one structure after its data. A model
//! usually has none, and then it has no structure either and costs nothing more. The modules that
//! compute never see them: `class::call` and the few functions that make objects from others pass
//! them on with the functions of this module.

use super::access::has_property;
use super::channels::size;
use super::class::{is_model, props};
use crate::class::Object;
use crate::error::{rt, LangError};
use crate::value::*;

type R<T> = Result<T, LangError>;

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
        "TimeUnit" => Value::chars("seconds"),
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
    let (size, order) = (size(new), order(new));
    for (name, v) in pairs {
        let v = checked(name, v)?;
        let no_delay = name.ends_with("Delay") && matches!(&v, Value::Num(m) if m.kind != Kind::Char && !m.is_complex() && m.data.iter().all(|&d| d == 0.0));
        if no_delay || v == default(name, &size, order) {
            info.remove_field(name);
        } else if !can_change(name) {
            return rt(format!("Values of the property '{name}' other than its default are not supported yet."));
        } else {
            info.set(name, v);
        }
    }
    Ok(attached(new, info))
}

/// The other properties are listed, with the only value they can have.
fn can_change(name: &str) -> bool {
    matches!(name, "Name" | "Notes" | "UserData" | "TimeUnit")
}

/// The value of a property, as it is stored.
fn checked(name: &str, v: &Value) -> R<Value> {
    match name {
        "Name" if v.is_text() => Ok(Value::chars(&v.text()?)),
        "Name" => rt("The name of a model must be text."),
        "Notes" if v.is_text() || matches!(v, Value::Str(_)) => Ok(v.clone()),
        "Notes" if matches!(v, Value::Cell(c) if c.data.iter().all(|t| t.is_text())) => Ok(v.clone()),
        "Notes" => rt("The notes of a model must be text or a cell array of text."),
        "TimeUnit" => match v.is_text().then(|| v.text()).transpose()?.and_then(|t| TIME_UNITS.iter().find(|u| **u == t)) {
            Some(unit) => Ok(Value::chars(unit)),
            None => rt(format!("The unit of time must be one of these: {}.", TIME_UNITS.join(", "))),
        },
        _ => Ok(v.clone()),
    }
}

// ---- results of operations -----------------------------------------------------------------

/// `new`, the result of converting or cutting down the model `from`, with the properties of that
/// model that its class has too.
pub(crate) fn kept(from: &Object, new: Value) -> Value {
    match (of(from), &new) {
        (Some(mut info), Value::Object(o)) if is_model(o) => {
            for name in info.fields.clone() {
                if !has_property(&o.class.name, &name) {
                    info.remove_field(&name);
                }
            }
            attached(o, info)
        }
        _ => new,
    }
}

/// `new`, the result of combining several models, with their unit of time. Nothing else is taken
/// from them: a result has no name or notes of its own.
pub(crate) fn combined(models: &[Value], new: Value) -> R<Value> {
    if !any_in(models) {
        return Ok(new);
    }
    let mut units = models.iter().filter_map(|v| if let Value::Object(o) = v { is_model(o).then(|| time_unit(o)) } else { None });
    let unit = units.next().unwrap_or_default();
    if units.any(|u| u != unit) {
        return rt("The models must have the same unit of time (TimeUnit).");
    }
    match &new {
        Value::Object(o) => changed(o, None, &[("TimeUnit", Value::chars(&unit))]),
        _ => Ok(new),
    }
}
