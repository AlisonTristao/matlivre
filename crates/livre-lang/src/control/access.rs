//! The methods that read and change a `tf`: `get`, `set`, `size`, `order` and the questions
//! `isct`, `isdt`, `isempty`, `isproper`, `issiso`, `isstatic`, `isreal` and `isfinite`.
//!
//! They are methods of the class, not builtins, so the functions of the same name for other types
//! are left alone. `class::call` runs them.

use super::class::{cell_of, from_object, is_tf, to_value};
use super::construct::{check_variable, from_coefficients, sample_time, variable_named};
use super::model::{Tf, Variable};
use crate::ast::Expr;
use crate::class::Object;
use crate::display::{summary, NumFormat};
use crate::error::{rt, LangError};
use crate::interp::{Interpreter, OutputKind};
use crate::value::*;

/// The methods implemented here.
pub(super) const METHODS: &[&str] = &["get", "set", "size", "ndims", "order", "isct", "isdt", "isempty", "isproper", "issiso", "isstatic", "isreal", "isfinite"];

/// Every property MATLAB gives a tf, so that an abbreviation is ambiguous here when it is there.
const ALL_PROPS: &[&str] = &[
    "Numerator", "Denominator", "Variable", "IODelay", "InputDelay", "OutputDelay", "InputName", "InputUnit", "InputGroup", "OutputName", "OutputUnit",
    "OutputGroup", "Notes", "UserData", "Name", "Ts", "TimeUnit", "SamplingGrid",
];

/// The full name of a property given in any case or abbreviated (`num`, `den`).
pub fn property(name: &str) -> Result<&'static str, LangError> {
    let lower = name.to_ascii_lowercase();
    let full = match ALL_PROPS.iter().find(|p| p.to_ascii_lowercase() == lower) {
        Some(p) => p,
        None => {
            let mut found = ALL_PROPS.iter().filter(|p| !lower.is_empty() && p.to_ascii_lowercase().starts_with(&lower));
            match (found.next(), found.next()) {
                (Some(p), None) => p,
                (Some(_), Some(_)) => return rt(format!("The property name '{name}' is ambiguous for class 'tf'.")),
                _ => return rt(format!("Unrecognized method, property, or field '{name}' for class 'tf'.")),
            }
        }
    };
    if super::class::PROPS.contains(full) { Ok(full) } else { rt(format!("The property '{full}' of tf is not supported yet.")) }
}

/// `G.name = value`, for a full property name.
pub fn assign_property(o: &Object, name: &str, value: Value) -> Result<Value, LangError> {
    Ok(to_value(&changed(&from_object(o)?, &[(name, value)])?))
}

/// Whether `set(G,...)` is about to change the variable `G`, whose name it then needs.
pub fn set_names_variable(it: &Interpreter, name: &str, args: &[Expr]) -> bool {
    name == "set" && matches!(args.first(), Some(Expr::Ident(v)) if matches!(it.get_var(v), Some(Value::Object(o)) if is_tf(o)))
}

pub(super) fn call(it: &mut Interpreter, which: &str, m: &Tf, rest: &[Value], nargout: usize) -> Result<Vec<Value>, LangError> {
    match which {
        "get" => return get(it, m, rest, nargout),
        "set" => return set(it, m, rest, nargout),
        "size" => return size(it, m, rest, nargout),
        _ => {}
    }
    // 'elem' asks about each model of an array, and a single model is an array of one.
    let elem = matches!(which, "isproper" | "isstatic" | "isreal" | "isfinite") && matches!(rest, [v] if v.is_text() && v.text()? == "elem");
    if !rest.is_empty() && !elem {
        return rt("Too many input arguments.");
    }
    let answer = match which {
        "ndims" => return Ok(vec![Value::num(2.0)]),
        "order" => return Ok(vec![Value::num(m.order() as f64)]),
        // A gain without a sample time counts as both.
        "isct" => m.ts == 0.0,
        "isdt" => m.ts != 0.0 || m.is_static(),
        "isempty" => m.num.is_empty(),
        "isproper" => return Ok(vec![Value::bool(m.is_proper()), to_value(m)]),
        "issiso" => (m.ny, m.nu) == (1, 1),
        "isstatic" => m.is_static(),
        "isreal" => m.is_real(),
        "isfinite" => m.is_finite(),
        _ => return rt(format!("Unrecognized method '{which}' for class 'tf'.")),
    };
    Ok(vec![Value::bool(answer)])
}

/// `size(G)` shows a sentence; with outputs it gives the numbers of outputs and inputs.
fn size(it: &mut Interpreter, m: &Tf, rest: &[Value], nargout: usize) -> Result<Vec<Value>, LangError> {
    let dim = |k: usize| [m.ny, m.nu].get(k).copied().unwrap_or(1) as f64;
    match (rest, nargout) {
        ([], 0) => {
            it.emit(OutputKind::Text(format!("Transfer function with {} outputs and {} inputs.\n", m.ny, m.nu)));
            Ok(Vec::new())
        }
        ([], 1) => Ok(vec![Value::Num(Matrix::row(vec![dim(0), dim(1)]))]),
        ([], n) => Ok((0..n).map(|k| Value::num(dim(k))).collect()),
        ([Value::Num(ks)], _) if ks.kind != Kind::Char && ks.data.iter().all(|&k| k >= 1.0 && k.fract() == 0.0) => {
            Ok(vec![Value::Num(Matrix::row(ks.data.iter().map(|&k| dim(k as usize - 1)).collect()))])
        }
        ([_], _) => rt("The dimension must be a positive integer."),
        _ => rt("Too many input arguments."),
    }
}

/// `get(G)` lists the properties, `s = get(G)` gives them as a structure and `get(G,name)` one of
/// them.
fn get(it: &mut Interpreter, m: &Tf, rest: &[Value], nargout: usize) -> Result<Vec<Value>, LangError> {
    let Value::Object(o) = to_value(m) else { unreachable!("a tf is an object") };
    let props: Vec<(&str, Value)> = super::class::PROPS.iter().map(|p| (*p, o.get(p).unwrap_or_else(Value::empty))).collect();
    match rest {
        [] if nargout == 0 => {
            let lines: String = props.iter().map(|(n, v)| format!("{n:>16}: {}\n", listed(v, it.format))).collect();
            it.emit(OutputKind::Text(lines + "\n"));
            Ok(Vec::new())
        }
        [] => {
            let mut s = StructArray::scalar();
            for (n, v) in props {
                s.set(n, v);
            }
            Ok(vec![Value::Struct(s)])
        }
        [name] if name.is_text() => {
            let name = property(&name.text()?)?;
            Ok(props.into_iter().filter(|(n, _)| *n == name).map(|(_, v)| v).collect())
        }
        [_] => rt("The name of a property must be text."),
        _ => rt("Too many input arguments."),
    }
}

/// The value of a property in the list `get(G)` shows.
fn listed(v: &Value, f: NumFormat) -> String {
    let text = match v {
        Value::Cell(c) if c.data.len() == 1 => return format!("{{{}}}", listed(&c.data[0], f)),
        Value::Cell(_) => format!("{{{}}}", summary(v, f)),
        Value::Num(m) if m.numel() > 1 && m.kind != Kind::Char && !summary(v, f).starts_with('[') => format!("[{}]", summary(v, f)),
        _ => summary(v, f),
    };
    text.replace('\u{d7}', "x")
}

/// `H = set(G,name,value,...)` gives the changed model; without an output, the variable itself is
/// changed.
fn set(it: &mut Interpreter, m: &Tf, rest: &[Value], nargout: usize) -> Result<Vec<Value>, LangError> {
    let variable = std::mem::take(&mut it.arg_names).into_iter().next().flatten();
    if rest.is_empty() || rest.len() % 2 != 0 {
        return rt("The properties to set must come in pairs of name and value.");
    }
    let mut pairs = Vec::new();
    for p in rest.chunks(2) {
        if !p[0].is_text() {
            return rt("The name of a property must be text.");
        }
        pairs.push((property(&p[0].text()?)?, p[1].clone()));
    }
    let new = to_value(&changed(m, &pairs)?);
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
/// the variable decide how the coefficients are read.
fn changed(m: &Tf, pairs: &[(&str, Value)]) -> Result<Tf, LangError> {
    let given = |p: &str| pairs.iter().rev().find(|(n, _)| *n == p).map(|(_, v)| v);
    let ts = given("Ts").map_or(Ok(m.ts), sample_time)?;
    let variable = match given("Variable") {
        Some(v) => variable_named(v)?,
        None if m.variable.is_continuous() == (ts == 0.0) => m.variable,
        None => Variable::default_for(ts),
    };
    check_variable(variable, ts)?;
    let num = given("Numerator").cloned().unwrap_or_else(|| cell_of(m, &m.num));
    let den = given("Denominator").cloned().unwrap_or_else(|| cell_of(m, &m.den));
    from_coefficients(&num, &den, variable, ts)
}
