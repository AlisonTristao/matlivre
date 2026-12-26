//! Creating models: `tf`.

use super::class::{channels, entries, from_object, is_tf, to_value};
use super::model::{Tf, Variable};
use crate::builtins::{one, Ret};
use crate::cplx::C;
use crate::error::{rt, LangError};
use crate::interp::Interpreter;
use crate::value::*;

pub const NAMES: &[&str] = &["tf"];

const ONE: C = C::new(1.0, 0.0);

/// `tf(num,den)`, `tf(num,den,Ts)`, `tf(gain)`, `tf(sys)`, `tf('s')`, `tf('z',Ts)` and `tf`. The
/// options 'Ts' and 'Variable' may follow the coefficients.
pub fn call(_it: &mut Interpreter, _name: &str, a: &[Value], nargout: usize) -> Ret {
    if nargout > 1 {
        return rt("Too many output arguments.");
    }
    let model = match a {
        [] => gain(&Matrix::empty())?,
        [first, rest @ ..] if first.is_text() => variable_model(&first.text()?, rest)?,
        [Value::Object(o)] if is_tf(o) => from_object(o)?,
        [Value::Num(k)] => gain(k)?,
        [_] => return rt("The input of tf must be a numeric matrix, a tf model or the name of a variable."),
        [num, den, rest @ ..] => {
            let (variable, ts) = options(rest)?;
            from_coefficients(num, den, variable, ts)?
        }
    };
    one(to_value(&model))
}

pub(super) fn from_coefficients(num: &Value, den: &Value, variable: Variable, ts: f64) -> Result<Tf, LangError> {
    let (ny, nu, mut n) = channels(num)?;
    let (dy, du, mut d) = channels(den)?;
    let (cell_n, cell_d) = (matches!(num, Value::Cell(_)), matches!(den, Value::Cell(_)));
    // A row vector next to a cell array stands for every channel.
    if cell_n && !cell_d {
        d = vec![d.swap_remove(0); n.len()];
    } else if cell_d && !cell_n {
        n = vec![n.swap_remove(0); d.len()];
        return Tf::new(dy, du, n, d, variable, ts);
    } else if (ny, nu) != (dy, du) {
        return rt("The cell arrays of numerators and denominators must have the same size.");
    }
    Tf::new(ny, nu, n, d, variable, ts)
}

/// The static gain of a matrix.
pub(super) fn gain(k: &Matrix) -> Result<Tf, LangError> {
    if !k.is_2d() || k.kind == Kind::Char {
        return rt("The gain of a tf must be a numeric matrix.");
    }
    let num = entries(k).into_iter().map(|c| vec![c]).collect();
    Tf::new(k.rows(), k.cols(), num, vec![vec![ONE]; k.numel()], Variable::S, 0.0)
}

/// `tf('s')` and `tf('z',Ts)`: the variable itself as a model.
fn variable_model(text: &str, rest: &[Value]) -> Result<Tf, LangError> {
    let Some(variable) = Variable::parse(text) else {
        return rt(format!("'{text}' is not a transfer function variable. Use 's', 'p', 'z', 'q', 'z^-1' or 'q^-1'."));
    };
    let ts = match rest {
        [] if variable.is_continuous() => 0.0,
        [] => -1.0,
        [ts] => sample_time(ts)?,
        _ => return rt("Too many input arguments."),
    };
    check_variable(variable, ts)?;
    let num = if variable.is_inverse() { vec![C::new(0.0, 0.0), ONE] } else { vec![ONE, C::new(0.0, 0.0)] };
    Tf::new(1, 1, vec![num], vec![vec![ONE]], variable, ts)
}

/// The variable and the sample time in `[Ts,] 'Name',value,...`.
fn options(a: &[Value]) -> Result<(Variable, f64), LangError> {
    let (mut ts, pairs) = match a {
        [first, rest @ ..] if !first.is_text() => (sample_time(first)?, rest),
        _ => (0.0, a),
    };
    if pairs.len() % 2 != 0 {
        return rt("Options must come in pairs of name and value.");
    }
    let mut variable = None;
    for p in pairs.chunks(2) {
        match p[0].text()?.to_lowercase().as_str() {
            "ts" => ts = sample_time(&p[1])?,
            "variable" => variable = Some(variable_named(&p[1])?),
            _ => return rt(format!("The option '{}' of tf is not supported yet.", p[0].text()?)),
        }
    }
    let variable = variable.unwrap_or(Variable::default_for(ts));
    check_variable(variable, ts)?;
    Ok((variable, ts))
}

pub(super) fn variable_named(v: &Value) -> Result<Variable, LangError> {
    match Variable::parse(&v.text()?) {
        Some(variable) => Ok(variable),
        None => rt("The variable must be 's', 'p', 'z', 'q', 'z^-1' or 'q^-1'."),
    }
}

pub(super) fn check_variable(variable: Variable, ts: f64) -> Result<(), LangError> {
    match (variable.is_continuous(), ts == 0.0) {
        (true, false) => rt(format!("The variable '{}' needs a continuous-time model (sample time 0).", variable.text())),
        (false, true) => rt(format!("The variable '{}' needs a discrete-time model (sample time other than 0).", variable.text())),
        _ => Ok(()),
    }
}

/// A sample time: 0 or a positive number, or -1 (also written `[]`) when it is not specified.
pub(super) fn sample_time(v: &Value) -> Result<f64, LangError> {
    match v {
        Value::Num(m) if m.kind != Kind::Char && m.is_empty() => Ok(-1.0),
        Value::Num(m) if m.is_scalar() && !m.is_complex() && m.data[0].is_finite() && (m.data[0] >= 0.0 || m.data[0] == -1.0) => Ok(m.data[0]),
        Value::Object(_) => rt("Copying the properties of another model is not supported yet."),
        _ => rt("The sample time must be a nonnegative number, or -1 when it is not specified."),
    }
}
