//! Creating models: `tf` and `zpk`.

use super::class::{channels, entries, is_model, model_from, to_value, zpk_value};
use super::convert::{to_tf, to_zpk};
use super::model::{Model, Tf, Variable, Zpk, ONE, ZERO};
use crate::builtins::{one, Ret};
use crate::cplx::C;
use crate::error::{rt, LangError};
use crate::interp::Interpreter;
use crate::value::*;

type R<T> = Result<T, LangError>;

pub const NAMES: &[&str] = &["tf", "zpk"];

pub fn call(_it: &mut Interpreter, name: &str, a: &[Value], nargout: usize) -> Ret {
    if nargout > 1 {
        return rt("Too many output arguments.");
    }
    one(if name == "zpk" { zpk_value(&zpk(a)?) } else { to_value(&tf(a)?) })
}

/// `tf(num,den)`, `tf(num,den,Ts)`, `tf(gain)`, `tf(sys)`, `tf('s')`, `tf('z',Ts)` and `tf`. The
/// options 'Ts' and 'Variable' may follow the coefficients.
fn tf(a: &[Value]) -> R<Tf> {
    match a {
        [] => gain(&Matrix::empty()),
        [first, rest @ ..] if first.is_text() => variable_model(&first.text()?, rest),
        [Value::Object(o)] if is_model(o) => match model_from(o)? {
            Model::Tf(m) => Ok(m),
            Model::Zpk(m) => to_tf(&m),
        },
        [Value::Num(k)] => gain(k),
        [_] => rt("The input of tf must be a numeric matrix, a model or the name of a variable."),
        [num, den, rest @ ..] => {
            let (variable, ts) = options("tf", rest)?;
            from_coefficients(num, den, variable, ts)
        }
    }
}

/// `zpk(z,p,k)`, `zpk(z,p,k,Ts)`, `zpk(gain)`, `zpk(sys)`, `zpk('s')`, `zpk('z',Ts)` and `zpk`,
/// with the options of `tf`.
fn zpk(a: &[Value]) -> R<Zpk> {
    match a {
        [] => to_zpk(&gain(&Matrix::empty())?),
        [first, rest @ ..] if first.is_text() => to_zpk(&variable_model(&first.text()?, rest)?),
        [Value::Object(o)] if is_model(o) => match model_from(o)? {
            Model::Tf(m) => to_zpk(&m),
            Model::Zpk(m) => Ok(m),
        },
        [Value::Num(k)] => to_zpk(&gain(k)?),
        [_] => rt("The input of zpk must be a numeric matrix, a model or the name of a variable."),
        [_, _] => rt("The zeros, the poles and the gain of a zpk model must all be given."),
        [z, p, k, rest @ ..] => {
            let (variable, ts) = options("zpk", rest)?;
            from_roots(z, p, k, variable, ts)
        }
    }
}

/// The model with these zeros, poles and gains. A vector next to a cell array, or a scalar gain,
/// stands for every channel.
pub(crate) fn from_roots(z: &Value, p: &Value, k: &Value, variable: Variable, ts: f64) -> R<Zpk> {
    let Value::Num(gains) = k else {
        return rt("The gain of a zpk model must be a numeric matrix.");
    };
    if !gains.is_2d() || gains.kind == Kind::Char {
        return rt("The gain of a zpk model must be a numeric matrix.");
    }
    let ((z_size, z), (p_size, p)) = (root_lists(z)?, root_lists(p)?);
    let k_size = (!gains.is_scalar()).then(|| (gains.rows(), gains.cols()));
    let mut sizes = [z_size, p_size, k_size].into_iter().flatten();
    let (ny, nu) = sizes.next().unwrap_or((1, 1));
    if sizes.any(|s| s != (ny, nu)) {
        return rt("The zeros, the poles and the gains must have the same numbers of outputs and inputs.");
    }
    let n = ny * nu;
    Ok(Zpk { ny, nu, z: for_each(z, n), p: for_each(p, n), k: for_each(entries(gains), n), variable, ts })
}

fn for_each<T: Clone>(v: Vec<T>, channels: usize) -> Vec<T> {
    if v.len() == channels { v } else { vec![v[0].clone(); channels] }
}

/// The size and the vectors of a cell array, or one vector without a size of its own.
fn root_lists(v: &Value) -> R<(Option<(usize, usize)>, Vec<Vec<C>>)> {
    match v {
        Value::Cell(c) if c.dims.len() == 2 => Ok((Some((c.rows(), c.cols())), c.data.iter().map(roots_in).collect::<R<_>>()?)),
        Value::Cell(_) => rt("Arrays of models are not supported yet."),
        v => Ok((None, vec![roots_in(v)?])),
    }
}

fn roots_in(v: &Value) -> R<Vec<C>> {
    match v {
        Value::Num(m) if m.kind != Kind::Char && m.is_2d() && (m.is_empty() || m.rows() == 1 || m.cols() == 1) => Ok(entries(m)),
        _ => rt("Zeros and poles must be numeric vectors, or cell arrays of them."),
    }
}

pub(crate) fn from_coefficients(num: &Value, den: &Value, variable: Variable, ts: f64) -> R<Tf> {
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
pub(crate) fn gain(k: &Matrix) -> R<Tf> {
    if !k.is_2d() || k.kind == Kind::Char {
        return rt("The gain of a tf must be a numeric matrix.");
    }
    let num = entries(k).into_iter().map(|c| vec![c]).collect();
    Tf::new(k.rows(), k.cols(), num, vec![vec![ONE]; k.numel()], Variable::S, 0.0)
}

/// `tf('s')` and `tf('z',Ts)`: the variable itself as a model.
fn variable_model(text: &str, rest: &[Value]) -> R<Tf> {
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
    let num = if variable.is_inverse() { vec![ZERO, ONE] } else { vec![ONE, ZERO] };
    Tf::new(1, 1, vec![num], vec![vec![ONE]], variable, ts)
}

/// The variable and the sample time in `[Ts,] 'Name',value,...`.
fn options(class: &str, a: &[Value]) -> R<(Variable, f64)> {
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
            _ => return rt(format!("The option '{}' of {class} is not supported yet.", p[0].text()?)),
        }
    }
    let variable = variable.unwrap_or(Variable::default_for(ts));
    check_variable(variable, ts)?;
    Ok((variable, ts))
}

pub(crate) fn variable_named(v: &Value) -> R<Variable> {
    match Variable::parse(&v.text()?) {
        Some(variable) => Ok(variable),
        None => rt("The variable must be 's', 'p', 'z', 'q', 'z^-1' or 'q^-1'."),
    }
}

pub(crate) fn check_variable(variable: Variable, ts: f64) -> R<()> {
    match (variable.is_continuous(), ts == 0.0) {
        (true, false) => rt(format!("The variable '{}' needs a continuous-time model (sample time 0).", variable.text())),
        (false, true) => rt(format!("The variable '{}' needs a discrete-time model (sample time other than 0).", variable.text())),
        _ => Ok(()),
    }
}

/// A sample time: 0 or a positive number, or -1 (also written `[]`) when it is not specified.
pub(crate) fn sample_time(v: &Value) -> R<f64> {
    match v {
        Value::Num(m) if m.kind != Kind::Char && m.is_empty() => Ok(-1.0),
        Value::Num(m) if m.is_scalar() && !m.is_complex() && m.data[0].is_finite() && (m.data[0] >= 0.0 || m.data[0] == -1.0) => Ok(m.data[0]),
        Value::Object(_) => rt("Copying the properties of another model is not supported yet."),
        _ => rt("The sample time must be a nonnegative number, or -1 when it is not specified."),
    }
}
