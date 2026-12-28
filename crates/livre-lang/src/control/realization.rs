//! State-space matrices: controllability (`ctrb`) and observability (`obsv`), of the matrices or of
//! an `ss` model.

use super::class::{is_ss, model_from};
use super::convert::ss_of;
use super::descriptor::without_e;
use crate::builtins::{m_arg, one, Ret};
use crate::error::{rt, LangError};
use crate::interp::Interpreter;
use crate::ops::matmul_any;
use crate::value::*;

type R<T> = Result<T, LangError>;

pub const NAMES: &[&str] = &["ctrb", "obsv"];

pub fn call(it: &mut Interpreter, name: &str, a: &[Value], nargout: usize) -> Ret {
    if let [Value::Object(o)] = a {
        if !is_ss(o) {
            return rt(format!("'{name}' needs a state-space model or its matrices."));
        }
        let m = ss_of(model_from(o)?)?;
        let m = without_e(&m)?.into_owned();
        return call(it, name, &[m.a, if name == "ctrb" { m.b } else { m.c }].map(Value::Num), nargout);
    }
    if a.len() < 2 {
        return rt("Not enough input arguments.");
    }
    if a.len() > 2 {
        return rt("Too many input arguments.");
    }
    if nargout > 1 {
        return rt("Too many output arguments.");
    }
    let (am, other) = (m_arg(a, 0, name)?, m_arg(a, 1, name)?);
    if !am.is_2d() || am.rows() != am.cols() {
        return rt("The A matrix must be square.");
    }
    match name {
        "ctrb" if !other.is_2d() || other.rows() != am.rows() => rt("The A and B matrices must have the same number of rows."),
        "ctrb" => one(Value::Num(krylov(&am, &other)?)),
        "obsv" if !other.is_2d() || other.cols() != am.cols() => rt("The A and C matrices must have the same number of columns."),
        // The rows C, C*A, ... are the columns of the same problem with A and C transposed.
        "obsv" => one(Value::Num(krylov(&am.transpose(), &other.transpose())?.transpose())),
        _ => Ok(None),
    }
}

/// `[B A*B A^2*B ... A^(n-1)*B]` for an n-by-n `a`.
fn krylov(a: &Matrix, b: &Matrix) -> R<Matrix> {
    let n = a.rows();
    let (mut re, mut im) = (Vec::new(), Vec::new());
    let mut block = b.clone();
    for k in 0..n {
        if k > 0 {
            block = matmul_any(a, &block)?;
        }
        re.extend_from_slice(&block.data);
        im.extend((0..block.numel()).map(|i| block.im_at(i)));
    }
    let out = Matrix::complex(vec![n, n * b.cols()], re, im);
    let single = a.kind == Kind::Single || b.kind == Kind::Single;
    Ok(if single { out.cast_to(Kind::Single) } else { out })
}
