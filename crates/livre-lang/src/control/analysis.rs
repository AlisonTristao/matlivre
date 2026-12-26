//! Analysis of the dynamics: sorting poles with `dsort` and `esort`.

use crate::builtins::{m_arg, Ret};
use crate::error::rt;
use crate::interp::Interpreter;
use crate::value::*;

pub const NAMES: &[&str] = &["dsort", "esort"];

pub fn call(_it: &mut Interpreter, name: &str, a: &[Value], nargout: usize) -> Ret {
    if a.is_empty() {
        return rt("Not enough input arguments.");
    }
    if a.len() > 1 {
        return rt("Too many input arguments.");
    }
    if nargout > 2 {
        return rt("Too many output arguments.");
    }
    let p = m_arg(a, 0, name)?;
    if !p.is_empty() && !p.is_vector() {
        return rt("The poles must be a vector.");
    }
    match name {
        // Discrete time: the farther from the origin, the less stable.
        "dsort" => Ok(Some(sorted(&p, |re, im| re.hypot(im)))),
        // Continuous time: the farther to the right, the less stable.
        "esort" => Ok(Some(sorted(&p, |re, _| re))),
        _ => Ok(None),
    }
}

/// The poles from the largest key to the smallest, and their positions in `p`. Equal keys keep
/// their order, so complex pairs stay together.
fn sorted(p: &Matrix, key: impl Fn(f64, f64) -> f64) -> Vec<Value> {
    let keys: Vec<f64> = (0..p.numel()).map(|i| key(p.data[i], p.im_at(i))).collect();
    let mut order: Vec<usize> = (0..p.numel()).collect();
    order.sort_by(|&i, &j| keys[j].partial_cmp(&keys[i]).unwrap_or(std::cmp::Ordering::Equal));
    let ndx = Matrix::from_dims(p.dims.clone(), order.iter().map(|&i| (i + 1) as f64).collect());
    vec![Value::Num(p.gather(&order, p.dims.clone())), Value::Num(ndx)]
}
