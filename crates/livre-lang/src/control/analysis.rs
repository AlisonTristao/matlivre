//! Analysis of the dynamics: sorting poles with `dsort` and `esort`, and the methods `pole`,
//! `zero`, `dcgain`, `evalfr`, `isstable` and `damp`.

use super::model::{is_zero, Tf};
use crate::builtins::{m_arg, Ret};
use crate::builtins_funfun::fmt;
use crate::cplx::C;
use crate::error::{rt, LangError};
use crate::interp::{Interpreter, OutputKind};
use crate::signal::poly::{col_value, polyval_c, real_col, roots_matlab};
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

// ---- methods of a model --------------------------------------------------------------------

/// The methods implemented here.
pub(super) const METHODS: &[&str] = &["pole", "zero", "dcgain", "evalfr", "isstable", "damp"];

pub(super) fn method(it: &mut Interpreter, which: &str, m: &Tf, rest: &[Value], nargout: usize) -> Result<Vec<Value>, LangError> {
    let elem = which == "isstable" && matches!(rest, [v] if v.is_text() && v.text()? == "elem");
    if which != "evalfr" && !rest.is_empty() && !elem {
        return rt("Too many input arguments.");
    }
    match which {
        "pole" => Ok(vec![col_value(&poles(m)?)]),
        "zero" => zero(m),
        "dcgain" => Ok(vec![each_channel(m, |n, d| dc_gain(n, d, m.ts))]),
        "evalfr" => match rest {
            [Value::Num(x)] if x.is_scalar() => {
                let x = C::new(x.data[0], x.im_at(0));
                Ok(vec![each_channel(m, |n, d| ratio_at(n, d, x))])
            }
            _ => rt("evalfr needs a model and one point of the complex plane."),
        },
        "isstable" => Ok(vec![Value::bool(is_stable(&poles(m)?, m.ts))]),
        "damp" => damp(it, m, nargout),
        _ => rt(format!("Unrecognized method '{which}' for class 'tf'.")),
    }
}

/// The poles of every channel. A denominator that several channels share counts once.
pub(super) fn poles(m: &Tf) -> Result<Vec<C>, LangError> {
    let mut all = Vec::new();
    for (k, d) in m.den.iter().enumerate() {
        if d.len() > 1 && !m.den[..k].contains(d) {
            all.extend(roots_matlab(d)?);
        }
    }
    Ok(all)
}

pub(super) fn is_stable(poles: &[C], ts: f64) -> bool {
    poles.iter().all(|p| if ts == 0.0 { p.re < 0.0 } else { p.abs() < 1.0 })
}

/// `[z,gain] = zero(G)`: the gain is the one of the zero-pole-gain form.
fn zero(m: &Tf) -> Result<Vec<Value>, LangError> {
    if (m.ny, m.nu) != (1, 1) {
        return rt("zero needs a model with one input and one output.");
    }
    let leading = |p: &[C]| p.iter().copied().find(|c| !is_zero(c)).unwrap_or(C::new(0.0, 0.0));
    let gain = leading(&m.num[0]).div(leading(&m.den[0]));
    Ok(vec![col_value(&roots_matlab(&m.num[0])?), Value::Num(Matrix::complex_scalar(gain.re, gain.im))])
}

/// A matrix with the value `f(num, den)` of every channel.
fn each_channel(m: &Tf, f: impl Fn(&[C], &[C]) -> C) -> Value {
    let v: Vec<C> = m.num.iter().zip(&m.den).map(|(n, d)| f(n, d)).collect();
    Value::Num(Matrix::complex(vec![m.ny, m.nu], v.iter().map(|c| c.re).collect(), v.iter().map(|c| c.im).collect()))
}

/// The value of n/d at `x`, which may be infinite.
pub(super) fn ratio_at(n: &[C], d: &[C], x: C) -> C {
    if !x.abs().is_finite() {
        return quotient(n[0], d[0]);
    }
    quotient(polyval_c(n, x), polyval_c(d, x))
}

/// n/d, infinite at a pole.
fn quotient(n: C, d: C) -> C {
    if !is_zero(&d) {
        return n.div(d);
    }
    C::new(if n.im == 0.0 { n.re / 0.0 } else { f64::INFINITY }, 0.0)
}

/// The value at s = 0 or z = 1, without the factors of that point that both polynomials have.
pub(super) fn dc_gain(n: &[C], d: &[C], ts: f64) -> C {
    let x = C::new(if ts == 0.0 { 0.0 } else { 1.0 }, 0.0);
    let (mut n, mut d) = (n.to_vec(), d.to_vec());
    while d.len() > 1 && !n.iter().all(is_zero) && is_zero(&polyval_c(&n, x)) && is_zero(&polyval_c(&d, x)) {
        for p in [&mut n, &mut d] {
            // Synthetic division; the last entry is the remainder, zero here.
            for i in 1..p.len() {
                p[i] = p[i].add(p[i - 1].mul(x));
            }
            p.pop();
        }
    }
    ratio_at(&n, &d, x)
}

/// Natural frequency and damping ratio of a pole, through its equivalent in continuous time.
fn frequency_and_damping(p: C, ts: f64) -> (f64, f64) {
    let s = if ts == 0.0 {
        p
    } else if is_zero(&p) {
        return (f64::INFINITY, 1.0);
    } else {
        let step = if ts < 0.0 { 1.0 } else { ts };
        let l = p.ln();
        C::new(l.re / step, l.im / step)
    };
    let wn = s.abs();
    (wn, if wn == 0.0 { -1.0 } else { -s.re / wn })
}

/// `[wn,zeta,p] = damp(G)`, by increasing frequency; without outputs it shows a table.
fn damp(it: &mut Interpreter, m: &Tf, nargout: usize) -> Result<Vec<Value>, LangError> {
    let mut rows: Vec<(f64, f64, C)> = poles(m)?
        .into_iter()
        .map(|p| {
            let (wn, zeta) = frequency_and_damping(p, m.ts);
            (wn, zeta, p)
        })
        .collect();
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    if nargout > 0 {
        let p: Vec<C> = rows.iter().map(|r| r.2).collect();
        return Ok(vec![real_col(rows.iter().map(|r| r.0).collect()), real_col(rows.iter().map(|r| r.1).collect()), col_value(&p)]);
    }
    let discrete = m.ts != 0.0;
    let magnitude = |text: String| if discrete { format!("{text:>13}") } else { String::new() };
    let titles = if discrete {
        "         Pole             Magnitude     Damping       Frequency      Time Constant  "
    } else {
        "         Pole              Damping       Frequency      Time Constant  "
    };
    let width = titles.len();
    let units = format!("{:>width$}", "(rad/seconds)      (seconds)    ");
    let mut text = format!("{:width$}\n{titles}\n{units}\n{:width$}\n", "", "");
    let e = |v: f64| fmt("%.2e", &[v]);
    for (wn, zeta, p) in rows {
        let pole = if p.im == 0.0 { e(p.re) } else { format!("{:>9} {} {}i", e(p.re), if p.im < 0.0 { '-' } else { '+' }, e(p.im.abs())) };
        let tau = if wn == 0.0 { f64::INFINITY } else { 1.0 / (wn * zeta) };
        text += &format!(" {:<21}{}{:>13}{:>15}{:>17}    \n", format!("{pole:>9}"), magnitude(e(p.abs())), e(zeta), e(wn), e(tau));
    }
    it.emit(OutputKind::Text(text + "\n"));
    Ok(Vec::new())
}
