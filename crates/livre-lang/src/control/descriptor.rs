//! Models whose states follow E x' = A x + B u, which `ss` needs for a model with more zeros than
//! poles, such as a derivative. A singular E makes some of the equations algebraic.
//!
//! Everything but the values at a point is found from the explicit form that is computed here:
//! x' = A x + B u and y = C x + D u + D1 u' + D2 u'' + ..., with only the states that are free. An
//! algebraic equation gives one state in terms of the others and of the input, and its derivative
//! goes into the equations where the derivative of that state was (Luenberger, "Time-invariant
//! descriptor systems", Automatica 14, 1978). The model is proper when no derivative of u is left.

use super::model::Ss;
use super::ss_interconnect::{blocks, identity};
use super::statespace::Num;
use crate::cplx::C;
use crate::error::{rt, rt_id, LangError};
use crate::value::Matrix;
use std::borrow::Cow;

type R<T> = Result<T, LangError>;

/// A model without E, and what the derivatives of the input add to its output.
pub(crate) struct Explicit<'a> {
    pub model: Cow<'a, Ss>,
    /// The matrices of u', u'' and so on; the last one is not zero.
    pub derivatives: Vec<Matrix>,
}

/// The explicit form of a model, which is the model itself when it has no E.
pub(crate) fn explicit(m: &Ss) -> R<Explicit<'_>> {
    match &m.e {
        None => Ok(Explicit { model: Cow::Borrowed(m), derivatives: Vec::new() }),
        Some(e) if m.is_real() => solved::<f64>(m, e),
        Some(e) => solved::<C>(m, e),
    }
}

/// The same model without E, or an error when it has derivatives of the input.
pub(crate) fn without_e(m: &Ss) -> R<Cow<'_, Ss>> {
    if m.e.is_none() {
        return Ok(Cow::Borrowed(m));
    }
    let x = explicit(m)?;
    if !x.derivatives.is_empty() {
        return rt_id("Control:ltiobject:ssdata1", "Improper state-space models (models with infinite gain at s,z=Inf) do not have an explicit representation. Use the \"dssdata\" command to retrieve their descriptor representation.");
    }
    Ok(x.model)
}

/// The E of models whose states follow each other, `None` when none of them has one.
pub(crate) fn joined_e(models: &[&Ss]) -> Option<Matrix> {
    models.iter().find(|m| m.e.is_some())?;
    let own: Vec<Cow<Matrix>> = models.iter().map(|m| m.e.as_ref().map_or_else(|| Cow::Owned(identity(m.order())), Cow::Borrowed)).collect();
    let n = models.iter().map(|m| m.order()).sum();
    let mut at = 0;
    let parts: Vec<_> = own.iter().map(|e| {
        at += e.rows();
        (at - e.rows(), at - e.rows(), e.as_ref())
    }).collect();
    Some(blocks(n, n, &parts))
}

/// e x' = a x + b u + b' u' + ..., where `b` has the coefficients of all the inputs, then those of
/// their derivatives and so on. An output is written in the same way, without `e`.
struct Equation<T> {
    e: Vec<T>,
    a: Vec<T>,
    b: Vec<T>,
}

/// x - y, without the rounding error that is left when they cancel.
fn difference<T: Num>(x: T, y: T) -> T {
    let d = x.sub(y);
    if d.abs() <= 8.0 * f64::EPSILON * (x.abs() + y.abs()) { T::ZERO } else { d }
}

/// x -= f y, where `x` grows to the length of `y`.
fn subtract<T: Num>(x: &mut Vec<T>, f: T, y: &[T]) {
    if x.len() < y.len() {
        x.resize(y.len(), T::ZERO);
    }
    x.iter_mut().zip(y).filter(|(_, y)| **y != T::ZERO).for_each(|(x, y)| *x = difference(*x, f.mul(*y)));
}

impl<T: Num> Equation<T> {
    fn subtract(&mut self, f: T, other: &Equation<T>) {
        if f != T::ZERO {
            subtract(&mut self.e, f, &other.e);
            subtract(&mut self.a, f, &other.a);
            subtract(&mut self.b, f, &other.b);
        }
    }

    /// Takes the state `s` out with the equation 0 = a x + b u + ..., which has it.
    fn eliminate(&mut self, s: usize, by: &Equation<T>, inputs: usize) {
        if self.a[s] != T::ZERO {
            let f = self.a[s].div(by.a[s]);
            subtract(&mut self.a, f, &by.a);
            subtract(&mut self.b, f, &by.b);
        }
        if self.e[s] != T::ZERO {
            // The derivative of that equation: 0 = a x' + b u' + ...
            let f = self.e[s].div(by.a[s]);
            subtract(&mut self.e, f, &by.a);
            subtract(&mut self.b, T::ZERO.sub(f), &[vec![T::ZERO; inputs], by.b.clone()].concat());
        }
        self.e.remove(s);
        self.a.remove(s);
    }
}

/// The largest entry and its position.
fn largest<T: Num>(v: &[T]) -> (f64, usize) {
    v.iter().enumerate().fold((0.0, 0), |best, (k, x)| if x.abs() > best.0 { (x.abs(), k) } else { best })
}

fn solved<'a, T: Num>(m: &Ss, e: &Matrix) -> R<Explicit<'a>> {
    if !m.is_finite() {
        return rt("The matrices of the model must not contain NaN or Inf.");
    }
    let (n, ny, nu) = (m.order(), m.d.rows(), m.d.cols());
    let rows = |m: &Matrix| -> Vec<Vec<T>> {
        let v = T::entries(m);
        (0..m.rows()).map(|i| (0..m.cols()).map(|j| v[i + j * m.rows()]).collect()).collect()
    };
    let equations = |e: Vec<Vec<T>>, a: &Matrix, b: &Matrix| e.into_iter().zip(rows(a)).zip(rows(b)).map(|((e, a), b)| Equation { e, a, b }).collect::<Vec<_>>();
    let mut states = equations(rows(e), &m.a, &m.b);
    let mut outputs = equations(vec![vec![T::ZERO; n]; ny], &m.c, &m.d);
    let rounding = |m: &Matrix| n as f64 * f64::EPSILON * largest(&T::entries(m)).0;
    let (least_e, least_a) = (rounding(e), rounding(&m.a));
    let pivots = loop {
        let pivots = triangular(&mut states, least_e);
        if pivots.len() == states.len() {
            break pivots;
        }
        // The equations without a pivot are algebraic.
        while states.len() > pivots.len() {
            let by = states.pop().expect("there is an equation left");
            let (size, s) = largest(&by.a);
            if size <= least_a {
                return rt("The model has no response of its own: s*E-A is singular for every s.");
            }
            states.iter_mut().chain(&mut outputs).for_each(|q| q.eliminate(s, &by, nu));
        }
    };
    // Backwards, so that each equation gives the derivative of one state.
    for k in (0..pivots.len()).rev() {
        let (above, from) = states.split_at_mut(k);
        let (own, s) = (&mut from[0], pivots[k]);
        let f = T::ONE.div(own.e[s]);
        own.a.iter_mut().chain(&mut own.b).for_each(|v| *v = v.mul(f));
        own.e[s] = T::ONE;
        above.iter_mut().for_each(|q| q.subtract(q.e[s], own));
    }
    let n = pivots.len();
    let mut a = vec![Vec::new(); n];
    let mut b = vec![Vec::new(); n];
    for (q, s) in states.into_iter().zip(pivots) {
        (a[s], b[s]) = (q.a, q.b);
    }
    let c: Vec<Vec<T>> = outputs.iter().map(|q| q.a.clone()).collect();
    let mut d: Vec<Vec<T>> = outputs.into_iter().map(|q| q.b).collect();
    // With z = x - B1 u, x' = A x + B u + B1 u' becomes z' = A z + (B + A B1) u, and y has C B1 u more.
    let orders = b.iter().chain(&d).map(|v| v.len()).max().unwrap_or(nu) / nu.max(1);
    b.iter_mut().chain(&mut d).for_each(|v| v.resize(orders * nu, T::ZERO));
    for k in (1..orders).rev() {
        let top: Vec<Vec<T>> = b.iter_mut().map(|v| v.split_off(k * nu)).collect();
        for (row, v) in c.iter().zip(&mut d).chain(a.iter().zip(&mut b)) {
            for (j, v) in v[(k - 1) * nu..k * nu].iter_mut().enumerate() {
                let terms = || row.iter().zip(&top).map(move |(x, y)| x.mul(y[j]));
                let sum = terms().fold(*v, T::add);
                let size = terms().fold(v.abs(), |s, t| s + t.abs());
                *v = if sum.abs() <= 8.0 * f64::EPSILON * size { T::ZERO } else { sum };
            }
        }
    }
    let used = d.iter().flat_map(|v| v.iter().rposition(|x| *x != T::ZERO)).max().map_or(1, |at| at / nu + 1);
    let matrix = |cols: usize, rows: &[Vec<T>], from: usize| T::matrix(rows.len(), cols, (from..from + cols).flat_map(|j| rows.iter().map(move |r| r[j])).collect());
    let model = Ss { a: matrix(n, &a, 0), b: matrix(nu, &b, 0), c: matrix(n, &c, 0), d: matrix(nu, &d, 0), e: None, ts: m.ts };
    Ok(Explicit { model: Cow::Owned(model), derivatives: (1..used).map(|k| matrix(nu, &d, k * nu)).collect() })
}

/// Gaussian elimination on E with the largest pivots. Gives the state of the pivot of each of the
/// first equations; the others have no E left.
fn triangular<T: Num>(states: &mut [Equation<T>], least: f64) -> Vec<usize> {
    let mut pivots = Vec::with_capacity(states.len());
    for k in 0..states.len() {
        let each = states[k..].iter().map(|q| largest(&q.e));
        let (row, (size, s)) = each.enumerate().fold((0, (0.0, 0)), |best, one| if one.1 .0 > best.1 .0 { one } else { best });
        if size <= least {
            states[k..].iter_mut().for_each(|q| q.e.fill(T::ZERO));
            break;
        }
        states.swap(k, k + row);
        let (done, rest) = states.split_at_mut(k + 1);
        let own = &done[k];
        for q in rest {
            q.subtract(q.e[s].div(own.e[s]), own);
            q.e[s] = T::ZERO;
        }
        pivots.push(s);
    }
    pivots
}
