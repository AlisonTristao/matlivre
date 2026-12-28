//! Responses of state-space models: the samples over time that `timeresp` asks for, and the values
//! at many frequencies that `freqresp` asks for.
//!
//! In both, the costly step is done once for the whole model: one matrix exponential for all the
//! inputs, and one reduction of A to Hessenberg form for all the frequencies.

use super::class::entries;
use super::descriptor::explicit;
use super::model::{Ss, ONE, ZERO};
use super::statespace::{balance, reflect, reflect_rows, reflector, value_at, Num};
use super::timeresp::{apply, dot, is_smooth, transition, Input};
use crate::cplx::C;
use crate::error::{rt, rt_id, LangError};
use crate::interp::Interpreter;
use std::borrow::Cow;

type R<T> = Result<T, LangError>;

// ---- over time -----------------------------------------------------------------------------

/// The samples of a simulation.
pub(crate) struct Motion {
    /// `y[i + j * ny]` is output i for input j.
    pub y: Vec<Vec<f64>>,
    /// The states by columns, one matrix after the other for each input; empty when not kept.
    pub x: Vec<f64>,
}

/// The samples to compute: the first time, the step, their number, and whether to keep the states.
#[derive(Clone, Copy)]
pub(crate) struct Samples {
    pub first: f64,
    pub dt: f64,
    pub count: usize,
    pub keep: bool,
}

/// The model from sample to sample, x[k+1] = Phi x[k] + Gamma u[k] and y[k] = C x[k] + D u[k].
struct Recursion {
    /// The number of states, and that of the entries of u.
    n: usize,
    m: usize,
    /// [Phi Gamma] by columns.
    step: Vec<f64>,
    /// The rows of [C D].
    outputs: Vec<Vec<f64>>,
    /// The states of the model are these numbers times those of the recursion.
    scale: Vec<f64>,
}

impl Recursion {
    /// Goes through `count` samples, after `skipped` ones that are left out, from the state `x` and
    /// with the input that `u(k, out)` writes. Adds an entry to `out.y` for each output.
    fn run(&self, x: &[f64], u: impl Fn(usize, &mut [f64]), skipped: usize, s: &Samples, out: &mut Motion) {
        let n = self.n;
        // The state and the input together.
        let mut v: Vec<f64> = x.iter().zip(&self.scale).map(|(x, t)| x / t).collect();
        v.resize(n + self.m, 0.0);
        let mut next = vec![0.0; n];
        let mut y = vec![Vec::with_capacity(s.count); self.outputs.len()];
        let at = out.x.len();
        out.x.resize(at + if s.keep { n * s.count } else { 0 }, 0.0);
        for k in 0..skipped + s.count {
            u(k, &mut v[n..]);
            if k >= skipped {
                y.iter_mut().zip(&self.outputs).for_each(|(y, row)| y.push(dot(row, &v)));
                if s.keep {
                    (0..n).for_each(|i| out.x[at + k - skipped + i * s.count] = v[i] * self.scale[i]);
                }
            }
            apply(&self.step, &v, &mut next);
            v[..n].copy_from_slice(&next);
        }
        out.y.append(&mut y);
    }
}

/// The model to simulate. Only one that is proper, with real and finite matrices, can be.
fn simulated(m: &Ss) -> R<Cow<'_, Ss>> {
    if !m.is_real() {
        return rt("The time response of a model with complex coefficients is not supported yet.");
    }
    if !m.is_finite() {
        return rt("The matrices of the model must not contain NaN or Inf.");
    }
    let x = explicit(m)?;
    if !x.derivatives.is_empty() {
        return rt_id("Control:analysis:NotSupportedSimulationImproperSys", "Cannot simulate the time response of improper (non-causal) models.");
    }
    Ok(x.model)
}

/// The initial state of the model that `simulated` gives, whose states are fewer when E is singular.
fn started<'a>(x0: &'a [f64], n: usize) -> R<Cow<'a, [f64]>> {
    match x0.len() == n {
        true => Ok(Cow::Borrowed(x0)),
        false if x0.iter().all(|x| *x == 0.0) => Ok(Cow::Owned(vec![0.0; n])),
        false => rt("An initial state needs a model whose E matrix is invertible."),
    }
}

/// The rows of [C D 0], with C in scaled states and `m` columns after it.
fn output_rows(s: &Ss, scale: &[f64], m: usize) -> Vec<Vec<f64>> {
    let (n, ny, nu) = (s.order(), s.d.rows(), s.d.cols());
    let entry = |i: usize, j: usize| match j {
        j if j < n => s.c.data[i + j * ny] * scale[j],
        j if j < n + nu => s.d.data[i + (j - n) * ny],
        _ => 0.0,
    };
    (0..ny).map(|i| (0..n + m).map(|j| entry(i, j)).collect()).collect()
}

/// The discrete-time model as it is.
fn discrete(s: &Ss) -> Recursion {
    let (n, m) = (s.order(), s.d.cols());
    let scale = vec![1.0; n];
    Recursion { n, m, step: [s.a.data.as_slice(), &s.b.data].concat(), outputs: output_rows(s, &scale, m), scale }
}

/// How the input of a continuous-time model goes from one sample to the next one.
#[derive(Clone, Copy, PartialEq)]
enum Hold {
    /// There is no input.
    Free,
    /// It stays constant.
    Constant,
    /// Along a straight line: the changes of the inputs follow the inputs in the vector u.
    Lines,
}

/// A continuous-time model ready to be sampled, in states and inputs of sizes that do not spoil
/// the matrix exponential.
struct Continuous<'a> {
    model: &'a Ss,
    a: Vec<f64>,
    /// B divided by `units`, a power of two for each input.
    b: Vec<f64>,
    units: Vec<f64>,
    scale: Vec<f64>,
}

impl<'a> Continuous<'a> {
    fn new(s: &'a Ss) -> Continuous<'a> {
        let (n, ny, nu) = (s.order(), s.d.rows(), s.d.cols());
        // The states are balanced together with the sizes of all the inputs and outputs.
        let mut whole = Vec::with_capacity((n + 1) * (n + 1));
        for j in 0..n {
            whole.extend_from_slice(&s.a.data[j * n..(j + 1) * n]);
            whole.push(s.c.data[j * ny..(j + 1) * ny].iter().map(|v| v.abs()).sum());
        }
        whole.extend((0..n).map(|i| (0..nu).map(|j| s.b.data[i + j * n].abs()).sum::<f64>()));
        whole.push(0.0);
        let found = balance(&mut whole, n + 1);
        let scale: Vec<f64> = found[..n].iter().map(|t| t / found[n]).collect();
        let a: Vec<f64> = (0..n * n).map(|k| s.a.data[k] * (scale[k / n] / scale[k % n])).collect();
        let mut b: Vec<f64> = (0..n * nu).map(|k| s.b.data[k] / scale[k % n]).collect();
        let size = |v: &[f64]| v.iter().map(|v| v.abs()).sum::<f64>();
        let most = a.chunks_exact(n.max(1)).map(size).fold(0.0, f64::max);
        let most = if most > 0.0 { most } else { 1.0 };
        let mut units = vec![1.0; nu];
        for (column, unit) in b.chunks_exact_mut(n.max(1)).zip(&mut units) {
            let ratio = size(column) / most;
            if ratio > 1.0 {
                *unit = 2f64.powi(ratio.log2().ceil() as i32);
                column.iter_mut().for_each(|v| *v /= *unit);
            }
        }
        Continuous { model: s, a, b, units, scale }
    }

    /// The exact recursion for the step `dt`, from one matrix exponential.
    fn sampled(&self, it: &mut Interpreter, dt: f64, hold: Hold) -> R<Recursion> {
        let (n, nu) = (self.scale.len(), self.units.len());
        let m = match hold {
            Hold::Free => 0,
            Hold::Constant => nu,
            Hold::Lines => 2 * nu,
        };
        let size = n + m;
        let mut step = Vec::with_capacity(n * size);
        if n > 0 {
            // The inputs, and their changes over one step, are more states.
            let mut whole = vec![0.0; size * size];
            for (column, own) in whole.chunks_exact_mut(size).zip(self.a.chunks_exact(n).chain(self.b.chunks_exact(n))) {
                column.iter_mut().zip(own).for_each(|(o, v)| *o = v * dt);
            }
            if hold == Hold::Lines {
                (0..nu).for_each(|j| whole[(n + nu + j) * size + n + j] = 1.0);
            }
            let e = transition(it, &whole, size, 1.0)?;
            for (j, column) in e.chunks_exact(size).enumerate() {
                let unit = if j < n { 1.0 } else { self.units[(j - n) % nu] };
                step.extend(column[..n].iter().map(|v| v * unit));
            }
        }
        let mut outputs = output_rows(self.model, &self.scale, m.max(nu));
        outputs.iter_mut().for_each(|row| row.truncate(size));
        Ok(Recursion { n, m, step, outputs, scale: self.scale.clone() })
    }
}

/// The response to a step or an impulse at each input, or from an initial state.
pub(crate) fn response(it: &mut Interpreter, input: Input, m: &Ss, s: &Samples) -> R<Motion> {
    let m = simulated(m)?;
    let (n, nu) = (m.order(), m.d.cols());
    let x0 = if let Input::Initial(x0) = input { started(x0, n)? } else { Cow::Borrowed(&[][..]) };
    let mut out = Motion { y: Vec::new(), x: Vec::new() };
    let zero = vec![0.0; n];
    let one = |j: usize, value: f64| move |_: usize, u: &mut [f64]| u[j] = value;
    if m.ts != 0.0 {
        let r = discrete(&m);
        let skipped = (s.first / s.dt).round() as usize;
        match input {
            Input::Step => (0..nu).for_each(|j| r.run(&zero, one(j, 1.0), skipped, s, &mut out)),
            // A pulse of unit area.
            Input::Impulse => (0..nu).for_each(|j| r.run(&zero, |k, u| u[j] = if k == 0 { 1.0 / s.dt } else { 0.0 }, skipped, s, &mut out)),
            Input::Initial(_) => r.run(&x0, |_, _| {}, skipped, s, &mut out),
        }
        return Ok(out);
    }
    let c = Continuous::new(&m);
    let hold = if input == Input::Step { Hold::Constant } else { Hold::Free };
    let r = c.sampled(it, s.dt, hold)?;
    let start = if s.first > 0.0 { Some(c.sampled(it, s.first, hold)?) } else { None };
    // The state at the first sample, from the state and the input at t = 0.
    let begin = |x: &[f64], u: Option<usize>| -> Vec<f64> {
        let Some(r) = &start else { return x.to_vec() };
        let mut v: Vec<f64> = x.iter().zip(&r.scale).map(|(x, t)| x / t).collect();
        v.extend((0..r.m).map(|j| if Some(j) == u { 1.0 } else { 0.0 }));
        let mut next = vec![0.0; n];
        apply(&r.step, &v, &mut next);
        next.iter().zip(&r.scale).map(|(x, t)| x * t).collect()
    };
    match input {
        Input::Step => (0..nu).for_each(|j| r.run(&begin(&zero, Some(j)), one(j, 1.0), 0, s, &mut out)),
        // The impulse that a direct term adds at t = 0 is left out.
        Input::Impulse => (0..nu).for_each(|j| r.run(&begin(&m.b.data[j * n..(j + 1) * n], None), |_, _| {}, 0, s, &mut out)),
        Input::Initial(_) => r.run(&begin(&x0, None), |_, _| {}, 0, s, &mut out),
    }
    Ok(out)
}

/// The response from the state `x0` to samples of the inputs, joined by straight lines or held
/// until the next one; without a choice, by lines when the input has no jumps.
pub(crate) fn forced(it: &mut Interpreter, m: &Ss, inputs: &[&[f64]], x0: &[f64], lines: Option<bool>, s: &Samples) -> R<Motion> {
    let m = simulated(m)?;
    let x0 = started(x0, m.order())?;
    let mut out = Motion { y: Vec::new(), x: Vec::new() };
    if m.ts != 0.0 {
        discrete(&m).run(&x0, |k, u| u.iter_mut().zip(inputs).for_each(|(u, v)| *u = v[k]), 0, s, &mut out);
        return Ok(out);
    }
    let lines: Vec<bool> = inputs.iter().map(|u| lines.unwrap_or_else(|| is_smooth(u))).collect();
    let hold = if lines.contains(&true) { Hold::Lines } else { Hold::Constant };
    let r = Continuous::new(&m).sampled(it, s.dt, hold)?;
    let nu = inputs.len();
    let write = |k: usize, u: &mut [f64]| {
        for (j, v) in inputs.iter().enumerate() {
            u[j] = v[k];
            if hold == Hold::Lines {
                u[nu + j] = if lines[j] { v.get(k + 1).map_or(0.0, |w| w - v[k]) } else { 0.0 };
            }
        }
    };
    r.run(&x0, write, 0, s, &mut out);
    Ok(out)
}

// ---- over the frequencies ------------------------------------------------------------------

/// C (x I - A)^-1 B + D for many x. With A in Hessenberg form, which has a single diagonal below
/// the main one, each value takes about n^2 operations instead of n^3 (Laub, "Efficient
/// multivariable frequency response computations", IEEE Transactions on Automatic Control 26, 1981).
pub(crate) struct Sampler<'a> {
    model: &'a Ss,
    /// The number of states, without those that an algebraic equation gives.
    n: usize,
    h: Vec<C>,
    b: Vec<C>,
    /// By rows, unlike the others.
    c: Vec<C>,
    d: Vec<C>,
    /// What x, x^2 and so on add to D in an improper model.
    powers: Vec<Vec<C>>,
    /// The size of A.
    size: f64,
}

impl<'a> Sampler<'a> {
    pub fn new(m: &'a Ss) -> R<Sampler<'a>> {
        if !m.is_finite() {
            return rt("The matrices of the model must not contain NaN or Inf.");
        }
        let x = explicit(m)?;
        let mut s = if m.is_real() { Self::reduced::<f64>(m, &x.model) } else { Self::reduced::<C>(m, &x.model) };
        s.powers = x.derivatives.iter().map(entries).collect();
        Ok(s)
    }

    fn reduced<T: Num>(model: &'a Ss, m: &Ss) -> Sampler<'a> {
        let (n, ny) = (m.order(), m.d.rows());
        let (mut a, mut b, mut c) = (T::entries(&m.a), T::entries(&m.b), T::entries(&m.c));
        if n > 0 {
            let scale = balance(&mut a, n);
            b.iter_mut().enumerate().for_each(|(k, v)| *v = v.times(1.0 / scale[k % n]));
            c.iter_mut().enumerate().for_each(|(k, v)| *v = v.times(scale[k / ny]));
        }
        // From the last row up, a reflection of the states before i leaves only one entry of row
        // i to the left of the diagonal.
        for i in (2..n).rev() {
            let row: Vec<T> = (0..i).map(|j| a[i + j * n]).collect();
            let (Some((v, f)), last) = reflector(&row) else { continue };
            reflect_rows(&mut a, n, n, &v, f);
            a.chunks_exact_mut(n).for_each(|column| reflect(&mut column[..i], &v, f));
            b.chunks_exact_mut(n).for_each(|column| reflect(&mut column[..i], &v, f));
            reflect_rows(&mut c, ny, ny, &v, f);
            (0..i - 1).for_each(|j| a[i + j * n] = T::ZERO);
            a[i + (i - 1) * n] = last;
        }
        let complex = |v: Vec<T>| v.into_iter().map(Num::complex).collect::<Vec<C>>();
        let size = a.iter().fold(0.0, |s: f64, v| s.max(v.abs()));
        let rows = (0..ny).flat_map(|i| (0..n).map(move |j| i + j * ny)).map(|k| c[k].complex()).collect();
        Sampler { model, n, h: complex(a), b: complex(b), c: rows, d: entries(&m.d), powers: Vec::new(), size }
    }

    /// The value of every channel (`i + j * ny`) at `x`, which may be infinite.
    pub fn at(&self, x: C) -> R<Vec<C>> {
        let n = self.n;
        if !x.abs().is_finite() && !self.powers.is_empty() {
            return Ok(entries(&value_at(self.model, x)?));
        }
        if !x.abs().is_finite() || (n == 0 && self.powers.is_empty()) {
            return Ok(self.d.clone());
        }
        let mut direct = self.d.clone();
        let mut power = x;
        for more in &self.powers {
            direct.iter_mut().zip(more).for_each(|(d, v)| *d = d.add(v.mul(power)));
            power = power.mul(x);
        }
        if n == 0 {
            return Ok(direct);
        }
        match self.states(x) {
            Some(states) => {
                let value = |row: &[C], x: &[C]| row.iter().zip(x).fold(ZERO, |s, (c, x)| s.add(c.mul(*x)));
                let values = states.chunks_exact(n).flat_map(|x| self.c.chunks_exact(n).map(move |row| value(row, x)));
                Ok(values.zip(direct).map(|(v, d)| v.add(d)).collect())
            }
            // On a pole, or so near that only the factors can tell.
            None => Ok(entries(&value_at(self.model, x)?)),
        }
    }

    /// (x I - H)^-1 B by elimination with row exchanges, or `None` when a pivot is only rounding.
    fn states(&self, x: C) -> Option<Vec<C>> {
        let n = self.n;
        let size = |v: C| v.re.abs() + v.im.abs();
        let least = n as f64 * f64::EPSILON * self.size.max(size(x));
        // For each step, whether the rows k and k+1 change places, and the multiple of the first
        // that is then taken off the second.
        let mut steps: Vec<(bool, C)> = Vec::with_capacity(n);
        let forward = |steps: &[(bool, C)], v: &mut [C]| {
            for (k, &(swap, f)) in steps.iter().enumerate() {
                if swap {
                    v.swap(k, k + 1);
                }
                v[k + 1] = v[k + 1].sub(f.mul(v[k]));
            }
        };
        let mut u = vec![ZERO; n * n];
        for j in 0..n {
            let column = &mut u[j * n..(j + 1) * n];
            let filled = (j + 2).min(n);
            column[..filled].iter_mut().zip(&self.h[j * n..]).for_each(|(o, h)| *o = ZERO.sub(*h));
            column[j] = column[j].add(x);
            forward(&steps, column);
            if j + 1 < n {
                let swap = size(column[j + 1]) > size(column[j]);
                if swap {
                    column.swap(j, j + 1);
                }
                if size(column[j]) <= least {
                    return None;
                }
                steps.push((swap, column[j + 1].div(column[j])));
            } else if size(column[j]) <= least {
                return None;
            }
        }
        // The reciprocals of the pivots are shared by all the inputs.
        let pivots: Vec<C> = (0..n).map(|j| ONE.div(u[j * (n + 1)])).collect();
        let mut states = self.b.clone();
        for v in states.chunks_exact_mut(n) {
            forward(&steps, v);
            for j in (0..n).rev() {
                let s = v[j].mul(pivots[j]);
                v[j] = s;
                v[..j].iter_mut().zip(&u[j * n..]).for_each(|(v, u)| *v = v.sub(u.mul(s)));
            }
        }
        Some(states)
    }
}
