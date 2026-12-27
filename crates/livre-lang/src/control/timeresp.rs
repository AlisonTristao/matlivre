//! Time responses: `step`, `impulse`, `lsim` and `stepinfo`.
//!
//! A continuous-time channel is realized in state space and sampled exactly: one matrix
//! exponential gives the transition over a time step, which is then applied sample after sample.
//! A discrete-time channel is run as its difference equation.

use super::analysis::{continuous, dc_gain, factored_dc_gain, is_stable, poles, zpk_poles};
use super::class::{is_model, model_from};
use super::convert::to_tf;
use super::model::{is_zero, period, Model, Tf, Zpk};
use super::plots;
use crate::builtins::{one, Ret};
use crate::class::Object;
use crate::cplx::C;
use crate::error::{rt, LangError};
use crate::interp::Interpreter;
use crate::signal::poly::real_col;
use crate::value::*;

pub const NAMES: &[&str] = &["stepinfo"];
/// The methods implemented here.
pub(crate) const METHODS: &[&str] = &["step", "impulse", "lsim"];

type R<T> = Result<T, LangError>;

/// The most samples an automatic time vector has.
const MOST_SAMPLES: f64 = 10_000.0;

/// One system to simulate, with the line style it is drawn with.
pub(crate) struct Entry {
    pub model: Tf,
    /// The factors of `model` when they are known, because it was given as a zpk.
    pub factors: Option<Zpk>,
    pub style: Option<Value>,
}

impl Entry {
    /// The model in an object for which `is_model` holds.
    pub fn new(o: &Object) -> R<Entry> {
        Ok(match model_from(o)? {
            Model::Tf(model) => Entry { model, factors: None, style: None },
            Model::Zpk(m) => Entry { model: to_tf(&m)?, factors: Some(m), style: None },
            Model::Ss(_) => return rt("The responses of ss models are not supported yet."),
        })
    }

    pub fn poles(&self) -> R<Vec<C>> {
        self.factors.as_ref().map_or_else(|| poles(&self.model), |m| Ok(zpk_poles(m)))
    }

    /// The gain of channel `k` for a constant input.
    pub fn dc_gain(&self, k: usize) -> C {
        match &self.factors {
            Some(m) => factored_dc_gain(&m.z[k], &m.p[k], m.k[k], m.ts),
            None => dc_gain(&self.model.num[k], &self.model.den[k], self.model.ts),
        }
    }
}

/// The samples of a response: `y[i + j * ny]` is output i for input j.
pub(crate) struct Response {
    pub t: Vec<f64>,
    pub y: Vec<Vec<f64>>,
}

pub fn call(it: &mut Interpreter, _name: &str, a: &[Value], nargout: usize) -> Ret {
    if nargout > 1 {
        return rt("Too many output arguments.");
    }
    one(stepinfo(it, a)?)
}

pub(crate) fn method(it: &mut Interpreter, which: &str, a: &[Value], nargout: usize) -> R<Vec<Value>> {
    let (entries, rest) = systems(a)?;
    if nargout > 0 && entries.len() > 1 {
        return rt("With output arguments, only one model can be simulated.");
    }
    if which == "lsim" {
        return lsim(it, &entries, rest, nargout);
    }
    let input = if which == "step" { Input::Step } else { Input::Impulse };
    let span = match rest {
        [] => Span::Auto,
        [t] => span(t)?,
        _ => return rt("Only one time argument can follow the models. Other options are not supported yet."),
    };
    // The poles choose the times and tell a plot which responses settle.
    let needed = nargout == 0 || !matches!(span, Span::Samples(..));
    let poles = entries.iter().map(|e| if needed { e.poles() } else { Ok(Vec::new()) }).collect::<R<Vec<_>>>()?;
    // Every system of a plot runs to the same final time.
    let span = match span {
        Span::Auto => Span::To(0.0, entries.iter().zip(&poles).map(|(e, p)| horizon(p, e.model.ts, 0.005)).fold(0.0, f64::max)),
        s => s,
    };
    let mut responses = Vec::with_capacity(entries.len());
    for (e, p) in entries.iter().zip(&poles) {
        responses.push(respond(it, input, &e.model, p, &span)?);
    }
    if nargout == 0 {
        plots::responses(it, input, &entries, &poles, &responses)?;
        return Ok(Vec::new());
    }
    let (ny, nu) = (entries[0].model.ny, entries[0].model.nu);
    let r = responses.remove(0);
    let dims = vec![r.t.len(), ny, nu];
    // The states only exist for state-space models.
    Ok(vec![Value::Num(Matrix::from_dims(dims, r.y.concat())), real_col(r.t), Value::empty()])
}

/// The models, each with an optional line style, at the start of the arguments.
pub(crate) fn systems(a: &[Value]) -> R<(Vec<Entry>, &[Value])> {
    let mut entries: Vec<Entry> = Vec::new();
    let mut at = 0;
    while let Some(v) = a.get(at) {
        match v {
            Value::Object(o) if is_model(o) => entries.push(Entry::new(o)?),
            v if v.is_text() && entries.last().is_some_and(|e| e.style.is_none()) => entries.last_mut().unwrap().style = Some(v.clone()),
            _ => break,
        }
        at += 1;
    }
    let Some(first) = entries.first() else {
        return rt("The first argument must be a tf or zpk model.");
    };
    if entries.iter().any(|e| (e.model.ny, e.model.nu) != (first.model.ny, first.model.nu)) {
        return rt("The models must have the same numbers of outputs and inputs.");
    }
    Ok((entries, &a[at..]))
}

// ---- time ----------------------------------------------------------------------------------

/// The input that is applied.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Input {
    Step,
    Impulse,
}

/// The times of a response.
enum Span {
    Auto,
    /// From the time the input is applied to the final time, with an automatic step.
    To(f64, f64),
    /// First sample, step and number of samples; the input is applied at t = 0.
    Samples(f64, f64, usize),
}

fn span(v: &Value) -> R<Span> {
    let t = times(v)?;
    match t.as_slice() {
        [] => Ok(Span::Auto),
        [last] if *last > 0.0 => Ok(Span::To(0.0, *last)),
        [first, last] if *first >= 0.0 && last > first => Ok(Span::To(*first, *last)),
        [_] | [_, _] => rt("The final time must be positive and after the initial one."),
        t if t[0] < 0.0 => rt("The times must not be negative."),
        t => Ok(Span::Samples(t[0], spacing(t)?, t.len())),
    }
}

fn times(v: &Value) -> R<Vec<f64>> {
    match v {
        Value::Num(m) if m.kind != Kind::Char && !m.is_complex() && (m.is_empty() || m.is_vector()) && m.data.iter().all(|x| x.is_finite()) => Ok(m.data.clone()),
        _ => rt("The time must be a real vector."),
    }
}

/// The step of an evenly spaced time vector.
fn spacing(t: &[f64]) -> R<f64> {
    let dt = (t[t.len() - 1] - t[0]) / (t.len() - 1) as f64;
    let tolerance = 1e-3 * dt.abs() + 8.0 * f64::EPSILON * t[t.len() - 1].abs();
    if dt <= 0.0 || t.windows(2).any(|w| (w[1] - w[0] - dt).abs() > tolerance) {
        return rt("The time vector must be increasing and evenly spaced.");
    }
    Ok(dt)
}

/// How long it takes until what is left of the transients is about `level`, or until an unstable
/// response has grown a thousandfold.
fn horizon(poles: &[C], ts: f64, level: f64) -> f64 {
    // A pole at z = 0 vanishes at once.
    let poles: Vec<C> = poles.iter().filter(|p| ts == 0.0 || !is_zero(p)).map(|p| continuous(*p, ts)).collect();
    let fastest = poles.iter().map(|p| p.abs()).fold(0.0, f64::max);
    let still = |p: &C| p.re.abs() <= 1e-7 * fastest;
    let growth = poles.iter().filter(|p| !still(p)).map(|p| p.re).fold(0.0, f64::max);
    let mut last = 0.0f64;
    if growth > 0.0 {
        last = 1000f64.ln() / growth;
    } else {
        for p in poles.iter().filter(|p| !still(p)) {
            // Poles that decay alike make a response last longer.
            let alike = poles.iter().filter(|q| !still(q) && q.re >= 1.5 * p.re).count();
            last = last.max((alike as f64 - 1.0 - level.ln()) / -p.re);
        }
        for p in poles.iter().filter(|p| still(p) && p.abs() > 1e-7 * fastest) {
            last = last.max(10.0 * std::f64::consts::TAU / p.abs());
        }
    }
    match (last > 0.0, ts == 0.0) {
        (true, true) => last,
        (true, false) => last.max(10.0 * period(ts)),
        // Integrators and gains have no time scale of their own.
        (false, true) => if poles.is_empty() { 1.0 } else { 10.0 },
        (false, false) => 10.0 * period(ts),
    }
}

/// The step that shows the oscillations and the start of the response up to `last`.
fn resolution(poles: &[C], last: f64) -> f64 {
    let turns = poles.iter().map(|p| p.im.abs()).fold(0.0, f64::max);
    let fine = if turns > 0.0 { std::f64::consts::TAU / turns / 40.0 } else { f64::INFINITY };
    fine.min(last / 200.0).max(last / MOST_SAMPLES)
}

// ---- simulation ----------------------------------------------------------------------------

/// The response of a model; its poles only matter when the step is automatic.
fn respond(it: &mut Interpreter, input: Input, m: &Tf, poles: &[C], span: &Span) -> R<Response> {
    let (start, first, dt, count) = match *span {
        Span::Samples(first, dt, count) => {
            check_period(m, dt)?;
            (0.0, first, dt, count)
        }
        Span::To(start, last) => {
            let dt = if m.ts == 0.0 { resolution(poles, last - start) } else { period(m.ts) };
            let count = if m.ts == 0.0 { ((last - start) / dt).round() } else { ((last - start) / dt * (1.0 + 1e-12)).floor() };
            // A continuous response ends exactly at the final time.
            (start, 0.0, if m.ts == 0.0 { (last - start) / count } else { dt }, count as usize + 1)
        }
        Span::Auto => unreachable!("replaced by a final time"),
    };
    let mut y = Vec::with_capacity(m.num.len());
    for (n, d) in m.num.iter().zip(&m.den) {
        let (b, a) = proper(n, d)?;
        y.push(if m.ts == 0.0 {
            free_response(it, input, &b, &a, first, dt, count)?
        } else {
            let skipped = (first / dt).round() as usize;
            let mut u = vec![if input == Input::Step { 1.0 } else { 0.0 }; skipped + count];
            if input == Input::Impulse {
                // A pulse of unit area.
                u[0] = 1.0 / dt;
            }
            recursion(&b, &a, u).split_off(skipped)
        });
    }
    Ok(Response { t: (0..count).map(|k| start + first + k as f64 * dt).collect(), y })
}

fn check_period(m: &Tf, dt: f64) -> R<()> {
    if m.ts > 0.0 && (dt - m.ts).abs() > 1e-6 * m.ts {
        return rt("The step of the time vector must be the sample time of the discrete-time model.");
    }
    Ok(())
}

/// The real coefficients of a channel, with the denominator starting at 1.
fn proper(n: &[C], d: &[C]) -> R<(Vec<f64>, Vec<f64>)> {
    if is_zero(&d[0]) {
        return rt("The time response of a model with more zeros than poles cannot be simulated.");
    }
    if n.iter().chain(d).any(|c| c.im != 0.0) {
        return rt("The time response of a model with complex coefficients is not supported yet.");
    }
    let over = |p: &[C]| p.iter().map(|c| c.re / d[0].re).collect();
    Ok((over(n), over(d)))
}

/// The difference equation of a discrete-time channel.
fn recursion(b: &[f64], a: &[f64], mut u: Vec<f64>) -> Vec<f64> {
    let n = a.len() - 1;
    // The transposed direct form; the last entry of the state stays 0.
    let mut state = vec![0.0; n + 1];
    for v in &mut u {
        let input = *v;
        let output = b[0] * input + state[0];
        for k in 1..=n {
            state[k - 1] = b[k] * input + state[k] - a[k] * output;
        }
        *v = output;
    }
    u
}

/// The companion form of a channel, by columns: x' = A x + e1 r u, y = c x + d u. Measuring time
/// in units of 1/r keeps the entries of the companion matrix at 1 or less.
struct Companion {
    n: usize,
    a: Vec<f64>,
    r: f64,
    c: Vec<f64>,
    d: f64,
}

fn companion(b: &[f64], a: &[f64]) -> Companion {
    let n = a.len() - 1;
    let r = (1..=n).map(|k| a[k].abs().powf(1.0 / k as f64)).fold(0.0, f64::max);
    let r = if r > 0.0 { r } else { 1.0 };
    let mut m = vec![0.0; n * n];
    let mut c = Vec::with_capacity(n);
    for k in 1..=n {
        let scale = r.powi(k as i32);
        m[(k - 1) * n] = -a[k] / scale * r;
        if k < n {
            m[(k - 1) * n + k] = r;
        }
        c.push((b[k] - a[k] * b[0]) / scale);
    }
    Companion { n, a: m, r, c, d: b[0] }
}

/// The transition matrix e^(M t) of an n-by-n matrix M stored by columns.
fn transition(it: &mut Interpreter, m: &[f64], n: usize, t: f64) -> R<Vec<f64>> {
    let scaled = Matrix::new(n, n, m.iter().map(|v| v * t).collect());
    let e = it.call_function("expm", vec![Value::Num(scaled)], 1)?;
    Ok(e.into_iter().next().unwrap_or_else(Value::empty).to_matrix()?.data)
}

/// `out = m * x`, for a matrix stored by columns.
fn apply(m: &[f64], x: &[f64], out: &mut [f64]) {
    let n = out.len();
    out.fill(0.0);
    for (column, &v) in m.chunks_exact(n).zip(x) {
        for (o, &e) in out.iter_mut().zip(column) {
            *o += e * v;
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The step response, whose constant input is one more state, or the impulse response, which
/// starts at x = b. The impulse that a direct term adds at t = 0 is left out.
fn free_response(it: &mut Interpreter, input: Input, b: &[f64], a: &[f64], first: f64, dt: f64, count: usize) -> R<Vec<f64>> {
    let s = companion(b, a);
    let n = s.n;
    let (size, m, mut x, c) = match input {
        _ if n == 0 => return Ok(vec![if input == Input::Step { s.d } else { 0.0 }; count]),
        Input::Impulse => {
            let mut x = vec![0.0; n];
            x[0] = s.r;
            (n, s.a, x, s.c)
        }
        Input::Step => {
            let size = n + 1;
            let mut m = vec![0.0; size * size];
            for j in 0..n {
                m[j * size..j * size + n].copy_from_slice(&s.a[j * n..(j + 1) * n]);
            }
            m[n * size] = s.r;
            let mut x = vec![0.0; size];
            x[n] = 1.0;
            (size, m, x, [s.c, vec![s.d]].concat())
        }
    };
    let mut next = vec![0.0; size];
    if first > 0.0 {
        apply(&transition(it, &m, size, first)?, &x, &mut next);
        std::mem::swap(&mut x, &mut next);
    }
    let e = transition(it, &m, size, dt)?;
    let mut y = Vec::with_capacity(count);
    for _ in 0..count {
        y.push(dot(&c, &x));
        apply(&e, &x, &mut next);
        std::mem::swap(&mut x, &mut next);
    }
    Ok(y)
}

/// The response to samples of any input, joined by straight lines or held until the next one.
fn forced_response(it: &mut Interpreter, b: &[f64], a: &[f64], u: &[f64], dt: f64, lines: bool) -> R<Vec<f64>> {
    let s = companion(b, a);
    let n = s.n;
    if n == 0 {
        return Ok(u.iter().map(|v| s.d * v).collect());
    }
    // The input and its change over one step are two more states.
    let size = n + 2;
    let mut m = vec![0.0; size * size];
    for j in 0..n {
        for i in 0..n {
            m[j * size + i] = s.a[j * n + i] * dt;
        }
    }
    m[n * size] = s.r * dt;
    m[(n + 1) * size + n] = 1.0;
    let e = transition(it, &m, size, 1.0)?;
    let mut x = vec![0.0; size];
    let mut next = vec![0.0; size];
    let mut y = Vec::with_capacity(u.len());
    for (k, &v) in u.iter().enumerate() {
        x[n] = v;
        x[n + 1] = if lines { u.get(k + 1).map_or(0.0, |w| w - v) } else { 0.0 };
        y.push(dot(&s.c, &x[..n]) + s.d * v);
        apply(&e, &x, &mut next);
        std::mem::swap(&mut x, &mut next);
    }
    Ok(y)
}

/// `[y,t] = lsim(G,u,t)`, with 'zoh' or 'foh' to say how the input goes between its samples.
fn lsim(it: &mut Interpreter, entries: &[Entry], rest: &[Value], nargout: usize) -> R<Vec<Value>> {
    let (u, t, options) = match rest {
        [Value::Num(u), t, options @ ..] => (u, times(t)?, options),
        _ => return rt("lsim needs the input signal and the time vector."),
    };
    let mut lines = None;
    for o in options {
        match o {
            o if o.is_text() => match o.text()?.to_lowercase().as_str() {
                "foh" => lines = Some(true),
                "zoh" => lines = Some(false),
                other => return rt(format!("'{other}' is not a method of lsim. Use 'zoh' or 'foh'.")),
            },
            Value::Num(x0) if x0.is_empty() => {}
            _ => return rt("Initial states need a state-space model."),
        }
    }
    let (ny, nu) = (entries[0].model.ny, entries[0].model.nu);
    let count = t.len();
    let u = if nu == 1 && u.is_vector() { Matrix::col(u.data.clone()) } else { u.clone() };
    if count < 2 {
        return rt("The time vector must have at least two samples.");
    }
    if u.is_complex() || !u.is_2d() || (u.rows(), u.cols()) != (count, nu) {
        return rt("The input must be real, with one row per time and one column per input of the model.");
    }
    let dt = spacing(&t)?;
    let inputs: Vec<&[f64]> = u.data.chunks_exact(count).collect();
    let mut responses = Vec::with_capacity(entries.len());
    for Entry { model: m, .. } in entries {
        check_period(m, dt)?;
        let mut y = vec![vec![0.0; count]; ny];
        for (k, (n, d)) in m.num.iter().zip(&m.den).enumerate() {
            let (b, a) = proper(n, d)?;
            let u = inputs[k / ny];
            let part = if m.ts == 0.0 { forced_response(it, &b, &a, u, dt, lines.unwrap_or_else(|| is_smooth(u)))? } else { recursion(&b, &a, u.to_vec()) };
            y[k % ny].iter_mut().zip(part).for_each(|(sum, v)| *sum += v);
        }
        responses.push(Response { t: t.clone(), y });
    }
    if nargout == 0 {
        plots::simulation(it, entries, &responses, &inputs)?;
        return Ok(Vec::new());
    }
    let r = responses.remove(0);
    Ok(vec![Value::Num(Matrix::new(count, ny, r.y.concat())), real_col(r.t), Value::empty()])
}

/// Whether the input has no jumps: no step takes most of its range.
fn is_smooth(u: &[f64]) -> bool {
    let (low, high) = u.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| (l.min(v), h.max(v)));
    u.windows(2).all(|w| (w[1] - w[0]).abs() <= 0.75 * (high - low))
}

// ---- stepinfo ------------------------------------------------------------------------------

const FIELDS: [&str; 9] = ["RiseTime", "TransientTime", "SettlingTime", "SettlingMin", "SettlingMax", "Overshoot", "Undershoot", "Peak", "PeakTime"];

/// The limits that define the characteristics.
struct Limits {
    settling: f64,
    rise: (f64, f64),
}

/// `stepinfo(G)`, `stepinfo(y,t)`, `stepinfo(y,t,yfinal)` and `stepinfo(y,t,yfinal,yinit)`.
fn stepinfo(it: &mut Interpreter, a: &[Value]) -> R<Value> {
    let at = a.iter().position(|v| v.is_text()).unwrap_or(a.len());
    let (data, options) = a.split_at(at);
    let limits = limits(options)?;
    let mut table = Vec::new();
    let (ny, nu);
    match data {
        [Value::Object(o)] if is_model(o) => {
            let e = Entry::new(o)?;
            let m = &e.model;
            (ny, nu) = (m.ny, m.nu);
            let p = e.poles()?;
            if is_stable(&p, m.ts) {
                // Far enough for the smallest error that is asked about.
                let last = horizon(&p, m.ts, limits.settling.clamp(1e-10, 0.02) / 100.0);
                let span = if m.ts == 0.0 {
                    // Finer than a plot, because the peak is read off the samples.
                    let dt = (resolution(&p, last) / 8.0).max(last / (2.0 * MOST_SAMPLES));
                    Span::Samples(0.0, dt, (last / dt).ceil() as usize + 1)
                } else {
                    Span::To(0.0, last)
                };
                let r = respond(it, Input::Step, m, &p, &span)?;
                for (k, y) in r.y.iter().enumerate() {
                    let last = e.dc_gain(k).re;
                    table.push(characteristics(&r.t, y, 0.0, last, &limits, m.ts == 0.0));
                }
            } else {
                let (nan, inf) = (f64::NAN, f64::INFINITY);
                table = vec![[nan, nan, nan, nan, nan, nan, nan, inf, inf]; ny * nu];
            }
        }
        [Value::Num(y), t, levels @ ..] if levels.len() <= 2 => {
            let t = times(t)?;
            let y = if y.is_vector() { Matrix::col(y.data.clone()) } else { y.clone() };
            if t.is_empty() || y.is_complex() || y.rows() != t.len() {
                return rt("The response must be real, with one row per time.");
            }
            (ny, nu) = (y.dims[1], y.dims.get(2).copied().unwrap_or(1));
            let level = |i: usize, k: usize| -> R<Option<f64>> {
                let Some(v) = levels.get(i) else { return Ok(None) };
                match v.to_matrix()? {
                    m if m.is_empty() => Ok(None),
                    m if m.is_scalar() => Ok(Some(m.data[0])),
                    m if m.numel() == ny * nu => Ok(Some(m.data[k])),
                    _ => rt("The initial and final values must have one entry per channel."),
                }
            };
            for (k, y) in y.data.chunks_exact(t.len()).enumerate() {
                let last = level(0, k)?.unwrap_or(y[y.len() - 1]);
                table.push(characteristics(&t, y, level(1, k)?.unwrap_or(0.0), last, &limits, true));
            }
        }
        _ => return rt("stepinfo needs a tf or zpk model, or a response and its time vector."),
    }
    let mut s = StructArray::empty_with(FIELDS.iter().map(|f| f.to_string()).collect());
    s.dims = vec![ny, nu];
    s.elems = table.into_iter().map(|row| row.into_iter().map(Value::num).collect()).collect();
    Ok(Value::Struct(s))
}

fn limits(options: &[Value]) -> R<Limits> {
    let mut l = Limits { settling: 0.02, rise: (0.1, 0.9) };
    if options.len() % 2 != 0 {
        return rt("Options must come in pairs of name and value.");
    }
    for p in options.chunks(2) {
        let v = p[1].to_matrix()?;
        match (p[0].text()?.to_lowercase().as_str(), v.data.as_slice()) {
            ("settlingtimethreshold", &[x]) if x > 0.0 && x < 1.0 => l.settling = x,
            ("risetimelimits" | "risetimethreshold", &[low, high]) if 0.0 <= low && low < high && high <= 1.0 => l.rise = (low, high),
            ("settlingtimethreshold", _) => return rt("The settling time threshold must be a number between 0 and 1."),
            ("risetimelimits" | "risetimethreshold", _) => return rt("The rise time limits must be two increasing numbers between 0 and 1."),
            _ => return rt(format!("stepinfo has no option '{}'.", p[0].text()?)),
        }
    }
    Ok(l)
}

/// The characteristics in the order of `FIELDS`. Between the samples of a continuous response the
/// crossing times are interpolated.
fn characteristics(t: &[f64], y: &[f64], from: f64, to: f64, l: &Limits, between: bool) -> [f64; 9] {
    let part = |v: f64| (v - from) / (to - from);
    let crossing = |i: usize, before: f64, after: f64, level: f64| {
        if i == 0 || !between || after == before { t[i] } else { t[i - 1] + (t[i] - t[i - 1]) * (level - before) / (after - before) }
    };
    let reaches = |level: f64| {
        let i = y.iter().position(|&v| part(v) >= level)?;
        Some((i, crossing(i, if i > 0 { part(y[i - 1]) } else { 0.0 }, part(y[i]), level)))
    };
    // The time after which the error stays within `most`.
    let error = |i: usize| (y[i] - to).abs();
    let settles = |most: f64| match (0..y.len()).rev().find(|&i| !(error(i) <= most)) {
        None => t[0],
        Some(i) if i + 1 == y.len() => f64::NAN,
        Some(i) => crossing(i + 1, error(i), error(i + 1), most),
    };
    let risen = reaches(l.rise.1);
    let rise = match (reaches(l.rise.0), risen) {
        (Some((_, a)), Some((_, b))) => b - a,
        _ => f64::NAN,
    };
    let after = risen.map_or(&y[..0], |(i, _)| &y[i..]);
    let extreme = |v: &[f64], f: fn(f64, f64) -> f64| v.iter().copied().reduce(f).unwrap_or(f64::NAN);
    let parts: Vec<f64> = y.iter().map(|&v| part(v)).collect();
    let peak = (0..y.len()).fold(0, |best, i| if (y[i] - from).abs() > (y[best] - from).abs() { i } else { best });
    let largest = (0..y.len()).map(error).fold(0.0, f64::max);
    [
        rise,
        settles(l.settling * largest),
        settles(l.settling * (to - from).abs()),
        extreme(after, f64::min),
        extreme(after, f64::max),
        (100.0 * (extreme(&parts, f64::max) - 1.0)).max(0.0),
        (-100.0 * extreme(&parts, f64::min)).max(0.0),
        (y[peak] - from).abs(),
        t[peak],
    ]
}
