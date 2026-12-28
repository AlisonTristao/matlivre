//! Time responses: `step`, `impulse`, `initial`, `lsim` and `stepinfo`.
//!
//! A continuous-time channel is realized in state space and sampled exactly: one matrix
//! exponential gives the transition over a time step, which is then applied sample after sample.
//! A discrete-time channel is run as its difference equation. An ss is simulated as a whole, by
//! `ss_responses`.

use super::analysis::{all_poles, continuous, dc_gain, factored_dc_gain, is_stable};
use super::class::{entries, is_model, model_from};
use super::convert::to_tf;
use super::errors;
use super::freqresp::Channel;
use super::model::{is_zero, period, Model, Tf};
use super::plots;
use super::ss_responses::{forced, response, Samples};
use super::statespace;
use crate::builtins::{one, Ret};
use crate::class::Object;
use crate::cplx::C;
use crate::error::{rt, rt_id, LangError};
use crate::interp::Interpreter;
use crate::signal::poly::real_col;
use crate::value::*;
use std::f64::consts::PI;

pub const NAMES: &[&str] = &["stepinfo"];
/// The methods implemented here.
pub(crate) const METHODS: &[&str] = &["step", "impulse", "initial", "lsim"];

type R<T> = Result<T, LangError>;

/// The most samples a continuous response has at automatic times.
const MOST_SAMPLES: f64 = 100_000.0;

/// One system to simulate, with the line style it is drawn with.
pub(crate) struct Entry {
    pub model: Model,
    pub style: Option<Value>,
}

impl Entry {
    /// The model in an object for which `is_model` holds.
    pub fn new(o: &Object) -> R<Entry> {
        Ok(Entry { model: model_from(o)?, style: None })
    }

    pub fn poles(&self) -> R<Vec<C>> {
        all_poles(&self.model)
    }

    /// The gain of every channel for a constant input.
    pub fn dc_gains(&self) -> R<Vec<C>> {
        Ok(match &self.model {
            Model::Tf(m) => m.num.iter().zip(&m.den).map(|(n, d)| dc_gain(n, d, m.ts)).collect(),
            Model::Zpk(m) => m.z.iter().zip(&m.p).zip(&m.k).map(|((z, p), k)| factored_dc_gain(z, p, *k, m.ts)).collect(),
            Model::Ss(m) => entries(&statespace::dc_gain(m)?),
        })
    }
}

/// The samples of a response: `y[i + j * ny]` is output i for input j.
pub(crate) struct Response {
    pub t: Vec<f64>,
    pub y: Vec<Vec<f64>>,
    /// The states of an ss by columns, one matrix after the other for each input, if asked for.
    pub x: Vec<f64>,
}

pub fn call(it: &mut Interpreter, _name: &str, a: &[Value], nargout: usize) -> Ret {
    if nargout > 1 {
        return rt("Too many output arguments.");
    }
    one(stepinfo(it, a)?)
}

pub(crate) fn method(it: &mut Interpreter, which: &str, a: &[Value], nargout: usize) -> R<Vec<Value>> {
    let (entries, rest) = systems(a, which != "initial")?;
    if nargout > 0 && entries.len() > 1 {
        return errors::one_model(which);
    }
    if which == "lsim" {
        return lsim(it, &entries, rest, nargout);
    }
    let (x0, rest) = match rest {
        [x0, rest @ ..] if which == "initial" => (initial_state(x0, &entries)?, rest),
        [] if which == "initial" => return rt_id("Control:analysis:rfinputs04", "The initial condition XINIT is required for simulating the unforced response of a linear system."),
        rest => (Vec::new(), rest),
    };
    let input = match which {
        "step" => Input::Step,
        "impulse" => Input::Impulse,
        _ => Input::Initial(&x0),
    };
    let span = match rest {
        [] => Span::Auto,
        [t] => span(t)?,
        _ => return rt("Only one time argument can follow the models. Other options are not supported yet."),
    };
    // The poles choose the times and tell a plot which responses settle.
    let needed = nargout == 0 || !matches!(span, Span::Samples(..));
    let poles = entries.iter().map(|e| if needed { e.poles() } else { Ok(Vec::new()) }).collect::<R<Vec<_>>>()?;
    let given = matches!(span, Span::Samples(..));
    let steps = entries.iter().zip(&poles).map(|(e, p)| if given { Ok(0.0) } else { resolution(e, p, input) }).collect::<R<Vec<_>>>()?;
    let span = match span {
        Span::Auto => {
            // A plot ends sooner than the outputs when a response grows, to show how it starts.
            let growth = if nargout == 0 { 1e3 } else { 1e25 };
            let ends = entries.iter().zip(&poles).filter_map(|(e, p)| horizon(p, e.model.ts(), 0.003, growth));
            let last = ends.reduce(f64::max).unwrap_or_else(|| poles.iter().map(|p| span_without_scale(p, input)).fold(0.0, f64::max));
            // Every system of a plot runs to the same final time; one alone keeps its own step.
            if let ([e], [dt]) = (entries.as_slice(), steps.as_slice()) { regular(last, *dt, e.model.ts()) } else { Span::To(0.0, last) }
        }
        s => s,
    };
    let mut responses = Vec::with_capacity(entries.len());
    for (e, dt) in entries.iter().zip(steps) {
        responses.push(respond(it, input, &e.model, dt, &span, nargout > 2)?);
    }
    if nargout == 0 {
        plots::responses(it, input, &entries, &poles, &responses)?;
        return Ok(Vec::new());
    }
    let (ny, nu) = entries[0].model.size();
    let nu = if which == "initial" { 1 } else { nu };
    let r = responses.remove(0);
    let (count, y) = (r.t.len(), r.y.concat());
    let x = states_of(&entries[0], r.x, count, nu);
    Ok(vec![Value::Num(Matrix::from_dims(vec![count, ny, nu], y)), real_col(r.t), x])
}

/// The states as an output; they only exist for state-space models.
fn states_of(e: &Entry, x: Vec<f64>, count: usize, pages: usize) -> Value {
    match &e.model {
        Model::Ss(m) if x.len() == count * m.order() * pages => Value::Num(Matrix::from_dims(vec![count, m.order(), pages], x)),
        _ => Value::empty(),
    }
}

/// The initial state that is given for all the models.
fn initial_state(v: &Value, entries: &[Entry]) -> R<Vec<f64>> {
    if entries.iter().any(|e| !matches!(e.model, Model::Ss(_))) {
        return rt_id("Control:analysis:utCheckComputability1", "Initial condition responses are only supported for state-space models.");
    }
    match v {
        Value::Num(m) if m.kind != Kind::Char && !m.is_complex() && (m.is_empty() || m.is_vector()) && entries.iter().all(|e| e.model.order() == m.numel()) => Ok(m.data.clone()),
        _ => rt_id("Control:analysis:timeresp1", "The length of the initial condition XINIT must match the number of states."),
    }
}

/// The models, each with an optional line style, at the start of the arguments. They must have the
/// same outputs, and also the same inputs if `inputs` says that those matter.
pub(crate) fn systems(a: &[Value], inputs: bool) -> R<(Vec<Entry>, &[Value])> {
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
        return rt("The first argument must be a tf, zpk or ss model.");
    };
    let (ny, nu) = first.model.size();
    if entries.iter().any(|e| e.model.size().0 != ny || (inputs && e.model.size().1 != nu)) {
        return rt("The models must have the same numbers of outputs and inputs.");
    }
    Ok((entries, &a[at..]))
}

// ---- time ----------------------------------------------------------------------------------

/// What sets the model in motion.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Input<'a> {
    Step,
    Impulse,
    /// The state at t = 0, without any input.
    Initial(&'a [f64]),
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
        [_] | [_, _] => rt_id("Control:analysis:rfinputs13", "In time response commands, the final time must be a positive scalar."),
        t if t[0] < 0.0 => wrong_times(),
        t => Ok(Span::Samples(t[0], spacing(t)?, t.len())),
    }
}

fn times(v: &Value) -> R<Vec<f64>> {
    match v {
        Value::Num(m) if m.kind != Kind::Char && !m.is_complex() && (m.is_empty() || m.is_vector()) && m.data.iter().all(|x| x.is_finite()) => Ok(m.data.clone()),
        _ => wrong_times(),
    }
}

fn wrong_times<T>() -> R<T> {
    let text = "In time response commands, the time vector must be real, finite, and must contain monotonically increasing and evenly spaced time samples.";
    rt_id("Control:analysis:rfinputs14", text)
}

/// The step of an evenly spaced time vector.
fn spacing(t: &[f64]) -> R<f64> {
    let dt = (t[t.len() - 1] - t[0]) / (t.len() - 1) as f64;
    let tolerance = 1e-3 * dt.abs() + 8.0 * f64::EPSILON * t[t.len() - 1].abs();
    if dt <= 0.0 || t.windows(2).any(|w| (w[1] - w[0] - dt).abs() > tolerance) {
        return wrong_times();
    }
    Ok(dt)
}

/// How long it takes until what is left of the transients is about `level`, or until an unstable
/// response has grown by the factor `growth`; `None` for integrators and gains, which have no time
/// scale of their own. The final times recorded from MATLAB R2026b leave from 0.04 % to 0.6 % of
/// the transients, most often 0.3 %, and a growth of 1e25.
fn horizon(poles: &[C], ts: f64, level: f64, growth: f64) -> Option<f64> {
    // A pole at z = 0 vanishes at once.
    let poles: Vec<C> = poles.iter().filter(|p| ts == 0.0 || !is_zero(p)).map(|p| continuous(*p, ts)).collect();
    let fastest = poles.iter().map(|p| p.abs()).fold(0.0, f64::max);
    let still = |p: &C| p.re.abs() <= 1e-7 * fastest;
    let rate = poles.iter().filter(|p| !still(p)).map(|p| p.re).fold(0.0, f64::max);
    let mut last = 0.0f64;
    if rate > 0.0 {
        last = growth.ln() / rate;
    } else {
        for p in poles.iter().filter(|p| !still(p)) {
            // Poles that decay alike make a response last longer, but not those of one pair.
            let alike = poles.iter().filter(|q| !still(q) && q.re >= 1.5 * p.re && q.im * p.im >= 0.0).count();
            last = last.max((alike as f64 - 1.0 - level.ln()) / -p.re);
        }
        for p in poles.iter().filter(|p| still(p) && p.abs() > 1e-7 * fastest) {
            last = last.max(10.0 * std::f64::consts::TAU / p.abs());
        }
    }
    if ts != 0.0 { Some(last.max(10.0 * period(ts))) } else { Some(last).filter(|t| *t > 0.0) }
}

/// The final times that MATLAB R2026b gives to a gain and to an integrator.
fn span_without_scale(poles: &[C], input: Input) -> f64 {
    match input {
        _ if poles.is_empty() => 0.49,
        Input::Step => 900.0,
        _ => 0.2,
    }
}

/// The samples from 0 to about `last` with the step `dt`, or with a larger one when a continuous
/// response would have too many of them.
fn regular(last: f64, dt: f64, ts: f64) -> Span {
    let dt = if ts == 0.0 { dt.max(last / MOST_SAMPLES) } else { dt };
    Span::Samples(0.0, dt, (last / dt).round() as usize + 1)
}

/// The step that shows how the response of a model starts and turns.
fn resolution(e: &Entry, poles: &[C], input: Input) -> R<f64> {
    let ts = e.model.ts();
    if ts != 0.0 {
        return Ok(period(ts));
    }
    let sizes = || poles.iter().map(|p| p.abs()).filter(|r| *r > 0.0);
    // A step may hardly move the fast modes, which then need no samples of their own.
    let apart = sizes().fold(0.0, f64::max) > 2.0 * sizes().fold(f64::INFINITY, f64::min);
    let visible = if input == Input::Step && apart { visible_poles(e)? } else { Vec::new() };
    Ok(finest(if visible.is_empty() { poles } else { &visible }))
}

/// A hundredth of the time in which the slowest of the modes falls to 1 %, a fiftieth of that of
/// the fastest one or a twentieth of a period, whichever is least. This rule gives all the steps
/// recorded from MATLAB R2026b, and that of the example of `stepinfo` in the documentation.
fn finest(poles: &[C]) -> f64 {
    let size = poles.iter().map(|p| p.abs()).fold(0.0, f64::max);
    let rates = || poles.iter().map(|p| p.re.abs()).filter(|r| *r > 1e-7 * size);
    let (slowest, fastest) = (rates().fold(f64::INFINITY, f64::min), rates().fold(0.0, f64::max));
    let decay = if fastest > 0.0 { 100f64.ln() / 100.0 / slowest.max(fastest / 2.0) } else { f64::INFINITY };
    // Integrators and gains have no time scale of their own.
    if size > 0.0 { decay.min(PI / 10.0 / size) } else { 0.01 }
}

/// The poles whose part of the step response of some channel is not small beside the largest one,
/// or grows.
fn visible_poles(e: &Entry) -> R<Vec<C>> {
    let mut visible = Vec::new();
    for c in Channel::all(e)? {
        let parts = c.step_parts();
        let largest = parts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
        if largest.is_finite() {
            visible.extend(parts.iter().filter(|p| p.1 >= largest + 0.03f64.ln() || p.0.re > 0.0).map(|p| p.0));
        }
    }
    Ok(visible)
}

// ---- simulation ----------------------------------------------------------------------------

/// The response of a model, with the step `dt` or a smaller one when the times are automatic.
/// `keep` asks for the states too.
fn respond(it: &mut Interpreter, input: Input, m: &Model, dt: f64, span: &Span, keep: bool) -> R<Response> {
    let ts = m.ts();
    let (start, first, dt, count) = match *span {
        Span::Samples(first, dt, count) => {
            check_period(ts, dt)?;
            (0.0, first, dt, count)
        }
        Span::To(start, last) => {
            let length = last - start;
            let count = if ts == 0.0 { (length / dt * (1.0 - 1e-12)).ceil().clamp(100.0, MOST_SAMPLES) } else { (length / dt * (1.0 + 1e-12)).floor() };
            // A continuous response ends exactly at the final time.
            (start, 0.0, if ts == 0.0 { length / count } else { dt }, count as usize + 1)
        }
        Span::Auto => unreachable!("replaced by a final time"),
    };
    let t = (0..count).map(|k| start + first + k as f64 * dt).collect();
    let expanded;
    let m = match m {
        Model::Ss(m) => {
            let r = response(it, input, m, &Samples { first, dt, count, keep })?;
            return Ok(Response { t, y: r.y, x: r.x });
        }
        Model::Zpk(m) => {
            expanded = to_tf(m)?;
            &expanded
        }
        Model::Tf(m) => m,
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
    Ok(Response { t, y, x: Vec::new() })
}

fn check_period(ts: f64, dt: f64) -> R<()> {
    if ts > 0.0 && (dt - ts).abs() > 1e-6 * ts {
        let text = "When specifying a time vector for time response simulations, the time step must match the sample time of discrete-time models.";
        return rt_id("Control:analysis:rfinputs09", text);
    }
    Ok(())
}

pub(super) fn improper<T>() -> R<T> {
    rt_id("Control:analysis:NotSupportedSimulationImproperSys", "Cannot simulate the time response of improper (non-causal) models.")
}

/// The real coefficients of a channel, with the denominator starting at 1.
fn proper(n: &[C], d: &[C]) -> R<(Vec<f64>, Vec<f64>)> {
    if is_zero(&d[0]) {
        return improper();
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
pub(super) fn transition(it: &mut Interpreter, m: &[f64], n: usize, t: f64) -> R<Vec<f64>> {
    let scaled = Matrix::new(n, n, m.iter().map(|v| v * t).collect());
    let e = it.call_function("expm", vec![Value::Num(scaled)], 1)?;
    Ok(e.into_iter().next().unwrap_or_else(Value::empty).to_matrix()?.data)
}

/// `out = m * x`, for a matrix stored by columns.
pub(super) fn apply(m: &[f64], x: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    for (column, &v) in m.chunks_exact(out.len().max(1)).zip(x) {
        for (o, &e) in out.iter_mut().zip(column) {
            *o += e * v;
        }
    }
}

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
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
        Input::Initial(_) => unreachable!("only an ss has states"),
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

/// `[y,t,x] = lsim(G,u,t,x0)`, with 'zoh' or 'foh' to say how the input goes between its samples.
/// The states need an ss, and their initial values `x0` only matter for one.
fn lsim(it: &mut Interpreter, entries: &[Entry], rest: &[Value], nargout: usize) -> R<Vec<Value>> {
    let (u, t, options) = match rest {
        [Value::Num(u), t, options @ ..] => (u, times(t)?, options),
        _ => return rt_id("Control:analysis:rfinputs20", "In \"lsim(SYS,U,T)\", T must be specified and nonempty when U is empty."),
    };
    let (mut lines, mut x0) = (None, None);
    for o in options {
        match o {
            o if o.is_text() => match o.text()?.to_lowercase().as_str() {
                "foh" => lines = Some(true),
                "zoh" => lines = Some(false),
                other => return rt(format!("'{other}' is not a method of lsim. Use 'zoh' or 'foh'.")),
            },
            Value::Num(x0) if x0.is_empty() => {}
            // MATLAB accepts a state for the other classes too, whose states are not known.
            Value::Num(x0) if x0.is_vector() && entries.iter().all(|e| !matches!(e.model, Model::Ss(_))) => {}
            _ => x0 = Some(initial_state(o, entries)?),
        }
    }
    let nu = entries[0].model.size().1;
    let count = t.len();
    let u = if nu == 1 && u.is_vector() { Matrix::col(u.data.clone()) } else { u.clone() };
    if count < 2 {
        return rt("The time vector must have at least two samples.");
    }
    if u.is_complex() || !u.is_2d() || (u.rows(), u.cols()) != (count, nu) {
        let text = "When simulating the response to a specific input signal, the input data U must be a matrix with as many rows as samples in the time vector T, and as many columns as input channels.";
        return rt_id("Control:analysis:rfinputs19", text);
    }
    let dt = spacing(&t)?;
    let inputs: Vec<&[f64]> = u.data.chunks_exact(count).collect();
    let mut responses = Vec::with_capacity(entries.len());
    for Entry { model, .. } in entries {
        check_period(model.ts(), dt)?;
        let (y, x) = match model {
            Model::Tf(m) => (each_forced(it, m, &inputs, (dt, count), lines)?, Vec::new()),
            Model::Zpk(m) => (each_forced(it, &to_tf(m)?, &inputs, (dt, count), lines)?, Vec::new()),
            Model::Ss(m) => {
                let x0 = x0.clone().unwrap_or_else(|| vec![0.0; m.order()]);
                let r = forced(it, m, &inputs, &x0, lines, &Samples { first: 0.0, dt, count, keep: nargout > 2 })?;
                (r.y, r.x)
            }
        };
        responses.push(Response { t: t.clone(), y, x });
    }
    if nargout == 0 {
        plots::simulation(it, entries, &responses, &inputs)?;
        return Ok(Vec::new());
    }
    let r = responses.remove(0);
    let x = states_of(&entries[0], r.x, count, 1);
    Ok(vec![Value::Num(Matrix::new(count, r.y.len(), r.y.concat())), real_col(r.t), x])
}

/// The outputs of a transfer function, whose channels are simulated one by one.
fn each_forced(it: &mut Interpreter, m: &Tf, inputs: &[&[f64]], (dt, count): (f64, usize), lines: Option<bool>) -> R<Vec<Vec<f64>>> {
    let mut y = vec![vec![0.0; count]; m.ny];
    for (k, (n, d)) in m.num.iter().zip(&m.den).enumerate() {
        let (b, a) = proper(n, d)?;
        let u = inputs[k / m.ny];
        let part = if m.ts == 0.0 { forced_response(it, &b, &a, u, dt, lines.unwrap_or_else(|| is_smooth(u)))? } else { recursion(&b, &a, u.to_vec()) };
        y[k % m.ny].iter_mut().zip(part).for_each(|(sum, v)| *sum += v);
    }
    Ok(y)
}

/// Whether the input has no jumps: no step takes most of its range.
pub(super) fn is_smooth(u: &[f64]) -> bool {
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

/// `stepinfo(G)`, `stepinfo(y)`, `stepinfo(y,t)`, `stepinfo(y,t,yfinal)` and `stepinfo(y,t,yfinal,yinit)`.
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
            let ts = m.ts();
            (ny, nu) = m.size();
            let p = e.poles()?;
            if is_stable(&p, ts) {
                // Far enough for the smallest error that is asked about.
                let last = horizon(&p, ts, limits.settling.clamp(1e-10, 0.02) / 100.0, 1.0).unwrap_or(1.0);
                // The peak and the crossings are read off the same samples as in MATLAB.
                let dt = resolution(&e, &p, Input::Step)?;
                let r = respond(it, Input::Step, m, dt, &regular(last, dt, ts), false)?;
                for (y, last) in r.y.iter().zip(e.dc_gains()?) {
                    table.push(characteristics(&r.t, y, 0.0, last.re, &limits, ts == 0.0));
                }
            } else {
                let text = "Simulation did not reach steady state. Please specify YFINAL if this system is stable and eventually settles.";
                it.emit_warning(text.to_string(), "Control:analysis:stepinfo2".to_string());
                let (nan, inf) = (f64::NAN, f64::INFINITY);
                table = vec![[nan, nan, nan, nan, nan, nan, nan, inf, inf]; ny * nu];
            }
        }
        [Value::Num(y), rest @ ..] if rest.len() <= 3 => {
            let y = if y.is_vector() { Matrix::col(y.data.clone()) } else { y.clone() };
            // Without times, the samples are numbered.
            let (t, levels) = match rest {
                [] => ((1..=y.rows()).map(|k| k as f64).collect(), rest),
                [t, levels @ ..] => (times(t)?, levels),
            };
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
        _ => return rt("stepinfo needs a tf, zpk or ss model, or a response and its time vector."),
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
            // MATLAB ignores the names that it does not know.
            _ => {}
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
