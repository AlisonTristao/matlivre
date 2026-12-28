//! Frequency responses: `bode`, `nyquist` and `bandwidth`.
//!
//! A response is the ratio of the two polynomials, or of the factors of a zpk, on the imaginary
//! axis or the unit circle; `ss_responses` gives that of an ss from its matrices. For a tf and an
//! ss the zeros and poles only choose the frequencies and which turn of 360 degrees the phase is
//! in.

use super::analysis::{continuous, factored_at, ratio_at};
use super::errors;
use super::model::{is_zero, leading, period, Model, ONE};
use super::plots;
use super::ss_responses::Sampler;
use super::statespace;
use super::timeresp::{systems, Entry};
use crate::builtins_funfun::warn;
use crate::cplx::C;
use crate::error::{rt, rt_id, LangError};
use crate::interp::Interpreter;
use crate::signal::poly::{real_col, roots_matlab};
use crate::value::*;
use std::f64::consts::PI;
use std::rc::Rc;

/// The methods implemented here.
pub(crate) const METHODS: &[&str] = &["bode", "nyquist", "bandwidth"];

type R<T> = Result<T, LangError>;

/// Samples in a factor of ten of the frequency.
const PER_DECADE: f64 = 60.0;

/// The frequency in rad/s that stands for an infinite one, as in MATLAB.
pub(crate) const FAR: f64 = 1e20;

/// The frequencies asked for.
pub(crate) enum Sweep {
    Auto,
    Range(f64, f64),
    Points(Vec<f64>),
}

/// The response of every channel (`i + j * ny`) at the frequencies `w`.
pub(crate) struct Locus<'a> {
    pub channels: Vec<Channel<'a>>,
    pub w: Vec<f64>,
    pub h: Vec<Vec<C>>,
    /// In degrees, without jumps of 360; empty when it was not asked for.
    pub phase: Vec<Vec<f64>>,
}

pub(crate) fn method(it: &mut Interpreter, which: &str, a: &[Value], nargout: usize) -> R<Vec<Value>> {
    let (entries, rest) = systems(a, true)?;
    if which == "bandwidth" {
        return match (entries.as_slice(), rest) {
            ([e], []) => Ok(vec![Value::num(bandwidth(it, e, -3.0)?)]),
            ([e], [drop]) => Ok(vec![Value::num(bandwidth(it, e, drop.scalar()?)?)]),
            _ => rt("bandwidth needs one model and, optionally, the gain drop."),
        };
    }
    if nargout > 0 && entries.len() > 1 {
        return errors::one_model(which);
    }
    let sweep = match rest {
        [] => Sweep::Auto,
        [w] => sweep(w)?,
        _ => return rt("Only one frequency argument can follow the models."),
    };
    let loci = loci(&entries, &sweep, which == "bode" && nargout != 1, which == "nyquist")?;
    if nargout == 0 {
        match which {
            "bode" => plots::bode(it, &entries, &loci, None)?,
            _ => plots::nyquist(it, &entries, &loci, matches!(sweep, Sweep::Auto))?,
        }
        return Ok(Vec::new());
    }
    let ((ny, nu), l) = (entries[0].model.size(), &loci[0]);
    let pages = |f: &dyn Fn(usize, usize) -> f64| {
        let data = (0..l.w.len()).flat_map(|p| (0..l.h.len()).map(move |k| (k, p))).map(|(k, p)| f(k, p)).collect();
        Value::Num(Matrix::from_dims(vec![ny, nu, l.w.len()], data))
    };
    let (first, second) = match which {
        "bode" if nargout == 1 => return Ok(vec![pages(&|k, p| l.h[k][p].abs())]),
        "bode" => (pages(&|k, p| l.h[k][p].abs()), pages(&|k, p| l.phase[k][p])),
        _ => (pages(&|k, p| l.h[k][p].re), pages(&|k, p| l.h[k][p].im)),
    };
    // Standard deviations only exist for identified models.
    Ok(vec![first, second, real_col(l.w.clone()), Value::empty(), Value::empty()])
}

/// A vector of frequencies, or the range `{wmin,wmax}`.
pub(crate) fn sweep(v: &Value) -> R<Sweep> {
    match v {
        Value::Cell(c) if c.data.len() == 2 => {
            let (low, high) = (c.data[0].scalar()?, c.data[1].scalar()?);
            if !(low > 0.0 && high > low && high.is_finite()) {
                let text = "The frequency interval must be specified as {WMIN,WMAX} where WMIN and WMAX are real frequencies satisfying 0<=WMIN<WMAX<=Inf.";
                return rt_id("Control:analysis:rfinputs11", text);
            }
            Ok(Sweep::Range(low, high))
        }
        Value::Num(m) if m.kind != Kind::Char && !m.is_complex() && m.is_vector() && m.data.iter().all(|x| !x.is_nan()) => Ok(Sweep::Points(m.data.clone())),
        _ => rt_id("Control:analysis:rfinputs22", "The frequency grid must be specified as a vector of real numbers."),
    }
}

/// The responses of the models, over the same range of frequencies when it is automatic. `phase`
/// asks for their phase, which takes about as long as the values, and `ends` for the ends of the
/// contour when the frequencies are automatic.
pub(crate) fn loci<'a>(entries: &'a [Entry], sweep: &Sweep, phase: bool, ends: bool) -> R<Vec<Locus<'a>>> {
    let mut channels = Vec::new();
    for e in entries {
        channels.push(Channel::all(e)?);
    }
    let range = match sweep {
        Sweep::Range(low, high) => Some((*low, *high)),
        Sweep::Auto => {
            let each = channels.iter().zip(entries).map(|(c, e)| usual_range(c, e.model.ts()));
            each.reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
        }
        Sweep::Points(_) => None,
    };
    let locus = |(channels, e): (Vec<Channel<'a>>, &Entry)| {
        let ts = e.model.ts();
        let mut w = match (sweep, range) {
            (Sweep::Points(w), _) => w.clone(),
            (_, Some(range)) => grid(&channels, ts, range),
            _ => Vec::new(),
        };
        if ends && matches!(sweep, Sweep::Auto) {
            add_ends(&channels, ts, &mut w)?;
        }
        let points: Vec<(f64, C)> = w.iter().map(|&w| (w, point(w, ts))).collect();
        let h = values(&channels, &points)?;
        let phase = channels.iter().zip(&h).filter(|_| phase).map(|(c, h)| points.iter().zip(h).map(|(&(w, x), &h)| c.phase(w, x, h)).collect()).collect();
        Ok(Locus { channels, w, h, phase })
    };
    channels.into_iter().zip(entries).map(locus).collect()
}

/// Zero, unless the response is infinite there, and the frequency that stands for infinity. A
/// discrete-time response already ends at the Nyquist frequency, and a gain is a single point.
fn add_ends(channels: &[Channel], ts: f64, w: &mut Vec<f64>) -> R<()> {
    if channels.iter().all(|c| c.zeros.is_empty() && c.poles.is_empty()) {
        return Ok(());
    }
    let start = channels.iter().map(|c| c.at(0.0)).collect::<R<Vec<C>>>()?;
    if start.iter().all(|h| h.abs().is_finite()) {
        w.insert(0, 0.0);
    }
    if ts == 0.0 {
        w.push(FAR);
    }
    Ok(())
}

/// The values of the channels of one model at the given points.
fn values(channels: &[Channel], points: &[(f64, C)]) -> R<Vec<Vec<C>>> {
    let Some(Channel { source: Source::States(s, _), .. }) = channels.first() else {
        return channels.iter().map(|c| points.iter().map(|&(_, x)| c.value(x)).collect()).collect();
    };
    // Those of an ss come together.
    let mut h = vec![Vec::with_capacity(points.len()); channels.len()];
    for &(_, x) in points {
        h.iter_mut().zip(s.at(x)?).for_each(|(h, v)| h.push(v));
    }
    Ok(h)
}

// ---- one channel ---------------------------------------------------------------------------

/// One channel with its zeros and poles.
pub(crate) struct Channel<'a> {
    source: Source<'a>,
    ts: f64,
    /// The gain of the zero-pole-gain form, and its angle.
    k: C,
    gain: f64,
    zeros: Vec<C>,
    poles: Vec<C>,
}

/// What the values of a channel are computed from.
enum Source<'a> {
    /// The numerator and the denominator.
    Ratio(&'a [C], &'a [C]),
    /// The zeros, the poles and the gain, which are the model itself.
    Factors,
    /// All the channels of an ss, and which one this is.
    States(Rc<Sampler<'a>>, usize),
}

impl<'a> Channel<'a> {
    /// The channels (`i + j * ny`) of a model.
    pub fn all(e: &'a Entry) -> R<Vec<Channel<'a>>> {
        let ts = e.model.ts();
        let channel = |source, zeros, poles, k: C| Channel { source, ts, k, gain: k.arg(), zeros, poles };
        match &e.model {
            Model::Tf(m) => {
                let each = m.num.iter().zip(&m.den);
                each.map(|(n, d)| Ok(channel(Source::Ratio(n, d), roots_matlab(n)?, roots_matlab(d)?, leading(n).div(leading(d))))).collect()
            }
            Model::Zpk(m) => Ok((0..m.k.len()).map(|k| channel(Source::Factors, m.z[k].clone(), m.p[k].clone(), m.k[k])).collect()),
            Model::Ss(m) => {
                let (s, f) = (Rc::new(Sampler::new(m)?), statespace::to_zpk(m)?);
                let each = f.z.into_iter().zip(f.p).zip(f.k).enumerate();
                Ok(each.map(|(k, ((z, p), gain))| channel(Source::States(s.clone(), k), z, p, gain)).collect())
            }
        }
    }

    /// The value at a point of the complex plane, which may be infinite.
    pub fn value(&self, x: C) -> R<C> {
        let at = |x: C| {
            Ok(match &self.source {
                Source::Ratio(num, den) => ratio_at(num, den, x),
                Source::Factors => factored_at(&self.zeros, &self.poles, self.k, x),
                Source::States(s, k) => s.at(x)?[*k],
            })
        };
        let v: C = at(x)?;
        // The powers of a very high frequency can overflow.
        if v.abs().is_nan() && x.abs() >= FAR { at(C::new(f64::INFINITY, 0.0)) } else { Ok(v) }
    }

    pub fn at(&self, w: f64) -> R<C> {
        self.value(point(w, self.ts))
    }

    /// The phase of `h`, the response at `w` and so at the point `x`, in the turn that the zeros
    /// and poles add up to.
    fn phase(&self, w: f64, x: C, h: C) -> f64 {
        let own = h.arg().to_degrees();
        let turn = |r: &C| if self.ts == 0.0 { angle_from_axis(w, *r) } else { angle_from_circle(x, w * period(self.ts), *r) };
        let total = self.gain + self.zeros.iter().map(turn).sum::<f64>() - self.poles.iter().map(turn).sum::<f64>();
        own + 360.0 * ((total.to_degrees() - own) / 360.0).round()
    }

    /// Each pole with the logarithm of the size of its part of the step response, which is a term of
    /// the partial fractions. A multiple pole, whose terms have no size of their own, counts as
    /// poles that are a tenth of their size apart.
    pub fn step_parts(&self) -> Vec<(C, f64)> {
        let part = |(i, p): (usize, &C)| {
            let zeros: f64 = self.zeros.iter().map(|z| p.sub(*z).abs().ln()).sum();
            let others = self.poles.iter().enumerate().filter(|(j, _)| *j != i);
            let poles: f64 = others.map(|(_, q)| p.sub(*q).abs().max(0.1 * p.abs()).ln()).sum();
            (*p, self.k.abs().ln() + zeros - poles - p.abs().ln())
        };
        self.poles.iter().enumerate().filter(|(_, p)| !is_zero(p)).map(part).collect()
    }

    /// For a response that grows without bound, its size between the slowest and the fastest zero
    /// or pole, to choose what part of the plane to show.
    pub fn size_when_unbounded(&self) -> R<Option<f64>> {
        let on_contour = |p: &C| if self.ts == 0.0 { p.re.abs() <= 1e-8 * p.abs() } else { (p.abs() - 1.0).abs() <= 1e-8 };
        if !self.poles.iter().any(on_contour) {
            return Ok(None);
        }
        let (low, high) = usual_range(std::slice::from_ref(self), self.ts);
        let size = self.at((low * high).sqrt())?.abs();
        Ok(Some(if size.is_finite() { size } else { 0.0 }))
    }

    /// A grid that also reaches where the magnitude goes through `level` far from the zeros and
    /// poles, for looking for crossings.
    pub fn wide_grid(&self, level: f64) -> Vec<f64> {
        let one = std::slice::from_ref(self);
        let (mut low, mut high) = usual_range(one, self.ts);
        if self.ts != 0.0 {
            return grid(one, self.ts, (low * 1e-6, high));
        }
        (low, high) = (low / 100.0, high * 100.0);
        // Towards both ends the response is a power of w.
        let mut reach = |ratio: f64, poles: i32| {
            let w = (ratio / level).powf(1.0 / poles as f64);
            if poles != 0 && w > 1e-100 && w < 1e100 {
                (low, high) = (low.min(w / 10.0), high.max(w * 10.0));
            }
        };
        let last = |p: &[C]| p.iter().rev().find(|c| !is_zero(c)).map_or(0.0, |c| c.abs());
        // The logarithms do not overflow.
        let size = |r: &[C]| r.iter().filter(|r| !is_zero(r)).map(|r| r.abs().ln()).sum::<f64>();
        let origin = |r: &[C]| r.iter().filter(|r| is_zero(r)).count() as i32;
        reach(self.k.abs(), self.poles.len() as i32 - self.zeros.len() as i32);
        let slow = match self.source {
            Source::Ratio(num, den) => last(num) / last(den),
            _ => self.k.abs() * (size(&self.zeros) - size(&self.poles)).exp(),
        };
        reach(slow, origin(&self.poles) - origin(&self.zeros));
        grid(one, self.ts, (low, high))
    }
}

/// The point of the imaginary axis or of the unit circle at the frequency `w`.
fn point(w: f64, ts: f64) -> C {
    if ts == 0.0 {
        return C::new(0.0, w);
    }
    let angle = w * period(ts);
    // Exactly -1 at the Nyquist frequency, where a real model has a real response.
    if (angle - PI).abs() < 1e-14 * PI { C::new(-1.0, 0.0) } else { C::new(angle.cos(), angle.sin()) }
}

/// The angle of jw - r, continuous in w. A pair of conjugate roots adds nothing at w = 0.
fn angle_from_axis(w: f64, r: C) -> f64 {
    let y = w - r.im;
    if r.re.abs() <= 1e-8 * r.abs() {
        return if y < 0.0 { -PI / 2.0 } else { PI / 2.0 };
    }
    let angle = (y / -r.re).atan();
    match (r.re < 0.0, r.im > 0.0) {
        (true, _) => angle,
        (false, true) => angle - PI,
        (false, false) => angle + PI,
    }
}

/// The angle of z - r for z = e^(j angle), continuous in the angle.
fn angle_from_circle(z: C, angle: f64, r: C) -> f64 {
    if r.abs() <= 1.0 + 1e-8 {
        // z - r = z (1 - r/z), and the second factor stays in the right half-plane.
        angle + ONE.sub(r.div(z)).arg()
    } else {
        // z - r = -r (1 - z/r)
        let constant = if r.im == 0.0 { if r.re > 0.0 { PI } else { 0.0 } } else { C::new(-r.re, -r.im).arg() };
        constant + ONE.sub(z.div(r)).arg()
    }
}

// ---- frequencies ---------------------------------------------------------------------------

/// The highest frequency that says something new.
pub(crate) fn nyquist_frequency(ts: f64) -> f64 {
    if ts == 0.0 { f64::INFINITY } else { PI / period(ts) }
}

/// The zeros and poles in continuous time.
fn roots<'a>(channels: &'a [Channel], ts: f64) -> impl Iterator<Item = C> + 'a {
    channels.iter().flat_map(|c| c.zeros.iter().chain(&c.poles)).filter(|r| !is_zero(r)).map(move |r| continuous(*r, ts))
}

/// Whether a zero or pole makes a narrow peak or dip.
fn is_resonant(r: &C) -> bool {
    r.re.abs() < 0.3 * r.im.abs()
}

/// Whole decades around the frequencies of the zeros and poles. The response still changes a
/// decade away from a root, unless that is a resonance. The factors 10 and 15 are the simplest ones
/// that give all the ranges recorded from MATLAB R2026b; for a real root, 10 to 20 would do.
fn usual_range(channels: &[Channel], ts: f64) -> (f64, f64) {
    let (mut low, mut high) = (f64::INFINITY, 0.0f64);
    for r in roots(channels, ts).filter(|r| r.abs() > 1e-10) {
        let reach = if is_resonant(&r) { 10.0 } else { 15.0 };
        (low, high) = (low.min(r.abs() / reach), high.max(r.abs() * reach));
    }
    let end = nyquist_frequency(ts);
    if high == 0.0 {
        (low, high) = if end.is_finite() { (end / 10.0, end) } else { (0.1, 10.0) };
    }
    // A rounding error must not add a decade.
    let low = 10f64.powf((low.min(end / 10.0).log10() + 1e-9).floor());
    (low, 10f64.powf((high.log10() - 1e-9).ceil()).min(end))
}

/// Logarithmically spaced frequencies with both ends, closer together around the resonances.
fn grid(channels: &[Channel], ts: f64, (low, high): (f64, f64)) -> Vec<f64> {
    let high = high.min(nyquist_frequency(ts));
    if low >= high {
        return vec![high];
    }
    let decades = (high / low).log10();
    let count = (decades * PER_DECADE).ceil().max(PER_DECADE);
    let mut w: Vec<f64> = (0..=count as usize).map(|k| low * 10f64.powf(decades * k as f64 / count)).collect();
    w[count as usize] = high;
    let spacing = 10f64.powf(1.0 / PER_DECADE) - 1.0;
    for r in roots(channels, ts).filter(|r| r.im > 0.0 && is_resonant(r)) {
        // From a small part of the width of the resonance to the usual spacing.
        let mut away = (r.re.abs() / 10.0).max(1e-6 * r.im);
        while away < 3.0 * spacing * r.im {
            w.extend([r.im - away, r.im + away]);
            away *= 1.3;
        }
        if r.re.abs() > 1e-8 * r.im {
            w.push(r.im);
        }
    }
    w.retain(|w| (low..=high).contains(w));
    w.sort_by(f64::total_cmp);
    w.dedup();
    w
}

/// Where `f` changes sign between `a` and `b`, to the last digit.
pub(crate) fn crossing(f: impl Fn(f64) -> R<f64>, mut a: f64, mut b: f64) -> R<f64> {
    let rising = f(b)? > 0.0;
    loop {
        let middle = a + (b - a) / 2.0;
        if middle <= a || middle >= b {
            return Ok(b);
        }
        if (f(middle)? > 0.0) == rising { b = middle } else { a = middle }
    }
}

/// The first frequency where the gain is `drop` dB from its value at 0; infinite when it never
/// falls so far.
fn bandwidth(it: &mut Interpreter, e: &Entry, drop: f64) -> R<f64> {
    if e.model.size() != (1, 1) {
        return rt_id("Control:general:FirstArgSISOModel", "The first input argument of the \"bandwidth\" command must be a SISO model.");
    }
    if !(drop < 0.0 && drop.is_finite()) {
        return rt_id("Control:analysis:bandwidth1", "The second input argument of the \"bandwidth\" command must be a real negative value expressed in dB.");
    }
    let level = e.dc_gains()?[0].abs() * 10f64.powf(drop / 20.0);
    if !level.is_finite() {
        warn(it, "The \"bandwidth\" command returns NaN for models with infinite DC gain.");
        return Ok(f64::NAN);
    }
    let c = Channel::all(e)?.swap_remove(0);
    let excess = |w: f64| Ok(c.at(w)?.abs() - level);
    let mut before = 0.0;
    for w in c.wide_grid(level) {
        if excess(w)? < 0.0 {
            return crossing(excess, before, w);
        }
        before = w;
    }
    Ok(f64::INFINITY)
}
