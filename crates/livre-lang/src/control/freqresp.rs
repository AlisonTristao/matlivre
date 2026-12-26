//! Frequency responses: `bode`, `nyquist` and `bandwidth`.
//!
//! A response is the ratio of the two polynomials on the imaginary axis or the unit circle. The
//! zeros and poles only choose the frequencies and which turn of 360 degrees the phase is in.

use super::analysis::{dc_gain, ratio_at};
use super::model::{is_zero, Tf};
use super::plots;
use super::timeresp::{period, systems};
use crate::cplx::C;
use crate::error::{rt, LangError};
use crate::interp::Interpreter;
use crate::signal::poly::{real_col, roots_matlab};
use crate::value::*;
use std::f64::consts::PI;

/// The methods implemented here.
pub(super) const METHODS: &[&str] = &["bode", "nyquist", "bandwidth"];

type R<T> = Result<T, LangError>;

/// Samples in a factor of ten of the frequency.
const PER_DECADE: f64 = 60.0;

/// The frequencies asked for.
pub(super) enum Sweep {
    Auto,
    Range(f64, f64),
    Points(Vec<f64>),
}

/// The response of every channel (`i + j * ny`) at the frequencies `w`.
pub(super) struct Locus {
    pub w: Vec<f64>,
    pub h: Vec<Vec<C>>,
    /// In degrees, without jumps of 360.
    pub phase: Vec<Vec<f64>>,
}

pub(super) fn method(it: &mut Interpreter, which: &str, a: &[Value], nargout: usize) -> R<Vec<Value>> {
    let (entries, rest) = systems(a)?;
    if which == "bandwidth" {
        return match (entries.as_slice(), rest) {
            ([e], []) => Ok(vec![Value::num(bandwidth(&e.model, -3.0)?)]),
            ([e], [drop]) => Ok(vec![Value::num(bandwidth(&e.model, drop.scalar()?)?)]),
            _ => rt("bandwidth needs one model and, optionally, the gain drop."),
        };
    }
    if nargout > 0 && entries.len() > 1 {
        return rt("With output arguments, only one model can be evaluated.");
    }
    let sweep = match rest {
        [] => Sweep::Auto,
        [w] => sweep(w)?,
        _ => return rt("Only one frequency argument can follow the models."),
    };
    let models: Vec<&Tf> = entries.iter().map(|e| &e.model).collect();
    let loci = loci(&models, &sweep)?;
    if nargout == 0 {
        match which {
            "bode" => plots::bode(it, &entries, &loci, None)?,
            _ => plots::nyquist(it, &entries, &loci, matches!(sweep, Sweep::Auto))?,
        }
        return Ok(Vec::new());
    }
    let (m, l) = (models[0], &loci[0]);
    let pages = |f: &dyn Fn(usize, usize) -> f64| {
        let data = (0..l.w.len()).flat_map(|p| (0..l.h.len()).map(move |k| (k, p))).map(|(k, p)| f(k, p)).collect();
        Value::Num(Matrix::from_dims(vec![m.ny, m.nu, l.w.len()], data))
    };
    let (first, second) = match which {
        "bode" => (pages(&|k, p| l.h[k][p].abs()), pages(&|k, p| l.phase[k][p])),
        _ => (pages(&|k, p| l.h[k][p].re), pages(&|k, p| l.h[k][p].im)),
    };
    // Standard deviations only exist for identified models.
    Ok(vec![first, second, real_col(l.w.clone()), Value::empty(), Value::empty()])
}

/// A vector of frequencies, or the range `{wmin,wmax}`.
pub(super) fn sweep(v: &Value) -> R<Sweep> {
    match v {
        Value::Cell(c) if c.data.len() == 2 => {
            let (low, high) = (c.data[0].scalar()?, c.data[1].scalar()?);
            if !(low > 0.0 && high > low && high.is_finite()) {
                return rt("The range of frequencies must be two increasing positive numbers.");
            }
            Ok(Sweep::Range(low, high))
        }
        Value::Num(m) if m.kind != Kind::Char && !m.is_complex() && m.is_vector() && m.data.iter().all(|x| !x.is_nan()) => Ok(Sweep::Points(m.data.clone())),
        _ => rt("The frequencies must be a real vector or a range {wmin,wmax}."),
    }
}

/// The responses of the models, over the same range of frequencies when it is automatic.
pub(super) fn loci(models: &[&Tf], sweep: &Sweep) -> R<Vec<Locus>> {
    let mut channels = Vec::new();
    for m in models {
        channels.push((0..m.num.len()).map(|k| Channel::new(m, k)).collect::<R<Vec<_>>>()?);
    }
    let range = match sweep {
        Sweep::Range(low, high) => Some((*low, *high)),
        Sweep::Auto => {
            let each = channels.iter().zip(models).map(|(c, m)| usual_range(c, m.ts));
            each.reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
        }
        Sweep::Points(_) => None,
    };
    let locus = |(channels, m): (&Vec<Channel>, &&Tf)| {
        let w = match (sweep, range) {
            (Sweep::Points(w), _) => w.clone(),
            (_, Some(range)) => grid(channels, m.ts, range),
            _ => Vec::new(),
        };
        let h: Vec<Vec<C>> = channels.iter().map(|c| w.iter().map(|&w| c.at(w)).collect()).collect();
        let phase = channels.iter().zip(&h).map(|(c, h)| w.iter().zip(h).map(|(&w, &h)| c.phase(w, h)).collect()).collect();
        Locus { w, h, phase }
    };
    Ok(channels.iter().zip(models).map(locus).collect())
}

// ---- one channel ---------------------------------------------------------------------------

/// One channel with its zeros and poles.
pub(super) struct Channel<'a> {
    num: &'a [C],
    den: &'a [C],
    ts: f64,
    zeros: Vec<C>,
    poles: Vec<C>,
}

impl<'a> Channel<'a> {
    pub fn new(m: &'a Tf, k: usize) -> R<Channel<'a>> {
        let (num, den) = (&m.num[k], &m.den[k]);
        Ok(Channel { num, den, ts: m.ts, zeros: roots_matlab(num)?, poles: roots_matlab(den)? })
    }

    /// The point of the imaginary axis or of the unit circle at the frequency `w`.
    fn point(&self, w: f64) -> C {
        if self.ts == 0.0 {
            return C::new(0.0, w);
        }
        let angle = w * period(self.ts);
        // Exactly -1 at the Nyquist frequency, where a real model has a real response.
        if (angle - PI).abs() < 1e-14 * PI { C::new(-1.0, 0.0) } else { C::new(angle.cos(), angle.sin()) }
    }

    pub fn at(&self, w: f64) -> C {
        ratio_at(self.num, self.den, self.point(w))
    }

    /// The phase of `h`, the response at `w`, in the turn that the zeros and poles add up to.
    fn phase(&self, w: f64, h: C) -> f64 {
        let own = h.arg().to_degrees();
        let gain = leading(self.num).div(leading(self.den)).arg();
        let turn = |r: &C| if self.ts == 0.0 { angle_from_axis(w, *r) } else { angle_from_circle(self.point(w), w * period(self.ts), *r) };
        let total = gain + self.zeros.iter().map(turn).sum::<f64>() - self.poles.iter().map(turn).sum::<f64>();
        own + 360.0 * ((total.to_degrees() - own) / 360.0).round()
    }

    /// The highest frequency that says something new.
    pub fn nyquist_frequency(&self) -> f64 {
        nyquist_frequency(self.ts)
    }

    /// For a response that grows without bound, its size between the slowest and the fastest zero
    /// or pole, to choose what part of the plane to show.
    pub fn size_when_unbounded(&self) -> Option<f64> {
        let on_contour = |p: &C| if self.ts == 0.0 { p.re.abs() <= 1e-8 * p.abs() } else { (p.abs() - 1.0).abs() <= 1e-8 };
        if !self.poles.iter().any(on_contour) {
            return None;
        }
        let (low, high) = usual_range(std::slice::from_ref(self), self.ts);
        let size = self.at((low * high).sqrt()).abs();
        Some(if size.is_finite() { size } else { 0.0 })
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
        let origin = |r: &[C]| r.iter().filter(|r| is_zero(r)).count() as i32;
        reach(leading(self.num).abs() / leading(self.den).abs(), self.poles.len() as i32 - self.zeros.len() as i32);
        reach(last(self.num) / last(self.den), origin(&self.poles) - origin(&self.zeros));
        grid(one, self.ts, (low, high))
    }
}

fn leading(p: &[C]) -> C {
    p.iter().copied().find(|c| !is_zero(c)).unwrap_or(C::new(0.0, 0.0))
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
    let one = C::new(1.0, 0.0);
    if r.abs() <= 1.0 + 1e-8 {
        // z - r = z (1 - r/z), and the second factor stays in the right half-plane.
        angle + one.sub(r.div(z)).arg()
    } else {
        // z - r = -r (1 - z/r)
        let constant = if r.im == 0.0 { if r.re > 0.0 { PI } else { 0.0 } } else { C::new(-r.re, -r.im).arg() };
        constant + one.sub(z.div(r)).arg()
    }
}

// ---- frequencies ---------------------------------------------------------------------------

fn nyquist_frequency(ts: f64) -> f64 {
    if ts == 0.0 { f64::INFINITY } else { PI / period(ts) }
}

/// The zeros and poles in continuous time.
fn roots<'a>(channels: &'a [Channel], ts: f64) -> impl Iterator<Item = C> + 'a {
    channels.iter().flat_map(|c| c.zeros.iter().chain(&c.poles)).filter(|r| !is_zero(r)).map(move |r| {
        if ts == 0.0 {
            return *r;
        }
        let l = r.ln();
        C::new(l.re / period(ts), l.im / period(ts))
    })
}

/// Whole decades around the frequencies of the zeros and poles.
fn usual_range(channels: &[Channel], ts: f64) -> (f64, f64) {
    let natural = roots(channels, ts).map(|r| r.abs()).filter(|w| *w > 1e-10);
    let (low, high) = natural.fold((f64::INFINITY, 0.0f64), |(l, h), w| (l.min(w), h.max(w)));
    let end = nyquist_frequency(ts);
    let (low, high) = if high > 0.0 { (low, high) } else if end.is_finite() { (end, end) } else { (1.0, 1.0) };
    let low = 10f64.powf((low.min(end).log10() - 1.5).floor());
    (low, 10f64.powf((high.log10() + 1.5).ceil()).min(end))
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
    for r in roots(channels, ts).filter(|r| r.im > 0.0 && r.re.abs() < 0.3 * r.im) {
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
pub(super) fn crossing(f: impl Fn(f64) -> f64, mut a: f64, mut b: f64) -> f64 {
    let rising = f(b) > 0.0;
    loop {
        let middle = a + (b - a) / 2.0;
        if middle <= a || middle >= b {
            return b;
        }
        if (f(middle) > 0.0) == rising { b = middle } else { a = middle }
    }
}

/// The first frequency where the gain is `drop` dB from its value at 0; infinite when it never
/// falls so far.
fn bandwidth(m: &Tf, drop: f64) -> R<f64> {
    if (m.ny, m.nu) != (1, 1) {
        return rt("bandwidth needs a model with one input and one output.");
    }
    if !(drop < 0.0 && drop.is_finite()) {
        return rt("The gain drop must be a negative number of dB.");
    }
    let level = dc_gain(&m.num[0], &m.den[0], m.ts).abs() * 10f64.powf(drop / 20.0);
    if !level.is_finite() {
        return Ok(f64::NAN);
    }
    let c = Channel::new(m, 0)?;
    let excess = |w: f64| c.at(w).abs() - level;
    let mut before = 0.0;
    for w in c.wide_grid(level) {
        if excess(w) < 0.0 {
            return Ok(crossing(excess, before, w));
        }
        before = w;
    }
    Ok(f64::INFINITY)
}
