//! The data of a transfer function model, without the interpreter.
//!
//! Channels are stored by column, like MATLAB arrays: entry (i, j), from input j to output i, is
//! at `i + j * ny`.

use crate::cplx::C;
use crate::error::{rt, LangError};

type R<T> = Result<T, LangError>;

/// Polynomial coefficients in descending powers of s or z.
pub(crate) type Poly = Vec<C>;

pub(crate) const ZERO: C = C::new(0.0, 0.0);
pub(crate) const ONE: C = C::new(1.0, 0.0);

pub(crate) fn is_zero(c: &C) -> bool {
    c.re == 0.0 && c.im == 0.0
}

/// The first coefficient that is not zero.
pub(crate) fn leading(p: &[C]) -> C {
    p.iter().copied().find(|c| !is_zero(c)).unwrap_or(ZERO)
}

/// The sampling period of a discrete-time model; an unspecified one counts samples.
pub(crate) fn period(ts: f64) -> f64 {
    if ts < 0.0 { 1.0 } else { ts }
}

/// The variable a transfer function is written in.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Variable {
    S,
    P,
    Z,
    Q,
    ZInv,
    QInv,
}

impl Variable {
    pub fn parse(s: &str) -> Option<Variable> {
        Some(match s {
            "s" => Variable::S,
            "p" => Variable::P,
            "z" => Variable::Z,
            "q" => Variable::Q,
            "z^-1" => Variable::ZInv,
            "q^-1" => Variable::QInv,
            _ => return None,
        })
    }

    pub fn text(self) -> &'static str {
        match self {
            Variable::S => "s",
            Variable::P => "p",
            Variable::Z => "z",
            Variable::Q => "q",
            Variable::ZInv => "z^-1",
            Variable::QInv => "q^-1",
        }
    }

    /// The letter powers are written with.
    pub fn letter(self) -> &'static str {
        &self.text()[..1]
    }

    /// Whether coefficients are written in ascending powers of the inverse variable.
    pub fn is_inverse(self) -> bool {
        matches!(self, Variable::ZInv | Variable::QInv)
    }

    pub fn is_continuous(self) -> bool {
        matches!(self, Variable::S | Variable::P)
    }

    pub fn default_for(ts: f64) -> Variable {
        if ts == 0.0 { Variable::S } else { Variable::Z }
    }
}

/// A transfer function matrix with `ny` outputs and `nu` inputs. The numerator and denominator of
/// a channel always have the same length, and at least one of the leading coefficients is not zero.
#[derive(Clone)]
pub(crate) struct Tf {
    pub ny: usize,
    pub nu: usize,
    pub num: Vec<Poly>,
    pub den: Vec<Poly>,
    pub variable: Variable,
    /// Sample time: 0 in continuous time, -1 in discrete time when it is not specified.
    pub ts: f64,
}

impl Tf {
    /// Checks and aligns the coefficients, given as the user writes them for `variable`.
    pub fn new(ny: usize, nu: usize, num: Vec<Poly>, den: Vec<Poly>, variable: Variable, ts: f64) -> R<Tf> {
        let mut tf = Tf { ny, nu, num, den, variable, ts };
        for (n, d) in tf.num.iter_mut().zip(tf.den.iter_mut()) {
            if d.iter().all(is_zero) {
                return rt("The denominator of a transfer function cannot be zero.");
            }
            align(n, d, variable.is_inverse());
        }
        Ok(tf)
    }

    /// One input and one output.
    pub fn is_siso(&self) -> bool {
        (self.ny, self.nu) == (1, 1)
    }

    /// Only gains: no poles and no zeros.
    pub fn is_static(&self) -> bool {
        self.den.iter().all(|d| d.len() == 1)
    }

    /// No channel has more zeros than poles.
    pub fn is_proper(&self) -> bool {
        self.den.iter().all(|d| !is_zero(&d[0]))
    }

    /// The number of poles, channel by channel. An improper channel with a numerator of degree n
    /// counts the n + 1 states of its descriptor realization.
    pub fn order(&self) -> usize {
        self.den.iter().map(|d| if is_zero(&d[0]) { d.len() } else { d.len() - 1 }).sum()
    }

    pub fn is_real(&self) -> bool {
        self.num.iter().chain(&self.den).flatten().all(|c| c.im == 0.0)
    }

    pub fn is_finite(&self) -> bool {
        self.num.iter().chain(&self.den).flatten().all(|c| c.re.is_finite() && c.im.is_finite())
    }
}

/// Pads the shorter polynomial with zeros and drops the leading zeros both share. In powers of
/// z^-1 the first coefficients correspond (`1 + 2 z^-1`), otherwise the last ones do.
fn align(n: &mut Poly, d: &mut Poly, inverse: bool) {
    let len = n.len().max(d.len());
    for p in [&mut *n, &mut *d] {
        let zeros = vec![ZERO; len - p.len()];
        let at = if inverse { p.len() } else { 0 };
        p.splice(at..at, zeros);
    }
    let shared = n.iter().zip(d.iter()).take_while(|(a, b)| is_zero(a) && is_zero(b)).count();
    n.drain(..shared);
    d.drain(..shared);
}
