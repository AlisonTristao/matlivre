//! Conversions between transfer functions and zero-pole-gain models.

use super::model::{leading, real_factors, Poly, Tf, Zpk, ONE, ZERO};
use crate::cplx::C;
use crate::error::LangError;
use crate::signal::poly::{poly_of, roots_matlab};

type R<T> = Result<T, LangError>;

/// The coefficients of a zero-pole-gain model.
pub(crate) fn to_tf(m: &Zpk) -> R<Tf> {
    let (num, den) = (m.z.iter().zip(&m.p).zip(&m.k))
        .map(|((z, p), k)| {
            // In powers of z^-1 too, the coefficients of both polynomials must correspond.
            let len = z.len().max(p.len()) + 1;
            (expand(z, *k, len), expand(p, ONE, len))
        })
        .unzip();
    Tf::new(m.ny, m.nu, num, den, m.variable, m.ts)
}

/// The coefficients of gain (x - r1)(x - r2)..., after as many zeros as `len` needs.
fn expand(roots: &[C], gain: C, len: usize) -> Poly {
    let mut out = vec![ZERO; len - roots.len() - 1];
    let Some(f) = real_factors(roots) else {
        out.extend(poly_of(roots).into_iter().map(|c| c.mul(gain)));
        return out;
    };
    let mut p = Vec::with_capacity(roots.len() + 1);
    p.push(1.0);
    // Each product is done in place, from the last coefficient to the first.
    for r in f.real {
        p.push(0.0);
        for i in (1..p.len()).rev() {
            p[i] -= r * p[i - 1];
        }
    }
    for r in f.pairs {
        let (b, c) = (-2.0 * r.re, r.re * r.re + r.im * r.im);
        p.extend([0.0, 0.0]);
        for i in (2..p.len()).rev() {
            p[i] += b * p[i - 1] + c * p[i - 2];
        }
        p[1] += b;
    }
    out.extend(p.into_iter().map(|c| C::new(gain.re * c, gain.im * c)));
    out
}

/// The zeros, poles and gains of a transfer function.
pub(crate) fn to_zpk(m: &Tf) -> R<Zpk> {
    let p = distinct_roots(&m.den)?;
    let z = distinct_roots(&m.num)?;
    let k = m.num.iter().zip(&m.den).map(|(n, d)| leading(n).div(leading(d))).collect();
    Ok(Zpk { ny: m.ny, nu: m.nu, z, p, k, variable: m.variable, ts: m.ts })
}

/// The roots of every polynomial. Finding them is the costly part, so channels with the same
/// polynomial share the work.
fn distinct_roots(polys: &[Poly]) -> R<Vec<Vec<C>>> {
    let mut all: Vec<Vec<C>> = Vec::with_capacity(polys.len());
    for (i, p) in polys.iter().enumerate() {
        let roots = match polys[..i].iter().position(|q| q == p) {
            Some(same) => all[same].clone(),
            None => roots_matlab(p)?,
        };
        all.push(roots);
    }
    Ok(all)
}
