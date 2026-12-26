//! The text of a transfer function: the fraction of each channel, the sample time and the kind of
//! model.

use super::class::{from_object, is_tf};
use super::model::{Poly, Tf, Variable};
use crate::class::Object;
use crate::cplx::C;
use crate::display::fmt_g;

/// `name = ...` for a tf, in the Live Editor style or, with `command_window`, as `matlab -batch`
/// prints it. `None` for other objects.
pub fn object_text(name: &str, o: &Object, command_window: bool) -> Option<String> {
    if !is_tf(o) {
        return None;
    }
    let text = format!("{name} =\n \n{}", body(&from_object(o).ok()?));
    Some(if command_window { format!("\n{text}\n") } else { text })
}

/// What `disp` shows: everything below the name.
pub(super) fn body(m: &Tf) -> String {
    if m.num.is_empty() {
        return "Empty transfer function.".into();
    }
    let mut out: Vec<String> = Vec::new();
    for j in 0..m.nu {
        if m.num.len() > 1 {
            let from = if m.nu > 1 { format!("input {}", j + 1) } else { "input".into() };
            out.push(format!("  From {from} to {}", if m.ny > 1 { "output..." } else { "output:" }));
        }
        for i in 0..m.ny {
            let k = i + j * m.ny;
            let lines = fraction(&m.num[k], &m.den[k], m.variable);
            // The number of the output goes next to the fraction bar.
            let label = if m.ny > 1 { format!("   {}:  ", i + 1) } else { "  ".into() };
            let bar = lines.len() / 2;
            for (n, line) in lines.iter().enumerate() {
                let start = if n == bar { label.clone() } else { " ".repeat(label.len()) };
                out.push(start + line);
            }
            out.push(" ".into());
        }
    }
    if m.ts < 0.0 {
        out.push("Sample time: unspecified".into());
    } else if m.ts > 0.0 {
        out.push(format!("Sample time: {} seconds", fmt_g(m.ts, 5)));
    }
    out.push(
        match (m.is_static(), m.ts == 0.0) {
            (true, _) => "Static gain.",
            (false, true) => "Continuous-time transfer function.",
            (false, false) => "Discrete-time transfer function.",
        }
        .into(),
    );
    out.join("\n")
}

/// Numerator, bar and denominator, centered; only the numerator when the denominator is 1.
fn fraction(num: &Poly, den: &Poly, variable: Variable) -> Vec<String> {
    let (n, d) = (poly_text(num, variable), poly_text(den, variable));
    if d == "1" {
        return vec![n];
    }
    let width = n.len().max(d.len());
    let center = |t: &str| format!("{}{t}", " ".repeat((width - t.len()) / 2));
    vec![center(&n), "-".repeat(width), center(&d)]
}

/// A polynomial with four significant digits per coefficient: `2 s^2 + 3 s + 4`.
fn poly_text(p: &Poly, variable: Variable) -> String {
    let mut out = String::new();
    for (k, c) in p.iter().enumerate() {
        if c.re == 0.0 && c.im == 0.0 {
            continue;
        }
        let power = if variable.is_inverse() { -(k as i64) } else { (p.len() - 1 - k) as i64 };
        let base = match power {
            0 => String::new(),
            1 => variable.letter().to_string(),
            _ => format!("{}^{power}", variable.letter()),
        };
        let (negative, size) = coefficient(*c);
        out += match (out.is_empty(), negative) {
            (true, true) => "-",
            (true, false) => "",
            (false, true) => " - ",
            (false, false) => " + ",
        };
        out += &if base.is_empty() {
            size
        } else if c.im == 0.0 && c.re.abs() == 1.0 {
            base
        } else {
            format!("{size} {base}")
        };
    }
    if out.is_empty() { "0".into() } else { out }
}

/// Whether a coefficient is written after a minus sign, and its text without that sign.
fn coefficient(c: C) -> (bool, String) {
    if c.im == 0.0 {
        return (c.re < 0.0, fmt_g(c.re.abs(), 4));
    }
    let sign = if c.im < 0.0 { '-' } else { '+' };
    (false, format!("({}{sign}{}i)", fmt_g(c.re, 4), fmt_g(c.im.abs(), 4)))
}
