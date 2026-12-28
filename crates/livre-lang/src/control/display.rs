//! The text of a model: the fraction of each channel, in coefficients (`tf`) or in factors
//! (`zpk`), or the matrices (`ss`), then the sample time and the kind of model.

use super::class::{is_model, model_from};
use super::model::{is_zero, real_factors, Model, Ss, Variable, ONE};
use crate::class::Object;
use crate::cplx::C;
use crate::display::fmt_g;
use crate::value::Matrix;

/// The columns of the Command Window that the matrices of an `ss` may take.
const LINE_WIDTH: usize = 80;

/// `name = ...` for a model, in the Live Editor style or, with `command_window`, as `matlab -batch`
/// prints it. `None` for other objects.
pub fn object_text(name: &str, o: &Object, command_window: bool) -> Option<String> {
    if !is_model(o) {
        return None;
    }
    let text = format!("{name} =\n \n{}", body(&model_from(o).ok()?));
    Some(if command_window { format!("\n{text}\n") } else { text })
}

/// What `disp` shows: everything below the name.
pub(crate) fn body(m: &Model) -> String {
    let ((ny, nu), ts) = (m.size(), m.ts());
    let kind = match m {
        Model::Tf(_) => "transfer function",
        Model::Zpk(_) => "zero/pole/gain model",
        Model::Ss(_) => "state-space model",
    };
    if ny * nu == 0 {
        return format!("Empty {kind}.");
    }
    let mut out: Vec<String> = Vec::new();
    if let Model::Ss(m) = m {
        matrices(m, &mut out);
    }
    for j in 0..if matches!(m, Model::Ss(_)) { 0 } else { nu } {
        if ny * nu > 1 {
            let from = if nu > 1 { format!("input {}", j + 1) } else { "input".into() };
            out.push(format!("  From {from} to {}", if ny > 1 { "output..." } else { "output:" }));
        }
        for i in 0..ny {
            let k = i + j * ny;
            let lines = match m {
                Model::Tf(m) => fraction(poly_text(&m.num[k], m.variable), poly_text(&m.den[k], m.variable)),
                Model::Zpk(m) => {
                    let (n, d) = factored(&m.z[k], &m.p[k], m.k[k], m.variable);
                    fraction(n, d)
                }
                Model::Ss(_) => unreachable!("written above"),
            };
            // The number of the output goes next to the fraction bar.
            let label = if ny > 1 { format!("   {}:  ", i + 1) } else { "  ".into() };
            let bar = lines.len() / 2;
            for (n, line) in lines.iter().enumerate() {
                let start = if n == bar { label.clone() } else { " ".repeat(label.len()) };
                out.push(start + line);
            }
            out.push(" ".into());
        }
    }
    if ts < 0.0 {
        out.push("Sample time: unspecified".into());
    } else if ts > 0.0 {
        out.push(format!("Sample time: {} seconds", fmt_g(ts, 5)));
    }
    out.push(match (m.is_static(), ts == 0.0) {
        (true, _) => "Static gain.".into(),
        (false, true) => format!("Continuous-time {kind}."),
        (false, false) => format!("Discrete-time {kind}."),
    });
    out.join("\n")
}

/// The matrices, with a name for each state, input and output; only D when there are no states.
fn matrices(m: &Ss, out: &mut Vec<String>) {
    let all = [("A", &m.a, 'x', 'x'), ("B", &m.b, 'x', 'u'), ("C", &m.c, 'y', 'x'), ("D", &m.d, 'y', 'u')];
    let e = m.e.as_ref().map(|e| ("E", e, 'x', 'x'));
    for (name, m, row, col) in all[if m.order() == 0 { 3 } else { 0 }..].iter().chain(&e) {
        out.push(format!("  {name} = "));
        named_matrix(m, *row, *col, out);
    }
}

/// The rows of a matrix with names (`x1`, `x2`...) for its rows and columns. All columns have the
/// width of the widest, and those that do not fit in a line follow below.
fn named_matrix(m: &Matrix, row: char, col: char, out: &mut Vec<String>) {
    let (rows, cols) = (m.rows(), m.cols());
    let cells: Vec<String> = (0..rows * cols).map(|k| {
        let (negative, size) = coefficient(C::new(m.data[k], m.im_at(k)), 4);
        if negative { format!("-{size}") } else { size }
    }).collect();
    let labels = |letter: char, n: usize| (1..=n).map(|i| format!("{letter}{i}")).collect::<Vec<_>>();
    let (names, heads) = (labels(row, rows), labels(col, cols));
    let width = cells.iter().chain(&heads).map(|t| t.len()).max().unwrap_or(0);
    let margin = names.iter().map(|t| t.len()).max().unwrap_or(0);
    let fit = ((LINE_WIDTH - 3 - margin) / (width + 2)).max(1);
    let line = |name: &str, cells: &mut dyn Iterator<Item = &String>| {
        cells.fold(format!("   {name:margin$}"), |line, t| line + &format!("  {t:>width$}"))
    };
    for first in (0..cols).step_by(fit) {
        let last = (first + fit).min(cols);
        out.push(line("", &mut heads[first..last].iter()));
        for (i, name) in names.iter().enumerate() {
            out.push(line(name, &mut (first..last).map(|j| &cells[i + j * rows])));
        }
        out.push(" ".into());
    }
}

/// Numerator, bar and denominator, centered; only the numerator when the denominator is 1.
fn fraction(n: String, d: String) -> Vec<String> {
    if d == "1" {
        return vec![n];
    }
    let width = n.len().max(d.len());
    let center = |t: &str| format!("{}{t}", " ".repeat((width - t.len()) / 2));
    vec![center(&n), "-".repeat(width), center(&d)]
}

/// A polynomial with four significant digits per coefficient: `2 s^2 + 3 s + 4`.
fn poly_text(p: &[C], variable: Variable) -> String {
    let mut out = String::new();
    for (k, c) in p.iter().enumerate() {
        if is_zero(c) {
            continue;
        }
        let power = if variable.is_inverse() { -(k as i64) } else { (p.len() - 1 - k) as i64 };
        let base = power_text(variable, power);
        let (negative, size) = coefficient(*c, 4);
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

/// `s^2`, `s` or nothing.
fn power_text(variable: Variable, power: i64) -> String {
    match power {
        0 => String::new(),
        1 => variable.letter().to_string(),
        _ => format!("{}^{power}", variable.letter()),
    }
}

/// Whether a coefficient is written after a minus sign, and its text without that sign.
fn coefficient(c: C, digits: usize) -> (bool, String) {
    if c.im == 0.0 {
        return (c.re < 0.0, fmt_g(c.re.abs(), digits));
    }
    let sign = if c.im < 0.0 { '-' } else { '+' };
    (false, format!("({}{sign}{}i)", fmt_g(c.re, digits), fmt_g(c.im.abs(), digits)))
}

/// The numerator and the denominator of a zero-pole-gain channel.
fn factored(z: &[C], p: &[C], gain: C, variable: Variable) -> (String, String) {
    if is_zero(&gain) {
        return ("0".into(), "1".into());
    }
    let (mut n, mut d) = (factors(z, variable), factors(p, variable));
    if variable.is_inverse() {
        // (z - a) / ((z - b) (z - c)) = z^-1 (1 - a z^-1) / ((1 - b z^-1) (1 - c z^-1))
        let extra = p.len() as i64 - z.len() as i64;
        if extra != 0 {
            let side = if extra > 0 { &mut n } else { &mut d };
            side.insert(0, power_text(variable, -extra.abs()));
        }
    }
    let (negative, size) = coefficient(gain, 5);
    let sign = if negative { "-" } else { "" };
    let num = if n.is_empty() {
        format!("{sign}{size}")
    } else if gain == ONE {
        n.join(" ")
    } else if gain.im == 0.0 && gain.re == -1.0 {
        format!("- {}", n.join(" "))
    } else {
        format!("{sign}{size} {}", n.join(" "))
    };
    (num, if d.is_empty() { "1".into() } else { d.join(" ") })
}

/// The factors of a polynomial with these roots: the powers of the variable, then the real roots
/// and then the conjugate pairs, `s (s+1)^2 (s^2 + 2s + 5)`.
fn factors(roots: &[C], variable: Variable) -> Vec<String> {
    let others: Vec<C> = roots.iter().copied().filter(|r| !is_zero(r)).collect();
    let at_origin = (roots.len() - others.len()) as i64;
    let mut out = Vec::new();
    if at_origin > 0 && !variable.is_inverse() {
        out.push(power_text(variable, at_origin));
    }
    match real_factors(&others) {
        Some(f) => {
            repeated(&mut out, &f.real, |r| short_text(&[1.0, -r], "", variable));
            repeated(&mut out, &f.pairs, |r| short_text(&[1.0, -2.0 * r.re, r.re * r.re + r.im * r.im], " ", variable));
        }
        None => repeated(&mut out, &others, |r| {
            let (negative, size) = coefficient(*r, 4);
            let sign = if negative { '+' } else { '-' };
            if variable.is_inverse() { format!("(1{sign}{size}{})", variable.text()) } else { format!("({}{sign}{size})", variable.letter()) }
        }),
    }
    out
}

/// The text of each different root, with the number of times it appears as an exponent.
fn repeated<T: PartialEq>(out: &mut Vec<String>, roots: &[T], text: impl Fn(&T) -> String) {
    let mut counts: Vec<(&T, usize)> = Vec::with_capacity(roots.len());
    for r in roots {
        match counts.iter_mut().find(|(seen, _)| *seen == r) {
            Some((_, n)) => *n += 1,
            None => counts.push((r, 1)),
        }
    }
    out.extend(counts.into_iter().map(|(r, n)| if n == 1 { text(r) } else { format!("{}^{n}", text(r)) }));
}

/// One factor in parentheses, `(s-1)` or `(s^2 + 2s + 5)`, with `space` around its signs.
fn short_text(p: &[f64], space: &str, variable: Variable) -> String {
    let mut out = String::from("(");
    for (i, &c) in p.iter().enumerate().filter(|(_, c)| **c != 0.0) {
        let power = if variable.is_inverse() { -(i as i64) } else { (p.len() - 1 - i) as i64 };
        let base = power_text(variable, power);
        if i > 0 {
            out += &format!("{space}{}{space}", if c < 0.0 { '-' } else { '+' });
        }
        if base.is_empty() || c.abs() != 1.0 {
            out += &fmt_g(c.abs(), 4);
        }
        out += &base;
    }
    out + ")"
}
