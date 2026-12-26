//! The plots that the response functions draw when they are called without outputs.

use super::analysis::{dc_gain, is_stable, poles};
use super::timeresp::{Entry, Kind, Response};
use crate::error::LangError;
use crate::interp::Interpreter;
use crate::signal::poly::{real_col, real_row};
use crate::value::*;

type R<T> = Result<T, LangError>;

/// `step` and `impulse`: one axes for each pair of output and input.
pub(super) fn responses(it: &mut Interpreter, kind: Kind, entries: &[Entry], all: &[Response]) -> R<()> {
    let title = if kind == Kind::Step { "Step Response" } else { "Impulse Response" };
    let (ny, nu) = (entries[0].model.ny, entries[0].model.nu);
    for i in 0..ny {
        for j in 0..nu {
            let k = i + j * ny;
            let mut args = Vec::new();
            for (e, r) in entries.iter().zip(all) {
                line(it, &mut args, e, &r.t, &r.y[k])?;
            }
            // A dotted line at the value each response settles at.
            let mut settled = 0;
            for (e, r) in entries.iter().zip(all) {
                let m = &e.model;
                if !is_stable(&poles(m)?, m.ts) || r.t.is_empty() {
                    continue;
                }
                let v = if kind == Kind::Step { dc_gain(&m.num[k], &m.den[k], m.ts).re } else { 0.0 };
                args.extend([real_row(vec![r.t[0], r.t[r.t.len() - 1]]), real_row(vec![v, v]), Value::chars("k:")]);
                settled += 1;
            }
            panel(it, (ny, nu), (i, j), args, settled)?;
        }
    }
    heading(it, title, ny * nu > 1)
}

/// `lsim`: one axes for each output, with the inputs in gray.
pub(super) fn simulation(it: &mut Interpreter, entries: &[Entry], all: &[Response], inputs: &[&[f64]]) -> R<()> {
    let ny = entries[0].model.ny;
    for i in 0..ny {
        let mut args = Vec::new();
        for (e, r) in entries.iter().zip(all) {
            line(it, &mut args, e, &r.t, &r.y[i])?;
        }
        for u in inputs {
            args.extend([real_col(all[0].t.clone()), real_col(u.to_vec()), Value::chars("k-")]);
        }
        panel(it, (ny, 1), (i, 0), args, inputs.len())?;
    }
    heading(it, "Linear Simulation Results", ny > 1)
}

/// The arguments of `plot` for one response; a discrete-time one is a staircase.
fn line(it: &mut Interpreter, args: &mut Vec<Value>, e: &Entry, t: &[f64], y: &[f64]) -> R<()> {
    let xy = vec![real_col(t.to_vec()), real_col(y.to_vec())];
    args.extend(if e.model.ts == 0.0 { xy } else { it.call_function("stairs", xy, 2)? });
    args.extend(e.style.clone());
    Ok(())
}

/// Draws the axes (i, j) of a grid. The last `aids` lines are gray and out of the legend.
fn panel(it: &mut Interpreter, (rows, cols): (usize, usize), (i, j): (usize, usize), args: Vec<Value>, aids: usize) -> R<()> {
    let several = rows * cols > 1;
    if several {
        it.call_function("subplot", vec![Value::num(rows as f64), Value::num(cols as f64), Value::num((i * cols + j + 1) as f64)], 0)?;
    }
    let lines = it.call_function("plot", args, 1)?.into_iter().next().unwrap_or_else(Value::empty);
    let ids = crate::gfx::ids_of(&lines).unwrap_or_default();
    if aids > 0 {
        let h = crate::gfx::handles(it, &ids[ids.len().saturating_sub(aids)..]);
        it.call_function("set", vec![h, Value::chars("Color"), real_row(vec![0.5, 0.5, 0.5]), Value::chars("HandleVisibility"), Value::chars("off")], 0)?;
    }
    if several && cols > 1 && i == 0 {
        it.call_function("title", vec![Value::chars(&format!("From: In({})", j + 1))], 0)?;
    }
    if !several || i + 1 == rows {
        it.call_function("xlabel", vec![Value::chars("Time (seconds)")], 0)?;
    }
    if !several {
        it.call_function("ylabel", vec![Value::chars("Amplitude")], 0)?;
    } else if j == 0 {
        it.call_function("ylabel", vec![Value::chars(&format!("To: Out({})", i + 1))], 0)?;
    }
    Ok(())
}

fn heading(it: &mut Interpreter, title: &str, several: bool) -> R<()> {
    it.call_function(if several { "sgtitle" } else { "title" }, vec![Value::chars(title)], 0)?;
    Ok(())
}
