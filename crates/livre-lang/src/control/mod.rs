//! Control System Toolbox. Each area has its own module. Functions are in a `NAMES` list with a
//! `call` dispatcher, and `call` here routes a name to its module. Methods of the model classes are in
//! a `METHODS` list with a `method` dispatcher, which `class::call` runs. `model`, `display`,
//! `metadata` and `plots` only serve the others, and `channels` also serves the subscripts and
//! brackets of the language.
//!
//! The definitions follow the function reference at mathworks.com/help/control (R2023b).

pub mod access;
pub mod analysis;
pub mod channels;
pub mod class;
pub mod construct;
pub mod convert;
pub mod descriptor;
pub mod display;
pub mod freqresp;
pub mod interconnect;
pub mod margins;
pub mod metadata;
pub mod model;
pub mod plots;
pub mod realization;
pub mod ss_interconnect;
pub mod ss_responses;
pub mod statespace;
pub mod timeresp;
pub mod transmission;
pub mod zpk_interconnect;

use crate::builtins::Ret;
use crate::interp::Interpreter;
use crate::value::*;

/// The function in `name`, if one of the control modules provides it.
pub fn call(it: &mut Interpreter, name: &str, a: &[Value], nargout: usize) -> Ret {
    if analysis::NAMES.contains(&name) {
        return analysis::call(it, name, a, nargout);
    }
    if realization::NAMES.contains(&name) {
        return realization::call(it, name, a, nargout);
    }
    if timeresp::NAMES.contains(&name) {
        return timeresp::call(it, name, a, nargout);
    }
    if margins::NAMES.contains(&name) {
        return margins::call(it, name, a, nargout);
    }
    if construct::NAMES.contains(&name) {
        return construct::call(it, name, a, nargout);
    }
    if class::NAMES.contains(&name) {
        return class::call(it, name, a, nargout);
    }
    Ok(None)
}
