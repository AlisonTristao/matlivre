//! Control System Toolbox. Each area has its own module with a `NAMES` list and a `call`
//! dispatcher; `call` here routes a name to its module.
//!
//! The definitions follow the function reference at mathworks.com/help/control (R2023b).

pub mod access;
pub mod analysis;
pub mod class;
pub mod construct;
pub mod display;
mod model;
pub mod realization;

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
    if construct::NAMES.contains(&name) {
        return construct::call(it, name, a, nargout);
    }
    if class::NAMES.contains(&name) {
        return class::call(it, name, a, nargout);
    }
    Ok(None)
}
