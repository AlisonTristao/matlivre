//! Control System Toolbox functions.
//!
//! Not recorded from MATLAB yet: the expected values are the examples of the function reference
//! (mathworks.com/help/releases/R2023b/control) or worked out by hand.

use livre_lang::{Interpreter, OutputKind};

fn shown(src: &str) -> Vec<String> {
    let mut it = Interpreter::new();
    let _ = it.run_source(src);
    it.take_outputs()
        .into_iter()
        .filter_map(|o| match o.kind {
            OutputKind::Value { text, .. } => Some(text),
            OutputKind::Text(t) => Some(t),
            OutputKind::Error(e) => Some(format!("Error: {e}")),
            _ => None,
        })
        .collect()
}

/// Runs a script whose `assert` calls must all hold.
fn holds(src: &str) {
    assert_eq!(shown(src), Vec::<String>::new(), "{src}");
}

/// The poles of the reference pages of `dsort` and `esort`.
const POLES: &str = "p = [-0.2410+0.5573i; -0.2410-0.5573i; 0.1503; -0.0972; -0.2590];\n";

#[test]
fn dsort_orders_by_magnitude() {
    holds(&format!("{POLES}s = dsort(p);\nassert(isequal(s,[-0.2410+0.5573i; -0.2410-0.5573i; -0.2590; 0.1503; -0.0972]))\n"));
    holds(&format!("{POLES}[s,ndx] = dsort(p);\nassert(isequal(ndx,[1;2;5;3;4]) && isequal(s,p(ndx)))\n"));
}

#[test]
fn esort_orders_by_real_part() {
    holds(&format!("{POLES}s = esort(p);\nassert(isequal(s,[0.1503; -0.0972; -0.2410+0.5573i; -0.2410-0.5573i; -0.2590]))\n"));
    holds(&format!("{POLES}[s,ndx] = esort(p);\nassert(isequal(ndx,[3;4;1;2;5]) && isequal(s,p(ndx)))\n"));
}

#[test]
fn pole_sorting_keeps_shape_and_pairs() {
    holds("assert(isequal(esort([1 3 2]),[3 2 1]) && isequal(dsort([1 -3 2]),[-3 2 1]))\nassert(isempty(dsort([])) && isempty(esort([])))\n");
    // Two pairs with the same real part: each pole stays next to its conjugate.
    holds("p = [-1+2i; -1-2i; -1+5i; -1-5i; 4];\nassert(isequal(esort(p),[4; p(1:4)]))\n");
}

#[test]
fn pole_sorting_refuses_wrong_input() {
    assert_eq!(shown("dsort(magic(3))"), ["Error: The poles must be a vector."]);
    assert_eq!(shown("esort()"), ["Error: Not enough input arguments."]);
    assert_eq!(shown("esort(1,2)"), ["Error: Too many input arguments."]);
}
