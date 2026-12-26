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

#[test]
fn ctrb_and_obsv_reference_examples() {
    holds("A = [1 1; 4 -2]; B = [1 -1; 1 -1];\nassert(length(A) - rank(ctrb(A,B)) == 1)\n");
    holds("A = [1 1; 4 -2]; C = [-1 1; 1 -1];\nassert(length(A) - rank(obsv(A,C)) == 1)\n");
    holds("A = [-1.5 -2; 1 0];\nassert(isequal(ctrb(A,[0.5;0]),[0.5 -0.75; 0 0.5]) && isequal(obsv(A,[0 1]),[0 1; 1 0]))\n");
}

#[test]
fn ctrb_and_obsv_by_hand() {
    let a = "A = [0 1 0; 0 0 1; -6 -11 -6];\n";
    holds(&format!("{a}assert(isequal(ctrb(A,[0;0;1]),[0 0 1; 0 1 -6; 1 -6 25]) && isequal(obsv(A,[1 0 0]),eye(3)))\n"));
    // Several inputs and outputs: the blocks come in order.
    holds(&format!("{a}B = [1 2; 0 1; 3 0]; C = [1 0 2; 0 1 0];\nassert(isequal(ctrb(A,B),[B A*B A*A*B]) && isequal(obsv(A,C),[C; C*A; C*A*A]))\n"));
    // Complex matrices are transposed, not conjugated.
    holds("A = [0 1i; 1 0];\nassert(isequal(ctrb(A,[1i;0]),[1i 0; 0 1i]) && isequal(obsv(A,[1 0]),[1 0; 0 1i]))\n");
    holds("assert(isa(ctrb(single(2),3),'single') && isa(obsv(2,3),'double'))\n");
}

#[test]
fn ctrb_and_obsv_refuse_wrong_input() {
    assert_eq!(shown("ctrb([1 2],[1;2])"), ["Error: The A matrix must be square."]);
    assert_eq!(shown("ctrb(eye(2),[1 2 3])"), ["Error: The A and B matrices must have the same number of rows."]);
    assert_eq!(shown("obsv(eye(2),[1 2 3])"), ["Error: The A and C matrices must have the same number of columns."]);
    assert_eq!(shown("ctrb(eye(2))"), ["Error: Not enough input arguments."]);
    assert_eq!(shown("obsv(1,2,3)"), ["Error: Too many input arguments."]);
}

// ---- tf ------------------------------------------------------------------------------------

#[test]
fn tf_display_reference_examples() {
    assert_eq!(shown("sys = tf(1,[2,3,4])"), ["sys =\n \n         1\n  ---------------\n  2 s^2 + 3 s + 4\n \nContinuous-time transfer function."]);
    assert_eq!(
        shown("sys = tf([2,0],[4,0,3,-1],0.1)"),
        ["sys =\n \n        2 z\n  ---------------\n  4 z^3 + 3 z - 1\n \nSample time: 0.1 seconds\nDiscrete-time transfer function."]
    );
    assert_eq!(shown("s = tf('s')"), ["s =\n \n  s\n \nContinuous-time transfer function."]);
    assert_eq!(shown("z = tf('z',0.1)"), ["z =\n \n  z\n \nSample time: 0.1 seconds\nDiscrete-time transfer function."]);
    assert_eq!(
        shown("sys2 = tf([1,0,0],[1,2,3],0.1,'Variable','z^-1')"),
        ["sys2 =\n \n           1\n  -------------------\n  1 + 2 z^-1 + 3 z^-2\n \nSample time: 0.1 seconds\nDiscrete-time transfer function."]
    );
}

#[test]
fn tf_display_of_several_channels() {
    assert_eq!(
        shown("sys = tf({1 [1 0];[-1 2] 3},[1 0.3],0.2)"),
        ["sys =\n \n  From input 1 to output...\n          1\n   1:  -------\n       z + 0.3\n \n       -z + 2\n   2:  -------\n       z + 0.3\n \n  From input 2 to output...\n          z\n   1:  -------\n       z + 0.3\n \n          3\n   2:  -------\n       z + 0.3\n \nSample time: 0.2 seconds\nDiscrete-time transfer function."]
    );
    assert_eq!(
        shown("sys = tf({[1 -1];[1 2]},{[1 1];[1 4 5]})"),
        ["sys =\n \n  From input to output...\n       s - 1\n   1:  -----\n       s + 1\n \n           s + 2\n   2:  -------------\n       s^2 + 4 s + 5\n \nContinuous-time transfer function."]
    );
    assert_eq!(
        shown("sys1 = tf([2,4;3,5])"),
        ["sys1 =\n \n  From input 1 to output...\n   1:  2\n \n   2:  3\n \n  From input 2 to output...\n   1:  4\n \n   2:  5\n \nStatic gain."]
    );
}

#[test]
fn tf_disp_and_command_window() {
    assert_eq!(shown("G = tf(1,[1 1]);\ndisp(G)"), ["    1\n  -----\n  s + 1\n \nContinuous-time transfer function.\n"]);
    let mut it = Interpreter::new();
    it.command_window = true;
    it.run_source("G = tf(1,[1 1])").unwrap();
    let texts: Vec<String> = it.take_outputs().into_iter().filter_map(|o| if let OutputKind::Value { text, .. } = o.kind { Some(text) } else { None }).collect();
    assert_eq!(texts, ["\nG =\n \n    1\n  -----\n  s + 1\n \nContinuous-time transfer function.\n"]);
}

#[test]
fn tfdata_gives_aligned_coefficients() {
    // The shorter polynomial is padded, and leading zeros both share are dropped.
    holds("[n,d] = tfdata(tf(1,[1 2 3]),'v');\nassert(isequal(n,[0 0 1]) && isequal(d,[1 2 3]))\n");
    holds("[n,d] = tfdata(tf([0 0 3],[0 1 4]),'v');\nassert(isequal(n,[0 3]) && isequal(d,[1 4]))\n");
    // 1 / (1 - 0.5 z^-1) = z / (z - 0.5)
    holds("[n,d,Ts] = tfdata(tf(1,[1 -0.5],0.1,'Variable','z^-1'),'v');\nassert(isequal(n,[1 0]) && isequal(d,[1 -0.5]) && Ts == 0.1)\n");
    holds("[n,d,Ts] = tfdata(tf(1,[1 2]));\nassert(isequal(n,{[0 1]}) && isequal(d,{[1 2]}) && Ts == 0)\n");
    holds("[n,d] = tfdata(tf({1 [1 0]},[1 3]));\nassert(isequal(n,{[0 1] [1 0]}) && isequal(d,{[1 3] [1 3]}))\n");
}

#[test]
fn tf_class_and_properties() {
    holds("G = tf(1,[1 2],0.5);\nassert(strcmp(class(G),'tf') && isa(G,'lti') && isequal(G.Denominator,{[1 2]}) && G.Ts == 0.5 && strcmp(G.Variable,'z'))\n");
    holds("H = tf(tf(1,[1 2]));\nassert(isequal(H.Numerator,{[0 1]}))\nz = tf('z');\nassert(z.Ts == -1)\n");
}

#[test]
fn tf_refuses_wrong_input() {
    for (src, part) in [
        ("tf(1,[0 0])", "cannot be zero"),
        ("tf(1,[])", "row vectors"),
        ("tf([1;2],[1 2])", "row vectors"),
        ("tf({1 2},{1;2})", "same size"),
        ("tf('w')", "not a transfer function variable"),
        ("tf('s',0.1)", "continuous-time"),
        ("tf(1,[1 2],'Variable','z')", "discrete-time"),
        ("tf(1,[1 2],-3)", "sample time"),
        ("tf(1,[1 2],'InputName','u')", "not supported yet"),
    ] {
        let out = shown(src);
        assert!(out.len() == 1 && out[0].starts_with("Error: ") && out[0].contains(part), "{src}: {out:?}");
    }
}

#[test]
fn tf_does_not_get_in_the_way() {
    // A variable or a function of the user called tf wins, and digitalFilter keeps its own tf.
    holds("tf = true;\nassert(tf)\n");
    holds("assert(tf(2) == 4)\nfunction y = tf(x)\n  y = 2*x;\nend\n");
    holds("d = designfilt('lowpassfir','FilterOrder',4,'CutoffFrequency',0.3);\n[b,a] = tf(d);\nassert(isnumeric(b) && numel(b) == 5)\n");
}

// ---- get, set and questions about a model ----------------------------------------------------

#[test]
fn tf_properties_by_dot() {
    holds("G = tf(1,[1 2]);\nassert(isequal(G.num,{[0 1]}) && isequal(G.den{1},[1 2]) && G.ts == 0)\n");
    // A longer numerator pads the denominator, and one coefficient list can be changed in place.
    holds("G = tf(1,[1 2]);\nG.Numerator = [1 2 3];\nassert(isequal(G.num{1},[1 2 3]) && isequal(G.den{1},[0 1 2]))\n");
    holds("G = tf(1,[1 2]);\nG.den{1} = [1 5 6];\nassert(isequal(G.num{1},[0 0 1]) && isequal(G.den{1},[1 5 6]))\n");
    // The variable follows the sample time.
    holds("G = tf(1,[1 2]);\nG.Ts = 0.5;\nassert(strcmp(G.Variable,'z'))\nG.Variable = 'z^-1';\nG.num = 1;\nassert(isequal(G.num{1},[1 0]))\n");
    holds("G = tf(1,[1 2]);\nH = G;\nH.Ts = 1;\nassert(G.Ts == 0 && H.Ts == 1)\n");
}

#[test]
fn tf_get() {
    assert_eq!(shown("h = tf(1,[1 2],0.1);\nget(h)"), ["       Numerator: {[0 1]}\n     Denominator: {[1 2]}\n        Variable: 'z'\n              Ts: 0.1000\n\n"]);
    holds("h = tf(1,[1 2],0.1);\ns = get(h);\nassert(isstruct(s) && s.Ts == 0.1 && isequal(get(h,'num'),{[0 1]}))\n");
}

#[test]
fn tf_set() {
    holds("h = tf(1,[1 2]);\nset(h,'num',[1 2],'den',[1 3 4]);\n[n,d] = tfdata(h,'v');\nassert(isequal(n,[0 1 2]) && isequal(d,[1 3 4]))\n");
    holds("h = tf(1,[1 2]);\nk = set(h,'Ts',0.1);\nassert(h.Ts == 0 && k.Ts == 0.1)\n");
    // Inside a function, set changes the function's own variable.
    holds("h = tf(1,[1 2]);\nk = later(h);\nassert(h.Ts == 0 && k.Ts == 2)\nfunction g = later(g)\n  set(g,'Ts',2);\nend\n");
    // The set of graphics objects still works.
    let out = shown("p = plot(1:3);\nset(p,'LineWidth',3);\nassert(p.LineWidth == 3 && get(p,'LineWidth') == 3)\n");
    assert!(!out.iter().any(|t| t.starts_with("Error")), "{out:?}");
}

#[test]
fn tf_size_and_order() {
    assert_eq!(shown("size(tf({1 1;1 1},[1 2]))"), ["Transfer function with 2 outputs and 2 inputs.\n"]);
    holds("M = tf({1 [1 0];[-1 2] 3; 1 1},[1 0.3]);\nassert(isequal(size(M),[3 2]) && size(M,1) == 3 && size(M,2) == 2 && size(M,3) == 1 && ndims(M) == 2)\n[ny,nu] = size(M);\nassert(ny == 3 && nu == 2)\nassert(isequal(zeros(size(M)),zeros(3,2)))\n");
    // The example of the reference page: [1, 1/(s*(s+1)); 1/(s+2), 1/(s*(s+1)*(s+2))].
    holds("h = tf({1 1;1 1},{1 [1 1 0];[1 2] [1 3 2 0]});\nassert(order(h) == 6 && order(tf(1,[1 2 3])) == 2 && order(tf(4)) == 0)\n");
}

#[test]
fn tf_questions() {
    holds("G = tf(1,[1 2]);\nassert(isct(G) && ~isdt(G) && issiso(G) && ~isstatic(G) && isreal(G) && isfinite(G) && ~isempty(G) && isproper(G))\n");
    holds("D = tf(1,[1 2],0.1);\nassert(~isct(D) && isdt(D))\nK = tf(5);\nassert(isct(K) && isdt(K) && isstatic(K))\n");
    holds("assert(isempty(tf) && ~issiso(tf(ones(2))) && ~isreal(tf([1i 1],[1 2])) && ~isfinite(tf(Inf,[1 2])))\n");
    // The reference page's examples: s is improper, s/(s+1) is proper.
    holds("assert(~isproper(tf([1 0],1)) && isproper(tf([1 0],[1 1])))\n[p,H] = isproper(tf([1 0],[1 1]));\nassert(p && isequal(H.num,{[1 0]}))\n");
    holds("G = tf(1,[1 2]);\nassert(isreal(G,'elem') && islogical(isct(G)))\n");
}

#[test]
fn tf_access_refuses_wrong_input() {
    for (src, part) in [
        ("G.foo", "'foo'"),
        ("G.foo = 1;", "'foo'"),
        ("G.n", "ambiguous"),
        ("G.InputName", "not supported yet"),
        ("G.Variable = 'z';", "discrete-time"),
        ("G.Ts = -3;", "sample time"),
        ("G.den = [0 0];", "cannot be zero"),
        ("set(G,'Ts');", "pairs"),
        ("set(tf(1,[1 2]),'Ts',1);", "variable"),
        ("size(G,0)", "positive integer"),
        ("isct(G,1)", "Too many input"),
    ] {
        let out = shown(&format!("G = tf(1,[1 2]);\n{src}"));
        assert!(out.len() == 1 && out[0].starts_with("Error: ") && out[0].contains(part), "{src}: {out:?}");
    }
}

#[test]
fn tf_methods_leave_other_types_alone() {
    holds("assert(isequal(size(ones(2,3)),[2 3]) && isempty([]) && isreal(1) && ndims(ones(2,2,2)) == 3 && isequal(isfinite([1 Inf]),logical([1 0])))\norder = 3;\nassert(order == 3 && exist('isct') == 0)\n");
}
