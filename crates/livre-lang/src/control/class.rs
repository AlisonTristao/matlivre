//! The `tf` class: its definition, its methods, and the conversion between objects and
//! `model::Tf`.

use super::model::{Poly, Tf, Variable};
use crate::builtins::{one, Ret};
use crate::class::{ClassDef, Object};
use crate::cplx::C;
use crate::error::{rt, LangError};
use crate::interp::{Interpreter, OutputKind};
use crate::value::*;
use std::cell::RefCell;
use std::rc::Rc;

pub const NAMES: &[&str] = &["matlivre_tf_method"];

pub(super) const PROPS: &[&str] = &["Numerator", "Denominator", "Variable", "Ts"];
/// The methods implemented here; `all_methods` has those of the other modules too.
const METHODS: &[&str] = &["tfdata", "disp"];
/// The classes `isa` also accepts for a tf.
const ANCESTORS: &[&str] = &["numlti", "lti", "DynamicSystem", "InputOutputModel"];

fn all_methods() -> impl Iterator<Item = &'static &'static str> {
    use super::{access, analysis, freqresp, interconnect, timeresp};
    [METHODS, access::METHODS, analysis::METHODS, freqresp::METHODS, interconnect::METHODS, timeresp::METHODS].into_iter().flatten()
}

fn tf_class() -> Rc<ClassDef> {
    thread_local! {
        static DEF: Rc<ClassDef> = build_class();
    }
    DEF.with(|d| d.clone())
}

fn build_class() -> Rc<ClassDef> {
    let mut src = String::from("classdef tf\n  properties\n");
    for p in PROPS {
        src += &format!("    {p}\n");
    }
    src += "  end\n  methods\n";
    for m in all_methods() {
        src += &format!("    function varargout = {m}(obj, varargin)\n      varargout = matlivre_tf_method('{m}', nargout, obj, varargin{{:}});\n    end\n");
    }
    src += "  end\nend\n";
    let ast = crate::class::parse_classdef(&src).expect("built-in class source parses");
    let mut def = ClassDef::build(ast, &[]);
    def.ancestors.extend(ANCESTORS.iter().map(|a| a.to_string()));
    Rc::new(def)
}

/// Whether the object is a `tf` of this toolbox (not a user's own class of that name).
pub fn is_tf(o: &Object) -> bool {
    o.class.name == "tf" && o.class.is_a("lti")
}

// ---- object <-> model ----------------------------------------------------------------------

pub(super) fn to_value(m: &Tf) -> Value {
    let props = vec![cell_of(m, &m.num), cell_of(m, &m.den), Value::chars(m.variable.text()), Value::num(m.ts)];
    Value::Object(Object { class: tf_class(), props: Rc::new(RefCell::new(props)) })
}

pub(super) fn from_object(o: &Object) -> Result<Tf, LangError> {
    let get = |p: &str| o.get(p).unwrap_or_else(Value::empty);
    let (ny, nu, num) = channels(&get("Numerator"))?;
    let (_, _, den) = channels(&get("Denominator"))?;
    let ts = get("Ts").scalar()?;
    let variable = Variable::parse(&get("Variable").text()?).unwrap_or(Variable::default_for(ts));
    Ok(Tf { ny, nu, num, den, variable, ts })
}

/// The coefficients of every channel, as an ny-by-nu cell array of row vectors.
pub(super) fn cell_of(m: &Tf, polys: &[Poly]) -> Value {
    Value::Cell(CellArray::new(m.ny, m.nu, polys.iter().map(row_of).collect()))
}

fn row_of(p: &Poly) -> Value {
    Value::Num(Matrix::complex(vec![1, p.len()], p.iter().map(|c| c.re).collect(), p.iter().map(|c| c.im).collect()))
}

/// The size and the coefficients in a cell array of row vectors, or in one row vector.
pub(super) fn channels(v: &Value) -> Result<(usize, usize, Vec<Poly>), LangError> {
    match v {
        Value::Cell(c) if c.dims.len() == 2 => Ok((c.rows(), c.cols(), c.data.iter().map(poly_of).collect::<Result<_, _>>()?)),
        Value::Cell(_) => rt("Arrays of models are not supported yet."),
        v => Ok((1, 1, vec![poly_of(v)?])),
    }
}

fn poly_of(v: &Value) -> Result<Poly, LangError> {
    match v {
        Value::Num(m) if m.kind != Kind::Char && m.is_2d() && m.rows() == 1 && !m.is_empty() => Ok(entries(m)),
        _ => rt("Numerators and denominators must be nonempty numeric row vectors, or cell arrays of them."),
    }
}

pub(super) fn entries(m: &Matrix) -> Vec<C> {
    (0..m.numel()).map(|i| C::new(m.data[i], m.im_at(i))).collect()
}

// ---- methods -------------------------------------------------------------------------------

/// `matlivre_tf_method(method, nargout, obj, args...)`: the class methods take their outputs from a cell.
pub fn call(it: &mut Interpreter, _name: &str, a: &[Value], _nargout: usize) -> Ret {
    use super::{access, analysis, freqresp, interconnect, timeresp};
    let [which, wanted, args @ ..] = a else {
        return rt("Not enough input arguments.");
    };
    let (which, wanted) = (which.text()?, wanted.as_usize()?);
    // In these the model is not always the first argument, or not the only one.
    if interconnect::METHODS.contains(&which.as_str()) {
        return one(Value::Cell(CellArray::row(interconnect::call(&which, args)?)));
    }
    if timeresp::METHODS.contains(&which.as_str()) {
        return one(Value::Cell(CellArray::row(timeresp::method(it, &which, args, wanted)?)));
    }
    if freqresp::METHODS.contains(&which.as_str()) {
        return one(Value::Cell(CellArray::row(freqresp::method(it, &which, args, wanted)?)));
    }
    let [Value::Object(o), rest @ ..] = args else {
        return rt("The first argument must be a tf model.");
    };
    let m = from_object(o)?;
    let outputs = match which.as_str() {
        "tfdata" => tfdata(&m, rest)?,
        "disp" => {
            it.emit(OutputKind::Text(super::display::body(&m) + "\n"));
            Vec::new()
        }
        other if analysis::METHODS.contains(&other) => analysis::method(it, other, &m, rest, wanted)?,
        other => access::call(it, other, &m, rest, wanted)?,
    };
    one(Value::Cell(CellArray::row(outputs)))
}

/// `[num,den,Ts] = tfdata(G)`; with `'v'`, a model of one channel gives row vectors instead of
/// cell arrays.
fn tfdata(m: &Tf, options: &[Value]) -> Result<Vec<Value>, LangError> {
    let vectors = match options {
        [] => false,
        [v] if v.is_text() && v.text()?.eq_ignore_ascii_case("v") => true,
        _ => return rt("The only option of tfdata is 'v'."),
    };
    if vectors && m.num.len() == 1 {
        return Ok(vec![row_of(&m.num[0]), row_of(&m.den[0]), Value::num(m.ts)]);
    }
    Ok(vec![cell_of(m, &m.num), cell_of(m, &m.den), Value::num(m.ts)])
}
