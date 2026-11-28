//! The builtin geometry modules against OpenSCAD's own `.csg` export: each case is a module
//! call with literal arguments (children included), written once into a `.scad` file for
//! OpenSCAD and evaluated here through `isc_scad::modules`, and the two trees must match
//! (numbers to the six significant digits OpenSCAD prints), as must the warnings OpenSCAD
//! gives for the case's line. Skips where the OpenSCAD binary is missing.

use isc_csg::{Call, Value as CV};
use isc_scad::ast::{BinOp, CallKind, Expr, ExprKind, Lit, UnOp};
use isc_scad::modules::{instantiate_with, takes_children_with, Options};
use isc_scad::params::{Arg, Args};
use isc_scad::value::{num_to_string, Range, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

fn openscad() -> Option<PathBuf> {
    let p = std::env::var_os("ISC_OPENSCAD").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Program Files\OpenSCAD (Nightly)\openscad.com"));
    p.is_file().then_some(p)
}

/// A literal expression's value (with arithmetic, for 1/0 and the like).
fn literal(e: &Expr) -> Value {
    match &e.kind {
        ExprKind::Lit(Lit::Undef) => Value::Undef,
        ExprKind::Lit(Lit::Bool(b)) => Value::Bool(*b),
        ExprKind::Lit(Lit::Num(x)) => Value::Num(*x),
        ExprKind::Lit(Lit::Str(s)) => Value::Str(s.clone()),
        ExprKind::Vector(v) => Value::vec(v.iter().map(literal).collect()),
        ExprKind::Unary(UnOp::Negate, x) => literal(x).neg(),
        ExprKind::Unary(UnOp::Not, x) => literal(x).not(),
        ExprKind::Binary(op, a, b) => {
            let (a, b) = (literal(a), literal(b));
            match op {
                BinOp::Plus => a.add(&b),
                BinOp::Minus => a.sub(&b),
                BinOp::Multiply => a.mul(&b),
                BinOp::Divide => a.div(&b),
                _ => panic!("operator {op:?} in a case"),
            }
        }
        ExprKind::Range { begin, step, end } => Value::Range(Range {
            begin: literal(begin).to_f64(),
            step: step.as_ref().map_or(1.0, |s| literal(s).to_f64()),
            end: literal(end).to_f64(),
        }),
        k => panic!("not a literal: {k:?}"),
    }
}

/// The calls a statement makes, evaluated through the modules (children first, as the
/// module asks), with the special variables of the scope.
fn eval(call: &isc_scad::ast::Call, specials: &HashMap<String, Value>, opts: &Options, warnings: &mut Vec<String>) -> Vec<Call> {
    let CallKind::Module { name, args, children } = &call.kind else { panic!("if in a case") };
    let args: Args = args
        .iter()
        .map(|a| Arg { name: (!a.name.is_empty()).then(|| a.name.clone()), value: a.expr.as_ref().map_or(Value::Undef, |e| literal(e)) })
        .collect();
    let mut inner = specials.clone();
    for a in &args {
        if let Some(n) = &a.name {
            if n.starts_with('$') {
                inner.insert(n.to_string(), a.value.clone());
            }
        }
    }
    let takes = takes_children_with(name, opts).unwrap_or_else(|| panic!("{name} is not a module"));
    let mut kids = Vec::new();
    if takes {
        for c in &children.calls {
            kids.extend(eval(c, &inner, opts, warnings));
        }
    }
    let lookup = |n: &str| specials.get(n).cloned();
    match instantiate_with(name, args, &lookup, kids, !children.calls.is_empty(), call.loc.line as usize, opts, warnings) {
        Some(Some(c)) => vec![c],
        Some(None) => vec![],
        None => panic!("{name} not instantiated"),
    }
}

fn same_num(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a == b || num_to_string(a) == num_to_string(b) || (a - b).abs() <= 1e-5 * a.abs().max(b.abs())
}

fn same_value(a: &CV, b: &CV) -> bool {
    match (a, b) {
        (CV::Num(x), CV::Num(y)) => same_num(*x, *y),
        (CV::Vec(x), CV::Vec(y)) => x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same_value(x, y)),
        _ => a == b,
    }
}

fn same_call(a: &Call, b: &Call) -> bool {
    a.name == b.name
        && a.args.len() == b.args.len()
        && a.args.iter().zip(&b.args).all(|(x, y)| x.name == y.name && same_value(&x.value, &y.value))
        && a.children.len() == b.children.len()
        && a.children.iter().zip(&b.children).all(|(x, y)| same_call(x, y))
}

/// OpenSCAD's warnings: those with a location ("WARNING: <message> in file <f>, line <n>")
/// by line, and the messages logged without one (deprecations among them, kept with their
/// "DEPRECATED: " prefix).
fn warnings_by_line(stderr: &str) -> (HashMap<usize, Vec<String>>, HashSet<String>) {
    let mut out: HashMap<usize, Vec<String>> = HashMap::new();
    let mut unlocated = HashSet::new();
    for l in stderr.lines() {
        let l = l.trim_end();
        if l.starts_with("DEPRECATED: ") {
            unlocated.insert(l.to_string());
            continue;
        }
        let Some(rest) = l.strip_prefix("WARNING: ") else { continue };
        let located = rest.rfind(" in file ").and_then(|at| rest[at..].rsplit_once(", line ").and_then(|(_, n)| n.trim().parse().ok()).map(|n: usize| (at, n)));
        match located {
            Some((at, n)) => out.entry(n).or_default().push(rest[..at].to_string()),
            None => {
                unlocated.insert(rest.to_string());
            }
        }
    }
    (out, unlocated)
}

/// Runs the cases through OpenSCAD (in `dir`, with `flags`) and through the modules, and
/// returns the failures.
fn run(bin: &Path, dir: &Path, cases: &[&str], flags: &[&str], opts: &Options) -> Vec<String> {
    let src: String = cases.iter().map(|c| format!("group() {{ {c} }}\n")).collect();
    let scad = dir.join("cases.scad");
    std::fs::write(&scad, &src).unwrap();
    let out = Command::new(bin).current_dir(dir).args(flags).args(["-o", "cases.csg", "cases.scad"]).output().unwrap();
    // OpenSCAD writes its warnings to stdout or stderr depending on the build: read both.
    let stderr = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let csg = std::fs::read_to_string(dir.join("cases.csg")).unwrap_or_else(|_| panic!("OpenSCAD failed: {stderr}"));
    let oracle = isc_csg::parse(&csg).unwrap();
    assert_eq!(oracle.len(), cases.len(), "one group per case");
    let (oracle_warnings, unlocated) = warnings_by_line(&stderr);

    let parsed = isc_scad::parse_source(src.as_bytes(), &scad, &isc_scad::Loader::default()).unwrap();
    let base: HashMap<String, Value> = [("$fn", 0.0), ("$fa", 12.0), ("$fs", 2.0), ("$t", 0.0)].into_iter().map(|(k, v)| (k.to_string(), Value::Num(v))).collect();
    let mut failures = Vec::new();
    for (i, (case, call)) in cases.iter().zip(&parsed.file.scope.calls).enumerate() {
        let mut warnings = Vec::new();
        let mine = eval(call, &base, opts, &mut warnings);
        let theirs = &oracle[i];
        let ok = mine.len() == 1 && mine[0].children.len() == theirs.children.len() && mine[0].children.iter().zip(&theirs.children).all(|(a, b)| same_call(a, b));
        if !ok {
            failures.push(format!("{case}\n  openscad: {}\n  modules:  {}", isc_csg::write(&theirs.children).trim(), isc_csg::write(&mine[0].children).trim()));
        }
        // Messages OpenSCAD logs without a location are only checked to appear somewhere.
        let (loose, mine_w): (Vec<String>, Vec<String>) = warnings.into_iter().partition(|w| w.starts_with("DEPRECATED: ") || unlocated.contains(w));
        for w in loose.iter().filter(|w| !unlocated.contains(*w)) {
            failures.push(format!("{case}\n  not in OpenSCAD's output: {w}"));
        }
        let theirs_w = oracle_warnings.get(&(i + 1)).cloned().unwrap_or_default();
        if mine_w != theirs_w {
            failures.push(format!("{case}\n  openscad warnings: {theirs_w:?}\n  modules warnings:  {mine_w:?}"));
        }
    }
    failures
}

const CASES: &[&str] = &[
    // cube
    "cube();",
    "cube(2);",
    "cube([1, 2, 3]);",
    "cube([1, 2, 3], center = true);",
    "cube(size = [1, 2, 3], true);",
    "cube(center = true);",
    "cube([1, 2]);",
    "cube(\"a\");",
    "cube([1, \"a\", 3]);",
    "cube(-1);",
    "cube(1/0);",
    "cube(size = 2, center = 1);",
    "cube(1, true, 5);",
    "cube(q = 1);",
    "cube(size = 1, size = 2);",
    "cube() sphere();",
    // sphere
    "sphere();",
    "sphere(2);",
    "sphere(r = 3);",
    "sphere(d = 4);",
    "sphere(r = 1, d = 4);",
    "sphere($fn = 10);",
    "sphere(r = 2, $fa = 5, $fs = 0.1);",
    "sphere(1, $fn = -3);",
    "sphere(1, $fs = 0);",
    "sphere(1, $fa = -1, $fn = 2.5);",
    "sphere(style = \"octa\");",
    "sphere(style = \"bad\");",
    "sphere(style = 1);",
    "sphere(\"a\");",
    "sphere(-1);",
    "sphere(r = 1/0);",
    // cylinder
    "cylinder();",
    "cylinder(10);",
    "cylinder(h = 20, r = 2, center = true, $fn = 24);",
    "cylinder(10, 2, 3);",
    "cylinder(10, 2, 3, true);",
    "cylinder(h = 5, r1 = 1, r2 = 2);",
    "cylinder(h = 5, d = 4);",
    "cylinder(h = 5, d1 = 2, d2 = 6);",
    "cylinder(h = 5, r = 1, r1 = 3);",
    "cylinder(h = 5, r = 1, d2 = 3);",
    "cylinder(h = 5, d = 2, r = 7);",
    "cylinder(h = 5, r1 = 0, r2 = 0);",
    "cylinder(h = \"a\");",
    "cylinder(h = -1);",
    "cylinder(center = 1);",
    "cylinder(h = 3, d1 = 2, r2 = 1);",
    "cylinder(h = 3, r1 = 2, d1 = 1);",
    // polyhedron
    "polyhedron([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]]);",
    "polyhedron(points = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], faces = [[0, 1, 2, 3]], convexity = 4);",
    "polyhedron([[0, 0], [1, 0, 0], [0, 1, 0], \"x\"], [[0, 1, 2], [0, 9, 1, 2], [0, \"a\", 1, 2], 5, [0, 1]]);",
    "polyhedron(5);",
    "polyhedron([[0, 0, 0]], 3);",
    "polyhedron(points = [[0, 0, 0], [1, 0, 0], [0, 1, 0]], triangles = [[0, 1, 2]]);",
    "polyhedron([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], convexity = -2);",
    "polyhedron([[0, 0, 1/0], [1, 0, 0], [0, 1, 0]], [[0.5, 1.9, 2]]);",
    "polyhedron([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], 2.9);",
    // square
    "square();",
    "square(2);",
    "square([2, 3], center = true);",
    "square([2, 3, 4]);",
    "square(\"x\");",
    "square([1, \"a\"]);",
    "square([1, 1/0]);",
    // circle
    "circle();",
    "circle(5);",
    "circle(d = 4);",
    "circle(r = 2, $fn = 7);",
    "circle(r = 1, d = 1);",
    "circle(\"a\");",
    "circle(0);",
    // polygon
    "polygon([[0, 0], [1, 0], [0, 1]]);",
    "polygon([[0, 0], [2, 0], [2, 2], [0, 2], [0.5, 0.5], [1, 0.5], [1, 1]], [[0, 1, 2, 3], [4, 5, 6]], 3);",
    "polygon(points = [[0, 0], [1, 0], [0, 1]], paths = [[0, 1, 2, 7], \"x\", []]);",
    "polygon([[0, 0], [1, 0], [0, 1]], paths = 5);",
    "polygon(\"x\");",
    "polygon([[0, 0, 0], [1, 0], [0, 1/0]]);",
    "polygon([[0, 0], [1, 0], [0, 1]], paths = []);",
    "polygon([[0, 0], [1, 0], [0, 1]], [[0, 1, 2]], convexity = 0);",
    // translate
    "translate([1, 2, 3]) cube();",
    "translate([1, 2]) cube();",
    "translate(5) cube();",
    "translate([1, 1/0, 0]) cube();",
    "translate(v = [1, 2, 3]) cube();",
    "translate([\"a\", 1]) cube();",
    "translate([1, 2, 3, 4]) cube();",
    "translate([1, 0, 0]) { cube(); sphere(); }",
    "translate([1, 0, 0]);",
    "translate([1, 0, 0], $fn = 7) sphere();",
    // rotate
    "rotate(30) cube();",
    "rotate([10, 20, 30]) cube();",
    "rotate([10, 20]) cube();",
    "rotate([45]) cube();",
    "rotate([]) cube();",
    "rotate([1, 2, 3, 4]) cube();",
    "rotate(a = 90, v = [1, 0, 0]) cube();",
    "rotate(a = 33, v = [1, 1, 1]) cube();",
    "rotate(a = 60, v = [0, 0, 0]) cube();",
    "rotate(a = 60, v = [1, 2]) cube();",
    "rotate([10, 20, 30], v = [1, 0, 0]) cube();",
    "rotate(\"x\") cube();",
    "rotate(a = 10, v = \"x\") cube();",
    "rotate(a = \"y\", v = [1, 2]) cube();",
    "rotate(a = \"y\", v = \"z\") cube();",
    "rotate(v = [1, 0, 0]) cube();",
    "rotate([10, \"a\", 30]) cube();",
    "rotate([10, \"a\", 30], v = 1) cube();",
    "rotate(-450) cube();",
    "rotate(a = 1e300) cube();",
    "rotate(a = [1, 2, 1/0]) cube();",
    "rotate(a = 45, v = [1, \"a\", 0]) cube();",
    "rotate(a = 120) cube();",
    "rotate(a = 1/0) cube();",
    "rotate(a = 30, v = [1/0, 0, 0]) cube();",
    // scale
    "scale(2) cube();",
    "scale([1, 2, 3]) cube();",
    "scale([2, 3]) cube();",
    "scale(\"x\") cube();",
    "scale([2, \"a\", 3]) cube();",
    "scale([0, 1, 1]) cube();",
    "scale([1, 2, 3, 4]) cube();",
    "scale(v = -1) cube();",
    "scale([1, 1/0, 1]) cube();",
    // mirror
    "mirror([1, 0, 0]) cube();",
    "mirror([1, 1, 0]) cube();",
    "mirror([0, 1]) cube();",
    "mirror() cube();",
    "mirror([0, 0, 0]) cube();",
    "mirror(\"x\") cube();",
    "mirror([1, 2, 3]) cube();",
    "mirror([1, \"a\", 3]) cube();",
    // multmatrix
    "multmatrix([[1, 0, 0, 10], [0, 1, 0, 20], [0, 0, 1, 30]]) cube();",
    "multmatrix([[2, 0, 0, 1], [0, 2, 0, 2], [0, 0, 2, 3], [0, 0, 0, 2]]) cube();",
    "multmatrix([[1, 2], [3, 4]]) cube();",
    "multmatrix([[1, \"a\", 3, 4], 5, [1, 2, 3, 4, 5]]) cube();",
    "multmatrix(5) cube();",
    "multmatrix() cube();",
    "multmatrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 2, 3, 1]]) cube();",
    "multmatrix(m = [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) cube();",
    "multmatrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]) cube();",
    "multmatrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [9, 9, 9, 9]]) cube();",
    "translate([1, 0, 0]) rotate(30) scale(2) cube();",
    // booleans and group
    "union() { cube(); sphere(); }",
    "difference() { cube(); sphere(); }",
    "intersection() { cube(); sphere(); }",
    "union();",
    "group() cube();",
    "union(5) cube();",
    "difference(x = 1) cube();",
    // color
    "color(\"red\") cube();",
    "color(\"Red\") cube();",
    "color(\"#ff0000\") cube();",
    "color(\"#f00\") cube();",
    "color(\"#ff000080\") cube();",
    "color(\"#f008\") cube();",
    "color(\"#ggg\") cube();",
    "color(\"#12345\") cube();",
    "color(\"nonsense\") cube();",
    "color([1, 0, 0]) cube();",
    "color([0.2, 0.4, 0.6, 0.8]) cube();",
    "color([1]) cube();",
    "color([2, -1, 0]) cube();",
    "color([0.5, \"a\", 0.5, 0.5, 9]) cube();",
    "color(\"red\", 0.5) cube();",
    "color(c = \"blue\", alpha = 0.25) cube();",
    "color(alpha = 0.3) cube();",
    "color() cube();",
    "color(5) cube();",
    "color(\"xkcd:cloudy blue\") cube();",
    "color(\"XKCD:Purple\") cube();",
    "color(\"xkcd:nonsense\") cube();",
    "color(\"purple\") cube();",
    "color(\"transparent\") cube();",
    "color([0.1, 0.2, 0.3], 2) cube();",
    "color(\"lightgoldenrodyellow\") cube();",
    "color(\"red\", \"x\") cube();",
    // render
    "render() cube();",
    "render(5) cube();",
    "render(convexity = 2.7) cube();",
    "render(\"x\") cube();",
    "render(convexity = -3) cube();",
    // hull, minkowski, fill, resize
    "hull() { cube(); sphere(); }",
    "hull(3) cube();",
    "minkowski() { cube(); sphere(); }",
    "minkowski(convexity = 3) cube();",
    "minkowski(-1) cube();",
    "fill() square();",
    "resize([1, 2, 3]) cube();",
    "resize([1, 2]) cube();",
    "resize(newsize = [1, 0, 3], auto = true) cube();",
    "resize([1, 2, 3], [true, false, 1]) cube();",
    "resize([1, 2, 3], auto = [true], convexity = 2) cube();",
    "resize(5) cube();",
    "resize([1, \"a\", 3, 4], auto = 1) cube();",
    // offset
    "offset() square();",
    "offset(2) square();",
    "offset(r = 2, $fn = 8) square();",
    "offset(delta = 2) square();",
    "offset(delta = 2, chamfer = true) square();",
    "offset(r = 1, delta = 2) square();",
    "offset(delta = -1, chamfer = 1) square();",
    "offset(\"x\") square();",
    "offset(r = 1, $fa = 0, $fn = -1) square();",
    "offset(r = \"x\", delta = 3) square();",
    // linear_extrude
    "linear_extrude() square();",
    "linear_extrude(10) square();",
    "linear_extrude(height = 10, center = true) square();",
    "linear_extrude(h = 5) square();",
    "linear_extrude(height = 5, h = 3) square();",
    "linear_extrude(10, twist = 90, slices = 20) square();",
    "linear_extrude(10, scale = 2) square();",
    "linear_extrude(10, scale = [1, 2]) square();",
    "linear_extrude(10, scale = [3, 3]) square();",
    "linear_extrude(10, scale = -1) square();",
    "linear_extrude(10, scale = \"x\") square();",
    "linear_extrude(10, scale = [1, 1/0]) square();",
    "linear_extrude(10, segments = 5) square();",
    "linear_extrude(10, slices = 0) square();",
    "linear_extrude(10, slices = 2.7, segments = 3) square();",
    "linear_extrude(10, slices = \"x\") square();",
    "linear_extrude(10, slices = 1/0) square();",
    "linear_extrude(10, segments = -4) square();",
    "linear_extrude(10, convexity = 5) square();",
    "linear_extrude(10, convexity = 0.5) square();",
    "linear_extrude(v = [1, 0, 1]) square();",
    "linear_extrude(v = [0, 0, 2], height = 3) square();",
    "linear_extrude(v = [1, 2]) square();",
    "linear_extrude(height = -5) square();",
    "linear_extrude(height = \"x\") square();",
    "linear_extrude(height = 1/0) square();",
    "linear_extrude(10, twist = 1/0) square();",
    "linear_extrude(10, $fn = 12) square();",
    "linear_extrude(v = [0, 0, -1]) square();",
    "linear_extrude(v = [0, 0, 0]) square();",
    "linear_extrude(v = [1, 0, 0], height = 4) square();",
    "linear_extrude(10, true, convexity = 2, twist = -30, scale = [0.5, 0.25]) square();",
    // rotate_extrude
    "rotate_extrude() square();",
    "rotate_extrude(angle = 90) square();",
    "rotate_extrude(a = 180) square();",
    "rotate_extrude(angle = 720) square();",
    "rotate_extrude(angle = -360) square();",
    "rotate_extrude(angle = 90, start = 45) square();",
    "rotate_extrude(start = 30) square();",
    "rotate_extrude(convexity = 10, $fn = 6) square();",
    "rotate_extrude(convexity = 1) square();",
    "rotate_extrude(angle = \"x\") square();",
    "rotate_extrude($fn = 5) square();",
    "rotate_extrude(90, 10, 3) square();",
    "rotate_extrude(angle = 90, a = 45) square();",
    "rotate_extrude($fn = 5) circle(1);",
    // projection
    "projection() cube();",
    "projection(cut = true) cube();",
    "projection(true, 3) cube();",
    "projection(cut = 1) cube();",
    // import
    "import(\"a.stl\");",
    "import(file = \"a.stl\", convexity = 3, center = true);",
    "import(\"b.svg\");",
    "import(\"b.svg\", dpi = 96, id = \"x\", layer = \"L\");",
    "import(\"b.svg\", dpi = 0);",
    "import(\"b.svg\", dpi = -1, origin = [1, 2]);",
    "import(\"c.dxf\", layer = \"0\", origin = [1, 2], scale = 2);",
    "import(\"c.dxf\", origin = [1, 1/0], scale = -1);",
    "import(\"c.dxf\", origin = \"x\", layer = 5);",
    "import(filename = \"a.stl\");",
    "import(\"missing.stl\");",
    "import();",
    "import(\"sub/d.off\");",
    "import(\"sub/../a.stl\");",
    "import(\"./sub/d.off\", 3, 4);",
    "import(\"A.STL\");",
    "import(\"a.stl\", layername = \"z\", id = 7);",
    "import(\"a.stl\") cube();",
    // surface
    "surface(\"e.dat\");",
    "surface(file = \"e.dat\", center = true, invert = true, convexity = 3);",
    "surface();",
    "surface(\"e.png\", center = 1, invert = \"x\");",
    // text
    "text(\"hello\");",
    "text(\"hello\", 5);",
    "text(text = \"hi\", size = 3, font = \"Liberation Sans:style=Bold\", halign = \"center\", valign = \"top\", spacing = 1.5);",
    "text(\"abc\", em = 10);",
    "text(\"abc\", size = 4, em = 10);",
    "text(\"abc\", direction = \"rtl\");",
    "text(\"abc\", direction = \"xyz\");",
    "text(\"abc\", direction = \"TTB\");",
    "text(\"abc\", script = \"latin\");",
    "text(\"abc\", script = \"ab\");",
    "text(\"abc\", script = \"arab\");",
    "text(\"abc\", script = \"zyyy\");",
    "text(\"\u{645}\u{631}\u{62d}\u{628}\u{627}\");",
    "text(\"\u{5e9}\u{5dc}\u{5d5}\u{5dd}\");",
    "text(\"\u{41f}\u{440}\u{438}\u{432}\u{435}\u{442}\");",
    "text(\"\u{65e5}\u{672c}\u{8a9e}\");",
    "text(\"\u{3072}\u{3089}\u{304c}\u{306a}\");",
    "text(\"\u{39a}\u{3b1}\u{3bb}\u{3b7}\");",
    "text(\"123 !?\");",
    "text(\"a\u{3b1}\");",
    "text(\"\");",
    "text();",
    "text(5);",
    "text(\"x\", size = \"big\", spacing = \"wide\", halign = 3);",
    "text(\"x\", $fn = 16);",
    "text(\"x\", language = \"de\", valign = \"baseline\");",
    "text(\"x\", $fs = 0, $fa = -1);",
    // roof (disabled)
    "roof() square();",
];

const ROOF_CASES: &[&str] = &[
    "roof() square();",
    "roof(\"straight\") square();",
    "roof(method = \"bad\", convexity = 3) square();",
    "roof(convexity = 1/0) square();",
    "roof(5, $fn = 7) square();",
];

#[test]
fn modules_match_openscad() {
    let Some(bin) = openscad() else {
        eprintln!("skipped: no OpenSCAD binary");
        return;
    };
    let dir = std::env::temp_dir().join(format!("isc_modules_oracle_{}", std::process::id()));
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    for f in ["a.stl", "b.svg", "c.dxf", "e.dat", "sub/d.off"] {
        std::fs::write(dir.join(f), "").unwrap();
    }
    let opts = Options { file: Some(dir.join("cases.scad")), cwd: Some(dir.clone()), roof: false };
    // An absolute path elsewhere on the drive, made relative in the print.
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml").to_string_lossy().replace('\\', "/");
    let abs_case = format!("import(\"{manifest}\");");
    let mut cases: Vec<&str> = CASES.to_vec();
    cases.push(&abs_case);
    let mut failures = run(&bin, &dir, &cases, &[], &opts);
    let roof_opts = Options { roof: true, ..opts };
    failures.extend(run(&bin, &dir, ROOF_CASES, &["--enable=roof"], &roof_opts));
    let _ = std::fs::remove_dir_all(&dir);
    let total = cases.len() + ROOF_CASES.len();
    eprintln!("{} cases, {} failures", total, failures.len());
    for f in &failures {
        eprintln!("{f}\n");
    }
    assert!(failures.is_empty(), "{} of {total} cases differ from OpenSCAD", failures.len());
}

