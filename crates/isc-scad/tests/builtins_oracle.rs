//! OpenSCAD's builtin functions against OpenSCAD itself: each case is a call written in
//! OpenSCAD, echoed by the nightly at `C:\Program Files\OpenSCAD (Nightly)\openscad.com`
//! (or ISC_OPENSCAD), and evaluated here with `isc_scad::builtins::call` on arguments built
//! from the same source. The echoed value and the warnings each call prints must match.
//! Skips where the oracle is absent.

use isc_scad::ast::{BinOp, Expr, ExprKind, Lit, UnOp};
use isc_scad::builtins::{self, Host};
use isc_scad::params::Arg;
use isc_scad::value::{Range, Value};
use std::path::{Path, PathBuf};

fn oracle() -> Option<PathBuf> {
    let p = std::env::var_os("ISC_OPENSCAD").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Program Files\OpenSCAD (Nightly)\openscad.com"));
    p.is_file().then_some(p)
}

/// The module stack the parent_module cases run in, outermost first.
const STACK: [&str; 2] = ["outer", "inner"];

struct TestHost {
    warnings: Vec<String>,
    specials: Vec<(String, Value)>,
    stack: Vec<String>,
}

impl Host for TestHost {
    fn warn(&mut self, message: String) {
        self.warnings.push(message);
    }
    fn parent_module(&self, n: usize) -> Option<String> {
        let s = self.stack.len();
        (n < s).then(|| self.stack[s - 1 - n].clone())
    }
    fn special(&self, name: &str) -> Option<Value> {
        if let Some((_, v)) = self.specials.iter().rev().find(|(k, _)| k == name) {
            return Some(v.clone());
        }
        match name {
            "$fn" => Some(Value::Num(0.0)),
            "$fa" => Some(Value::Num(12.0)),
            "$fs" => Some(Value::Num(2.0)),
            _ => None,
        }
    }
}

/// Evaluates the literal expressions the cases are written in: literals, vectors, ranges,
/// arithmetic, `let` of special variables, and calls of builtin functions.
fn eval(e: &Expr, host: &mut TestHost) -> Value {
    match &e.kind {
        ExprKind::Lit(l) => match l {
            Lit::Undef => Value::Undef,
            Lit::Bool(b) => Value::Bool(*b),
            Lit::Num(x) => Value::Num(*x),
            Lit::Str(s) => Value::Str(s.clone()),
        },
        ExprKind::Vector(v) => Value::vec(v.iter().map(|x| eval(x, host)).collect()),
        ExprKind::Range { begin, step, end } => {
            let begin = eval(begin, host).to_f64();
            let step = step.as_ref().map_or(1.0, |s| eval(s, host).to_f64());
            let end = eval(end, host).to_f64();
            Value::Range(Range { begin, step, end })
        }
        ExprKind::Unary(op, x) => {
            let x = eval(x, host);
            match op {
                UnOp::Negate => x.neg(),
                UnOp::Not => x.not(),
                UnOp::BinaryNot => x.bit_not(),
            }
        }
        ExprKind::Binary(op, a, b) => {
            let (a, b) = (eval(a, host), eval(b, host));
            match op {
                BinOp::Plus => a.add(&b),
                BinOp::Minus => a.sub(&b),
                BinOp::Multiply => a.mul(&b),
                BinOp::Divide => a.div(&b),
                BinOp::Modulo => a.rem(&b),
                BinOp::Exponent => a.pow(&b),
                op => panic!("operator {op:?} not in the test evaluator"),
            }
        }
        ExprKind::Index(v, i) => {
            let (v, i) = (eval(v, host), eval(i, host));
            v.index(&i)
        }
        ExprKind::Let(assigns, body) => {
            let n = host.specials.len();
            for a in assigns {
                let v = eval(a.expr.as_deref().unwrap(), host);
                host.specials.push((a.name.to_string(), v));
            }
            let body: &Expr = body;
            let v = eval(body, host);
            host.specials.truncate(n);
            v
        }
        ExprKind::Call(f, args) => {
            let ExprKind::Var(name) = &f.kind else { panic!("call of a non-name") };
            let args = args
                .iter()
                .map(|a| Arg { name: (!a.name.is_empty()).then(|| a.name.clone()), value: eval(a.expr.as_deref().unwrap(), host) })
                .collect();
            assert!(builtins::is_builtin(name), "{name} is not a builtin");
            builtins::call(name, args, host).expect("a builtin")
        }
        k => panic!("expression {k:?} not in the test evaluator"),
    }
}

fn parse_expr(src: &str) -> Expr {
    let text = format!("x = {src};");
    let parsed = isc_scad::parse_source(text.as_bytes(), Path::new("case.scad"), &isc_scad::Loader::default()).unwrap_or_else(|e| panic!("{src}: {e}"));
    let a = &parsed.file.scope.assignments[0];
    let e: &Expr = a.expr.as_deref().unwrap();
    e.clone()
}

/// One call's outcome: the echoed value and the warnings printed while making it.
#[derive(Debug, PartialEq)]
struct Outcome {
    echo: String,
    warnings: Vec<String>,
}

fn ours(src: &str, stack: &[&str]) -> Outcome {
    let mut host = TestHost { warnings: Vec::new(), specials: Vec::new(), stack: stack.iter().map(|s| s.to_string()).collect() };
    let v = eval(&parse_expr(src), &mut host);
    Outcome { echo: v.to_echo(), warnings: host.warnings }
}

/// A warning line without its trailing " in file F, line N".
fn strip_location(w: &str) -> String {
    if let Some(i) = w.rfind(" in file ") {
        let rest = &w[i + 9..];
        if let Some((_, line)) = rest.rsplit_once(", line ") {
            if line.chars().all(|c| c.is_ascii_digit()) {
                return w[..i].to_string();
            }
        }
    }
    w.to_string()
}

/// Runs the oracle on `cases` (top level) and `stacked` (inside the modules of STACK), and
/// returns each call's outcome in order.
fn theirs(exe: &Path, cases: &[&str], stacked: &[&str]) -> Vec<Outcome> {
    let dir = std::env::temp_dir().join(format!("isc-builtins-oracle-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut src = String::new();
    for c in cases {
        src.push_str(&format!("echo({c});\n"));
    }
    src.push_str(&format!("module {}() {{\n", STACK[1]));
    for c in stacked {
        src.push_str(&format!("  echo({c});\n"));
    }
    src.push_str(&format!("}}\nmodule {}() {}();\n{}();\n", STACK[0], STACK[1], STACK[0]));
    let file = dir.join("cases.scad");
    std::fs::write(&file, &src).unwrap();
    // Exported as .echo, the messages land in a file (openscad.com's own console output does
    // not reach a pipe reliably).
    let echo = dir.join("out.echo");
    let _ = std::fs::remove_file(&echo);
    let out = std::process::Command::new(exe).arg("-o").arg(&echo).arg(&file).output().expect("oracle runs");
    let text = std::fs::read(&echo).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
    let mut outcomes = Vec::new();
    let mut warnings = Vec::new();
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        if let Some(e) = line.strip_prefix("ECHO: ") {
            outcomes.push(Outcome { echo: e.to_string(), warnings: std::mem::take(&mut warnings) });
        } else if let Some(w) = line.strip_prefix("WARNING: ") {
            warnings.push(strip_location(w));
        }
    }
    assert_eq!(outcomes.len(), cases.len() + stacked.len(), "oracle ({}) stdout:\n{}\nstderr:\n{text}", out.status, String::from_utf8_lossy(&out.stdout));
    outcomes
}

/// Calls at the top level.
const CASES: &[&str] = &[
    // abs, sign
    "abs(-3)",
    "abs(2.5)",
    "abs(-0)",
    "abs(-1/0)",
    "abs(0/0)",
    "abs(\"a\")",
    "abs(undef)",
    "abs()",
    "abs(1, 2)",
    "abs(x = -4)",
    "abs([1])",
    "sign(-2)",
    "sign(0)",
    "sign(3.5)",
    "sign(-1/0)",
    "sign(0/0)",
    "sign(true)",
    // trigonometry
    "sin(0)",
    "sin(30)",
    "sin(45)",
    "sin(60)",
    "sin(90)",
    "sin(120)",
    "sin(150)",
    "sin(180)",
    "sin(210)",
    "sin(270)",
    "sin(300)",
    "sin(330)",
    "sin(360)",
    "sin(-30)",
    "sin(-90)",
    "sin(720)",
    "sin(1e20)",
    "sin(1/0)",
    "sin(0/0)",
    "sin(12.345)",
    "sin(\"x\")",
    "cos(0)",
    "cos(30)",
    "cos(45)",
    "cos(60)",
    "cos(90)",
    "cos(120)",
    "cos(180)",
    "cos(240)",
    "cos(270)",
    "cos(-60)",
    "cos(1e300)",
    "cos(17)",
    "tan(0)",
    "tan(30)",
    "tan(45)",
    "tan(60)",
    "tan(90)",
    "tan(135)",
    "tan(180)",
    "tan(270)",
    "tan(-90)",
    "tan(-45)",
    "tan(10)",
    "tan(1/0)",
    "asin(0.5)",
    "asin(1)",
    "asin(-1)",
    "asin(2)",
    "asin(0.3)",
    "acos(0.5)",
    "acos(0)",
    "acos(-1)",
    "acos(0.3)",
    "atan(1)",
    "atan(-1)",
    "atan(1/0)",
    "atan(0.3)",
    "atan2(1, 1)",
    "atan2(1, 0)",
    "atan2(0, -1)",
    "atan2(-1, -1)",
    "atan2(0.3, 0.7)",
    "atan2(1)",
    "atan2(1, \"a\")",
    // rounding and powers
    "round(0.5)",
    "round(1.5)",
    "round(2.5)",
    "round(-0.5)",
    "round(-1.5)",
    "round(1.49999)",
    "round(1e20)",
    "round(0/0)",
    "ceil(1.2)",
    "ceil(-1.2)",
    "floor(1.8)",
    "floor(-1.2)",
    "floor(\"a\")",
    "pow(2, 10)",
    "pow(2, 0.5)",
    "pow(-8, 1/3)",
    "pow(0, 0)",
    "pow(10, 400)",
    "pow(2)",
    "sqrt(16)",
    "sqrt(2)",
    "sqrt(-1)",
    "exp(1)",
    "exp(0)",
    "exp(1000)",
    "log(100)",
    "log(2, 8)",
    "log(0)",
    "log(-1)",
    "log()",
    "log(1, 2, 3)",
    "log(\"a\")",
    "ln(10)",
    "ln(0)",
    // len
    "len([1, 2, 3])",
    "len([])",
    "len(\"hello\")",
    "len(\"日本語\")",
    "len(\"😀a\")",
    "len(\"\")",
    "len(5)",
    "len(undef)",
    "len([0:3])",
    "len([[1, 2], [3]])",
    "len(object(a = 1, b = 2))",
    "len()",
    "len([1], [2])",
    // str, chr, ord
    "str()",
    "str(1, \"a\", [1, 2], undef, true)",
    "str(1/3)",
    "str(1e6, 1e-7, -0)",
    "str(1/0, -1/0, 0/0)",
    "str([0:2:5])",
    "str([\"a\", [\"b\"]])",
    "str(object(a = \"x\"))",
    "chr(65)",
    "chr(65, 66, 67)",
    "chr([72, 105])",
    "chr([65:70])",
    "chr(128512)",
    "chr(0x1F600, 0x41)",
    "chr(65.9)",
    "chr(-1)",
    "chr(0)",
    "chr(55296)",
    "chr(1114111)",
    "chr(1114112)",
    "chr(1/0)",
    "chr(\"a\")",
    "chr([65, [66, [67]]])",
    "chr()",
    "chr([0:1:20000])",
    "ord(\"a\")",
    "ord(\"abc\")",
    "ord(\"€\")",
    "ord(\"😀\")",
    "ord(\"\")",
    "ord(5)",
    "ord()",
    "ord(\"a\", \"b\")",
    // concat
    "concat()",
    "concat([1, 2], [3])",
    "concat(1, 2, 3)",
    "concat([1], 2, \"a\", [[3]])",
    "concat([], [])",
    "concat(\"ab\", [\"c\"])",
    "concat([0:2], [1])",
    "concat(undef, [undef])",
    // min, max
    "min(3, 1, 2)",
    "max(3, 1, 2)",
    "min([3, 1, 2])",
    "max([3, 1, 2])",
    "min(5)",
    "max([7])",
    "min([])",
    "max()",
    "min(1, \"a\")",
    "max([1, [2]])",
    "min([1], [2])",
    "min(0/0, 1)",
    "min(1, 0/0)",
    "max(0/0, 1)",
    "max(1, 0/0)",
    "min(-1/0, 1/0)",
    "max([-1/0, 1/0])",
    "min(undef)",
    "min([undef])",
    // lookup
    "lookup(2, [[1, 10], [3, 30]])",
    "lookup(0, [[1, 10], [3, 30]])",
    "lookup(5, [[1, 10], [3, 30]])",
    "lookup(1, [[1, 10], [3, 30]])",
    "lookup(3, [[1, 10], [3, 30]])",
    "lookup(2.5, [[3, 30], [1, 10], [2, 20]])",
    "lookup(1.5, [[1, 10], [1, 20], [2, 30]])",
    "lookup(1, [[1, 10], [1, 20]])",
    "lookup(2, [[1, 10], \"x\", [3, 30]])",
    "lookup(2, [[1, 10, 5], [3, 30]])",
    "lookup(2, [\"x\", [3, 30]])",
    "lookup(2, [])",
    "lookup(2, [[1, 1/0], [3, 30]])",
    "lookup(1/0, [[1, 10]])",
    "lookup(0/0, [[1, 10]])",
    "lookup(\"a\", [[1, 10]])",
    "lookup(1, 2)",
    "lookup(1)",
    "lookup(-1e300, [[-5, 1], [5, 2]])",
    // search
    "search(\"a\", \"abcdabcd\")",
    "search(\"Л\", \"Л\")",
    "search(\"🂡aЛ\", \"a🂡Л🂡a🂡Л🂡a\", 0)",
    "search(\"a\", \"abcdabcd\", 0)",
    "search(\"a\", \"abcdabcd\", 1)",
    "search(\"e\", \"abcdabcd\", 1)",
    "search(\"e\", \"abcdabcd\", 0)",
    "search(\"ab\", \"abcabc\", 2)",
    "search(\"a\", [[\"a\", 1], [\"b\", 2], [\"c\", 3], [\"d\", 4], [\"a\", 5], [\"b\", 6], [\"c\", 7], [\"d\", 8], [\"e\", 9]])",
    "search(3, [[\"a\", 1], [\"b\", 2], [\"c\", 3], [\"d\", 4], [\"a\", 5], [\"b\", 6], [\"c\", 7], [\"d\", 8], [\"e\", 3]], 0, 1)",
    "search(\"abc\", [[\"a\", 1], [\"b\", 2], [\"c\", 3], [\"d\", 4], [\"a\", 5], [\"b\", 6], [\"c\", 7], [\"d\", 8], [\"e\", 9]], 0)",
    "search(\"abc\", [[\"a\", 1], [\"b\", 2], [\"c\", 3], [\"d\", 4], [\"a\", 5], [\"b\", 6], [\"c\", 7], [\"d\", 8], [\"e\", 9]], 1)",
    "search(\"abce\", [[\"a\", 1], [\"b\", 2], [\"c\", 3], [\"d\", 4], [\"a\", 5], [\"b\", 6], [\"c\", 7], [\"d\", 8], [\"e\", 9]], 2)",
    "search(\"a\", [[\"a\", 1], \"b\"])",
    "search(\"b\", [[\"a\", 1], \"b\"])",
    "search(\"a\", [[1, \"a\"], [2, \"b\"]], 0, 1)",
    "search(\"a\", [[1, \"a\"], [2]], 0, 1)",
    "search(\"a\", [[\"apple\"], [\"avocado\"], [\"\"]], 0)",
    "search(\"a\", [[1], [2]])",
    "search(\"a\", 5)",
    "search(\"ab\", 5, 0)",
    "search(\"\", \"abc\")",
    "search(\"\", \"abc\", 0)",
    "search(5, \"abc\")",
    "search(1, [1, 2, 1, 1])",
    "search(1, [1, 2, 1, 1], 0)",
    "search(1, [1, 2, 1, 1], 2)",
    "search(1, [[1, 0], [0, 1], [1, 1]], 0, 1)",
    "search(1, [[1, 0], [0, 1], [1, 1]], 0)",
    "search(1, [[1, 0], [0, 1], 1], 0)",
    "search(1, [1, 2, 1, 1], -1)",
    "search(1, [1, 2, 1, 1], 1e10)",
    "search(1, [1, 2, 1, 1], 0/0)",
    "search(1, [1, 2, 1, 1], 2.9)",
    "search(1, [1, 2, 1, 1], \"x\")",
    "search([1, 2], [1, 2, 1, 2])",
    "search([1, 2], [1, 2, 1, 2], 0)",
    "search([1, 5], [1, 2, 1, 2])",
    "search([1, 5], [1, 2, 1, 2], 0)",
    "search([1, 2], [1, 2, 1, 2], 3)",
    "search([\"a\", [1]], [\"a\", [1], \"a\"])",
    "search([[1, 2]], [[1, 2], [3, 4]])",
    "search([], [1, 2])",
    "search([1, 2], 7)",
    "search([1, 2], \"abc\")",
    "search([\"b\"], [[\"a\", \"b\"], [\"b\", \"a\"]], 0, 1)",
    "search(undef, [1])",
    "search(true, [true])",
    "search(\"a\")",
    "search(\"a\", \"a\", 1, 0, 5)",
    "search(\"a\", \"a\", 1, 0)",
    "search(\"a\", [[\"b\", \"a\"]], 1, 1)",
    "search(\"a\", [[\"b\", \"a\"]], 1, 2)",
    // version
    "version()",
    "version_num()",
    "version(1)",
    "version_num([1, 2])",
    "version_num([2021, 1, 15])",
    "version_num([1, \"a\", 3])",
    "version_num(1)",
    "version_num([1, 2, 3, 4])",
    // norm, cross
    "norm([3, 4])",
    "norm([1, 2, 2])",
    "norm([])",
    "norm([3, \"a\"])",
    "norm([[1]])",
    "norm(5)",
    "norm([1/0, 1])",
    "norm([1e200, 1e200])",
    "cross([1, 0, 0], [0, 1, 0])",
    "cross([1, 2, 3], [4, 5, 6])",
    "cross([1, 2], [3, 4])",
    "cross([1, \"a\"], [3, 4])",
    "cross([1, 2, \"a\"], [1, 2, 3])",
    "cross([1, 0/0, 1], [1, 2, 3])",
    "cross([1, 1/0, 1], [1, 2, 3])",
    "cross([1], [2])",
    "cross([1, 2, 3], [1, 2])",
    "cross([1, 2, 3])",
    "cross(1, [1, 2, 3])",
    // parent_module at the top level
    "parent_module(0)",
    "parent_module()",
    // is_*
    "is_undef(undef)",
    "is_undef(1)",
    "is_undef([])",
    "is_undef()",
    "is_undef(1, 2)",
    "is_list([])",
    "is_list([1])",
    "is_list(\"a\")",
    "is_list([0:2])",
    "is_list()",
    "is_num(1)",
    "is_num(1/0)",
    "is_num(0/0)",
    "is_num(\"1\")",
    "is_num(true)",
    "is_bool(true)",
    "is_bool(0)",
    "is_bool(undef)",
    "is_string(\"\")",
    "is_string([\"a\"])",
    "is_string(1, 2)",
    "is_function(1)",
    "is_function(undef)",
    "is_object(object())",
    "is_object([])",
    // object, has_key
    "object()",
    "object(a = 1, b = \"x\")",
    "object(a = 1, a = 2)",
    "object([[\"a\", 1], [\"b\", 2]], a = 3)",
    "object([[\"a\", 1], [\"b\", 2], [\"a\"]])",
    "object([[\"a\", 1]], [[\"b\", 2]])",
    "object(object(a = 1), b = 2)",
    "object(object(a = 1, b = 2), [[\"a\"]])",
    "object(b = 1, object(a = 2, b = 3))",
    "object([[\"x y\", 1], [\"\", 2], [\"1a\", 3]])",
    "object(a = [1, 2], b = object(c = undef))",
    "object(1)",
    "object(a = 1, \"c\")",
    "object([1])",
    "object([[]])",
    "object([[1]])",
    "object([[1, 2]])",
    "object([[\"a\", 2, 3]])",
    "object([])",
    "object([0:2])",
    "has_key(object(a = 1), \"a\")",
    "has_key(object(a = 1), \"b\")",
    "has_key(object(a = undef), \"a\")",
    "has_key(1, \"a\")",
    "has_key(object(a = 1), 1)",
    "has_key(object(a = 1))",
    // rands: seeded, then unseeded draws continuing the seeded sequence
    "rands(0, 1, 4, 42)",
    "rands(0, 1, 2)",
    "rands(0, 10, 3, 1)",
    "rands(5, -5, 3, 7)",
    "rands(5, 5, 2, 3)",
    "rands(0, 1, 0, 3)",
    "rands(0, 1, 2.7, 1)",
    "rands(0, 1, -2, 1)",
    "rands(0, 1, 2, 0)",
    "rands(0, 1, 2, -7.5)",
    "rands(0, 1, 2, 0.1)",
    "rands(0, 1, 2, 1e15)",
    "rands(0, 1, 2, 1e-300)",
    "rands(0, 1, 2, 1/0)",
    "rands(0, 1, 2, -1/0)",
    "rands(0, 1, 2, 0/0)",
    "rands(0, 1, 2, 123456789)",
    "rands(-1e6, 1e6, 3, 99)",
    "rands(0, 1, 1/0, 5)",
    "rands(0, 1, 0/0, 5)",
    "rands(-1/0, 1, 1, 3)",
    "rands(0, 1/0, 1, 3)",
    "rands(0, 1, \"a\")",
    "rands(0, 1)",
    "rands(0, 1, 2, 3, 4)",
    "rands(0, 1, 2, \"s\")",
    "rands(0, 1, 700, 11)[699]",
    // fragments
    "fragments(1)",
    "fragments(10)",
    "fragments(100)",
    "fragments(r = 0.1)",
    "fragments(d = 20)",
    "fragments()",
    "fragments(0)",
    "fragments(-1)",
    "fragments(1e-7)",
    "fragments(d = 1/0)",
    "fragments(0/0)",
    "fragments(\"a\")",
    "fragments(1, $fn = 10)",
    "fragments(1, $fn = 2)",
    "fragments(1, $fn = 7.2)",
    "fragments(1, $fn = 1e300)",
    "fragments(1, $fn = 1/0)",
    "fragments(1, $fs = 0.1)",
    "fragments(1, $fa = 1)",
    "fragments(100, $fa = 1, $fs = 0.5)",
    "fragments(r = 1, d = 4, q = 3)",
    "fragments(r = 1, r = 2)",
    "fragments(1, r = 2)",
    "fragments(1, 2, 3)",
    "let($fn = 10) fragments(1)",
    "let($fn = -1, $fs = 0) fragments(1)",
    "let($fa = 0/0) fragments(1)",
    "let($fs = 0/0) fragments(1)",
    "let($fa = \"x\") fragments(1)",
    "let($fn = 12) fragments(1, $fn = 5)",
    // more edges
    "asin(sqrt(3) / 2)",
    "acos(sqrt(0.5))",
    "atan(sqrt(3))",
    "sin(-1e-300)",
    "cos(359.9999999)",
    "tan(-180)",
    "tan(-360)",
    "atan2(0, 0)",
    "atan2(-0, -1)",
    "str(-1/0, 123456789, 0.000012345)",
    "concat(object(a = 1), [object(b = 2)])",
    "len(object())",
    "search(\"a\", [[\"a\"]], 1, 1e20)",
    "search(\"aa\", \"aaa\", 5)",
    "search(\"x\", [], 0)",
    "lookup(1, [[0, 0], [2, 1e308], [3, -1e308]])",
    "rands(0, 1, 5, 2147483647)",
    "rands(0, 1, 5, 2147483648)",
    "rands(0, 1, 5, -2147483648)",
    "rands(0, 1, 5, 4294967296)",
    "rands(0, 1, 3, 2.5e-320)",
    "rands(1e-300, 2e-300, 2, 4)",
    "rands(0, 1, 1000, 8)[999]",
    "fragments(1e300)",
    "fragments(1, $fa = 1/0)",
    "fragments(1, $fs = 1/0, $fa = 1/0)",
    // nested calls
    "chr(ord(\"a\") + 1)",
    "len(str(1/3))",
    "max(len(\"abc\"), len([1, 2, 3, 4]))",
    "search(\"b\", str(\"a\", \"b\"))",
];

/// Calls made inside two nested modules (STACK).
const STACKED: &[&str] = &[
    "parent_module(0)",
    "parent_module(1)",
    "parent_module()",
    "parent_module(2)",
    "parent_module(-1)",
    "parent_module(0.9)",
    "parent_module(-0.5)",
    "parent_module(1e10)",
    "parent_module(0/0)",
    "parent_module(\"a\")",
    "parent_module(1, 2)",
];

/// Functions that need fonts or files: undef here, with a warning.
const UNSUPPORTED: &[&str] = &["textmetrics(\"a\")", "fontmetrics()", "import(\"x.json\")"];

#[test]
fn builtins_match_openscad() {
    let Some(exe) = oracle() else {
        eprintln!("skipped: no OpenSCAD at the oracle path");
        return;
    };
    let expected = theirs(&exe, CASES, STACKED);
    let mut got: Vec<Outcome> = CASES.iter().map(|c| ours(c, &[])).collect();
    got.extend(STACKED.iter().map(|c| ours(c, &STACK)));
    let mut failed = Vec::new();
    for ((case, want), got) in CASES.iter().chain(STACKED).zip(&expected).zip(&got) {
        if want != got {
            failed.push(format!("{case}\n    openscad: {want:?}\n    ours:     {got:?}"));
        }
    }
    let total = expected.len();
    eprintln!("{} of {total} cases match OpenSCAD", total - failed.len());
    assert!(failed.is_empty(), "{} cases differ:\n{}", failed.len(), failed.join("\n"));
}

#[test]
fn unsupported_builtins_warn_and_give_undef() {
    for c in UNSUPPORTED {
        let o = ours(c, &[]);
        assert_eq!(o.echo, "undef", "{c}");
        assert_eq!(o.warnings.len(), 1, "{c}");
        assert!(o.warnings[0].contains("not supported"), "{c}");
    }
}

#[test]
fn is_builtin_names_exactly_what_call_handles() {
    let mut host = TestHost { warnings: Vec::new(), specials: Vec::new(), stack: Vec::new() };
    for name in ["abs", "search", "fragments", "object", "import", "version_num", "is_undef"] {
        assert!(builtins::is_builtin(name));
        assert!(builtins::call(name, Vec::new(), &mut host).is_some());
    }
    for name in ["echo", "let", "assert", "cube", "foo", ""] {
        assert!(!builtins::is_builtin(name));
        assert!(builtins::call(name, Vec::new(), &mut host).is_none());
    }
}
