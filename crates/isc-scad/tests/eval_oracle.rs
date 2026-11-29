//! The language's semantics against OpenSCAD's: programs that use no builtin function or
//! geometry module, their echo output compared line for line with OpenSCAD's. Skips where
//! OpenSCAD is not installed (ISC_OPENSCAD, or the nightly's default path).

use isc_scad::eval::Natives;
use isc_scad::params::Args;
use isc_scad::value::Value;
use std::path::{Path, PathBuf};
use std::rc::Rc;

struct None_;

impl Natives for None_ {
    fn is_function(&self, _: &str) -> bool {
        false
    }
    fn call_function(&self, _: &str, _: Args, _: &dyn Fn(&str) -> Option<Value>, _: &mut Vec<String>, _: &[Rc<str>], _: &Path) -> Value {
        Value::Undef
    }
    fn module_children(&self, name: &str) -> Option<bool> {
        // A stand-in leaf module, so trees can be checked too.
        (name == "cube").then_some(false)
    }
    fn instantiate(&self, _: &str, _: Args, _: &dyn Fn(&str) -> Option<Value>, _: Vec<isc_csg::Call>, _: bool, line: usize, _: &Path, _: &mut Vec<String>) -> Option<isc_csg::Call> {
        Some(isc_csg::Call { name: "cube".into(), modifiers: vec![], args: vec![], children: vec![], line })
    }
}

fn oracle() -> Option<PathBuf> {
    let p = std::env::var_os("ISC_OPENSCAD").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Program Files\OpenSCAD (Nightly)\openscad.com"));
    p.is_file().then_some(p)
}

/// OpenSCAD's echo lines for `src`.
fn openscad_echoes(exe: &Path, src: &str, tag: &str) -> Vec<String> {
    let dir = std::env::temp_dir().join("isc-scad-oracle");
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join(format!("{tag}.scad"));
    std::fs::write(&f, src).unwrap();
    let out = std::process::Command::new(exe).arg("-o").arg(dir.join(format!("{tag}.csg"))).arg(&f).output().unwrap();
    // Echoes go to stdout or stderr depending on where OpenSCAD's output is directed.
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    text.lines().filter(|l| l.starts_with("ECHO:")).map(|l| l.trim_end().to_string()).collect()
}

const CASES: &[(&str, &str)] = &[
    ("arith", r#"echo(1 + 2 * 3, (1 + 2) * 3, 2 ^ 3 ^ 2, -2 ^ 2, 7 % 3, -7 % 3, 1 / 0, -1 / 0, 0 / 0, 5 / 2);
echo([1, 2] + [3, 4, 5], [1, 2, 3] * 2, [1, 2] * [3, 4], [[1, 2], [3, 4]] * [1, 1], [1, 1] * [[1, 2], [3, 4]], [[1, 2], [3, 4]] * [[5, 6], [7, 8]]);
echo(1 < 2, "a" < "b", [1, 2] < [1, 3], [1, 2] == [1, 2], undef == undef, 1 == "1", true + 1, "a" + "b", [] * 2, -[1, [2, 3]]);
echo(5 & 3, 5 | 3, 1 << 4, 256 >> 2, ~5, !0, !"", ![], true && 0, 0 || "x");"#),
    ("scope", r#"a = 1; b = a + 1; a = 10; echo(a, b);
x = 5;
module m(x = x + 1) { y = x * 2; echo(x, y); }
m(); m(3); m(x = 7);
function f(n) = n <= 0 ? 0 : n + f(n - 1);
echo(f(10), f(5000));
function g(a, b = 2, c) = [a, b, c];
echo(g(1), g(1, 3), g(c = 9, 1), g(b = 4), g(1, 2, 3, 4));"#),
    ("specials", r#"$fn = 3;
module show() echo($fn, $fa);
module outer() { $fn = 7; show(); children(); }
show();
outer() show();
show($fn = 11);
function sf() = $fn;
echo(sf(), let($fn = 5) sf());
module pass() children();
pass($fn = 9) show();"#),
    ("closures", r#"k = 3;
add = function(x) x + k;
echo(add(1));
function make(n) = function(x) x * n;
t = make(4);
echo(t(5), make(2)(3));
compose = function(f, g) function(x) f(g(x));
echo(compose(t, add)(1));
echo(add);
echo(function(a, b = 2) a * b + 1);
fact = function(n) n <= 1 ? 1 : n * fact(n - 1);
echo(fact(10));"#),
    ("lists", r#"echo([for (i = [0:4]) i * i]);
echo([for (i = [0:2:9]) if (i % 4 == 0) i else -i]);
echo([for (i = [1:3], j = [1:i]) [i, j]]);
echo([each [1, 2, 3], each [4:6], each "ab", each undef]);
echo([for (i = [0:2]) each [i, i]]);
echo([let (a = 2, b = a * 3) a, b]);
echo([for (i = 0, s = 0; i < 5; i = i + 1, s = s + i) s]);
echo([for (x = [1, 2]) for (y = [3, 4]) x * y]);
echo([if (true) 1, if (false) 2, 3]);
echo([for (c = "hey") c], [for (x = 5) x], [for (x = undef) x]);
echo([1:3], [0:0.5:2], [5:1], [1:0:3]);
r = [2:3:11]; echo(r[0], r[1], r[2], r.begin, r.step, r.end);
v = [10, 20, 30]; echo(v.x, v.y, v.z, v[5], v[-1], "héllo"[1], "abc"[7]);
echo([for (i = [0.1:0.1:0.5]) i]);"#),
    ("control", r#"module tree(n) { echo(n = n, c = $children, p = $parent_modules); if (n > 0) tree(n - 1) children(); else children(); }
tree(2) cube();
module sel() { children(1); children([0, 2]); children([1:2]); echo($children); }
sel() { cube(); cube(); cube(); }
for (i = [1:3], j = [0:1]) echo(i, j);
let (a = 3, b = a + 1) echo(a, b);
if (1 > 2) echo("no"); else if (2 > 1) echo("yes"); else echo("never");
echo(let (x = 2) x * x, assert(true) 5, echo("inner") 6);
intersection_for (i = [0:1]) cube();
{ q = 1; echo(q); }
module noargs() echo("ran");
noargs(1, 2, z = 3);"#),
    ("strings", r#"echo("tab\there", "quote\"q", "uni\u00e9", "\x41");
echo(str_is_undef, undefined_fn(1));
echo(["a", 1, true, undef, [2]]);
echo(1e-7, 123456789, 0.1 + 0.2, 1/3, -0.0, 1e300 * 1e300);"#),
];

#[test]
fn the_language_matches_openscad() {
    let Some(exe) = oracle() else {
        eprintln!("skipped: no OpenSCAD");
        return;
    };
    let mut failed = Vec::new();
    for (tag, src) in CASES {
        let want = openscad_echoes(&exe, src, tag);
        let got = match isc_scad::evaluate(src.as_bytes(), Path::new(&format!("{tag}.scad")), &isc_scad::Loader::default(), &None_) {
            Ok(o) => o.echoes.into_iter().chain(o.errors.into_iter().map(|e| format!("error: {e}"))).collect(),
            Err(e) => vec![format!("error: {e}")],
        };
        if got != want {
            failed.push(format!("{tag}:\n  want {want:#?}\n  got  {got:#?}"));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
