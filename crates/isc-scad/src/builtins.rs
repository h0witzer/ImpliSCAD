//! OpenSCAD's builtin functions, translated from OpenSCAD's src/core/builtin_functions.cc,
//! with the helpers they use: src/utils/degree_trig.cc (trigonometry in degrees),
//! src/geometry/linalg.cc (hash_floating_point, which seeds `rands`),
//! src/core/CurveDiscretizer.cc (the fragment count `fragments` returns), the warnings of
//! src/core/Parameters.cc, and src/io/dxfdim.cc (`dxf_dim` and `dxf_cross`, which read
//! their drawing through `isc_dxf`).
//!
//! Portions translated from OpenSCAD (www.openscad.org),
//! Copyright (C) 2009-2011 Clifford Wolf <clifford@clifford.at> and
//!                         Marius Kintel <marius@kintel.net>.
//! Those portions are free software; you can redistribute them and/or modify them under the
//! terms of the GNU General Public License as published by the Free Software Foundation;
//! either version 2 of the License, or (at your option) any later version. ImpliSCAD as a
//! whole is distributed under the GNU Affero General Public License, version 3.
//!
//! `let`, `assert` and `echo` are expressions the evaluator handles; they are not here.

use crate::params::{bind, Arg, Args};
use crate::value::{Object, Value, MAX_RANGE_STEPS};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

/// What the builtin functions need from the evaluator.
pub trait Host {
    fn warn(&mut self, message: String);
    /// The name of the module n levels up the instantiation stack (parent_module(n)).
    fn parent_module(&self, n: usize) -> Option<String>;
    /// The special variable `name` (`$fn`, `$fa`, `$fs`, ...) as the caller's dynamic scope
    /// sees it; None where it is not set. Used by `fragments`.
    fn special(&self, name: &str) -> Option<Value>;
    /// The file the call is written in: `dxf_dim` and `dxf_cross` resolve file names
    /// against its directory. None: a file in the current directory.
    fn file(&self) -> Option<&Path> {
        None
    }
    /// The directory OpenSCAD runs in (messages name files relative to it). None: this
    /// process's current directory.
    fn cwd(&self) -> Option<&Path> {
        None
    }
}

/// The names `call` answers to, as OpenSCAD's register_builtin_functions lists them.
const NAMES: &[&str] = &[
    "abs",
    "sign",
    "rands",
    "min",
    "max",
    "sin",
    "cos",
    "asin",
    "acos",
    "tan",
    "atan",
    "atan2",
    "round",
    "ceil",
    "floor",
    "pow",
    "sqrt",
    "exp",
    "len",
    "log",
    "ln",
    "str",
    "chr",
    "textmetrics",
    "fontmetrics",
    "ord",
    "concat",
    "lookup",
    "search",
    "version",
    "version_num",
    "norm",
    "cross",
    "parent_module",
    "is_undef",
    "is_list",
    "is_num",
    "is_bool",
    "is_string",
    "is_function",
    "is_object",
    "object",
    "has_key",
    "import",
    "fragments",
    "dxf_dim",
    "dxf_cross",
];

/// Whether `name` is a builtin function (exactly the names `call` handles).
pub fn is_builtin(name: &str) -> bool {
    NAMES.contains(&name)
}

/// The version the oracle (OpenSCAD 2026.11.27) reports.
const VERSION: [f64; 3] = [2026.0, 11.0, 27.0];

/// The builtin function `name` applied to `args`; None where `name` is not a builtin function.
///
/// `is_undef` gets its argument evaluated; OpenSCAD instead looks a bare variable up without
/// the unknown-variable warning, which is the evaluator's to do. `object` does not turn
/// function values taking `this` into methods; that needs the evaluator's contexts too.
pub fn call(name: &str, args: Args, host: &mut dyn Host) -> Option<Value> {
    let a = &args;
    let v = match name {
        "abs" => num1("abs", a, host, f64::abs),
        "sign" => num1("sign", a, host, |x| {
            if x < 0.0 {
                -1.0
            } else if x > 0.0 {
                1.0
            } else {
                0.0
            }
        }),
        "rands" => rands(a, host),
        "min" => min_max("min", a, host, |x, best| x < best),
        "max" => min_max("max", a, host, |x, best| best < x),
        "sin" => num1("sin", a, host, sin_degrees),
        "cos" => num1("cos", a, host, cos_degrees),
        "asin" => num1("asin", a, host, asin_degrees),
        "acos" => num1("acos", a, host, acos_degrees),
        "tan" => num1("tan", a, host, tan_degrees),
        "atan" => num1("atan", a, host, atan_degrees),
        "atan2" => num2("atan2", a, host, atan2_degrees),
        "round" => num1("round", a, host, f64::round),
        "ceil" => num1("ceil", a, host, f64::ceil),
        "floor" => num1("floor", a, host, f64::floor),
        "pow" => num2("pow", a, host, f64::powf),
        "sqrt" => num1("sqrt", a, host, f64::sqrt),
        "exp" => num1("exp", a, host, f64::exp),
        "len" => len(a, host),
        "log" => {
            if a.len() == 1 {
                num1("log", a, host, |y| y.ln() / 10f64.ln())
            } else {
                num2("log", a, host, |x, y| y.ln() / x.ln())
            }
        }
        "ln" => num1("ln", a, host, f64::ln),
        "str" => Value::Str(Rc::from(a.iter().map(|x| x.value.to_str()).collect::<String>())),
        "chr" => {
            let mut s = String::new();
            for x in a {
                chr_string(&x.value, &mut s, host);
            }
            Value::Str(Rc::from(s))
        }
        "ord" => ord(a, host),
        "concat" => {
            let mut out = Vec::with_capacity(a.len());
            for x in a {
                match &x.value {
                    Value::Vector(v) => out.extend(v.iter().cloned()),
                    v => out.push(v.clone()),
                }
            }
            Value::vec(out)
        }
        "lookup" => lookup(a, host),
        "search" => search(a, host),
        "version" => version(),
        "version_num" => version_num(a),
        "parent_module" => parent_module(a, host),
        "norm" => norm(a, host),
        "cross" => cross(a, host),
        "is_undef" => is_type("is_undef", a, host, |v| v.is_undef()),
        "is_list" => is_type("is_list", a, host, |v| matches!(v, Value::Vector(_))),
        "is_num" => is_type("is_num", a, host, |v| matches!(v, Value::Num(x) if !x.is_nan())),
        "is_bool" => is_type("is_bool", a, host, |v| matches!(v, Value::Bool(_))),
        "is_string" => is_type("is_string", a, host, |v| matches!(v, Value::Str(_))),
        "is_function" => is_type("is_function", a, host, |v| matches!(v, Value::Function(_))),
        "is_object" => is_type("is_object", a, host, |v| matches!(v, Value::Object(_))),
        "object" => object(a, host),
        "has_key" => {
            if check("has_key", a, &["object", "string"], host) {
                let (Value::Object(o), Value::Str(k)) = (&a[0].value, &a[1].value) else { unreachable!() };
                Value::Bool(o.borrow().get(k).is_some())
            } else {
                Value::Undef
            }
        }
        "fragments" => fragments(args, host),
        "dxf_dim" => dxf_dim(args, host),
        "dxf_cross" => dxf_cross(args, host),
        "textmetrics" | "fontmetrics" => {
            host.warn(format!("{name}() is not supported yet (it needs fonts)"));
            Value::Undef
        }
        "import" => {
            host.warn("import() as a function is not supported yet (it reads files)".into());
            Value::Undef
        }
        _ => return None,
    };
    Some(v)
}

// --- Argument checks (check_arguments, print_argCnt_warning,
// print_argConvert_positioned_warning). Builtin functions count arguments by position and
// ignore their names.

fn count_warning(name: &str, found: usize, expected: &str) -> String {
    format!("{name}() number of parameters does not match: expected {expected}, found {found}")
}

fn convert_warning(name: &str, place: &str, found: &Value, expected: &str) -> String {
    format!("{name}() parameter could not be converted: {place}: expected {expected}, found {} ({})", found.type_name(), found.to_echo())
}

fn check_count(name: &str, a: &[Arg], n: usize, host: &mut dyn Host) -> bool {
    if a.len() != n {
        host.warn(count_warning(name, a.len(), &n.to_string()));
        return false;
    }
    true
}

/// The arguments have exactly these types (by Value::type_name), with a warning where not.
fn check(name: &str, a: &[Arg], types: &[&str], host: &mut dyn Host) -> bool {
    if !check_count(name, a, types.len(), host) {
        return false;
    }
    for (i, (x, t)) in a.iter().zip(types).enumerate() {
        if x.value.type_name() != *t {
            host.warn(convert_warning(name, &format!("argument {i}"), &x.value, t));
            return false;
        }
    }
    true
}

fn num1(name: &str, a: &[Arg], host: &mut dyn Host, f: impl Fn(f64) -> f64) -> Value {
    if !check(name, a, &["number"], host) {
        return Value::Undef;
    }
    Value::Num(f(a[0].value.to_f64()))
}

fn num2(name: &str, a: &[Arg], host: &mut dyn Host, f: impl Fn(f64, f64) -> f64) -> Value {
    if !check(name, a, &["number", "number"], host) {
        return Value::Undef;
    }
    Value::Num(f(a[0].value.to_f64(), a[1].value.to_f64()))
}

fn is_type(name: &str, a: &[Arg], host: &mut dyn Host, f: impl Fn(&Value) -> bool) -> Value {
    if !check_count(name, a, 1, host) {
        return Value::Undef;
    }
    Value::Bool(f(&a[0].value))
}

// --- Conversions as the C++ compiler of OpenSCAD's builds (gcc, x86-64) performs them.

/// `(unsigned int)d`: through a 64-bit integer, keeping the low 32 bits; NaN and values out
/// of the 64-bit range give the integer indefinite value (0 in the low bits).
fn to_uint(d: f64) -> u32 {
    const TWO_63: f64 = 9_223_372_036_854_775_808.0;
    if d.is_finite() && d > -TWO_63 && d < TWO_63 {
        d as i64 as u32
    } else {
        0
    }
}

/// `(int)d`: NaN and values out of range give INT_MIN.
fn to_int(d: f64) -> i32 {
    if d.is_finite() && d > -2_147_483_649.0 && d < 2_147_483_648.0 {
        d as i32
    } else {
        i32::MIN
    }
}

/// std::min (the first unless the second is less).
fn cmin(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// std::max (the first unless it is less than the second).
fn cmax(a: f64, b: f64) -> f64 {
    if a < b {
        b
    } else {
        a
    }
}

// --- Trigonometry in degrees, exact at multiples of 30 and 45 (degree_trig.cc).

const M_SQRT3: f64 = 1.732_050_807_568_877_2;
const M_SQRT3_4: f64 = 0.866_025_403_784_438_6;
const M_SQRT1_3: f64 = 0.577_350_269_189_625_8;
const M_RAD2DEG: f64 = 57.295_779_513_082_32;
const M_DEG2RAD: f64 = 0.017_453_292_519_943_295;
/// Beyond this an angle has no bits left below a whole revolution.
const TRIG_HUGE_VAL: f64 = (1u64 << 26) as f64 * 360.0 * (1u64 << 26) as f64;

pub fn sin_degrees(mut x: f64) -> f64 {
    if !(0.0..360.0).contains(&x) {
        if x < TRIG_HUGE_VAL && x > -TRIG_HUGE_VAL {
            x -= 360.0 * (x / 360.0).floor();
        } else {
            return f64::NAN;
        }
    }
    let oppose = x >= 180.0;
    if oppose {
        x -= 180.0;
    }
    if x > 90.0 {
        x = 180.0 - x;
    }
    if x < 45.0 {
        x = if x == 30.0 { 0.5 } else { (x * M_DEG2RAD).sin() };
    } else if x == 45.0 {
        x = std::f64::consts::FRAC_1_SQRT_2;
    } else if x == 60.0 {
        x = M_SQRT3_4;
    } else {
        x = ((90.0 - x) * M_DEG2RAD).cos();
    }
    if oppose {
        -x
    } else {
        x
    }
}

pub fn cos_degrees(mut x: f64) -> f64 {
    if !(0.0..360.0).contains(&x) {
        if x < TRIG_HUGE_VAL && x > -TRIG_HUGE_VAL {
            x -= 360.0 * (x / 360.0).floor();
        } else {
            return f64::NAN;
        }
    }
    let mut oppose = x >= 180.0;
    if oppose {
        x -= 180.0;
    }
    if x > 90.0 {
        x = 180.0 - x;
        oppose = !oppose;
    }
    if x > 45.0 {
        x = if x == 60.0 { 0.5 } else { ((90.0 - x) * M_DEG2RAD).sin() };
    } else if x == 45.0 {
        x = std::f64::consts::FRAC_1_SQRT_2;
    } else if x == 30.0 {
        x = M_SQRT3_4;
    } else {
        x = (x * M_DEG2RAD).cos();
    }
    if oppose {
        -x
    } else {
        x
    }
}

pub fn tan_degrees(mut x: f64) -> f64 {
    let cycles = (x / 180.0).floor();
    let even_cycles = cycles % 2.0 == 0.0;
    if !(0.0..180.0).contains(&x) {
        if x < TRIG_HUGE_VAL && x > -TRIG_HUGE_VAL {
            x -= 180.0 * cycles;
        } else {
            return f64::NAN;
        }
    }
    let oppose = x > 90.0;
    if oppose {
        x = 180.0 - x;
    }
    x = if x == 0.0 {
        if even_cycles {
            0.0
        } else {
            -0.0
        }
    } else if x == 30.0 {
        M_SQRT1_3
    } else if x == 45.0 {
        1.0
    } else if x == 60.0 {
        M_SQRT3
    } else if x == 90.0 {
        if even_cycles {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    } else {
        (x * M_DEG2RAD).tan()
    };
    if oppose {
        -x
    } else {
        x
    }
}

pub fn asin_degrees(x: f64) -> f64 {
    let degs = x.asin() * M_RAD2DEG;
    let whole = degs.round();
    if sin_degrees(whole) == x {
        whole
    } else {
        degs
    }
}

pub fn acos_degrees(x: f64) -> f64 {
    let degs = x.acos() * M_RAD2DEG;
    let whole = degs.round();
    if cos_degrees(whole) == x {
        whole
    } else {
        degs
    }
}

pub fn atan_degrees(x: f64) -> f64 {
    let degs = x.atan() * M_RAD2DEG;
    let whole = degs.round();
    if tan_degrees(whole) == x {
        whole
    } else {
        degs
    }
}

pub fn atan2_degrees(y: f64, x: f64) -> f64 {
    let degs = y.atan2(x) * M_RAD2DEG;
    let whole = degs.round();
    if (degs - whole).abs() < 3.0e-14 {
        whole
    } else {
        degs
    }
}

// --- rands: std::mt19937 and libstdc++'s uniform_real_distribution<double>.

/// The 32-bit Mersenne Twister (std::mt19937).
struct Mt19937 {
    s: [u32; 624],
    i: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Mt19937 {
        let mut s = [0u32; 624];
        s[0] = seed;
        for i in 1..624 {
            s[i] = 1_812_433_253u32.wrapping_mul(s[i - 1] ^ (s[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Mt19937 { s, i: 624 }
    }

    fn next(&mut self) -> u32 {
        if self.i >= 624 {
            for k in 0..624 {
                let y = (self.s[k] & 0x8000_0000) | (self.s[(k + 1) % 624] & 0x7fff_ffff);
                let mut v = self.s[(k + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.s[k] = v;
            }
            self.i = 0;
        }
        let mut y = self.s[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// libstdc++'s generate_canonical<double, 53>: two draws, low word first, summed in
    /// double and divided by 2^64, kept below 1.
    fn canonical(&mut self) -> f64 {
        let r = 4_294_967_296.0;
        let mut sum = self.next() as f64;
        sum += self.next() as f64 * r;
        let ret = sum / (r * r);
        if ret >= 1.0 {
            1.0 - f64::EPSILON / 2.0
        } else {
            ret
        }
    }
}

thread_local! {
    /// OpenSCAD's deterministic_rng, seeded at startup from the time and process id.
    static RNG: RefCell<Mt19937> = RefCell::new(Mt19937::new({
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        t.wrapping_add(std::process::id() as u64) as u32
    }));
}

/// frexp: x = m * 2^e with 0.5 <= |m| < 1 (x finite).
fn frexp(x: f64) -> (f64, i32) {
    if x == 0.0 {
        return (x, 0);
    }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    if exp == 0 {
        let (m, e) = frexp(x * 2f64.powi(54));
        return (m, e - 54);
    }
    (f64::from_bits((bits & !(0x7ffu64 << 52)) | (1022u64 << 52)), exp - 1022)
}

/// Python's hash of a float, modulo 2^31 - 1 (hash_floating_point in linalg.cc).
fn hash_floating_point(v: f64) -> i32 {
    const BITS: u32 = 31;
    const MODULUS: u32 = (1 << BITS) - 1;
    if !v.is_finite() {
        return if v.is_infinite() {
            if v > 0.0 {
                314_159
            } else {
                -314_159
            }
        } else {
            0
        };
    }
    let (mut m, mut e) = frexp(v);
    let mut sign = 1i32;
    if m < 0.0 {
        sign = -1;
        m = -m;
    }
    let mut x: u32 = 0;
    while m != 0.0 {
        x = ((x << 28) & MODULUS) | x >> (BITS - 28);
        m *= 268_435_456.0;
        e -= 28;
        let y = m as u32;
        m -= y as f64;
        x += y;
        if x >= MODULUS {
            x -= MODULUS;
        }
    }
    let e = if e >= 0 { e % BITS as i32 } else { BITS as i32 - 1 - ((-1 - e) % BITS as i32) } as u32;
    x = ((x << e) & MODULUS) | x >> (BITS - e);
    x.wrapping_mul(sign as u32) as i32
}

fn rands(a: &[Arg], host: &mut dyn Host) -> Value {
    if a.len() < 3 || a.len() > 4 {
        host.warn(count_warning("rands", a.len(), "3 or 4"));
        return Value::Undef;
    }
    if !check("rands", a, &["number"; 4][..a.len()], host) {
        return Value::Undef;
    }
    let mut min = a[0].value.to_f64();
    if !min.is_finite() {
        host.warn("rands() range min cannot be infinite".into());
        min = -f64::MAX / 2.0;
        host.warn(format!("resetting to {min:.6}"));
    }
    let mut max = a[1].value.to_f64();
    if !max.is_finite() {
        host.warn("rands() range max cannot be infinite".into());
        max = f64::MAX / 2.0;
        host.warn(format!("resetting to {max:.6}"));
    }
    if max < min {
        std::mem::swap(&mut min, &mut max);
    }
    let mut n = a[2].value.to_f64().abs();
    if !n.is_finite() {
        host.warn("rands() cannot create an infinite number of results".into());
        host.warn("resetting number of results to 1".into());
        n = 1.0;
    }
    // boost_numeric_cast<size_t>: overflow warns and saturates. OpenSCAD then fails to
    // reserve the vector and aborts; here the result is undef.
    if n >= 18_446_744_073_709_551_616.0 {
        host.warn(format!("Problem converting this number: {n:.6}"));
        host.warn("bad numeric conversion: positive overflow".into());
        host.warn(format!("setting result to {}", u64::MAX));
        return Value::Undef;
    }
    let n = n as u64;
    if n > 100_000_000 {
        host.warn(format!("rands() cannot create {n} results"));
        return Value::Undef;
    }
    RNG.with(|rng| {
        let mut rng = rng.borrow_mut();
        if a.len() > 3 {
            *rng = Mt19937::new(hash_floating_point(a[3].value.to_f64()) as u32);
        }
        let out = if min >= max {
            vec![Value::Num(min); n as usize]
        } else {
            (0..n).map(|_| Value::Num(rng.canonical() * (max - min) + min)).collect()
        };
        Value::vec(out)
    })
}

// --- min, max

fn min_max(name: &str, a: &[Arg], host: &mut dyn Host, better: fn(f64, f64) -> bool) -> Value {
    let mut values = Vec::new();
    if a.is_empty() {
        host.warn(count_warning(name, 0, "at least 1"));
        return Value::Undef;
    } else if let (1, Value::Vector(v)) = (a.len(), &a[0].value) {
        if v.is_empty() {
            host.warn(count_warning(name, 0, "at least 1 vector element"));
            return Value::Undef;
        }
        for (i, e) in v.iter().enumerate() {
            let Value::Num(x) = e else {
                host.warn(convert_warning(name, &format!("vector element {i}"), e, "number"));
                return Value::Undef;
            };
            values.push(*x);
        }
    } else {
        for (i, e) in a.iter().enumerate() {
            let Value::Num(x) = e.value else {
                host.warn(convert_warning(name, &format!("argument {i}"), &e.value, "number"));
                return Value::Undef;
            };
            values.push(x);
        }
    }
    // std::min_element / std::max_element: the first best under `<`.
    let mut best = values[0];
    for &x in &values[1..] {
        if better(x, best) {
            best = x;
        }
    }
    Value::Num(best)
}

// --- len, chr, ord

fn len(a: &[Arg], host: &mut dyn Host) -> Value {
    if a.len() == 1 {
        match &a[0].value {
            Value::Vector(v) => return Value::Num(v.len() as f64),
            Value::Object(o) => return Value::Num(o.borrow().values.len() as f64),
            _ => {}
        }
    }
    if !check("len", a, &["string"], host) {
        return Value::Undef;
    }
    Value::Num(a[0].value.as_str().unwrap().chars().count() as f64)
}

/// The characters a value stands for (chr_visitor): code points from numbers, recursively
/// through vectors and ranges; nothing from anything else.
fn chr_string(v: &Value, s: &mut String, host: &mut dyn Host) {
    match v {
        Value::Num(x) => {
            if x.is_finite() && *x >= 0.0 && *x <= 1_114_111.0 {
                if let Some(c) = char::from_u32(*x as u32).filter(|c| *c != '\0') {
                    s.push(c);
                }
            }
        }
        Value::Vector(v) => {
            for x in v.iter() {
                chr_string(x, s, host);
            }
        }
        Value::Range(r) => {
            let steps = r.len();
            if steps >= MAX_RANGE_STEPS {
                host.warn(format!("Bad range parameter in for statement: too many elements ({steps})."));
                return;
            }
            for d in r.values() {
                chr_string(&Value::Num(d), s, host);
            }
        }
        _ => {}
    }
}

fn ord(a: &[Arg], host: &mut dyn Host) -> Value {
    if !check("ord", a, &["string"], host) {
        return Value::Undef;
    }
    // Strings here are always valid UTF-8, so OpenSCAD's validity warning cannot arise.
    match a[0].value.as_str().unwrap().chars().next() {
        Some(c) => Value::Num(c as u32 as f64),
        None => Value::Undef,
    }
}

// --- object

const OBJECT_HELP: &str = "In an unnamed list, entries must be [key,value] to set or [key] to delete. The key must be <string>.";

/// Sets a key, keeping its place where it is already there (ObjectObject::set).
fn object_set(o: &mut Object, k: Rc<str>, v: Value) {
    if let Some(i) = o.keys.iter().position(|x| *x == k) {
        o.values[i] = v;
    } else {
        o.keys.push(k);
        o.values.push(v);
    }
}

fn object_del(o: &mut Object, k: &str) {
    if let Some(i) = o.keys.iter().position(|x| &**x == k) {
        o.keys.remove(i);
        o.values.remove(i);
    }
}

/// An unnamed argument to object(): an object to copy or a list of [key, value] and [key]
/// entries; the warning where it is neither (builtin_object_unnamed).
fn object_unnamed(o: &mut Object, v: &Value, arg_index: usize) -> Result<(), String> {
    let prior_args = format!("Argument {arg_index} ");
    match v {
        Value::Object(src) => {
            let src = src.borrow();
            for (k, x) in src.keys.iter().zip(&src.values) {
                object_set(o, k.clone(), x.clone());
            }
            Ok(())
        }
        Value::Vector(list) => {
            for (element, member) in list.iter().enumerate() {
                let prior_entries = format!("Element {element} ");
                let Value::Vector(entry) = member else {
                    let t = member.type_name();
                    return Err(format!("object( {prior_args}[{prior_entries}<{t}>] ) Entry type is not a list, it is <{t}>. {OBJECT_HELP}"));
                };
                match entry.len() {
                    1 | 2 => {
                        let Value::Str(k) = &entry[0] else {
                            let t = entry[0].type_name();
                            let es = if entry.len() == 1 { "" } else { ",value" };
                            return Err(format!("object({prior_args}[{prior_entries}[<{t}>{es}]]) The key of the entry is not <string> but <{t}>. {OBJECT_HELP}"));
                        };
                        if entry.len() == 1 {
                            object_del(o, k);
                        } else {
                            object_set(o, k.clone(), entry[1].clone());
                        }
                    }
                    0 => return Err(format!("object({prior_args}[{prior_entries}[]]) Entry is empty. {OBJECT_HELP}")),
                    n => return Err(format!("object({prior_args}[{prior_entries}[...]]) Entry length is {n}, must be 1 [key] or 2 [key,value]. {OBJECT_HELP}")),
                }
            }
            Ok(())
        }
        _ => {
            let t = v.type_name();
            Err(format!("object({prior_args}<{t}>) An unnamed argument must be either <object> or <list>, it is <{t}>. "))
        }
    }
}

fn object(a: &[Arg], host: &mut dyn Host) -> Value {
    let mut o = Object::default();
    for (n, x) in a.iter().enumerate() {
        match &x.name {
            None => {
                if let Err(e) = object_unnamed(&mut o, &x.value, n) {
                    host.warn(e);
                    return Value::Undef;
                }
            }
            Some(k) => object_set(&mut o, k.clone(), x.value.clone()),
        }
    }
    Value::Object(Rc::new(RefCell::new(o)))
}

// --- lookup, search

fn lookup(a: &[Arg], host: &mut dyn Host) -> Value {
    if !check("lookup", a, &["number", "vector"], host) {
        return Value::Undef;
    }
    let p = a[0].value.to_f64();
    if !p.is_finite() {
        host.warn(format!("lookup({}, ...) first argument is not a number", a[0].value.to_echo()));
        return Value::Undef;
    }
    let v = elements(&a[1].value);
    let Some([mut low_p, mut low_v]) = v.first().and_then(|x| x.vec2(false)) else { return Value::Undef };
    let (mut high_p, mut high_v) = (low_p, low_v);
    for x in &v[1..] {
        if let Some([this_p, this_v]) = x.vec2(false) {
            if this_p <= p && (this_p > low_p || low_p > p) {
                low_p = this_p;
                low_v = this_v;
            }
            if this_p >= p && (this_p < high_p || high_p < p) {
                high_p = this_p;
                high_v = this_v;
            }
        }
    }
    if p <= low_p {
        return Value::Num(high_v);
    }
    if p >= high_p {
        return Value::Num(low_v);
    }
    let f = (p - low_p) / (high_p - low_p);
    Value::Num(high_v * f + low_v * (1.0 - f))
}

/// A value's elements where it is a vector, none otherwise (toVector).
fn elements(v: &Value) -> &[Value] {
    v.as_vec().unwrap_or(&[])
}

fn equal(a: &Value, b: &Value) -> bool {
    a.eq(b).to_bool()
}

/// The characters of `find` searched for in the string `table`.
fn search_in_string(find: &str, table: &str, num_returns: u32) -> Vec<Value> {
    let mut out = Vec::new();
    for ft in find.chars() {
        let mut count = 0u32;
        let mut result = Vec::new();
        for (j, st) in table.chars().enumerate() {
            if ft == st {
                count += 1;
                if num_returns == 1 {
                    out.push(Value::Num(j as f64));
                    break;
                }
                result.push(Value::Num(j as f64));
                if num_returns > 1 && count >= num_returns {
                    break;
                }
            }
        }
        if num_returns != 1 {
            out.push(Value::vec(result));
        }
    }
    out
}

/// The characters of `find` searched for in column `col` of the rows of `table`.
fn search_in_rows(find: &str, table: &[Value], num_returns: u32, col: u32, host: &mut dyn Host) -> Vec<Value> {
    let mut out = Vec::new();
    for ft in find.chars() {
        let mut count = 0u32;
        let mut result = Vec::new();
        for (j, row) in table.iter().enumerate() {
            let entry = elements(row);
            if entry.len() <= col as usize {
                host.warn(format!(
                    "Invalid entry in search vector at index {j}, required number of values in the entry: {}. Invalid entry: {}",
                    col as u64 + 1,
                    row.to_echo()
                ));
                return Vec::new();
            }
            let Value::Str(s) = &entry[col as usize] else { continue };
            if s.starts_with(ft) {
                count += 1;
                if num_returns == 1 {
                    out.push(Value::Num(j as f64));
                    break;
                }
                result.push(Value::Num(j as f64));
                if num_returns > 1 && count >= num_returns {
                    break;
                }
            }
        }
        if num_returns != 1 {
            out.push(Value::vec(result));
        }
    }
    out
}

fn search(a: &[Arg], host: &mut dyn Host) -> Value {
    if a.len() < 2 || a.len() > 4 {
        host.warn(count_warning("search", a.len(), "between 2 and 4"));
        return Value::Undef;
    }
    let find = &a[0].value;
    let table = &a[1].value;
    let num_returns = if a.len() > 2 { to_uint(a[2].value.to_f64()) } else { 1 };
    let col = if a.len() > 3 { to_uint(a[3].value.to_f64()) } else { 0 };
    let matches = |x: &Value, e: &Value| (col == 0 && equal(x, e)) || elements(e).get(col as usize).is_some_and(|c| equal(x, c));
    let mut out = Vec::new();
    match find {
        Value::Num(_) => {
            let mut count = 0u32;
            for (j, e) in elements(table).iter().enumerate() {
                if matches(find, e) {
                    out.push(Value::Num(j as f64));
                    count += 1;
                    if num_returns != 0 && count >= num_returns {
                        break;
                    }
                }
            }
        }
        Value::Str(s) => {
            out = match table {
                Value::Str(t) => search_in_string(s, t, num_returns),
                _ => search_in_rows(s, elements(table), num_returns, col, host),
            };
        }
        Value::Vector(fv) => {
            for x in fv.iter() {
                let mut count = 0u32;
                let mut result = Vec::new();
                for (j, e) in elements(table).iter().enumerate() {
                    if matches(x, e) {
                        count += 1;
                        if num_returns == 1 {
                            out.push(Value::Num(j as f64));
                            break;
                        }
                        result.push(Value::Num(j as f64));
                        if num_returns > 1 && count >= num_returns {
                            break;
                        }
                    }
                }
                if (num_returns == 1 && count == 0) || num_returns != 1 {
                    out.push(Value::vec(result));
                }
            }
        }
        _ => return Value::Undef,
    }
    Value::vec(out)
}

// --- version, parent_module, norm, cross

fn version() -> Value {
    Value::vec(VERSION.iter().map(|&x| Value::Num(x)).collect())
}

fn version_num(a: &[Arg]) -> Value {
    let v = if a.is_empty() { version() } else { a[0].value.clone() };
    // getVec3 with a default of 0 for a third value. OpenSCAD reads uninitialized numbers
    // where a two-element vector holds something else; here that is undef.
    match v.vec3(Some(0.0)) {
        Some([y, m, d]) => Value::Num(y * 10000.0 + m * 100.0 + d),
        None => Value::Undef,
    }
}

fn parent_module(a: &[Arg], host: &mut dyn Host) -> Value {
    let d = if a.is_empty() {
        1.0
    } else if !check("parent_module", a, &["number"], host) {
        return Value::Undef;
    } else {
        a[0].value.to_f64()
    };
    let n = to_int(d.trunc());
    if n < 0 {
        host.warn(format!("Negative parent module index ({n}) not allowed"));
        return Value::Undef;
    }
    match host.parent_module(n as usize) {
        Some(name) => Value::Str(Rc::from(name)),
        None => {
            host.warn(format!("Parent module index ({n}) greater than the number of modules on the stack"));
            Value::Undef
        }
    }
}

fn norm(a: &[Arg], host: &mut dyn Host) -> Value {
    if !check("norm", a, &["vector"], host) {
        return Value::Undef;
    }
    let mut sum = 0.0;
    for v in elements(&a[0].value) {
        let Value::Num(x) = v else {
            host.warn("Incorrect arguments to norm()".into());
            return Value::Undef;
        };
        sum += x * x;
    }
    Value::Num(sum.sqrt())
}

fn cross(a: &[Arg], host: &mut dyn Host) -> Value {
    if !check("cross", a, &["vector", "vector"], host) {
        return Value::Undef;
    }
    let (v0, v1) = (elements(&a[0].value), elements(&a[1].value));
    let d = |v: &[Value], i: usize| v[i].to_f64();
    if v0.len() == 2 && v1.len() == 2 {
        return Value::Num(d(v0, 0) * d(v1, 1) - d(v0, 1) * d(v1, 0));
    }
    if v0.len() != 3 || v1.len() != 3 {
        host.warn("Invalid vector size of parameter for cross()".into());
        return Value::Undef;
    }
    for i in 0..3 {
        let (Value::Num(d0), Value::Num(d1)) = (&v0[i], &v1[i]) else {
            host.warn("Invalid value in parameter vector for cross()".into());
            return Value::Undef;
        };
        if d0.is_nan() || d1.is_nan() {
            host.warn("Invalid value (NaN) in parameter vector for cross()".into());
            return Value::Undef;
        }
        if d0.is_infinite() || d1.is_infinite() {
            host.warn("Invalid value (INF) in parameter vector for cross()".into());
            return Value::Undef;
        }
    }
    let x = d(v0, 1) * d(v1, 2) - d(v0, 2) * d(v1, 1);
    let y = d(v0, 2) * d(v1, 0) - d(v0, 0) * d(v1, 2);
    let z = d(v0, 0) * d(v1, 1) - d(v0, 1) * d(v1, 0);
    Value::vec(vec![Value::Num(x), Value::Num(y), Value::Num(z)])
}

// --- fragments (CurveDiscretizer::getCircularSegmentCount for a whole circle)

const F_MINIMUM: f64 = 0.01;
const GRID_FINE: f64 = 0.000_000_953_674_316_406_25;

/// A Parameters warning with its variable name in double quotes, as OpenSCAD's quoteVar
/// writes it (crate::params::bind leaves the quotes off).
fn quote_var_warning(w: String) -> String {
    for (pre, post) in [("argument ", " supplied more than once"), ("argument ", " overrides positional argument"), ("variable ", " not specified as parameter")] {
        if let Some(name) = w.strip_prefix(pre).and_then(|r| r.strip_suffix(post)) {
            if !name.starts_with('"') {
                return format!("{pre}\"{name}\"{post}");
            }
        }
    }
    w
}

fn fragments(args: Args, host: &mut dyn Host) -> Value {
    let mut warnings = Vec::new();
    let bound = bind(args, &["r"], &["d"], true, &mut warnings);
    for w in warnings {
        host.warn(quote_var_warning(w));
    }
    // A special variable from the arguments, else from the caller.
    let get = |name: &str, host: &dyn Host| -> Value {
        match bound.iter().find(|(k, _)| &**k == name) {
            Some((_, v)) => v.clone(),
            None if name.starts_with('$') => host.special(name).unwrap_or(Value::Undef),
            None => Value::Undef,
        }
    };
    let (d, r) = (get("d", host), get("r", host));
    let mut fn_ = get("$fn", host).to_f64();
    let mut fs = get("$fs", host).to_f64();
    let mut fa = get("$fa", host).to_f64();
    // lookupRadius: the diameter wins; OpenSCAD's range checks are off by default.
    let mut radius = 1.0;
    match (d.num(), r.num()) {
        (Some(d), r) => {
            if r.is_some() {
                host.warn("Ignoring radius argument \"r\" as diameter \"d\" is defined too.".into());
            }
            radius = d / 2.0;
        }
        (None, Some(r)) => radius = r,
        (None, None) => {}
    }
    if fn_ < 0.0 {
        host.warn("$fn negative - setting to 0".into());
        fn_ = 0.0;
    }
    if fs < F_MINIMUM {
        host.warn(format!("$fs too small - clamping to {F_MINIMUM:.6}"));
        fs = F_MINIMUM;
    }
    if fa < F_MINIMUM {
        host.warn(format!("$fa too small - clamping to {F_MINIMUM:.6}"));
        fa = F_MINIMUM;
    }
    Value::Num(circular_segment_count(radius, fn_, fs, fa).unwrap_or(3) as f64)
}

/// The segments of a whole circle of radius r ($fe, experimental, is off).
fn circular_segment_count(r: f64, fn_: f64, fs: f64, fa: f64) -> Option<i32> {
    if r < GRID_FINE || !fn_.is_finite() {
        return None;
    }
    let result = if fn_ > 0.0 {
        (if fn_ >= 3.0 { fn_ } else { 3.0 }).ceil()
    } else {
        cmax(cmin(360.0 / fa, r * 2.0 * std::f64::consts::PI / fs), 5.0).ceil()
    };
    Some(1.max(to_int(result.ceil())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_hash_as_python_does() {
        assert_eq!(hash_floating_point(42.0), 42);
        assert_eq!(hash_floating_point(-7.0), -7);
        assert_eq!(hash_floating_point(0.5), 1 << 30);
        assert_eq!(hash_floating_point(f64::NAN), 0);
    }

    #[test]
    fn the_twister_matches_std_mt19937() {
        // The 10000th output of a default-constructed std::mt19937 (seed 5489).
        let mut m = Mt19937::new(5489);
        for _ in 0..9999 {
            m.next();
        }
        assert_eq!(m.next(), 4_123_659_995);
    }
}

// --- src/io/dxfdim.cc

/// The arguments dxf_dim and dxf_cross share, read as Parameters::parse reads them.
struct DxfArgs {
    raw: String,
    path: String,
    layer: String,
    origin: (f64, f64),
    scale: f64,
    name: String,
    /// The file's time and size, for the cache key (-1 where it is not a regular file).
    stamp: (i128, i128),
}

/// Reads dxf_dim's and dxf_cross's arguments; None (after OpenSCAD's warning) where the
/// file does not exist.
fn dxf_args(caller: &str, args: Args, host: &mut dyn Host) -> Option<DxfArgs> {
    let mut warnings = Vec::new();
    let bound = bind(args, &[], &["file", "layer", "origin", "scale", "name"], true, &mut warnings);
    for w in warnings {
        host.warn(quote_var_warning(w));
    }
    let get = |n: &str| bound.iter().find(|(k, _)| &**k == n).map(|(_, v)| v.clone());
    let dir = host.file().and_then(Path::parent).filter(|d| !d.as_os_str().is_empty()).map(Path::to_path_buf).or_else(|| std::env::current_dir().ok()).unwrap_or_default();
    let (raw, path) = match get("file") {
        Some(v) => {
            let raw = v.to_str();
            let path = crate::modules::lookup_file(&raw, &dir);
            (raw, path)
        }
        None => (String::new(), String::new()),
    };
    let (mut x, mut y) = (0.0, 0.0);
    if let Some(o) = get("origin") {
        let mut ok = crate::modules::get_vec2(&o, &mut x, &mut y, false);
        ok &= x.is_finite() && y.is_finite();
        if !ok {
            host.warn(format!("{caller}(..., origin={}) could not be converted", o.to_echo()));
        }
    }
    let text = |v: Option<Value>| match v {
        Some(Value::Str(s)) => s.to_string(),
        _ => String::new(),
    };
    let layer = text(get("layer"));
    let name = text(get("name"));
    let scale = match get("scale") {
        Some(Value::Num(s)) => s,
        _ => 1.0,
    };
    let p = Path::new(&path);
    if path.is_empty() || !p.exists() {
        host.warn(format!("Can't open DXF file '{raw}'!"));
        return None;
    }
    let stamp = match std::fs::metadata(p) {
        Ok(m) if m.is_file() => (m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(-1, |d| d.as_nanos() as i128), m.len() as i128),
        _ => (-1, -1),
    };
    Some(DxfArgs { raw, path, layer, origin: (x, y), scale, name, stamp })
}

/// The drawing, read through isc-dxf, its warnings passed on whole (OpenSCAD writes them
/// without a location).
fn dxf_read(a: &DxfArgs, host: &mut dyn Host) -> isc_dxf::Drawing {
    let cwd = host.cwd().map(Path::to_path_buf).or_else(|| std::env::current_dir().ok()).unwrap_or_default();
    let shown = crate::modules::uncomplete(&a.path, &cwd);
    let opts = isc_dxf::Options { layer: Some(&a.layer), origin: isc_dxf::P2::new(a.origin.0, a.origin.1), scale: a.scale };
    let d = isc_dxf::read_file(Path::new(&a.path), &shown, &opts).unwrap_or_default();
    for w in &d.warnings {
        host.warn(format!("WARNING: {w}"));
    }
    d
}

thread_local! {
    /// OpenSCAD keeps each answer for the run, by file, arguments, time and size.
    static DXF_DIM_CACHE: RefCell<HashMap<String, f64>> = RefCell::new(HashMap::new());
    static DXF_CROSS_CACHE: RefCell<HashMap<String, [f64; 2]>> = RefCell::new(HashMap::new());
}

fn dxf_dim(args: Args, host: &mut dyn Host) -> Value {
    let Some(a) = dxf_args("dxf_dim", args, host) else { return Value::Undef };
    let key = format!("{}|{}|{}|{}|{}|{}|{}|{}", a.path, a.layer, a.name, a.origin.0, a.origin.1, a.scale, a.stamp.0, a.stamp.1);
    if let Some(v) = DXF_DIM_CACHE.with(|c| c.borrow().get(&key).copied()) {
        return Value::Num(v);
    }
    let d = dxf_read(&a, host);
    let found = |v: f64| {
        DXF_DIM_CACHE.with(|c| c.borrow_mut().insert(key.clone(), v));
        Value::Num(v)
    };
    for dim in &d.dims {
        if !a.name.is_empty() && dim.name != a.name {
            continue;
        }
        let c = &dim.coords;
        match dim.kind & 7 {
            0 => {
                // Rotated, horizontal or vertical: the span projected on the angle.
                let (x, y) = (c[4].x - c[3].x, c[4].y - c[3].y);
                return found((x * cos_degrees(dim.angle) + y * sin_degrees(dim.angle)).abs());
            }
            1 => {
                // Aligned.
                let (x, y) = (c[4].x - c[3].x, c[4].y - c[3].y);
                return found((x * x + y * y).sqrt());
            }
            2 => {
                // Angular (atan2's arguments as dxfdim.cc passes them).
                let a1 = atan2_degrees(c[0].x - c[5].x, c[0].y - c[5].y);
                let a2 = atan2_degrees(c[4].x - c[3].x, c[4].y - c[3].y);
                return found((a1 - a2).abs());
            }
            3 | 4 => {
                // Diameter or radius.
                let (x, y) = (c[5].x - c[0].x, c[5].y - c[0].y);
                return found((x * x + y * y).sqrt());
            }
            6 => {
                // Ordinate.
                return found(if dim.kind & 64 != 0 { c[3].x } else { c[3].y });
            }
            _ => {
                // 5 (angular by three points) and 7.
                host.warn(format!("Dimension '{}' in '{}', layer '{}' has unsupported type!", a.name, a.raw, a.layer));
                return Value::Undef;
            }
        }
    }
    host.warn(format!("Can't find dimension '{}' in '{}', layer '{}'!", a.name, a.raw, a.layer));
    Value::Undef
}

/// How many segments OpenSCAD draws a piece with at `$fn = 36` (CurveDiscretizer(36), as
/// dxfdim.cc reads the drawing): ceil(36 sweep / 360), at least 1; a circle of no radius
/// is 3, an arc of no radius 1.
fn dxf_segments(p: &isc_dxf::Piece) -> usize {
    let n = |r: f64, sweep: f64, fallback: usize| {
        if r < 1.0 / 1_048_576.0 || !sweep.is_finite() {
            fallback
        } else {
            // Less a hair, so a sweep of exactly 10 degrees, read back from radians, is one.
            ((36.0 * sweep.abs().to_degrees() / 360.0 - 1e-9).ceil() as usize).max(1)
        }
    };
    match *p {
        isc_dxf::Piece::Line { .. } => 1,
        isc_dxf::Piece::Arc { r, a0, a1, .. } => n(r, a1 - a0, if (a1 - a0).abs() >= std::f64::consts::TAU { 3 } else { 1 }),
        isc_dxf::Piece::Ellipse { major, t0, t1, .. } => n(major.len(), t1 - t0, 1),
    }
}

fn dxf_cross(args: Args, host: &mut dyn Host) -> Value {
    let Some(a) = dxf_args("dxf_cross", args, host) else { return Value::Undef };
    let key = format!("{}|{}|{}|{}|{}|{}|{}", a.path, a.layer, a.origin.0, a.origin.1, a.scale, a.stamp.0, a.stamp.1);
    let pair = |[x, y]: [f64; 2]| Value::vec(vec![Value::Num(x), Value::Num(y)]);
    if let Some(v) = DXF_CROSS_CACHE.with(|c| c.borrow().get(&key).copied()) {
        return pair(v);
    }
    let d = dxf_read(&a, host);
    // The first two paths of two points (one segment each), as lines: where they cross.
    let mut c = Vec::new();
    for l in &d.loops {
        if 1 + l.pieces.iter().map(dxf_segments).sum::<usize>() != 2 {
            continue;
        }
        c.push(l.points[0]);
        c.push(l.points[1]);
        if c.len() == 4 {
            let (x1, y1, x2, y2, x3, y3, x4, y4) = (c[0].x, c[0].y, c[1].x, c[1].y, c[2].x, c[2].y, c[3].x, c[3].y);
            let dem = (y4 - y3) * (x2 - x1) - (x4 - x3) * (y2 - y1);
            if dem == 0.0 {
                break;
            }
            let ua = ((x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)) / dem;
            let v = [x1 + ua * (x2 - x1), y1 + ua * (y2 - y1)];
            DXF_CROSS_CACHE.with(|cache| cache.borrow_mut().insert(key.clone(), v));
            return pair(v);
        }
    }
    host.warn(format!("Can't find cross in '{}', layer '{}'!", a.raw, a.layer));
    Value::Undef
}
