//! OpenSCAD's values and their operators, translated from OpenSCAD's src/core/Value.cc,
//! Value.h and RangeType.h.
//!
//! Portions translated from OpenSCAD (www.openscad.org),
//! Copyright (C) 2009-2011 Clifford Wolf <clifford@clifford.at> and
//!                         Marius Kintel <marius@kintel.net>.
//! Those portions are free software; you can redistribute them and/or modify them under the
//! terms of the GNU General Public License as published by the Free Software Foundation;
//! either version 2 of the License, or (at your option) any later version. ImpliSCAD as a
//! whole is distributed under the GNU Affero General Public License, version 3.

use crate::ast::FunctionDef;
use std::cell::RefCell;
use std::fmt::{self, Write};
use std::rc::Rc;

/// A function value: its definition and the scope it was made in.
pub struct Closure {
    pub def: Rc<FunctionDef>,
    pub env: crate::eval::Env,
}

impl fmt::Debug for Closure {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "function({} params)", self.def.params.len())
    }
}

/// An object (from `object()` or imported JSON): keys in the order set.
#[derive(Debug, Default)]
pub struct Object {
    pub keys: Vec<Rc<str>>,
    pub values: Vec<Value>,
}

impl Object {
    pub fn get(&self, k: &str) -> Option<&Value> {
        self.keys.iter().position(|x| &**x == k).map(|i| &self.values[i])
    }
}

#[derive(Clone, Debug, Default)]
pub enum Value {
    #[default]
    Undef,
    Bool(bool),
    Num(f64),
    Str(Rc<str>),
    Vector(Rc<Vec<Value>>),
    Range(Range),
    Function(Rc<Closure>),
    Object(Rc<RefCell<Object>>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Range {
    pub begin: f64,
    pub step: f64,
    pub end: f64,
}

/// The most values a range is iterated for (RangeType::MAX_RANGE_STEPS).
pub const MAX_RANGE_STEPS: u32 = 10000;

impl Range {
    /// How many values the range holds (RangeType::numValues).
    pub fn len(&self) -> u32 {
        let (b, s, e) = (self.begin, self.step, self.end);
        if b.is_nan() || e.is_nan() || s.is_nan() {
            return 0;
        }
        if s < 0.0 {
            if b < e {
                return 0;
            }
        } else if b > e {
            return 0;
        }
        if b == e || s.is_infinite() {
            return 1;
        }
        if b.is_infinite() || e.is_infinite() || s == 0.0 {
            return u32::MAX;
        }
        // Nudged up, for a quotient just below a whole number.
        let steps = next_toward((e - b) / s, u32::MAX as f64);
        if !(steps >= 0.0 && steps < u32::MAX as f64) {
            return u32::MAX;
        }
        let n = steps as u32;
        if n == u32::MAX {
            u32::MAX
        } else {
            n + 1
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The values, begin + step * i (empty where any part is NaN or the step is zero).
    pub fn values(&self) -> impl Iterator<Item = f64> + '_ {
        let n = if self.begin.is_nan() || self.end.is_nan() || self.step.is_nan() || self.step == 0.0 { 0 } else { self.len() };
        (0..n).map(move |i| self.begin + self.step * i as f64)
    }
}

/// x moved one representable step toward `to` (C's nextafter).
fn next_toward(x: f64, to: f64) -> f64 {
    if x.is_nan() || to.is_nan() {
        return f64::NAN;
    }
    if x == to {
        return to;
    }
    if x == 0.0 {
        let tiny = f64::from_bits(1);
        return if to > 0.0 { tiny } else { -tiny };
    }
    let bits = x.to_bits();
    let up = (to > x) == (x > 0.0);
    f64::from_bits(if up { bits + 1 } else { bits - 1 })
}

impl From<f64> for Value {
    fn from(v: f64) -> Value {
        Value::Num(v)
    }
}

impl From<bool> for Value {
    fn from(v: bool) -> Value {
        Value::Bool(v)
    }
}

impl From<&str> for Value {
    fn from(v: &str) -> Value {
        Value::Str(Rc::from(v))
    }
}

impl From<Vec<Value>> for Value {
    fn from(v: Vec<Value>) -> Value {
        Value::Vector(Rc::new(v))
    }
}

impl Value {
    pub fn vec(v: Vec<Value>) -> Value {
        Value::Vector(Rc::new(v))
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Undef => "undefined",
            Value::Bool(_) => "bool",
            Value::Num(_) => "number",
            Value::Str(_) => "string",
            Value::Vector(_) => "vector",
            Value::Range(_) => "range",
            Value::Function(_) => "function",
            Value::Object(_) => "object",
        }
    }

    pub fn is_undef(&self) -> bool {
        matches!(self, Value::Undef)
    }

    pub fn to_bool(&self) -> bool {
        match self {
            Value::Undef => false,
            Value::Bool(b) => *b,
            Value::Num(x) => *x != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::Vector(v) => !v.is_empty(),
            Value::Range(_) => true,
            Value::Object(o) => !o.borrow().keys.is_empty(),
            Value::Function(_) => true,
        }
    }

    /// The number, 0 for anything else (toDouble).
    pub fn to_f64(&self) -> f64 {
        match self {
            Value::Num(x) => *x,
            _ => 0.0,
        }
    }

    pub fn num(&self) -> Option<f64> {
        match self {
            Value::Num(x) => Some(*x),
            _ => None,
        }
    }

    pub fn finite(&self) -> Option<f64> {
        self.num().filter(|x| x.is_finite())
    }

    pub fn as_vec(&self) -> Option<&[Value]> {
        match self {
            Value::Vector(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    /// Two numbers (getVec2), finite ones where `finite`.
    pub fn vec2(&self, finite: bool) -> Option<[f64; 2]> {
        let v = self.as_vec()?;
        if v.len() != 2 {
            return None;
        }
        let g = |x: &Value| if finite { x.finite() } else { x.num() };
        Some([g(&v[0])?, g(&v[1])?])
    }

    /// Three numbers (getVec3), or two with z = `z` where given.
    pub fn vec3(&self, z: Option<f64>) -> Option<[f64; 3]> {
        let v = self.as_vec()?;
        match (v.len(), z) {
            (2, Some(z)) => Some([v[0].num()?, v[1].num()?, z]),
            (3, _) => Some([v[0].num()?, v[1].num()?, v[2].num()?]),
            _ => None,
        }
    }

    /// The value as OpenSCAD's `str()` writes it (strings bare).
    pub fn to_str(&self) -> String {
        match self {
            Value::Str(s) => s.to_string(),
            _ => self.to_echo(),
        }
    }

    /// The value as `echo` writes it (strings quoted, unescaped).
    pub fn to_echo(&self) -> String {
        let mut s = String::new();
        self.write_echo(&mut s);
        s
    }

    fn write_echo(&self, s: &mut String) {
        match self {
            Value::Undef => s.push_str("undef"),
            Value::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
            Value::Num(x) => s.push_str(&num_to_string(*x)),
            Value::Str(t) => {
                s.push('"');
                s.push_str(t);
                s.push('"');
            }
            Value::Vector(v) => {
                s.push('[');
                for (i, x) in v.iter().enumerate() {
                    if i > 0 {
                        s.push_str(", ");
                    }
                    x.write_echo(s);
                }
                s.push(']');
            }
            Value::Range(r) => {
                let _ = write!(s, "[{} : {} : {}]", num_to_string(r.begin), num_to_string(r.step), num_to_string(r.end));
            }
            Value::Function(f) => s.push_str(&crate::print::function(&f.def)),
            Value::Object(o) => {
                let o = o.borrow();
                s.push('{');
                let mut sep = " ";
                for (k, v) in o.keys.iter().zip(&o.values) {
                    s.push_str(sep);
                    if key_is_identifier(k) {
                        s.push_str(k);
                    } else {
                        s.push_str(&quoted(k));
                    }
                    s.push_str(" : ");
                    v.write_echo(s);
                    sep = ", ";
                }
                s.push_str(" }");
            }
        }
    }

    // --- Operators (Value.cc). Undefined operations give undef.

    pub fn eq(&self, o: &Value) -> Value {
        Value::Bool(self.equals(o))
    }

    fn equals(&self, o: &Value) -> bool {
        match (self, o) {
            (Value::Undef, Value::Undef) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Num(a), Value::Num(b)) => a == b,
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::Vector(a), Value::Vector(b)) => a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.equals(y)),
            (Value::Range(a), Value::Range(b)) => range_eq(a, b),
            (Value::Function(a), Value::Function(b)) => Rc::ptr_eq(a, b),
            (Value::Object(a), Value::Object(b)) => {
                if Rc::ptr_eq(a, b) {
                    return true;
                }
                let (a, b) = (a.borrow(), b.borrow());
                a.keys.len() == b.keys.len() && a.keys.iter().zip(&a.values).all(|(k, v)| b.get(k).is_some_and(|w| v.equals(w)))
            }
            _ => false,
        }
    }

    pub fn ne(&self, o: &Value) -> Value {
        Value::Bool(!self.equals(o))
    }

    /// a < b: numbers, strings, bools, vectors (lexicographic), ranges; undef otherwise.
    pub fn lt(&self, o: &Value) -> Value {
        match (self, o) {
            (Value::Num(a), Value::Num(b)) => Value::Bool(a < b),
            (Value::Bool(a), Value::Bool(b)) => Value::Bool(a < b),
            (Value::Str(a), Value::Str(b)) => Value::Bool(a < b),
            (Value::Vector(a), Value::Vector(b)) => vec_lt(a, b),
            (Value::Range(a), Value::Range(b)) => Value::Bool(range_lt(a, b)),
            _ => Value::Undef,
        }
    }

    pub fn gt(&self, o: &Value) -> Value {
        match (self, o) {
            (Value::Num(a), Value::Num(b)) => Value::Bool(a > b),
            (Value::Bool(a), Value::Bool(b)) => Value::Bool(a > b),
            (Value::Str(a), Value::Str(b)) => Value::Bool(a > b),
            (Value::Vector(a), Value::Vector(b)) => vec_lt(b, a),
            (Value::Range(a), Value::Range(b)) => Value::Bool(range_lt(b, a)),
            _ => Value::Undef,
        }
    }

    pub fn le(&self, o: &Value) -> Value {
        match (self, o) {
            (Value::Num(a), Value::Num(b)) => Value::Bool(a <= b),
            (Value::Bool(a), Value::Bool(b)) => Value::Bool(a <= b),
            (Value::Str(a), Value::Str(b)) => Value::Bool(a <= b),
            (Value::Vector(a), Value::Vector(b)) => match vec_lt(b, a) {
                Value::Bool(x) => Value::Bool(!x),
                u => u,
            },
            (Value::Range(a), Value::Range(b)) => Value::Bool(!range_lt(b, a) || range_eq(a, b)),
            _ => Value::Undef,
        }
    }

    pub fn ge(&self, o: &Value) -> Value {
        match (self, o) {
            (Value::Num(a), Value::Num(b)) => Value::Bool(a >= b),
            (Value::Bool(a), Value::Bool(b)) => Value::Bool(a >= b),
            (Value::Str(a), Value::Str(b)) => Value::Bool(a >= b),
            (Value::Vector(a), Value::Vector(b)) => match vec_lt(a, b) {
                Value::Bool(x) => Value::Bool(!x),
                u => u,
            },
            (Value::Range(a), Value::Range(b)) => Value::Bool(!range_lt(a, b) || range_eq(a, b)),
            _ => Value::Undef,
        }
    }

    pub fn add(&self, o: &Value) -> Value {
        match (self, o) {
            (Value::Num(a), Value::Num(b)) => Value::Num(a + b),
            (Value::Vector(a), Value::Vector(b)) => Value::vec(a.iter().zip(b.iter()).map(|(x, y)| x.add(y)).collect()),
            _ => Value::Undef,
        }
    }

    pub fn sub(&self, o: &Value) -> Value {
        match (self, o) {
            (Value::Num(a), Value::Num(b)) => Value::Num(a - b),
            (Value::Vector(a), Value::Vector(b)) => Value::vec(a.iter().zip(b.iter()).map(|(x, y)| x.sub(y)).collect()),
            _ => Value::Undef,
        }
    }

    pub fn mul(&self, o: &Value) -> Value {
        match (self, o) {
            (Value::Num(a), Value::Num(b)) => Value::Num(a * b),
            (Value::Num(_), Value::Vector(v)) => Value::vec(v.iter().map(|x| x.mul(self)).collect()),
            (Value::Vector(v), Value::Num(_)) => Value::vec(v.iter().map(|x| x.mul(o)).collect()),
            (Value::Vector(a), Value::Vector(b)) => mul_vectors(a, b),
            _ => Value::Undef,
        }
    }

    pub fn div(&self, o: &Value) -> Value {
        match (self, o) {
            (Value::Num(a), Value::Num(b)) => Value::Num(a / b),
            (Value::Vector(v), Value::Num(_)) => Value::vec(v.iter().map(|x| x.div(o)).collect()),
            (Value::Num(_), Value::Vector(v)) => Value::vec(v.iter().map(|x| self.div(x)).collect()),
            _ => Value::Undef,
        }
    }

    pub fn rem(&self, o: &Value) -> Value {
        match (self, o) {
            // fmod: the remainder takes the dividend's sign, as Rust's % does on floats.
            (Value::Num(a), Value::Num(b)) => Value::Num(a % b),
            _ => Value::Undef,
        }
    }

    pub fn pow(&self, o: &Value) -> Value {
        match (self, o) {
            (Value::Num(a), Value::Num(b)) => Value::Num(a.powf(*b)),
            _ => Value::Undef,
        }
    }

    pub fn neg(&self) -> Value {
        match self {
            Value::Num(a) => Value::Num(-a),
            Value::Vector(v) => Value::vec(v.iter().map(Value::neg).collect()),
            _ => Value::Undef,
        }
    }

    pub fn not(&self) -> Value {
        Value::Bool(!self.to_bool())
    }

    fn int(&self) -> i64 {
        // trunc, saturating as a C++ double-to-int64 conversion would not; out-of-range is
        // undefined there.
        self.to_f64().trunc() as i64
    }

    pub fn bit_not(&self) -> Value {
        match self {
            Value::Num(_) => Value::Num(!self.int() as f64),
            _ => Value::Undef,
        }
    }

    pub fn bit_and(&self, o: &Value) -> Value {
        match (self, o) {
            (Value::Num(_), Value::Num(_)) => Value::Num((self.int() & o.int()) as f64),
            _ => Value::Undef,
        }
    }

    pub fn bit_or(&self, o: &Value) -> Value {
        match (self, o) {
            (Value::Num(_), Value::Num(_)) => Value::Num((self.int() | o.int()) as f64),
            _ => Value::Undef,
        }
    }

    pub fn shl(&self, o: &Value) -> Value {
        match (self, o) {
            (Value::Num(_), Value::Num(_)) => {
                let (l, r) = (self.int(), o.int());
                if !(0..64).contains(&r) {
                    return Value::Undef;
                }
                Value::Num(((l as u64) << r) as i64 as f64)
            }
            _ => Value::Undef,
        }
    }

    pub fn shr(&self, o: &Value) -> Value {
        match (self, o) {
            (Value::Num(_), Value::Num(_)) => {
                let (l, r) = (self.int(), o.int());
                if !(0..64).contains(&r) {
                    return Value::Undef;
                }
                Value::Num((l >> r) as f64)
            }
            _ => Value::Undef,
        }
    }

    /// a[i]: vectors and strings by index (strings by character), ranges by 0..2 (begin,
    /// step, end), objects by key.
    pub fn index(&self, i: &Value) -> Value {
        match (self, i) {
            (Value::Vector(v), Value::Num(x)) => v.get(to_u32(*x) as usize).cloned().unwrap_or(Value::Undef),
            (Value::Str(s), Value::Num(x)) => s.chars().nth(to_u32(*x) as usize).map_or(Value::Undef, |c| Value::Str(Rc::from(c.to_string()))),
            (Value::Range(r), Value::Num(x)) => match to_u32(*x) {
                0 => Value::Num(r.begin),
                1 => Value::Num(r.step),
                2 => Value::Num(r.end),
                _ => Value::Undef,
            },
            (Value::Object(o), Value::Str(k)) => o.borrow().get(k).cloned().unwrap_or(Value::Undef),
            _ => Value::Undef,
        }
    }
}

/// A number as an index: out of range (or not finite) becomes u32::MAX.
fn to_u32(d: f64) -> u32 {
    if d.is_finite() && d > -1.0 && d < 4294967296.0 {
        d as u32
    } else {
        u32::MAX
    }
}

fn range_eq(a: &Range, b: &Range) -> bool {
    let (n1, n2) = (a.len(), b.len());
    if n1 == 0 {
        return n2 == 0;
    }
    n2 != 0 && a.begin == b.begin && a.step == b.step && n1 == n2
}

fn range_lt(a: &Range, b: &Range) -> bool {
    let (n1, n2) = (a.len(), b.len());
    if n1 == 0 {
        return 0 < n2;
    }
    if n2 == 0 {
        return false;
    }
    a.begin < b.begin || (a.begin == b.begin && (a.step < b.step || (a.step == b.step && n1 < n2)))
}

fn vec_lt(a: &[Value], b: &[Value]) -> Value {
    for (x, y) in a.iter().zip(b) {
        match x.lt(y) {
            Value::Bool(true) => return Value::Bool(true),
            Value::Bool(false) => {}
            u => return u,
        }
        if y.lt(x).to_bool() {
            return Value::Bool(false);
        }
    }
    Value::Bool(a.len() < b.len())
}

fn dot(a: &[Value], b: &[Value]) -> Value {
    let mut r = 0.0;
    for (x, y) in a.iter().zip(b) {
        match (x, y) {
            (Value::Num(x), Value::Num(y)) => r += x * y,
            _ => return Value::Undef,
        }
    }
    Value::Num(r)
}

/// vector * matrix (multvecmat): `m` has a row per element of `v`.
fn vec_mat(v: &[Value], m: &[Value]) -> Value {
    let Some(cols) = m[0].as_vec().map(<[Value]>::len) else { return Value::Undef };
    let mut out = Vec::with_capacity(cols);
    for i in 0..cols {
        let mut r = 0.0;
        for (j, x) in v.iter().enumerate() {
            let Some(row) = m[j].as_vec().filter(|r| r.len() == cols) else { return Value::Undef };
            match (x, &row[i]) {
                (Value::Num(x), Value::Num(y)) => r += x * y,
                _ => return Value::Undef,
            }
        }
        out.push(Value::Num(r));
    }
    Value::vec(out)
}

/// matrix * vector (multmatvec).
fn mat_vec(m: &[Value], v: &[Value]) -> Value {
    let mut out = Vec::with_capacity(m.len());
    for row in m {
        let Some(row) = row.as_vec().filter(|r| r.len() == v.len()) else { return Value::Undef };
        let mut r = 0.0;
        for (x, y) in row.iter().zip(v) {
            match (x, y) {
                (Value::Num(x), Value::Num(y)) => r += x * y,
                _ => return Value::Undef,
            }
        }
        out.push(Value::Num(r));
    }
    Value::vec(out)
}

fn mul_vectors(a: &[Value], b: &[Value]) -> Value {
    if a.is_empty() || b.is_empty() {
        return Value::Undef;
    }
    match (&a[0], &b[0]) {
        (Value::Num(_), Value::Num(_)) if a.len() == b.len() => dot(a, b),
        (Value::Num(_), Value::Vector(_)) if a.len() == b.len() => vec_mat(a, b),
        (Value::Vector(r), Value::Num(_)) if r.len() == b.len() => mat_vec(a, b),
        (Value::Vector(r), Value::Vector(_)) if r.len() == b.len() => {
            let mut out = Vec::with_capacity(a.len());
            for row in a {
                let Some(row) = row.as_vec().filter(|r| r.len() == b.len()) else { return Value::Undef };
                match vec_mat(row, b) {
                    Value::Undef => return Value::Undef,
                    v => out.push(v),
                }
            }
            Value::vec(out)
        }
        _ => Value::Undef,
    }
}

/// A key that prints bare in an object: an identifier, or empty (keyIsIdentifier accepts
/// the empty key).
pub fn key_is_identifier(k: &str) -> bool {
    let mut c = k.chars();
    match c.next() {
        None => true,
        Some(f) => (f.is_ascii_alphabetic() || f == '_' || f == '$') && c.all(|c| c.is_ascii_alphanumeric() || c == '_'),
    }
}

/// A string in double quotes with \t \n \r " \\ escaped (QuotedString).
pub fn quoted(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '\t' => o.push_str("\\t"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// A number as OpenSCAD writes it (DoubleConvert): six significant digits, rounded half
/// away from zero on the exact value, trailing zeros dropped; in exponent form ("1e+6",
/// "1.5e-7") where the decimal exponent is below -5 or above 5 (double-conversion's
/// ToPrecision with 5 leading and 0 trailing padding zeros).
pub fn num_to_string(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf".into() } else { "inf".into() };
    }
    if x == 0.0 {
        // UNIQUE_ZERO: -0 prints as 0.
        return "0".into();
    }
    let neg = x < 0.0;
    // The exact decimal expansion, then rounded to six digits half up.
    let full = format!("{:.40e}", x.abs());
    let (mant, exp) = full.split_once('e').unwrap();
    let mut exp: i32 = exp.parse().unwrap();
    let digits: Vec<u8> = mant.bytes().filter(u8::is_ascii_digit).map(|c| c - b'0').collect();
    let mut d: Vec<u8> = digits[..6].to_vec();
    if digits[6] >= 5 {
        let mut i = 5;
        loop {
            d[i] += 1;
            if d[i] < 10 {
                break;
            }
            d[i] = 0;
            if i == 0 {
                d.insert(0, 1);
                d.pop();
                exp += 1;
                break;
            }
            i -= 1;
        }
    }
    while d.len() > 1 && *d.last().unwrap() == 0 {
        d.pop();
    }
    let ds: String = d.iter().map(|c| (b'0' + c) as char).collect();
    let mut s = String::new();
    if neg {
        s.push('-');
    }
    if !(-5..6).contains(&exp) {
        // d.ddddde+XX, the exponent at least two digits.
        s.push_str(&ds[..1]);
        if ds.len() > 1 {
            s.push('.');
            s.push_str(&ds[1..]);
        }
        s.push('e');
        s.push(if exp < 0 { '-' } else { '+' });
        let _ = write!(s, "{}", exp.abs());
    } else if exp < 0 {
        s.push_str("0.");
        for _ in 0..(-exp - 1) {
            s.push('0');
        }
        s.push_str(&ds);
    } else {
        let e = exp as usize;
        if ds.len() <= e + 1 {
            s.push_str(&ds);
            for _ in 0..(e + 1 - ds.len()) {
                s.push('0');
            }
        } else {
            s.push_str(&ds[..e + 1]);
            s.push('.');
            s.push_str(&ds[e + 1..]);
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As OpenSCAD 2026.11.27 echoes them.
    #[test]
    fn numbers_print_as_openscad_prints_them() {
        let cases: [(f64, &str); 19] = [
            (1000000.0, "1e+6"),
            (999999.0, "999999"),
            (123456.7, "123457"),
            (1234567.0, "1.23457e+6"),
            (0.00001, "0.00001"),
            (0.000001, "1e-6"),
            (1.5e-7, "1.5e-7"),
            (1.0 / 3.0, "0.333333"),
            (2.0 / 3.0, "0.666667"),
            (-0.0, "0"),
            (1e21, "1e+21"),
            (1e22, "1e+22"),
            (100000.0, "100000"),
            (1234565.0, "1.23457e+6"),
            (0.1 + 0.2, "0.3"),
            (12345.65, "12345.6"),
            (1e100, "1e+100"),
            (-2.5e-10, "-2.5e-10"),
            (0.000123456789, "0.000123457"),
        ];
        for (x, s) in cases {
            assert_eq!(num_to_string(x), s, "{x:e}");
        }
    }
}
