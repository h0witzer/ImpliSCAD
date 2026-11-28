//! Arguments bound to a builtin's parameters, translated from OpenSCAD's
//! src/core/Parameters.cc (parse_without_defaults, Parameters::parse for builtins, get,
//! lookupRadius).
//!
//! Portions translated from OpenSCAD (www.openscad.org),
//! Copyright (C) 2009-2011 Clifford Wolf <clifford@clifford.at> and
//!                         Marius Kintel <marius@kintel.net>.
//! Those portions are free software; you can redistribute them and/or modify them under the
//! terms of the GNU General Public License as published by the Free Software Foundation;
//! either version 2 of the License, or (at your option) any later version. ImpliSCAD as a
//! whole is distributed under the GNU Affero General Public License, version 3.

use crate::value::Value;
use std::rc::Rc;

/// An evaluated argument: positional where `name` is None.
#[derive(Clone, Debug)]
pub struct Arg {
    pub name: Option<Rc<str>>,
    pub value: Value,
}

pub type Args = Vec<Arg>;

pub fn is_special(name: &str) -> bool {
    name.starts_with('$')
}

/// Binds `args` to parameter names: named arguments by name; positional ones to the
/// required then optional names in order, skipping names already given by name. Extra
/// positional arguments are dropped (with a warning where `warn`). Returns the bound
/// (name, value) pairs in the order bound, and warnings.
pub fn bind(args: Args, required: &[&str], optional: &[&str], warn: bool, warnings: &mut Vec<String>) -> Vec<(Rc<str>, Value)> {
    let mut out: Vec<(Rc<str>, Value)> = Vec::new();
    let mut named: Vec<Rc<str>> = Vec::new();
    let mut pos = 0usize;
    let mut warned_extra = false;
    let n = required.len() + optional.len();
    for a in args {
        let name: Rc<str> = match a.name {
            Some(name) => {
                if named.contains(&name) {
                    warnings.push(format!("argument \"{name}\" supplied more than once"));
                } else if out.iter().any(|(k, _)| *k == name) {
                    warnings.push(format!("argument \"{name}\" overrides positional argument"));
                } else if warn && !is_special(&name) && !required.contains(&&*name) && !optional.contains(&&*name) {
                    warnings.push(format!("variable \"{name}\" not specified as parameter"));
                }
                named.push(name.clone());
                name
            }
            None => {
                let mut found = None;
                while pos < n {
                    let cand = if pos < required.len() { required[pos] } else { optional[pos - required.len()] };
                    pos += 1;
                    if !named.iter().any(|x| &**x == cand) {
                        found = Some(Rc::from(cand));
                        break;
                    }
                }
                match found {
                    Some(f) => f,
                    None => {
                        if warn && !warned_extra {
                            warnings.push("Too many unnamed arguments supplied".into());
                            warned_extra = true;
                        }
                        continue;
                    }
                }
            }
        };
        if let Some(slot) = out.iter_mut().find(|(k, _)| *k == name) {
            slot.1 = a.value;
        } else {
            out.push((name, a.value));
        }
    }
    out
}

/// A builtin module's parameters: the bound arguments, and the special variables ($fn and
/// the like) as the caller sees them (an argument named $x overrides the caller's $x).
pub struct Params<'a> {
    pub bound: Vec<(Rc<str>, Value)>,
    pub specials: &'a dyn Fn(&str) -> Option<Value>,
    pub warnings: Vec<String>,
}

impl<'a> Params<'a> {
    /// OpenSCAD's Parameters::parse for builtins: required parameters not given are
    /// undefined; optional ones are absent.
    pub fn parse(args: Args, required: &[&str], optional: &[&str], specials: &'a dyn Fn(&str) -> Option<Value>) -> Params<'a> {
        let mut warnings = Vec::new();
        let mut bound = bind(args, required, optional, true, &mut warnings);
        for r in required {
            if !bound.iter().any(|(k, _)| &**k == *r) {
                bound.push((Rc::from(*r), Value::Undef));
            }
        }
        Params { bound, specials, warnings }
    }

    /// The value of `name`: a special variable from the arguments or else the caller's
    /// scope; anything else from the arguments.
    pub fn lookup(&self, name: &str) -> Option<Value> {
        if let Some((_, v)) = self.bound.iter().find(|(k, _)| &**k == name) {
            return Some(v.clone());
        }
        if is_special(name) {
            return (self.specials)(name);
        }
        None
    }

    pub fn contains(&self, name: &str) -> bool {
        self.lookup(name).is_some()
    }

    /// The value, undef where absent.
    pub fn get(&self, name: &str) -> Value {
        self.lookup(name).unwrap_or(Value::Undef)
    }

    /// The first of `names` that is defined (a warning where several are).
    pub fn get_any(&mut self, names: &[&str]) -> Value {
        let mut found: Option<(&str, Value)> = None;
        for n in names {
            if let Some(v) = self.lookup(n).filter(|v| !v.is_undef()) {
                if let Some((m, _)) = &found {
                    self.warnings.push(format!("Specified both \"{m}\" and \"{n}\""));
                } else {
                    found = Some((n, v));
                }
            }
        }
        found.map_or(Value::Undef, |(_, v)| v)
    }

    /// A number, or `default` where absent or not a number.
    pub fn num_or(&self, name: &str, default: f64) -> f64 {
        self.lookup(name).and_then(|v| v.num()).unwrap_or(default)
    }

    /// A radius from a diameter (`d`, preferred) or a radius (`r`) argument
    /// (lookupRadius); None where neither is a number.
    pub fn radius(&mut self, caller: &str, d: &str, r: &str, no_zero: bool) -> Option<f64> {
        let (dv, rv) = (self.get(d), self.get(r));
        let (val, found) = match (dv.num(), rv.num()) {
            (Some(dd), rr) => {
                if rr.is_some() {
                    self.warnings.push(format!("Ignoring radius argument \"{r}\" as diameter \"{d}\" is defined too."));
                }
                (dd / 2.0, d)
            }
            (None, Some(rr)) => (rr, r),
            (None, None) => return None,
        };
        if !val.is_finite() {
            self.warnings.push(format!("{caller}(..., {found}={}) argument cannot be infinite or nan", self.get(found).to_str()));
        } else if no_zero && val <= 0.0 {
            self.warnings.push(format!("{caller}(..., {found}={}) argument must be greater than zero", self.get(found).to_str()));
        } else if val < 0.0 {
            self.warnings.push(format!("{caller}(..., {found}={}) argument cannot be negative", self.get(found).to_str()));
        }
        Some(val)
    }
}
