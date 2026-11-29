//! The evaluator: contexts, scopes, user functions and modules, and the control modules,
//! translated from OpenSCAD's src/core (Context.cc, ContextFrame.cc, ScopeContext.cc,
//! EvaluationSession.cc, UserModule.cc, ModuleInstantiation.cc, Children.cc, control.cc,
//! Expression.cc, Parameters.cc).
//!
//! As in OpenSCAD: ordinary variables are lexical (looked up through the chain of contexts
//! a context was made in); special variables ($fn and the like) are dynamic (looked up
//! through the stack of contexts alive at the moment, most recent first). Every context is
//! on that stack while it is alive. Function calls in tail position (through ?:, let,
//! assert and echo) reuse their stack slot, so tail recursion runs in constant depth.
//!
//! Portions translated from OpenSCAD (www.openscad.org),
//! Copyright (C) 2009-2011 Clifford Wolf <clifford@clifford.at> and
//!                         Marius Kintel <marius@kintel.net>.
//! Those portions are free software; you can redistribute them and/or modify them under the
//! terms of the GNU General Public License as published by the Free Software Foundation;
//! either version 2 of the License, or (at your option) any later version. ImpliSCAD as a
//! whole is distributed under the GNU Affero General Public License, version 3.

use crate::ast::{self, Assign, BinOp, CallKind, Expr, ExprKind, FunctionDef, Lit, Loc, ModuleDef, Scope, UnOp};
use crate::params::{bind, Arg, Args};
use crate::value::{Closure, Value};
use crate::{Error, Loader};
use isc_csg::Call as Node;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// A lexical context.
pub type Env = Rc<Frame>;

/// Where a context's definitions come from: a parsed file, a module body, or a block of a
/// module call or an if statement.
#[derive(Clone)]
pub enum ScopeRef {
    File(Rc<ast::File>),
    Module(Rc<ModuleDef>),
    Children(Rc<ast::Call>),
    Then(Rc<ast::Call>),
    Else(Rc<ast::Call>),
}

impl ScopeRef {
    pub fn scope(&self) -> &Scope {
        match self {
            ScopeRef::File(f) => &f.scope,
            ScopeRef::Module(m) => &m.body,
            ScopeRef::Children(c) | ScopeRef::Then(c) | ScopeRef::Else(c) => match (&c.kind, self) {
                (CallKind::Module { children, .. }, _) => children,
                (CallKind::If { otherwise: Some(e), .. }, ScopeRef::Else(_)) => e,
                (CallKind::If { then, .. }, _) => then,
            },
        }
    }
}

/// A user module's children: the block written with its call, and the context the call was
/// made in.
#[derive(Clone)]
pub struct ChildScope {
    pub scope: ScopeRef,
    pub env: Env,
}

/// One context (OpenSCAD's Context and its frame).
#[derive(Default)]
pub struct Frame {
    pub parent: Option<Env>,
    vars: RefCell<Vec<(Rc<str>, Value)>>,
    specials: RefCell<Vec<(Rc<str>, Value)>>,
    /// Functions and modules defined here (scope contexts).
    pub scope: Option<ScopeRef>,
    /// Files `use`d (a file's context).
    pub uses: Vec<String>,
    /// The children of the user module this is the context of.
    pub children: Option<ChildScope>,
    /// The builtin context, root of every chain.
    pub root: bool,
}

impl Frame {
    fn child(parent: &Env) -> Frame {
        Frame { parent: Some(parent.clone()), ..Frame::default() }
    }

    pub fn set(&self, name: &Rc<str>, v: Value) {
        let map = if name.starts_with('$') { &self.specials } else { &self.vars };
        let mut m = map.borrow_mut();
        if let Some(slot) = m.iter_mut().find(|(k, _)| k == name) {
            slot.1 = v;
        } else {
            m.push((name.clone(), v));
        }
    }

    pub fn local(&self, name: &str) -> Option<Value> {
        let map = if name.starts_with('$') { &self.specials } else { &self.vars };
        map.borrow().iter().find(|(k, _)| &**k == name).map(|(_, v)| v.clone())
    }

    /// Copies this frame's special variables into `to` (apply_config_variables).
    fn copy_specials(&self, to: &Frame) {
        for (k, v) in self.specials.borrow().iter() {
            to.set(k, v.clone());
        }
    }
}

/// What the evaluator asks of the builtin functions and geometry modules (builtins.rs and
/// modules.rs).
pub trait Natives: Sync {
    fn is_function(&self, name: &str) -> bool;
    /// `modules` is the stack of user modules being instantiated, innermost last.
    /// `specials` reads the caller's special variables ($fn and the like). `file` is the
    /// file the call is written in (dxf_dim and dxf_cross resolve against it).
    fn call_function(&self, name: &str, args: Args, specials: &dyn Fn(&str) -> Option<Value>, warnings: &mut Vec<String>, modules: &[Rc<str>], file: &Path) -> Value;
    /// None: not a geometry module; Some(true): it instantiates its children.
    fn module_children(&self, name: &str) -> Option<bool>;
    #[allow(clippy::too_many_arguments)]
    /// `file` is the file the call is written in (import and surface resolve against it).
    fn instantiate(&self, name: &str, args: Args, specials: &dyn Fn(&str) -> Option<Value>, children: Vec<Node>, has_children: bool, line: usize, file: &Path, warnings: &mut Vec<String>) -> Option<Node>;
}

/// A function found by name.
enum Callable {
    Builtin(Rc<str>),
    User(Rc<FunctionDef>, Env),
}

/// A module found by name.
enum Module {
    User(Rc<ModuleDef>, Env),
    Control(&'static str),
    Native,
}

const CONTROL: [&str; 6] = ["children", "echo", "assert", "for", "let", "intersection_for"];

/// How deeply nested a vector echo may write before the evaluator stops, as OpenSCAD's
/// stack check does while it writes one (OpenSCAD 2026.11.27 on Windows writes 31,248 levels
/// and stops at 31,392: tests/data/scad/issues/issue4172-echo-vector-stack-exhaust.scad).
pub const MAX_ECHO_NESTING: usize = 31_300;

/// How deeply vectors nest in `v` (0 for a scalar), without recursion.
fn nesting(v: &Value) -> usize {
    let mut deepest = 0;
    let mut todo: Vec<(&Value, usize)> = vec![(v, 0)];
    while let Some((v, d)) = todo.pop() {
        if let Value::Vector(items) = v {
            deepest = deepest.max(d + 1);
            todo.extend(items.iter().map(|x| (x, d + 1)));
        }
    }
    deepest
}

/// How deep calls may nest before the evaluator stops with OpenSCAD's recursion error.
pub const MAX_DEPTH: u32 = 20_000;

pub struct Evaluator<'n> {
    natives: &'n dyn Natives,
    loader: Loader,
    stack: RefCell<Vec<Env>>,
    module_names: RefCell<Vec<Rc<str>>>,
    used: RefCell<HashMap<String, Option<Rc<ast::File>>>>,
    depth: Cell<u32>,
    pub warnings: RefCell<Vec<String>>,
    /// Echo output, each line as OpenSCAD writes it ("ECHO: ...").
    pub echoes: RefCell<Vec<String>>,
    /// The error that stopped evaluation, as OpenSCAD writes it ("ERROR: ...").
    pub errors: RefCell<Vec<String>>,
    /// Every file read, by the number locations carry.
    pub files: RefCell<Vec<PathBuf>>,
}

type R<T> = Result<T, Error>;

/// Pops the context stack back to `len` when dropped.
struct Popper<'a> {
    stack: &'a RefCell<Vec<Env>>,
    len: usize,
}

impl Drop for Popper<'_> {
    fn drop(&mut self) {
        self.stack.borrow_mut().truncate(self.len);
    }
}

fn group(children: Vec<Node>, line: usize) -> Node {
    Node { name: "group".into(), modifiers: vec![], args: vec![], children, line }
}

impl<'n> Evaluator<'n> {
    pub fn new(natives: &'n dyn Natives, loader: Loader, files: Vec<PathBuf>) -> Evaluator<'n> {
        Evaluator {
            natives,
            loader,
            stack: RefCell::new(Vec::new()),
            module_names: RefCell::new(Vec::new()),
            used: RefCell::new(HashMap::new()),
            depth: Cell::new(0),
            warnings: RefCell::new(Vec::new()),
            echoes: RefCell::new(Vec::new()),
            errors: RefCell::new(Vec::new()),
            files: RefCell::new(files),
        }
    }

    fn push(&self, env: &Env) -> Popper<'_> {
        let mut s = self.stack.borrow_mut();
        let len = s.len();
        s.push(env.clone());
        Popper { stack: &self.stack, len }
    }

    fn warn(&self, loc: Loc, msg: String) {
        // Deprecation notices are written as they come, without a location, and so are
        // warnings a builtin writes whole (the DXF reader's, which carry none).
        if msg.starts_with("DEPRECATED: ") || msg.starts_with("WARNING: ") {
            self.warnings.borrow_mut().push(msg);
            return;
        }
        let m = self.message("WARNING", loc, &msg);
        self.warnings.borrow_mut().push(m);
    }

    fn err<T>(&self, loc: Loc, msg: impl Into<String>) -> R<T> {
        Err(Error { loc, message: msg.into() })
    }

    /// The builtin context: OpenSCAD's builtin variables, as an export run sets them.
    fn root(&self) -> Env {
        let f = Frame { root: true, ..Frame::default() };
        let zero = Value::vec(vec![Value::Num(0.0); 3]);
        for (k, v) in [
            ("$fn", Value::Num(0.0)),
            ("$fs", Value::Num(2.0)),
            ("$fa", Value::Num(12.0)),
            ("$t", Value::Num(0.0)),
            // As OpenSCAD's .csg export sets them (a preview format, the default camera).
            ("$preview", Value::Bool(true)),
            ("$vpt", zero),
            ("$vpr", Value::vec(vec![Value::Num(55.0), Value::Num(0.0), Value::Num(25.0)])),
            ("$vpd", Value::Num(140.0)),
            ("$vpf", Value::Num(22.5)),
            ("PI", Value::Num(std::f64::consts::PI)),
        ] {
            f.set(&Rc::from(k), v);
        }
        Rc::new(f)
    }

    /// Evaluates a parsed file: the nodes its top level makes, as OpenSCAD's .csg export
    /// lists them (a node marked `!` alone, where there is one). An error stops evaluation
    /// where it happens, as in OpenSCAD: the nodes made before the statement it is in are
    /// kept, and the error is in `errors`.
    pub fn run(&self, file: Rc<ast::File>) -> Vec<Node> {
        let root = self.root();
        let _r = self.push(&root);
        let env = Rc::new(Frame { parent: Some(root), uses: file.uses.clone(), scope: Some(ScopeRef::File(file.clone())), ..Frame::default() });
        let _f = self.push(&env);
        let mut nodes = Vec::new();
        let r: R<()> = (|| {
            self.init(&env)?;
            for c in &file.scope.calls {
                if let Some(n) = self.instantiate(c, &env)? {
                    nodes.push(n);
                }
            }
            Ok(())
        })();
        if let Err(e) = r {
            self.errors.borrow_mut().push(self.message("ERROR", e.loc, &e.message));
        }
        if let Some(r) = find_root(&nodes) {
            let mut r = r.clone();
            r.modifiers.retain(|&m| m != '!');
            return vec![r];
        }
        nodes
    }

    /// A message as OpenSCAD writes it: "KIND: text in file name, line n".
    fn message(&self, kind: &str, loc: Loc, msg: &str) -> String {
        let file = self.files.borrow().get(loc.file as usize).and_then(|p| p.file_name()).map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        if loc.line > 0 {
            format!("{kind}: {msg} in file {file}, line {}", loc.line)
        } else {
            format!("{kind}: {msg}")
        }
    }

    /// Evaluates a scope context's assignments in order (ScopeContext::init).
    fn init(&self, env: &Env) -> R<()> {
        let Some(scope) = &env.scope else { return Ok(()) };
        for a in &scope.scope().assignments {
            let v = match &a.expr {
                Some(e) => self.eval(e, env)?,
                None => Value::Undef,
            };
            env.set(&a.name, v);
        }
        Ok(())
    }

    // --- Lookups

    fn special(&self, name: &str) -> Option<Value> {
        self.stack.borrow().iter().rev().find_map(|f| f.local(name))
    }

    fn lookup_var(&self, name: &str, env: &Env, loc: Loc) -> Value {
        if name.starts_with('$') {
            if let Some(v) = self.special(name) {
                return v;
            }
        } else {
            let mut f = Some(env);
            while let Some(fr) = f {
                if let Some(v) = fr.local(name) {
                    return v;
                }
                f = fr.parent.as_ref();
            }
        }
        self.warn(loc, format!("Ignoring unknown variable \"{name}\""));
        Value::Undef
    }

    /// A used file, parsed once.
    fn used_file(&self, path: &str) -> Option<Rc<ast::File>> {
        if let Some(f) = self.used.borrow().get(path) {
            return f.clone();
        }
        let p = Path::new(path);
        let parsed = self.loader.read(p).ok().and_then(|src| {
            let mut w = Vec::new();
            let f = crate::parse_into(&src, p, &self.loader, &mut self.files.borrow_mut(), &mut w).ok();
            for m in w {
                self.warn(Loc::default(), m);
            }
            f
        });
        let parsed = parsed.map(Rc::new);
        self.used.borrow_mut().insert(path.to_string(), parsed.clone());
        parsed
    }

    /// The context of a used file, made anew each time it is consulted, as OpenSCAD does
    /// (its assignments are evaluated with it).
    fn file_context(&self, file: Rc<ast::File>) -> R<Env> {
        let root = self.stack.borrow()[0].clone();
        let env = Rc::new(Frame { parent: Some(root), uses: file.uses.clone(), scope: Some(ScopeRef::File(file)), ..Frame::default() });
        let _p = self.push(&env);
        self.init(&env)?;
        Ok(env)
    }

    fn find_function(&self, name: &str, env: &Env, loc: Loc) -> R<Option<Callable>> {
        let in_scope = |fr: &Env| -> Option<Callable> {
            if let Some(s) = &fr.scope {
                if let Some(d) = s.scope().functions.iter().rev().find(|d| &*d.name == name) {
                    return Some(Callable::User(d.clone(), fr.clone()));
                }
            }
            None
        };
        let as_value = |fr: &Env| match fr.local(name) {
            Some(Value::Function(c)) => Some(Callable::User(c.def.clone(), c.env.clone())),
            _ => None,
        };
        if name.starts_with('$') {
            let stack = self.stack.borrow().clone();
            for fr in stack.iter().rev() {
                if let Some(c) = in_scope(fr).or_else(|| as_value(fr)) {
                    return Ok(Some(c));
                }
            }
        } else {
            let mut f = Some(env.clone());
            while let Some(fr) = f {
                if let Some(c) = in_scope(&fr) {
                    return Ok(Some(c));
                }
                if fr.root && self.natives.is_function(name) {
                    return Ok(Some(Callable::Builtin(Rc::from(name))));
                }
                if let Some(c) = as_value(&fr) {
                    return Ok(Some(c));
                }
                for u in &fr.uses {
                    if let Some(file) = self.used_file(u) {
                        if let Some(d) = file.scope.functions.iter().rev().find(|d| &*d.name == name) {
                            let d = d.clone();
                            let ctx = self.file_context(file)?;
                            return Ok(Some(Callable::User(d, ctx)));
                        }
                    }
                }
                f = fr.parent.clone();
            }
        }
        self.warn(loc, format!("Ignoring unknown function '{name}'"));
        Ok(None)
    }

    fn find_module(&self, name: &str, env: &Env, loc: Loc) -> R<Option<Module>> {
        let in_scope = |fr: &Env| -> Option<Module> {
            let s = fr.scope.as_ref()?;
            s.scope().modules.iter().rev().find(|d| &*d.name == name).map(|d| Module::User(d.clone(), fr.clone()))
        };
        if name.starts_with('$') {
            let stack = self.stack.borrow().clone();
            if let Some(m) = stack.iter().rev().find_map(in_scope) {
                return Ok(Some(m));
            }
        } else {
            let mut f = Some(env.clone());
            while let Some(fr) = f {
                if let Some(m) = in_scope(&fr) {
                    return Ok(Some(m));
                }
                if fr.root {
                    if let Some(c) = CONTROL.iter().find(|c| **c == name) {
                        return Ok(Some(Module::Control(c)));
                    }
                    if self.natives.module_children(name).is_some() {
                        return Ok(Some(Module::Native));
                    }
                }
                for u in &fr.uses {
                    if let Some(file) = self.used_file(u) {
                        if let Some(d) = file.scope.modules.iter().rev().find(|d| &*d.name == name) {
                            let d = d.clone();
                            let ctx = self.file_context(file)?;
                            return Ok(Some(Module::User(d, ctx)));
                        }
                    }
                }
                f = fr.parent.clone();
            }
        }
        self.warn(loc, format!("Ignoring unknown module '{name}'"));
        Ok(None)
    }

    // --- Expressions

    fn args(&self, args: &[Assign], env: &Env) -> R<Args> {
        let mut out = Vec::with_capacity(args.len());
        for a in args {
            let v = match &a.expr {
                Some(e) => self.eval(e, env)?,
                None => Value::Undef,
            };
            out.push(Arg { name: if a.name.is_empty() { None } else { Some(a.name.clone()) }, value: v });
        }
        Ok(out)
    }

    pub fn eval(&self, e: &Expr, env: &Env) -> R<Value> {
        Ok(match &e.kind {
            ExprKind::Lit(l) => match l {
                Lit::Undef => Value::Undef,
                Lit::Bool(b) => Value::Bool(*b),
                Lit::Num(x) => Value::Num(*x),
                Lit::Str(s) => Value::Str(s.clone()),
            },
            ExprKind::Var(name) => self.lookup_var(name, env, e.loc),
            ExprKind::Range { begin, step, end } => {
                let (b, en) = (self.eval(begin, env)?, self.eval(end, env)?);
                let (Some(bn), Some(enn)) = (b.num(), en.num()) else {
                    self.warn(e.loc, format!("Unable to convert [{}:...:{}] to a range", b.to_echo(), en.to_echo()));
                    return Ok(Value::Undef);
                };
                let s = match step {
                    Some(s) => {
                        let sv = self.eval(s, env)?;
                        match sv.num() {
                            Some(x) => x,
                            None => {
                                self.warn(e.loc, format!("Unable to convert [...:{}:...] to a step value", sv.to_echo()));
                                return Ok(Value::Undef);
                            }
                        }
                    }
                    None => 1.0,
                };
                Value::Range(crate::value::Range { begin: bn, step: s, end: enn })
            }
            ExprKind::Vector(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    self.element(it, env, &mut out)?;
                }
                Value::vec(out)
            }
            ExprKind::Unary(op, a) => {
                let v = self.eval(a, env)?;
                match op {
                    UnOp::Not => v.not(),
                    UnOp::Negate => v.neg(),
                    UnOp::BinaryNot => v.bit_not(),
                }
            }
            ExprKind::Binary(op, a, b) => match op {
                BinOp::LogicalAnd => Value::Bool(self.eval(a, env)?.to_bool() && self.eval(b, env)?.to_bool()),
                BinOp::LogicalOr => Value::Bool(self.eval(a, env)?.to_bool() || self.eval(b, env)?.to_bool()),
                _ => {
                    let (x, y) = (self.eval(a, env)?, self.eval(b, env)?);
                    match op {
                        BinOp::Exponent => x.pow(&y),
                        BinOp::Multiply => x.mul(&y),
                        BinOp::Divide => x.div(&y),
                        BinOp::Modulo => x.rem(&y),
                        BinOp::Plus => x.add(&y),
                        BinOp::Minus => x.sub(&y),
                        BinOp::Less => x.lt(&y),
                        BinOp::LessEqual => x.le(&y),
                        BinOp::Greater => x.gt(&y),
                        BinOp::GreaterEqual => x.ge(&y),
                        BinOp::Equal => x.eq(&y),
                        BinOp::NotEqual => x.ne(&y),
                        BinOp::BinaryOr => x.bit_or(&y),
                        BinOp::BinaryAnd => x.bit_and(&y),
                        BinOp::ShiftLeft => x.shl(&y),
                        BinOp::ShiftRight => x.shr(&y),
                        BinOp::LogicalAnd | BinOp::LogicalOr => unreachable!(),
                    }
                }
            },
            ExprKind::Ternary(c, a, b) => {
                if self.eval(c, env)?.to_bool() {
                    self.eval(a, env)?
                } else {
                    self.eval(b, env)?
                }
            }
            ExprKind::Index(a, i) => {
                let (a, i) = (self.eval(a, env)?, self.eval(i, env)?);
                a.index(&i)
            }
            ExprKind::Member(a, m) => {
                let v = self.eval(a, env)?;
                match &v {
                    Value::Vector(_) => match &**m {
                        "x" => v.index(&Value::Num(0.0)),
                        "y" => v.index(&Value::Num(1.0)),
                        "z" => v.index(&Value::Num(2.0)),
                        _ => Value::Undef,
                    },
                    Value::Range(r) => match &**m {
                        "begin" => Value::Num(r.begin),
                        "step" => Value::Num(r.step),
                        "end" => Value::Num(r.end),
                        _ => Value::Undef,
                    },
                    Value::Object(o) => o.borrow().get(m).cloned().unwrap_or(Value::Undef),
                    _ => Value::Undef,
                }
            }
            ExprKind::Call(..) => self.call(e, env)?,
            ExprKind::Function(def) => Value::Function(Rc::new(Closure { def: def.clone(), env: env.clone() })),
            ExprKind::Let(args, body) => {
                let ctx = Rc::new(Frame::child(env));
                let _p = self.push(&ctx);
                self.assign_in_order(args, &ctx, e.loc)?;
                self.eval(body, &ctx)?
            }
            ExprKind::Assert(args, body) => {
                self.assert(args, e.loc, env)?;
                match body {
                    Some(b) => self.eval(b, env)?,
                    None => Value::Undef,
                }
            }
            ExprKind::Echo(args, body) => {
                self.echo(args, env)?;
                match body {
                    Some(b) => self.eval(b, env)?,
                    None => Value::Undef,
                }
            }
            ExprKind::LcIf(..) | ExprKind::LcFor(..) | ExprKind::LcForC { .. } | ExprKind::LcEach(_) | ExprKind::LcLet(..) => {
                // Only inside a vector (the parser allows them nowhere else).
                let mut out = Vec::new();
                self.element(e, env, &mut out)?;
                Value::vec(out)
            }
        })
    }

    /// Let::doSequentialAssignment: each assignment sees the ones before it; a name given
    /// twice keeps its first value.
    fn assign_in_order(&self, args: &[Assign], ctx: &Env, loc: Loc) -> R<()> {
        let mut seen: Vec<Rc<str>> = Vec::new();
        for a in args {
            let v = match &a.expr {
                Some(e) => self.eval(e, ctx)?,
                None => Value::Undef,
            };
            if a.name.is_empty() {
                self.warn(loc, format!("Assignment without variable name {}", v.to_echo()));
            } else if seen.contains(&a.name) {
                self.warn(loc, format!("Ignoring duplicate variable assignment \"{}\" = {}", a.name, v.to_echo()));
            } else {
                ctx.set(&a.name, v);
                seen.push(a.name.clone());
            }
        }
        Ok(())
    }

    fn echo(&self, args: &[Assign], env: &Env) -> R<()> {
        let args = self.args(args, env)?;
        if args.iter().any(|a| nesting(&a.value) > MAX_ECHO_NESTING) {
            return self.err(Loc::default(), "Stack exhausted while trying to convert a vector to EchoString");
        }
        self.echoes.borrow_mut().push(format!("ECHO: {}", args_text(&args)));
        Ok(())
    }

    /// Assert::performAssert.
    fn assert(&self, args: &[Assign], loc: Loc, env: &Env) -> R<()> {
        let a = self.args(args, env)?;
        let mut w = Vec::new();
        let bound = bind(a, &["condition"], &["message"], true, &mut w);
        let get = |n: &str| bound.iter().find(|(k, _)| &**k == n).map(|(_, v)| v.clone());
        if !get("condition").unwrap_or(Value::Undef).to_bool() {
            let cond = args.iter().find(|a| a.name.is_empty() || &*a.name == "condition").and_then(|a| a.expr.as_ref()).map(|e| format!(" '{}'", crate::print::expr(e))).unwrap_or_default();
            let msg = get("message").map(|m| format!(": {}", m.to_echo())).unwrap_or_default();
            return self.err(loc, format!("Assertion{cond} failed{msg}"));
        }
        Ok(())
    }

    /// One vector element into `out`: list comprehension elements splice their values in.
    fn element(&self, e: &Expr, env: &Env, out: &mut Vec<Value>) -> R<()> {
        match &e.kind {
            ExprKind::LcFor(args, body) => self.for_each(args, 0, env, e.loc, &mut |ctx| self.element(body, ctx, out)),
            ExprKind::LcForC { init, cond, update, body } => {
                let first = Rc::new(Frame::child(env));
                let _p1 = self.push(&first);
                self.assign_in_order(init, &first, e.loc)?;
                let mut cur = Rc::new(Frame::child(&first));
                let slot = {
                    let mut s = self.stack.borrow_mut();
                    s.push(cur.clone());
                    s.len() - 1
                };
                let _p2 = Popper { stack: &self.stack, len: slot };
                let mut n = 0u32;
                while self.eval(cond, &cur)?.to_bool() {
                    self.element(body, &cur, out)?;
                    n += 1;
                    if n > 1_000_000 {
                        return self.err(e.loc, "For loop counter exceeded limit");
                    }
                    // The next iteration's variables, assigned in this one's context; the
                    // next context is then parented to the first (Expression.cc, LcForC).
                    let next = Rc::new(Frame::child(&cur));
                    {
                        let _p3 = self.push(&next);
                        self.assign_in_order(update, &next, e.loc)?;
                    }
                    cur = Rc::new(Frame { parent: Some(first.clone()), vars: RefCell::new(next.vars.borrow().clone()), specials: RefCell::new(next.specials.borrow().clone()), ..Frame::default() });
                    self.stack.borrow_mut()[slot] = cur.clone();
                }
                Ok(())
            }
            ExprKind::LcIf(c, a, b) => {
                if self.eval(c, env)?.to_bool() {
                    self.element(a, env, out)
                } else if let Some(b) = b {
                    self.element(b, env, out)
                } else {
                    Ok(())
                }
            }
            ExprKind::LcLet(args, body) => {
                let ctx = Rc::new(Frame::child(env));
                let _p = self.push(&ctx);
                self.assign_in_order(args, &ctx, e.loc)?;
                self.element(body, &ctx, out)
            }
            ExprKind::LcEach(body) => {
                let mut items = Vec::new();
                self.element(body, env, &mut items)?;
                for v in items {
                    self.each(v, e.loc, out);
                }
                Ok(())
            }
            _ => {
                out.push(self.eval(e, env)?);
                Ok(())
            }
        }
    }

    /// LcEach::evalRecur on one value.
    fn each(&self, v: Value, loc: Loc, out: &mut Vec<Value>) {
        match v {
            Value::Range(r) => {
                let n = r.len();
                if n >= 1_000_000 {
                    self.warn(loc, format!("Bad range parameter in for statement: too many elements ({n})"));
                } else {
                    out.extend(r.values().map(Value::Num));
                }
            }
            Value::Vector(items) => out.extend(items.iter().cloned()),
            Value::Str(s) => out.extend(s.chars().map(|c| Value::Str(Rc::from(c.to_string())))),
            Value::Undef => {}
            v => out.push(v),
        }
    }

    /// doForEach: nested iteration over each assignment's values, a context per value.
    fn for_each(&self, args: &[Assign], i: usize, env: &Env, loc: Loc, op: &mut dyn FnMut(&Env) -> R<()>) -> R<()> {
        if i >= args.len() {
            return op(env);
        }
        let name = &args[i].name;
        let values = match &args[i].expr {
            Some(e) => self.eval(e, env)?,
            None => Value::Undef,
        };
        let mut run = |v: Value| -> R<()> {
            let ctx = Rc::new(Frame::child(env));
            ctx.set(name, v);
            let _p = self.push(&ctx);
            self.for_each(args, i + 1, &ctx, loc, op)
        };
        match values {
            Value::Range(r) => {
                let n = r.len();
                if n >= 1_000_000 {
                    self.warn(loc, format!("Bad range parameter in for statement: too many elements ({n})"));
                } else {
                    for x in r.values() {
                        run(Value::Num(x))?;
                    }
                }
            }
            Value::Vector(items) => {
                for v in items.iter() {
                    run(v.clone())?;
                }
            }
            Value::Object(o) => {
                let keys: Vec<Rc<str>> = o.borrow().keys.clone();
                for k in keys {
                    run(Value::Str(k))?;
                }
            }
            Value::Str(s) => {
                for c in s.chars() {
                    run(Value::Str(Rc::from(c.to_string())))?;
                }
            }
            Value::Undef => {}
            v => run(v)?,
        }
        Ok(())
    }

    /// A function call, with OpenSCAD's tail-call reuse (FunctionCall::evaluate and
    /// simplify_function_body): through ?:, assert, echo and let, a call in tail position
    /// replaces the current one rather than nesting in it.
    fn call(&self, e: &Expr, env: &Env) -> R<Value> {
        let depth = self.depth.get();
        if depth >= MAX_DEPTH {
            return self.err(e.loc, format!("Recursion detected calling function '{}'", call_name(e)));
        }
        self.depth.set(depth + 1);
        let r = self.call_inner(e, env);
        self.depth.set(depth);
        r
    }

    fn call_inner(&self, first: &Expr, env: &Env) -> R<Value> {
        let mut ctx = Rc::new(Frame::child(env));
        let slot = {
            let mut s = self.stack.borrow_mut();
            s.push(ctx.clone());
            s.len() - 1
        };
        let _p = Popper { stack: &self.stack, len: slot };
        let replace = |ctx: &Env| self.stack.borrow_mut()[slot] = ctx.clone();
        // The expression in hand: the call, then function bodies and their tails. `held`
        // keeps the one in hand alive (it lives in the syntax tree, which outlives the
        // evaluation anyway).
        let mut held: Rc<Expr>;
        let mut expr: &Expr = first;
        let mut steps = 0u32;
        loop {
            match &expr.kind {
                ExprKind::Ternary(c, a, b) => {
                    held = if self.eval(c, &ctx)?.to_bool() { a.clone() } else { b.clone() };
                }
                ExprKind::Assert(args, body) => {
                    self.assert(args, expr.loc, &ctx)?;
                    match body {
                        Some(b) => held = b.clone(),
                        None => return Ok(Value::Undef),
                    }
                }
                ExprKind::Echo(args, body) => {
                    self.echo(args, &ctx)?;
                    match body {
                        Some(b) => held = b.clone(),
                        None => return Ok(Value::Undef),
                    }
                }
                ExprKind::Let(args, body) => {
                    let next = Rc::new(Frame::child(&ctx));
                    ctx.copy_specials(&next);
                    ctx = next;
                    replace(&ctx);
                    self.assign_in_order(args, &ctx, expr.loc)?;
                    held = body.clone();
                }
                ExprKind::Call(callee, args) => {
                    let f = match &callee.kind {
                        ExprKind::Var(name) => self.find_function(name, &ctx, expr.loc)?,
                        _ => match self.eval(callee, &ctx)? {
                            Value::Function(c) => Some(Callable::User(c.def.clone(), c.env.clone())),
                            v => {
                                self.warn(expr.loc, format!("Can't call function on {}", v.type_name()));
                                None
                            }
                        },
                    };
                    let (def, defining) = match f {
                        None => return Ok(Value::Undef),
                        Some(Callable::Builtin(name)) => {
                            // is_undef of a bare name looks it up without the unknown-variable
                            // warning (builtin_is_undef).
                            if &*name == "is_undef" && args.len() == 1 {
                                if let Some(ExprKind::Var(v)) = args[0].expr.as_ref().map(|e| &e.kind) {
                                    let found = if v.starts_with('$') { self.special(v) } else { lookup_quiet(v, &ctx) };
                                    return Ok(Value::Bool(found.is_none_or(|x| x.is_undef())));
                                }
                            }
                            let a = self.args(args, &ctx)?;
                            let mut w = Vec::new();
                            let mods = self.module_names.borrow().clone();
                            let specials = |n: &str| self.special(n);
                            let file = self.files.borrow().get(expr.loc.file as usize).cloned().unwrap_or_default();
                            let v = self.natives.call_function(&name, a, &specials, &mut w, &mods, &file);
                            for m in w {
                                self.warn(expr.loc, m);
                            }
                            if &*name == "object" {
                                methods(&v);
                            }
                            return Ok(v);
                        }
                        Some(Callable::User(def, defining)) => (def, defining),
                    };
                    let body = Rc::new(Frame::child(&defining));
                    ctx.copy_specials(&body);
                    let a = self.args(args, &ctx)?;
                    self.bind_params(a, &def.params, &defining, &body, expr.loc)?;
                    ctx = body;
                    replace(&ctx);
                    held = def.body.clone();
                    steps += 1;
                    if steps > 1_000_000 {
                        return self.err(expr.loc, format!("Recursion detected calling function '{}'", def.name));
                    }
                }
                _ => return self.eval(expr, &ctx),
            }
            expr = reborrow(&held);
        }
    }

    /// Parameters::parse for user functions and modules: arguments bound by name and
    /// position; parameters not given take their default, evaluated where the function or
    /// module was defined, else undef. All set into `into`.
    fn bind_params(&self, args: Args, params: &[Assign], defining: &Env, into: &Frame, loc: Loc) -> R<()> {
        let names: Vec<&str> = params.iter().map(|p| &*p.name).collect();
        let mut w = Vec::new();
        let bound = bind(args, &names, &[], true, &mut w);
        for m in w {
            self.warn(loc, m);
        }
        for (k, v) in &bound {
            into.set(k, v.clone());
        }
        for p in params {
            // A method's `this` is the object it belongs to (Parameters::parse).
            if &*p.name == "this" {
                if let Some(o) = defining.local(THIS) {
                    into.set(&p.name, o);
                    continue;
                }
            }
            if !bound.iter().any(|(k, _)| *k == p.name) {
                let v = match &p.expr {
                    Some(e) => self.eval(e, defining)?,
                    None => Value::Undef,
                };
                into.set(&p.name, v);
            }
        }
        Ok(())
    }

    // --- Module instantiation

    /// The nodes a block makes: its assignments evaluated in a new context made in `env`,
    /// then its calls (those at `indices`, or all) instantiated there.
    fn block(&self, scope: ScopeRef, env: &Env, indices: Option<&[usize]>) -> R<Vec<Node>> {
        let ctx = Rc::new(Frame { parent: Some(env.clone()), scope: Some(scope.clone()), ..Frame::default() });
        let _p = self.push(&ctx);
        self.init(&ctx)?;
        let calls = &scope.scope().calls;
        let mut out = Vec::new();
        let all: Vec<usize>;
        let ix = match indices {
            Some(ix) => ix,
            None => {
                all = (0..calls.len()).collect();
                &all
            }
        };
        for &i in ix {
            if let Some(n) = self.instantiate(&calls[i], &ctx)? {
                out.push(n);
            }
        }
        Ok(out)
    }

    fn instantiate(&self, call: &Rc<ast::Call>, env: &Env) -> R<Option<Node>> {
        let line = call.loc.line as usize;
        let node = match &call.kind {
            CallKind::If { cond, otherwise, .. } => {
                if self.eval(cond, env)?.to_bool() {
                    Some(group(self.block(ScopeRef::Then(call.clone()), env, None)?, line))
                } else if otherwise.is_some() {
                    Some(group(self.block(ScopeRef::Else(call.clone()), env, None)?, line))
                } else {
                    None
                }
            }
            CallKind::Module { name, args, children } => match self.find_module(name, env, call.loc)? {
                None => None,
                Some(Module::User(def, defining)) => self.user_module(call, &def, &defining, args, children, env)?,
                Some(Module::Control(c)) => self.control(c, call, args, env)?,
                Some(Module::Native) => {
                    let a = self.args(args, env)?;
                    let takes = self.natives.module_children(name).unwrap_or(false);
                    // The arguments' special variables apply to the children too.
                    let frame = Rc::new(Frame::default());
                    for x in &a {
                        if let Some(n) = &x.name {
                            if n.starts_with('$') {
                                frame.set(n, x.value.clone());
                            }
                        }
                    }
                    let _p = self.push(&frame);
                    let kids = if takes { self.block(ScopeRef::Children(call.clone()), env, None)? } else { Vec::new() };
                    let has = !children.calls.is_empty();
                    let specials = |n: &str| self.special(n);
                    let mut w = Vec::new();
                    let file = self.files.borrow().get(call.loc.file as usize).cloned().unwrap_or_default();
                    let node = self.natives.instantiate(name, a, &specials, kids, has, line, &file, &mut w);
                    for m in w {
                        self.warn(call.loc, m);
                    }
                    node
                }
            },
        };
        Ok(node.map(|mut n| {
            let m = call.modifiers;
            if m.background {
                n.modifiers.push('%');
            }
            if m.highlight {
                n.modifiers.push('#');
            }
            if m.root {
                n.modifiers.push('!');
            }
            n
        }))
    }

    fn user_module(&self, call: &Rc<ast::Call>, def: &Rc<ModuleDef>, defining: &Env, args: &[Assign], children: &Scope, env: &Env) -> R<Option<Node>> {
        let depth = self.depth.get();
        if depth >= MAX_DEPTH {
            return self.err(call.loc, format!("Recursion detected calling module '{}'", def.name));
        }
        let a = self.args(args, env)?;
        self.depth.set(depth + 1);
        self.module_names.borrow_mut().push(def.name.clone());
        let r = (|| {
            let ctx = Rc::new(Frame {
                parent: Some(defining.clone()),
                scope: Some(ScopeRef::Module(def.clone())),
                children: Some(ChildScope { scope: ScopeRef::Children(call.clone()), env: env.clone() }),
                ..Frame::default()
            });
            ctx.set(&Rc::from("$children"), Value::Num(children.calls.len() as f64));
            ctx.set(&Rc::from("$parent_modules"), Value::Num(self.module_names.borrow().len() as f64));
            self.bind_params(a, &def.params, defining, &ctx, call.loc)?;
            let _p = self.push(&ctx);
            self.init(&ctx)?;
            let mut out = Vec::new();
            for c in &def.body.calls {
                if let Some(n) = self.instantiate(c, &ctx)? {
                    out.push(n);
                }
            }
            Ok(Some(group(out, call.loc.line as usize)))
        })();
        self.module_names.borrow_mut().pop();
        self.depth.set(depth);
        r
    }

    /// The control modules (control.cc).
    fn control(&self, which: &str, call: &Rc<ast::Call>, args: &[Assign], env: &Env) -> R<Option<Node>> {
        let line = call.loc.line as usize;
        let kids = ScopeRef::Children(call.clone());
        match which {
            "children" => {
                let a = self.args(args, env)?;
                let mut w = Vec::new();
                let bound = bind(a, &[], &["index"], true, &mut w);
                for m in w {
                    self.warn(call.loc, m);
                }
                // The innermost user module's children, found lexically.
                let mut f = Some(env.clone());
                let mut found = None;
                while let Some(fr) = f {
                    if let Some(c) = &fr.children {
                        found = Some(c.clone());
                        break;
                    }
                    f = fr.parent.clone();
                }
                let Some(ch) = found else { return Ok(None) };
                let n = ch.scope.scope().calls.len();
                let check = |i: f64| -> Option<usize> {
                    let i = i as i64;
                    if i < 0 || i >= n as i64 {
                        self.warn(call.loc, format!("Children index ({i}) out of bounds ({n} children)"));
                        None
                    } else {
                        Some(i as usize)
                    }
                };
                let index = bound.iter().find(|(k, _)| &**k == "index").map(|(_, v)| v.clone());
                let indices: Vec<usize> = match index {
                    None => return Ok(Some(group(self.block(ch.scope, &ch.env, None)?, line))),
                    Some(Value::Num(x)) => match check(x) {
                        Some(i) => vec![i],
                        None => return Ok(None),
                    },
                    Some(Value::Vector(v)) => v
                        .iter()
                        .filter_map(|x| match x {
                            Value::Num(x) => check(*x),
                            other => {
                                self.warn(call.loc, format!("Bad parameter type ({}) for children, only accept: empty, number, vector, range.", other.to_str()));
                                None
                            }
                        })
                        .collect(),
                    Some(Value::Range(r)) => {
                        if r.len() >= crate::value::MAX_RANGE_STEPS {
                            self.warn(call.loc, format!("Bad range parameter for children: too many elements ({})", r.len()));
                            return Ok(None);
                        }
                        r.values().filter_map(check).collect()
                    }
                    Some(other) => {
                        self.warn(call.loc, format!("Bad parameter type ({}) for children, only accept: empty, number, vector, range", other.to_echo()));
                        return Ok(None);
                    }
                };
                Ok(Some(group(self.block(ch.scope, &ch.env, Some(&indices))?, line)))
            }
            "echo" => {
                self.echo(args, env)?;
                let k = self.block(kids, env, None)?;
                Ok((!k.is_empty()).then(|| group(k, line)))
            }
            "assert" => {
                self.assert(args, call.loc, env)?;
                let k = self.block(kids, env, None)?;
                Ok((!k.is_empty()).then(|| group(k, line)))
            }
            "let" => {
                let ctx = Rc::new(Frame::child(env));
                let _p = self.push(&ctx);
                self.assign_in_order(args, &ctx, call.loc)?;
                Ok(Some(group(self.block(kids, &ctx, None)?, line)))
            }
            "for" | "intersection_for" => {
                let mut out = Vec::new();
                if !args.is_empty() {
                    self.for_each(args, 0, env, call.loc, &mut |ctx| {
                        out.extend(self.block(kids.clone(), ctx, None)?);
                        Ok(())
                    })?;
                }
                let mut n = group(out, line);
                if which == "intersection_for" {
                    n.name = "intersection".into();
                }
                Ok(Some(n))
            }
            _ => unreachable!("not a control module: {which}"),
        }
    }
}

/// An ordinary variable through the lexical chain, without a warning where it is unknown.
fn lookup_quiet(name: &str, env: &Env) -> Option<Value> {
    let mut f = Some(env);
    while let Some(fr) = f {
        if let Some(v) = fr.local(name) {
            return Some(v);
        }
        f = fr.parent.as_ref();
    }
    None
}

/// Where a method's context holds its object (Parameters::THIS_CONTEXT; not a name a
/// program can write).
const THIS: &str = "#THIS";

/// builtin_object's second half: each function value of a new object that takes a `this`
/// parameter becomes a method, made in a context that holds the object (a method's own
/// such context is skipped, so a method copied into another object binds to the new one).
fn methods(v: &Value) {
    let Value::Object(o) = v else { return };
    let mut made = Vec::new();
    for val in o.borrow_mut().values.iter_mut() {
        let Value::Function(c) = val else { continue };
        if !c.def.params.iter().any(|p| &*p.name == "this") {
            continue;
        }
        let mut parent = c.env.clone();
        if parent.local(THIS).is_some() {
            if let Some(p) = parent.parent.clone() {
                parent = p;
            }
        }
        let ctx = Rc::new(Frame::child(&parent));
        made.push(ctx.clone());
        *val = Value::Function(Rc::new(Closure { def: c.def.clone(), env: ctx }));
    }
    for ctx in made {
        ctx.set(&Rc::from(THIS), v.clone());
    }
}

/// The node marked `!` first in depth-first order, if any.
fn find_root(nodes: &[Node]) -> Option<&Node> {
    for n in nodes {
        if n.modifiers.contains(&'!') {
            return Some(n);
        }
        if let Some(r) = find_root(&n.children) {
            return Some(r);
        }
    }
    None
}

/// Arguments as echo writes them: `name = value`, values as echo strings.
pub fn args_text(args: &[Arg]) -> String {
    args.iter()
        .map(|a| match &a.name {
            Some(n) => format!("{n} = {}", a.value.to_echo()),
            None => a.value.to_echo(),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn call_name(e: &Expr) -> String {
    match &e.kind {
        ExprKind::Call(c, _) => match &c.kind {
            ExprKind::Var(n) => n.to_string(),
            _ => format!("({})", crate::print::expr(c)),
        },
        _ => String::new(),
    }
}

/// The expression `held` owns, borrowed past `held`'s next reassignment. The tail-call loop
/// replaces `held` only after its last use of the borrowed expression, and every expression
/// lives in a syntax tree that outlives the evaluation (the file evaluated, and the used
/// files, which the evaluator keeps), so the borrow stays valid.
fn reborrow<'a>(held: &Rc<Expr>) -> &'a Expr {
    // SAFETY: see above; the pointee is owned by a syntax tree alive for the whole run.
    unsafe { &*Rc::as_ptr(held) }
}
