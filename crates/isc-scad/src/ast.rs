//! The syntax tree of an OpenSCAD source file.
//!
//! Shaped after OpenSCAD's own (src/core/Expression.h, LocalScope.h, ModuleInstantiation.h,
//! UserModule.h, function.h), so evaluation can follow OpenSCAD's rules one for one.
//!
//! Portions translated from OpenSCAD (www.openscad.org),
//! Copyright (C) 2009-2011 Clifford Wolf <clifford@clifford.at> and
//!                         Marius Kintel <marius@kintel.net>.
//! Those portions are free software; you can redistribute them and/or modify them under the
//! terms of the GNU General Public License as published by the Free Software Foundation;
//! either version 2 of the License, or (at your option) any later version. ImpliSCAD as a
//! whole is distributed under the GNU Affero General Public License, version 3.

use std::rc::Rc;

/// Where something was written: the file (an index into the parse's file table) and the
/// 1-based line and column.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Loc {
    pub file: u32,
    pub line: u32,
    pub col: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Lit {
    Undef,
    Bool(bool),
    Num(f64),
    Str(Rc<str>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Not,
    Negate,
    BinaryNot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    LogicalAnd,
    LogicalOr,
    Exponent,
    Multiply,
    Divide,
    Modulo,
    Plus,
    Minus,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Equal,
    NotEqual,
    BinaryOr,
    BinaryAnd,
    ShiftLeft,
    ShiftRight,
}

/// A name and an expression: an argument (name empty when positional), a parameter
/// (expression None when it has no default), or an assignment.
#[derive(Clone, Debug, PartialEq)]
pub struct Assign {
    pub name: Rc<str>,
    pub expr: Option<Rc<Expr>>,
    pub loc: Loc,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub loc: Loc,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExprKind {
    Lit(Lit),
    Var(Rc<str>),
    /// [begin : end] or [begin : step : end].
    Range { begin: Rc<Expr>, step: Option<Rc<Expr>>, end: Rc<Expr> },
    /// A vector's elements, list comprehension elements among them.
    Vector(Vec<Expr>),
    Unary(UnOp, Rc<Expr>),
    Binary(BinOp, Rc<Expr>, Rc<Expr>),
    Ternary(Rc<Expr>, Rc<Expr>, Rc<Expr>),
    Index(Rc<Expr>, Rc<Expr>),
    Member(Rc<Expr>, Rc<str>),
    Call(Rc<Expr>, Vec<Assign>),
    /// function (parameters) body
    Function(Rc<FunctionDef>),
    Let(Vec<Assign>, Rc<Expr>),
    Assert(Vec<Assign>, Option<Rc<Expr>>),
    Echo(Vec<Assign>, Option<Rc<Expr>>),
    // List comprehension elements (only inside a vector).
    LcIf(Rc<Expr>, Rc<Expr>, Option<Rc<Expr>>),
    LcFor(Vec<Assign>, Rc<Expr>),
    LcForC { init: Vec<Assign>, cond: Rc<Expr>, update: Vec<Assign>, body: Rc<Expr> },
    LcEach(Rc<Expr>),
    LcLet(Vec<Assign>, Rc<Expr>),
}

#[derive(Debug, PartialEq)]
pub struct FunctionDef {
    pub name: Rc<str>,
    pub params: Vec<Assign>,
    pub body: Rc<Expr>,
    pub loc: Loc,
}

#[derive(Debug, PartialEq)]
pub struct ModuleDef {
    pub name: Rc<str>,
    pub params: Vec<Assign>,
    pub body: Scope,
    pub loc: Loc,
}

/// What a block holds (OpenSCAD's LocalScope): its assignments in order (a name assigned
/// twice keeps its first place and its last expression), the functions and modules it
/// defines, and the module calls it makes.
#[derive(Debug, Default, PartialEq)]
pub struct Scope {
    pub assignments: Vec<Assign>,
    pub functions: Vec<Rc<FunctionDef>>,
    pub modules: Vec<Rc<ModuleDef>>,
    pub calls: Vec<Rc<Call>>,
}

impl Scope {
    /// Adds an assignment the way OpenSCAD does: a name already assigned in this scope has
    /// its expression replaced where it stands.
    pub fn assign(&mut self, a: Assign) {
        if let Some(old) = self.assignments.iter_mut().find(|o| o.name == a.name) {
            old.expr = a.expr;
        } else {
            self.assignments.push(a);
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Modifiers {
    /// `!`
    pub root: bool,
    /// `#`
    pub highlight: bool,
    /// `%`
    pub background: bool,
}

/// A module call (OpenSCAD's ModuleInstantiation), or an if/else statement.
#[derive(Debug, PartialEq)]
pub struct Call {
    pub kind: CallKind,
    pub modifiers: Modifiers,
    pub loc: Loc,
}

#[derive(Debug, PartialEq)]
pub enum CallKind {
    Module { name: Rc<str>, args: Vec<Assign>, children: Scope },
    If { cond: Rc<Expr>, then: Scope, otherwise: Option<Scope> },
}

/// A parsed file: its top-level scope and the files it `use`s (as resolved paths).
#[derive(Debug, Default, PartialEq)]
pub struct File {
    pub scope: Scope,
    pub uses: Vec<String>,
}
