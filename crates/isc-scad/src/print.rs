//! Source text of expressions as OpenSCAD prints them (Expression::print in
//! src/core/Expression.cc): for function values in echo and for assertion messages.
//!
//! Portions translated from OpenSCAD (www.openscad.org),
//! Copyright (C) 2009-2011 Clifford Wolf <clifford@clifford.at> and
//!                         Marius Kintel <marius@kintel.net>.
//! Those portions are free software; you can redistribute them and/or modify them under the
//! terms of the GNU General Public License as published by the Free Software Foundation;
//! either version 2 of the License, or (at your option) any later version. ImpliSCAD as a
//! whole is distributed under the GNU Affero General Public License, version 3.

use crate::ast::{Assign, BinOp, Expr, ExprKind, FunctionDef, Lit, UnOp};
use crate::value::{num_to_string, quoted};

/// A function literal: `function(a, b = 1) body`.
pub fn function(def: &FunctionDef) -> String {
    format!("function({}) {}", params(&def.params), expr(&def.body))
}

fn params(ps: &[Assign]) -> String {
    ps.iter()
        .map(|p| match &p.expr {
            Some(e) => format!("{} = {}", p.name, expr(e)),
            None => p.name.to_string(),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Arguments: `a, name = b`.
fn args(a: &[Assign]) -> String {
    a.iter()
        .map(|p| {
            let e = p.expr.as_deref().map(expr).unwrap_or_default();
            if p.name.is_empty() {
                e
            } else {
                format!("{} = {e}", p.name)
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn binop(op: BinOp) -> &'static str {
    match op {
        BinOp::LogicalAnd => "&&",
        BinOp::LogicalOr => "||",
        BinOp::Exponent => "^",
        BinOp::Multiply => "*",
        BinOp::Divide => "/",
        BinOp::Modulo => "%",
        BinOp::Plus => "+",
        BinOp::Minus => "-",
        BinOp::Less => "<",
        BinOp::LessEqual => "<=",
        BinOp::Greater => ">",
        BinOp::GreaterEqual => ">=",
        BinOp::Equal => "==",
        BinOp::NotEqual => "!=",
        BinOp::BinaryOr => "|",
        BinOp::BinaryAnd => "&",
        BinOp::ShiftLeft => "<<",
        BinOp::ShiftRight => ">>",
    }
}

pub fn expr(e: &Expr) -> String {
    match &e.kind {
        ExprKind::Lit(l) => match l {
            Lit::Undef => "undef".into(),
            Lit::Bool(b) => b.to_string(),
            Lit::Num(x) => num_to_string(*x),
            Lit::Str(s) => quoted(s),
        },
        ExprKind::Var(n) => n.to_string(),
        ExprKind::Range { begin, step, end } => match step {
            Some(s) => format!("[{} : {} : {}]", expr(begin), expr(s), expr(end)),
            None => format!("[{} : {}]", expr(begin), expr(end)),
        },
        ExprKind::Vector(v) => format!("[{}]", v.iter().map(expr).collect::<Vec<_>>().join(", ")),
        ExprKind::Unary(op, a) => {
            let o = match op {
                UnOp::Not => "!",
                UnOp::Negate => "-",
                UnOp::BinaryNot => "~",
            };
            format!("{o}{}", expr(a))
        }
        ExprKind::Binary(op, a, b) => format!("({} {} {})", expr(a), binop(*op), expr(b)),
        ExprKind::Ternary(c, a, b) => format!("({} ? {} : {})", expr(c), expr(a), expr(b)),
        ExprKind::Index(a, i) => format!("{}[{}]", expr(a), expr(i)),
        ExprKind::Member(a, m) => format!("{}.{m}", expr(a)),
        ExprKind::Call(c, a) => match &c.kind {
            ExprKind::Var(n) => format!("{n}({})", args(a)),
            _ => format!("({})({})", expr(c), args(a)),
        },
        ExprKind::Function(d) => function(d),
        ExprKind::Let(a, b) => format!("let({}) {}", args(a), expr(b)),
        ExprKind::Assert(a, b) => match b {
            Some(b) => format!("assert({}) {}", args(a), expr(b)),
            None => format!("assert({})", args(a)),
        },
        ExprKind::Echo(a, b) => match b {
            Some(b) => format!("echo({}) {}", args(a), expr(b)),
            None => format!("echo({})", args(a)),
        },
        ExprKind::LcIf(c, a, b) => match b {
            Some(b) => format!("if({}) ({}) else ({})", expr(c), expr(a), expr(b)),
            None => format!("if({}) ({})", expr(c), expr(a)),
        },
        ExprKind::LcFor(a, b) => format!("for({}) ({})", args(a), expr(b)),
        ExprKind::LcForC { init, cond, update, body } => format!("for({};{};{}) {}", args(init), expr(cond), args(update), expr(body)),
        ExprKind::LcEach(b) => format!("each ({})", expr(b)),
        ExprKind::LcLet(a, b) => format!("let({}) ({})", args(a), expr(b)),
    }
}
