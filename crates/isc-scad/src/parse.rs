//! The OpenSCAD grammar, translated from OpenSCAD's src/core/parser.y into recursive
//! descent. Rule names in the comments are parser.y's.
//!
//! Portions translated from OpenSCAD (www.openscad.org),
//! Copyright (C) 2009-2011 Clifford Wolf <clifford@clifford.at> and
//!                         Marius Kintel <marius@kintel.net>.
//! Those portions are free software; you can redistribute them and/or modify them under the
//! terms of the GNU General Public License as published by the Free Software Foundation;
//! either version 2 of the License, or (at your option) any later version. ImpliSCAD as a
//! whole is distributed under the GNU Affero General Public License, version 3.

use crate::ast::*;
use crate::lex::{Tok, Token};
use crate::Error;
use std::rc::Rc;

pub fn parse(tokens: Vec<Token>) -> Result<File, Error> {
    let mut p = Parser { t: tokens, i: 0 };
    let mut file = File::default();
    // input: (TOK_USE | statement)*
    loop {
        match p.peek().clone() {
            Tok::Eof => break,
            Tok::Use(path) => {
                p.i += 1;
                file.uses.push(path);
            }
            _ => p.statement(&mut file.scope)?,
        }
    }
    Ok(file)
}

struct Parser {
    t: Vec<Token>,
    i: usize,
}

fn rc(s: &str) -> Rc<str> {
    Rc::from(s)
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.t[self.i].tok
    }

    fn peek_at(&self, k: usize) -> &Tok {
        &self.t[(self.i + k).min(self.t.len() - 1)].tok
    }

    fn loc(&self) -> Loc {
        self.t[self.i].loc
    }

    fn next(&mut self) -> Tok {
        let t = self.t[self.i].tok.clone();
        if self.i + 1 < self.t.len() {
            self.i += 1;
        }
        t
    }

    fn is(&self, c: char) -> bool {
        *self.peek() == Tok::Punct(c)
    }

    fn eat(&mut self, c: char) -> bool {
        if self.is(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn err<T>(&self, what: &str) -> Result<T, Error> {
        let found = match self.peek() {
            Tok::Eof => "end of input".to_string(),
            t => format!("{t:?}"),
        };
        Err(Error { loc: self.loc(), message: format!("Parser error: expected {what}, found {found}") })
    }

    fn expect(&mut self, c: char) -> Result<(), Error> {
        if self.eat(c) {
            Ok(())
        } else {
            self.err(&format!("'{c}'"))
        }
    }

    fn ident(&mut self) -> Result<Rc<str>, Error> {
        match self.peek().clone() {
            Tok::Ident(s) => {
                self.next();
                Ok(rc(&s))
            }
            _ => self.err("an identifier"),
        }
    }

    // statement: ';' | '{' inner_input '}' | module_instantiation | assignment
    //          | TOK_MODULE ... statement | TOK_FUNCTION ... '=' expr ';'
    fn statement(&mut self, scope: &mut Scope) -> Result<(), Error> {
        let loc = self.loc();
        match self.peek().clone() {
            Tok::Punct(';') => {
                self.next();
            }
            Tok::Punct('{') => {
                // A bare block at statement level adds to the same scope.
                self.next();
                while !self.is('}') {
                    if *self.peek() == Tok::Eof {
                        return self.err("'}'");
                    }
                    self.statement(scope)?;
                }
                self.next();
            }
            Tok::Module => {
                self.next();
                let name = self.ident()?;
                self.expect('(')?;
                let params = self.parameters()?;
                self.expect(')')?;
                let mut body = Scope::default();
                self.statement(&mut body)?;
                scope.modules.push(Rc::new(ModuleDef { name, params, body, loc }));
            }
            Tok::Function => {
                self.next();
                let name = self.ident()?;
                self.expect('(')?;
                let params = self.parameters()?;
                self.expect(')')?;
                self.expect('=')?;
                let body = Rc::new(self.expr()?);
                self.expect(';')?;
                scope.functions.push(Rc::new(FunctionDef { name, params, body, loc }));
            }
            Tok::Ident(_) if *self.peek_at(1) == Tok::Punct('=') => self.assignment(scope)?,
            _ => {
                if let Some(c) = self.module_instantiation()? {
                    scope.calls.push(Rc::new(c));
                }
            }
        }
        Ok(())
    }

    // assignment: TOK_ID '=' expr ';'
    fn assignment(&mut self, scope: &mut Scope) -> Result<(), Error> {
        let loc = self.loc();
        let name = self.ident()?;
        self.expect('=')?;
        let e = self.expr()?;
        self.expect(';')?;
        scope.assign(Assign { name, expr: Some(Rc::new(e)), loc });
        Ok(())
    }

    // module_instantiation: '!' mi | '#' mi | '%' mi | '*' mi
    //                     | single_module_instantiation child_statement | ifelse_statement
    // None where '*' disabled it.
    fn module_instantiation(&mut self) -> Result<Option<Call>, Error> {
        let loc = self.loc();
        for (c, set) in [('!', 0), ('#', 1), ('%', 2)] {
            if self.eat(c) {
                let mut inner = self.module_instantiation()?;
                if let Some(m) = inner.as_mut() {
                    match set {
                        0 => m.modifiers.root = true,
                        1 => m.modifiers.highlight = true,
                        _ => m.modifiers.background = true,
                    }
                }
                return Ok(inner);
            }
        }
        if self.eat('*') {
            self.module_instantiation()?;
            return Ok(None);
        }
        if *self.peek() == Tok::If {
            // if_statement [TOK_ELSE child_statement]
            self.next();
            self.expect('(')?;
            let cond = Rc::new(self.expr()?);
            self.expect(')')?;
            let mut then = Scope::default();
            self.child_statement(&mut then)?;
            let otherwise = if *self.peek() == Tok::Else {
                self.next();
                let mut e = Scope::default();
                self.child_statement(&mut e)?;
                Some(e)
            } else {
                None
            };
            return Ok(Some(Call { kind: CallKind::If { cond, then, otherwise }, modifiers: Modifiers::default(), loc }));
        }
        // module_id: TOK_ID | for | let | assert | echo | each
        let name: Rc<str> = match self.peek().clone() {
            Tok::Ident(s) => rc(&s),
            Tok::For => rc("for"),
            Tok::Let => rc("let"),
            Tok::Assert => rc("assert"),
            Tok::Echo => rc("echo"),
            Tok::Each => rc("each"),
            _ => return self.err("a statement"),
        };
        self.next();
        self.expect('(')?;
        let args = self.arguments()?;
        self.expect(')')?;
        let mut children = Scope::default();
        self.child_statement(&mut children)?;
        Ok(Some(Call { kind: CallKind::Module { name, args, children }, modifiers: Modifiers::default(), loc }))
    }

    // child_statement: ';' | '{' (child_statement | assignment)* '}' | module_instantiation
    fn child_statement(&mut self, scope: &mut Scope) -> Result<(), Error> {
        if self.eat(';') {
            return Ok(());
        }
        if self.eat('{') {
            while !self.is('}') {
                match self.peek() {
                    Tok::Eof => return self.err("'}'"),
                    Tok::Ident(_) if *self.peek_at(1) == Tok::Punct('=') => self.assignment(scope)?,
                    _ => self.child_statement(scope)?,
                }
            }
            self.next();
            return Ok(());
        }
        if let Some(c) = self.module_instantiation()? {
            scope.calls.push(Rc::new(c));
        }
        Ok(())
    }

    // parameters: (parameter (',' parameter)* ','?)?   parameter: TOK_ID ('=' expr)?
    fn parameters(&mut self) -> Result<Vec<Assign>, Error> {
        let mut out = Vec::new();
        while !self.is(')') {
            let loc = self.loc();
            let name = self.ident()?;
            let expr = if self.eat('=') { Some(Rc::new(self.expr()?)) } else { None };
            out.push(Assign { name, expr, loc });
            if !self.eat(',') {
                break;
            }
        }
        Ok(out)
    }

    // arguments: (argument (',' argument)* ','?)?   argument: expr | TOK_ID '=' expr
    fn arguments(&mut self) -> Result<Vec<Assign>, Error> {
        let mut out = Vec::new();
        while !self.is(')') {
            let loc = self.loc();
            let name = match self.peek().clone() {
                Tok::Ident(s) if *self.peek_at(1) == Tok::Punct('=') => {
                    self.next();
                    self.next();
                    rc(&s)
                }
                _ => rc(""),
            };
            let e = self.expr()?;
            out.push(Assign { name, expr: Some(Rc::new(e)), loc });
            if !self.eat(',') {
                break;
            }
        }
        Ok(out)
    }

    // expr: logic_or | TOK_FUNCTION '(' parameters ')' expr | logic_or '?' expr ':' expr
    //     | TOK_LET '(' arguments ')' expr | TOK_ASSERT '(' arguments ')' expr_or_empty
    //     | TOK_ECHO '(' arguments ')' expr_or_empty
    fn expr(&mut self) -> Result<Expr, Error> {
        let loc = self.loc();
        match self.peek() {
            Tok::Function => {
                self.next();
                self.expect('(')?;
                let params = self.parameters()?;
                self.expect(')')?;
                let body = Rc::new(self.expr()?);
                return Ok(Expr { kind: ExprKind::Function(Rc::new(FunctionDef { name: rc(""), params, body, loc })), loc });
            }
            Tok::Let => {
                self.next();
                self.expect('(')?;
                let args = self.arguments()?;
                self.expect(')')?;
                let body = self.expr()?;
                return Ok(Expr { kind: ExprKind::Let(args, Rc::new(body)), loc });
            }
            Tok::Assert | Tok::Echo => {
                let is_assert = *self.peek() == Tok::Assert;
                self.next();
                self.expect('(')?;
                let args = self.arguments()?;
                self.expect(')')?;
                let body = if self.starts_expr() { Some(Rc::new(self.expr()?)) } else { None };
                let kind = if is_assert { ExprKind::Assert(args, body) } else { ExprKind::Echo(args, body) };
                return Ok(Expr { kind, loc });
            }
            _ => {}
        }
        let c = self.binary(0)?;
        if self.eat('?') {
            let a = self.expr()?;
            self.expect(':')?;
            let b = self.expr()?;
            return Ok(Expr { kind: ExprKind::Ternary(Rc::new(c), Rc::new(a), Rc::new(b)), loc });
        }
        Ok(c)
    }

    /// Whether the next token can begin an expression (expr_or_empty).
    fn starts_expr(&self) -> bool {
        matches!(
            self.peek(),
            Tok::True | Tok::False | Tok::Undef | Tok::Num(_) | Tok::Str(_) | Tok::Ident(_) | Tok::Function | Tok::Let | Tok::Assert | Tok::Echo | Tok::Punct('(' | '[' | '+' | '-' | '!' | '~')
        )
    }

    /// The binary operator at the next token and its level (0: logic_or ... 8:
    /// multiplication), all left-associative.
    fn binop(&self) -> Option<(usize, BinOp)> {
        Some(match self.peek() {
            Tok::Or => (0, BinOp::LogicalOr),
            Tok::And => (1, BinOp::LogicalAnd),
            Tok::Eq => (2, BinOp::Equal),
            Tok::Ne => (2, BinOp::NotEqual),
            Tok::Punct('>') => (3, BinOp::Greater),
            Tok::Ge => (3, BinOp::GreaterEqual),
            Tok::Punct('<') => (3, BinOp::Less),
            Tok::Le => (3, BinOp::LessEqual),
            Tok::Punct('|') => (4, BinOp::BinaryOr),
            Tok::Punct('&') => (5, BinOp::BinaryAnd),
            Tok::Shl => (6, BinOp::ShiftLeft),
            Tok::Shr => (6, BinOp::ShiftRight),
            Tok::Punct('+') => (7, BinOp::Plus),
            Tok::Punct('-') => (7, BinOp::Minus),
            Tok::Punct('*') => (8, BinOp::Multiply),
            Tok::Punct('/') => (8, BinOp::Divide),
            Tok::Punct('%') => (8, BinOp::Modulo),
            _ => return None,
        })
    }

    // logic_or .. multiplication: left-associative levels above unary.
    fn binary(&mut self, level: usize) -> Result<Expr, Error> {
        if level > 8 {
            return self.unary();
        }
        let mut lhs = self.binary(level + 1)?;
        while let Some((l, op)) = self.binop() {
            if l != level {
                break;
            }
            let loc = self.loc();
            self.next();
            let rhs = self.binary(level + 1)?;
            lhs = Expr { kind: ExprKind::Binary(op, Rc::new(lhs), Rc::new(rhs)), loc };
        }
        Ok(lhs)
    }

    // unary: exponent | '+' unary | '-' unary | '!' unary | '~' unary
    fn unary(&mut self) -> Result<Expr, Error> {
        let loc = self.loc();
        if self.eat('+') {
            return self.unary();
        }
        if self.eat('-') {
            let e = self.unary()?;
            // A negated number literal is folded into the literal.
            if let ExprKind::Lit(Lit::Num(v)) = e.kind {
                return Ok(Expr { kind: ExprKind::Lit(Lit::Num(-v)), loc });
            }
            return Ok(Expr { kind: ExprKind::Unary(UnOp::Negate, Rc::new(e)), loc });
        }
        if self.eat('!') {
            let e = self.unary()?;
            return Ok(Expr { kind: ExprKind::Unary(UnOp::Not, Rc::new(e)), loc });
        }
        if self.eat('~') {
            let e = self.unary()?;
            return Ok(Expr { kind: ExprKind::Unary(UnOp::BinaryNot, Rc::new(e)), loc });
        }
        // exponent: call | call '^' unary
        let c = self.call()?;
        if self.is('^') {
            let loc = self.loc();
            self.next();
            let e = self.unary()?;
            return Ok(Expr { kind: ExprKind::Binary(BinOp::Exponent, Rc::new(c), Rc::new(e)), loc });
        }
        Ok(c)
    }

    // call: primary | call '(' arguments ')' | call '[' expr ']' | call '.' TOK_ID
    fn call(&mut self) -> Result<Expr, Error> {
        let mut e = self.primary()?;
        loop {
            let loc = self.loc();
            if self.eat('(') {
                let args = self.arguments()?;
                self.expect(')')?;
                e = Expr { kind: ExprKind::Call(Rc::new(e), args), loc };
            } else if self.eat('[') {
                let i = self.expr()?;
                self.expect(']')?;
                e = Expr { kind: ExprKind::Index(Rc::new(e), Rc::new(i)), loc };
            } else if self.eat('.') {
                let m = self.ident()?;
                e = Expr { kind: ExprKind::Member(Rc::new(e), m), loc };
            } else {
                return Ok(e);
            }
        }
    }

    fn primary(&mut self) -> Result<Expr, Error> {
        let loc = self.loc();
        let lit = |l| Ok(Expr { kind: ExprKind::Lit(l), loc });
        match self.peek().clone() {
            Tok::True => {
                self.next();
                lit(Lit::Bool(true))
            }
            Tok::False => {
                self.next();
                lit(Lit::Bool(false))
            }
            Tok::Undef => {
                self.next();
                lit(Lit::Undef)
            }
            Tok::Num(v) => {
                self.next();
                lit(Lit::Num(v))
            }
            Tok::Str(s) => {
                self.next();
                lit(Lit::Str(rc(&s)))
            }
            Tok::Ident(s) => {
                self.next();
                Ok(Expr { kind: ExprKind::Var(rc(&s)), loc })
            }
            Tok::Punct('(') => {
                self.next();
                let e = self.expr()?;
                self.expect(')')?;
                Ok(e)
            }
            Tok::Punct('[') => {
                self.next();
                if self.eat(']') {
                    return Ok(Expr { kind: ExprKind::Vector(vec![]), loc });
                }
                let first = self.vector_element()?;
                // '[' expr ':' expr (':' expr)? ']'
                if !is_lc(&first) && self.eat(':') {
                    let second = self.expr()?;
                    let (step, end) = if self.eat(':') { (Some(Rc::new(second)), self.expr()?) } else { (None, second) };
                    self.expect(']')?;
                    return Ok(Expr { kind: ExprKind::Range { begin: Rc::new(first), step, end: Rc::new(end) }, loc });
                }
                let mut v = vec![first];
                while self.eat(',') {
                    if self.is(']') {
                        break;
                    }
                    v.push(self.vector_element()?);
                }
                self.expect(']')?;
                Ok(Expr { kind: ExprKind::Vector(v), loc })
            }
            _ => self.err("an expression"),
        }
    }

    // vector_element: list_comprehension_elements_p | expr
    fn vector_element(&mut self) -> Result<Expr, Error> {
        let at = self.i;
        if matches!(self.peek(), Tok::For | Tok::Each | Tok::If | Tok::Let | Tok::Punct('(')) {
            if let Some(e) = self.lc_p()? {
                return Ok(e);
            }
            self.i = at;
        }
        self.expr()
    }

    // list_comprehension_elements_p: lc | '(' lc ')'. None (position unspecified) where the
    // tokens are not a list comprehension element (a `let` or parenthesis starting an
    // expression).
    fn lc_p(&mut self) -> Result<Option<Expr>, Error> {
        if self.is('(') {
            if !matches!(self.peek_at(1), Tok::For | Tok::Each | Tok::If | Tok::Let) {
                return Ok(None);
            }
            self.next();
            let Some(e) = self.lc()? else { return Ok(None) };
            if !self.eat(')') {
                return Ok(None);
            }
            return Ok(Some(e));
        }
        self.lc()
    }

    // list_comprehension_elements:
    //   TOK_LET '(' arguments ')' lc_p | TOK_EACH vector_element
    // | TOK_FOR '(' arguments ')' vector_element
    // | TOK_FOR '(' arguments ';' expr ';' arguments ')' vector_element
    // | TOK_IF '(' expr ')' vector_element (TOK_ELSE vector_element)?
    fn lc(&mut self) -> Result<Option<Expr>, Error> {
        let loc = self.loc();
        match self.peek() {
            Tok::Let => {
                self.next();
                if !self.eat('(') {
                    return Ok(None);
                }
                let args = self.arguments()?;
                if !self.eat(')') {
                    return Ok(None);
                }
                let at = self.i;
                match self.lc_p()? {
                    Some(body) => Ok(Some(Expr { kind: ExprKind::LcLet(args, Rc::new(body)), loc })),
                    None => {
                        self.i = at;
                        Ok(None)
                    }
                }
            }
            Tok::Each => {
                self.next();
                let body = self.vector_element()?;
                Ok(Some(Expr { kind: ExprKind::LcEach(Rc::new(body)), loc }))
            }
            Tok::For => {
                self.next();
                self.expect('(')?;
                let args = self.arguments()?;
                if self.eat(';') {
                    let cond = self.expr()?;
                    self.expect(';')?;
                    let update = self.arguments()?;
                    self.expect(')')?;
                    let body = self.vector_element()?;
                    return Ok(Some(Expr { kind: ExprKind::LcForC { init: args, cond: Rc::new(cond), update, body: Rc::new(body) }, loc }));
                }
                self.expect(')')?;
                let body = self.vector_element()?;
                Ok(Some(Expr { kind: ExprKind::LcFor(args, Rc::new(body)), loc }))
            }
            Tok::If => {
                self.next();
                self.expect('(')?;
                let c = self.expr()?;
                self.expect(')')?;
                let then = self.vector_element()?;
                let other = if *self.peek() == Tok::Else {
                    self.next();
                    Some(Rc::new(self.vector_element()?))
                } else {
                    None
                };
                Ok(Some(Expr { kind: ExprKind::LcIf(Rc::new(c), Rc::new(then), other), loc }))
            }
            _ => Ok(None),
        }
    }
}

fn is_lc(e: &Expr) -> bool {
    matches!(e.kind, ExprKind::LcIf(..) | ExprKind::LcFor(..) | ExprKind::LcForC { .. } | ExprKind::LcEach(_) | ExprKind::LcLet(..))
}
