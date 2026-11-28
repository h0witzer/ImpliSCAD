//! A reader for OpenSCAD's evaluated CSG tree.
//!
//! `openscad -o model.csg model.scad` runs the whole language (modules, loops, functions,
//! `rotate`, `mirror`, `resize`, ...) and writes what is left: a tree of primitives,
//! `multmatrix` transforms and booleans, with every argument a literal. That tree is the
//! input to ImpliSCAD v0, so the language itself is OpenSCAD's own and is never
//! reimplemented here. This crate reads the text into calls; it knows no geometry.
//!
//! The grammar read is the subset OpenSCAD writes, plus comments:
//!
//! ```text
//! statements := statement*
//! statement  := modifier* ident '(' args? ')' ( ';' | '{' statements '}' | statement )
//! args       := arg (',' arg)* ','?
//! arg        := (ident '=')? value
//! value      := number | '-' value | '+' value | 'true' | 'false' | 'undef' | 'inf' | 'nan'
//!             | string | '[' (value (',' value)* ','?)? ']'
//! modifier   := '%' | '#' | '!' | '*'
//! ```

use std::fmt;

/// A literal argument value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Num(f64),
    Bool(bool),
    Str(String),
    Vec(Vec<Value>),
    Undef,
}

impl Value {
    pub fn as_num(&self) -> Option<f64> {
        match self {
            Value::Num(x) => Some(*x),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_vec(&self) -> Option<&[Value]> {
        match self {
            Value::Vec(v) => Some(v),
            _ => None,
        }
    }

    /// A vector of numbers, or None if this is not one.
    pub fn as_nums(&self) -> Option<Vec<f64>> {
        self.as_vec()?.iter().map(Value::as_num).collect()
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Value::Num(x) => write_num(f, *x),
            Value::Bool(b) => write!(f, "{b}"),
            Value::Str(s) => write!(f, "{s:?}"),
            Value::Undef => write!(f, "undef"),
            Value::Vec(v) => {
                write!(f, "[")?;
                for (i, x) in v.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{x}")?;
                }
                write!(f, "]")
            }
        }
    }
}

/// Writes a number so that reading it back gives the same f64 (Rust's shortest
/// round-trip form), with OpenSCAD's spellings for the infinities and NaN.
pub fn write_num(f: &mut impl fmt::Write, x: f64) -> fmt::Result {
    if x.is_nan() {
        write!(f, "nan")
    } else if x.is_infinite() {
        write!(f, "{}", if x > 0.0 { "inf" } else { "-inf" })
    } else {
        write!(f, "{x:?}").map(|_| ())
    }
}

/// One argument: positional when `name` is None.
#[derive(Clone, Debug, PartialEq)]
pub struct Arg {
    pub name: Option<String>,
    pub value: Value,
}

/// A module call with its arguments and children.
#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub name: String,
    /// Modifier characters in the order written (`%`, `#`, `!`, `*`).
    pub modifiers: Vec<char>,
    pub args: Vec<Arg>,
    pub children: Vec<Call>,
    /// 1-based line of the call's name.
    pub line: usize,
}

impl Call {
    /// The argument named `name`, else the positional argument at `pos`.
    pub fn arg(&self, name: &str, pos: usize) -> Option<&Value> {
        if let Some(a) = self.args.iter().find(|a| a.name.as_deref() == Some(name)) {
            return Some(&a.value);
        }
        self.args.iter().filter(|a| a.name.is_none()).nth(pos).map(|a| &a.value)
    }

    pub fn named(&self, name: &str) -> Option<&Value> {
        self.args.iter().find(|a| a.name.as_deref() == Some(name)).map(|a| &a.value)
    }

    pub fn has(&self, m: char) -> bool {
        self.modifiers.contains(&m)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Error {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Num(f64),
    Str(String),
    Punct(char),
}

struct Lexer<'a> {
    src: &'a [u8],
    at: usize,
    line: usize,
}

impl<'a> Lexer<'a> {
    fn err(&self, message: impl Into<String>) -> Error {
        Error { line: self.line, message: message.into() }
    }

    fn skip_space(&mut self) -> Result<(), Error> {
        loop {
            match self.src.get(self.at) {
                Some(b'\n') => {
                    self.line += 1;
                    self.at += 1;
                }
                Some(c) if c.is_ascii_whitespace() => self.at += 1,
                Some(b'/') if self.src.get(self.at + 1) == Some(&b'/') => {
                    while let Some(&c) = self.src.get(self.at) {
                        if c == b'\n' {
                            break;
                        }
                        self.at += 1;
                    }
                }
                Some(b'/') if self.src.get(self.at + 1) == Some(&b'*') => {
                    let start = self.line;
                    self.at += 2;
                    loop {
                        match self.src.get(self.at) {
                            None => return Err(Error { line: start, message: "unterminated comment".into() }),
                            Some(b'*') if self.src.get(self.at + 1) == Some(&b'/') => {
                                self.at += 2;
                                break;
                            }
                            Some(b'\n') => {
                                self.line += 1;
                                self.at += 1;
                            }
                            _ => self.at += 1,
                        }
                    }
                }
                _ => return Ok(()),
            }
        }
    }

    fn next(&mut self) -> Result<Option<(Tok, usize)>, Error> {
        self.skip_space()?;
        let line = self.line;
        let Some(&c) = self.src.get(self.at) else { return Ok(None) };
        if c.is_ascii_alphabetic() || c == b'_' || c == b'$' {
            let start = self.at;
            while let Some(&c) = self.src.get(self.at) {
                if c.is_ascii_alphanumeric() || c == b'_' || c == b'$' {
                    self.at += 1;
                } else {
                    break;
                }
            }
            let s = std::str::from_utf8(&self.src[start..self.at]).unwrap().to_string();
            return Ok(Some((Tok::Ident(s), line)));
        }
        if c.is_ascii_digit() || (c == b'.' && self.src.get(self.at + 1).is_some_and(u8::is_ascii_digit)) {
            let start = self.at;
            while let Some(&c) = self.src.get(self.at) {
                let exp_sign = (c == b'-' || c == b'+') && self.at > start && matches!(self.src[self.at - 1], b'e' | b'E');
                if c.is_ascii_digit() || c == b'.' || c == b'e' || c == b'E' || exp_sign {
                    self.at += 1;
                } else {
                    break;
                }
            }
            let s = std::str::from_utf8(&self.src[start..self.at]).unwrap();
            let x: f64 = s.parse().map_err(|_| self.err(format!("bad number {s:?}")))?;
            return Ok(Some((Tok::Num(x), line)));
        }
        if c == b'"' {
            self.at += 1;
            let mut out = Vec::new();
            loop {
                match self.src.get(self.at) {
                    None => return Err(Error { line, message: "unterminated string".into() }),
                    Some(b'"') => {
                        self.at += 1;
                        break;
                    }
                    Some(b'\\') => {
                        let e = *self.src.get(self.at + 1).ok_or_else(|| self.err("unterminated string"))?;
                        out.push(match e {
                            b'n' => b'\n',
                            b't' => b'\t',
                            b'r' => b'\r',
                            other => other,
                        });
                        self.at += 2;
                    }
                    Some(&b) => {
                        if b == b'\n' {
                            self.line += 1;
                        }
                        out.push(b);
                        self.at += 1;
                    }
                }
            }
            let s = String::from_utf8(out).map_err(|_| Error { line, message: "string is not UTF-8".into() })?;
            return Ok(Some((Tok::Str(s), line)));
        }
        if b"()[]{},;=-+%#!*".contains(&c) {
            self.at += 1;
            return Ok(Some((Tok::Punct(c as char), line)));
        }
        Err(self.err(format!("unexpected character {:?}", c as char)))
    }
}

struct Parser {
    toks: Vec<(Tok, usize)>,
    at: usize,
}

impl Parser {
    fn line(&self) -> usize {
        self.toks.get(self.at).or(self.toks.last()).map_or(1, |t| t.1)
    }

    fn err(&self, message: impl Into<String>) -> Error {
        Error { line: self.line(), message: message.into() }
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.at).map(|t| &t.0)
    }

    fn is(&self, c: char) -> bool {
        self.peek() == Some(&Tok::Punct(c))
    }

    fn expect(&mut self, c: char) -> Result<(), Error> {
        if self.is(c) {
            self.at += 1;
            Ok(())
        } else {
            Err(self.err(format!("expected {c:?}, found {}", self.describe())))
        }
    }

    fn describe(&self) -> String {
        match self.peek() {
            None => "end of file".into(),
            Some(Tok::Ident(s)) => format!("{s:?}"),
            Some(Tok::Num(x)) => format!("{x}"),
            Some(Tok::Str(s)) => format!("string {s:?}"),
            Some(Tok::Punct(c)) => format!("{c:?}"),
        }
    }

    fn statements(&mut self, until_brace: bool) -> Result<Vec<Call>, Error> {
        let mut out = Vec::new();
        loop {
            match self.peek() {
                None if until_brace => return Err(self.err("missing '}'")),
                None => return Ok(out),
                Some(Tok::Punct('}')) if until_brace => {
                    self.at += 1;
                    return Ok(out);
                }
                // A stray ';' is an empty statement.
                Some(Tok::Punct(';')) => self.at += 1,
                _ => out.push(self.statement()?),
            }
        }
    }

    fn statement(&mut self) -> Result<Call, Error> {
        let mut modifiers = Vec::new();
        while let Some(Tok::Punct(c @ ('%' | '#' | '!' | '*'))) = self.peek() {
            modifiers.push(*c);
            self.at += 1;
        }
        let line = self.line();
        let name = match self.peek() {
            Some(Tok::Ident(s)) => s.clone(),
            _ => return Err(self.err(format!("expected a module call, found {}", self.describe()))),
        };
        self.at += 1;
        self.expect('(')?;
        let mut args = Vec::new();
        while !self.is(')') {
            let named = match (self.peek(), self.toks.get(self.at + 1).map(|t| &t.0)) {
                (Some(Tok::Ident(s)), Some(Tok::Punct('='))) => Some(s.clone()),
                _ => None,
            };
            if named.is_some() {
                self.at += 2;
            }
            let value = self.value()?;
            args.push(Arg { name: named, value });
            if self.is(',') {
                self.at += 1;
            } else if !self.is(')') {
                return Err(self.err(format!("expected ',' or ')', found {}", self.describe())));
            }
        }
        self.at += 1;
        let children = if self.is(';') {
            self.at += 1;
            Vec::new()
        } else if self.is('{') {
            self.at += 1;
            self.statements(true)?
        } else {
            vec![self.statement()?]
        };
        Ok(Call { name, modifiers, args, children, line })
    }

    fn value(&mut self) -> Result<Value, Error> {
        let Some((t, _)) = self.toks.get(self.at).cloned() else { return Err(self.err("expected a value")) };
        self.at += 1;
        Ok(match t {
            Tok::Num(x) => Value::Num(x),
            Tok::Str(s) => Value::Str(s),
            Tok::Punct('-') => match self.value()? {
                Value::Num(x) => Value::Num(-x),
                _ => return Err(self.err("'-' before a value that is not a number")),
            },
            Tok::Punct('+') => self.value()?,
            Tok::Punct('[') => {
                let mut v = Vec::new();
                while !self.is(']') {
                    v.push(self.value()?);
                    if self.is(',') {
                        self.at += 1;
                    } else if !self.is(']') {
                        return Err(self.err(format!("expected ',' or ']', found {}", self.describe())));
                    }
                }
                self.at += 1;
                Value::Vec(v)
            }
            Tok::Ident(s) => match s.as_str() {
                "true" => Value::Bool(true),
                "false" => Value::Bool(false),
                "undef" => Value::Undef,
                "inf" => Value::Num(f64::INFINITY),
                "nan" => Value::Num(f64::NAN),
                _ => return Err(Error { line: self.toks[self.at - 1].1, message: format!("{s:?} is not a literal (is this a .scad file? run `openscad -o model.csg` first)") }),
            },
            Tok::Punct(c) => return Err(Error { line: self.toks[self.at - 1].1, message: format!("expected a value, found {c:?}") }),
        })
    }
}

/// Reads a .csg file's text into its top-level calls.
pub fn parse(src: &str) -> Result<Vec<Call>, Error> {
    let mut lx = Lexer { src: src.as_bytes(), at: 0, line: 1 };
    let mut toks = Vec::new();
    while let Some(t) = lx.next()? {
        toks.push(t);
    }
    Parser { toks, at: 0 }.statements(false)
}

/// Writes calls back as .csg text that `parse` reads to the same calls.
pub fn write(calls: &[Call]) -> String {
    let mut s = String::new();
    for c in calls {
        write_call(&mut s, c, 0);
    }
    s
}

fn write_call(s: &mut String, c: &Call, depth: usize) {
    use fmt::Write;
    for _ in 0..depth {
        s.push('\t');
    }
    for m in &c.modifiers {
        s.push(*m);
    }
    s.push_str(&c.name);
    s.push('(');
    for (i, a) in c.args.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        if let Some(n) = &a.name {
            let _ = write!(s, "{n} = ");
        }
        let _ = write!(s, "{}", a.value);
    }
    s.push(')');
    if c.children.is_empty() {
        s.push_str(";\n");
    } else {
        s.push_str(" {\n");
        for ch in &c.children {
            write_call(s, ch, depth + 1);
        }
        for _ in 0..depth {
            s.push('\t');
        }
        s.push_str("}\n");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
group() {
	multmatrix([[1, 0, 0, 10], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) {
		cube(size = [10, 10, 10], center = false);
	}
	/* a comment */ difference() {
		sphere($fn = 0, $fa = 12, $fs = 2, r = 5);
		%cylinder($fn = 0, $fa = 12, $fs = 2, h = 20, r1 = 2, r2 = 2, center = true);
	}
	text(text = "a \"q\"", size = 1e-1);
	polygon(points = [[0, 0], [1, 0], [0, -1.5e+2]], paths = undef, convexity = 1);
}
"#;

    #[test]
    fn reads_openscad_output() {
        let calls = parse(SAMPLE).unwrap();
        assert_eq!(calls.len(), 1);
        let g = &calls[0];
        assert_eq!(g.name, "group");
        assert_eq!(g.children.len(), 4);
        let m = &g.children[0];
        assert_eq!(m.arg("m", 0).unwrap().as_vec().unwrap()[0].as_nums().unwrap(), vec![1.0, 0.0, 0.0, 10.0]);
        assert_eq!(m.children[0].named("center"), Some(&Value::Bool(false)));
        let d = &g.children[1];
        assert_eq!(d.children[0].named("$fn"), Some(&Value::Num(0.0)));
        assert!(d.children[1].has('%'));
        assert_eq!(g.children[2].named("text"), Some(&Value::Str("a \"q\"".into())));
        assert_eq!(g.children[2].named("size"), Some(&Value::Num(0.1)));
        let pts = g.children[3].named("points").unwrap().as_vec().unwrap();
        assert_eq!(pts[2].as_nums().unwrap(), vec![0.0, -150.0]);
        assert_eq!(g.children[3].line, 11);
    }

    fn no_lines(calls: &mut [Call]) {
        for c in calls {
            c.line = 0;
            no_lines(&mut c.children);
        }
    }

    #[test]
    fn round_trips() {
        let mut calls = parse(SAMPLE).unwrap();
        let mut again = parse(&write(&calls)).unwrap();
        no_lines(&mut calls);
        no_lines(&mut again);
        assert_eq!(again, calls);
    }

    #[test]
    fn reports_lines() {
        let e = parse("group() {\n cube(size = [1, 1, 1]);\n cube(size = foo);\n}").unwrap_err();
        assert_eq!(e.line, 3);
        let e = parse("group() {\n cube();\n").unwrap_err();
        assert!(e.message.contains("missing '}'"), "{e}");
    }
}
