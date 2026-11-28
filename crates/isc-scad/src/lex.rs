//! Tokens of the OpenSCAD language, translated from OpenSCAD's src/core/lexer.l.
//!
//! `include <file>` is textual, as in OpenSCAD: the included file's tokens are spliced in
//! where the statement stands. `use <file>` becomes a token carrying the resolved path.
//!
//! Portions translated from OpenSCAD (www.openscad.org),
//! Copyright (C) 2009-2011 Clifford Wolf <clifford@clifford.at> and
//!                         Marius Kintel <marius@kintel.net>.
//! Those portions are free software; you can redistribute them and/or modify them under the
//! terms of the GNU General Public License as published by the Free Software Foundation;
//! either version 2 of the License, or (at your option) any later version. ImpliSCAD as a
//! whole is distributed under the GNU Affero General Public License, version 3.

use crate::ast::Loc;
use crate::{Error, Loader};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Ident(String),
    Num(f64),
    Str(String),
    /// `use <file>`, resolved (the name as written where it was not found).
    Use(String),
    Module,
    Function,
    If,
    Else,
    For,
    Let,
    Assert,
    Echo,
    Each,
    True,
    False,
    Undef,
    Le,
    Ge,
    Eq,
    Ne,
    And,
    Or,
    Shl,
    Shr,
    Punct(char),
    Eof,
}

#[derive(Clone, Debug)]
pub struct Token {
    pub tok: Tok,
    pub loc: Loc,
}

/// Lexes `src` (file number `file`, in directory `dir`) and every file it includes.
/// `files` collects the paths of included files (their index is their number).
pub fn lex(src: &[u8], file: u32, dir: &Path, loader: &Loader, files: &mut Vec<PathBuf>, warnings: &mut Vec<String>) -> Result<Vec<Token>, Error> {
    let mut out = Vec::new();
    let mut open = vec![files.get(file as usize).cloned().unwrap_or_default()];
    lex_into(src, file, dir, loader, files, warnings, &mut out, &mut open)?;
    let lines = src.iter().filter(|&&c| c == b'\n').count() as u32 + 1;
    out.push(Token { tok: Tok::Eof, loc: Loc { file, line: lines, col: 1 } });
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn lex_into(src: &[u8], file: u32, dir: &Path, loader: &Loader, files: &mut Vec<PathBuf>, warnings: &mut Vec<String>, out: &mut Vec<Token>, open: &mut Vec<PathBuf>) -> Result<(), Error> {
    let b = src;
    let (mut i, mut line, mut col) = (0usize, 1u32, 1u32);
    let err = |line: u32, col: u32, m: String| Error { loc: Loc { file, line, col }, message: m };
    // Advances over b[i..j], counting lines.
    macro_rules! advance {
        ($j:expr) => {{
            let j = $j;
            for &c in &b[i..j] {
                if c == b'\n' {
                    line += 1;
                    col = 1;
                } else if c & 0xc0 != 0x80 {
                    col += 1;
                }
            }
            i = j;
        }};
    }
    'next: while i < b.len() {
        let c = b[i];
        let loc = Loc { file, line, col };
        // Whitespace, including U+00A0 and U+FEFF, and a lone Latin-1 A0.
        if c == b' ' || c == b'\t' || c == b'\n' || c == b'\r' {
            advance!(i + 1);
            continue;
        }
        if b[i..].starts_with(b"\xc2\xa0") {
            advance!(i + 2);
            continue;
        }
        if b[i..].starts_with(b"\xef\xbb\xbf") {
            advance!(i + 3);
            continue;
        }
        if c == 0xa0 {
            advance!(i + 1);
            continue;
        }
        if b[i..].starts_with(b"//") {
            let j = b[i..].iter().position(|&c| c == b'\n').map_or(b.len(), |k| i + k);
            advance!(j);
            continue;
        }
        if b[i..].starts_with(b"/*") {
            let Some(k) = find(&b[i + 2..], b"*/") else {
                return Err(err(line, col, "Unterminated comment".into()));
            };
            advance!(i + 2 + k + 2);
            continue;
        }
        // include <...> and use <...>
        for (kw, is_use) in [(&b"include"[..], false), (&b"use"[..], true)] {
            if b[i..].starts_with(kw) {
                let mut j = i + kw.len();
                while j < b.len() && matches!(b[j], b' ' | b'\t' | b'\r' | b'\n') {
                    j += 1;
                }
                if j < b.len() && b[j] == b'<' {
                    let Some(k) = b[j + 1..].iter().position(|&c| c == b'>') else {
                        return Err(err(line, col, format!("Unterminated {} statement", if is_use { "use" } else { "include" })));
                    };
                    let name: String = String::from_utf8_lossy(&b[j + 1..j + 1 + k]).replace(['\r', '\n', '\t'], "");
                    advance!(j + 1 + k + 1);
                    let found = loader.find(dir, &name, open);
                    if is_use {
                        if found.is_none() {
                            warnings.push(format!("Can't open library '{name}'."));
                        }
                        let path = found.map_or(name, |p| p.to_string_lossy().into_owned());
                        out.push(Token { tok: Tok::Use(path), loc });
                    } else {
                        match found {
                            None => warnings.push(format!("Can't find include file '{name}'.")),
                            Some(path) => {
                                let text = loader.read(&path).map_err(|e| err(loc.line, loc.col, format!("Can't open include file '{name}': {e}")))?;
                                let n = files.len() as u32;
                                files.push(path.clone());
                                open.push(path.clone());
                                let sub = path.parent().map(Path::to_path_buf).unwrap_or_default();
                                lex_into(&text, n, &sub, loader, files, warnings, out, open)?;
                                open.pop();
                            }
                        }
                    }
                    continue 'next;
                }
            }
        }
        if c == b'"' {
            let mut s: Vec<u8> = Vec::new();
            let mut j = i + 1;
            loop {
                if j >= b.len() {
                    return Err(err(line, col, "Unterminated string".into()));
                }
                match b[j] {
                    b'"' => break,
                    b'\\' => {
                        let n = b.get(j + 1).copied();
                        match n {
                            Some(b'\n') => j += 2,
                            Some(b'\r') if b.get(j + 2) == Some(&b'\n') => j += 3,
                            Some(b'n') => (s.push(b'\n'), j += 2).1,
                            Some(b't') => (s.push(b'\t'), j += 2).1,
                            Some(b'r') => (s.push(b'\r'), j += 2).1,
                            Some(b'\\') => (s.push(b'\\'), j += 2).1,
                            Some(b'"') => (s.push(b'"'), j += 2).1,
                            Some(b'x') if b.get(j + 2).is_some_and(|c| (b'0'..=b'7').contains(c)) && b.get(j + 3).is_some_and(u8::is_ascii_hexdigit) => {
                                let v = u8::from_str_radix(std::str::from_utf8(&b[j + 2..j + 4]).unwrap(), 16).unwrap();
                                s.push(if v == 0 { b' ' } else { v });
                                j += 4;
                            }
                            Some(u @ (b'u' | b'U')) => {
                                let n = if u == b'u' { 4 } else { 6 };
                                let hex = b.get(j + 2..j + 2 + n).filter(|h| h.iter().all(u8::is_ascii_hexdigit));
                                if let Some(h) = hex {
                                    let v = u32::from_str_radix(std::str::from_utf8(h).unwrap(), 16).unwrap();
                                    let ch = char::from_u32(v).unwrap_or('\u{fffd}');
                                    let mut buf = [0u8; 4];
                                    s.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                                    j += 2 + n;
                                } else {
                                    warnings.push("Undefined escape sequence".into());
                                    j += 1;
                                }
                            }
                            _ => {
                                warnings.push("Undefined escape sequence".into());
                                j += 1;
                            }
                        }
                    }
                    c => {
                        s.push(c);
                        j += 1;
                    }
                }
            }
            advance!(j + 1);
            out.push(Token { tok: Tok::Str(String::from_utf8_lossy(&s).into_owned()), loc });
            continue;
        }
        if c.is_ascii_digit() || (c == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            // The longest of: a number, or an identifier starting with digits (deprecated);
            // a tie goes to the number, as flex takes the earlier rule.
            let (nlen, num) = number(&b[i..]);
            let ilen = if c.is_ascii_digit() { b[i..].iter().take_while(|&&c| c.is_ascii_alphanumeric() || c == b'_').count() } else { 0 };
            if ilen > nlen {
                let s = String::from_utf8_lossy(&b[i..i + ilen]).into_owned();
                warnings.push(format!("Variable names starting with digits ({s}) will be removed in future releases."));
                advance!(i + ilen);
                out.push(Token { tok: Tok::Ident(s), loc });
            } else {
                advance!(i + nlen);
                out.push(Token { tok: Tok::Num(num), loc });
            }
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' || c == b'$' || c >= 0x80 {
            let mut j = i + 1;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_' || (b[j] >= 0x80 && !b[j..].starts_with(b"\xc2\xa0") && !b[j..].starts_with(b"\xef\xbb\xbf"))) {
                j += 1;
            }
            let s = String::from_utf8_lossy(&b[i..j]).into_owned();
            advance!(j);
            let tok = match s.as_str() {
                "module" => Tok::Module,
                "function" => Tok::Function,
                "if" => Tok::If,
                "else" => Tok::Else,
                "let" => Tok::Let,
                "assert" => Tok::Assert,
                "echo" => Tok::Echo,
                "for" => Tok::For,
                "each" => Tok::Each,
                "true" => Tok::True,
                "false" => Tok::False,
                "undef" => Tok::Undef,
                _ => Tok::Ident(s),
            };
            out.push(Token { tok, loc });
            continue;
        }
        let two = |a: u8, b2: u8| c == a && b.get(i + 1) == Some(&b2);
        let tok = if two(b'<', b'=') {
            Some(Tok::Le)
        } else if two(b'>', b'=') {
            Some(Tok::Ge)
        } else if two(b'=', b'=') {
            Some(Tok::Eq)
        } else if two(b'!', b'=') {
            Some(Tok::Ne)
        } else if two(b'&', b'&') {
            Some(Tok::And)
        } else if two(b'|', b'|') {
            Some(Tok::Or)
        } else if two(b'<', b'<') {
            Some(Tok::Shl)
        } else if two(b'>', b'>') {
            Some(Tok::Shr)
        } else {
            None
        };
        if let Some(tok) = tok {
            advance!(i + 2);
            out.push(Token { tok, loc });
            continue;
        }
        if c == 0x03 {
            // End of text: the rest is ignored.
            break;
        }
        advance!(i + 1);
        out.push(Token { tok: Tok::Punct(c as char), loc });
    }
    Ok(())
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// The longest number at the start of `b`: hex (0x..), decimal with an optional fraction
/// and exponent, or an integer. Returns its length and value.
fn number(b: &[u8]) -> (usize, f64) {
    if b.len() > 2 && b[0] == b'0' && b[1] == b'x' && b[2].is_ascii_hexdigit() {
        let n = 2 + b[2..].iter().take_while(|c| c.is_ascii_hexdigit()).count();
        let s = std::str::from_utf8(&b[2..n]).unwrap();
        let v = u64::from_str_radix(s, 16).map(|v| v as f64).unwrap_or(f64::INFINITY);
        return (n, v);
    }
    let digits = |k: usize| b[k..].iter().take_while(|c| c.is_ascii_digit()).count();
    let mut n = digits(0);
    let mut float = false;
    if b.get(n) == Some(&b'.') {
        let f = digits(n + 1);
        // {D}*\.{D}+ or {D}+\.{D}*
        if f > 0 || n > 0 {
            n += 1 + f;
            float = true;
        }
    }
    if n > 0 && matches!(b.get(n), Some(b'e' | b'E')) {
        let mut k = n + 1;
        if matches!(b.get(k), Some(b'+' | b'-')) {
            k += 1;
        }
        let e = digits(k);
        if e > 0 {
            n = k + e;
            float = true;
        }
    }
    let s = std::str::from_utf8(&b[..n]).unwrap();
    let v = if float { s.parse::<f64>().unwrap_or(0.0) } else { s.parse::<f64>().unwrap_or(f64::INFINITY) };
    (n, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(s: &str) -> Vec<Tok> {
        let mut files = vec![PathBuf::new()];
        lex(s.as_bytes(), 0, Path::new("."), &Loader::default(), &mut files, &mut vec![]).unwrap().into_iter().map(|t| t.tok).collect()
    }

    #[test]
    fn numbers_and_names() {
        assert_eq!(toks("1 2.5 .5 1e3 1.e2 0x1F"), vec![Tok::Num(1.0), Tok::Num(2.5), Tok::Num(0.5), Tok::Num(1000.0), Tok::Num(100.0), Tok::Num(31.0), Tok::Eof]);
        assert_eq!(toks("2d $fn a_1"), vec![Tok::Ident("2d".into()), Tok::Ident("$fn".into()), Tok::Ident("a_1".into()), Tok::Eof]);
        assert_eq!(toks("a<=b//c\n/*d*/!=e"), vec![Tok::Ident("a".into()), Tok::Le, Tok::Ident("b".into()), Tok::Ne, Tok::Ident("e".into()), Tok::Eof]);
    }

    #[test]
    fn strings() {
        assert_eq!(toks(r#""a\nb\"\x41é""#), vec![Tok::Str("a\nb\"A\u{e9}".into()), Tok::Eof]);
    }
}
