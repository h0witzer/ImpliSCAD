//! The OpenSCAD language: parsed and evaluated into the tree of calls OpenSCAD's own
//! evaluator writes as `.csg` (`isc_csg::Call`), so lowering to fields is shared with the
//! `.csg` reader and OpenSCAD's export is the test oracle.
//!
//! The language is ported from OpenSCAD's sources (src/core), which are GPL-2.0-or-later;
//! files holding translated code carry OpenSCAD's notice. This crate is the only place such
//! code lives: the renderer side (isc-view, isc-tape) does not depend on it. ImpliSCAD's own
//! modules (extensions.rs: `spring`) are not ports and come after OpenSCAD's.

pub mod ast;
pub mod builtins;
pub mod eval;
pub mod extensions;
pub mod lex;
pub mod modules;
pub mod natives;
pub mod params;
pub mod parse;
pub mod print;
pub mod value;

use ast::Loc;
use std::fmt;
use std::path::{Path, PathBuf};

/// An error with where it happened (the file is an index into the files the parse read).
#[derive(Clone, Debug, PartialEq)]
pub struct Error {
    pub loc: Loc,
    pub message: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "line {}: {}", self.loc.line, self.message)
    }
}

impl std::error::Error for Error {}

/// Finds and reads source files: `include` and `use` look beside the including file first,
/// then in each library directory in order (OPENSCADPATH's, the user's library folder,
/// then the libraries installed with OpenSCAD; OpenSCAD's parser_init).
#[derive(Clone, Debug, Default)]
pub struct Loader {
    pub library_dirs: Vec<PathBuf>,
}

impl Loader {
    /// The library directories OpenSCAD would search on this machine.
    pub fn from_env() -> Loader {
        let mut dirs = Vec::new();
        if let Some(p) = std::env::var_os("OPENSCADPATH") {
            dirs.extend(std::env::split_paths(&p));
        }
        if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
            let home = PathBuf::from(home);
            if cfg!(any(windows, target_os = "macos")) {
                dirs.push(home.join("Documents").join("OpenSCAD").join("libraries"));
            } else {
                dirs.push(home.join(".local").join("share").join("OpenSCAD").join("libraries"));
            }
        }
        Loader { library_dirs: dirs }
    }

    /// The file `name` refers to from a file in `dir`, unless it is missing, a directory, or
    /// one of the files being read (a circular include).
    pub fn find(&self, dir: &Path, name: &str, open: &[PathBuf]) -> Option<PathBuf> {
        let local = Path::new(name);
        let ok = |p: &Path| p.is_file() && !open.iter().any(|o| o == p);
        let canon = |p: PathBuf| {
            let c = std::fs::canonicalize(&p).unwrap_or(p);
            // Windows gives canonical paths the verbatim prefix; drop it.
            match c.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
                Some(s) => PathBuf::from(s),
                None => c,
            }
        };
        if local.is_absolute() {
            let p = canon(local.to_path_buf());
            return ok(&p).then_some(p);
        }
        let p = canon(dir.join(local));
        if ok(&p) {
            return Some(p);
        }
        self.library_dirs.iter().map(|d| canon(d.join(local))).find(|p| ok(p))
    }

    pub fn read(&self, path: &Path) -> std::io::Result<Vec<u8>> {
        std::fs::read(path)
    }
}

/// A source file parsed, with the files it included.
#[derive(Debug)]
pub struct Parsed {
    pub file: ast::File,
    /// Every file read, by number: the main file first, then includes in the order met.
    pub files: Vec<PathBuf>,
    pub warnings: Vec<String>,
}

/// Parses OpenSCAD source (bytes, as OpenSCAD reads them: UTF-8, with Latin-1's no-break
/// space taken as a space); `path` is where it is (for `include` and `use`; it need not
/// exist).
pub fn parse_source(src: &[u8], path: &Path, loader: &Loader) -> Result<Parsed, Error> {
    let mut files = Vec::new();
    let mut warnings = Vec::new();
    let file = parse_into(src, path, loader, &mut files, &mut warnings)?;
    Ok(Parsed { file, files, warnings })
}

/// Parses source into a shared table of files: `path` and the files it includes are added to
/// `files`, and locations in the result index that table.
pub fn parse_into(src: &[u8], path: &Path, loader: &Loader, files: &mut Vec<PathBuf>, warnings: &mut Vec<String>) -> Result<ast::File, Error> {
    let n = files.len() as u32;
    files.push(path.to_path_buf());
    let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let tokens = lex::lex(src, n, &dir, loader, files, warnings)?;
    parse::parse(tokens)
}

/// What evaluating a file gives: the tree OpenSCAD's .csg export would list, the echo and
/// warning lines in the order made, and the error that stopped evaluation, if one did (the
/// tree then holds what was made before it, as OpenSCAD's export does).
#[derive(Debug, Default)]
pub struct Output {
    pub nodes: Vec<isc_csg::Call>,
    pub echoes: Vec<String>,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
}

/// Parses and evaluates OpenSCAD source: Err only where it does not parse. Runs on a thread
/// with a large stack, since OpenSCAD programs recurse deeply.
pub fn evaluate(src: &[u8], path: &Path, loader: &Loader, natives: &(dyn eval::Natives + Sync)) -> Result<Output, Error> {
    std::thread::scope(|s| {
        std::thread::Builder::new()
            .stack_size(1 << 30)
            .spawn_scoped(s, || {
                let parsed = parse_source(src, path, loader)?;
                let ev = eval::Evaluator::new(natives, loader.clone(), parsed.files.clone());
                let nodes = ev.run(std::rc::Rc::new(parsed.file));
                let mut warnings: Vec<String> = parsed.warnings.into_iter().map(|w| format!("WARNING: {w}")).collect();
                warnings.extend(ev.warnings.take());
                Ok(Output { nodes, echoes: ev.echoes.take(), warnings, errors: ev.errors.take() })
            })
            .expect("the evaluator's thread starts")
            .join()
            .unwrap_or_else(|_| Err(Error { loc: ast::Loc::default(), message: "the evaluator failed".into() }))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(src: &str) -> ast::File {
        parse_source(src.as_bytes(), Path::new("t.scad"), &Loader::default()).unwrap().file
    }

    #[test]
    fn parses_the_language() {
        let f = p("a = 1; a = 2; b = [for (i = [0:2:10]) if (i > 2) i * a else -i];\n\
                   function f(x, y = 2) = let (z = x + y) z ^ 2;\n\
                   module m(r) { c = r; cylinder(r = c, h = 2); children(); }\n\
                   !m(1) { cube(1); #sphere(2); *cube(3); }\n\
                   if (a == 2) translate([1, 0, 0]) cube(); else { echo(\"no\"); }\n\
                   v = [each [1, 2], let (q = 3) q, (for (j = [1, 2]) j)];\n\
                   g = function (x) x < 0 ? -x : x; h = g(-2).x[0];");
        assert_eq!(f.scope.assignments.len(), 5);
        assert_eq!(&*f.scope.assignments[0].name, "a");
        assert!(matches!(f.scope.assignments[0].expr.as_deref().unwrap().kind, ast::ExprKind::Lit(ast::Lit::Num(v)) if v == 2.0));
        assert_eq!(f.scope.functions.len(), 1);
        assert_eq!(f.scope.modules.len(), 1);
        assert_eq!(f.scope.modules[0].body.assignments.len(), 1);
        assert_eq!(f.scope.calls.len(), 2);
        let ast::CallKind::Module { children, .. } = &f.scope.calls[0].kind else { panic!() };
        assert!(f.scope.calls[0].modifiers.root);
        assert_eq!(children.calls.len(), 2);
        assert!(children.calls[1].modifiers.highlight);
    }
}
