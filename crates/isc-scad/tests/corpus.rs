//! OpenSCAD's own test corpus (the clone at C:\Github\openscad, or ISC_OPENSCAD_SRC), read
//! by this crate. Skips where the clone is absent.

use std::path::{Path, PathBuf};

fn corpus() -> Option<PathBuf> {
    let root = std::env::var_os("ISC_OPENSCAD_SRC").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Github\openscad"));
    let d = root.join("tests").join("data").join("scad");
    d.is_dir().then_some(d)
}

fn scad_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            scad_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "scad") {
            out.push(p);
        }
    }
}

/// Every corpus file parses, but those written to fail (named for a parser error).
#[test]
fn the_corpus_parses() {
    let Some(dir) = corpus() else {
        eprintln!("skipped: no OpenSCAD clone");
        return;
    };
    let mut files = Vec::new();
    scad_files(&dir, &mut files);
    files.sort();
    let loader = isc_scad::Loader { library_dirs: vec![dir.parent().unwrap().parent().unwrap().parent().unwrap().join("libraries")] };
    let mut failed = Vec::new();
    for f in &files {
        let Ok(src) = std::fs::read(f) else { continue };
        if let Err(e) = isc_scad::parse_source(&src, f, &loader) {
            failed.push(format!("{}: {e}", f.strip_prefix(&dir).unwrap().display()));
        }
    }
    eprintln!("{} of {} files failed to parse", failed.len(), files.len());
    for f in &failed {
        eprintln!("  {f}");
    }
    // issue1890-*.scad each end mid-token, to test the error.
    let unexpected: Vec<_> = failed.iter().filter(|f| !f.contains("issue1890-")).collect();
    assert!(unexpected.is_empty(), "files that should parse: {unexpected:#?}");
}
