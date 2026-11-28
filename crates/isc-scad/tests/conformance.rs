//! Every file in OpenSCAD's test corpus, evaluated here and by OpenSCAD: the trees compared
//! call by call (names, modifiers, arguments to OpenSCAD's six significant digits,
//! children). OpenSCAD's .csg output is cached under target-oracle/ and rebuilt when the
//! source is newer. Skips where the clone or OpenSCAD is absent.
//!
//! Reports counts and the first mismatches; fails if fewer files agree (match, or fail in
//! both) than ISC_CONFORMANCE_MIN, default 538 of 541 (2026-11-28: the three left are
//! textmetrics() and dxf_dim(), which read fonts and files, and Unicode identifier rules).

use isc_csg::{Call, Value};
use std::path::{Path, PathBuf};

fn oracle() -> Option<PathBuf> {
    let p = std::env::var_os("ISC_OPENSCAD").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Program Files\OpenSCAD (Nightly)\openscad.com"));
    p.is_file().then_some(p)
}

fn clone_root() -> Option<PathBuf> {
    let root = std::env::var_os("ISC_OPENSCAD_SRC").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Github\openscad"));
    root.join("tests").join("data").join("scad").is_dir().then_some(root)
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

/// OpenSCAD's tree for `src`: Ok(calls), or Err where OpenSCAD wrote none.
fn openscad_tree(exe: &Path, src: &Path, cache: &Path) -> Result<Vec<Call>, String> {
    let stale = match (std::fs::metadata(cache).and_then(|m| m.modified()), std::fs::metadata(src).and_then(|m| m.modified())) {
        (Ok(c), Ok(s)) => c < s,
        _ => true,
    };
    let failed = cache.with_extension("failed");
    if stale && !failed.exists() {
        std::fs::create_dir_all(cache.parent().unwrap()).unwrap();
        let out = std::process::Command::new(exe).arg("-o").arg(cache).arg(src).current_dir(src.parent().unwrap()).output().unwrap();
        if !out.status.success() || !cache.exists() {
            std::fs::write(&failed, String::from_utf8_lossy(&out.stderr).as_bytes()).unwrap();
        }
    }
    if failed.exists() {
        return Err(std::fs::read_to_string(&failed).unwrap_or_default());
    }
    let text = std::fs::read_to_string(cache).map_err(|e| e.to_string())?;
    isc_csg::parse(&text).map_err(|e| format!("reading OpenSCAD's .csg: {e}"))
}

fn close(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-5 * a.abs().max(b.abs()) || (a - b).abs() < 1e-12
}

fn same_value(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Num(x), Value::Num(y)) => close(*x, *y),
        (Value::Vec(x), Value::Vec(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same_value(p, q)),
        _ => a == b,
    }
}

/// Where two trees first differ, as a path of call names, or None.
fn diff(ours: &[Call], theirs: &[Call], path: &str) -> Option<String> {
    if ours.len() != theirs.len() {
        return Some(format!("{path}: {} calls here, OpenSCAD {} ({:?} vs {:?})", ours.len(), theirs.len(), ours.iter().map(|c| &c.name).collect::<Vec<_>>(), theirs.iter().map(|c| &c.name).collect::<Vec<_>>()));
    }
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        let here = format!("{path}/{}[{i}]", b.name);
        if a.name != b.name || a.modifiers != b.modifiers {
            return Some(format!("{here}: {}{:?} vs {}{:?}", a.name, a.modifiers, b.name, b.modifiers));
        }
        let names = |c: &Call| c.args.iter().map(|x| x.name.clone()).collect::<Vec<_>>();
        if names(a) != names(b) || !a.args.iter().zip(&b.args).all(|(x, y)| same_value(&x.value, &y.value)) {
            return Some(format!("{here}: args {} vs {}", isc_csg::write(&[Call { children: vec![], ..a.clone() }]).trim(), isc_csg::write(&[Call { children: vec![], ..b.clone() }]).trim()));
        }
        if let Some(d) = diff(&a.children, &b.children, &here) {
            return Some(d);
        }
    }
    None
}

#[test]
fn the_corpus_evaluates_as_openscad_does() {
    let (Some(exe), Some(root)) = (oracle(), clone_root()) else {
        eprintln!("skipped: no OpenSCAD or no clone");
        return;
    };
    let dir = root.join("tests").join("data").join("scad");
    let cache_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("target-oracle");
    let mut files = Vec::new();
    scad_files(&dir, &mut files);
    files.sort();
    let loader = isc_scad::Loader { library_dirs: vec![root.join("libraries")] };
    // OpenSCAD runs in parallel; ours in turn.
    let theirs: Vec<Result<Vec<Call>, String>> = std::thread::scope(|s| {
        let chunks: Vec<_> = files.chunks(files.len().div_ceil(8).max(1)).collect();
        let handles: Vec<_> = chunks
            .into_iter()
            .map(|chunk| {
                let (exe, dir, cache_root) = (&exe, &dir, &cache_root);
                s.spawn(move || chunk.iter().map(|f| openscad_tree(exe, f, &cache_root.join(f.strip_prefix(dir).unwrap()).with_extension("csg"))).collect::<Vec<_>>())
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let (mut matched, mut both_failed, mut mismatched, mut we_failed, mut they_failed) = (0, 0, Vec::new(), Vec::new(), 0);
    for (f, theirs) in files.iter().zip(theirs) {
        let rel = f.strip_prefix(&dir).unwrap().display().to_string();
        let src = std::fs::read(f).unwrap();
        if std::env::var_os("ISC_CONFORMANCE_TRACE").is_some() {
            eprintln!("evaluating {rel}");
        }
        // OpenSCAD ran in the file's directory (openscad_tree).
        let natives = isc_scad::natives::OpenScad { cwd: f.parent().map(Path::to_path_buf) };
        let ours = isc_scad::evaluate(&src, f, &loader, &natives);
        match (ours, theirs) {
            (Ok(o), Ok(t)) => match diff(&o.nodes, &t, "") {
                None => matched += 1,
                Some(d) => mismatched.push(format!("{rel}: {d}")),
            },
            (Err(_), Err(_)) => both_failed += 1,
            (Err(e), Ok(_)) => we_failed.push(format!("{rel}: {e}")),
            (Ok(_), Err(_)) => they_failed += 1,
        }
    }
    eprintln!("{} files: {matched} match, {both_failed} fail in both , {} differ, {} fail only here, {they_failed} fail only in OpenSCAD", files.len(), mismatched.len(), we_failed.len());
    for m in mismatched.iter().take(120) {
        eprintln!("  differs: {m}");
    }
    for m in we_failed.iter().take(30) {
        eprintln!("  fails here: {m}");
    }
    let min: usize = std::env::var("ISC_CONFORMANCE_MIN").ok().and_then(|s| s.parse().ok()).unwrap_or(538);
    assert!(matched + both_failed >= min, "{} files agree, fewer than {min}", matched + both_failed);
}
