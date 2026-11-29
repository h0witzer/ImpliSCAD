//! `dxf_dim()` and `dxf_cross()` against OpenSCAD: every use in the corpus and the
//! examples (the files evaluated as they are), and the same calls with an origin and a
//! scale. Echo lines are compared exactly, and the warnings about DXF files in order.
//! Skips where the clone or OpenSCAD is absent.

use std::path::{Path, PathBuf};

fn oracle() -> Option<PathBuf> {
    let p = std::env::var_os("ISC_OPENSCAD").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Program Files\OpenSCAD (Nightly)\openscad.com"));
    p.is_file().then_some(p)
}

fn clone_root() -> Option<PathBuf> {
    let root = std::env::var_os("ISC_OPENSCAD_SRC").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Github\openscad"));
    root.join("tests").join("data").join("scad").is_dir().then_some(root)
}

/// The lines that matter: echoes, and warnings about DXF files.
fn relevant(lines: impl Iterator<Item = String>) -> Vec<String> {
    lines
        .filter(|l| l.starts_with("ECHO:") || (l.starts_with("WARNING:") && (l.contains("DXF") || l.contains("dxf_") || l.contains("cross") || l.contains("imension"))))
        .map(|l| l.trim_end().to_string())
        .collect()
}

fn theirs(exe: &Path, file: &Path) -> Vec<String> {
    let out = std::env::temp_dir().join(format!("isc-dxf-oracle-{}.echo", std::process::id()));
    // The echo file holds the echoes and the warnings, in order.
    std::process::Command::new(exe).arg("-o").arg(&out).arg(file).current_dir(file.parent().unwrap()).output().unwrap();
    let text = std::fs::read_to_string(&out).unwrap_or_default();
    let _ = std::fs::remove_file(&out);
    relevant(text.lines().map(String::from))
}

fn ours(root: &Path, file: &Path) -> Vec<String> {
    let src = std::fs::read(file).unwrap();
    let loader = isc_scad::Loader { library_dirs: vec![root.join("libraries")] };
    let natives = isc_scad::natives::OpenScad { cwd: file.parent().map(Path::to_path_buf) };
    let out = isc_scad::evaluate(&src, file, &loader, &natives).unwrap();
    // Echoes in order, then warnings in order (the two lists are kept apart here).
    let mut v = relevant(out.echoes.into_iter());
    // OpenSCAD's console writes a warning at most five times running (printutils.cc);
    // echoes do not break the run.
    let mut shown: Vec<String> = Vec::new();
    for w in out.warnings {
        if shown.len() >= 5 && shown[shown.len() - 5..].iter().all(|x| *x == w) {
            continue;
        }
        shown.push(w);
    }
    v.extend(relevant(shown.into_iter()));
    v
}

/// OpenSCAD's lines put in the same order as ours: echoes, then warnings.
fn arrange(v: Vec<String>) -> Vec<String> {
    let (e, w): (Vec<String>, Vec<String>) = v.into_iter().partition(|l| l.starts_with("ECHO:"));
    e.into_iter().chain(w).collect()
}

#[test]
fn dxf_dim_and_dxf_cross_agree_with_openscad() {
    let (Some(exe), Some(root)) = (oracle(), clone_root()) else {
        eprintln!("skipped: no OpenSCAD or no clone");
        return;
    };
    let ex9 = root.join("examples").join("Old").join("example009.dxf").to_string_lossy().replace('\\', "/");
    let dim_all = root.join("tests").join("data").join("scad").join("misc").join("dim-all.dxf").to_string_lossy().replace('\\', "/");
    let mut generated = String::new();
    for name in ["bodywidth", "fanwidth", "platewidth", "fanrot", "nothere"] {
        generated += &format!("echo({name} = dxf_dim(file = \"{ex9}\", name = \"{name}\"), scaled = dxf_dim(file = \"{ex9}\", name = \"{name}\", scale = 2.5, origin = [3, -4]));\n");
    }
    for name in ["linearX", "linearY", "aligned", "ordinateX", "ordinateY", "radius", "diameter", "arc"] {
        generated += &format!("echo({name} = dxf_dim(file = \"{dim_all}\", name = \"{name}\", scale = 0.5, origin = [10, 20]));\n");
    }
    generated += &format!("echo(cross = dxf_cross(file = \"{ex9}\", layer = \"fan_side_center\"), moved = dxf_cross(file = \"{ex9}\", layer = \"fan_side_center\", origin = [10, 20], scale = 0.5));\n");
    generated += &format!("echo(none = dxf_cross(file = \"{ex9}\", layer = \"body\"), first = dxf_dim(file = \"{ex9}\"), layered = dxf_dim(file = \"{ex9}\", layer = \"body\", name = \"bodywidth\"));\n");
    generated += "echo(dxf_dim(), dxf_cross(), dxf_dim(file = \"nothere.dxf\"));\n";
    let dir = std::env::temp_dir().join("isc-dxf-oracle");
    std::fs::create_dir_all(&dir).unwrap();
    let gen_file = dir.join("generated.scad");
    std::fs::write(&gen_file, &generated).unwrap();
    let files = [
        root.join("tests").join("data").join("scad").join("misc").join("dim-all.scad"),
        root.join("tests").join("data").join("scad").join("misc").join("errors-warnings.scad"),
        root.join("tests").join("data").join("scad").join("misc").join("allfunctions.scad"),
        root.join("examples").join("Old").join("example009.scad"),
        gen_file,
    ];
    let mut failures = 0;
    let mut compared = 0;
    for f in &files {
        let (a, b) = (ours(&root, f), arrange(theirs(&exe, f)));
        let n = a.len().max(b.len());
        for i in 0..n {
            let (x, y) = (a.get(i).map_or("", String::as_str), b.get(i).map_or("", String::as_str));
            if x != y {
                eprintln!("  {}: line {i}\n    here:     {x}\n    OpenSCAD: {y}", f.display());
                failures += 1;
            } else {
                compared += 1;
                eprintln!("  same: {x}");
            }
        }
    }
    eprintln!("{compared} lines the same, {failures} differ");
    assert_eq!(failures, 0);
}
