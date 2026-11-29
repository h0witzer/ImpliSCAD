//! `import()` lowered here against OpenSCAD's own import, file by file.
//!
//! - **DXF**: every corpus and example drawing (each layer the examples use, and with the
//!   examples' origin, scale and centring) lowered to an outline, whose field is read at
//!   OpenSCAD's vertices (each within its 1/1024 grid's snap and the SVG's six digits of
//!   the zero level) and at a lattice of points (the sign agrees with OpenSCAD's polygon
//!   except within that band, plus the `$fn` chord's sagitta, of the outline).
//! - **STL, OFF, OBJ**: every such file in the clone, read here and exported by OpenSCAD
//!   as OFF: the same points and faces, compared as OpenSCAD prints them (six significant
//!   digits; its export sorts the points and starts each face at its least point). Where
//!   OpenSCAD reports an error, the lowering must fail too.
//!
//! Skips where the clone or OpenSCAD is absent.

use isc_csg::{Arg, Call, Value};
use isc_field::import::{import, read_obj, read_off, read_stl, Imported, Shell};
use isc_field::{Shape2, V2, V3};
use std::f64::consts::PI;
use std::path::{Path, PathBuf};

const FN: u32 = 720;
const GRID: f64 = 1.0 / 1024.0;

fn oracle() -> Option<PathBuf> {
    let p = std::env::var_os("ISC_OPENSCAD").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Program Files\OpenSCAD (Nightly)\openscad.com"));
    p.is_file().then_some(p)
}

fn clone_root() -> Option<PathBuf> {
    let root = std::env::var_os("ISC_OPENSCAD_SRC").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Github\openscad"));
    root.join("tests").join("data").join("dxf").is_dir().then_some(root)
}

fn cache_dir(kind: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("target-oracle").join(kind)
}

/// Runs OpenSCAD on `scad` writing `ext`, cached by the source text and `input`'s time.
/// Ok(text) or Err(OpenSCAD's messages) where it wrote nothing; the messages either way.
fn run(exe: &Path, scad: &str, input: &Path, ext: &str, cache: &Path) -> (Option<String>, String) {
    let key: u64 = scad.bytes().fold(1469598103934665603u64, |h, b| (h ^ b as u64).wrapping_mul(1099511628211));
    let out = cache.join(format!("{key:016x}.{ext}"));
    let log = out.with_extension(format!("{ext}.log"));
    let fresh = match (std::fs::metadata(&log).and_then(|m| m.modified()), std::fs::metadata(input).and_then(|m| m.modified())) {
        (Ok(a), Ok(b)) => a >= b,
        _ => false,
    };
    if !fresh {
        std::fs::create_dir_all(cache).unwrap();
        let src = out.with_extension(format!("{ext}.scad"));
        std::fs::write(&src, scad).unwrap();
        let _ = std::fs::remove_file(&out);
        let r = std::process::Command::new(exe).arg("-o").arg(&out).arg(&src).output().unwrap();
        std::fs::write(&log, [r.stdout, r.stderr].concat()).unwrap();
    }
    (std::fs::read_to_string(&out).ok(), std::fs::read_to_string(&log).unwrap_or_default())
}

fn call(file: &Path, extra: Vec<(&str, Value)>) -> Call {
    let mut args = vec![Arg { name: Some("file".into()), value: Value::Str(file.to_string_lossy().into_owned()) }];
    args.extend(extra.into_iter().map(|(n, v)| Arg { name: Some(n.into()), value: v }));
    Call { name: "import".into(), modifiers: Vec::new(), args, children: Vec::new(), line: 1 }
}

// ---- DXF --------------------------------------------------------------------------------

struct Case {
    file: PathBuf,
    layer: Option<&'static str>,
    origin: [f64; 2],
    scale: f64,
    center: bool,
}

impl Case {
    fn label(&self) -> String {
        let mut s = self.file.file_name().unwrap().to_string_lossy().into_owned();
        if let Some(l) = self.layer {
            s += &format!("[{l}]");
        }
        if self.origin != [0.0, 0.0] || self.scale != 1.0 {
            s += &format!(" origin={:?} scale={}", self.origin, self.scale);
        }
        if self.center {
            s += " center";
        }
        s
    }
}

fn svg_contours(text: &str) -> Vec<Vec<V2>> {
    let mut out = Vec::new();
    for part in text.split("d=\"").skip(1) {
        let mut cur = Vec::new();
        for tok in part.split('"').next().unwrap().split_whitespace() {
            match tok {
                "M" | "L" => {}
                "z" | "Z" => out.push(std::mem::take(&mut cur)),
                xy => {
                    let (x, y) = xy.split_once(',').unwrap();
                    cur.push(V2::new(x.parse().unwrap(), -y.parse::<f64>().unwrap()));
                }
            }
        }
    }
    out
}

fn inside_polys(p: V2, polys: &[Vec<V2>]) -> bool {
    let mut n = 0;
    for poly in polys {
        for i in 0..poly.len() {
            let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
            if (a.y > p.y) != (b.y > p.y) && a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x) > p.x {
                n += 1;
            }
        }
    }
    n % 2 == 1
}

#[test]
fn dxf_imports_lower_as_openscad_draws_them() {
    let (Some(exe), Some(root)) = (oracle(), clone_root()) else {
        eprintln!("skipped: no OpenSCAD or no clone");
        return;
    };
    let dir = root.join("tests").join("data").join("dxf");
    let ex = root.join("examples").join("Old");
    let mut cases = Vec::new();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "dxf")).collect();
    files.sort();
    for f in files {
        cases.push(Case { file: f, layer: None, origin: [0.0, 0.0], scale: 1.0, center: false });
    }
    let used: &[(&str, &[&str])] = &[("example007.dxf", &["cutout1", "cutout2", "dorn"]), ("example008.dxf", &["G", "E", "B", "X"]), ("example009.dxf", &["body", "plate", "fan_top", "fan_side"]), ("example013.dxf", &[])];
    for (f, layers) in used {
        cases.push(Case { file: ex.join(f), layer: None, origin: [0.0, 0.0], scale: 1.0, center: false });
        for l in *layers {
            cases.push(Case { file: ex.join(f), layer: Some(l), origin: [0.0, 0.0], scale: 1.0, center: false });
        }
    }
    cases.push(Case { file: ex.join("example009.dxf"), layer: Some("fan_side"), origin: [0.0, -40.0], scale: 1.0, center: false });
    cases.push(Case { file: ex.join("example009.dxf"), layer: Some("body"), origin: [0.0, 0.0], scale: 2.0, center: false });
    cases.push(Case { file: dir.join("far-out-shape.dxf"), layer: None, origin: [0.0, 0.0], scale: 1.0, center: true });
    cases.push(Case { file: dir.join("polygon-riser.dxf"), layer: None, origin: [3.0, -2.0], scale: 0.25, center: true });

    let cache = cache_dir("import");
    let scad = |c: &Case| {
        let layer = c.layer.map_or(String::new(), |l| format!(", layer = \"{l}\""));
        format!("import(\"{}\"{layer}, origin = [{}, {}], scale = {}, center = {}, $fn = {FN});\n", c.file.to_string_lossy().replace('\\', "/"), c.origin[0], c.origin[1], c.scale, c.center)
    };
    let theirs: Vec<Vec<Vec<V2>>> = std::thread::scope(|s| {
        let hs: Vec<_> = cases.iter().map(|c| s.spawn(|| run(&exe, &scad(c), &c.file, "svg", &cache).0.map_or(Vec::new(), |t| svg_contours(&t)))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (mut worst, mut worst_at, mut failures, mut exact) = (0.0f64, String::new(), Vec::new(), 0);
    for (case, polys) in cases.iter().zip(&theirs) {
        let label = case.label();
        let mut extra = vec![("origin", Value::Vec(vec![Value::Num(case.origin[0]), Value::Num(case.origin[1])])), ("scale", Value::Num(case.scale)), ("center", Value::Bool(case.center))];
        if let Some(l) = case.layer {
            extra.push(("layer", Value::Str(l.into())));
        }
        let mut notes = Vec::new();
        let shape = match import(&call(&case.file, extra), &mut notes) {
            Ok(Imported::Flat(s)) => s,
            Ok(Imported::Empty) => {
                if !polys.is_empty() {
                    failures.push(format!("{label}: empty here, {} contours in OpenSCAD", polys.len()));
                }
                continue;
            }
            Ok(Imported::Solid(_)) => panic!("{label}: a DXF made a solid"),
            Err(e) => {
                failures.push(format!("{label}: {e}"));
                continue;
            }
        };
        let Shape2::Outline(o) = &shape else { panic!("{label}: not an outline") };
        exact += usize::from(shape.exact());
        let b = o.bounds;
        let mag = [b.min.x, b.min.y, b.max.x, b.max.y].iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let tol = 1.5 * GRID * 2f64.sqrt() + 0.5 * 10f64.powi(mag.log10().floor() as i32 - 5) * 2f64.sqrt();
        let r_max = o
            .pieces
            .iter()
            .map(|p| match p {
                isc_field::solid::Piece::Arc { r, .. } => *r,
                isc_field::solid::Piece::Ellipse { major, .. } => major.len(),
                _ => 0.0,
            })
            .fold(0.0, f64::max);
        let band = tol + r_max * (1.0 - (PI / FN as f64).cos());
        let mut case_worst = 0.0f64;
        for &v in polys.iter().flatten() {
            let e = shape.sd(v).abs();
            case_worst = case_worst.max(e);
            if e > worst {
                worst = e;
                worst_at = format!("{label} at ({}, {})", v.x, v.y);
            }
        }
        if case_worst > tol {
            failures.push(format!("{label}: a vertex is {case_worst:.3e} from the zero level (tolerance {tol:.3e})"));
        }
        let n = 200;
        let mut off = 0;
        for i in 0..n {
            for j in 0..n {
                let p = V2::new(b.min.x + (b.max.x - b.min.x) * (i as f64 + 0.5 + 0.1 * 2f64.sqrt()) / n as f64, b.min.y + (b.max.y - b.min.y) * (j as f64 + 0.5 + 0.1 * 3f64.sqrt()) / n as f64);
                let d = shape.sd(p);
                if (d < 0.0) != inside_polys(p, polys) && d.abs() > band {
                    off += 1;
                }
            }
        }
        if off > 0 {
            failures.push(format!("{label}: the sign disagrees with OpenSCAD's fill at {off} points farther than {band:.2e} from the outline"));
        }
        eprintln!("  {label}: {} pieces, exact {}, worst vertex {case_worst:.2e} ({:.2} grid cells){}", o.pieces.len(), shape.exact(), case_worst / GRID, if notes.is_empty() { String::new() } else { format!("; notes: {}", notes.join(" | ")) });
    }
    eprintln!("{} DXF cases, {exact} exact; worst |field| at an OpenSCAD vertex {worst:.3e} ({:.2} grid cells) at {worst_at}", cases.len(), worst / GRID);
    for f in &failures {
        eprintln!("  FAIL {f}");
    }
    assert!(failures.is_empty(), "{} cases differ", failures.len());
}

// ---- STL, OFF, OBJ ------------------------------------------------------------------------

/// A number as C++'s default stream writes it (six significant digits, %g).
fn g6(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let e = format!("{x:.5e}");
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let trim = |s: String| if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s };
    if !(-4..6).contains(&exp) {
        format!("{}e{}{:02}", trim(mant.to_string()), if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        trim(format!("{:.*}", (5 - exp).max(0) as usize, x))
    }
}

type Face = Vec<[String; 3]>;

/// Faces as printed points, each started at its least point, sorted.
fn canonical(points: &[[String; 3]], faces: &[Vec<u32>]) -> Vec<Face> {
    // -0 and 0 are one point (OpenSCAD's export may print either).
    let points: Vec<[String; 3]> = points.iter().map(|p| p.clone().map(|s| if s == "-0" { "0".to_string() } else { s })).collect();
    let key = |p: &[String; 3]| p.iter().map(|s| s.parse::<f64>().unwrap()).collect::<Vec<_>>();
    let mut out: Vec<Face> = faces
        .iter()
        .filter(|f| f.len() >= 3)
        .map(|f| {
            let pts: Vec<[String; 3]> = f.iter().map(|&i| points[i as usize].clone()).collect();
            let k = (0..pts.len()).min_by(|&a, &b| key(&pts[a]).partial_cmp(&key(&pts[b])).unwrap()).unwrap();
            pts[k..].iter().chain(&pts[..k]).cloned().collect()
        })
        .collect();
    out.sort();
    out
}

fn ours(shell: &Shell) -> Vec<Face> {
    let pts: Vec<[String; 3]> = shell.points.iter().map(|p: &V3| [g6(p.x), g6(p.y), g6(p.z)]).collect();
    canonical(&pts, &shell.faces)
}

fn theirs_off(text: &str) -> Vec<Face> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    assert_eq!(lines.next().map(str::trim), Some("OFF"));
    let counts: Vec<usize> = lines.next().unwrap().split_whitespace().map(|s| s.parse().unwrap()).collect();
    let pts: Vec<[String; 3]> = (0..counts[0])
        .map(|_| {
            let w: Vec<String> = lines.next().unwrap().split_whitespace().map(String::from).collect();
            [w[0].clone(), w[1].clone(), w[2].clone()]
        })
        .collect();
    let faces: Vec<Vec<u32>> = (0..counts[1]).map(|_| lines.next().unwrap().split_whitespace().skip(1).map(|s| s.parse().unwrap()).collect()).collect();
    canonical(&pts, &faces)
}

#[test]
fn mesh_imports_read_as_openscad_reads_them() {
    let (Some(exe), Some(root)) = (oracle(), clone_root()) else {
        eprintln!("skipped: no OpenSCAD or no clone");
        return;
    };
    let mut files = Vec::new();
    fn walk(d: &Path, out: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| ["stl", "off", "obj"].contains(&x.to_string_lossy().to_lowercase().as_str())) {
                out.push(p);
            }
        }
    }
    walk(&root.join("tests").join("data"), &mut files);
    walk(&root.join("examples"), &mut files);
    files.sort();
    let cache = cache_dir("import");
    let scad = |f: &Path| format!("import(\"{}\");\n", f.to_string_lossy().replace('\\', "/"));
    let theirs: Vec<(Option<String>, String)> = std::thread::scope(|s| {
        let hs: Vec<_> = files.iter().map(|f| s.spawn(|| run(&exe, &scad(f), f, "off", &cache))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (mut same, mut both_fail, mut failures) = (0, 0, Vec::new());
    for (f, (off, log)) in files.iter().zip(&theirs) {
        let label = f.strip_prefix(&root).unwrap().display().to_string();
        let bytes = std::fs::read(f).unwrap();
        let shown = f.to_string_lossy().into_owned();
        let ext = f.extension().unwrap().to_string_lossy().to_lowercase();
        let read = match ext.as_str() {
            "stl" => read_stl(&bytes, &shown),
            "off" => read_off(&bytes, &shown),
            _ => read_obj(&bytes, &shown),
        };
        let their_error = log.lines().find(|l| l.starts_with("ERROR:")).map(str::to_string);
        match (read, off, their_error) {
            (Err(e), _, Some(t)) => {
                both_fail += 1;
                eprintln!("  {label}: an error in both\n      here: {e}\n      OpenSCAD: {t}");
            }
            (Err(e), _, None) => failures.push(format!("{label}: fails here ({e}), not in OpenSCAD")),
            (Ok(_), _, Some(t)) => failures.push(format!("{label}: reads here, OpenSCAD reports {t}")),
            (Ok((shell, warnings)), Some(text), None) => {
                let (a, b) = (ours(&shell), theirs_off(text));
                if a == b {
                    same += 1;
                    eprintln!("  {label}: {} points, {} faces, the same{}", shell.points.len(), a.len(), if warnings.is_empty() { String::new() } else { format!(" (warnings: {})", warnings.join(" | ")) });
                } else {
                    failures.push(format!("{label}: {} faces here, {} in OpenSCAD's export; first differing: {:?}", a.len(), b.len(), a.iter().zip(&b).find(|(x, y)| x != y)));
                }
            }
            (Ok((shell, _)), None, None) => {
                if shell.faces.is_empty() {
                    same += 1;
                    eprintln!("  {label}: empty in both");
                } else {
                    failures.push(format!("{label}: {} faces here, OpenSCAD wrote nothing: {}", shell.faces.len(), log.trim()));
                }
            }
        }
    }
    eprintln!("{} files: {same} the same, {both_fail} an error in both, {} differ", files.len(), failures.len());
    for f in &failures {
        eprintln!("  FAIL {f}");
    }
    assert!(failures.is_empty());
}
