//! Every DXF in OpenSCAD's test corpus and examples (each layer the examples import),
//! read here and imported by OpenSCAD, compared.
//!
//! OpenSCAD writes its import as SVG with `$fn = 720`. Two things limit how closely its
//! vertices can agree with the exact outline: OpenSCAD puts every DXF point on a grid of
//! 1/1024 units (half a cell from where it was, or up to a cell and a half where it takes
//! a neighbouring occupied cell), and SVG export writes six significant digits. So the
//! checks are:
//!
//! - every OpenSCAD vertex lies on our outline, to the grid's snap and the print's
//!   rounding;
//! - at a lattice of sample points, our even-odd fill and OpenSCAD's polygon agree, except
//!   within that tolerance (plus the $fn chord's sagitta) of our outline;
//! - the bounds agree to the same tolerance, and the areas to the band's share.
//!
//! Skips where the clone or OpenSCAD is absent.

use isc_dxf::{Options, Piece, P2};
use std::f64::consts::{PI, TAU};
use std::path::{Path, PathBuf};

const FN: u32 = 720;

fn oracle() -> Option<PathBuf> {
    let p = std::env::var_os("ISC_OPENSCAD").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Program Files\OpenSCAD (Nightly)\openscad.com"));
    p.is_file().then_some(p)
}

fn clone_root() -> Option<PathBuf> {
    let root = std::env::var_os("ISC_OPENSCAD_SRC").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Github\openscad"));
    root.join("tests").join("data").join("dxf").is_dir().then_some(root)
}

struct Case {
    file: PathBuf,
    layer: Option<&'static str>,
    origin: P2,
    scale: f64,
}

impl Case {
    fn label(&self) -> String {
        let mut s = self.file.file_name().unwrap().to_string_lossy().into_owned();
        if let Some(l) = self.layer {
            s += &format!("[{l}]");
        }
        if self.origin != P2::ZERO || self.scale != 1.0 {
            s += &format!(" origin=[{}, {}] scale={}", self.origin.x, self.origin.y, self.scale);
        }
        s
    }

    fn scad(&self) -> String {
        let f = self.file.to_string_lossy().replace('\\', "/");
        let layer = self.layer.map_or(String::new(), |l| format!(", layer = \"{l}\""));
        format!("import(\"{f}\"{layer}, origin = [{}, {}], scale = {}, $fn = {FN});\n", self.origin.x, self.origin.y, self.scale)
    }
}

/// OpenSCAD's contours for a case (empty where it made nothing), cached by the case.
fn theirs(exe: &Path, case: &Case, cache: &Path) -> Vec<Vec<P2>> {
    let key: u64 = case.scad().bytes().fold(1469598103934665603u64, |h, b| (h ^ b as u64).wrapping_mul(1099511628211));
    let svg = cache.join(format!("{key:016x}.svg"));
    let empty = svg.with_extension("empty");
    let fresh = |p: &Path| match (std::fs::metadata(p).and_then(|m| m.modified()), std::fs::metadata(&case.file).and_then(|m| m.modified())) {
        (Ok(a), Ok(b)) => a >= b,
        _ => false,
    };
    if !fresh(&svg) && !fresh(&empty) {
        std::fs::create_dir_all(cache).unwrap();
        let scad = svg.with_extension("scad");
        std::fs::write(&scad, case.scad()).unwrap();
        let out = std::process::Command::new(exe).arg("-o").arg(&svg).arg(&scad).output().unwrap();
        if !svg.exists() {
            std::fs::write(&empty, &out.stderr).unwrap();
        }
    }
    let Ok(text) = std::fs::read_to_string(&svg) else { return Vec::new() };
    let mut out = Vec::new();
    for part in text.split("d=\"").skip(1) {
        let d = part.split('"').next().unwrap();
        let mut cur: Vec<P2> = Vec::new();
        for tok in d.split_whitespace() {
            match tok {
                "M" | "L" => {}
                "z" | "Z" => out.push(std::mem::take(&mut cur)),
                xy => {
                    let (x, y) = xy.split_once(',').unwrap();
                    // SVG's y runs down: OpenSCAD writes -y.
                    cur.push(P2::new(x.parse().unwrap(), -y.parse::<f64>().unwrap()));
                }
            }
        }
        if !cur.is_empty() {
            out.push(cur);
        }
    }
    out
}

// ---- Exact pieces: distance and crossings -------------------------------------------------

fn in_sweep(t: f64, a0: f64, a1: f64) -> bool {
    let (lo, hi) = (a0.min(a1), a0.max(a1));
    let t = lo + (t - lo).rem_euclid(TAU);
    t <= hi
}

/// The distance from p to a piece.
fn dist(p: P2, q: &Piece) -> f64 {
    match *q {
        Piece::Line { a, b } => {
            let ab = b - a;
            let l2 = ab.dot(ab);
            let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
            (p - (a + ab * t)).len()
        }
        Piece::Arc { c, r, a0, a1 } => {
            let d = p - c;
            if in_sweep(d.y.atan2(d.x), a0, a1) {
                (d.len() - r).abs()
            } else {
                (p - q.start()).len().min((p - q.end()).len())
            }
        }
        Piece::Ellipse { t0, t1, .. } => {
            // Dense samples, then a golden-section search around the best.
            let n = 2048;
            let f = |t: f64| (q.eval(t) - p).len();
            let step = (t1 - t0) / n as f64;
            let mut best = (f64::INFINITY, t0);
            for i in 0..=n {
                let t = t0 + step * i as f64;
                let v = f(t);
                if v < best.0 {
                    best = (v, t);
                }
            }
            let (mut lo, mut hi) = (best.1 - step.abs(), best.1 + step.abs());
            let (lo_t, hi_t) = (t0.min(t1), t0.max(t1));
            lo = lo.max(lo_t);
            hi = hi.min(hi_t);
            let g = (5f64.sqrt() - 1.0) / 2.0;
            for _ in 0..80 {
                let (m1, m2) = (hi - g * (hi - lo), lo + g * (hi - lo));
                if f(m1) < f(m2) {
                    hi = m2;
                } else {
                    lo = m1;
                }
            }
            best.0.min(f(0.5 * (lo + hi)))
        }
    }
}

/// Crossings of the ray from p toward +x with a piece.
fn crossings(p: P2, q: &Piece) -> usize {
    match *q {
        Piece::Line { a, b } => {
            if (a.y > p.y) != (b.y > p.y) {
                let x = a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x);
                usize::from(x > p.x)
            } else {
                0
            }
        }
        Piece::Arc { c, r, a0, a1 } => {
            let dy = p.y - c.y;
            if dy.abs() >= r {
                return 0;
            }
            let dx = (r * r - dy * dy).sqrt();
            [-dx, dx].iter().filter(|&&x| c.x + x > p.x && in_sweep(dy.atan2(x), a0, a1)).count()
        }
        Piece::Ellipse { c, major, ratio, t0, t1 } => {
            // In the frame where the ellipse is the unit circle.
            let minor = major.perp() * ratio;
            let to = |v: P2| P2::new(v.dot(major) / major.dot(major), v.dot(minor) / minor.dot(minor));
            let (o, d) = (to(p - c), to(P2::new(1.0, 0.0)));
            let (a, b, cc) = (d.dot(d), 2.0 * o.dot(d), o.dot(o) - 1.0);
            let disc = b * b - 4.0 * a * cc;
            if disc <= 0.0 {
                return 0;
            }
            let s = disc.sqrt();
            [(-b - s) / (2.0 * a), (-b + s) / (2.0 * a)]
                .iter()
                .filter(|&&k| {
                    let u = o + d * k;
                    k > 0.0 && in_sweep(u.y.atan2(u.x), t0, t1)
                })
                .count()
        }
    }
}

/// Twice the signed area a piece sweeps about the origin (Green's theorem).
fn area2(q: &Piece) -> f64 {
    match *q {
        Piece::Line { a, b } => a.cross(b),
        Piece::Arc { c, r, a0, a1 } => c.cross(q.end() - q.start()) + r * r * (a1 - a0),
        Piece::Ellipse { c, major, ratio, t0, t1 } => c.cross(q.end() - q.start()) + major.cross(major.perp() * ratio) * (t1 - t0),
    }
}

/// The even-odd area of contours that do not cross: each contour's area, counted in or
/// out by how many others hold it. None where two contours cross (points along one lie
/// on both sides of another), or where one crosses itself (the sampled area disagrees).
fn exact_area(contours: &[Vec<Piece>], sampled: f64) -> Option<f64> {
    let inside = |p: P2, o: &[Piece]| o.iter().map(|q| crossings(p, q)).sum::<usize>() % 2 == 1;
    let mut total = 0.0;
    for (i, c) in contours.iter().enumerate() {
        let a = c.iter().map(area2).sum::<f64>().abs() / 2.0;
        let probes: Vec<P2> = c.iter().flat_map(|q| (0..16).map(move |k| q.at((k as f64 + 0.37) / 16.0))).collect();
        let mut depth = 0;
        for (j, o) in contours.iter().enumerate() {
            if j == i {
                continue;
            }
            let ins = probes.iter().filter(|&&p| inside(p, o)).count();
            if ins != 0 && ins != probes.len() {
                return None;
            }
            depth += usize::from(ins == probes.len());
        }
        total += if depth % 2 == 0 { a } else { -a };
    }
    ((total - sampled).abs() <= 0.01 * sampled.abs().max(1e-9)).then_some(total)
}

fn inside_ours(p: P2, contours: &[Vec<Piece>]) -> bool {
    contours.iter().flatten().map(|q| crossings(p, q)).sum::<usize>() % 2 == 1
}

fn inside_theirs(p: P2, polys: &[Vec<P2>]) -> bool {
    let mut n = 0;
    for poly in polys {
        for i in 0..poly.len() {
            n += crossings(p, &Piece::Line { a: poly[i], b: poly[(i + 1) % poly.len()] });
        }
    }
    n % 2 == 1
}

fn cases(root: &Path) -> Vec<Case> {
    let mut out = Vec::new();
    let dir = root.join("tests").join("data").join("dxf");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "dxf")).collect();
    files.sort();
    for f in files {
        out.push(Case { file: f, layer: None, origin: P2::ZERO, scale: 1.0 });
    }
    let ex = root.join("examples").join("Old");
    let layers: &[(&str, &[&str])] = &[
        ("example007.dxf", &["cutout1", "cutout2", "dorn"]),
        ("example008.dxf", &["G", "E", "B", "X"]),
        ("example009.dxf", &["body", "plate", "fan_top", "fan_side"]),
        ("example013.dxf", &[]),
    ];
    for (f, ls) in layers {
        out.push(Case { file: ex.join(f), layer: None, origin: P2::ZERO, scale: 1.0 });
        for l in *ls {
            out.push(Case { file: ex.join(f), layer: Some(l), origin: P2::ZERO, scale: 1.0 });
        }
    }
    // As the examples move and scale them, and a few more.
    out.push(Case { file: ex.join("example009.dxf"), layer: Some("fan_side"), origin: P2::new(0.0, -40.0), scale: 1.0 });
    out.push(Case { file: ex.join("example009.dxf"), layer: Some("body"), origin: P2::ZERO, scale: 2.0 });
    out.push(Case { file: dir.join("arc.dxf"), layer: None, origin: P2::new(10.0, 5.0), scale: 0.5 });
    out.push(Case { file: dir.join("transform-insert.dxf"), layer: None, origin: P2::new(-3.0, 7.0), scale: 3.0 });
    out
}

#[test]
fn imports_agree_with_openscad() {
    let (Some(exe), Some(root)) = (oracle(), clone_root()) else {
        eprintln!("skipped: no OpenSCAD or no clone");
        return;
    };
    let cache = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("target-oracle").join("dxf");
    let cases = cases(&root);
    let theirs: Vec<Vec<Vec<P2>>> = std::thread::scope(|s| {
        let handles: Vec<_> = cases.iter().map(|c| s.spawn(|| theirs(&exe, c, &cache))).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let grid = isc_dxf::GRID;
    let (mut worst, mut worst_at) = (0.0f64, String::new());
    let mut vertices = 0;
    let mut failures = Vec::new();
    let mut compared = 0;
    let mut worst_area = 0.0f64;
    for (case, polys) in cases.iter().zip(&theirs) {
        let shown = case.file.file_name().unwrap().to_string_lossy().into_owned();
        let d = isc_dxf::read_file(&case.file, &shown, &Options { layer: case.layer, origin: case.origin, scale: case.scale }).unwrap();
        let ellipse_moved = d.notes.iter().any(|n| n.contains("ELLIPSE"));
        let contours: Vec<Vec<Piece>> = d.loops.iter().filter(|l| !l.is_flat()).map(|l| l.contour()).collect();
        let label = case.label();
        if ellipse_moved {
            eprintln!("  {label}: an ELLIPSE moved or scaled; OpenSCAD distorts it, not compared");
            continue;
        }
        compared += 1;
        if polys.is_empty() || contours.is_empty() {
            if polys.is_empty() != contours.is_empty() {
                failures.push(format!("{label}: OpenSCAD made {} contours, we made {}", polys.len(), contours.len()));
            } else {
                eprintln!("  {label}: empty in both");
            }
            continue;
        }
        let pieces: Vec<&Piece> = contours.iter().flatten().collect();
        let (lo, hi) = d.bounds().unwrap();
        let size = (hi.x - lo.x).max(hi.y - lo.y);
        // Six significant digits of the largest coordinate, and the snap.
        let mag = lo.x.abs().max(lo.y.abs()).max(hi.x.abs()).max(hi.y.abs());
        let print = 0.5 * 10f64.powi(mag.log10().floor() as i32 - 5) * 2f64.sqrt();
        let snap = 1.5 * grid * 2f64.sqrt();
        let tol = snap + print;
        let r_max = pieces
            .iter()
            .map(|p| match p {
                Piece::Arc { r, .. } => *r,
                Piece::Ellipse { major, .. } => major.len(),
                Piece::Line { .. } => 0.0,
            })
            .fold(0.0, f64::max);
        let sagitta = r_max * (1.0 - (PI / FN as f64).cos());
        // Vertices on the outline.
        let mut case_worst = 0.0f64;
        for v in polys.iter().flatten() {
            let e = pieces.iter().map(|q| dist(*v, q)).fold(f64::INFINITY, f64::min);
            vertices += 1;
            case_worst = case_worst.max(e);
            if e > worst {
                worst = e;
                worst_at = format!("{label} at ({}, {})", v.x, v.y);
            }
        }
        if case_worst > tol {
            failures.push(format!("{label}: a vertex lies {case_worst:.3e} from the outline (tolerance {tol:.3e})"));
        }
        // Bounds.
        let (mut tlo, mut thi) = (P2::new(f64::INFINITY, f64::INFINITY), P2::new(f64::NEG_INFINITY, f64::NEG_INFINITY));
        for v in polys.iter().flatten() {
            tlo = P2::new(tlo.x.min(v.x), tlo.y.min(v.y));
            thi = P2::new(thi.x.max(v.x), thi.y.max(v.y));
        }
        let db = [lo.x - tlo.x, lo.y - tlo.y, hi.x - thi.x, hi.y - thi.y].iter().fold(0.0f64, |m, x| m.max(x.abs()));
        if db > tol + sagitta {
            failures.push(format!("{label}: bounds differ by {db:.3e} ({lo:?} {hi:?} vs {tlo:?} {thi:?})"));
        }
        // Fill at a lattice of points, offset by irrational steps so none sits on a vertex.
        let n = 300;
        let band = tol + sagitta;
        let (mut ours_in, mut theirs_in, mut off) = (0usize, 0usize, 0usize);
        let cell = P2::new((hi.x - lo.x) / n as f64, (hi.y - lo.y) / n as f64);
        for i in 0..n {
            for j in 0..n {
                let p = P2::new(lo.x + cell.x * (i as f64 + 0.5 + 0.1 * 2f64.sqrt()), lo.y + cell.y * (j as f64 + 0.5 + 0.1 * 3f64.sqrt()));
                let (a, b) = (inside_ours(p, &contours), inside_theirs(p, polys));
                ours_in += a as usize;
                theirs_in += b as usize;
                if a != b {
                    let e = pieces.iter().map(|q| dist(p, q)).fold(f64::INFINITY, f64::min);
                    if e > band {
                        off += 1;
                    }
                }
            }
        }
        if off > 0 {
            failures.push(format!("{label}: the fills differ at {off} sample points farther than {band:.2e} from the outline"));
        }
        let shoelace: f64 = polys.iter().map(|p| (0..p.len()).map(|i| p[i].cross(p[(i + 1) % p.len()])).sum::<f64>() / 2.0).sum::<f64>().abs();
        let area_cell = cell.x * cell.y;
        let (sampled_ours, sampled_theirs) = (ours_in as f64 * area_cell, theirs_in as f64 * area_cell);
        let area = match exact_area(&contours, sampled_ours) {
            Some(a) => {
                // OpenSCAD's chords cut the circles short by about 2 pi^2 / (3 n^2) of
                // their area, and the snap moves the outline by half a cell.
                let perimeter: f64 = pieces.iter().map(|q| (0..64).map(|k| (q.at((k + 1) as f64 / 64.0) - q.at(k as f64 / 64.0)).len()).sum::<f64>()).sum();
                let allowed = a.abs() * 2.0 * PI * PI / (3.0 * (FN * FN) as f64) + perimeter * grid;
                if (a - shoelace).abs() > allowed {
                    failures.push(format!("{label}: area {a} against OpenSCAD's {shoelace} (allowed {allowed:.2e})"));
                }
                worst_area = worst_area.max((a - shoelace).abs() / a.abs());
                format!("{a:.6} exact")
            }
            None => format!("{sampled_ours:.6} sampled (contours cross)"),
        };
        eprintln!(
            "  {label}: {} contours, {} vertices, worst {case_worst:.2e} ({:.2} grid cells, {:.1e} of the size); area {area}, OpenSCAD {shoelace:.6} (sampled {sampled_ours:.4} vs {sampled_theirs:.4})",
            contours.len(),
            polys.iter().map(Vec::len).sum::<usize>(),
            case_worst / grid,
            case_worst / size,
        );
    }
    eprintln!("{} cases ({compared} compared), {vertices} OpenSCAD vertices; worst vertex distance {worst:.3e} ({:.2} grid cells) at {worst_at}; worst relative area difference {worst_area:.2e}", cases.len(), worst / grid);
    for f in &failures {
        eprintln!("  FAIL {f}");
    }
    assert!(failures.is_empty(), "{} cases differ", failures.len());
}
