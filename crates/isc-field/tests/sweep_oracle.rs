//! Twisted and scaled extrusions and partial revolves against OpenSCAD's own.
//!
//! For each call, OpenSCAD's .csg is lowered here (so its argument reading is exercised),
//! and OpenSCAD's mesh exported as OFF at a coarse and a fine slicing. OpenSCAD's vertices
//! are the 2D shape's vertices (or its `$fn` polygon's, which lie on the circle) under the
//! slice's own map, so they lie on the continuous surface: |sd| there is the export's six
//! digits, at any slicing; a wrong twist direction, scale order, center, start or sweep
//! direction puts them far off. The faces' centroids lie off the surface by the slicing
//! error, which shrinks as the slices grow. And at points away from the surface (farther
//! than the slicing error, by the field, which never reads more than the distance) the
//! side agrees with the winding number of OpenSCAD's fine mesh.
//!
//! Skips where OpenSCAD is absent.

use isc_field::import::{read_off, triangles};
use isc_field::solid::{Polyhedron, Solid};
use isc_field::{Options, V3};
use std::path::{Path, PathBuf};

fn oracle() -> Option<PathBuf> {
    let p = std::env::var_os("ISC_OPENSCAD").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Program Files\OpenSCAD (Nightly)\openscad.com"));
    p.is_file().then_some(p)
}

fn cache_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("target-oracle").join("sweep")
}

/// OpenSCAD's output for `scad` as `ext`, cached by the source text.
fn run(exe: &Path, scad: &str, ext: &str) -> String {
    let key: u64 = scad.bytes().fold(1469598103934665603u64, |h, b| (h ^ b as u64).wrapping_mul(1099511628211));
    let dir = cache_dir();
    let out = dir.join(format!("{key:016x}.{ext}"));
    if !out.is_file() {
        std::fs::create_dir_all(&dir).unwrap();
        let src = out.with_extension(format!("{ext}.scad"));
        std::fs::write(&src, scad).unwrap();
        let r = std::process::Command::new(exe).arg("-o").arg(&out).arg(&src).output().unwrap();
        assert!(out.is_file(), "OpenSCAD wrote no {ext} for {scad}:\n{}", String::from_utf8_lossy(&r.stderr));
    }
    std::fs::read_to_string(&out).unwrap()
}

fn mesh(exe: &Path, scad: &str) -> Polyhedron {
    let (shell, _) = read_off(run(exe, scad, "off").as_bytes(), "oracle.off").unwrap();
    let tris = shell.faces.iter().flat_map(|f| triangles(&shell.points, f)).collect();
    Polyhedron::new(shell.points, tris)
}

fn par_map<T: Sync, R: Send>(xs: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let n = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = xs.len().div_ceil(n).max(1);
    std::thread::scope(|s| {
        let hs: Vec<_> = xs.chunks(chunk).map(|c| s.spawn(|| c.iter().map(&f).collect::<Vec<R>>())).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

struct Case {
    label: &'static str,
    /// The call, with `SLICES` and `FN` to fill in.
    call: &'static str,
}

const CASES: &[Case] = &[
    Case { label: "twist 90, scale 0.5, centered square", call: "linear_extrude(height = 10, twist = 90, scale = 0.5, slices = SLICES) square(4, center = true);" },
    Case { label: "twist -200, scale [1.5, 0.4], offset rectangle", call: "linear_extrude(height = 10, twist = -200, scale = [1.5, 0.4], slices = SLICES) translate([1, 0]) square([3, 2]);" },
    Case { label: "two turns, centered, off-axis circle", call: "linear_extrude(height = 8, center = true, twist = 720, slices = SLICES, $fn = FN) translate([2, 0]) circle(1);" },
    Case { label: "scale to an apex", call: "linear_extrude(height = 6, scale = 0, slices = SLICES, $fn = FN) circle(3);" },
    Case { label: "scale [0.3, 2], no twist", call: "linear_extrude(height = 5, scale = [0.3, 2], slices = SLICES) polygon([[-2, -1], [2, -1.5], [1, 2], [-1, 1]]);" },
    Case { label: "slanted v, twist 45", call: "linear_extrude(height = 5, v = [0.5, 0.2, 1], twist = 45, slices = SLICES) square(2);" },
    Case { label: "revolve 90", call: "rotate_extrude(angle = 90, $fn = FN) square([2, 3]);" },
    Case { label: "revolve -135 from 30, torus", call: "rotate_extrude(angle = -135, start = 30, $fn = FN) translate([3, 0]) circle(1, $fn = FN);" },
    Case { label: "revolve 270, ring with a hole", call: "rotate_extrude(angle = 270, $fn = FN) polygon([[1, -2], [4, -2], [4, 2], [1, 2], [2, -1], [3, -1], [3, 1], [2, 1]], [[0, 1, 2, 3], [4, 5, 6, 7]]);" },
    Case { label: "revolve 100, from the negative side", call: "rotate_extrude(angle = 100, $fn = FN) translate([-3, 0]) square([1, 2], center = true);" },
    Case { label: "revolve 10, square on the axis", call: "rotate_extrude(angle = 10, $fn = FN) square([2, 3]);" },
    Case { label: "revolve 200 from 300", call: "rotate_extrude(angle = 200, start = 300, $fn = FN) translate([1, 0]) square([2, 1]);" },
];

#[test]
fn sweeps_match_openscad() {
    let Some(exe) = oracle() else {
        eprintln!("skipped: no OpenSCAD");
        return;
    };
    for case in CASES {
        let at = |slices: u32, fragments: u32| case.call.replace("SLICES", &slices.to_string()).replace("FN", &fragments.to_string());
        let ours = isc_field::read(&run(&exe, &at(400, 180), "csg"), &Options::default()).unwrap_or_else(|e| panic!("{}: {e}", case.label)).solid;
        assert!(matches!(strip(&ours), Solid::Twist(_) | Solid::Sector(_)), "{}: lowered to {ours:?}", case.label);
        let b = ours.bounds();
        let scale = b.size().len();
        let mut fine = (0.0, 0.0);
        let mut line = format!("{}:", case.label);
        for (slices, fragments) in [(40, 36), (400, 180)] {
            let m = mesh(&exe, &at(slices, fragments));
            let vertex = par_map(&m.points, |&p| ours.sd(p).abs()).into_iter().fold(0.0, f64::max);
            let centroids: Vec<V3> = m.tris.iter().map(|t| (m.points[t[0] as usize] + m.points[t[1] as usize] + m.points[t[2] as usize]) * (1.0 / 3.0)).collect();
            let face = par_map(&centroids, |&p| ours.sd(p).abs()).into_iter().fold(0.0, f64::max);
            line += &format!(" slices {slices} / $fn {fragments}: vertices {vertex:.1e}, centroids {face:.1e};");
            // Six significant digits of coordinates up to the model's size.
            assert!(vertex <= 2e-5 * scale, "{}: an OpenSCAD vertex lies {vertex} off the surface", case.label);
            fine = (vertex, face);
        }
        // The side at points farther from the surface than the fine slicing's error.
        let m = mesh(&exe, &at(400, 180));
        let band = 4.0 * fine.1 + 4e-5 * scale;
        let bb = b.grow(scale * 0.1);
        let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ case.label.len() as u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let pts: Vec<V3> = (0..1500).map(|_| bb.min + V3::new(next() * bb.size().x, next() * bb.size().y, next() * bb.size().z)).collect();
        let sides = par_map(&pts, |&p| {
            let v = ours.sd(p);
            (v.abs() > band).then(|| (v < 0.0, m.sd(p) < 0.0))
        });
        let (mut compared, mut inside) = (0, 0);
        for (p, s) in pts.iter().zip(sides) {
            if let Some((a, o)) = s {
                assert_eq!(a, o, "{}: at {p:?} ImpliSCAD says inside = {a}, OpenSCAD's mesh {o}", case.label);
                compared += 1;
                inside += a as usize;
            }
        }
        eprintln!("{line} {compared} points agree in side ({inside} inside)");
        assert!(compared > 500 && inside > 20, "{}: {compared} compared, {inside} inside", case.label);
    }
}

fn strip(s: &Solid) -> &Solid {
    match s {
        Solid::Transform(t) => strip(&t.child),
        other => other,
    }
}
