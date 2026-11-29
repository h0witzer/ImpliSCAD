//! The sweeps against brute force: the true continuous surface sampled densely and the
//! nearest sample refined, at points inside and out. |sd| never exceeds the true distance,
//! the sign agrees, and a partial revolve of an exact shape reads the true distance.
//!
//! The surfaces here are built from OpenSCAD's conventions written out independently of
//! the field: a twisted slice is D(t) R(-twist t) S, a revolve puts (x, z) at
//! (x cos a, x sin a, z) for a from start to start + angle.

use super::*;
use crate::solid::Solid;
use crate::Options;
use std::f64::consts::TAU;

type Curve = Box<dyn Fn(f64) -> V2>;

/// The shape's boundary as curves on [0, 1] (each leaf's boundary: the test shapes are ones
/// where every leaf's boundary is the shape's).
fn curves(s: &Shape2) -> Vec<Curve> {
    match s {
        Shape2::Circle { r } => {
            let r = *r;
            vec![Box::new(move |t| V2::new(r * (TAU * t).cos(), r * (TAU * t).sin()))]
        }
        Shape2::Rect { half } => {
            let h = *half;
            let c = [V2::new(-h.x, -h.y), V2::new(h.x, -h.y), V2::new(h.x, h.y), V2::new(-h.x, h.y)];
            (0..4).map(|i| -> Curve { let (a, b) = (c[i], c[(i + 1) % 4]); Box::new(move |t| a + (b - a) * t) }).collect()
        }
        Shape2::Polygon(p) => p.edges().map(|(a, b)| -> Curve { Box::new(move |t| a + (b - a) * t) }).collect(),
        Shape2::Outline(o) => o.pieces.iter().map(|&q| -> Curve { Box::new(move |t| q.at(t)) }).collect(),
        Shape2::Transform(t) => {
            let m = t.to_parent;
            curves(&t.child).into_iter().map(|c| -> Curve { Box::new(move |s| m.apply(c(s))) }).collect()
        }
        Shape2::Union(u) => u.kids.iter().flat_map(curves).collect(),
        Shape2::Difference(d) => {
            let mut v = curves(&d.0);
            v.extend(curves(&d.1));
            v
        }
        other => panic!("no curves for {other:?}"),
    }
}

/// A surface given as points X(i, t, s) of curve i, (t, s) in [0, 1]^2, and the parts of
/// the boundary that are planar regions (distance and whether p projects into them).
struct Surface {
    point: Box<dyn Fn(usize, f64, f64) -> V3>,
    n: usize,
    grid: Vec<(usize, f64, f64, V3)>,
}

impl Surface {
    fn new(point: Box<dyn Fn(usize, f64, f64) -> V3>, n: usize, nt: usize, ns: usize) -> Surface {
        let mut grid = Vec::new();
        for i in 0..n {
            for a in 0..=nt {
                for b in 0..=ns {
                    let (t, s) = (a as f64 / nt as f64, b as f64 / ns as f64);
                    grid.push((i, t, s, point(i, t, s)));
                }
            }
        }
        Surface { point, n, grid }
    }

    /// The distance from p to the surface: the nearest few samples of each curve's sheet
    /// (samples of one sheet can coincide, on the axis), each refined by a pattern search on
    /// (t, s).
    fn dist(&self, p: V3, dt: f64, ds: f64) -> f64 {
        let mut best: Vec<Vec<(f64, usize, f64, f64)>> = vec![Vec::new(); self.n];
        for &(i, t, s, x) in &self.grid {
            let d = (x - p).len();
            let b = &mut best[i];
            // Not the same point again at another t: where the sheet meets the axis its
            // samples coincide. (The same point at another s is kept: a closed curve's ends,
            // each refined toward its own side.)
            if (b.len() < 4 || d < b[b.len() - 1].0) && !b.iter().any(|c| c.0 == d && c.2 != t) {
                b.push((d, i, t, s));
                b.sort_by(|a, b| a.0.total_cmp(&b.0));
                b.truncate(4);
            }
        }
        let mut out = f64::INFINITY;
        for &(d0, i, t0, s0) in best.iter().flatten() {
            let (mut t, mut s, mut d) = (t0, s0, d0);
            let (mut st, mut ss) = (dt, ds);
            while st > 1e-13 || ss > 1e-13 {
                let mut moved = false;
                for (a, b) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                    let (tt, s2) = ((t + a * st).clamp(0.0, 1.0), (s + b * ss).clamp(0.0, 1.0));
                    let dd = ((self.point)(i, tt, s2) - p).len();
                    if dd < d {
                        (t, s, d) = (tt, s2, dd);
                        moved = true;
                    }
                }
                if !moved {
                    st *= 0.5;
                    ss *= 0.5;
                }
            }
            out = out.min(d);
        }
        out
    }
}

fn rng(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed | 1;
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Points through the solid's box grown by a fifth, and points just off sampled surface
/// points.
fn points(b: Aabb, surf: &Surface, n: usize, seed: u64) -> Vec<V3> {
    let mut next = rng(seed);
    let bb = b.grow(b.size().len() * 0.2);
    let mut out: Vec<V3> = (0..n).map(|_| bb.min + V3::new(next() * bb.size().x, next() * bb.size().y, next() * bb.size().z)).collect();
    let scale = b.size().len();
    for _ in 0..n / 2 {
        let k = (next() * surf.grid.len() as f64) as usize % surf.grid.len();
        let x = surf.grid[k].3;
        let off = V3::new(next() - 0.5, next() - 0.5, next() - 0.5) * (scale * 0.05 * next());
        out.push(x + off);
    }
    out
}

fn single(src: &str) -> Solid {
    crate::read(src, &Options::default()).unwrap().solid
}

/// M(t) u for OpenSCAD's slice: rotate by -twist t, then scale.
fn slice(twist: f64, scale: V2, t: f64, u: V2) -> V2 {
    let a = -twist.to_radians() * t;
    let (s, c) = a.sin_cos();
    let r = V2::new(c * u.x - s * u.y, s * u.x + c * u.y);
    V2::new(r.x * (1.0 + (scale.x - 1.0) * t), r.y * (1.0 + (scale.y - 1.0) * t))
}

fn unslice(twist: f64, scale: V2, t: f64, q: V2) -> Option<V2> {
    let (sx, sy) = (1.0 + (scale.x - 1.0) * t, 1.0 + (scale.y - 1.0) * t);
    if sx == 0.0 || sy == 0.0 {
        return None;
    }
    let w = V2::new(q.x / sx, q.y / sy);
    let a = twist.to_radians() * t;
    let (s, c) = a.sin_cos();
    Some(V2::new(c * w.x - s * w.y, s * w.x + c * w.y))
}

struct Stats {
    n: usize,
    worst_over: f64,
    min_ratio: f64,
    sum_ratio: f64,
}

/// Checks a twisted or scaled extrusion against brute force; returns its stats.
fn check_twist(t: &Twist, label: &str) -> Stats {
    let cs = curves(&t.shape);
    let n = cs.len();
    let (h, tw, sc) = (t.h, t.twist, t.scale);
    let turns = (tw / 360.0).abs();
    let nt = 120 + (200.0 * turns) as usize;
    let surf = Surface::new(Box::new(move |i, tt, s| { let c = slice(tw, sc, tt, cs[i](s)); V3::new(c.x, c.y, tt * h) }), n, nt, 48);
    let b = t.bounds();
    let scale = b.size().len();
    let pts = points(b, &surf, 300, 0x5eed ^ (label.len() as u64 * 7919));
    let mut st = Stats { n: 0, worst_over: 0.0, min_ratio: f64::INFINITY, sum_ratio: 0.0 };
    for p in pts {
        let tt = p.z / h;
        let inside = (0.0..=1.0).contains(&tt) && unslice(tw, sc, tt, V2::new(p.x, p.y)).is_some_and(|u| t.shape.sd(u) < 0.0);
        let mut d = surf.dist(p, 1.0 / nt as f64, 1.0 / 48.0);
        for (z, tc) in [(0.0, 0.0), (h, 1.0)] {
            if let Some(u) = unslice(tw, sc, tc, V2::new(p.x, p.y)) {
                if t.shape.sd(u) < 0.0 {
                    d = d.min((p.z - z).abs());
                }
            }
        }
        if d < 1e-7 * scale {
            continue;
        }
        let truth = if inside { -d } else { d };
        let v = t.sd(p);
        assert_eq!(v < 0.0, inside, "{label}: the sign at {p:?}: field {v}, true {truth}");
        st.worst_over = st.worst_over.max(v.abs() - d);
        assert!(v.abs() <= d + 1e-9 * scale, "{label}: |field| {v} exceeds the true distance {d} at {p:?}");
        let r = v.abs() / d;
        st.min_ratio = st.min_ratio.min(r);
        st.sum_ratio += r;
        st.n += 1;
    }
    eprintln!("{label}: {} points, L = {:.3}, |field| / distance: least {:.3}, mean {:.3}; worst excess {:.1e}", st.n, t.map.lip, st.min_ratio, st.sum_ratio / st.n as f64, st.worst_over);
    st
}

fn twist_of(s: &Solid) -> &Twist {
    match s {
        Solid::Twist(t) => t,
        Solid::Transform(t) => twist_of(&t.child),
        other => panic!("not a twist: {other:?}"),
    }
}

fn sector_of(s: &Solid) -> &Sector {
    match s {
        Solid::Sector(t) => t,
        Solid::Transform(t) => sector_of(&t.child),
        other => panic!("not a sector: {other:?}"),
    }
}

#[test]
fn twists_and_scales_are_bounds() {
    let cases = [
        ("scale 0.5, no twist", "linear_extrude(height = 10, scale = 0.5) multmatrix([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) square(size = [3, 2]);"),
        ("twist 0, scale [1, 1.5]", "linear_extrude(height = 6, twist = 0, scale = [1, 1.5]) square(size = [3, 2], center = true);"),
        ("small twist", "linear_extrude(height = 10, twist = 30) square(size = [4, 4], center = true);"),
        ("three turns", "linear_extrude(height = 20, twist = 1080) multmatrix([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) square(size = [2, 1]);"),
        ("negative twist", "linear_extrude(height = 8, twist = -120) polygon(points = [[0, 0], [4, 0], [1, 3]]);"),
        ("cone to an apex", "linear_extrude(height = 5, scale = 0) circle(r = 2);"),
        ("pyramid twisted to an apex", "linear_extrude(height = 5, twist = 90, scale = 0) square(size = [3, 3], center = true);"),
        ("nonuniform scale and twist", "linear_extrude(height = 8, twist = 45, scale = [2, 0.5]) square(size = [3, 2], center = true);"),
        ("nonuniform growing", "linear_extrude(height = 4, scale = [0.3, 3]) circle(r = 1.5);"),
        ("polygon with a hole", "linear_extrude(height = 6, twist = 60, scale = 0.7) polygon(points = [[-3, -3], [3, -3], [3, 3], [-3, 3], [-1, -1], [1, -1], [1, 1], [-1, 1]], paths = [[0, 1, 2, 3], [4, 5, 6, 7]]);"),
        ("disc minus a disc", "linear_extrude(height = 5, twist = 200) difference() { circle(r = 3); multmatrix([[1, 0, 0, 1], [0, 1, 0, 0.5], [0, 0, 1, 0], [0, 0, 0, 1]]) circle(r = 1); }"),
    ];
    for (label, src) in cases {
        let s = single(src);
        assert!(!s.exact(), "{label}: a twisted or scaled extrusion is a bound");
        check_twist(twist_of(&s), label);
    }
}

#[test]
fn twisted_outline_ring() {
    // An even-odd ring of two full circles, off the axis.
    let o = crate::solid::Outline::with_fill(
        vec![Piece::Arc { c: V2::new(1.5, 0.5), r: 2.0, a0: 0.0, a1: TAU }, Piece::Arc { c: V2::new(1.5, 0.5), r: 1.0, a0: 0.0, a1: TAU }],
        crate::solid::Fill::EvenOdd,
    );
    let t = Twist::new(Shape2::Outline(Box::new(o)), 6.0, 90.0, V2::new(0.6, 0.6)).unwrap();
    check_twist(&t, "twisted outline ring (even-odd)");
}

#[test]
fn plain_extrudes_are_unchanged() {
    // No twist and a scale of 1 keep the prism, exact.
    for src in ["linear_extrude(height = 5) square(size = [2, 3]);", "linear_extrude(height = 5, twist = 0, scale = 1) square(size = [2, 3]);", "linear_extrude(height = 5, scale = [1, 1]) circle(r = 1);"] {
        assert!(matches!(single(src), Solid::Extrude { .. }), "{src}");
    }
    // One zero scale component is refused, not approximated.
    let e = crate::read("linear_extrude(height = 5, scale = [1, 0]) square(size = [2, 3]);", &Options::default()).unwrap_err();
    assert!(e.contains("segment"), "{e}");
}

#[test]
fn centered_and_slanted() {
    let up = single("linear_extrude(height = 10, twist = 90, scale = 0.5) square(size = [2, 3]);");
    let c = single("linear_extrude(height = 10, center = true, twist = 90, scale = 0.5) square(size = [2, 3]);");
    let mut next = rng(7);
    for _ in 0..200 {
        let p = V3::new(next() * 8.0 - 4.0, next() * 8.0 - 4.0, next() * 14.0 - 7.0);
        assert!((c.sd(p) - up.sd(p + V3::new(0.0, 0.0, 5.0))).abs() < 1e-12);
    }
    // Along v = (1, 0, 1) / sqrt 2 with height sqrt 2: the slice at z moves by z in x.
    let v = single("linear_extrude(height = 1.4142135623730951, v = [0.7071067811865475, 0, 0.7071067811865475], twist = 45) square(size = [2, 2], center = true);");
    let w = single("linear_extrude(height = 1, twist = 45) square(size = [2, 2], center = true);");
    for _ in 0..200 {
        let p = V3::new(next() * 4.0 - 2.0, next() * 4.0 - 2.0, next() * 1.4 - 0.2);
        let q = V3::new(p.x - p.z, p.y, p.z);
        assert_eq!(v.inside(p), w.inside(q), "{p:?}");
    }
}

/// Checks a partial revolve against brute force; returns the worst |field - true| where
/// exact (and asserts the bound everywhere).
fn check_sector(sc: &Sector, label: &str) -> f64 {
    let cs = curves(&sc.shape);
    let n = cs.len();
    let a0 = if sc.angle >= 0.0 { sc.start } else { sc.start + sc.angle };
    let sweep = sc.angle.abs();
    let (a0r, swr) = (a0.to_radians(), sweep.to_radians());
    let nt = 60 + (sweep / 2.0) as usize;
    let surf = Surface::new(Box::new(move |i, t, s| { let c = cs[i](s); let a = a0r + swr * t; V3::new(c.x * a.cos(), c.x * a.sin(), c.y) }), n, nt, 48);
    let b = sc.bounds();
    let scale = b.size().len();
    let exact = sc.shape.exact();
    let pts = points(b, &surf, 300, 0xa11e ^ (label.len() as u64 * 104729));
    let mut worst = 0.0f64;
    let mut count = 0;
    for p in pts {
        let rho = p.x.hypot(p.y);
        let az = (p.y.atan2(p.x).to_degrees() - a0).rem_euclid(360.0);
        let in_wedge = rho == 0.0 || az <= sweep;
        let inside = in_wedge && sc.shape.sd(V2::new(rho, p.z)) < 0.0;
        let mut d = surf.dist(p, 1.0 / nt as f64, 1.0 / 48.0);
        for a in [a0, a0 + sweep] {
            let u = V2::new(a.to_radians().cos(), a.to_radians().sin());
            let (x, y) = (p.x * u.x + p.y * u.y, u.x * p.y - u.y * p.x);
            if sc.shape.sd(V2::new(x, p.z)) < 0.0 {
                d = d.min(y.abs());
            }
        }
        if d < 1e-7 * scale {
            continue;
        }
        let truth = if inside { -d } else { d };
        let v = sc.sd(p);
        assert_eq!(v < 0.0, inside, "{label}: the sign at {p:?}: field {v}, true {truth}");
        assert!(v.abs() <= d + 1e-9 * scale, "{label}: |field| {v} exceeds the true distance {d} at {p:?}");
        if exact && (v - truth).abs() > worst {
            worst = (v - truth).abs();
            if worst > 1e-9 * scale {
                eprintln!("  at {p:?}: field {v}, true {truth}");
            }
        }
        count += 1;
    }
    eprintln!("{label}: {count} points, exact: {exact}, worst |field - true| {worst:.1e}");
    if exact {
        assert!(worst <= 1e-9 * scale, "{label}: the field is {worst} off the true distance");
    }
    worst
}

#[test]
fn partial_revolves_are_exact() {
    let ring = "polygon(points = [[1, -2], [4, -2], [4, 2], [1, 2], [2, -1], [3, -1], [3, 1], [2, 1]], paths = [[0, 1, 2, 3], [4, 5, 6, 7]])";
    let cases = [
        ("10 degrees, square on the axis", "rotate_extrude(angle = 10) square(size = [2, 3]);".to_string()),
        ("90 degrees, torus", "rotate_extrude(angle = 90) multmatrix([[1, 0, 0, 3], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) circle(r = 1);".to_string()),
        ("180 degrees from 30, square on the axis", "rotate_extrude(angle = 180, start = 30) square(size = [2, 3]);".to_string()),
        ("270 degrees, square on the axis", "rotate_extrude(angle = 270) square(size = [2, 3]);".to_string()),
        ("270 degrees, ring with a hole", format!("rotate_extrude(angle = 270) {ring};")),
        ("-90 degrees from 45, triangle at the axis", "rotate_extrude(angle = -90, start = 45) polygon(points = [[0, 0], [3, 1], [1, 3]]);".to_string()),
        ("-250 degrees, torus", "rotate_extrude(angle = -250, start = 10) multmatrix([[1, 0, 0, 2.5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) circle(r = 1);".to_string()),
        ("100 degrees, mirrored from the negative side", "rotate_extrude(angle = 100) multmatrix([[1, 0, 0, -3], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) square(size = [1, 2], center = true);".to_string()),
        ("350 degrees, disc touching the axis", "rotate_extrude(angle = 350) multmatrix([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) circle(r = 1);".to_string()),
        ("45 degrees, a union (a bound)", "rotate_extrude(angle = 45) union() { square(size = [2, 1]); multmatrix([[1, 0, 0, 1], [0, 1, 0, 2.2], [0, 0, 1, 0], [0, 0, 0, 1]]) circle(r = 0.8); }".to_string()),
    ];
    for (label, src) in &cases {
        let s = single(src);
        let sc = sector_of(&s);
        assert_eq!(s.exact(), sc.shape.exact(), "{label}");
        check_sector(sc, label);
    }
    // An even-odd outline ring off the axis.
    let o = crate::solid::Outline::with_fill(
        vec![Piece::Arc { c: V2::new(3.0, 0.5), r: 1.5, a0: 0.0, a1: TAU }, Piece::Arc { c: V2::new(3.0, 0.5), r: 0.7, a0: 0.0, a1: TAU }],
        crate::solid::Fill::EvenOdd,
    );
    check_sector(&Sector::new(Shape2::Outline(Box::new(o)), 20.0, 200.0), "200 degrees, outline ring (even-odd)");
}

#[test]
fn full_turns_are_unchanged() {
    for src in ["rotate_extrude() square(size = [2, 3]);", "rotate_extrude(angle = 360) square(size = [2, 3]);", "rotate_extrude(angle = -360) square(size = [2, 3]);", "rotate_extrude(angle = 720, start = 10) square(size = [2, 3]);"] {
        assert!(matches!(single(src), Solid::Revolve(_)), "{src}");
    }
    assert!(matches!(single("rotate_extrude(angle = 0) square(size = [2, 3]);"), Solid::Empty));
    // Without an angle the sweep starts at 180; with one, at 0.
    let s = single("rotate_extrude(angle = 90) square(size = [2, 3]);");
    assert!(s.inside(V3::new(1.0, 1.0, 1.0)) && !s.inside(V3::new(-1.0, 1.0, 1.0)));
    let s = single("rotate_extrude(angle = 90, start = 90) square(size = [2, 3]);");
    assert!(s.inside(V3::new(-1.0, 1.0, 1.0)) && !s.inside(V3::new(1.0, 1.0, 1.0)));
    let s = single("rotate_extrude(angle = -90) square(size = [2, 3]);");
    assert!(s.inside(V3::new(1.0, -1.0, 1.0)) && !s.inside(V3::new(1.0, 1.0, 1.0)));
}

#[test]
fn surfaces_at_exact_zeros() {
    // A quarter: the cap at 0 degrees, its edge, the axis.
    let s = single("rotate_extrude(angle = 90) square(size = [2, 3]);");
    for p in [V3::new(1.0, 0.0, 1.5), V3::new(0.0, 1.0, 1.5), V3::new(2.0, 0.0, 1.5), V3::new(0.0, 0.0, 1.5), V3::new(0.0, 0.0, 3.0)] {
        assert_eq!(s.sd(p), 0.0, "{p:?}");
        assert!(s.inside(p), "{p:?} belongs to the solid");
        assert!(!s.surface_normals(p).is_empty(), "{p:?}");
    }
    assert_eq!(s.surface_normals(V3::new(1.0, 0.0, 1.5)), vec![V3::new(0.0, -1.0, 0.0)]);
    // Three quarters: the axis is a reflex edge.
    let s = single("rotate_extrude(angle = 270) square(size = [2, 3]);");
    assert_eq!(s.sd(V3::new(0.0, 0.0, 1.0)), 0.0);
    assert!(s.inside(V3::new(0.0, 0.0, 1.0)));
    // Two quarters placed face to face fuse; a skin left by a flush cut is air.
    let u = single("union() { rotate_extrude(angle = 90) square(size = [2, 3]); rotate_extrude(angle = 90, start = 90) square(size = [2, 3]); }");
    assert_eq!(u.sd(V3::new(0.0, 1.0, 1.5)), 0.0);
    assert!(u.inside(V3::new(0.0, 1.0, 1.5)));
    let d = single("difference() { cylinder(h = 3, r = 2); rotate_extrude(angle = 90) square(size = [2, 3]); }");
    assert!(!d.inside(V3::new(1.0, 1.0, 3.0)), "the cut's top is flush with the cylinder's");
    assert!(d.inside(V3::new(1.0, 0.0, 1.5)), "the cut's face belongs to what is left");
    // A twisted prism: a cap point and a bottom rim point.
    let t = single("linear_extrude(height = 4, twist = 90, scale = 0.5) square(size = [2, 2], center = true);");
    for p in [V3::new(0.2, 0.3, 0.0), V3::new(0.1, 0.1, 4.0)] {
        assert_eq!(t.sd(p), 0.0, "{p:?}");
        assert!(t.inside(p));
    }
    assert_eq!(t.surface_normals(V3::new(0.2, 0.3, 0.0)), vec![V3::new(0.0, 0.0, -1.0)]);
    assert!(t.inside(V3::new(1.0, 0.0, 0.0)), "a bottom rim point");
}

#[test]
fn supports_and_round_trip() {
    for src in [
        "rotate_extrude(angle = 90) square(size = [2, 3]);",
        "rotate_extrude(angle = -200, start = 30) multmatrix([[1, 0, 0, 2], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) circle(r = 1);",
        "linear_extrude(height = 5, scale = [0.5, 2]) square(size = [2, 3], center = true);",
        "linear_extrude(height = 5, twist = 120, scale = 0.5) square(size = [2, 3]);",
    ] {
        let s = single(src);
        // The support is never below a point of the solid, and exact where it says so.
        let tb = crate::bounds::tight(&s, 1e-3).unwrap();
        let b = s.bounds();
        assert!(b.min.x <= tb.min.x + 1e-12 && b.max.x >= tb.max.x - 1e-12 && b.min.z <= tb.min.z + 1e-12 && b.max.z >= tb.max.z - 1e-12, "{src}: {b:?} {tb:?}");
        let mut next = rng(11);
        for _ in 0..2000 {
            let p = b.min + V3::new(next() * b.size().x, next() * b.size().y, next() * b.size().z);
            if s.inside(p) {
                for d in [V3::new(1.0, 0.0, 0.0), V3::new(-1.0, 0.0, 0.0), V3::new(0.0, 1.0, 0.0), V3::new(0.0, -1.0, 0.0), V3::new(0.6, 0.8, 0.0), V3::new(0.0, 0.6, -0.8)] {
                    assert!(p.dot(d) <= crate::bounds::support(&s, d).0 + 1e-12, "{src}: {p:?} along {d:?}");
                }
            }
        }
        // Written back and read again, the field is the same to the bit.
        let text = crate::write::field_file(&s, "test").unwrap();
        let r = single(&text);
        for _ in 0..300 {
            let p = b.min + V3::new(next() * b.size().x, next() * b.size().y, next() * b.size().z);
            assert_eq!(s.sd(p).to_bits(), r.sd(p).to_bits(), "{src} at {p:?}\n{text}");
        }
    }
}

#[test]
fn transformed() {
    // A rigid map keeps a partial revolve exact; the field moves with it.
    let s = single("multmatrix([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]) rotate_extrude(angle = 120) multmatrix([[1, 0, 0, 2], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) circle(r = 1);");
    assert!(s.exact());
    let inner = single("rotate_extrude(angle = 120) multmatrix([[1, 0, 0, 2], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) circle(r = 1);");
    let mut next = rng(3);
    for _ in 0..300 {
        let p = V3::new(next() * 8.0 - 4.0, next() * 8.0 - 2.0, next() * 6.0);
        let q = V3::new(p.y - 2.0, 1.0 - p.x, p.z - 3.0);
        assert!((s.sd(p) - inner.sd(q)).abs() < 1e-12);
    }
}
