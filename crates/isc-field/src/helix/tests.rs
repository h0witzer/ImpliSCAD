//! Springs and helical sweeps against brute force, with the curves and surfaces written out
//! in world coordinates independently of the fields' frames: a spring's center is
//! (r cos(start + s t), r sin(start + s t), b t) with s = +1 right-handed and -1 left-handed;
//! a sweep puts the profile's point (x, z) at (x cos a, x sin a, z + b theta), a = start + s theta.

use super::*;
use crate::solid::{Fill, Outline, Piece};
use crate::Options;

fn rng(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed | 1;
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The world point of a spring's center at parameter t (radians from the start).
fn center(s: &Spring, t: f64) -> V3 {
    let hand = if s.pitch < 0.0 { -1.0 } else { 1.0 };
    let a = s.start.to_radians() + hand * t;
    V3::new(s.r * a.cos(), s.r * a.sin(), s.pitch.abs() / TAU * t)
}

/// The parameter length, as written (a flat spring closes at one turn).
fn theta_of(s: &Spring) -> f64 {
    TAU * if s.pitch == 0.0 { s.turns.min(1.0) } else { s.turns }
}

/// The distance from p to a spring's center by brute force: samples every half degree, the
/// nearest few refined by golden sections over the samples around them.
fn brute_center(s: &Spring, p: V3) -> f64 {
    let theta = theta_of(s);
    let n = ((theta / (TAU / 720.0)).ceil() as usize).max(1);
    let at = |i: usize| theta * i as f64 / n as f64;
    let mut best: Vec<(f64, usize)> = Vec::new();
    for i in 0..=n {
        let d = (center(s, at(i)) - p).len();
        if best.len() < 6 || d < best[best.len() - 1].0 {
            best.push((d, i));
            best.sort_by(|a, b| a.0.total_cmp(&b.0));
            best.truncate(6);
        }
    }
    let mut out = f64::INFINITY;
    for &(d0, i) in &best {
        out = out.min(d0);
        let (mut a, mut b) = (at(i.saturating_sub(1)), at((i + 1).min(n)));
        let f = |t: f64| (center(s, t) - p).len();
        let g = 0.5 * (5f64.sqrt() - 1.0);
        let (mut c, mut d) = (b - g * (b - a), a + g * (b - a));
        for _ in 0..200 {
            if f(c) < f(d) {
                b = d;
            } else {
                a = c;
            }
            c = b - g * (b - a);
            d = a + g * (b - a);
        }
        out = out.min(f(0.5 * (a + b)));
    }
    out
}

/// Test points for a spring: through its box grown by a fifth, just off its center curve
/// (inside and outside the wire), on and near the axis, beyond and near the ends, and midway
/// between coils.
fn spring_points(s: &Spring, n: usize, seed: u64) -> Vec<V3> {
    let mut next = rng(seed);
    let b = s.local_bounds();
    let bb = crate::helix::world_bounds(&s.frame, |d| s.support_local(d)).grow(b.size().len() * 0.2);
    let mut out: Vec<V3> = (0..n).map(|_| bb.min + V3::new(next() * bb.size().x, next() * bb.size().y, next() * bb.size().z)).collect();
    let theta = theta_of(s);
    for _ in 0..n {
        let t = next() * theta;
        let off = V3::new(next() - 0.5, next() - 0.5, next() - 0.5) * (4.0 * s.wire * next());
        out.push(center(s, t) + off);
    }
    let top = s.pitch.abs() * theta / TAU;
    for i in 0..40 {
        let z = -s.wire * 2.0 + (top + 4.0 * s.wire) * i as f64 / 39.0;
        out.push(V3::new(0.0, 0.0, z));
        out.push(V3::new(1e-9, -2e-9, z));
        out.push(V3::new(0.01 * s.r * (i as f64).cos(), 0.01 * s.r * (i as f64).sin(), z));
    }
    for t in [0.0, theta] {
        let c = center(s, t);
        for _ in 0..30 {
            out.push(c + V3::new(next() - 0.5, next() - 0.5, next() - 0.5) * (3.0 * s.wire));
        }
    }
    if s.pitch != 0.0 {
        for _ in 0..40 {
            let t = next() * (theta - TAU).max(0.0);
            out.push((center(s, t) + center(s, t + TAU)) * 0.5);
        }
    }
    out
}

struct Report {
    n: usize,
    worst: f64,
}

/// A spring's field against the brute-force distance to its center, at every point: the
/// field is that distance less the wire to rounding, so exact outside, and where the spring
/// says it is exact inside, the surface point straight out from the nearest center point is
/// at the wire's distance from the whole center (so the inside value is the true distance).
fn check_spring(s: &Spring, pts: &[V3], label: &str) -> Report {
    let scale = s.local_bounds().size().len();
    let mut worst = 0.0f64;
    for &p in pts {
        let truth = brute_center(s, p) - s.wire;
        let v = s.sd(p);
        let e = (v - truth).abs();
        if e > worst {
            worst = e;
        }
        assert!(e <= 1e-9 * scale, "{label}: at {p:?} the field reads {v}, the brute force {truth}");
        if truth.abs() > 1e-9 * scale {
            assert_eq!(v < 0.0, truth < 0.0, "{label}: the sign at {p:?}");
        }
        if s.exact && v < -1e-6 * scale {
            // The nearest center point, then out to the surface.
            let q = s.frame.apply(p);
            let mut near = V3::ZERO;
            let mut d = f64::INFINITY;
            s.candidates(q, &mut |w| {
                if w.len() < d {
                    d = w.len();
                    near = w;
                }
            });
            if d > 1e-6 * scale {
                let c = q - near;
                let out = c + near * (s.wire / d);
                let back = s.frame.inverse().unwrap().apply(out);
                let reach = brute_center(s, back);
                assert!(reach >= s.wire - 1e-8 * scale, "{label}: exact, but the surface point beyond {p:?} is only {reach} from the center (wire {})", s.wire);
            }
        }
    }
    eprintln!("{label}: {} points, worst |field - brute force| {worst:.1e} (exact: {})", pts.len(), s.exact);
    Report { n: pts.len(), worst }
}

#[test]
fn springs_are_exact() {
    let cases: Vec<(&str, Spring)> = vec![
        ("right-handed, 3.25 turns", Spring::new(2.0, 0.3, 1.5, 3.25, 0.0).unwrap()),
        ("left-handed, 2.6 turns from 40 degrees", Spring::new(1.5, 0.25, -1.0, 2.6, 40.0).unwrap()),
        ("a third of a turn from 200 degrees", Spring::new(3.0, 0.5, 4.0, 1.0 / 3.0, 200.0).unwrap()),
        ("tight: coils nearly touching", Spring::new(2.0, 0.24, 0.5, 5.0, 10.0).unwrap()),
        ("loose: pitch above the diameter", Spring::new(1.0, 0.3, 9.0, 1.7, -75.0).unwrap()),
        ("flat: a ring arc", Spring::new(2.0, 0.4, 0.0, 0.7, 30.0).unwrap()),
        ("flat: a whole torus", Spring::new(2.0, 0.4, 0.0, 3.0, 0.0).unwrap()),
        ("thick wire near the axis", Spring::new(0.5, 0.45, 2.0, 2.0, 0.0).unwrap()),
        ("50 turns, left-handed", Spring::new(1.0, 0.15, -0.4, 50.0, 123.0).unwrap()),
    ];
    for (i, (label, s)) in cases.iter().enumerate() {
        let n = if s.turns > 10.0 { 150 } else { 300 };
        let r = check_spring(s, &spring_points(s, n, 77 + i as u64), label);
        assert!(r.n > 0 && r.worst.is_finite());
    }
}

#[test]
fn spring_exact_labels() {
    // A thin wire on a tight spring is exact; one thicker than half the pitch overlaps the
    // next coil, and one past the helix's curvature radius folds: bounds.
    assert!(Spring::new(2.0, 0.24, 0.5, 5.0, 0.0).unwrap().exact);
    assert!(!Spring::new(2.0, 0.3, 0.5, 5.0, 0.0).unwrap().exact);
    // Overlapping coils only matter once there is a next coil.
    assert!(Spring::new(2.0, 0.3, 0.5, 0.4, 0.0).unwrap().exact);
    // Curvature radius (r^2 + b^2) / r.
    let (r, b) = (1.0f64, 3.0 / TAU);
    let big_r = (r * r + b * b) / r;
    assert!(!Spring::new(r, big_r * 1.01, 3.0, 0.2, 0.0).unwrap().exact);
    assert!(Spring::new(r, big_r * 0.9, 3.0, 0.2, 0.0).unwrap().exact);
    // Flat: a torus is exact up to its tube touching the axis.
    assert!(Spring::new(2.0, 1.9, 0.0, 1.0, 0.0).unwrap().exact);
    assert!(!Spring::new(2.0, 2.1, 0.0, 1.0, 0.0).unwrap().exact);
    // A label says what holds: where it says bound, some inside point really is farther
    // from the surface than the field says (the wire meets the next coil).
    let s = Spring::new(2.0, 0.4, 0.6, 3.0, 0.0).unwrap();
    assert!(!s.exact);
    let p = (center(&s, 7.0) + center(&s, 7.0 + TAU)) * 0.5;
    let v = s.sd(p);
    assert!(v < 0.0 && brute_center(&s, p) < s.wire);
}

#[test]
fn spring_transforms_and_round_trip() {
    let src = "multmatrix([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]) spring(r = 2, wire_r = 0.3, pitch = -1.25, turns = 2.5, start = 30, center = true);";
    let s = crate::read(src, &Options::default()).unwrap().solid;
    assert!(s.exact(), "a rigid map keeps the spring exact");
    let inner = Spring::new(2.0, 0.3, -1.25, 2.5, 30.0).unwrap();
    let mut next = rng(5);
    for _ in 0..300 {
        let p = V3::new(next() * 8.0 - 3.0, next() * 8.0 - 2.0, next() * 6.0);
        let q = V3::new(p.y - 2.0, 1.0 - p.x, p.z - 3.0 + 1.25 * 2.5 / 2.0);
        assert!((s.sd(p) - inner.sd(q)).abs() < 1e-12);
    }
    // A uniform scale keeps it exact, a non-uniform one makes a bound.
    assert!(crate::read("multmatrix([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]]) spring(r = 2, wire_r = 0.3, pitch = 1, turns = 2);", &Options::default()).unwrap().solid.exact());
    assert!(!crate::read("multmatrix([[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) spring(r = 2, wire_r = 0.3, pitch = 1, turns = 2);", &Options::default()).unwrap().solid.exact());
    // Written back and read again, bit for bit.
    let text = crate::write::field_file(&s, "test").unwrap();
    assert!(text.contains("spring(") && text.contains("only ImpliSCAD opens it"), "{text}");
    let r = crate::read(&text, &Options::default()).unwrap().solid;
    let b = s.bounds();
    for _ in 0..300 {
        let p = b.min + V3::new(next() * b.size().x, next() * b.size().y, next() * b.size().z);
        assert_eq!(s.sd(p).to_bits(), r.sd(p).to_bits(), "{text}");
    }
    // Bad numbers in a hand-written .csg are errors.
    for bad in ["spring(r = 0, wire_r = 0.3, pitch = 1, turns = 2);", "spring(r = 1, wire_r = -1, pitch = 1, turns = 2);", "spring(r = 1, wire_r = 0.3, pitch = 1, turns = -2);", "spring(r = 1, wire_r = 0.3, turns = 2);"] {
        assert!(crate::read(bad, &Options::default()).is_err(), "{bad}");
    }
}

#[test]
fn spring_supports_and_surface() {
    for (i, s) in [Spring::new(2.0, 0.3, 1.5, 3.25, 0.0).unwrap(), Spring::new(1.5, 0.25, -1.0, 0.6, 40.0).unwrap(), Spring::new(2.0, 0.4, 0.0, 0.7, 30.0).unwrap(), Spring::new(1.0, 0.1, 0.3, 40.0, 7.0).unwrap()].iter().enumerate() {
        let solid = Solid::Spring(Box::new(s.clone()));
        let mut next = rng(100 + i as u64);
        // The support is the farthest point of the wire: its sampled surface reaches it and
        // never passes it.
        for _ in 0..40 {
            let d = V3::new(next() - 0.5, next() - 0.5, next() - 0.5);
            let (sup, exact) = crate::bounds::support(&solid, d);
            assert!(exact);
            let theta = theta_of(s);
            let n = (theta / 0.002).ceil() as usize;
            let far = (0..=n).map(|k| center(s, theta * k as f64 / n as f64).dot(d)).fold(f64::NEG_INFINITY, f64::max) + s.wire * d.len();
            assert!(far <= sup + 1e-12 && far >= sup - 1e-5 * d.len(), "support {sup}, sampled {far}");
        }
    }
    // The tip of the first end: exactly on the surface, which belongs to the solid, with
    // the end's own normal.
    let s = crate::read("spring(r = 2, wire_r = 0.5, pitch = 1, turns = 2);", &Options::default()).unwrap().solid;
    let p = V3::new(1.5, 0.0, 0.0);
    assert_eq!(s.sd(p), 0.0);
    assert!(s.inside(p));
    assert_eq!(s.surface_normals(p), vec![V3::new(-1.0, 0.0, 0.0)]);
}

// ---- helical sweeps ---------------------------------------------------------------------

type Curve = Box<dyn Fn(f64) -> V2>;

/// The profile's boundary as curves on [0, 1] (each leaf's boundary is the shape's here).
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
        other => panic!("no curves for {other:?}"),
    }
}

/// A sweep's world point for the profile point u (radius already added) at sweep angle theta.
fn swept(h: &HelixSweep, u: V2, theta: f64) -> V3 {
    let hand = if h.left { -1.0 } else { 1.0 };
    let a = h.start.to_radians() + hand * theta;
    V3::new(u.x * a.cos(), u.x * a.sin(), u.y + h.pitch / TAU * theta)
}

/// Whether p is in the sweep, from the definition.
fn inside_sweep(h: &HelixSweep, p: V3) -> bool {
    let theta = h.angle.to_radians();
    let hand = if h.left { -1.0 } else { 1.0 };
    let rho = p.x.hypot(p.y);
    let a = p.y.atan2(p.x);
    let base = (hand * (a - h.start.to_radians())).rem_euclid(TAU);
    let mut t = base;
    while t <= theta {
        if h.field.sd(V2::new(rho, p.z - h.pitch / TAU * t)) < 0.0 {
            return true;
        }
        t += TAU;
    }
    false
}

/// The distance from p to a sweep's boundary by brute force: the swept boundary curves
/// sampled densely and the nearest samples refined by a pattern search over (theta, s), and
/// the two end faces as planar regions. (The test profiles' copies never overlap, so every
/// such point is on the boundary.)
struct Swept {
    cs: Vec<Curve>,
    grid: Vec<(usize, f64, f64, V3)>,
}

impl Swept {
    fn new(h: &HelixSweep) -> Swept {
        let cs = curves(&h.field);
        let theta = h.angle.to_radians();
        let nt = (theta / (TAU / 240.0)).ceil() as usize;
        let ns = 48;
        let mut grid = Vec::new();
        for (i, c) in cs.iter().enumerate() {
            for a in 0..=nt {
                for b in 0..=ns {
                    let (t, s) = (theta * a as f64 / nt as f64, b as f64 / ns as f64);
                    grid.push((i, t, s, swept(h, c(s), t)));
                }
            }
        }
        Swept { cs, grid }
    }

    fn dist(&self, h: &HelixSweep, p: V3) -> f64 {
        let theta = h.angle.to_radians();
        let mut best: Vec<(f64, usize, f64, f64)> = Vec::new();
        for &(i, t, s, x) in &self.grid {
            let d = (x - p).len();
            if best.len() < 8 || d < best[best.len() - 1].0 {
                best.push((d, i, t, s));
                best.sort_by(|a, b| a.0.total_cmp(&b.0));
                best.truncate(8);
            }
        }
        let mut out = f64::INFINITY;
        for &(d0, i, t0, s0) in &best {
            let (mut t, mut s, mut d) = (t0, s0, d0);
            let (mut st, mut ss) = (TAU / 240.0, 1.0 / 48.0);
            while st > 1e-13 || ss > 1e-13 {
                let mut moved = false;
                for (a, b) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                    let (tt, s2) = ((t + a * st).clamp(0.0, theta), (s + b * ss).clamp(0.0, 1.0));
                    let dd = (swept(h, (self.cs[i])(s2), tt) - p).len();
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
        // The end faces.
        let hand = if h.left { -1.0 } else { 1.0 };
        for t in [0.0, theta] {
            let a = h.start.to_radians() + hand * t;
            let (u, w) = (V3::new(a.cos(), a.sin(), 0.0), V3::new(-a.sin(), a.cos(), 0.0));
            let q = V2::new(p.dot(u), p.z - h.pitch / TAU * t);
            if h.field.sd(q) < 0.0 {
                out = out.min(p.dot(w).abs());
            }
        }
        out
    }
}

struct Tight {
    n: usize,
    least: f64,
    mean: f64,
    near_least: f64,
}

/// A sweep against brute force: the sign everywhere, |field| never above the distance, and
/// how tight it is (|field| / distance), overall and within a tenth of the profile's size.
fn check_sweep(h: &HelixSweep, label: &str, n: usize, seed: u64) -> Tight {
    let sw = Swept::new(h);
    let b = crate::helix::world_bounds(&h.frame, |d| h.support_local(d).0);
    let scale = b.size().len();
    let mut next = rng(seed);
    let bb = b.grow(scale * 0.2);
    let mut pts: Vec<V3> = (0..n).map(|_| bb.min + V3::new(next() * bb.size().x, next() * bb.size().y, next() * bb.size().z)).collect();
    let prof = h.map.rho_max - h.map.rho_min + h.map.zhi - h.map.zlo;
    for _ in 0..n {
        let k = (next() * sw.grid.len() as f64) as usize % sw.grid.len();
        pts.push(sw.grid[k].3 + V3::new(next() - 0.5, next() - 0.5, next() - 0.5) * (prof * 0.3 * next()));
    }
    // On and near the axis, inside the bore.
    for i in 0..30 {
        let z = b.min.z + b.size().z * i as f64 / 29.0;
        pts.push(V3::new(0.0, 0.0, z));
        pts.push(V3::new(0.3 * h.map.rho_min * (i as f64).cos(), 0.3 * h.map.rho_min * (i as f64).sin(), z));
    }
    // Near the ends.
    for t in [0.0, h.angle.to_radians()] {
        for _ in 0..40 {
            let u = V2::new(h.map.rho_min + next() * (h.map.rho_max - h.map.rho_min), h.map.zlo + next() * (h.map.zhi - h.map.zlo));
            pts.push(swept(h, u, t) + V3::new(next() - 0.5, next() - 0.5, next() - 0.5) * (prof * 0.4));
        }
    }
    let (mut count, mut least, mut sum, mut near_least) = (0, f64::INFINITY, 0.0, f64::INFINITY);
    for p in pts {
        let d = sw.dist(h, p);
        if d < 1e-7 * scale {
            continue;
        }
        let inside = inside_sweep(h, p);
        let v = h.sd(p);
        assert_eq!(v < 0.0, inside, "{label}: the sign at {p:?}: field {v}, distance {d}");
        assert!(v.abs() <= d + 1e-9 * scale, "{label}: |field| {v} exceeds the distance {d} at {p:?}");
        let r = v.abs() / d;
        least = least.min(r);
        sum += r;
        if d < 0.1 * prof {
            near_least = near_least.min(r);
        }
        count += 1;
    }
    let t = Tight { n: count, least, mean: sum / count as f64, near_least };
    eprintln!(
        "{label}: {} points, L(rho_min) = {:.4}, eps = {:.2e}; |field| / distance: least {:.3}, mean {:.3}, least within a tenth of the profile {:.3}",
        t.n,
        (1.0 + (h.map.b / h.map.rho_min).powi(2)).sqrt(),
        h.map.eps,
        t.least,
        t.mean,
        t.near_least
    );
    t
}

fn poly(pts: &[(f64, f64)], paths: Vec<Vec<usize>>) -> Shape2 {
    crate::lower::polygon(pts.iter().map(|&(x, y)| V2::new(x, y)).collect(), paths)
}

fn trapezoid(pitch: f64) -> Shape2 {
    // An ISO-like thread tooth: 60 degree flanks, flat crest and root, a little under a pitch tall.
    let h = 0.45 * pitch;
    poly(&[(0.0, -h), (0.6 * pitch, -0.1 * pitch), (0.6 * pitch, 0.1 * pitch), (0.0, h)], vec![vec![0, 1, 2, 3]])
}

#[test]
fn sweeps_are_bounds() {
    let ring = || Shape2::Outline(Box::new(Outline::with_fill(vec![Piece::Arc { c: V2::new(0.0, 0.0), r: 0.7, a0: 0.0, a1: TAU }, Piece::Arc { c: V2::new(0.2, 0.0), r: 0.3, a0: 0.0, a1: TAU }], Fill::EvenOdd)));
    let holed = poly(&[(0.0, -0.8), (1.6, -0.8), (1.6, 0.8), (0.0, 0.8), (0.5, -0.3), (1.1, -0.3), (1.1, 0.3), (0.5, 0.3)], vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]);
    let circle = crate::lower::transform2(Shape2::Circle { r: 0.4 }, Affine2 { m: [[1.0, 0.0], [0.0, 1.0]], t: V2::new(0.0, 0.1) }).unwrap();
    let cases: Vec<(&str, HelixSweep)> = vec![
        ("thread: trapezoid, 4 turns", HelixSweep::new(trapezoid(1.0), 3.0, 1.0, 0.0, 4.0 * 360.0, false).unwrap()),
        ("left-handed thread, 2.3 turns from 50 degrees", HelixSweep::new(trapezoid(1.5), 2.5, 1.5, 50.0, 2.3 * 360.0, true).unwrap()),
        ("tight: tooth 0.96 of the pitch", HelixSweep::new(poly(&[(0.0, -0.48), (0.5, -0.48), (0.5, 0.48), (0.0, 0.48)], vec![vec![0, 1, 2, 3]]), 2.0, 1.0, 0.0, 3.0 * 360.0, false).unwrap()),
        ("circle, 300 degrees, left-handed", HelixSweep::new(circle, 1.8, 1.5, 70.0, 300.0, true).unwrap()),
        ("polygon with a hole, 1.6 turns", HelixSweep::new(holed, 1.0, 2.5, -30.0, 1.6 * 360.0, false).unwrap()),
        ("even-odd outline ring, 2.3 turns", HelixSweep::new(ring(), 2.0, 2.0, 15.0, 2.3 * 360.0, true).unwrap()),
        ("auger flight: wide and loose", HelixSweep::new(Shape2::Rect { half: V2::new(2.5, 0.15) }, 3.0, 4.0, 0.0, 2.0 * 360.0, false).unwrap()),
        ("close to the axis, steep", HelixSweep::new(Shape2::Rect { half: V2::new(0.3, 0.3) }, 0.5, 3.0, 0.0, 1.5 * 360.0, false).unwrap()),
        ("a tenth of a turn", HelixSweep::new(Shape2::Rect { half: V2::new(0.5, 0.3) }, 2.0, 1.0, 20.0, 36.0, false).unwrap()),
    ];
    for (i, (label, h)) in cases.iter().enumerate() {
        let s = Solid::Helix(Box::new(h.clone()));
        assert!(!s.exact(), "{label}: a helical sweep is a bound");
        let t = check_sweep(h, label, 250, 900 + i as u64);
        assert!(t.n > 300 && t.least > 0.0, "{label}");
    }
}

/// The field is 1-Lipschitz: pairs of nearby points never differ by more than their gap.
#[test]
fn sweeps_are_lipschitz() {
    let s = crate::helix::specimen_solid();
    let b = s.bounds();
    let mut next = rng(31);
    for _ in 0..200_000 {
        let p = b.min + V3::new(next() * b.size().x, next() * b.size().y, next() * b.size().z);
        let q = p + V3::new(next() - 0.5, next() - 0.5, next() - 0.5) * (0.05 * next());
        let (a, c) = (s.sd(p), s.sd(q));
        assert!((a - c).abs() <= (p - q).len() * (1.0 + 1e-9) + 1e-12, "{p:?} {q:?}: {a} {c}");
    }
}

#[test]
fn flat_sweeps_are_revolves_and_errors() {
    let sq = || Shape2::Rect { half: V2::new(0.5, 0.5) };
    assert!(matches!(helix_sweep(sq(), 2.0, 0.0, 0.0, 90.0, false).unwrap(), Solid::Sector(_)));
    assert!(matches!(helix_sweep(sq(), 2.0, 0.0, 0.0, 400.0, false).unwrap(), Solid::Revolve(_)));
    assert!(matches!(helix_sweep(sq(), 2.0, 1.0, 0.0, 0.0, false).unwrap(), Solid::Empty));
    // A flat left-handed sweep turns clockwise from its start.
    let s = helix_sweep(sq(), 2.0, 0.0, 0.0, 90.0, true).unwrap();
    assert!(s.inside(V3::new(0.0, -2.0, 0.0)) && !s.inside(V3::new(0.0, 2.0, 0.0)));
    // Errors, not approximations.
    let e = helix_sweep(sq(), 0.5, 1.0, 0.0, 720.0, false).unwrap_err();
    assert!(e.contains("axis"), "{e}");
    assert!(helix_sweep(sq(), 2.0, -1.0, 0.0, 720.0, false).is_err());
    assert!(helix_sweep(sq(), 2.0, 1.0, 0.0, -720.0, false).is_err());
    // The field file has no form for a sweep.
    let h = helix_sweep(sq(), 2.0, 1.0, 0.0, 720.0, false).unwrap();
    let e = crate::write::field_file(&h, "test").unwrap_err();
    assert!(e.contains("helical sweep"), "{e}");
}

#[test]
fn sweep_supports_and_surface() {
    for (i, h) in [
        HelixSweep::new(trapezoid(1.0), 3.0, 1.0, 0.0, 4.0 * 360.0, false).unwrap(),
        HelixSweep::new(Shape2::Rect { half: V2::new(0.5, 0.3) }, 2.0, 1.0, 20.0, 100.0, true).unwrap(),
        HelixSweep::new(Shape2::Circle { r: 0.4 }, 1.8, 1.5, 70.0, 300.0, false).unwrap(),
    ]
    .iter()
    .enumerate()
    {
        let s = Solid::Helix(Box::new(h.clone()));
        let sw = Swept::new(h);
        let mut next = rng(200 + i as u64);
        for _ in 0..40 {
            let d = V3::new(next() - 0.5, next() - 0.5, next() - 0.5);
            let d = if i == 1 && next() < 0.3 { V3::new(d.x, d.y, 0.0) } else { d };
            let (sup, exact) = crate::bounds::support(&s, d);
            let far = sw.grid.iter().map(|g| g.3.dot(d)).fold(f64::NEG_INFINITY, f64::max);
            assert!(far <= sup + 1e-12, "support {sup} below a point at {far}");
            if exact {
                assert!(far >= sup - 1e-3 * d.len(), "exact support {sup}, sampled {far}");
            }
        }
        let b = s.bounds();
        let tb = crate::bounds::tight(&s, 1e-3).unwrap();
        assert!(b.min.x <= tb.min.x + 1e-12 && b.max.z >= tb.max.z - 1e-12, "{b:?} {tb:?}");
    }
    // A point on the first end's face: exactly zero, in the solid, the face's own normal.
    let h = Solid::Helix(Box::new(HelixSweep::new(Shape2::Rect { half: V2::new(0.5, 0.25) }, 2.0, 1.0, 0.0, 720.0, false).unwrap()));
    let p = V3::new(2.0, 0.0, 0.0);
    assert_eq!(h.sd(p), 0.0);
    assert!(h.inside(p));
    assert_eq!(h.surface_normals(p), vec![V3::new(0.0, -1.0, 0.0)]);
    // On the face's edge, both the face and the profile's side.
    let p = V3::new(2.5, 0.0, 0.0);
    assert_eq!(h.sd(p), 0.0);
    assert!(h.inside(p));
    assert_eq!(h.surface_normals(p).len(), 2);
    // A sweep starting where another ends, face to face, fuses there; a cut flush with an
    // end leaves no skin.
    let a = HelixSweep::new(Shape2::Rect { half: V2::new(0.5, 0.25) }, 2.0, 1.0, 0.0, 180.0, false).unwrap();
    let c = HelixSweep::new(Shape2::Rect { half: V2::new(0.5, 0.25) }, 2.0, 1.0, 180.0, 180.0, false).unwrap();
    let c = crate::lower::transform3(Solid::Helix(Box::new(c)), Affine { t: V3::new(0.0, 0.0, 0.5), ..Affine::IDENTITY }).unwrap();
    let both = Solid::Union(Box::new(crate::solid::Union::of3(vec![Solid::Helix(Box::new(a)), c.clone()], vec![Solid::Helix(Box::new(HelixSweep::new(Shape2::Rect { half: V2::new(0.5, 0.25) }, 2.0, 1.0, 0.0, 180.0, false).unwrap())).bounds(), c.bounds()])));
    let p = V3::new(-2.0, 0.0, 0.5);
    assert_eq!(both.sd(p), 0.0);
    assert!(both.inside(p), "the faces at 180 degrees fuse");
}

#[test]
fn specimen_reads_everywhere() {
    let s = crate::helix::specimen_solid();
    let b = s.bounds();
    let mut next = rng(9);
    let mut inside = 0;
    for _ in 0..20_000 {
        let p = b.min + V3::new(next() * b.size().x, next() * b.size().y, next() * b.size().z);
        let v = s.sd(p);
        assert!(v.is_finite());
        inside += (v < 0.0) as usize;
    }
    assert!(inside > 100);
}

