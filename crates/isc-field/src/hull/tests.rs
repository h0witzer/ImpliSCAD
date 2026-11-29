//! Hulls against closed forms (a box less a radius, a capsule, a rounded plate, a cube from
//! its corners, a rounded rectangle) and, for mixed children, against the dual formula
//! sd(p) = max over unit n of n . p - h(n), maximized by brute force over directions: an
//! independent route to the same number, valid inside and outside.

use super::*;
use crate::solid::Solid;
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

fn read(src: &str) -> Solid {
    crate::read(src, &Options::default()).unwrap().solid
}

fn at(x: f64, y: f64, z: f64) -> String {
    format!("multmatrix([[1, 0, 0, {x}], [0, 1, 0, {y}], [0, 0, 1, {z}], [0, 0, 0, 1]])")
}

fn hull_of(s: &Solid) -> &Convex {
    match s {
        Solid::Hull(h) => &h.convex,
        other => panic!("not a hull: {other:?}"),
    }
}

/// The plane hull inside `linear_extrude(...) hull() {...}`.
fn plane_hull(s: &Solid) -> &Convex {
    match s {
        Solid::Extrude { shape, .. } => match &**shape {
            Shape2::Hull(h) => &h.convex,
            other => panic!("not a hull: {other:?}"),
        },
        other => panic!("not an extrusion: {other:?}"),
    }
}

/// max over unit n of n . p - h(n): directions on a Fibonacci sphere, the best dozen
/// refined by shrinking grids in the tangent plane (a grid steps over kinks and ridges,
/// where a coordinate search would stall).
fn dual(c: &Convex, p: V3) -> f64 {
    let g = |n: V3| {
        let n = n.unit();
        n.dot(p) - c.reach(n)
    };
    let m = 6000;
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    let mut starts: Vec<(f64, V3)> = (0..m)
        .map(|i| {
            let z = 1.0 - (2.0 * i as f64 + 1.0) / m as f64;
            let r = (1.0 - z * z).sqrt();
            let a = golden * i as f64;
            let n = V3::new(r * a.cos(), r * a.sin(), z);
            (g(n), n)
        })
        .collect();
    starts.sort_by(|a, b| b.0.total_cmp(&a.0));
    starts.truncate(12);
    let mut best = f64::NEG_INFINITY;
    for &(v0, n0) in &starts {
        let (mut v, mut n) = (v0, n0);
        let mut size = 0.08;
        while size > 1e-13 {
            let t1 = if n.x.abs() < 0.9 { n.cross(V3::new(1.0, 0.0, 0.0)) } else { n.cross(V3::new(0.0, 1.0, 0.0)) }.unit();
            let t2 = n.cross(t1);
            let mut moved = false;
            for i in -4..=4 {
                for j in -4..=4 {
                    let q = (n + t1 * (i as f64 * size / 4.0) + t2 * (j as f64 * size / 4.0)).unit();
                    let w = g(q);
                    if w > v {
                        (v, n) = (w, q);
                        moved = true;
                    }
                }
            }
            if !moved {
                size *= 0.5;
            }
        }
        best = best.max(v);
    }
    best
}

/// The same in the plane (z = 0 directions), by golden sections around the best angles.
fn dual2(c: &Convex, q: V2) -> f64 {
    let g = |a: f64| {
        let n = V3::new(a.cos(), a.sin(), 0.0);
        n.x * q.x + n.y * q.y - c.reach(n)
    };
    let m = 20_000;
    let step = std::f64::consts::TAU / m as f64;
    let mut starts: Vec<(f64, f64)> = (0..m).map(|i| (g(i as f64 * step), i as f64 * step)).collect();
    starts.sort_by(|a, b| b.0.total_cmp(&a.0));
    starts.truncate(8);
    let mut best = f64::NEG_INFINITY;
    let k = 0.5 * (5f64.sqrt() - 1.0);
    for &(v, a0) in &starts {
        best = best.max(v);
        let (mut a, mut b) = (a0 - step, a0 + step);
        for _ in 0..200 {
            let (c1, d1) = (b - k * (b - a), a + k * (b - a));
            if g(c1) > g(d1) {
                b = d1;
            } else {
                a = c1;
            }
        }
        best = best.max(g(0.5 * (a + b)));
    }
    best
}

/// Checks the hull against the dual at random points: the dual's search is a floor under
/// the distance (it can stall near the surface on a ridge of h, where no grid step is along
/// the ridge, so it cannot judge closeness), so the hull, whose own bracket must close,
/// must never read below it by more than its tolerance.
fn check_dual(c: &Convex, n: usize, seed: u64, label: &str) -> f64 {
    let mut r = rng(seed);
    let b = c.bounds;
    let (lo, size) = (b.min - b.size() * 0.5, b.size() * 2.0);
    let (mut worst, mut inside) = (0.0f64, 0);
    for _ in 0..n {
        let mut p = V3::new(lo.x + size.x * r(), lo.y + size.y * r(), lo.z + size.z * r());
        let w = if c.planar {
            p.z = 0.0;
            dual2(c, V2::new(p.x, p.y))
        } else {
            dual(c, p)
        };
        let got = c.sd(p);
        let (lo, hi, _) = c.bracket(p);
        assert!(hi - lo <= TOL * c.scale, "{label}: bracket {lo} to {hi} at {p:?}");
        inside += (w < 0.0) as usize;
        assert!(got >= w - TOL * c.scale, "{label}: {got} below the dual's {w} at {p:?}");
        assert!(got == 0.0 || (got < 0.0) == (w < 0.0) || w.abs() < 1e-5 * c.scale, "{label}: sign of {got} for {w} at {p:?}");
        worst = worst.max(got - w);
    }
    assert!(inside > n / 50, "{label}: only {inside} of {n} points inside");
    worst
}

/// Checks the hull at random points of its box grown by half: within `tol` of `want`, and
/// never larger in magnitude (to rounding).
fn check(c: &Convex, n: usize, seed: u64, tol: f64, want: impl Fn(V3) -> f64, label: &str) -> f64 {
    let mut r = rng(seed);
    let b = c.bounds;
    let (lo, size) = (b.min - b.size() * 0.5, b.size() * 2.0);
    let mut worst: f64 = 0.0;
    let mut inside = 0;
    for _ in 0..n {
        let mut p = V3::new(lo.x + size.x * r(), lo.y + size.y * r(), lo.z + size.z * r());
        if c.planar {
            p.z = 0.0;
        }
        let (got, w) = (c.sd(p), want(p));
        let (lo, hi, _) = c.bracket(p);
        assert!(hi - lo <= TOL * c.scale, "{label}: bracket {lo} to {hi} at {p:?}");
        inside += (w < 0.0) as usize;
        let err = (got - w).abs();
        worst = worst.max(err);
        assert!(err <= tol, "{label}: {got} for {w} at {p:?} ({err:e})");
        assert!(got.abs() <= w.abs() + 1e-13 * c.scale, "{label}: {got} larger than {w} at {p:?}");
        assert!(got == 0.0 || (got < 0.0) == (w < 0.0), "{label}: sign of {got} for {w} at {p:?}");
    }
    assert!(inside > n / 50, "{label}: only {inside} of {n} points inside");
    worst
}

fn cuboid(p: V3, half: V3) -> f64 {
    Solid::Cuboid { half }.sd(p)
}

#[test]
fn closed_forms() {
    // Spheres at a box's corners: the box grown by the radius, inside too.
    let (half, r) = (V3::new(3.0, 2.0, 1.5), 0.7);
    let mut src = String::from("hull() {");
    for k in 0..8 {
        let s = |b: usize, v: f64| if k & b == 0 { -v } else { v };
        src += &format!("{} sphere(r = {r});", at(s(1, half.x), s(2, half.y), s(4, half.z)));
    }
    src += "}";
    let s = read(&src);
    assert!(s.exact());
    let c = hull_of(&s);
    let tol = 1e-11 * c.scale;
    let w = check(c, 4000, 1, tol, |p| cuboid(p, half) - r, "rounded box");
    eprintln!("rounded box: worst {w:e} (scale {})", c.scale);

    // Two spheres: a capsule.
    let s = read(&format!("hull() {{ {} sphere(r = 1.25); {} sphere(r = 1.25); }}", at(-2.0, 1.0, 0.5), at(3.0, -1.0, 2.0)));
    let (a, b) = (V3::new(-2.0, 1.0, 0.5), V3::new(3.0, -1.0, 2.0));
    let seg = |p: V3| {
        let ab = b - a;
        let t = ((p - a).dot(ab) / ab.dot(ab)).clamp(0.0, 1.0);
        (p - a - ab * t).len() - 1.25
    };
    let c = hull_of(&s);
    let w = check(c, 4000, 2, 1e-11 * c.scale, seg, "capsule");
    eprintln!("capsule: worst {w:e}");

    // Four cylinders at a rectangle's corners: the rounded plate.
    let (hx, hy, r, h) = (4.0, 2.5, 1.0, 1.5);
    let mut src = String::from("hull() {");
    for (x, y) in [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)] {
        src += &format!("{} cylinder(h = {h}, r1 = {r}, r2 = {r}, center = false);", at(x, y, 0.0));
    }
    src += "}";
    let s = read(&src);
    let c = hull_of(&s);
    let plate = |p: V3| crate::solid::extrude(Shape2::Rect { half: V2::new(hx, hy) }.sd(V2::new(p.x, p.y)) - r, (p.z - h / 2.0).abs() - h / 2.0);
    let w = check(c, 4000, 3, 1e-11 * c.scale, plate, "plate");
    eprintln!("plate: worst {w:e}");

    // A cube from its corners.
    let mut pts: Vec<String> = Vec::new();
    for k in 0..8 {
        pts.push(format!("[{}, {}, {}]", if k & 1 == 0 { -1.0 } else { 2.0 }, if k & 2 == 0 { -1.5 } else { 0.5 }, if k & 4 == 0 { 0.0 } else { 3.0 }));
    }
    let src = format!("hull() {{ polyhedron(points = [{}], faces = [[0, 1, 2], [1, 3, 2], [4, 6, 5], [5, 6, 7], [0, 4, 1], [1, 4, 5], [2, 3, 6], [3, 7, 6], [0, 2, 4], [2, 6, 4], [1, 5, 3], [3, 5, 7]]); }}", pts.join(", "));
    let s = read(&src);
    let c = hull_of(&s);
    let w = check(c, 4000, 4, 1e-11 * c.scale, |p| cuboid(p - V3::new(0.5, -0.5, 1.5), V3::new(1.5, 1.0, 1.5)), "cube from corners");
    eprintln!("cube from corners: worst {w:e}");
}

#[test]
fn plane_hulls() {
    // Circles at a rectangle's corners: the rounded rectangle.
    let (hx, hy, r) = (3.0, 1.0, 0.5);
    let mut src = String::from("linear_extrude(height = 1, center = false) hull() {");
    for (x, y) in [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)] {
        src += &format!("{} circle(r = {r});", at(x, y, 0.0));
    }
    src += "}";
    let s = read(&src);
    let c = plane_hull(&s);
    let w = check(c, 4000, 5, 1e-11 * c.scale, |p| Shape2::Rect { half: V2::new(hx, hy) }.sd(V2::new(p.x, p.y)) - r, "rounded rectangle");
    eprintln!("rounded rectangle: worst {w:e}");

    // A circle, a turned square and a polygon, against the dual.
    let s = read(&format!(
        "linear_extrude(height = 1, center = false) hull() {{ {} circle(r = 1.5); multmatrix([[0.8, -0.6, 0, 3], [0.6, 0.8, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]]) square(size = [2, 1], center = true); polygon(points = [[-1, 3], [0, 4.5], [1.5, 3.5]], paths = [[0, 1, 2]]); }}",
        at(-2.0, -1.0, 0.0)
    ));
    let c = plane_hull(&s);
    let w = check(c, 1500, 6, 1e-11 * c.scale, |p| dual2(c, V2::new(p.x, p.y)), "mixed plane hull");
    eprintln!("mixed plane hull: worst {w:e}");
}

#[test]
fn against_the_dual() {
    // A sphere, a turned box, a cone, a revolved ring section, an extruded triangle and a
    // tetrahedron, under transforms with a shear.
    let s = read(&format!(
        "hull() {{
            {} sphere(r = 1.5);
            multmatrix([[0.36, -0.48, 0.8, 4], [0.8, 0.6, 0, 0], [-0.48, 0.64, 0.6, 1], [0, 0, 0, 1]]) cube(size = [2, 1, 3], center = true);
            {} cylinder(h = 3, r1 = 1.5, r2 = 0.25, center = false);
            {} rotate_extrude(angle = 360) {} square(size = [0.5, 1]);
            multmatrix([[1, 0.4, 0, 0], [0, 1, 0, -4], [0, 0, 1, -1], [0, 0, 0, 1]]) linear_extrude(height = 2, center = false) polygon(points = [[0, 0], [2, 0], [0, 1.5]], paths = [[0, 1, 2]]);
            polyhedron(points = [[5, 3, 3], [6, 3, 3], [5, 4, 3], [5, 3, 4]], faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]);
        }}",
        at(-3.0, 1.0, 0.0),
        at(0.0, 3.0, -2.0),
        at(0.0, -1.0, 4.0),
        at(2.0, 0.0, 0.0)
    ));
    let c = hull_of(&s);
    let t = std::time::Instant::now();
    let w = check_dual(c, 120, 7, "mixed hull");
    eprintln!("mixed hull: worst {w:e} ({:?} with the dual)", t.elapsed());
}

#[test]
fn partial_revolves_and_scaled_extrusions() {
    let s = read(&format!(
        "hull() {{
            rotate_extrude(angle = 120, start = 30) {} circle(r = 0.75);
            {} linear_extrude(height = 2, center = false, scale = [0.5, 1.5]) square(size = [2, 1], center = true);
        }}",
        at(3.0, 0.0, 0.0),
        at(0.0, -3.0, 0.0)
    ));
    let c = hull_of(&s);
    let w = check_dual(c, 120, 8, "wedge and taper");
    eprintln!("wedge and taper: worst {w:e}");
}

#[test]
fn hulls_of_hulls_and_refusals() {
    // A hull of hulls is the hull of their pieces.
    let a = read(&format!("hull() {{ hull() {{ sphere(r = 1); {} sphere(r = 1); }} {} cube(size = 1); }}", at(3.0, 0.0, 0.0), at(0.0, 3.0, 0.0)));
    let b = read(&format!("hull() {{ sphere(r = 1); {} sphere(r = 1); {} cube(size = 1); }}", at(3.0, 0.0, 0.0), at(0.0, 3.0, 0.0)));
    let mut r = rng(9);
    for _ in 0..200 {
        let p = V3::new(8.0 * r() - 3.0, 8.0 * r() - 3.0, 4.0 * r() - 2.0);
        assert_eq!(a.sd(p), b.sd(p));
    }
    // Support and box are the pieces' own, exactly.
    assert_eq!(b.bounds().max.x, 4.0);
    assert_eq!(crate::bounds::support(&b, V3::new(0.0, 1.0, 0.0)), (4.0, true));
    // Nothing to hull: nothing.
    assert!(matches!(read("hull() { group(); }"), Solid::Empty));
    // A difference has no closed-form farthest points.
    let e = crate::read("hull() { difference() { cube(size = 2); sphere(r = 1); } }", &Options::default()).unwrap_err();
    assert!(e.contains("hull() of a difference"), "{e}");
    // The field file writes the hull and its children, and reads back to the same field.
    let text = crate::write::field_file(&b, "t").unwrap();
    let back = read(&text);
    for _ in 0..50 {
        let p = V3::new(8.0 * r() - 3.0, 8.0 * r() - 3.0, 4.0 * r() - 2.0);
        assert_eq!(back.sd(p), b.sd(p));
    }
}

#[test]
fn inside_at_exact_zeros() {
    // A cube's hull reads exactly zero on its faces; material is decided by the normal.
    let s = read("hull() { cube(size = 2, center = true); }");
    assert_eq!(s.sd(V3::new(1.0, 0.2, 0.3)), 0.0);
    assert!(s.inside(V3::new(0.5, 0.2, 0.3)));
    assert!(!s.inside(V3::new(1.5, 0.2, 0.3)));
    // Two hulls placed face to face: the crack between them is material.
    let u = read(&format!("union() {{ hull() {{ cube(size = 2, center = true); }} {} hull() {{ cube(size = 2, center = true); }} }}", at(2.0, 0.0, 0.0)));
    assert!(u.inside(V3::new(1.0, 0.2, 0.3)));
}

#[test]
#[ignore]
fn timing() {
    let mut src = String::from("hull() {");
    for k in 0..8 {
        let s = |b: usize, v: f64| if k & b == 0 { -v } else { v };
        src += &format!("{} sphere(r = 0.7);", at(s(1, 3.0), s(2, 2.0), s(4, 1.5)));
    }
    src += "}";
    let s = read(&src);
    let c = hull_of(&s);
    let mut r = rng(11);
    let pts: Vec<V3> = (0..20_000).map(|_| V3::new(10.0 * r() - 5.0, 8.0 * r() - 4.0, 6.0 * r() - 3.0)).collect();
    let t = std::time::Instant::now();
    let sum: f64 = pts.iter().map(|&p| c.sd(p)).sum();
    eprintln!("{:.2} us per point ({sum})", t.elapsed().as_secs_f64() * 1e6 / pts.len() as f64);
}
