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

/// A piece's own field (a sphere, box or cylinder under a similarity), for `aspects_hold`.
fn own(part: &Part, q: V3) -> Option<f64> {
    if !part.map.is_similarity() {
        return None;
    }
    let local = part.map.inverse()?.apply(q);
    let v = match &part.kind {
        PartKind::Sphere { r } => Solid::Sphere { r: *r }.sd(local),
        PartKind::Cuboid { half } => Solid::Cuboid { half: *half }.sd(local),
        PartKind::Frustum { h, r1, r2 } => Solid::Frustum { h: *h, r1: *r1, r2: *r2 }.sd(local),
        _ => return None,
    };
    Some(v * part.map.norm())
}

/// The hull of two sphere pieces, as a round cone, at q.
fn pair(c: &Convex, i: usize, j: usize, q: V3) -> Option<f64> {
    let ball = |k: usize| match c.parts[k].kind {
        PartKind::Sphere { r } if c.parts[k].map.is_similarity() => Some((c.parts[k].map.t, r * c.parts[k].map.norm())),
        _ => None,
    };
    let ((a, ra), (b, rb)) = (ball(i)?, ball(j)?);
    let h = (b - a).len();
    if (ra - rb).abs() >= h {
        return None;
    }
    let z = (b - a) * (1.0 / h);
    let (x, y) = across(z);
    let d = q - a;
    Some(round_cone(V3::new(d.dot(x), d.dot(y), d.dot(z)), ra, rb, h))
}

/// Balls near hulls' surfaces: where one is certified to read as a half-space, a piece's own
/// field or the round cone of two spheres (`Convex::holds_half`, `Convex::holds_parts`),
/// that field is the hull's to the tolerance at points all through the ball, read by the
/// full search. Enough balls are certified that the bake has something to gain.
#[test]
fn aspects_hold() {
    let corners = |r: &str, xs: [f64; 2], ys: [f64; 2], zs: &[f64]| {
        let mut out = String::new();
        for &x in &xs {
            for &y in &ys {
                for &z in zs {
                    out += &format!("{} {r};", at(x, y, z));
                }
            }
        }
        out
    };
    let hulls = [
        ("rounded box", format!("hull() {{ {} }}", corners("sphere(r = 3)", [-12.0, 12.0], [-8.0, 8.0], &[-4.0, 4.0])), 0.6),
        ("rounded plate", format!("hull() {{ {} }}", corners("cylinder(h = 4, r1 = 4, r2 = 4, center = false)", [-10.0, 10.0], [-6.0, 6.0], &[0.0])), 0.6),
        ("cube and sphere", format!("hull() {{ cube(size = 8, center = true); {} sphere(r = 3); }}", at(9.0, 2.0, 1.0)), 0.5),
        ("round cone", format!("hull() {{ {} sphere(r = 3); {} sphere(r = 1.5); }}", at(-6.0, 0.0, 0.0), at(6.0, 1.0, 0.0)), 0.4),
    ];
    std::thread::scope(|scope| {
        for (k, (label, src, rho)) in hulls.iter().enumerate() {
            scope.spawn(move || {
                let s = read(src);
                let c = hull_of(&s);
                let tol = 1e-3 * rho;
                let mut r = rng(17 + k as u64);
                let b = c.bounds.grow(*rho);
                let (mut tried, mut counts, mut worst) = (0, [0; 3], 0.0f64);
                while tried < 150 {
                    let m = b.min + V3::new(b.size().x * r(), b.size().y * r(), b.size().z * r());
                    if c.sd(m).abs() > *rho {
                        continue;
                    }
                    tried += 1;
                    let n = c.lead(m, 1e-6 * tol);
                    let ranked = c.ranked(n);
                    let (j1, j2) = (ranked[0].0, ranked.get(1).map_or(usize::MAX, |x| x.0));
                    let f: Box<dyn Fn(V3) -> f64> = if c.spread(n, 1e-6) > *rho && c.holds_half(n, m, *rho, tol) {
                        counts[0] += 1;
                        let h0 = c.reach(n);
                        Box::new(move |p| n.dot(p) - h0)
                    } else if own(&c.parts[j1], m).is_some() && c.holds_parts(&[j1], m, *rho, n, tol) {
                        counts[1] += 1;
                        Box::new(move |p| own(&c.parts[j1], p).unwrap())
                    } else if j2 != usize::MAX && pair(c, j1, j2, m).is_some() && c.holds_parts(&[j1, j2], m, *rho, n, tol) {
                        counts[2] += 1;
                        Box::new(move |p| pair(c, j1, j2, p).unwrap())
                    } else {
                        continue;
                    };
                    for _ in 0..40 {
                        let d = loop {
                            let d = V3::new(2.0 * r() - 1.0, 2.0 * r() - 1.0, 2.0 * r() - 1.0);
                            if d.len() <= 1.0 {
                                break d;
                            }
                        };
                        let p = m + d * *rho;
                        let (want, got) = (c.sd(p), f(p));
                        worst = worst.max((got - want).abs());
                        assert!((got - want).abs() <= tol + 1e-11 * c.scale, "{label}: at {p:?} (ball {m:?}, {rho}) the aspect reads {got}, the hull {want}");
                    }
                }
                eprintln!("{label}: of {tried} balls, {} half-spaces, {} pieces, {} pairs; worst {worst:e} (tol {tol:e})", counts[0], counts[1], counts[2]);
                assert!(counts.iter().sum::<usize>() * 3 > tried, "{label}: too few certified");
            });
        }
    });
}

/// `minkowski()` with convex operands against closed forms: a convex set plus a ball is the
/// set grown by the radius (its field less the radius, inside too), balls' radii add, and a
/// square plus a circle is the rounded rectangle; mixed operands against the dual.
#[test]
fn minkowski_sums() {
    let s = read(&format!("minkowski() {{ cube(size = [6, 4, 3], center = true); {} sphere(r = 0.7); }}", at(0.5, -0.25, 1.0)));
    assert!(s.exact());
    let c = hull_of(&s);
    assert!(c.is_sum());
    let w = check(c, 3000, 11, 1e-11 * c.scale, |p| cuboid(p - V3::new(0.5, -0.25, 1.0), V3::new(3.0, 2.0, 1.5)) - 0.7, "box and ball");
    eprintln!("box and ball: worst {w:e}");

    let s = read("minkowski() { cylinder(h = 4, r1 = 2, r2 = 1, center = false); sphere(r = 0.5); }");
    let c = hull_of(&s);
    let w = check(c, 3000, 12, 1e-11 * c.scale, |p| Solid::Frustum { h: 4.0, r1: 2.0, r2: 1.0 }.sd(p) - 0.5, "cone and ball");
    eprintln!("cone and ball: worst {w:e}");

    // A sum of a sum is one sum of three terms.
    let s = read("minkowski() { minkowski() { cube(size = 2, center = true); sphere(r = 0.3); } sphere(r = 0.2); }");
    let c = hull_of(&s);
    match &c.parts[0].kind {
        PartKind::Sum(t) => assert_eq!(t.len(), 3),
        other => panic!("{other:?}"),
    }
    check(c, 2000, 13, 1e-11 * c.scale, |p| cuboid(p, V3::new(1.0, 1.0, 1.0)) - 0.5, "sum of a sum");

    // A turned box and a cone, translated: against the dual.
    let s = read(&format!(
        "minkowski() {{ multmatrix([[0.36, -0.48, 0.8, 1], [0.8, 0.6, 0, 0], [-0.48, 0.64, 0.6, 2], [0, 0, 0, 1]]) cube(size = [2, 1, 3], center = true); {} cylinder(h = 2, r1 = 1, r2 = 0, center = false); }}",
        at(0.0, 1.0, -1.0)
    ));
    let w = check_dual(hull_of(&s), 300, 14, "turned box and cone");
    eprintln!("turned box and cone: worst {w:e} above the dual");

    // In the plane: a square and a circle, extruded.
    let s = read("linear_extrude(height = 2, center = false) minkowski() { square(size = [4, 2], center = true); circle(r = 0.5); }");
    let c = plane_hull(&s);
    assert!(c.is_sum() && c.planar);
    check(c, 3000, 15, 1e-11 * c.scale, |p| Shape2::Rect { half: V2::new(2.0, 1.0) }.sd(V2::new(p.x, p.y)) - 0.5, "rounded rectangle");

    // A union distributes: two boxes and a ball are two rounded boxes. Outside, the nearer
    // one's field; inside, material.
    let s = read(&format!("minkowski() {{ union() {{ {} cube(size = 2, center = true); {} cube(size = 2, center = true); }} sphere(r = 0.5); }}", at(-3.0, 0.0, 0.0), at(3.0, 0.0, 0.0)));
    let mut r = rng(16);
    for _ in 0..500 {
        let p = V3::new(12.0 * r() - 6.0, 4.0 * r() - 2.0, 4.0 * r() - 2.0);
        let want = (cuboid(p - V3::new(-3.0, 0.0, 0.0), V3::new(1.0, 1.0, 1.0)) - 0.5).min(cuboid(p - V3::new(3.0, 0.0, 0.0), V3::new(1.0, 1.0, 1.0)) - 0.5);
        let got = s.sd(p);
        assert_eq!(got < 0.0, want < 0.0, "at {p:?}: {got} for {want}");
        if want > 0.0 {
            assert!((got - want).abs() <= 1e-10, "at {p:?}: {got} for {want}");
        }
    }

    // Operands that are not convex pieces are refused by name.
    for (src, word) in [
        ("minkowski() { difference() { cube(size = 2); sphere(r = 1); } sphere(r = 1); }", "a difference"),
        ("minkowski() { polygon(points = [[0, 0], [4, 0], [4, 4], [2, 1], [0, 4]], paths = [[0, 1, 2, 3, 4]]); circle(r = 1); }", "a polygon that is not convex"),
        ("minkowski() { rotate_extrude() multmatrix([[1, 0, 0, 3], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) circle(r = 1); sphere(r = 1); }", "a rotate_extrude"),
    ] {
        let e = crate::read(src, &Options::default()).unwrap_err();
        assert!(e.contains("minkowski()") && e.contains(word), "{e}");
    }
    // One operand is itself; an empty child is left out, as OpenSCAD leaves out children
    // with no geometry.
    let a = read("minkowski() { cube(size = 2); }");
    assert!(matches!(a, Solid::Cuboid { .. } | Solid::Transform(_)));
    let b = read("minkowski() { cube(size = 2); group(); }");
    assert_eq!(b.sd(V3::new(3.0, 0.5, 0.5)), a.sd(V3::new(3.0, 0.5, 0.5)));

    // Written out as minkowski() of the pieces, and read back to the same field.
    let s = read(&format!("minkowski() {{ union() {{ cube(size = 2); {} sphere(r = 1); }} {} cylinder(h = 1, r1 = 0.5, r2 = 0.5, center = false); }}", at(4.0, 0.0, 0.0), at(0.0, 0.0, 1.0)));
    let text = crate::write::field_file(&s, "t").unwrap();
    assert!(text.contains("minkowski()"), "{text}");
    let back = read(&text);
    for _ in 0..100 {
        let p = V3::new(8.0 * r() - 2.0, 4.0 * r() - 2.0, 4.0 * r() - 1.0);
        assert_eq!(back.sd(p), s.sd(p));
    }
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

/// The bake's reads: every node of 40 bricks of 8 cells (0.25 mm) on the surface of the
/// fixture's rounded box, read to a quarter of a 16-bit step of the clamp band and only
/// until proven beyond it (as isc-view's cache reads them).
#[test]
#[ignore]
fn bake_bench() {
    let mut src = String::from("hull() {");
    for k in 0..8 {
        let s = |b: usize, v: f64| if k & b == 0 { -v } else { v };
        src += &format!("{} sphere(r = 3);", at(s(1, 12.0), s(2, 8.0), s(4, 4.0)));
    }
    src += "}";
    let s = read(&src);
    let c = hull_of(&s);
    let h = 0.25;
    let clamp = h * 3f64.sqrt();
    let tol = clamp / (4.0 * 32767.0);
    let side = 8.0 * h;
    let mut r = rng(5);
    let mut bricks = Vec::new();
    while bricks.len() < 40 {
        // A brick whose box the surface passes through.
        let p = V3::new(40.0 * r() - 20.0, 30.0 * r() - 15.0, 18.0 * r() - 9.0);
        let o = V3::new((p.x / side).floor() * side, (p.y / side).floor() * side, (p.z / side).floor() * side);
        if c.sd(o + V3::new(side, side, side) * 0.5).abs() < side * 0.87 {
            bricks.push(o);
        }
    }
    let nodes: Vec<V3> = bricks.iter().flat_map(|&o| (0..729).map(move |n| o + V3::new((n % 9) as f64, ((n / 9) % 9) as f64, (n / 81) as f64) * h)).collect();
    for (label, tol) in [("a quarter step", tol), ("h/256", h / 256.0), ("h/64", h / 64.0)] {
        for x in &PROBE {
            x.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        let t = std::time::Instant::now();
        let got: Vec<f64> = nodes.iter().map(|&p| c.sd_within(p, tol, clamp)).collect();
        let us = t.elapsed().as_secs_f64() * 1e6 / nodes.len() as f64;
        let n = nodes.len() as f64;
        let counts: Vec<f64> = (0..4).map(|i| PROBE[i].load(std::sync::atomic::Ordering::Relaxed) as f64 / n).collect();
        let g = |i: usize| counts[i];
        eprintln!("  held now: {}", super::held_count());
        // Against the exact field, as the cache stores it (clamped to the band).
        let worst = nodes.iter().zip(&got).step_by(7).map(|(&p, &v)| (v.clamp(-clamp, clamp) - c.sd(p).clamp(-clamp, clamp)).abs()).fold(0.0, f64::max);
        eprintln!("{label}: {us:.2} us a node over {} nodes, worst stored error {worst:e} (tol {tol:e}); bounds {:.1}, tie solves {:.1}, part supports {:.1}, splits {:.1}", nodes.len(), g(0), g(1), g(2), g(3));
        for (k, (&p, &v)) in nodes.iter().zip(&got).enumerate().step_by(7) {
            let e = c.sd(p);
            if (v.clamp(-clamp, clamp) - e.clamp(-clamp, clamp)).abs() > tol * 1.0001 {
                eprintln!("  node {k} at {p:?}: read {v}, exact {e}, previous node {:?}", nodes.get(k.wrapping_sub(1)));
                break;
            }
        }
        assert!(worst <= tol * 1.0001, "{label}: {worst} past {tol}");
    }
}

/// The bake's reads (as `bake_bench`, at h / 256) on each hull of tests/fixtures/hull.scad.
#[test]
#[ignore]
fn bake_bench_fixture() {
    let corners = |r: &str, xs: [f64; 2], ys: [f64; 2], zs: &[f64]| {
        let mut out = String::new();
        for &x in &xs {
            for &y in &ys {
                for &z in zs {
                    out += &format!("{} {r};", at(x, y, z));
                }
            }
        }
        out
    };
    let hulls = [
        ("rounded box", format!("hull() {{ {} }}", corners("sphere(r = 3)", [-12.0, 12.0], [-8.0, 8.0], &[-4.0, 4.0]))),
        ("rounded plate", format!("hull() {{ {} }}", corners("cylinder(h = 4, r1 = 4, r2 = 4, center = false)", [-10.0, 10.0], [-6.0, 6.0], &[0.0]))),
        ("2D slot", format!("linear_extrude(height = 6, center = false) hull() {{ {} circle(r = 4); {} circle(r = 4); {} square(size = [6, 6], center = true); }}", at(-14.0, 0.0, 0.0), at(14.0, 0.0, 0.0), at(0.0, 9.0, 0.0))),
        ("cone and box", "hull() { cylinder(h = 16, r1 = 8, r2 = 2, center = false); multmatrix([[0.6124, -0.3536, 0.7071, 10], [0.6124, 0.6124, -0.5, 0], [-0.5, 0.7071, 0.5, 2], [0, 0, 0, 1]]) cube(size = [6, 6, 10], center = true); }".to_string()),
        ("hull of capsules", format!("hull() {{ hull() {{ {} sphere(r = 4); {} sphere(r = 4); }} hull() {{ {} sphere(r = 2); {} sphere(r = 2); }} }}", at(-10.0, 0.0, 0.0), at(10.0, 0.0, 0.0), at(0.0, -12.0, 0.0), at(0.0, 12.0, 6.0))),
    ];
    let h = 0.25;
    let clamp = h * 3f64.sqrt();
    let tol = h / 256.0;
    let side = 8.0 * h;
    for (label, src) in hulls {
        let s = read(&src);
        let b = s.bounds();
        let mut r = rng(5);
        let mut bricks = Vec::new();
        while bricks.len() < 40 {
            let p = b.min + V3::new(b.size().x * r(), b.size().y * r(), b.size().z * r());
            let o = V3::new((p.x / side).floor() * side, (p.y / side).floor() * side, (p.z / side).floor() * side);
            if s.sd(o + V3::new(side, side, side) * 0.5).abs() < side * 0.87 {
                bricks.push(o);
            }
        }
        let nodes: Vec<V3> = bricks.iter().flat_map(|&o| (0..729).map(move |n| o + V3::new((n % 9) as f64, ((n / 9) % 9) as f64, (n / 81) as f64) * h)).collect();
        let (c, plane) = match &s {
            Solid::Hull(x) => (&x.convex, false),
            Solid::Extrude { shape, .. } => match &**shape {
                Shape2::Hull(x) => (&x.convex, true),
                _ => panic!(),
            },
            _ => panic!(),
        };
        let at2 = |p: V3| if plane { V3::new(p.x, p.y, 0.0) } else { p };
        for x in &PROBE {
            x.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        let t = std::time::Instant::now();
        let got: Vec<f64> = nodes.iter().map(|&p| c.sd_within(at2(p), tol, clamp)).collect();
        let us = t.elapsed().as_secs_f64() * 1e6 / nodes.len() as f64;
        let n = nodes.len() as f64;
        let g: Vec<f64> = (0..6).map(|i| PROBE[i].load(std::sync::atomic::Ordering::Relaxed) as f64 / n).collect();
        eprintln!("  {label}: visits {:.1}, bounds {:.2}, tie solves {:.2}, part supports {:.1}, splits {:.2}", g[4], g[0], g[1], g[2], g[3]);
        let worst = nodes.iter().zip(&got).step_by(13).map(|(&p, &v)| (v.clamp(-clamp, clamp) - c.sd(at2(p)).clamp(-clamp, clamp)).abs()).fold(0.0, f64::max);
        eprintln!("{label}: {us:.2} us a node over {} nodes, worst stored error {worst:e} (tol {tol:e})", nodes.len());
        assert!(worst <= tol * 1.0001, "{label}");
    }
}

/// `bake_bench`'s rounded box, its bricks read one per thread at once as the bake does,
/// against the same reads on one thread: what threads cost per read.
#[test]
#[ignore]
fn bake_bench_threads() {
    let mut src = String::from("hull() {");
    for k in 0..8 {
        let s = |b: usize, v: f64| if k & b == 0 { -v } else { v };
        src += &format!("{} sphere(r = 3);", at(s(1, 12.0), s(2, 8.0), s(4, 4.0)));
    }
    src += "}";
    let s = read(&src);
    let c = hull_of(&s);
    let (h, side) = (0.25, 2.0);
    let clamp = h * 3f64.sqrt();
    let mut r = rng(5);
    let mut bricks = Vec::new();
    while bricks.len() < 320 {
        let p = V3::new(40.0 * r() - 20.0, 30.0 * r() - 15.0, 18.0 * r() - 9.0);
        let o = V3::new((p.x / side).floor() * side, (p.y / side).floor() * side, (p.z / side).floor() * side);
        if c.sd(o + V3::new(1.0, 1.0, 1.0)).abs() < side * 0.87 {
            bricks.push(o);
        }
    }
    let read_brick = |o: &V3| (0..729).map(|n| c.sd_within(*o + V3::new((n % 9) as f64, ((n / 9) % 9) as f64, (n / 81) as f64) * h, h / 256.0, clamp)).sum::<f64>();
    let n = (bricks.len() * 729) as f64;
    let t = std::time::Instant::now();
    let one: f64 = bricks.iter().map(read_brick).sum();
    let single = t.elapsed().as_secs_f64();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let t = std::time::Instant::now();
    let chunks: Vec<&[V3]> = bricks.chunks(bricks.len().div_ceil(threads)).collect();
    let all: f64 = std::thread::scope(|sc| chunks.iter().map(|ch| sc.spawn(|| ch.iter().map(read_brick).sum::<f64>())).collect::<Vec<_>>().into_iter().map(|j| j.join().unwrap()).sum());
    let multi = t.elapsed().as_secs_f64();
    eprintln!("one thread {:.2} us a node; {threads} threads {:.2} us a node of wall time ({:.2} per thread) ({one} {all})", single * 1e6 / n, multi * 1e6 / n, multi * 1e6 * threads as f64 / n);
}

/// `bake_bench_fixture` for tests/fixtures/minkowski.scad's sums, and what the full zero rule
/// costs at their exact zeros (nodes on faces placed on the grid).
#[test]
#[ignore]
fn bake_bench_minkowski() {
    let sums = [
        ("box and ball", "minkowski() { cube(size = [20, 12, 6], center = true); sphere(r = 2); }".to_string()),
        ("plate and cylinder", "minkowski() { cube(size = [20, 12, 4], center = true); cylinder(h = 2, r1 = 3, r2 = 3, center = true); }".to_string()),
        ("square and circle", "linear_extrude(height = 6, center = false) minkowski() { square(size = [20, 8], center = true); circle(r = 3); }".to_string()),
        ("turned box and cone", "minkowski() { multmatrix([[0.6124, -0.3536, 0.7071, 0], [0.6124, 0.6124, -0.5, 0], [-0.5, 0.7071, 0.5, 0], [0, 0, 0, 1]]) cube(size = [10, 4, 6], center = true); cylinder(h = 4, r1 = 3, r2 = 0, center = false); }".to_string()),
    ];
    let h = 0.25;
    let clamp = h * 3f64.sqrt();
    let tol = h / 256.0;
    let side = 8.0 * h;
    for (label, src) in sums {
        let s = read(&src);
        let b = s.bounds();
        let mut r = rng(5);
        let mut bricks = Vec::new();
        while bricks.len() < 20 {
            let p = b.min + V3::new(b.size().x * r(), b.size().y * r(), b.size().z * r());
            let o = V3::new((p.x / side).floor() * side, (p.y / side).floor() * side, (p.z / side).floor() * side);
            if s.sd(o + V3::new(side, side, side) * 0.5).abs() < side * 0.87 {
                bricks.push(o);
            }
        }
        let nodes: Vec<V3> = bricks.iter().flat_map(|&o| (0..729).map(move |n| o + V3::new((n % 9) as f64, ((n / 9) % 9) as f64, (n / 81) as f64) * h)).collect();
        let (c, plane) = match &s {
            Solid::Hull(x) => (&x.convex, false),
            Solid::Extrude { shape, .. } => match &**shape {
                Shape2::Hull(x) => (&x.convex, true),
                _ => panic!(),
            },
            _ => panic!(),
        };
        let at2 = |p: V3| if plane { V3::new(p.x, p.y, 0.0) } else { p };
        for x in &PROBE {
            x.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        let t = std::time::Instant::now();
        let _got: Vec<f64> = nodes.iter().map(|&p| c.sd_within(at2(p), tol, clamp)).collect();
        let us = t.elapsed().as_secs_f64() * 1e6 / nodes.len() as f64;
        let n = nodes.len() as f64;
        let g: Vec<f64> = (0..6).map(|i| PROBE[i].load(std::sync::atomic::Ordering::Relaxed) as f64 / n).collect();
        eprintln!("{label}: {us:.2} us a node; visits {:.1}, bounds {:.2}, tie solves {:.2}, part supports {:.1}, splits {:.2}", g[4], g[0], g[1], g[2], g[3]);
        let zeros: Vec<V3> = nodes.iter().copied().filter(|&p| c.sd_within(at2(p), tol, clamp) == 0.0).collect();
        let t = std::time::Instant::now();
        for &p in zeros.iter().take(50) {
            let _ = s.inside(p);
        }
        eprintln!("  {} exact zeros of {}; the zero rule {:.2} ms each", zeros.len(), nodes.len(), t.elapsed().as_secs_f64() * 1e3 / zeros.len().clamp(1, 50) as f64);
    }
}
