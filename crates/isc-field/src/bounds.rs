//! The solid's tight bounding box.
//!
//! `Solid::bounds` is conservative: transforms box their child's box, and intersections and
//! differences keep their operands' boxes. `resize()` needs the real extent.
//!
//! **From the tree first.** Every primitive's support (how far it reaches along a
//! direction) has a closed form, a transform carries the direction through its map, and a
//! union reaches as far as its farthest operand. So any solid built from primitives,
//! transforms and unions has its extent exactly, with no search.
//!
//! **Search only below intersections and differences**, which can only reach less than
//! their operands. The structural reach is then an upper bound, and the face is found:
//!
//! - at the bound itself when material sits in a thin slab just under it (a face the cut
//!   left standing: one box finds it);
//! - otherwise by climbing: material is seeded from a coarse octree over the box (cells
//!   of 1/64 of the part, each dropped where the field proves it empty), and from the
//!   highest seeds the climb goes up to the surface along the axis, then sideways along
//!   the surface while that gains. Every point the climb accepts is material, so the face
//!   is never placed past the solid, and smooth or flat extremes come out to rounding.
//!
//! A face found by climbing is a measurement, not a proof: a feature thinner than the
//! seeding cells, standing above every seed's climb, could be missed. `Extreme::certified`
//! says which faces reached their proven bound.

use crate::geom::{Aabb, V2, V3};
use crate::solid::{Shape2, Solid};

/// How far the shape reaches along d (the max of d . x over its points), and whether that
/// is exact (false below an intersection or a difference, where it is an upper bound).
pub fn support2(s: &Shape2, d: V2) -> (f64, bool) {
    match s {
        Shape2::Empty => (f64::NEG_INFINITY, true),
        Shape2::Circle { r } => (r * d.len(), true),
        Shape2::Rect { half } => (half.x * d.x.abs() + half.y * d.y.abs(), true),
        Shape2::Polygon(p) => (p.paths.iter().flatten().map(|&i| p.points[i].dot(d)).fold(f64::NEG_INFINITY, f64::max), true),
        Shape2::Edges(e) => (e.edges.iter().flatten().map(|q| q.dot(d)).fold(f64::NEG_INFINITY, f64::max), true),
        // The curves' own extremes along d, not their control points'.
        Shape2::Outline(o) => (o.support(d), true),
        Shape2::Hull(h) => (h.convex.reach(V3::new(d.x, d.y, 0.0)), true),
        Shape2::Transform(t) => {
            let m = t.to_parent.m;
            let dc = V2::new(m[0][0] * d.x + m[1][0] * d.y, m[0][1] * d.x + m[1][1] * d.y);
            let (v, e) = support2(&t.child, dc);
            (v + t.to_parent.t.dot(d), e)
        }
        Shape2::Union(u) => u.kids.iter().map(|k| support2(k, d)).fold((f64::NEG_INFINITY, true), |a, b| (a.0.max(b.0), a.1 && b.1)),
        Shape2::Intersection(k) => (k.iter().map(|k| support2(k, d).0).fold(f64::INFINITY, f64::min), false),
        Shape2::Difference(x) => (support2(&x.0, d).0, false),
    }
}

/// The same for a solid.
pub fn support(s: &Solid, d: V3) -> (f64, bool) {
    match s {
        Solid::Empty => (f64::NEG_INFINITY, true),
        Solid::Sphere { r } => (r * d.len(), true),
        Solid::Cuboid { half } => (half.x * d.x.abs() + half.y * d.y.abs() + half.z * d.z.abs(), true),
        Solid::Frustum { h, r1, r2 } => {
            let dr = d.x.hypot(d.y);
            ((r1 * dr).max(r2 * dr + h * d.z), true)
        }
        Solid::Extrude { shape, h } => {
            let (v, e) = support2(shape, V2::new(d.x, d.y));
            (v + (h * d.z).max(0.0), e)
        }
        Solid::Revolve(r) => {
            // A meridian point (rho, z), rho >= 0, reaches rho |d_xy| + z d_z at its best
            // angle: the shape's support along (|d_xy|, d_z).
            support2(&r.shape, V2::new(d.x.hypot(d.y), d.z))
        }
        // Exact without a twist, an upper bound with one (sweep.rs).
        Solid::Twist(t) => t.support(d),
        // Exact: the shape's support along the best reach in the wedge (sweep.rs).
        Solid::Sector(s) => s.support(d),
        // Exact: the helix's farthest point plus the wire (helix.rs).
        Solid::Spring(s) => (s.support_local(crate::helix::frame_dir(&s.frame, d)), true),
        // Exact along the axis and across it, an upper bound otherwise (helix.rs).
        Solid::Helix(h) => h.support_local(crate::helix::frame_dir(&h.frame, d)),
        Solid::Hull(h) => (h.convex.reach(d), true),
        Solid::Polyhedron(m) => (m.tris.iter().flatten().map(|&i| m.points[i as usize].dot(d)).fold(f64::NEG_INFINITY, f64::max), true),
        Solid::Transform(t) => {
            let m = t.to_parent.m;
            let dc = V3::new(m[0][0] * d.x + m[1][0] * d.y + m[2][0] * d.z, m[0][1] * d.x + m[1][1] * d.y + m[2][1] * d.z, m[0][2] * d.x + m[1][2] * d.y + m[2][2] * d.z);
            let (v, e) = support(&t.child, dc);
            (v + t.to_parent.t.dot(d), e)
        }
        Solid::Union(u) => u.kids.iter().map(|k| support(k, d)).fold((f64::NEG_INFINITY, true), |a, b| (a.0.max(b.0), a.1 && b.1)),
        Solid::Intersection(k) => (k.iter().map(|k| support(k, d).0).fold(f64::INFINITY, f64::min), false),
        Solid::Difference(x) => (support(&x.0, d).0, false),
    }
}

fn split(b: &Aabb, mut f: impl FnMut(Aabb)) {
    let c = b.center();
    for k in 0..8 {
        let lo = V3::new(if k & 1 == 0 { b.min.x } else { c.x }, if k & 2 == 0 { b.min.y } else { c.y }, if k & 4 == 0 { b.min.z } else { c.z });
        let hi = V3::new(if k & 1 == 0 { c.x } else { b.max.x }, if k & 2 == 0 { c.y } else { b.max.y }, if k & 4 == 0 { c.z } else { b.max.z });
        f(Aabb::new(lo, hi));
    }
}

/// Highest point of material along e from p (which is material), by bisection toward
/// `limit` (a coordinate along e no material passes).
fn climb(s: &Solid, p: V3, e: V3, limit: f64) -> V3 {
    let room = limit - p.dot(e);
    if room <= 0.0 {
        return p;
    }
    if s.inside(p + e * room) {
        return p + e * room;
    }
    let (mut lo, mut hi) = (0.0, room);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if s.inside(p + e * mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    p + e * lo
}

/// The farthest point of the solid along `axis` (toward + when `up`), given the box `start`
/// that holds it and whose face is a bound on it: (the best point of material found, a
/// certified bound no material passes).
fn extreme(s: &Solid, start: Aabb, axis: usize, up: bool, cert: f64) -> Result<Extreme, String> {
    let sign = if up { 1.0 } else { -1.0 };
    let e = V3::ZERO.with(axis, sign);
    let reach = |b: &Aabb| if up { b.max.get(axis) } else { -b.min.get(axis) };
    let top = reach(&start);
    let scale = start.size().max_comp().max(1e-300);

    // A flat face at the bound: material in a thin slab under it settles it at once.
    let thin = scale * 1e-12;
    let mut slab = start;
    if up {
        slab.min = slab.min.with(axis, (top - thin).max(start.min.get(axis)));
    } else {
        slab.max = slab.max.with(axis, (-top + thin).min(start.max.get(axis)));
    }
    let mut stack = vec![slab];
    let mut opened = 0;
    while let Some(b) = stack.pop() {
        opened += 1;
        if opened > 20_000 {
            break;
        }
        let c = b.center();
        if s.sd(c) > b.size().len() / 2.0 {
            continue;
        }
        if s.inside(c) {
            return Ok(Extreme { at: sign * top, bound: sign * top, certified: true });
        }
        let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
        let sz = b.size();
        if sz.get(u).max(sz.get(w)) <= cert {
            continue;
        }
        let (cu, cw) = (c.get(u), c.get(w));
        for k in 0..4 {
            let mut child = b;
            if k & 1 == 0 {
                child.max = child.max.with(u, cu);
            } else {
                child.min = child.min.with(u, cu);
            }
            if k & 2 == 0 {
                child.max = child.max.with(w, cw);
            } else {
                child.min = child.min.with(w, cw);
            }
            stack.push(child);
        }
    }

    // Seeds: material at the centers of the cells of a coarse octree over the box, cells
    // dropped where the field proves them empty. Searching highest first instead stalls
    // wherever the field under-reads the distance across empty space (a non-uniform
    // scale, a cut-away volume), so the whole box is sampled once.
    let mut seeds: Vec<V3> = Vec::new();
    let leaf = start.size().max_comp() / 64.0;
    let mut stack = vec![start];
    while let Some(b) = stack.pop() {
        let c = b.center();
        if s.sd(c) > b.size().len() / 2.0 {
            continue;
        }
        if b.size().max_comp() <= leaf {
            if s.inside(c) {
                seeds.push(c);
            }
            continue;
        }
        split(&b, |child| stack.push(child));
    }
    if seeds.is_empty() {
        return Err(format!("no material found along axis {axis} at 1/64 of the part's size"));
    }
    // Climb from the highest few: up to the surface along e, then along the surface while
    // that gains.
    seeds.sort_by(|a, b| b.dot(e).total_cmp(&a.dot(e)));
    seeds.truncate(8);
    let mut p = seeds[0];
    for &seed in &seeds {
        let q = surface_climb(s, seed, e, top, scale);
        if q.dot(e) > p.dot(e) {
            p = q;
        }
    }
    let found = p.dot(e);
    Ok(Extreme { at: sign * found, bound: sign * top, certified: top - found <= cert })
}

/// From material at p, the highest point of material reachable by climbing: up to the
/// surface along e, then sideways along the surface while that gains.
fn surface_climb(s: &Solid, p: V3, e: V3, limit: f64, scale: f64) -> V3 {
    let mut p = climb(s, p, e, limit);
    let mut step = scale * 1e-2;
    let h = scale * 1e-7;
    // The two axes across e, both ways: where a cut's edge meets a curved face, the way
    // along the surface leaves the solid, and only a move along the edge gains.
    let axis = (0..3).find(|&k| e.get(k) != 0.0).unwrap_or(0);
    let (u, w) = (V3::ZERO.with((axis + 1) % 3, 1.0), V3::ZERO.with((axis + 2) % 3, 1.0));
    let mut rounds = 0;
    while step > scale * 1e-15 && rounds < 20_000 {
        rounds += 1;
        let n = s.normal(p, h);
        let t = e - n * e.dot(n);
        let mut gained = false;
        for d in [t.unit(), u, -u, w, -w] {
            if d == V3::ZERO {
                continue;
            }
            // Across by a step, back down a step into material, then up to the surface.
            let q = p + d * step - e * step;
            if s.inside(q) {
                let r = climb(s, q, e, limit);
                if r.dot(e) > p.dot(e) {
                    p = r;
                    gained = true;
                    break;
                }
            }
        }
        if !gained {
            step *= 0.5;
        }
    }
    p
}

/// One face of the tight box: the material found there, and how far past it the field
/// has proven nothing lies.
#[derive(Clone, Copy, Debug)]
pub struct Extreme {
    pub at: f64,
    pub bound: f64,
    /// Whether `at` is within `cert` of `bound`, the bound the tree proves; otherwise `at`
    /// was measured by climbing.
    pub certified: bool,
}

/// The tight box: exact from the tree where it can be. A face that needs the search is
/// the best point of material found, with nothing past it by more than `cert` (certified),
/// and in practice far less: the climb along the surface settles smooth extremes to
/// rounding.
pub fn tight(s: &Solid, cert: f64) -> Result<Aabb, String> {
    tight_report(s, cert).map(|t| t.0)
}

/// The tight box, and whether every searched face is certified to `cert`.
pub fn tight_report(s: &Solid, cert: f64) -> Result<(Aabb, bool), String> {
    let rough = s.bounds();
    if rough.is_empty() {
        return Ok((Aabb::EMPTY, true));
    }
    let mut all = true;
    let mut lo = [0.0; 3];
    let mut hi = [0.0; 3];
    let mut exact = [[true; 2]; 3];
    for axis in 0..3 {
        let e = V3::ZERO.with(axis, 1.0);
        let (h, eh) = support(s, e);
        let (l, el) = support(s, -e);
        hi[axis] = h;
        lo[axis] = -l;
        exact[axis] = [el, eh];
    }
    let start = Aabb::new(V3::new(lo[0], lo[1], lo[2]), V3::new(hi[0], hi[1], hi[2]));
    if !(start.min.x.is_finite() && start.max.x.is_finite() && start.min.y.is_finite() && start.max.y.is_finite() && start.min.z.is_finite() && start.max.z.is_finite()) {
        return Err("the solid's extent is not finite".into());
    }
    for axis in 0..3 {
        if !exact[axis][0] {
            let x = extreme(s, start, axis, false, cert)?;
            lo[axis] = x.at;
            all &= x.certified;
        }
        if !exact[axis][1] {
            let x = extreme(s, start, axis, true, cert)?;
            hi[axis] = x.at;
            all &= x.certified;
        }
    }
    Ok((Aabb::new(V3::new(lo[0], lo[1], lo[2]), V3::new(hi[0], hi[1], hi[2])), all))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Options;

    fn solid(src: &str) -> Solid {
        crate::read(src, &Options::default()).unwrap().solid
    }

    #[test]
    fn structural_extents_are_exact() {
        let c = solid("multmatrix([[0.6, -0.8, 0, 0.3], [0.8, 0.6, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) union() { cube(size = [3, 4, 5]); cylinder(h = 2, r1 = 1, r2 = 3); }");
        let b = tight(&c, 0.05).unwrap();
        // The cube's corner (3, 4) rotated: x = 0.6 * 3 - 0.8 * 4 + 0.3; the cone's top rim
        // reaches 3 in every direction.
        assert_eq!(b.max.z, 5.0);
        assert!((b.max.x - 3.3).abs() < 1e-12, "{b:?}");
        assert!((b.min.x - (0.3 - 0.8 * 4.0)).abs() < 1e-12, "{b:?}");
    }

    #[test]
    fn searched_extents() {
        // A lens: the sphere cut by a box whose face is inside it.
        let s = solid("intersection() { sphere(r = 10); multmatrix([[1, 0, 0, 8], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) cube(size = 20, center = true); }");
        let b = tight(&s, 0.05).unwrap();
        assert!((b.min.x + 2.0).abs() < 1e-8, "{b:?}");
        assert!((b.max.x - 10.0).abs() < 1e-8, "{b:?}");
        assert!((b.max.y - 10.0).abs() < 1e-8, "{b:?}");
        // A plate whose top face survives the holes cut through it.
        let p = solid("difference() { cube(size = [10, 10, 2]); multmatrix([[1, 0, 0, 5], [0, 1, 0, 5], [0, 0, 1, -1], [0, 0, 0, 1]]) cylinder(h = 4, r = 2); }");
        let b = tight(&p, 0.05).unwrap();
        assert!((b.max.z - 2.0).abs() < 1e-9 && (b.max.x - 10.0).abs() < 1e-9, "{b:?}");
    }
}
