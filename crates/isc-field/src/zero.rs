//! Inside or outside where the field reads exactly zero.
//!
//! Booleans built from `min` and `max` read zero on the surface, and also on faces two
//! operands share: the crack between two cubes placed face to face (material on both
//! sides) and the skin left where a cut is flush with a face (air on both sides). Solid
//! modeling means the regularized result, so the crack is material and the skin is air.
//! The value alone cannot say which, but the field around the point can: the sign just
//! beside it.
//!
//! At a zero, each node's behaviour near p is read to first order as two open cones of
//! directions: `n`, the directions in which it turns negative, and `p`, those in which it
//! turns positive. A smooth piece of surface with outward normal g gives the half spaces
//! g . d < 0 and g . d > 0. `min` unites the operands' negative cones and intersects their
//! positive ones; `max` the reverse; negation swaps them; a transform carries the normals
//! through the map. A point is inside when some direction leads into the material
//! (`n` is not empty). On a crack both sides are negative, so the crack is inside; on a
//! skin neither is, so the skin is outside; on a true surface one side is, so the surface
//! belongs to the solid.
//!
//! This is the rule libfive's feature evaluator applies (Keeter, `eval_feature.cpp`),
//! written here for exact distance primitives, whose derivative fails exactly at their
//! surface, so each primitive supplies its own surface normals. Nothing in it has a size:
//! it reads only signs and directions, and it is asked only where the value is exactly
//! zero. Every value the field returns stays as it was.
//!
//! Cones are unions of conjunctions, each conjunction the open cone where every listed
//! g has g . d < 0. Whether a conjunction is empty is decided exactly by the candidate
//! directions every such cone in three dimensions must contain one of
//! (`Conj::feasible`).

use crate::geom::{Affine, Affine2, V2, V3};

/// The open cone of directions d with g . d < 0 for every g listed (all of space when
/// none is).
pub type Conj = Vec<V3>;

/// A union of conjunctions.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cone(pub Vec<Conj>);

impl Cone {
    pub fn all() -> Cone {
        Cone(vec![Vec::new()])
    }

    pub fn none() -> Cone {
        Cone(Vec::new())
    }

    /// The open half space g . d < 0.
    pub fn below(g: V3) -> Cone {
        if g == V3::ZERO {
            Cone::none()
        } else {
            Cone(vec![vec![g]])
        }
    }

    pub fn or(mut self, o: Cone) -> Cone {
        for c in o.0 {
            if !self.0.contains(&c) {
                self.0.push(c);
            }
        }
        self
    }

    pub fn and(&self, o: &Cone) -> Cone {
        let mut out = Cone::none();
        for a in &self.0 {
            for b in &o.0 {
                let mut c = a.clone();
                for g in b {
                    if !c.contains(g) {
                        c.push(*g);
                    }
                }
                if feasible(&c) && !out.0.contains(&c) {
                    out.0.push(c);
                }
            }
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        !self.0.iter().any(|c| feasible(c))
    }

    /// The cone seen from the parent of a linear map d' = A d: g' . (A d) = (A^T g') . d.
    fn pull(&self, f: impl Fn(V3) -> V3) -> Cone {
        Cone(self.0.iter().map(|c| c.iter().map(|&g| f(g)).collect()).collect())
    }
}

/// Whether some direction d has g . d < 0 for every g in the conjunction.
///
/// When the open cone is not empty its closure is a full-dimensional polyhedral cone, and
/// in three dimensions the sum of these candidates that lie in the closure is inside the
/// open cone: each -g; each line two planes share, either way (the edges of a pointed
/// cone); and, on each plane, the direction away from each other g (the sides of a wedge
/// or half space, whose edges a pointed cone's construction misses). When it is empty no
/// such sum passes the strict test. Candidates are tested against the closure (<= 0) and
/// the sum strictly (< 0).
pub fn feasible(c: &[V3]) -> bool {
    if c.is_empty() {
        return true;
    }
    if c.contains(&V3::ZERO) {
        return false;
    }
    // Each candidate with the planes it was built to lie on, which its test skips: a
    // direction constructed on a plane is on it, whatever its last bits say.
    let mut cands: Vec<(V3, usize, usize)> = Vec::new();
    for (i, &gi) in c.iter().enumerate() {
        cands.push((-gi, usize::MAX, usize::MAX));
        for (j, &gj) in c.iter().enumerate() {
            if i < j {
                let x = gi.cross(gj);
                cands.push((x, i, j));
                cands.push((-x, i, j));
            }
            if i != j {
                // -gj with its component along gi removed: on plane i, away from gj.
                let along = gj.dot(gi) / gi.dot(gi);
                cands.push((-(gj - gi * along), i, usize::MAX));
            }
        }
    }
    let mut sum = V3::ZERO;
    for (d, i, j) in cands {
        if d != V3::ZERO && c.iter().enumerate().all(|(k, g)| k == i || k == j || g.dot(d) <= 0.0) {
            sum = sum + d.unit();
        }
    }
    sum != V3::ZERO && c.iter().all(|g| g.dot(sum) < 0.0)
}

/// A node's behaviour near a point: the directions in which it turns negative and those
/// in which it turns positive.
#[derive(Clone, Debug, PartialEq)]
pub struct Local {
    pub n: Cone,
    pub p: Cone,
}

impl Local {
    /// The node's value is v; at a nonzero value every direction keeps its sign.
    pub fn of_value(v: f64) -> Local {
        if v < 0.0 {
            Local { n: Cone::all(), p: Cone::none() }
        } else if v > 0.0 {
            Local { n: Cone::none(), p: Cone::all() }
        } else {
            // A zero with no surface structure known: no direction proven either way.
            Local { n: Cone::none(), p: Cone::none() }
        }
    }

    /// A smooth surface with outward normal g.
    pub fn surface(g: V3) -> Local {
        Local { n: Cone::below(g), p: Cone::below(-g) }
    }

    pub fn flipped(self) -> Local {
        Local { n: self.p, p: self.n }
    }

    /// Carries the cones from a child read through a 3D map to the parent.
    pub fn pull3(&self, to_child: &Affine) -> Local {
        let m = to_child.m;
        let f = |g: V3| V3::new(m[0][0] * g.x + m[1][0] * g.y + m[2][0] * g.z, m[0][1] * g.x + m[1][1] * g.y + m[2][1] * g.z, m[0][2] * g.x + m[1][2] * g.y + m[2][2] * g.z);
        Local { n: self.n.pull(f), p: self.p.pull(f) }
    }

    /// The same for a 2D map; 2D normals ride in x and y.
    pub fn pull2(&self, to_child: &Affine2) -> Local {
        let m = to_child.m;
        let f = |g: V3| V3::new(m[0][0] * g.x + m[1][0] * g.y, m[0][1] * g.x + m[1][1] * g.y, 0.0);
        Local { n: self.n.pull(f), p: self.p.pull(f) }
    }

    /// A 2D shape's cones lifted to 3D through any map of its plane coordinates' normals.
    pub fn lift(&self, f: impl Fn(V3) -> V3) -> Local {
        Local { n: self.n.pull(&f), p: self.p.pull(&f) }
    }
}

/// min over operands: only those at the least value matter.
pub fn lmin(items: Vec<(f64, &dyn Fn() -> Local)>) -> Local {
    let m = items.iter().map(|i| i.0).fold(f64::INFINITY, f64::min);
    let mut n = Cone::none();
    let mut p: Option<Cone> = None;
    for (v, l) in items {
        if v == m {
            let l = l();
            n = n.or(l.n);
            p = Some(match p {
                None => l.p,
                Some(q) => q.and(&l.p),
            });
        }
    }
    Local { n, p: p.unwrap_or_else(Cone::none) }
}

/// max over operands: only those at the greatest value matter.
pub fn lmax(items: Vec<(f64, &dyn Fn() -> Local)>) -> Local {
    let m = items.iter().map(|i| i.0).fold(f64::NEG_INFINITY, f64::max);
    let mut n: Option<Cone> = None;
    let mut p = Cone::none();
    for (v, l) in items {
        if v == m {
            let l = l();
            p = p.or(l.p);
            n = Some(match n {
                None => l.n,
                Some(q) => q.and(&l.n),
            });
        }
    }
    Local { n: n.unwrap_or_else(Cone::none), p }
}

/// A box's (or rectangle's) surface at a point on it: the faces the point lies on, as
/// the max of their planes. `q` is |p| - half per axis, `s` the signs of p.
pub fn box_local(q: &[f64], s: &[f64]) -> Local {
    let m = q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if m != 0.0 || q.iter().any(|&x| x > 0.0) {
        // Outside, off the faces: the value is not zero here.
        return Local::of_value(if m > 0.0 || q.iter().any(|&x| x > 0.0) { 1.0 } else { -1.0 });
    }
    let mut n: Option<Cone> = None;
    let mut p = Cone::none();
    for (k, &qk) in q.iter().enumerate() {
        if qk == 0.0 {
            let mut g = [0.0; 3];
            g[k] = if s[k] < 0.0 { -1.0 } else { 1.0 };
            let g = V3::new(g[0], g[1], g[2]);
            n = Some(match n {
                None => Cone::below(g),
                Some(c) => c.and(&Cone::below(g)),
            });
            p = p.or(Cone::below(-g));
        }
    }
    Local { n: n.unwrap_or_else(Cone::none), p }
}

/// An even-odd polygon's boundary at a point on it, from the edges through the point.
///
/// The edges through p cut the directions around it into sectors, and crossing an edge
/// flips even-odd parity, so the sectors alternate between inside and outside. Each
/// sector's side is read by counting crossings from a point an infinitesimal step into
/// it (`parity`); the negative cone is the union of the inside sectors.
pub fn polygon_local(p: V2, edges: &[(V2, V2)]) -> Local {
    let on = |a: V2, b: V2| {
        let ab = b - a;
        let l2 = ab.dot(ab);
        let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
        (p - a - ab * t).len() == 0.0
    };
    let mut rays: Vec<V2> = Vec::new();
    let mut incident = vec![false; edges.len()];
    for (k, &(a, b)) in edges.iter().enumerate() {
        if a == b || !on(a, b) {
            continue;
        }
        incident[k] = true;
        if p == a {
            rays.push(b - a);
        } else if p == b {
            rays.push(a - b);
        } else {
            rays.push(b - a);
            rays.push(a - b);
        }
    }
    sectors(rays, |mid| parity(p, mid, edges, &incident))
}

/// The cones about a point on a boundary, from the rays the boundary leaves it along: they
/// cut the directions around it into sectors, and `inside(m)`, for a direction m strictly
/// inside a sector, says whether the sector is material. The negative cone is the union of
/// the inside sectors, the positive cone the union of the others.
pub fn sectors(mut rays: Vec<V2>, inside: impl Fn(V2) -> bool) -> Local {
    if rays.is_empty() {
        return Local::of_value(0.0);
    }
    rays.sort_by(|u, v| u.y.atan2(u.x).total_cmp(&v.y.atan2(v.x)));
    rays.dedup_by(|u, v| u.x * v.y - u.y * v.x == 0.0 && u.dot(*v) > 0.0);
    let cross = |u: V2, v: V2| u.x * v.y - u.y * v.x;
    let mut n = Cone::none();
    let mut pos = Cone::none();
    let k = rays.len();
    for i in 0..k {
        let (r1, r2) = (rays[i], rays[(i + 1) % k]);
        // The sector from r1 counterclockwise to r2, and a direction inside it.
        let (u1, u2) = (r1 * (1.0 / r1.len()), r2 * (1.0 / r2.len()));
        let c = cross(u1, u2);
        let d = u1.dot(u2);
        let (mid, cone) = if k == 1 {
            (-u1, Cone::all())
        } else if c > 0.0 {
            // Less than half a turn: between both edges.
            (u1 + u2, Cone::below(V3::new(r1.y, -r1.x, 0.0)).and(&Cone::below(V3::new(-r2.y, r2.x, 0.0))))
        } else if c == 0.0 && d < 0.0 {
            // Exactly half a turn: one side of a straight edge.
            (V2::new(-u1.y, u1.x), Cone::below(V3::new(r1.y, -r1.x, 0.0)))
        } else {
            // More than half a turn: either side's half plane.
            (-(u1 + u2), Cone::below(V3::new(r1.y, -r1.x, 0.0)).or(Cone::below(V3::new(-r2.y, r2.x, 0.0))))
        };
        if inside(mid) {
            n = n.or(cone);
        } else {
            pos = pos.or(cone);
        }
    }
    Local { n, p: pos }
}

/// Even-odd parity of the point p + t m for an infinitesimal t > 0: crossings of the ray
/// from it toward +x, by the half-open rule, with every comparison that ties at t = 0
/// decided by its first-order term.
fn parity(p: V2, m: V2, edges: &[(V2, V2)], incident: &[bool]) -> bool {
    let mut odd = false;
    // a.y > p.y + t m.y
    let above = |y: f64| y > p.y || (y == p.y && m.y < 0.0);
    for (k, &(a, b)) in edges.iter().enumerate() {
        if incident[k] {
            // The edge runs through p; its part on each side of p is a ray from p, and the
            // horizontal ray from p + t m meets the ray p + s r (s > 0) where
            // s = t m.y / r.y and the meeting is ahead (to +x) when m.y r.x / r.y > m.x.
            for r in [a - p, b - p] {
                if r == V2::new(0.0, 0.0) || r.y == 0.0 {
                    continue;
                }
                if m.y / r.y > 0.0 && m.y * r.x / r.y - m.x > 0.0 {
                    odd = !odd;
                }
            }
            continue;
        }
        if above(a.y) == above(b.y) {
            continue;
        }
        // The edge's x at height p.y + t m.y, against p.x + t m.x.
        let dxdy = (b.x - a.x) / (b.y - a.y);
        let x0 = a.x + (p.y - a.y) * dxdy;
        if p.x < x0 || (p.x == x0 && m.x < m.y * dxdy) {
            odd = !odd;
        }
    }
    odd
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feasibility() {
        let x = V3::new(1.0, 0.0, 0.0);
        let y = V3::new(0.0, 1.0, 0.0);
        let z = V3::new(0.0, 0.0, 1.0);
        assert!(feasible(&[x]));
        assert!(!feasible(&[x, -x]));
        assert!(feasible(&[x, y]));
        assert!(feasible(&[x, y, z]));
        assert!(!feasible(&[x, y, z, -(x + y + z)]));
        // An acute wedge: normals more than 90 degrees apart.
        let a = V3::new(1.0, 0.2, 0.0);
        let b = V3::new(-1.0, 0.2, 0.0);
        assert!(feasible(&[a, b]));
        assert!(!feasible(&[a, b, V3::new(0.0, -1.0, 0.0)]));
        // A pointed cone of three normals.
        assert!(feasible(&[V3::new(1.0, 1.0, 0.1), V3::new(-1.0, 1.0, 0.1), V3::new(0.0, -1.0, 0.1)]));
        // Three normals around a ring: only straight up (or down, by their tilt) is open.
        assert!(feasible(&[V3::new(1.0, 1.0, -0.1), V3::new(-1.0, 1.0, -0.1), V3::new(0.0, -1.0, -0.1)]));
        assert!(!feasible(&[V3::new(1.0, 1.0, 0.0), V3::new(-1.0, 1.0, 0.0), V3::new(0.0, -1.0, 0.0)]));
    }

    #[test]
    fn square_corners_and_edges() {
        let sq = [(V2::new(0.0, 0.0), V2::new(2.0, 0.0)), (V2::new(2.0, 0.0), V2::new(2.0, 2.0)), (V2::new(2.0, 2.0), V2::new(0.0, 2.0)), (V2::new(0.0, 2.0), V2::new(0.0, 0.0))];
        // On an edge: inside toward +y only.
        let l = polygon_local(V2::new(1.0, 0.0), &sq);
        assert!(!l.n.is_empty() && !l.p.is_empty());
        assert!(l.n.and(&Cone::below(V3::new(0.0, 1.0, 0.0))).is_empty());
        // At a convex corner: inside is the quarter plane +x +y.
        let l = polygon_local(V2::new(0.0, 0.0), &sq);
        assert!(!l.n.and(&Cone::below(V3::new(-1.0, -1.0, 0.0))).is_empty());
        assert!(l.n.and(&Cone::below(V3::new(1.0, 0.0, 0.0))).is_empty());
    }
}
