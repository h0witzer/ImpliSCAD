//! Sweeps other than a prism or a full revolution: `linear_extrude` with a twist or a scale
//! (`Twist`, a bound), and `rotate_extrude` through less than a full turn (`Sector`, exact
//! where its shape's field is). OpenSCAD builds both from flat slices and `$fn` polygons;
//! these are the continuous shapes those approximate, with OpenSCAD's conventions.
//!
//! # Twist and scale
//!
//! OpenSCAD's slice at height z = t h (0 <= t <= 1) is the 2D shape S under
//! M(t) = D(t) R(theta(t)): first a turn by theta(t) = -twist t (a positive twist turns the
//! shape clockwise seen from above, as z grows), then a scale in the world's x and y,
//! D(t) = diag(sx(t), sy(t)) with s(t) = 1 + (S - 1) t going from 1 at the bottom to the
//! given scale S at the top (`LinearExtrudeNode`, `linear_extrude.cc`). A point (q, z) with
//! 0 <= z <= h is inside where u = M(t)^-1 q = R(c) D(t)^-1 q, c = twist t, is in S.
//!
//! Let d be the 2D field (1-Lipschitz, never larger than the distance, exact in sign), and
//! sigma(t) = min(sx, sy) = 1 + (min(Sx, Sy) - 1) t, the least singular value of M(t) (both
//! scales start at 1, so the one with the smaller slope is the smaller all the way). The
//! field is
//!
//!   F(p) = extrude(G(P p) / L, max(B_C(p), |z - h/2| - h/2)),  G(q, z) = sigma d(u),
//!
//! with C the frustum below, P its nearest-point map and B_C its exact signed distance.
//!
//! **In a slice.** grad_q G = sigma M^-T grad d, and |M^-1| = 1 / sigma, so |grad_q G| <= 1.
//! For any boundary point b = M b' of the slice, |q - b| >= sigma |u - b'|, so |G| is at most
//! the distance in the slice.
//!
//! **Along z.** Every leaf of the 2D tree (a circle, a rectangle, a polygon's or edge set's
//! segments, an outline's pieces, a union's box) is plus or minus the distance to a compact
//! set Gamma, read through the 2D transforms above it: d(u) = e(A u + a) / n, where n is the
//! product of the transforms' norms. min, max and negation pick one leaf, so along almost
//! every segment G's derivative is one leaf's, with grad e = +-(v - g) / |v - g| for a
//! nearest point g of Gamma. Write H(u) = d(u) - grad d(u) . u. Then
//! H = (e(v) - grad e . v + grad e . a) / n with v = A u + a, and e - grad e . v = -+(v - g) . g
//! / |v - g|, so |H| <= (max |g| + |a|) / n =: Hb, the largest over the leaves
//! (`homogeneity`). With w = D^-1 q, u = R(c) w, and primes d/dz:
//!
//!   u' = -R(c) (theta' J w + D^-1 D' w),  theta' = twist / h (radians),
//!   dG/dz = sigma' d + sigma grad d . u'.
//!
//! Splitting D^-1 D' = (sigma' / sigma) I + E, where E has one nonzero entry, on the larger
//! scale's axis: dG/dz = sigma' H(u) - grad d . R(c) V with V = sigma theta' J w + sigma E w.
//! Say sy <= sx (the other way round is the same): sigma theta' J w = theta' (-qy, (sy/sx) qx),
//! of length at most |theta'| |q|, and sigma E w = (a qx, 0) with
//! a = (sy sx' - sy' sx) / sx^2 = (Sx - Sy) / (h s_big^2), the numerator constant because both
//! scales are linear from 1. So
//!
//!   |dG/dz| <= |min(Sx, Sy) - 1| Hb / h + (|theta'| + |Sx - Sy| / (h s_big^2)) |q|.
//!
//! **The region.** The slice lies in the disc of radius rho s_big(t), rho = max |u| over S
//! (`reach`), and s_big(t) = max(sx, sy) = 1 + (max(Sx, Sy) - 1) t is linear, so the
//! frustum C = { 0 <= z <= h, |q| <= rho s_big(z / h) } is convex and holds the solid. On C,
//! |q| <= rho s_big, and (|theta| s + |Sx - Sy| / s) rho is convex in s, largest at an end of
//! [min(1, Smax), max(1, Smax)]: K = (|min(S) - 1| Hb + rho max(f(1), f(Smax))) / h with
//! f(s) = |twist| s + |Sx - Sy| / s, bounds |dG/dz| on C, and G is L = sqrt(1 + K^2)-Lipschitz
//! there. At the apex of a scale to 0 (sigma = 0, only where both scales reach 0 at once)
//! |G| <= sigma (|u| + rho) <= 2 rho sigma on C (|u| <= rho there), so G -> 0 and G = 0 at the
//! apex. A top scale with exactly one zero component (the top a segment) would make
//! sigma = 0 on a whole disc of C's top, where G's limit is not computable from d, so it is
//! refused (`Twist::new`).
//!
//! **Soundness.** P is 1-Lipschitz (C is convex), so g = G(P p) / L is 1-Lipschitz
//! everywhere, and w = max(B_C, wz) is too. In C, w <= 0 and F is g where g > 0 and
//! max(g, w) elsewhere; outside C, w = B_C = dist(p, C) > 0 (the slab holds C, so wz is no
//! more) and F = hypot(max(g, 0), dist(p, C)). There P is constant along the normal ray, so
//! grad g is orthogonal to grad dist(p, C), a unit vector, and |grad F| <= 1; F is
//! continuous across C's boundary (where g >= 0 off the caps: the solid's interior is in C's),
//! so it is 1-Lipschitz.
//!
//! *Never larger than the distance.* Outside the solid, let b be its nearest point (b in C,
//! G(b) <= 0). In C, the segment to b stays in C, so g(p) <= |p - b|. Outside C, b - P p and
//! p - P p make an obtuse angle (C is convex), so |p - b|^2 >= |p - P p|^2 + |P p - b|^2 >=
//! dist(p, C)^2 + g(p)^2. Inside the solid, its boundary is the side walls (G = 0, reached by
//! a segment in C, so g >= -distance) and the caps (wz >= -distance); B_C reads no more than
//! minus the distance to C's boundary, which is farther, so max(g, w) >= -distance. So F is a
//! bound with the solid's sign (positive outside C, where dist(p, C) > 0). It is never exact
//! (`Solid::exact`): G is divided by L everywhere.
//!
//! # Partial revolve
//!
//! OpenSCAD puts a meridian point (x, z) of the 2D shape at (x cos a, x sin a, z) for a from
//! `start` to `start + angle` (degrees; a negative angle turns clockwise). A shape on the
//! negative side is turned with it, so it lands half a turn on: it is mirrored and `start`
//! moved by 180 (`lower`). With S in rho >= 0 and the sweep the wedge W from `lo` to `hi`
//! counterclockwise, the solid is { (rho, a, z): (rho, z) in S, a in W }.
//!
//! For a point c = (rho_c, z_c) of S put at angle a', |p - c|^2 = r^2 + rho_c^2 -
//! 2 r rho_c cos(a - a') + (z - z_c)^2, least where a' is angularly nearest a, for every c
//! alike. So inside the wedge the nearest point of the solid lies in p's own meridian and the
//! distance is d(rho, z) outside S; outside the wedge it lies on the nearer end cap, the
//! planar region S at angle lo or hi, at distance c_e = hypot(max(d(x_e, z), 0), y_e) with
//! (x_e, y_e) p's coordinates along and across the cap's direction (x_e may be negative).
//! Inside the solid the boundary is the revolved boundary of S (at distance |d(rho, z)|, the
//! pieces on the axis included, which lie in the caps anyway) and the two caps. So
//!
//!   sd = max(d(rho, z), -c_lo, -c_hi)  in the wedge,   min(c_lo, c_hi)  outside it,
//!
//! the exact signed distance where d is exact, for any sweep below a full turn, reflex
//! wedges (over 180 degrees) included. Where d is a bound, every term is no larger than the
//! distance it stands for and keeps its sign, and the pieces agree on the wedge's planes, so
//! the field is a bound with exact sign. Each piece is 1-Lipschitz and they meet
//! continuously, so the field is 1-Lipschitz.

use crate::geom::{Aabb, Affine2, V2, V3};
use crate::solid::{extrude, frustum_centered, Piece, Shape2};

const IDENTITY2: Affine2 = Affine2 { m: [[1.0, 0.0], [0.0, 1.0]], t: V2::new(0.0, 0.0) };

// ---- twist and scale --------------------------------------------------------------------

/// The numbers a twisted or scaled extrusion's field reads (shared by the CPU reference and
/// the tape, so both pull points back the same way).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwistMap {
    pub h: f64,
    /// The twist over the whole height, radians: positive turns clockwise going up.
    pub turn: f64,
    /// The scale at the top (at the bottom it is 1).
    pub scale: V2,
    /// The Lipschitz constant G is divided by.
    pub lip: f64,
    /// The frustum C's radius at the bottom and the top.
    pub r0: f64,
    pub r1: f64,
}

/// `linear_extrude` with a twist or a scale.
#[derive(Clone, Debug)]
pub struct Twist {
    pub shape: Shape2,
    pub h: f64,
    /// Degrees, as written.
    pub twist: f64,
    pub scale: V2,
    pub map: TwistMap,
}

/// The nearest point of the segment ab to x.
fn seg_near(x: V2, a: V2, b: V2) -> V2 {
    let ab = b - a;
    let l2 = ab.dot(ab);
    let t = if l2 > 0.0 { ((x - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
    a + ab * t
}

impl TwistMap {
    /// The point of C nearest to p, pulled back into the shape's plane, and sigma there:
    /// (u, sigma). sigma is 0 (and u the origin) only at an apex.
    pub fn pull(&self, p: V3) -> (V2, f64) {
        let h = self.h;
        let rq = p.x.hypot(p.y);
        let (q, z) = if p.z >= 0.0 && p.z <= h && rq <= self.r0 + (self.r1 - self.r0) * (p.z / h) {
            (V2::new(p.x, p.y), p.z)
        } else {
            // C's nearest point lies in p's meridian. Outside a convex polygon the nearest
            // point is the foot on the edge whose outward slab holds the point, or a corner:
            // straight down onto the top above it, straight up onto the bottom below it, and
            // otherwise on the side, its ends included. Chosen by position, not by comparing
            // distances, which tie (and in single precision swap) near a corner.
            let x = V2::new(rq, p.z);
            let best = if x.y >= h && x.x <= self.r1 {
                V2::new(x.x, h)
            } else if x.y <= 0.0 && x.x <= self.r0 {
                V2::new(x.x, 0.0)
            } else {
                seg_near(x, V2::new(self.r0, 0.0), V2::new(self.r1, h))
            };
            // On the axis (above or below C) the nearest point is on it too.
            (if rq > 0.0 { V2::new(p.x, p.y) * (best.x / rq) } else { V2::new(0.0, 0.0) }, best.y)
        };
        let t = z / h;
        let sx = 1.0 + (self.scale.x - 1.0) * t;
        let sy = 1.0 + (self.scale.y - 1.0) * t;
        let s = sx.min(sy);
        if s <= 0.0 {
            return (V2::new(0.0, 0.0), 0.0);
        }
        let w = V2::new(q.x / sx, q.y / sy);
        let (sn, cs) = (self.turn * t).sin_cos();
        (V2::new(cs * w.x - sn * w.y, sn * w.x + cs * w.y), s)
    }
}

impl Twist {
    /// The extrusion of `shape` to height h turning by `twist` degrees and scaling to `scale`
    /// (both components >= 0). Refused where exactly one scale component is 0.
    pub fn new(shape: Shape2, h: f64, twist: f64, scale: V2) -> Result<Twist, String> {
        if (scale.x == 0.0) != (scale.y == 0.0) {
            return Err(format!(
                "scale = [{}, {}] collapses the top to a segment; that needs a field of its own (planned), since this one's limit there is not computable",
                scale.x, scale.y
            ));
        }
        let rho = reach(&shape);
        let hb = homogeneity(&shape);
        let turn = twist.to_radians();
        let (big, small) = (scale.x.max(scale.y), scale.x.min(scale.y));
        let f = |s: f64| if s > 0.0 { turn.abs() * s + if scale.x != scale.y { (scale.x - scale.y).abs() / s } else { 0.0 } } else { 0.0 };
        let k = ((small - 1.0).abs() * hb + rho * f(1.0).max(f(big))) / h;
        let map = TwistMap { h, turn, scale, lip: k.hypot(1.0), r0: rho, r1: rho * big };
        Ok(Twist { shape, h, twist, scale, map })
    }

    /// The field (module notes): a bound.
    pub fn sd(&self, p: V3) -> f64 {
        let m = &self.map;
        let (u, s) = m.pull(p);
        let g = if s > 0.0 { self.shape.sd(u) * s / m.lip } else { 0.0 };
        let hh = m.h / 2.0;
        extrude(g, ((p.z - hh).abs() - hh).max(frustum_centered(V3::new(p.x, p.y, p.z - hh), hh, m.r0, m.r1)))
    }

    /// A box holding the solid: the support along each axis (`bounds::support`).
    pub fn bounds(&self) -> Aabb {
        let e = |d: V3| self.support(d).0;
        Aabb::new(V3::new(-e(V3::new(-1.0, 0.0, 0.0)), -e(V3::new(0.0, -1.0, 0.0)), 0.0), V3::new(e(V3::new(1.0, 0.0, 0.0)), e(V3::new(0.0, 1.0, 0.0)), self.h))
    }

    /// How far the solid reaches along d, and whether that is exact. Without a twist the
    /// slice is D(t) S with D(t) affine in t, so the support h_S(D(t) d) + t h d_z is convex
    /// in t and largest at an end: exact. With one, rho |D(t) d| + t h d_z is convex in t and
    /// bounds it: an upper bound.
    pub fn support(&self, d: V3) -> (f64, bool) {
        let s = self.scale;
        let dxy = V2::new(d.x, d.y);
        let top = V2::new(d.x * s.x, d.y * s.y);
        if self.map.turn == 0.0 {
            let (a, e1) = crate::bounds::support2(&self.shape, dxy);
            let (b, e2) = crate::bounds::support2(&self.shape, top);
            (a.max(b + self.h * d.z), e1 && e2)
        } else {
            let rho = self.map.r0;
            ((rho * dxy.len()).max(rho * top.len() + self.h * d.z), false)
        }
    }
}

/// An upper bound on |u| over the shape's points.
pub fn reach(s: &Shape2) -> f64 {
    reach_under(s, &IDENTITY2)
}

/// `outer` after `inner`.
fn compose(outer: &Affine2, inner: &Affine2) -> Affine2 {
    let (a, b) = (&outer.m, &inner.m);
    let m = [[a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]], [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]]];
    Affine2 { m, t: outer.apply(inner.t) }
}

/// The largest |m(x)| over a piece's points: control points for segments and Bezier curves
/// (their hulls hold them), the center plus the radius times the map's norm for arcs.
fn piece_reach(q: &Piece, m: &Affine2) -> f64 {
    match *q {
        Piece::Arc { c, r, .. } => m.apply(c).len() + r * m.norm(),
        Piece::Ellipse { c, major, .. } => m.apply(c).len() + major.len() * m.norm(),
        _ => q.points().iter().map(|&p| m.apply(p).len()).fold(0.0, f64::max),
    }
}

fn reach_under(s: &Shape2, m: &Affine2) -> f64 {
    match s {
        Shape2::Empty => 0.0,
        Shape2::Circle { r } => m.t.len() + r * m.norm(),
        Shape2::Rect { half } => [V2::new(-half.x, -half.y), V2::new(half.x, -half.y), V2::new(half.x, half.y), V2::new(-half.x, half.y)].iter().map(|&c| m.apply(c).len()).fold(0.0, f64::max),
        Shape2::Polygon(p) => p.paths.iter().flatten().map(|&i| m.apply(p.points[i]).len()).fold(0.0, f64::max),
        Shape2::Edges(e) => e.edges.iter().flatten().map(|&q| m.apply(q).len()).fold(0.0, f64::max),
        Shape2::Outline(o) => o.pieces.iter().map(|q| piece_reach(q, m)).fold(0.0, f64::max),
        // Within its box.
        Shape2::Hull(h) => {
            let b = h.bounds2();
            [V2::new(b.min.x, b.min.y), V2::new(b.max.x, b.min.y), V2::new(b.max.x, b.max.y), V2::new(b.min.x, b.max.y)].iter().map(|&c| m.apply(c).len()).fold(0.0, f64::max)
        }
        Shape2::Transform(t) => reach_under(&t.child, &compose(m, &t.to_parent)),
        Shape2::Union(u) => u.kids.iter().map(|k| reach_under(k, m)).fold(0.0, f64::max),
        Shape2::Intersection(k) => k.iter().map(|k| reach_under(k, m)).fold(f64::INFINITY, f64::min),
        Shape2::Difference(d) => reach_under(&d.0, m),
    }
}

/// Hb (module notes): a bound on |d(u) - grad d(u) . u| over the plane, the largest over
/// the leaves of (max |g| over the leaf's set + |a|) / n, with v = A u + a the leaf's
/// coordinates and n the product of the norms its value is divided by.
pub fn homogeneity(s: &Shape2) -> f64 {
    hb_under(s, V2::new(0.0, 0.0), 1.0)
}

fn hb_under(s: &Shape2, a: V2, n: f64) -> f64 {
    let leaf = |g: f64| (g + a.len()) / n;
    let corners = |lo: V2, hi: V2| lo.len().max(hi.len()).max(V2::new(lo.x, hi.y).len()).max(V2::new(hi.x, lo.y).len());
    match s {
        Shape2::Empty => 0.0,
        Shape2::Circle { r } => leaf(*r),
        Shape2::Rect { half } => leaf(half.len()),
        Shape2::Polygon(p) => leaf(p.paths.iter().flatten().map(|&i| p.points[i].len()).fold(0.0, f64::max)),
        Shape2::Edges(e) => leaf(e.edges.iter().flatten().map(|q| q.len()).fold(0.0, f64::max)),
        Shape2::Outline(o) => leaf(o.pieces.iter().map(|q| piece_reach(q, &IDENTITY2)).fold(0.0, f64::max)),
        Shape2::Hull(h) => {
            let b = h.bounds2();
            leaf(corners(b.min, b.max))
        }
        Shape2::Transform(t) => hb_under(&t.child, t.to_child.apply(a), n * t.norm),
        Shape2::Union(u) => u.kids.iter().map(|k| hb_under(k, a, n)).chain(u.boxes.iter().filter(|b| !b.is_empty()).map(|b| leaf(corners(b.min, b.max)))).fold(0.0, f64::max),
        Shape2::Intersection(k) => k.iter().map(|k| hb_under(k, a, n)).fold(0.0, f64::max),
        Shape2::Difference(d) => hb_under(&d.0, a, n).max(hb_under(&d.1, a, n)),
    }
}

// ---- partial revolve ----------------------------------------------------------------------

/// `rotate_extrude` through less than a full turn.
#[derive(Clone, Debug)]
pub struct Sector {
    /// The shape in rho >= 0 (mirrored there if it was written on the negative side).
    pub shape: Shape2,
    /// Degrees, as OpenSCAD reads them (plus 180 for a mirrored shape): the sweep runs from
    /// `start` to `start + angle`, clockwise where `angle` is negative; 0 < |angle| < 360.
    pub start: f64,
    pub angle: f64,
    /// The wedge's first and last directions, counterclockwise, and whether it is wider than
    /// a half turn.
    pub lo: V2,
    pub hi: V2,
    pub reflex: bool,
}

/// (cos, sin) of an angle in degrees, exact at whole quarter turns.
pub fn cis_degrees(a: f64) -> V2 {
    let r = a.rem_euclid(360.0);
    if r == 0.0 {
        V2::new(1.0, 0.0)
    } else if r == 90.0 {
        V2::new(0.0, 1.0)
    } else if r == 180.0 {
        V2::new(-1.0, 0.0)
    } else if r == 270.0 {
        V2::new(0.0, -1.0)
    } else {
        let (s, c) = r.to_radians().sin_cos();
        V2::new(c, s)
    }
}

/// u x p: positive where p lies counterclockwise of u.
fn cross(u: V2, x: f64, y: f64) -> f64 {
    u.x * y - u.y * x
}

/// The side of (x, y) of the wedge from lo counterclockwise to hi: <= 0 in the closed
/// wedge, > 0 outside; 1-Lipschitz (the max, or for a reflex wedge the min, of the signed
/// distances to the two half planes).
pub fn wedge_side(lo: V2, hi: V2, reflex: bool, x: f64, y: f64) -> f64 {
    let (y0, y1) = (cross(lo, x, y), cross(hi, x, y));
    if reflex {
        (-y0).min(y1)
    } else {
        (-y0).max(y1)
    }
}

impl Sector {
    pub fn new(shape: Shape2, start: f64, angle: f64) -> Sector {
        let (a, b) = if angle >= 0.0 { (start, start + angle) } else { (start + angle, start) };
        Sector { shape, start, angle, lo: cis_degrees(a), hi: cis_degrees(b), reflex: angle.abs() > 180.0 }
    }

    /// The wedge's side of p (`wedge_side`).
    pub fn side(&self, x: f64, y: f64) -> f64 {
        wedge_side(self.lo, self.hi, self.reflex, x, y)
    }

    /// The distance to the end cap along u: the planar region S at that angle.
    pub fn cap(&self, u: V2, p: V3) -> f64 {
        let x = p.x * u.x + p.y * u.y;
        extrude(self.shape.sd(V2::new(x, p.z)), cross(u, p.x, p.y).abs())
    }

    /// The field (module notes): exact where the shape's field is.
    pub fn sd(&self, p: V3) -> f64 {
        let d = self.shape.sd(V2::new(p.x.hypot(p.y), p.z));
        if self.side(p.x, p.y) <= 0.0 {
            if d >= 0.0 {
                // max(d, -c_lo, -c_hi) is d: the caps read at most 0 here.
                return d;
            }
            d.max(-self.cap(self.lo, p)).max(-self.cap(self.hi, p))
        } else {
            self.cap(self.lo, p).min(self.cap(self.hi, p))
        }
    }

    /// How far the solid reaches along d, and whether that is exact. A meridian point
    /// (rho, z) reaches rho k + z d_z at its best angle in the wedge, where k = |d_xy| if d's
    /// direction is in the wedge, else d_xy's component along the nearer end: the shape's
    /// support along (k, d_z).
    pub fn support(&self, d: V3) -> (f64, bool) {
        let k = if self.side(d.x, d.y) <= 0.0 { d.x.hypot(d.y) } else { (d.x * self.lo.x + d.y * self.lo.y).max(d.x * self.hi.x + d.y * self.hi.y) };
        crate::bounds::support2(&self.shape, V2::new(k, d.z))
    }

    pub fn bounds(&self) -> Aabb {
        let e = |d: V3| self.support(d).0;
        Aabb::new(V3::new(-e(V3::new(-1.0, 0.0, 0.0)), -e(V3::new(0.0, -1.0, 0.0)), -e(V3::new(0.0, 0.0, -1.0))), V3::new(e(V3::new(1.0, 0.0, 0.0)), e(V3::new(0.0, 1.0, 0.0)), e(V3::new(0.0, 0.0, 1.0))))
    }
}

/// Twisted, scaled and partial sweeps for the other crates' tests: twists with and without
/// scales (to an apex, nonuniform, with a hole, centered, slanted), partial revolves (on the
/// axis, reflex, clockwise, mirrored, with a hole), and an even-odd outline ring both ways,
/// under transforms and in a union with a plain extrusion and a full revolve.
#[doc(hidden)]
pub fn specimen_solid() -> crate::solid::Solid {
    use crate::solid::{Fill, Outline, Solid, Union};
    use std::f64::consts::TAU;
    let src = "union() {
        linear_extrude(height = 6, twist = 200, scale = 0.6) multmatrix([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) square(size = [2, 1.5]);
        multmatrix([[1, 0, 0, 8], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) linear_extrude(height = 5, scale = 0) circle(r = 2);
        multmatrix([[0.6, -0.8, 0, 0], [0.8, 0.6, 0, 8], [0, 0, 1, 2], [0, 0, 0, 1]]) linear_extrude(height = 4, center = true, twist = -90, scale = [1.5, 0.5]) difference() { square(size = [3, 3], center = true); circle(r = 0.7); }
        multmatrix([[1, 0, 0, 7], [0, 1, 0, 7], [0, 0, 1, 0], [0, 0, 0, 1]]) linear_extrude(height = 3.2, v = [0.3, 0, 1], twist = 60) square(size = [1.5, 1.5], center = true);
        multmatrix([[1, 0, 0, -8], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) rotate_extrude(angle = 90) square(size = [2, 3]);
        multmatrix([[1, 0, 0, -8], [0, 1, 0, 8], [0, 0, 1, 0], [0, 0, 0, 1]]) rotate_extrude(angle = 270, start = 30) multmatrix([[1, 0, 0, 2], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) circle(r = 1);
        multmatrix([[1, 0, 0, 0], [0, 0, -1, -8], [0, 1, 0, 0], [0, 0, 0, 1]]) rotate_extrude(angle = -120, start = 200) polygon(points = [[0, -2], [3, -2], [3, 2], [0, 2], [1, -1], [2, -1], [2, 1], [1, 1]], paths = [[0, 1, 2, 3], [4, 5, 6, 7]]);
        multmatrix([[1, 0, 0, -8], [0, 1, 0, -8], [0, 0, 1, 0], [0, 0, 0, 1]]) rotate_extrude(angle = 100) multmatrix([[1, 0, 0, -2], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) square(size = [1, 2], center = true);
        multmatrix([[1, 0, 0, 0], [0, 1, 0, -16], [0, 0, 1, 0], [0, 0, 0, 1]]) linear_extrude(height = 2) circle(r = 1);
        multmatrix([[1, 0, 0, 16], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) rotate_extrude() multmatrix([[1, 0, 0, 2], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) circle(r = 0.5);
    }";
    let base = crate::read(src, &crate::Options::default()).expect("the sweep specimen lowers").solid;
    let ring = || Shape2::Outline(Box::new(Outline::with_fill(vec![Piece::Arc { c: V2::new(2.5, 0.5), r: 1.4, a0: 0.0, a1: TAU }, Piece::Arc { c: V2::new(2.5, 0.5), r: 0.6, a0: 0.0, a1: TAU }], Fill::EvenOdd)));
    let at = |s: Solid, t: V3| crate::lower::transform3(s, crate::geom::Affine { t, ..crate::geom::Affine::IDENTITY }).expect("a translation");
    let spun = at(Solid::Sector(Box::new(Sector::new(ring(), 20.0, 200.0))), V3::new(16.0, 16.0, 0.0));
    let turned = at(Solid::Twist(Box::new(Twist::new(ring(), 5.0, 120.0, V2::new(0.8, 0.8)).expect("a uniform scale"))), V3::new(-16.0, 16.0, 0.0));
    let mut kids = match base {
        Solid::Union(u) => u.kids,
        other => vec![other],
    };
    kids.push(spun);
    kids.push(turned);
    let boxes = kids.iter().map(Solid::bounds).collect();
    Solid::Union(Box::new(Union::of3(kids, boxes)))
}

#[cfg(test)]
mod tests;
