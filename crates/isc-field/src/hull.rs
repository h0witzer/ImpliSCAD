//! `hull()`: the convex hull of the children, as a field: the intersection of all its
//! supporting half-spaces.
//!
//! **The field.** A convex set is the intersection of the half-spaces that support it, and
//! its signed distance is the max of their fields. With h(n) the set's support (how far it
//! reaches along n), the half-space facing n has the field n . p - h(n), so
//!
//!   sd(p) = max over unit n of g(n),   g(n) = n . p - h(n),
//!
//! exact inside and outside alike. The hull's support is the largest of its children's, and
//! a child's own concavities do not change it, so each child is read only as a list of
//! convex pieces (`Part`) that give their support exactly: primitives, point sets (a
//! polygon's or a mesh's vertices), plane shapes laid flat (an extrude's bottom and top) or
//! revolved, each under its own affine map. The children's fields are never combined
//! point by point: a hull is not local (the hull of two points depends on how far apart
//! they are, which neither point's field says at p), so its field is a max over directions,
//! found by a search with a proof.
//!
//! **The search,** by branch and bound over the sphere of directions (the circle, for a 2D
//! hull), in patches:
//!
//! - **a floor:** g at any direction;
//! - **a ceiling over a patch:** each support point x found is a point of the set, so the
//!   field of the half-space through x facing n, n . (p - x), is never below g(n). The
//!   patch's ceiling is the exact maximum over the patch of the min of those fields, from
//!   the support points along its center and corners (`ceiling`). Where the support moves
//!   smoothly these fields touch g, and the ceiling is tight to second order in the patch's
//!   size; where the min changes operand (the support passes from one piece to another), the
//!   operands on both sides are in it and it stays so.
//!
//! The patch with the highest ceiling is split until no ceiling is more than `TOL` times
//! the hull's size above the best floor. The value is the floor outside and the ceiling
//! inside, so it is never larger in magnitude than the distance and within the tolerance
//! of it: exact. (Where neither sign is proven, within the tolerance of the surface, it is
//! 0 and the zero rule decides.) Near a point whose depth is reached along a whole family
//! of directions (a sphere's center, a cylinder's axis), g is nearly flat and not every
//! patch can be split to the tolerance: after `BUDGET` splits the bracket so far is used,
//! still a bound on the right side.
//!
//! **Aspects.** Over a small ball of points the field is often a simpler one: one piece's
//! own field (on a sphere's cap of a rounded box), the hull of two pieces (a rounded box's
//! edge: two spheres' round cone), or one supporting half-space's (on a face). Each is
//! proven by the same kind of search, with p ranging over the ball: a set of pieces holds
//! when, over every direction any point of the ball could take as their own hull's best,
//! they reach as far as the rest (`Convex::holds_parts`); a half-space holds when no
//! direction lets any point of the ball read above it by more than the tolerance
//! (`Convex::holds_half`). A reader of many nearby points (the viewer's bricks) reads the
//! simpler field instead, on the GPU.

use std::sync::Arc;

use crate::geom::{Aabb, Aabb2, Affine, Affine2, V2, V3};
use crate::solid::{Outline, Shape2, Solid};
use crate::sweep::wedge_side;

/// The tolerance on values, relative to the hull's size (`Convex::scale`).
pub const TOL: f64 = 1e-12;

/// Counts for the bake benchmark (tests only: a shared counter every thread bumps costs a
/// multithreaded bake dearly).
#[cfg(test)]
pub static PROBE: [std::sync::atomic::AtomicUsize; 6] = [const { std::sync::atomic::AtomicUsize::new(0) }; 6];

#[inline(always)]
fn probe(_i: usize) {
    #[cfg(test)]
    PROBE[_i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Within this times a set's size of its surface the carried reader (`Convex::sd_within`)
/// may leave the sign to the zero rule.
pub const SIGN: f64 = 1e-7;

/// Splits per query before the bracket so far is used.
const BUDGET: usize = 20_000;

/// A hull node: the children as written, and the convex set they span.
#[derive(Clone, Debug)]
pub struct Hull<T> {
    /// The children (a union, or one child), for writing back out.
    pub child: T,
    pub convex: Convex,
}

/// A convex set as the hull of convex pieces.
#[derive(Clone, Debug)]
pub struct Convex {
    pub parts: Vec<Part>,
    /// A 2D hull: its pieces lie in z = 0 and it is read in the plane.
    pub planar: bool,
    /// A point of the set: where the iteration starts.
    pub center: V3,
    /// Half its box's diagonal: the size the tolerance is relative to.
    pub scale: f64,
    pub bounds: Aabb,
    /// Whether the set has an interior (its field reads below zero at its center): then
    /// material lies right beside every point of its surface, which the zero rule uses.
    pub interior: bool,
    /// The first patches of directions with their support points, where every query
    /// starts.
    seed: Vec<Patch>,
    /// Which set this is, for a reader's carried certificate (`sd_within`); copies share it,
    /// being the same set.
    id: u64,
}

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// A reader's certificate carried from one point to the next (`Convex::sd_within`): the
/// tree of patches split so far, each node with a ceiling proven at some point (a leaf's
/// from its support points, an inner node's the most of its children's there), and the
/// direction of the last floor.
struct Carried {
    id: u64,
    best: V3,
    nodes: Vec<Node>,
    /// Each node's patch, by the same number (apart: a visit reads only the node).
    patches: Vec<Patch>,
    /// The first `roots` nodes are the first patches (`Convex::seed`).
    roots: usize,
}

#[derive(Clone, Copy)]
struct Node {
    /// The patch's center direction and the angular radius of a cap about it holding it.
    dir: V3,
    theta: f64,
    /// Where `ceiling` was proven; None before it ever was.
    at: Option<V3>,
    ceiling: f64,
    kids: [u32; 4],
    /// How many kids (0 for a leaf).
    n: u8,
}

impl Node {
    fn of(q: &Patch) -> Node {
        Node { dir: q.dirs[0], theta: q.theta, at: None, ceiling: f64::INFINITY, kids: [0; 4], n: 0 }
    }
}

/// Nodes a carried tree may hold before it starts again.
const CARRY: usize = 4096;

/// Hulls a thread carries trees for at once (a brick's tape may read several at every
/// node); the one read longest ago goes first.
const TREES: usize = 16;

thread_local! {
    static CARRIED: std::cell::RefCell<Vec<Carried>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A ceiling proven at a over the patch, moved to p: each half-space field n . (p - x) rises
/// by n . (p - a), at most c . d + theta |d| over the cap of angular radius theta about c.
fn carried(node: &Node, p: V3) -> f64 {
    match node.at {
        None => f64::INFINITY,
        Some(a) if a == p => node.ceiling,
        Some(a) => {
            let d = p - a;
            node.ceiling + node.dir.dot(d) + node.theta * d.len()
        }
    }
}

/// One convex piece, its support read in its own frame and carried by `map` into
/// the hull's.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    /// The piece's coordinates to the hull's.
    pub map: Affine,
    pub kind: PartKind,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PartKind {
    Sphere { r: f64 },
    Cuboid { half: V3 },
    /// About +z from z = 0 (radius r1) to z = h (r2).
    Frustum { h: f64, r1: f64, r2: f64 },
    /// A point set: a polyhedron's vertices.
    Points(Arc<Vec<V3>>),
    /// A plane shape in z = 0.
    Flat(Plane),
    /// A plane shape under `map2` in the (rho, z) half plane (rho >= 0), revolved about z
    /// through the whole turn or a wedge.
    Revolve { map2: Affine2, plane: Plane, wedge: Option<Wedge> },
    /// A Minkowski sum (`minkowski`): each term the hull of its pieces, the support the sum
    /// of the terms' supports. Terms hold no sums themselves (`minkowski::flatten`).
    Sum(Arc<Vec<Vec<Part>>>),
}

/// The farthest point along d of the hull of the pieces.
fn farthest(parts: &[Part], d: V3) -> V3 {
    let mut best = (f64::NEG_INFINITY, V3::ZERO);
    for part in parts {
        let x = part.support(d);
        let v = x.dot(d);
        if v > best.0 {
            best = (v, x);
        }
    }
    best.1
}

/// A partial revolve's wedge (`sweep::Sector`): from `lo` counterclockwise to `hi`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wedge {
    pub lo: V2,
    pub hi: V2,
    pub reflex: bool,
}

/// A convex piece of a plane shape (or a plane shape read by its support only).
#[derive(Clone, Debug)]
pub enum Plane {
    Circle { r: f64 },
    Rect { half: V2 },
    /// A point set: a polygon's vertices.
    Points(Arc<Vec<V2>>),
    /// The curves' own support (their extremes, not their control points').
    Outline(Arc<Outline>),
}

impl PartialEq for Plane {
    /// The same numbers; an outline's joints follow from its pieces.
    fn eq(&self, o: &Plane) -> bool {
        match (self, o) {
            (Plane::Circle { r: a }, Plane::Circle { r: b }) => a == b,
            (Plane::Rect { half: a }, Plane::Rect { half: b }) => a == b,
            (Plane::Points(a), Plane::Points(b)) => a == b,
            (Plane::Outline(a), Plane::Outline(b)) => a.pieces == b.pieces && a.fill == b.fill,
            _ => false,
        }
    }
}

impl Convex {
    /// Whether two sets are the same: the same pieces, read the same way.
    pub fn same(&self, o: &Convex) -> bool {
        self.planar == o.planar && self.parts == o.parts
    }

    /// Whether the set is a Minkowski sum (`minkowski`), not a hull.
    pub fn is_sum(&self) -> bool {
        matches!(self.parts.as_slice(), [Part { kind: PartKind::Sum(_), .. }])
    }
}

fn sgn(x: f64) -> f64 {
    if x < 0.0 {
        -1.0
    } else {
        1.0
    }
}

fn argmax3(pts: &[V3], d: V3) -> V3 {
    let mut best = (f64::NEG_INFINITY, V3::ZERO);
    for &q in pts {
        let v = q.dot(d);
        if v > best.0 {
            best = (v, q);
        }
    }
    best.1
}

impl Plane {
    /// The support point along d: the shape's point farthest along d.
    pub fn support(&self, d: V2) -> V2 {
        match self {
            Plane::Circle { r } => {
                let l = d.len();
                if l > 0.0 {
                    V2::new(d.x * (r / l), d.y * (r / l))
                } else {
                    V2::new(0.0, 0.0)
                }
            }
            Plane::Rect { half } => V2::new(sgn(d.x) * half.x, sgn(d.y) * half.y),
            Plane::Points(pts) => {
                let mut best = (f64::NEG_INFINITY, V2::new(0.0, 0.0));
                for &q in pts.iter() {
                    let v = q.dot(d);
                    if v > best.0 {
                        best = (v, q);
                    }
                }
                best.1
            }
            Plane::Outline(o) => o.extreme(d),
        }
    }
}

/// The transpose of the linear part applied to d: a direction carried into the map's
/// source frame.
fn pull(m: &Affine, d: V3) -> V3 {
    let m = &m.m;
    V3::new(m[0][0] * d.x + m[1][0] * d.y + m[2][0] * d.z, m[0][1] * d.x + m[1][1] * d.y + m[2][1] * d.z, m[0][2] * d.x + m[1][2] * d.y + m[2][2] * d.z)
}

fn pull2(m: &Affine2, d: V2) -> V2 {
    let m = &m.m;
    V2::new(m[0][0] * d.x + m[1][0] * d.y, m[0][1] * d.x + m[1][1] * d.y)
}

impl PartKind {
    /// The support point along d, in the piece's frame.
    pub fn support(&self, d: V3) -> V3 {
        probe(2);
        match self {
            PartKind::Sphere { r } => {
                let l = d.len();
                if l > 0.0 {
                    d * (r / l)
                } else {
                    V3::ZERO
                }
            }
            PartKind::Cuboid { half } => V3::new(sgn(d.x) * half.x, sgn(d.y) * half.y, sgn(d.z) * half.z),
            PartKind::Frustum { h, r1, r2 } => {
                let dr = d.x.hypot(d.y);
                let (ux, uy) = if dr > 0.0 { (d.x / dr, d.y / dr) } else { (1.0, 0.0) };
                if r1 * dr >= r2 * dr + h * d.z {
                    V3::new(r1 * ux, r1 * uy, 0.0)
                } else {
                    V3::new(r2 * ux, r2 * uy, *h)
                }
            }
            PartKind::Points(pts) => argmax3(pts, d),
            PartKind::Flat(pl) => {
                let q = pl.support(V2::new(d.x, d.y));
                V3::new(q.x, q.y, 0.0)
            }
            PartKind::Revolve { map2, plane, wedge } => {
                // A meridian point (rho, z), rho >= 0, reaches rho k + z d_z at its best
                // angle u: k = |d_xy| with u along d_xy where that is in the wedge, else the
                // nearer end's.
                let dr = d.x.hypot(d.y);
                let along = |dr: f64| (dr, if dr > 0.0 { V2::new(d.x / dr, d.y / dr) } else { V2::new(1.0, 0.0) });
                let (k, u) = match wedge {
                    None => along(dr),
                    Some(w) if dr > 0.0 && wedge_side(w.lo, w.hi, w.reflex, d.x, d.y) <= 0.0 => along(dr),
                    Some(w) => {
                        let (a, b) = (w.lo.x * d.x + w.lo.y * d.y, w.hi.x * d.x + w.hi.y * d.y);
                        if a >= b {
                            (a, w.lo)
                        } else {
                            (b, w.hi)
                        }
                    }
                };
                let q = map2.apply(plane.support(pull2(map2, V2::new(k, d.z))));
                V3::new(q.x * u.x, q.x * u.y, q.y)
            }
            PartKind::Sum(terms) => terms.iter().fold(V3::ZERO, |acc, t| acc + farthest(t, d)),
        }
    }
}

impl Part {
    /// The support point along d, in the hull's frame.
    pub fn support(&self, d: V3) -> V3 {
        self.map.apply(self.kind.support(pull(&self.map, d)))
    }
}

/// The 2D map as a 3D one acting on z = 0.
pub fn lift(m: &Affine2) -> Affine {
    Affine { m: [[m.m[0][0], m.m[0][1], 0.0], [m.m[1][0], m.m[1][1], 0.0], [0.0, 0.0, 1.0]], t: V3::new(m.t.x, m.t.y, 0.0) }
}

/// The 2D map a lifted one holds.
fn unlift(m: &Affine) -> Affine2 {
    Affine2 { m: [[m.m[0][0], m.m[0][1]], [m.m[1][0], m.m[1][1]]], t: V2::new(m.t.x, m.t.y) }
}

/// b after a.
fn then2(a: &Affine2, b: &Affine2) -> Affine2 {
    let (x, y) = (&a.m, &b.m);
    Affine2 {
        m: [[y[0][0] * x[0][0] + y[0][1] * x[1][0], y[0][0] * x[0][1] + y[0][1] * x[1][1]], [y[1][0] * x[0][0] + y[1][1] * x[1][0], y[1][0] * x[0][1] + y[1][1] * x[1][1]]],
        t: b.apply(a.t),
    }
}

const IDENTITY2: Affine2 = Affine2 { m: [[1.0, 0.0], [0.0, 1.0]], t: V2 { x: 0.0, y: 0.0 } };

fn unsupported(what: &str) -> String {
    format!("hull() of {what} is not supported yet: its support has no closed form here")
}

/// The convex pieces of a solid, under m (the solid's frame to the hull's).
fn solid_parts(s: &Solid, m: &Affine, out: &mut Vec<Part>) -> Result<(), String> {
    let mut push = |kind: PartKind| out.push(Part { map: *m, kind });
    match s {
        Solid::Empty => {}
        Solid::Sphere { r } => push(PartKind::Sphere { r: *r }),
        Solid::Cuboid { half } => push(PartKind::Cuboid { half: *half }),
        Solid::Frustum { h, r1, r2 } => push(PartKind::Frustum { h: *h, r1: *r1, r2: *r2 }),
        Solid::Polyhedron(poly) => {
            let mut used = vec![false; poly.points.len()];
            for t in &poly.tris {
                for &i in t {
                    used[i as usize] = true;
                }
            }
            let pts: Vec<V3> = poly.points.iter().zip(&used).filter(|(_, &u)| u).map(|(&q, _)| q).collect();
            if !pts.is_empty() {
                push(PartKind::Points(Arc::new(pts)));
            }
        }
        // The hull of an extrusion is the hull of its bottom and its top.
        Solid::Extrude { shape, h } => {
            flat_parts(shape, m, out)?;
            flat_parts(shape, &Affine { t: V3::new(0.0, 0.0, *h), ..Affine::IDENTITY }.then(m), out)?;
        }
        // Without a twist a slice is the shape under a map affine in the height, so the
        // hull is the hull of the bottom and the scaled top (`Twist::support`).
        Solid::Twist(t) if t.map.turn == 0.0 => {
            flat_parts(&t.shape, m, out)?;
            let top = Affine { m: [[t.scale.x, 0.0, 0.0], [0.0, t.scale.y, 0.0], [0.0, 0.0, 1.0]], t: V3::new(0.0, 0.0, t.h) };
            flat_parts(&t.shape, &top.then(m), out)?;
        }
        Solid::Revolve(r) => meridian_parts(&r.shape, &IDENTITY2, None, m, out)?,
        Solid::Sector(sec) => meridian_parts(&sec.shape, &IDENTITY2, Some(Wedge { lo: sec.lo, hi: sec.hi, reflex: sec.reflex }), m, out)?,
        Solid::Transform(t) => solid_parts(&t.child, &t.to_parent.then(m), out)?,
        Solid::Union(u) => {
            for k in &u.kids {
                solid_parts(k, m, out)?;
            }
        }
        Solid::Hull(h) => out.extend(h.convex.parts.iter().map(|p| Part { map: p.map.then(m), kind: p.kind.clone() })),
        Solid::Twist(_) => return Err(unsupported("a twisted linear_extrude")),
        Solid::Spring(_) | Solid::Helix(_) => return Err(unsupported("a helix")),
        Solid::Intersection(_) => return Err(unsupported("an intersection")),
        Solid::Difference(_) => return Err(unsupported("a difference")),
    }
    Ok(())
}

/// The convex pieces of a plane shape laid in z = 0, under m (z = 0 to the hull's frame).
fn flat_parts(s: &Shape2, m: &Affine, out: &mut Vec<Part>) -> Result<(), String> {
    let mut push = |pl: Plane| out.push(Part { map: *m, kind: PartKind::Flat(pl) });
    match s {
        Shape2::Empty => {}
        Shape2::Hull(h) => out.extend(h.convex.parts.iter().map(|p| Part { map: p.map.then(m), kind: p.kind.clone() })),
        Shape2::Transform(t) => flat_parts(&t.child, &lift(&t.to_parent).then(m), out)?,
        Shape2::Union(u) => {
            for k in &u.kids {
                flat_parts(k, m, out)?;
            }
        }
        Shape2::Intersection(_) => return Err(unsupported("an intersection")),
        Shape2::Difference(_) => return Err(unsupported("a difference")),
        leaf => {
            if let Some(pl) = plane_of(leaf) {
                push(pl);
            }
        }
    }
    Ok(())
}

/// A plane shape's own piece: None for one with no points.
fn plane_of(s: &Shape2) -> Option<Plane> {
    match s {
        Shape2::Circle { r } => Some(Plane::Circle { r: *r }),
        Shape2::Rect { half } => Some(Plane::Rect { half: *half }),
        Shape2::Polygon(p) => {
            let mut used = vec![false; p.points.len()];
            for &i in p.paths.iter().flatten() {
                used[i] = true;
            }
            let pts: Vec<V2> = p.points.iter().zip(&used).filter(|(_, &u)| u).map(|(&q, _)| q).collect();
            (!pts.is_empty()).then(|| Plane::Points(Arc::new(pts)))
        }
        Shape2::Edges(e) => {
            let pts: Vec<V2> = e.edges.iter().flatten().copied().collect();
            (!pts.is_empty()).then(|| Plane::Points(Arc::new(pts)))
        }
        Shape2::Outline(o) => (!o.pieces.is_empty()).then(|| Plane::Outline(Arc::new((**o).clone()))),
        _ => None,
    }
}

/// The convex pieces of a meridian shape revolved: m2 takes the shape's frame to the
/// meridian's, m the revolve's frame to the hull's.
fn meridian_parts(s: &Shape2, m2: &Affine2, wedge: Option<Wedge>, m: &Affine, out: &mut Vec<Part>) -> Result<(), String> {
    match s {
        Shape2::Empty => {}
        Shape2::Hull(h) => {
            for p in &h.convex.parts {
                match &p.kind {
                    PartKind::Flat(pl) => out.push(Part { map: *m, kind: PartKind::Revolve { map2: then2(&unlift(&p.map), m2), plane: pl.clone(), wedge } }),
                    _ => return Err(unsupported("a revolved 2D minkowski() sum")),
                }
            }
        }
        Shape2::Transform(t) => meridian_parts(&t.child, &then2(&t.to_parent, m2), wedge, m, out)?,
        Shape2::Union(u) => {
            for k in &u.kids {
                meridian_parts(k, m2, wedge, m, out)?;
            }
        }
        Shape2::Intersection(_) => return Err(unsupported("an intersection")),
        Shape2::Difference(_) => return Err(unsupported("a difference")),
        leaf => {
            if let Some(plane) = plane_of(leaf) {
                out.push(Part { map: *m, kind: PartKind::Revolve { map2: *m2, plane, wedge } });
            }
        }
    }
    Ok(())
}

impl Hull<Solid> {
    /// The hull of a solid's points; None where it has none.
    pub fn of_solid(child: Solid) -> Result<Option<Hull<Solid>>, String> {
        let mut parts = Vec::new();
        solid_parts(&child, &Affine::IDENTITY, &mut parts)?;
        Ok((!parts.is_empty()).then(|| Hull { child, convex: Convex::new(parts, false) }))
    }
}

impl Hull<Shape2> {
    /// The hull of a plane shape's points; None where it has none.
    pub fn of_shape(child: Shape2) -> Result<Option<Hull<Shape2>>, String> {
        let mut parts = Vec::new();
        flat_parts(&child, &Affine::IDENTITY, &mut parts)?;
        Ok((!parts.is_empty()).then(|| Hull { child, convex: Convex::new(parts, true) }))
    }

    pub fn bounds2(&self) -> Aabb2 {
        let b = self.convex.bounds;
        Aabb2 { min: V2::new(b.min.x, b.min.y), max: V2::new(b.max.x, b.max.y) }
    }
}

/// A patch of directions: the square [u0, u1] x [v0, v1] on a face of the cube, seen from
/// its center, with its center's and corners' directions and the set's support points
/// along them. In the plane: the arc of angles
/// [u0, u1] (face and v unused), center and ends.
#[derive(Clone, Copy, Debug)]
struct Patch {
    face: u8,
    u0: f64,
    u1: f64,
    v0: f64,
    v1: f64,
    /// Center, then corners (u0 v0, u1 v0, u1 v1, u0 v1); in the plane center, u0, u1.
    dirs: [V3; 5],
    pts: [V3; 5],
    /// The angular radius of a cap about the center holding the patch.
    theta: f64,
}

/// The cube's faces: axis and two directions across it.
const FACES: [[V3; 3]; 6] = [
    [V3::new(1.0, 0.0, 0.0), V3::new(0.0, 1.0, 0.0), V3::new(0.0, 0.0, 1.0)],
    [V3::new(-1.0, 0.0, 0.0), V3::new(0.0, 0.0, 1.0), V3::new(0.0, 1.0, 0.0)],
    [V3::new(0.0, 1.0, 0.0), V3::new(0.0, 0.0, 1.0), V3::new(1.0, 0.0, 0.0)],
    [V3::new(0.0, -1.0, 0.0), V3::new(1.0, 0.0, 0.0), V3::new(0.0, 0.0, 1.0)],
    [V3::new(0.0, 0.0, 1.0), V3::new(1.0, 0.0, 0.0), V3::new(0.0, 1.0, 0.0)],
    [V3::new(0.0, 0.0, -1.0), V3::new(0.0, 1.0, 0.0), V3::new(1.0, 0.0, 0.0)],
];

fn face_dir(face: u8, u: f64, v: f64) -> V3 {
    let [a, e1, e2] = FACES[face as usize];
    (a + e1 * u + e2 * v).unit()
}

fn angle_dir(a: f64) -> V3 {
    V3::new(a.cos(), a.sin(), 0.0)
}

/// The angle between unit vectors, well conditioned when small.
fn angle(a: V3, b: V3) -> f64 {
    2.0 * (0.5 * (a - b).len()).min(1.0).asin()
}

/// Whether n may be in the cap about c of angular radius theta. Generous: a direction let
/// in from just outside can only raise a ceiling, but one shut out by rounding (cos theta
/// is 1 to rounding for a small cap) could lower it below the maximum.
fn in_cap(n: V3, c: V3, theta: f64) -> bool {
    angle(n, c) <= theta * (1.0 + 1e-9) + 1e-15
}

/// The first patches: each face of the cube of directions in 4 x 4, or the circle in 64
/// arcs.
const FIRST: usize = 1;
const FIRST_ARCS: usize = 4;

/// The direction of the largest n . a over the cap about c whose angular radius has this
/// cosine and sine.
fn cap_argmax(c: V3, cos_t: f64, sin_t: f64, a: V3) -> V3 {
    let along = a.dot(c);
    let t = a - c * along;
    let tl = t.len();
    if tl == 0.0 {
        return c;
    }
    // In the cap where a's own direction is (its angle from c no more than theta).
    if along > 0.0 && tl * cos_t <= along * sin_t {
        return a.unit();
    }
    c * cos_t + t * (sin_t / tl)
}

/// The half-space fields a patch's ceiling is taken over, as their vectors a_j = p - x_j
/// (the field of the half-space through x_j facing n is n . (p - x_j)). Where two come from
/// nearly the same x, the directions where the min passes from one to the other are set by
/// their difference, which rounding blurs: keeping both costs a rounding allowance of about
/// eps |a|^2 / |difference| (`ceiling`), while dropping one costs at most the patch's angle
/// times the difference (the one higher at the center goes, so nothing is lost where the
/// other is lower over the whole patch). Dropping one can only raise the ceiling, so the
/// cheaper is taken.
fn fields(a: &[V3], c: V3, theta: f64) -> ([V3; 5], usize) {
    let scale = a.iter().map(|x| x.len()).fold(0.0, f64::max);
    let close = scale * (16.0 * f64::EPSILON / theta.max(1e-300)).sqrt();
    let mut keep = [V3::ZERO; 5];
    let mut n = 0;
    for &x in a {
        match keep[..n].iter().position(|&y| (x - y).len() < close) {
            Some(i) => {
                if x.dot(c) < keep[i].dot(c) {
                    keep[i] = x;
                }
            }
            None => {
                keep[n] = x;
                n += 1;
            }
        }
    }
    (keep, n)
}

/// A ceiling on g over a patch: the maximum over the patch's directions of the min of the
/// half-space fields n . a_j, each of which g never exceeds.
///
/// Solved in the face's own coordinates: with n = (axis + u e1 + v e2) / N and
/// N = sqrt(1 + u^2 + v^2), each field reads L_j(u, v) / N with L_j affine, two fields tie
/// along a straight line, and the patch is the square [u0, u1] x [v0, v1]; all of it stays
/// well conditioned however small the patch is. With at most three fields at the min where
/// the maximum is, it is at a corner of the square, where one field peaks (inside or along
/// an edge), where two tie (the best point of their line, or where it crosses an edge), or
/// where three tie. The min of all the fields at each, the best of those.
///
/// One field's own peaks are smooth, so rounding their place moves the value by second order
/// only. Where the min changes operand it has a kink, and a point placed off it by rounding
/// can read low by the slope times the misplacement, so a tie gets that allowance; and since
/// the min of a few fields is never above the maximum over the patch of any one of them, or
/// of the min of any two (both found first, from the smooth points and the lines), no
/// allowance takes a tie above those.
fn ceiling(face: u8, (u0, u1, v0, v1): (f64, f64, f64, f64), a: &[V3], enough: f64) -> f64 {
    let [ax, e1, e2] = FACES[face as usize];
    // At most a patch's five fields.
    let k = a.len().min(5);
    let a = &a[..k];
    let scale = a.iter().map(|x| x.len()).fold(0.0, f64::max);
    let margin = 16.0 * f64::EPSILON * scale;
    // L_j = l0 + l1 u + l2 v.
    let mut l = [[0.0; 3]; 5];
    for (c, x) in l.iter_mut().zip(a) {
        *c = [x.dot(ax), x.dot(e1), x.dot(e2)];
    }
    let l = &l[..k];
    let lmax = l.iter().map(|c| c[0].abs() + c[1].abs() + c[2].abs()).fold(0.0, f64::max);
    // Every field at (u, v), clamped into the square.
    let read = |u: f64, v: f64| -> [f64; 5] {
        let (u, v) = (if u.is_nan() { u0 } else { u.clamp(u0, u1) }, if v.is_nan() { v0 } else { v.clamp(v0, v1) });
        let n = 1.0 / (1.0 + u * u + v * v).sqrt();
        let mut f = [f64::INFINITY; 5];
        for (x, c) in f.iter_mut().zip(l) {
            *x = (c[0] + c[1] * u + c[2] * v) * n;
        }
        f
    };
    let lowest = |f: &[f64; 5]| f.iter().copied().fold(f64::INFINITY, f64::min);
    // The best of (p + q t) / sqrt(r + 2 s t + w t^2) over t: where
    // q (r + 2 s t + w t^2) = (p + q t)(s + w t), which is linear in t.
    let crit = |p: f64, q: f64, r: f64, s: f64, w: f64| (p * s - q * r) / (q * s - p * w);

    // Smooth points: the corners, then each field's peak and its best point along each edge.
    let mut pts = [(0.0, 0.0); 29];
    pts[..4].copy_from_slice(&[(u0, v0), (u1, v0), (u1, v1), (u0, v1)]);
    for (j, c) in l.iter().enumerate() {
        let at = 4 + 5 * j;
        // A peak outside the face's hemisphere is clamped to the patch like any other.
        pts[at] = if c[0] > 0.0 { (c[1] / c[0], c[2] / c[0]) } else { (u0, v0) };
        pts[at + 1] = (u0, crit(c[0] + c[1] * u0, c[2], 1.0 + u0 * u0, 0.0, 1.0));
        pts[at + 2] = (u1, crit(c[0] + c[1] * u1, c[2], 1.0 + u1 * u1, 0.0, 1.0));
        pts[at + 3] = (crit(c[0] + c[2] * v0, c[1], 1.0 + v0 * v0, 0.0, 1.0), v0);
        pts[at + 4] = (crit(c[0] + c[2] * v1, c[1], 1.0 + v1 * v1, 0.0, 1.0), v1);
    }
    let pts = &pts[..4 + 5 * k];
    // Each field's maximum over the patch: at its own candidates (the corners, its peak and
    // its best points along the edges), which is all the common case reads.
    let field = |j: usize, (u, v): (f64, f64)| {
        let (u, v) = (if u.is_nan() { u0 } else { u.clamp(u0, u1) }, if v.is_nan() { v0 } else { v.clamp(v0, v1) });
        (l[j][0] + l[j][1] * u + l[j][2] * v) / (1.0 + u * u + v * v).sqrt()
    };
    let mut one = [f64::INFINITY; 5];
    for (j, o) in one.iter_mut().enumerate().take(k) {
        *o = pts[..4].iter().chain(&pts[4 + 5 * j..9 + 5 * j]).map(|&q| field(j, q)).fold(f64::NEG_INFINITY, f64::max) + margin;
    }
    let one = &one[..k];
    // The least of those is a ceiling already; where it is low enough to set the patch
    // aside, the ties need not be solved.
    let first = one.iter().copied().fold(f64::INFINITY, f64::min);
    if first <= enough {
        return first;
    }
    let mut smooth = [[f64::INFINITY; 5]; 29];
    for (f, &(u, v)) in smooth.iter_mut().zip(pts) {
        *f = read(u, v);
    }
    let smooth = &smooth[..pts.len()];
    let mut best = smooth.iter().map(&lowest).fold(f64::NEG_INFINITY, f64::max);
    probe(1);

    // Ties of two: where L_i = L_j, the line t0 + t1 u + t2 v = 0.
    let slope = 2.0 * lmax;
    let err = 8.0 * f64::EPSILON * lmax;
    let mut two = [[f64::INFINITY; 5]; 5];
    for i in 0..k {
        for j in i + 1..k {
            let (c, d) = (l[i], l[j]);
            let t = [c[0] - d[0], c[1] - d[1], c[2] - d[2]];
            let tt = t[1] * t[1] + t[2] * t[2];
            let mut pair = smooth.iter().map(|f| f[i].min(f[j])).fold(f64::NEG_INFINITY, f64::max);
            if tt > 0.0 {
                // The line's point nearest the face's center, its direction, and its best
                // point for field i; then where it crosses the edges. Each is placed to the
                // rounding of t over the length of its part that sets it.
                let tl = tt.sqrt();
                let (pu, pv) = (-t[0] * t[1] / tt, -t[0] * t[2] / tt);
                let (du, dv) = (-t[2] / tl, t[1] / tl);
                let s = crit(c[0] + c[1] * pu + c[2] * pv, c[1] * du + c[2] * dv, 1.0 + pu * pu + pv * pv, pu * du + pv * dv, 1.0);
                let mut points = [(0.0, 0.0, 0.0); 5];
                points[0] = (pu + s * du, pv + s * dv, tl);
                let mut np = 1;
                for u in [u0, u1] {
                    if t[2] != 0.0 {
                        points[np] = (u, -(t[0] + t[1] * u) / t[2], t[2].abs());
                        np += 1;
                    }
                }
                for v in [v0, v1] {
                    if t[1] != 0.0 {
                        points[np] = (-(t[0] + t[2] * v) / t[1], v, t[1].abs());
                        np += 1;
                    }
                }
                let cap = one[i].min(one[j]);
                for &(u, v, w) in &points[..np] {
                    let f = read(u, v);
                    let allow = slope * err * (1.0 + u.abs().min(1e3) + v.abs().min(1e3)) / w;
                    pair = pair.max((f[i].min(f[j]) + allow).min(cap));
                    best = best.max((lowest(&f) + allow).min(cap));
                }
            }
            two[i][j] = pair + margin;
        }
    }

    // Ties of three: where two lines cross.
    for i in 0..k {
        for j in i + 1..k {
            for m in j + 1..k {
                let (c, d, e) = (l[i], l[j], l[m]);
                let t = [c[0] - d[0], c[1] - d[1], c[2] - d[2]];
                let h = [c[0] - e[0], c[1] - e[1], c[2] - e[2]];
                let det = t[1] * h[2] - t[2] * h[1];
                if det != 0.0 {
                    let (u, v) = ((t[2] * h[0] - t[0] * h[2]) / det, (t[0] * h[1] - t[1] * h[0]) / det);
                    let w = (t[1] * t[1] + t[2] * t[2]).sqrt() + (h[1] * h[1] + h[2] * h[2]).sqrt();
                    let allow = slope * err * (1.0 + u.abs().min(1e3) + v.abs().min(1e3)) * w / det.abs();
                    let cap = two[i][j].min(two[i][m]).min(two[j][m]);
                    best = best.max((lowest(&read(u, v)) + allow).min(cap));
                }
            }
        }
    }
    best + margin
}

/// The same on the arc about c (in the plane) of half angle theta, with at most two fields
/// at the min: for each one and each two, the exact maximum over the arc of their min (where
/// one peaks, at the ends, or where two tie, n across their difference; a tie with the
/// rounding allowance `ceiling` gives it, never above either field's own maximum), the least
/// of those.
fn ceiling2(c: V3, theta: f64, a: &[V3], ends: &[V3], enough: f64) -> f64 {
    let (sin_t, cos_t) = theta.sin_cos();
    let scale = a.iter().map(|x| x.len()).fold(0.0, f64::max);
    let margin = 16.0 * f64::EPSILON * scale;
    let peak: Vec<V3> = a.iter().map(|&x| cap_argmax(c, cos_t, sin_t, V3::new(x.x, x.y, 0.0))).collect();
    let one: Vec<f64> = (0..a.len()).map(|i| peak[i].dot(a[i]) + margin).collect();
    let mut best = one.iter().copied().fold(f64::INFINITY, f64::min);
    if best <= enough {
        return best;
    }
    for i in 0..a.len() {
        for j in i + 1..a.len() {
            let set = [a[i], a[j]];
            let mut v = least(peak[i], &set).max(least(peak[j], &set));
            for &n in ends {
                v = v.max(least(n, &set));
            }
            let m = a[i] - a[j];
            let perp = V3::new(-m.y, m.x, 0.0);
            let pl = perp.len();
            if pl > 0.0 {
                let allow = 16.0 * f64::EPSILON * scale * scale / pl;
                for n in [perp * (1.0 / pl), perp * (-1.0 / pl)] {
                    if in_cap(n, c, theta) {
                        v = v.max((least(n, &set) + allow).min(one[i]).min(one[j]));
                    }
                }
            }
            best = best.min(v + margin);
        }
    }
    best
}

/// The least of n . a_j over the set, at n.
fn least(n: V3, a: &[V3]) -> f64 {
    a.iter().map(|&x| n.dot(x)).fold(f64::INFINITY, f64::min)
}

/// A patch waiting in the queue, by its ceiling.
struct Queued {
    ceiling: f64,
    patch: Patch,
}

impl PartialEq for Queued {
    fn eq(&self, o: &Self) -> bool {
        self.ceiling == o.ceiling
    }
}

impl Eq for Queued {}

impl PartialOrd for Queued {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for Queued {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.ceiling.total_cmp(&o.ceiling)
    }
}

impl Convex {
    pub fn new(parts: Vec<Part>, planar: bool) -> Convex {
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut c = Convex { parts, planar, center: V3::ZERO, scale: 1.0, bounds: Aabb::EMPTY, interior: false, seed: Vec::new(), id };
        c.measure();
        c.seed = if planar {
            let step = std::f64::consts::TAU / FIRST_ARCS as f64;
            (0..FIRST_ARCS).map(|i| c.arc(i as f64 * step, (i + 1) as f64 * step)).collect()
        } else {
            let step = 2.0 / FIRST as f64;
            let mut out = Vec::new();
            for face in 0..6u8 {
                for i in 0..FIRST {
                    for j in 0..FIRST {
                        let (u0, v0) = (-1.0 + i as f64 * step, -1.0 + j as f64 * step);
                        out.push(c.patch(face, u0, u0 + step, v0, v0 + step, &[]));
                    }
                }
            }
            out
        };
        // Only the sign is wanted: the search stops once the ceiling is below zero.
        c.interior = c.bracket_with(c.center, c.tol(), 0.0).1 < 0.0;
        c
    }

    fn measure(&mut self) {
        let axes = [V3::new(1.0, 0.0, 0.0), V3::new(0.0, 1.0, 0.0), V3::new(0.0, 0.0, 1.0)];
        let (mut lo, mut hi) = ([0.0; 3], [0.0; 3]);
        let mut sum = V3::ZERO;
        for (k, &e) in axes.iter().enumerate() {
            let (a, b) = (self.support(e), self.support(-e));
            hi[k] = a.dot(e);
            lo[k] = b.dot(e);
            sum = sum + a + b;
        }
        self.bounds = Aabb::new(V3::new(lo[0], lo[1], lo[2]), V3::new(hi[0], hi[1], hi[2]));
        // The mean of points of a convex set is in it.
        self.center = sum * (1.0 / 6.0);
        let s = 0.5 * self.bounds.size().len();
        self.scale = if s > 0.0 && s.is_finite() { s } else { 1.0 };
    }

    /// A patch of a face of the cube of directions, reusing support points already found
    /// along its directions.
    fn patch(&self, face: u8, u0: f64, u1: f64, v0: f64, v1: f64, known: &[(V3, V3)]) -> Patch {
        let (um, vm) = (0.5 * (u0 + u1), 0.5 * (v0 + v1));
        let dirs = [face_dir(face, um, vm), face_dir(face, u0, v0), face_dir(face, u1, v0), face_dir(face, u1, v1), face_dir(face, u0, v1)];
        let pts = dirs.map(|d| known.iter().find(|(e, _)| *e == d).map(|(_, x)| *x).unwrap_or_else(|| self.support(d)));
        let theta = dirs[1..].iter().map(|&k| angle(dirs[0], k)).fold(0.0, f64::max);
        Patch { face, u0, u1, v0, v1, dirs, pts, theta }
    }

    fn arc(&self, a0: f64, a1: f64) -> Patch {
        let dirs = [angle_dir(0.5 * (a0 + a1)), angle_dir(a0), angle_dir(a1), V3::ZERO, V3::ZERO];
        let pts = [self.support(dirs[0]), self.support(dirs[1]), self.support(dirs[2]), V3::ZERO, V3::ZERO];
        Patch { face: 0, u0: a0, u1: a1, v0: 0.0, v1: 0.0, dirs, pts, theta: 0.5 * (a1 - a0) }
    }

    fn children(&self, q: &Patch) -> Vec<Patch> {
        if self.planar {
            let m = 0.5 * (q.u0 + q.u1);
            return vec![self.arc(q.u0, m), self.arc(m, q.u1)];
        }
        let (um, vm) = (0.5 * (q.u0 + q.u1), 0.5 * (q.v0 + q.v1));
        let known: Vec<(V3, V3)> = q.dirs.iter().copied().zip(q.pts.iter().copied()).collect();
        vec![
            self.patch(q.face, q.u0, um, q.v0, vm, &known),
            self.patch(q.face, um, q.u1, q.v0, vm, &known),
            self.patch(q.face, um, q.u1, vm, q.v1, &known),
            self.patch(q.face, q.u0, um, vm, q.v1, &known),
        ]
    }

    /// The patch's floor at p (the best of g at its directions, and that direction) and its
    /// ceiling.
    /// `best` is the best floor so far: a ceiling within `tol` of it is enough.
    fn bound(&self, q: &Patch, p: V3, best: f64, tol: f64) -> (f64, V3, f64) {
        probe(0);
        let k = if self.planar { 3 } else { 5 };
        let mut a = [V3::ZERO; 5];
        let mut floor = (f64::NEG_INFINITY, q.dirs[0]);
        for (i, x) in a.iter_mut().enumerate().take(k) {
            *x = p - q.pts[i];
            let g = q.dirs[i].dot(*x);
            if g > floor.0 {
                floor = (g, q.dirs[i]);
            }
        }
        let (a, n) = fields(&a[..k], q.dirs[0], q.theta);
        let a = &a[..n];
        let enough = best.max(floor.0) + tol;
        let top = if self.planar { ceiling2(q.dirs[0], q.theta, a, &q.dirs[..3], enough) } else { ceiling(q.face, (q.u0, q.u1, q.v0, q.v1), a, enough) };
        (floor.0, floor.1, top)
    }

    /// The support point along d (the first piece's where several tie).
    pub fn support(&self, d: V3) -> V3 {
        let mut best = (f64::NEG_INFINITY, self.center);
        for part in &self.parts {
            let x = part.support(d);
            let v = x.dot(d);
            if v > best.0 {
                best = (v, x);
            }
        }
        best.1
    }

    /// How far the set reaches along d (in the plane for a 2D hull: d.z = 0).
    pub fn reach(&self, d: V3) -> f64 {
        self.support(d).dot(d)
    }

    fn tol(&self) -> f64 {
        TOL * self.scale
    }

    /// The signed distance at p, within `TOL` times the size, never larger in magnitude.
    pub fn sd(&self, p: V3) -> f64 {
        let (lower, upper, _) = self.bracket(p);
        if lower > 0.0 {
            lower
        } else if upper < 0.0 {
            upper
        } else {
            0.0
        }
    }

    /// A 2D hull's signed distance at q.
    pub fn sd2(&self, q: V2) -> f64 {
        self.sd(V3::new(q.x, q.y, 0.0))
    }

    /// A floor and a ceiling on the signed distance at p, within `TOL` times the size of
    /// each other unless the budget ran out, and the floor's direction.
    pub fn bracket(&self, p: V3) -> (f64, f64, V3) {
        self.bracket_with(p, self.tol(), f64::INFINITY)
    }

    /// The signed distance at p for a reader that needs it only to `tol` and only within
    /// `band` of zero (a cache storing values clamped to a band): within `tol` of the
    /// distance where that is within `band`, and otherwise beyond `band` on the same side.
    /// Never larger in magnitude than the distance.
    ///
    /// Made for reading many nearby points in turn (a cache's nodes): each thread carries
    /// its tree of patches from one point to the next (`Carried`). A ceiling proven at a
    /// holds at p raised by the most n . (p - a) over its patch, so a whole subtree far from
    /// the answer is set aside by one carried ceiling, and only patches the move could
    /// matter for are proven again or split. The floor starts from the last point's best
    /// direction. The roots still cover every direction and every carried ceiling is still a
    /// bound, so the value is what a fresh search to `tol` would allow.
    ///
    /// The sign is proven except within `SIGN` times the size of the surface: a read that
    /// stops at `tol` with neither sign proven (the point is within `tol` of the surface)
    /// goes on to that finer tolerance, the carried tree making it cheap, and only where it
    /// reads 0 there does the zero rule decide. (Not to `TOL`: on a sharp edge the field
    /// peaks along an arc of directions, and rounding keeps every ceiling there a little
    /// above the floor, so the search would run to its budget.) A point where some
    /// direction already reads exactly zero lies on a supporting plane, never inside. On
    /// the surface itself (a node of a grid that meets a face) the finer read could never
    /// prove a sign, so the zero rule decides at once, as it does for any shape's exact
    /// zero. The one cost: a point exactly on a face's plane but past the face's edge,
    /// within `tol` of it, is outside and is read as the surface.
    pub fn sd_within(&self, p: V3, tol: f64, band: f64) -> f64 {
        let fine = SIGN * self.scale;
        let (mut floor, mut upper) = self.read_within(p, tol, band);
        if floor < 0.0 && upper >= 0.0 && tol > fine {
            (floor, upper) = self.read_within(p, fine, band);
        }
        if floor > 0.0 {
            floor
        } else if upper < 0.0 {
            upper
        } else {
            0.0
        }
    }

    /// The floor and the ceiling a carried read proves (`sd_within`).
    fn read_within(&self, p: V3, tol: f64, band: f64) -> (f64, f64) {
        let tol = tol.max(self.tol());
        CARRIED.with(|cell| {
            let mut trees = cell.borrow_mut();
            // This hull's tree to the front, or a fresh one there.
            match trees.iter().position(|c| c.id == self.id && c.nodes.len() <= CARRY) {
                Some(i) => trees[..=i].rotate_right(1),
                None => {
                    trees.retain(|c| c.id != self.id);
                    trees.truncate(TREES - 1);
                    let nodes = self.seed.iter().map(Node::of).collect();
                    trees.insert(0, Carried { id: self.id, best: V3::new(0.0, 0.0, 1.0), nodes, patches: self.seed.clone(), roots: self.seed.len() });
                }
            }
            let c = &mut trees[0];
            let mut floor = (c.best.dot(p) - self.reach(c.best), c.best);
            // The roots (six faces, or four arcs), highest carried ceiling first; no allocation
            // here, as many threads read at once.
            let mut roots = [(f64::NEG_INFINITY, 0u32); 6];
            let nr = c.roots.min(6);
            for (k, r) in roots.iter_mut().enumerate().take(nr) {
                *r = (carried(&c.nodes[k], p), k as u32);
            }
            roots[..nr].sort_by(|x, y| y.0.total_cmp(&x.0));
            let mut upper = f64::NEG_INFINITY;
            let mut splits = 0;
            for &(_, k) in &roots[..nr] {
                upper = upper.max(self.visit(c, k, p, &mut floor, tol, band, &mut splits));
            }
            c.best = floor.1;
            (floor.0, upper.max(floor.0))
        })
    }

    /// A ceiling at p over node k's directions, refining the node where its carried ceiling
    /// is not settled: above the floor by more than `tol`, and not beyond `band`. After
    /// `BUDGET` splits in one read no node is split again, as in `bracket_with`: where the
    /// field peaks on a kink, rounding can hold every ceiling along the ridge above a
    /// tolerance near `TOL`, and the ridge would be split without end.
    #[allow(clippy::too_many_arguments)]
    fn visit(&self, c: &mut Carried, k: u32, p: V3, floor: &mut (f64, V3), tol: f64, band: f64, splits: &mut usize) -> f64 {
        probe(4);
        let node = c.nodes[k as usize];
        let settled = |b: f64, floor: f64| b <= floor + tol || floor > band || b < -band;
        let b = carried(&node, p);
        if settled(b, floor.0) {
            return b;
        }
        if node.n == 0 {
            let mut ceiling = b;
            let patch = c.patches[k as usize];
            if node.at != Some(p) {
                let (f, d, top) = self.bound(&patch, p, floor.0, tol);
                if f > floor.0 {
                    *floor = (f, d);
                }
                c.nodes[k as usize].at = Some(p);
                c.nodes[k as usize].ceiling = top;
                ceiling = top;
                if settled(top, floor.0) {
                    return top;
                }
            }
            // Too small to split further, or the read's splits are spent: its ceiling stands.
            if patch.u1 - patch.u0 <= 1e-12 * (1.0 + patch.u0.abs()) || *splits >= BUDGET {
                return ceiling;
            }
            *splits += 1;
            probe(3);
            let base = c.nodes.len() as u32;
            let kids = self.children(&patch);
            for (i, q) in kids.iter().enumerate() {
                c.nodes.push(Node::of(q));
                c.patches.push(*q);
                c.nodes[k as usize].kids[i] = base + i as u32;
            }
            c.nodes[k as usize].n = kids.len() as u8;
        }
        let inner = c.nodes[k as usize];
        // Leaves not yet bounded at p are bounded first, all of them: the floor rises
        // before any is descended into, and they are visited in the order of their ceilings
        // at p, not their carried ones (a fresh leaf's is infinite, which says nothing about
        // where the peak is; descending one at random can split a long way down a ridge
        // below the peak before the floor rises to set it aside).
        for &j in &inner.kids[..inner.n as usize] {
            let kid = c.nodes[j as usize];
            if kid.n == 0 && kid.at != Some(p) && !settled(carried(&kid, p), floor.0) {
                let (f, d, top) = self.bound(&c.patches[j as usize], p, floor.0, tol);
                if f > floor.0 {
                    *floor = (f, d);
                }
                c.nodes[j as usize].at = Some(p);
                c.nodes[j as usize].ceiling = top;
            }
        }
        let mut order = [(f64::NEG_INFINITY, 0u32); 4];
        for (o, &j) in order.iter_mut().zip(&inner.kids[..inner.n as usize]) {
            *o = (carried(&c.nodes[j as usize], p), j);
        }
        order[..inner.n as usize].sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut r = f64::NEG_INFINITY;
        for &(_, j) in &order[..inner.n as usize] {
            r = r.max(self.visit(c, j, p, floor, tol, band, splits));
        }
        c.nodes[k as usize].at = Some(p);
        c.nodes[k as usize].ceiling = r;
        r
    }

    /// The bracket to `tol`, stopped early once it is proven beyond `band` either way.
    fn bracket_with(&self, p: V3, tol: f64, band: f64) -> (f64, f64, V3) {
        let mut floor = (f64::NEG_INFINITY, V3::new(0.0, 0.0, 1.0));
        let mut queue = std::collections::BinaryHeap::with_capacity(4 * self.seed.len());
        let take = |q: Patch, floor: &mut (f64, V3), queue: &mut std::collections::BinaryHeap<Queued>| {
            let (f, d, top) = self.bound(&q, p, floor.0, tol);
            if f > floor.0 {
                *floor = (f, d);
            }
            queue.push(Queued { ceiling: top, patch: q });
        };
        for q in &self.seed {
            take(*q, &mut floor, &mut queue);
        }
        let mut splits = 0;
        while let Some(top) = queue.pop() {
            // The highest ceiling left bounds every direction not yet ruled out.
            if top.ceiling - floor.0 <= tol || floor.0 > band || top.ceiling < -band || splits >= BUDGET {
                return (floor.0, top.ceiling.max(floor.0), floor.1);
            }
            splits += 1;
            probe(3);
            for q in self.children(&top.patch) {
                take(q, &mut floor, &mut queue);
            }
        }
        (floor.0, floor.0, floor.1)
    }

    /// An outward normal of the set at p (on its surface): the direction of the best floor,
    /// a normal of the nearest face.
    pub fn normal(&self, p: V3) -> V3 {
        self.bracket(p).2
    }

    /// Where the field at p peaks over directions, read to `tol`: the normal of the nearest
    /// face outside, of the nearest supporting plane inside.
    pub fn lead(&self, p: V3, tol: f64) -> V3 {
        self.bracket_with(p, tol.max(self.tol()), f64::INFINITY).2
    }

    /// The pieces by their reach along n, farthest first.
    pub fn ranked(&self, n: V3) -> Vec<(usize, f64)> {
        let mut out: Vec<(usize, f64)> = self.parts.iter().enumerate().map(|(j, part)| (j, part.support(n).dot(n))).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    /// How far the support points along directions within `eta` of n lie from the one along
    /// n: about a face's width where n is a face's normal, about eta times the radius of
    /// curvature where the boundary is smooth.
    pub fn spread(&self, n: V3, eta: f64) -> f64 {
        let (t1, t2) = across(n);
        let x0 = self.support(n);
        (0..8)
            .map(|k| {
                let (s, c) = (k as f64 * std::f64::consts::FRAC_PI_4).sin_cos();
                (self.support((n + (t1 * c + t2 * s) * eta).unit()) - x0).len()
            })
            .fold(0.0, f64::max)
    }

    /// Whether, at every point within `rho` of m, the set's field is the field of the hull of
    /// the pieces in `set` alone, to `tol` (never above it: that hull is inside this one).
    /// `r` is a direction to compare against, best where the field peaks at m (`lead`).
    ///
    /// The proof, over squares of directions: a square is set aside when no point of the
    /// ball can read the smaller hull's field higher along it than along r (`excess`); every
    /// other square must be one where the pieces in `set` reach as far as the rest, to
    /// `tol`. Then at each point the smaller hull's field peaks where its support is the
    /// whole hull's, so the two fields agree there and nowhere is the smaller one higher.
    pub fn holds_parts(&self, set: &[usize], m: V3, rho: f64, r: V3, tol: f64) -> bool {
        if self.planar || set.is_empty() {
            return false;
        }
        let support = |d: V3, mine: bool| -> Option<V3> {
            let mut best: Option<(f64, V3)> = None;
            for (j, part) in self.parts.iter().enumerate() {
                if set.contains(&j) != mine {
                    continue;
                }
                let x = part.support(d);
                let v = x.dot(d);
                if best.is_none_or(|b| v > b.0) {
                    best = Some((v, x));
                }
            }
            best.map(|b| b.1)
        };
        let Some(sr) = support(r, true) else { return false };
        let others = (0..self.parts.len()).any(|j| !set.contains(&j));
        let gr = r.dot(m - sr);
        // Set aside only what reads below r's field by more than rounding.
        let floor = gr - 1e-12 * self.scale;
        let mut stack: Vec<Square> = Square::faces().collect();
        let mut splits = 0;
        while let Some(sq) = stack.pop() {
            let dirs = sq.dirs();
            let theta = dirs[1..].iter().map(|&k| angle(dirs[0], k)).fold(0.0, f64::max);
            let Some(s) = dirs.iter().map(|&d| support(d, true)).collect::<Option<Vec<V3>>>() else { return false };
            let a = [m - s[0], m - s[1], m - s[2], m - s[3], m - s[4]];
            if excess(&sq, &dirs, theta, &a, r, rho, floor) < floor {
                continue;
            }
            if !others {
                continue;
            }
            let Some(o) = dirs.iter().map(|&d| support(d, false)).collect::<Option<Vec<V3>>>() else { return false };
            // Held: one of the set's support points, read along each corner's direction,
            // reaches as far as the rest of the hull there. The support function is convex
            // along the face's plane, so inside the square it is at most its corners' values
            // weighted as the point is; a point's own reach is linear there.
            let held = (0..5).any(|j| (0..4).all(|i| {
                let w = sq.raw(i);
                w.dot(s[j]) >= w.dot(o[i + 1]) - tol
            }));
            if held {
                continue;
            }
            // Given up: a direction here where the rest reaches past the set by more than
            // tol, and along which some point of the ball may read the smaller hull's field
            // at least as high as along r.
            if (0..5).any(|i| dirs[i].dot(o[i]) > dirs[i].dot(s[i]) + tol && dirs[i].dot(a[i]) + rho * (dirs[i] - r).len() >= gr) {
                return false;
            }
            splits += 1;
            if sq.level >= ASPECT_LEVEL || splits > ASPECT_SPLITS {
                return false;
            }
            stack.extend(sq.kids());
        }
        true
    }

    /// Whether, at every point within `rho` of m, the set's field is the field of its
    /// supporting half-space facing n0 (n0 . p - reach(n0)) to `tol`: never above it, as the
    /// set's field is the max over all such. Over squares of directions: a square is done
    /// when no point of the ball can read the field along it above the half-space's by more
    /// than `tol` (`excess`), and the search stops as soon as one direction does (then no
    /// half-space along n0 serves: a face is curved there, or the ball reaches past its
    /// edge).
    pub fn holds_half(&self, n0: V3, m: V3, rho: f64, tol: f64) -> bool {
        if self.planar {
            return false;
        }
        let top = n0.dot(m) - self.reach(n0) + tol;
        let mut stack: Vec<Square> = Square::faces().collect();
        let mut splits = 0;
        while let Some(sq) = stack.pop() {
            let dirs = sq.dirs();
            let theta = dirs[1..].iter().map(|&k| angle(dirs[0], k)).fold(0.0, f64::max);
            let x = dirs.map(|d| self.support(d));
            let a = [m - x[0], m - x[1], m - x[2], m - x[3], m - x[4]];
            // Exact at each direction: the most over the ball of g(n, p) - g(n0, p) is
            // g(n, m) - g(n0, m) + rho |n - n0|.
            if (0..5).any(|i| dirs[i].dot(a[i]) + rho * (dirs[i] - n0).len() > top) {
                return false;
            }
            if excess(&sq, &dirs, theta, &a, n0, rho, top) <= top {
                continue;
            }
            splits += 1;
            if sq.level >= ASPECT_LEVEL || splits > ASPECT_SPLITS {
                return false;
            }
            stack.extend(sq.kids());
        }
        true
    }
}

/// Squares of directions a certificate (`Convex::holds_parts`, `Convex::holds_half`) may
/// split, and the levels it may split them to, before it gives up.
const ASPECT_SPLITS: usize = 4000;
const ASPECT_LEVEL: u8 = 24;

/// Two unit directions across n.
fn across(n: V3) -> (V3, V3) {
    let a = if n.x.abs() < 0.9 { V3::new(1.0, 0.0, 0.0) } else { V3::new(0.0, 1.0, 0.0) };
    let t1 = (a - n * n.dot(a)).unit();
    (t1, n.cross(t1))
}

/// A square of directions on a face of the cube, as a certificate splits them.
#[derive(Clone, Copy, Debug)]
struct Square {
    face: u8,
    level: u8,
    u0: f64,
    u1: f64,
    v0: f64,
    v1: f64,
}

impl Square {
    fn faces() -> impl Iterator<Item = Square> {
        (0..6u8).map(|face| Square { face, level: 0, u0: -1.0, u1: 1.0, v0: -1.0, v1: 1.0 })
    }

    /// The corners' (u, v) in `Patch` order: u0 v0, u1 v0, u1 v1, u0 v1.
    fn corners(&self) -> [(f64, f64); 4] {
        [(self.u0, self.v0), (self.u1, self.v0), (self.u1, self.v1), (self.u0, self.v1)]
    }

    /// The center's direction, then the corners'.
    fn dirs(&self) -> [V3; 5] {
        let c = self.corners();
        [face_dir(self.face, 0.5 * (self.u0 + self.u1), 0.5 * (self.v0 + self.v1)), face_dir(self.face, c[0].0, c[0].1), face_dir(self.face, c[1].0, c[1].1), face_dir(self.face, c[2].0, c[2].1), face_dir(self.face, c[3].0, c[3].1)]
    }

    /// Corner i's direction as the point axis + u e1 + v e2 of the face's plane.
    fn raw(&self, i: usize) -> V3 {
        let [a, e1, e2] = FACES[self.face as usize];
        let (u, v) = self.corners()[i];
        a + e1 * u + e2 * v
    }

    fn kids(&self) -> [Square; 4] {
        let (um, vm) = (0.5 * (self.u0 + self.u1), 0.5 * (self.v0 + self.v1));
        let at = |u0, u1, v0, v1| Square { face: self.face, level: self.level + 1, u0, u1, v0, v1 };
        [at(self.u0, um, self.v0, vm), at(um, self.u1, self.v0, vm), at(um, self.u1, vm, self.v1), at(self.u0, um, vm, self.v1)]
    }
}

/// A ceiling on the most, over the square's directions n, of min_j n . a_j + rho |n - r| (r
/// a unit direction). For any s > 0, s |n - r| <= (|n - r|^2 + s^2) / 2 and
/// |n - r|^2 = 2 - 2 n . r, so rho |n - r| <= rho (1 - n . r) / s + rho s / 2, which is
/// affine in n: each field shifts by -(rho / s) r, the rest is a constant, and `ceiling`
/// takes it from there. s is the square's distance from r (its chord where r is in it),
/// where the bound touches.
fn excess(sq: &Square, dirs: &[V3; 5], theta: f64, a: &[V3; 5], r: V3, rho: f64, enough: f64) -> f64 {
    let chord = 2.0 * (0.5 * theta).sin();
    let s = (dirs[0] - r).len().max(chord).max(1e-300);
    let k = rho / s;
    let c = k + 0.5 * rho * s;
    let shifted = a.map(|x| x - r * k);
    let (f, n) = fields(&shifted, dirs[0], theta);
    ceiling(sq.face, (sq.u0, sq.u1, sq.v0, sq.v1), &f[..n], enough - c) + c
}

/// The hull of two balls, of radius r1 about the origin and r2 about (0, 0, h), at q: its
/// signed distance, exact inside and out (the cone tangent to both where q's nearest point
/// is on it, else the ball nearer along the axis). The balls must not hold one another:
/// |r1 - r2| < h.
pub fn round_cone(q: V3, r1: f64, r2: f64, h: f64) -> f64 {
    let b = (r1 - r2) / h;
    let a = (1.0 - b * b).sqrt();
    let rho = q.x.hypot(q.y);
    let k = a * q.z - b * rho;
    if k < 0.0 {
        rho.hypot(q.z) - r1
    } else if k > a * h {
        rho.hypot(q.z - h) - r2
    } else {
        a * rho + b * q.z - r1
    }
}

/// Hulls for the other crates' tests, with every kind of piece: a sphere, a turned and
/// sheared box, a cone and a tetrahedron; a partial revolve of a circle and a tapered
/// extrusion; a Minkowski sum of a turned box, a cone and a ball; an extruded 2D hull of a
/// circle, a turned square and a triangle; and the hull
/// of an extruded outline (a cubic, a quadratic, an arc and an elliptical arc, and a
/// triangle of segments) with that outline revolved; in a union under transforms.
#[doc(hidden)]
pub fn specimen_solid() -> Solid {
    use crate::solid::{Piece, Union};
    use std::f64::consts::PI;
    let at = |x: f64, y: f64, z: f64| format!("multmatrix([[1, 0, 0, {x}], [0, 1, 0, {y}], [0, 0, 1, {z}], [0, 0, 0, 1]])");
    let src = format!(
        "union() {{
            hull() {{
                {} sphere(r = 1.5);
                multmatrix([[0.36, -0.48, 0.8, 4], [0.8, 0.6, 0.3, 0], [-0.48, 0.64, 0.6, 1], [0, 0, 0, 1]]) cube(size = [2, 1, 3], center = true);
                {} cylinder(h = 3, r1 = 1.5, r2 = 0.25, center = false);
                polyhedron(points = [[5, 3, 3], [6, 3, 3], [5, 4, 3], [5, 3, 4]], faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]);
            }}
            {} hull() {{
                rotate_extrude(angle = 120, start = 30) {} circle(r = 0.75);
                {} linear_extrude(height = 2, center = false, scale = [0.5, 1.5]) square(size = [2, 1], center = true);
            }}
            {} minkowski() {{
                multmatrix([[0.36, -0.48, 0.8, 0], [0.8, 0.6, 0, 0], [-0.48, 0.64, 0.6, 0], [0, 0, 0, 1]]) cube(size = [2, 1, 3], center = true);
                cylinder(h = 1, r1 = 0.5, r2 = 0.25, center = false);
                sphere(r = 0.25);
            }}
            {} linear_extrude(height = 2, center = false) hull() {{
                {} circle(r = 1.5);
                multmatrix([[0.8, -0.6, 0, 3], [0.6, 0.8, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]]) square(size = [2, 1], center = true);
                polygon(points = [[-1, 3], [0, 4.5], [1.5, 3.5]], paths = [[0, 1, 2]]);
            }}
        }}",
        at(-3.0, 1.0, 0.0),
        at(0.0, 3.0, -2.0),
        at(14.0, 0.0, 0.0),
        at(3.0, 0.0, 0.0),
        at(0.0, -3.0, 0.0),
        at(8.0, -6.0, 0.0),
        at(0.0, 12.0, 0.0),
        at(-2.0, -1.0, 0.0)
    );
    let csg = crate::read(&src, &crate::Options::default()).expect("the specimen reads").solid;
    let v = |x: f64, y: f64| V2::new(x, y);
    let outline = Outline::new(vec![
        Piece::Cubic([v(0.0, 0.0), v(0.7, -0.5), v(1.3, 0.5), v(2.0, 0.0)]),
        Piece::Quad([v(2.0, 0.0), v(3.0, 1.0), v(2.0, 2.0)]),
        Piece::Arc { c: v(1.0, 2.0), r: 1.0, a0: 0.0, a1: PI },
        Piece::Ellipse { c: v(0.0, 1.0), major: v(0.0, 1.0), ratio: 0.5, t0: 0.0, t1: PI },
        Piece::Line([v(3.0, 3.0), v(4.0, 3.0)]),
        Piece::Line([v(4.0, 3.0), v(3.0, 4.0)]),
        Piece::Line([v(3.0, 4.0), v(3.0, 3.0)]),
    ]);
    let moved = |s: Solid, x: f64, y: f64| crate::lower::transform3(s, Affine { t: V3::new(x, y, 0.0), ..Affine::IDENTITY }).expect("a translation");
    let flat = Solid::Extrude { shape: Box::new(Shape2::Outline(Box::new(outline.clone()))), h: 1.0 };
    let spun = crate::lower::revolve(Shape2::Outline(Box::new(outline.map(&Affine2 { m: [[1.0, 0.0], [0.0, 1.0]], t: V2::new(1.0, 0.0) })))).expect("on the positive side");
    let pair = Solid::Union(Box::new(Union::of3(vec![flat.clone(), moved(spun.clone(), 0.0, 6.0)], vec![flat.bounds(), moved(spun, 0.0, 6.0).bounds()])));
    let text = Solid::Hull(Box::new(Hull::of_solid(pair).expect("supported").expect("not empty")));
    let kids = vec![csg, moved(text, 14.0, 12.0)];
    let boxes = kids.iter().map(Solid::bounds).collect();
    Solid::Union(Box::new(Union::of3(kids, boxes)))
}

mod minkowski;
pub use minkowski::{sum_shapes, sum_solids};

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) fn held_count() -> usize {
    CARRIED.with(|c| c.borrow().first().map_or(0, |c| c.nodes.len()))
}
