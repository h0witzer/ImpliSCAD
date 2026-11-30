//! The field tree as a tape: whole shapes, and min, max and negation over them (M2 step 1,
//! docs/ROADMAP.md).
//!
//! - **Every transform moves down to the shapes.** A transform's value is its child's read
//!   through the map and divided by the map's norm. min, max and negation commute with
//!   division by a positive number, so the maps and norms of a shape's ancestors compose
//!   into one map and one divisor on the shape itself, and the tape above the shapes is
//!   nothing but min, max and negation (and extrusion, which is positively homogeneous:
//!   `extrude(d / n, w / n) = extrude(d, w) / n`, and a partial revolve's choice by the
//!   sign of its wedge's side, which division by n does not change).
//! - **Twisted and scaled extrusions** lift their plane shapes through the pulled-back
//!   point and scale each by the same positive factor at a point (`Lift::Twist`), which
//!   min, max and negation commute with; **partial revolves** read their shape in the
//!   meridian and in each cap's plane, and choose with `Op::Sector`.
//! - **A shape is one instruction** with its parameters as data, as Pribadi's renderer
//!   turns arithmetic into `OP_LINE` and `OP_ELLIPSE` and Turitzin's engine keeps edits:
//!   the GPU reads shapes from a buffer instead of compiling code per model.
//! - **A union's box terms are box shapes**: `max(operand, distance to its box)`, the term
//!   that lets the CPU skip far operands without changing the value.
//! - **A large union's mins follow its box tree**, a balanced tree of mins over operands
//!   grouped in space, so step 2's pruning can settle a whole group at once.
//! - **Springs and helical sweeps are one shape each**, read in their frames: their nearest
//!   points and copies of the profile are found per point, so there is nothing to unroll.
//! - **A hull is one shape** (a 2D hull one plane shape): its value is a max over
//!   directions found per point, which min, max and negation above it read like any other.
//!   Over a small region it often reads as something simpler, proven per region on the CPU
//!   (`Tape::hull_aspects`): one of its pieces' own fields, the round cone of two of its
//!   spheres (shapes made with the tape, `Tape::aspects`), or one supporting half-space
//!   (`Op::Half`).
//! - **2D shapes are plane shapes**: the point is lifted into the plane (x, y for an extrude;
//!   the distance from the axis and z for a revolve) and read through the shape's own 2D
//!   map. An extrude adds a slab shape for its height and an `Extrude` instruction.
//!
//! `Tape::eval` is the double-precision interpreter. It reads every instruction, so it is
//! slower than `Solid::sd`, which skips far operands through the box trees; its job is
//! to be the reference the specialized tapes and the GPU interpreter are tested against.

mod special;

pub use special::{Scratch, Special};

use std::collections::HashMap;
use std::sync::Arc;

use isc_field::geom::{Aabb, Affine, Affine2, V2, V3};
use isc_field::hull::{round_cone, Convex, PartKind};
use isc_field::solid::{HelixSweep, Polyhedron, Shape2, Solid, Spring, TwistMap, Union};
use isc_field::sweep::wedge_side;

/// An instruction: its operands are earlier instructions' numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    Const(f64),
    /// Shape number k (`Tape::shapes`).
    Shape(u32),
    Min(u32, u32),
    Max(u32, u32),
    Neg(u32),
    /// A 2D distance extruded over a slab's height (`isc_field::solid::extrude`).
    Extrude(u32, u32),
    /// A partial revolve's choice (`isc_field::sweep::Sector`): the first operand where the
    /// third (the wedge's side) reads at or below zero, the second elsewhere.
    Sector(u32, u32, u32),
    /// A hull's supporting half-space, put in the place of hull shape k (the first number)
    /// over a region where it is proven to read as the hull (`Tape::hull_aspects`):
    /// n . p - d in world coordinates, n given by its octahedral coordinates
    /// (`oct_decode`), all three numbers in single precision as the GPU reads them (the CPU
    /// reads the same numbers in double).
    Half(u32, [f32; 3]),
}

/// A unit direction's octahedral coordinates: its point on the octahedron
/// |x| + |y| + |z| = 1, the lower half folded out over the upper.
pub fn oct_encode(n: V3) -> [f64; 2] {
    let l = n.x.abs() + n.y.abs() + n.z.abs();
    let (x, y) = (n.x / l, n.y / l);
    if n.z >= 0.0 {
        [x, y]
    } else {
        let sg = |v: f64| if v >= 0.0 { 1.0 } else { -1.0 };
        [(1.0 - y.abs()) * sg(x), (1.0 - x.abs()) * sg(y)]
    }
}

/// The unit direction with these octahedral coordinates (`oct_encode`); the GPU's `oct` is
/// the same in single precision.
pub fn oct_decode(u: f64, v: f64) -> V3 {
    let z = 1.0 - u.abs() - v.abs();
    let t = (-z).max(0.0);
    let x = if u >= 0.0 { u - t } else { u + t };
    let y = if v >= 0.0 { v - t } else { v + t };
    V3::new(x, y, z).unit()
}

/// `Op::Half`'s value at p.
pub fn half(e: [f32; 3], p: V3) -> f64 {
    oct_decode(e[0] as f64, e[1] as f64).dot(p) - e[2] as f64
}

/// A shape read in its own frame: `kind` at `map(p)`, divided by `div`.
#[derive(Clone, Debug)]
pub struct Shape {
    pub map: Affine,
    pub div: f64,
    pub kind: Kind,
    /// A union's box term: the box of one operand, which holds it.
    pub bounding: bool,
}

#[derive(Clone, Debug)]
pub enum Kind {
    Sphere { r: f64 },
    /// A box about the origin with these half sides.
    Cuboid { half: V3 },
    /// About +z from z = 0 (radius r1) to z = h (r2).
    Frustum { h: f64, r1: f64, r2: f64 },
    Polyhedron(Arc<Polyhedron>),
    /// An extrude's height: |z - h/2| - h/2 (with h = 0, |z|: a partial revolve's distance
    /// across a cap's plane).
    Slab { h: f64 },
    /// A partial revolve's wedge from `lo` counterclockwise to `hi` (`Sector::side`): at or
    /// below zero in the closed wedge, 1-Lipschitz.
    Wedge { lo: V2, hi: V2, reflex: bool },
    /// A spring (`isc_field::helix::Spring`), read in its frame (the map holds the frame).
    Spring(Arc<Spring>),
    /// A helical sweep (`isc_field::helix::HelixSweep`), read in its frame: one shape, since
    /// its copies of the profile are found per point. The viewer reads sweeps whose profile
    /// is one plane shape under 2D maps.
    Helix(Arc<HelixSweep>),
    /// A hull (`isc_field::hull::Convex`), read in its frame: one shape, its value found per
    /// point by the search over directions.
    Hull(Arc<Convex>),
    /// The hull of two balls, of radius r1 about the origin and r2 about (0, 0, h)
    /// (`isc_field::hull::round_cone`): a hull's aspect (`Tape::aspects`).
    RoundCone { h: f64, r1: f64, r2: f64 },
    /// A 2D shape (a circle, a rectangle, a polygon, edges, an outline or a 2D hull, as `Shape2`) at
    /// `map2(lift(p))`, divided by `div2` (and by the shape's `div`).
    Plane { lift: Lift, map2: Affine2, div2: f64, shape: Arc<Shape2> },
}

/// How a point enters a plane shape's plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lift {
    /// (x, y): an extrude's.
    Xy,
    /// (the distance from the z axis, z): a revolve's.
    Rz,
    /// A twisted or scaled extrusion's pulled-back point (`TwistMap::pull`); the shape's
    /// value is multiplied by sigma and divided by the map's Lipschitz constant (0 where
    /// sigma is). min, max and negation commute with that positive factor, which every
    /// shape of one extrusion shares at a point, so the shapes give the extrusion's G.
    Twist(TwistMap),
}

/// A model's tape. The last instruction is the model's value.
#[derive(Clone, Debug, Default)]
pub struct Tape {
    pub ops: Vec<Op>,
    pub shapes: Vec<Shape>,
    /// Each hull shape's aspects, by its number: shapes no instruction of `ops` reads, which
    /// a region's tape may read in the hull's place where that is proven (`hull_aspects`).
    pub aspects: HashMap<u32, Aspects>,
    /// For each shape, the hull it is an aspect of (u32::MAX for none).
    pub aspect_of: Vec<u32>,
}

/// What a hull shape may read as over a region (`Tape::hull_aspects`). Made for hulls under
/// a similarity only (a rotation or reflection times one scale): under any other map the
/// hull's shape reads a bound, not a distance, and nothing simpler is the same bound.
#[derive(Clone, Debug)]
pub struct Aspects {
    /// Each piece's own field as a shape, where the GPU reads one: a sphere, box or cylinder
    /// under a similarity.
    pub parts: Vec<Option<u32>>,
    /// The round cone of each two spheres (i < j, shape), for hulls of at most `PAIRED`
    /// spheres.
    pub pairs: Vec<(u32, u32, u32)>,
    /// The scale of the hull shape's map: world lengths times this are the hull's.
    pub scale: f64,
}

/// The most spheres a hull may have for its pairs to be made (one shape per two).
const PAIRED: usize = 32;

impl Shape {
    /// The shape's value at p (world coordinates).
    pub fn sd(&self, p: V3) -> f64 {
        let q = self.map.apply(p);
        let v = match &self.kind {
            Kind::Sphere { r } => Solid::Sphere { r: *r }.sd(q),
            Kind::Cuboid { half } => Solid::Cuboid { half: *half }.sd(q),
            Kind::Frustum { h, r1, r2 } => Solid::Frustum { h: *h, r1: *r1, r2: *r2 }.sd(q),
            Kind::Polyhedron(m) => m.sd(q),
            Kind::Slab { h } => (q.z - h / 2.0).abs() - h / 2.0,
            Kind::Wedge { lo, hi, reflex } => wedge_side(*lo, *hi, *reflex, q.x, q.y),
            Kind::Spring(sp) => sp.sd_local(q),
            Kind::Helix(h) => h.sd_local(q),
            Kind::Hull(c) => c.sd(q),
            Kind::RoundCone { h, r1, r2 } => round_cone(q, *r1, *r2, *h),
            Kind::Plane { lift, map2, div2, shape } => match lift {
                Lift::Xy => shape.sd(map2.apply(V2::new(q.x, q.y))) / div2,
                Lift::Rz => shape.sd(map2.apply(V2::new(q.x.hypot(q.y), q.z))) / div2,
                Lift::Twist(m) => {
                    let (u, s) = m.pull(q);
                    if s > 0.0 {
                        shape.sd(map2.apply(u)) / div2 * s / m.lip
                    } else {
                        0.0
                    }
                }
            },
        };
        v / self.div
    }
}

impl Shape {
    /// The shape's value at p for a reader that needs it only to `tol` and within `band` of
    /// zero (`Convex::sd_within`): the same as `sd` except for hulls, which stop searching
    /// once that is settled.
    pub fn sd_within(&self, p: V3, tol: f64, band: f64) -> f64 {
        let q = self.map.apply(p);
        let d = self.div;
        match &self.kind {
            Kind::Hull(c) => c.sd_within(q, tol * d, band * d) / d,
            Kind::Plane { lift: lift @ (Lift::Xy | Lift::Rz), map2, div2, shape } => match &**shape {
                Shape2::Hull(h) => {
                    let l = if *lift == Lift::Xy { V2::new(q.x, q.y) } else { V2::new(q.x.hypot(q.y), q.z) };
                    let u = map2.apply(l);
                    let k = d * div2;
                    h.convex.sd_within(V3::new(u.x, u.y, 0.0), tol * k, band * k) / k
                }
                _ => self.sd(p),
            },
            _ => self.sd(p),
        }
    }

    /// The shape's value at p as `sd_within` reads it, and how far it may be from the exact
    /// value: 0 for every shape but a hull, `tol` for a hull's value within `band`, and
    /// infinite for one beyond it (then only its side is known: the value is a bound on that
    /// side).
    pub fn read_within(&self, p: V3, tol: f64, band: f64) -> (f64, f64) {
        let hull = match &self.kind {
            Kind::Hull(_) => true,
            Kind::Plane { shape, .. } => matches!(**shape, Shape2::Hull(_)),
            _ => false,
        };
        if !hull {
            return (self.sd(p), 0.0);
        }
        let v = self.sd_within(p, tol, band);
        (v, if v.abs() > band { f64::INFINITY } else { tol })
    }

    /// Whether two shapes read the same everywhere: the same kind, numbers, map and
    /// divisor (tables compared entry by entry).
    pub fn same(&self, o: &Shape) -> bool {
        if self.map != o.map || self.div != o.div || self.bounding != o.bounding {
            return false;
        }
        match (&self.kind, &o.kind) {
            (Kind::Sphere { r: a }, Kind::Sphere { r: b }) => a == b,
            (Kind::Cuboid { half: a }, Kind::Cuboid { half: b }) => a == b,
            (Kind::Frustum { h, r1, r2 }, Kind::Frustum { h: h2, r1: s1, r2: s2 }) => h == h2 && r1 == s1 && r2 == s2,
            (Kind::Polyhedron(a), Kind::Polyhedron(b)) => a.points == b.points && a.tris == b.tris,
            (Kind::Slab { h: a }, Kind::Slab { h: b }) => a == b,
            (Kind::Wedge { lo, hi, reflex }, Kind::Wedge { lo: l2, hi: h2, reflex: r2 }) => lo == l2 && hi == h2 && reflex == r2,
            (Kind::Spring(a), Kind::Spring(b)) => a == b,
            (Kind::Helix(a), Kind::Helix(b)) => a.map == b.map && a.frame == b.frame && same2(&a.field, &b.field),
            (Kind::Hull(a), Kind::Hull(b)) => a.same(b),
            (Kind::RoundCone { h, r1, r2 }, Kind::RoundCone { h: h2, r1: s1, r2: s2 }) => h == h2 && r1 == s1 && r2 == s2,
            (Kind::Plane { lift, map2, div2, shape }, Kind::Plane { lift: l2, map2: m2, div2: d2, shape: s2 }) => lift == l2 && map2 == m2 && div2 == d2 && same2(shape, s2),
            _ => false,
        }
    }

    /// A box in world coordinates holding where the shape reads at or below zero, or None
    /// where that is unbounded (a slab, a 2D shape lifted into 3D: bounded only by the
    /// extrusion or revolution they are part of).
    pub fn bounds(&self) -> Option<Aabb> {
        let local = match &self.kind {
            Kind::Sphere { r } => Aabb::new(V3::new(-r, -r, -r), V3::new(*r, *r, *r)),
            Kind::Cuboid { half } => Aabb::new(-*half, *half),
            Kind::Frustum { h, r1, r2 } => {
                let r = r1.max(*r2);
                Aabb::new(V3::new(-r, -r, 0.0), V3::new(r, r, *h))
            }
            Kind::Polyhedron(m) => m.bounds,
            Kind::Spring(sp) => sp.local_bounds(),
            Kind::Helix(h) => h.local_bounds(),
            Kind::Hull(c) => c.bounds,
            Kind::RoundCone { h, r1, r2 } => {
                let r = r1.max(*r2);
                Aabb::new(V3::new(-r, -r, -r1), V3::new(r, r, h + r2))
            }
            Kind::Slab { .. } | Kind::Wedge { .. } | Kind::Plane { .. } => return None,
        };
        Some(self.map.inverse()?.bounds(local))
    }
}

fn same2(a: &Shape2, b: &Shape2) -> bool {
    match (a, b) {
        (Shape2::Circle { r: x }, Shape2::Circle { r: y }) => x == y,
        (Shape2::Rect { half: x }, Shape2::Rect { half: y }) => x.x == y.x && x.y == y.y,
        (Shape2::Polygon(x), Shape2::Polygon(y)) => x.points.len() == y.points.len() && x.points.iter().zip(&y.points).all(|(p, q)| p.x == q.x && p.y == q.y) && x.paths == y.paths,
        (Shape2::Edges(x), Shape2::Edges(y)) => x.edges.len() == y.edges.len() && x.edges.iter().zip(&y.edges).all(|(p, q)| (0..2).all(|i| p[i].x == q[i].x && p[i].y == q[i].y)),
        // The joints follow from the pieces; the fill rule does not.
        (Shape2::Outline(x), Shape2::Outline(y)) => x.pieces == y.pieces && x.fill == y.fill,
        (Shape2::Hull(x), Shape2::Hull(y)) => x.convex.same(&y.convex),
        // Whole trees: a helical sweep's profile.
        (Shape2::Empty, Shape2::Empty) => true,
        (Shape2::Transform(x), Shape2::Transform(y)) => x.to_child == y.to_child && x.norm == y.norm && same2(&x.child, &y.child),
        (Shape2::Union(x), Shape2::Union(y)) => x.kids.len() == y.kids.len() && x.kids.iter().zip(&y.kids).all(|(a, b)| same2(a, b)) && x.boxes == y.boxes,
        (Shape2::Intersection(x), Shape2::Intersection(y)) => x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same2(a, b)),
        (Shape2::Difference(x), Shape2::Difference(y)) => same2(&x.0, &y.0) && same2(&x.1, &y.1),
        _ => false,
    }
}

/// What a reload changed (`Tape::changes`).
#[derive(Clone, Debug)]
pub enum Changes {
    /// Nothing.
    None,
    /// The same instructions with some shapes swapped for others: stored values (clamped
    /// at c) can change only within c of these boxes, the old shapes' and the new ones'.
    Boxes(Vec<Aabb>),
    /// Anything else: assume every value changed.
    All,
}

impl Tape {
    /// What changed from `old` to this tape. With the same instructions (the same
    /// operations on the same operands, shapes aside), each shape that differs is a leaf
    /// swapped for another; min, max, negation and extrusion are monotone, so where both
    /// leaves read at or above c (or both at or below -c) the model's value stays beyond the
    /// window on the same side and its stored value is the same. Both read below c only
    /// within c of their boxes (or inside them). A shape with no box of its own (a slab or
    /// a 2D shape) makes it `All`.
    pub fn changes(&self, old: &Tape) -> Changes {
        let same_ops = self.ops.len() == old.ops.len()
            && self.shapes.len() == old.shapes.len()
            && self.ops.iter().zip(&old.ops).all(|(a, b)| match (a, b) {
                (Op::Shape(x), Op::Shape(y)) => x == y,
                (Op::Const(x), Op::Const(y)) => x.to_bits() == y.to_bits(),
                _ => a == b,
            });
        if !same_ops {
            return Changes::All;
        }
        let mut boxes = Vec::new();
        for (a, b) in self.shapes.iter().zip(&old.shapes) {
            if a.same(b) {
                continue;
            }
            match (a.bounds(), b.bounds()) {
                (Some(x), Some(y)) => {
                    boxes.push(x);
                    boxes.push(y);
                }
                _ => return Changes::All,
            }
        }
        if boxes.is_empty() {
            Changes::None
        } else {
            Changes::Boxes(boxes)
        }
    }

    /// The model's tape.
    pub fn new(s: &Solid) -> Tape {
        let mut t = Tape::default();
        let root = t.solid(s, Affine::IDENTITY, 1.0);
        if t.ops.is_empty() || root as usize != t.ops.len() - 1 {
            // The root is an earlier instruction (or none was written): end on it.
            let r = t.ops.get(root as usize).copied().unwrap_or(Op::Const(f64::INFINITY));
            t.ops.push(r);
        }
        t.add_aspects();
        t
    }

    /// Each hull's aspects (`Aspects`), as shapes after the model's own.
    fn add_aspects(&mut self) {
        for k in 0..self.shapes.len() {
            let Shape { map, div, kind: Kind::Hull(c), .. } = &self.shapes[k] else { continue };
            let (map, div, c) = (*map, *div, c.clone());
            if c.planar || !map.is_similarity() {
                continue;
            }
            let s = map.norm();
            if (div - s).abs() > 1e-12 * s {
                continue;
            }
            let push = |t: &mut Tape, map: Affine, div: f64, kind: Kind| {
                t.shapes.push(Shape { map, div, kind, bounding: false });
                t.aspect_of.resize(t.shapes.len(), u32::MAX);
                t.aspect_of[t.shapes.len() - 1] = k as u32;
                (t.shapes.len() - 1) as u32
            };
            // A piece's own field: its scale times its kind's at its map's inverse, read
            // through the hull's map.
            let mut parts = Vec::with_capacity(c.parts.len());
            for part in &c.parts {
                let kind = match &part.kind {
                    PartKind::Sphere { r } => Some(Kind::Sphere { r: *r }),
                    PartKind::Cuboid { half } => Some(Kind::Cuboid { half: *half }),
                    PartKind::Frustum { h, r1, r2 } => Some(Kind::Frustum { h: *h, r1: *r1, r2: *r2 }),
                    _ => None,
                };
                parts.push(match (kind, part.map.is_similarity(), part.map.inverse()) {
                    (Some(kind), true, Some(inv)) => Some(push(self, map.then(&inv), div / part.map.norm(), kind)),
                    _ => None,
                });
            }
            // The round cone of two spheres, in a frame from the first center along the axis
            // to the second.
            let balls: Vec<(usize, V3, f64)> = c
                .parts
                .iter()
                .enumerate()
                .filter_map(|(j, part)| match part.kind {
                    PartKind::Sphere { r } if part.map.is_similarity() => Some((j, part.map.t, r * part.map.norm())),
                    _ => None,
                })
                .collect();
            let mut pairs = Vec::new();
            if balls.len() <= PAIRED {
                for (x, &(i, a, ra)) in balls.iter().enumerate() {
                    for &(j, b, rb) in &balls[x + 1..] {
                        let h = (b - a).len();
                        // Neither ball may hold the other.
                        if h <= (ra - rb).abs() {
                            continue;
                        }
                        let z = (b - a) * (1.0 / h);
                        let e = if z.x.abs() < 0.9 { V3::new(1.0, 0.0, 0.0) } else { V3::new(0.0, 1.0, 0.0) };
                        let x = (e - z * z.dot(e)).unit();
                        let y = z.cross(x);
                        let frame = Affine { m: [[x.x, x.y, x.z], [y.x, y.y, y.z], [z.x, z.y, z.z]], t: V3::new(-x.dot(a), -y.dot(a), -z.dot(a)) };
                        let k = push(self, map.then(&frame), div, Kind::RoundCone { h, r1: ra, r2: rb });
                        pairs.push((i as u32, j as u32, k));
                    }
                }
            }
            self.aspects.insert(k as u32, Aspects { parts, pairs, scale: s });
        }
        self.aspect_of.resize(self.shapes.len(), u32::MAX);
    }

    /// `ops` (a tape made for the region of this center and radius) with each hull shape
    /// that is proven to read as one of its aspects all through the region, to `tol`,
    /// replaced by it; None where none is. The proofs are `isc_field::hull`'s
    /// (`Convex::holds_half`, `Convex::holds_parts`), in the hull's frame, and the direction
    /// its field peaks along at the center (`Convex::lead`) names the candidates. Where the
    /// support points near that direction spread wider than the region, the boundary may be
    /// flat there, and the supporting half-space along it comes first: its normal and offset
    /// rounded to single precision (`Op::Half`), the proof taken for the rounded normal and
    /// the offset's rounding taken from its tolerance. Then the piece reaching farthest along
    /// it, then the round cone of that piece and the next.
    pub fn hull_aspects(&self, ops: &[Op], center: V3, radius: f64, tol: f64) -> Option<Vec<Op>> {
        let mut out: Option<Vec<Op>> = None;
        for (i, op) in ops.iter().enumerate() {
            let Op::Shape(k) = *op else { continue };
            let Some(a) = self.aspects.get(&k) else { continue };
            let sh = &self.shapes[k as usize];
            let Kind::Hull(c) = &sh.kind else { continue };
            if let Some(new) = aspect(k, sh, c, a, center, radius, tol) {
                out.get_or_insert_with(|| ops.to_vec())[i] = new;
            }
        }
        out
    }

    /// The value at p, every instruction read. `regs` is scratch, reused across calls.
    pub fn eval_with(&self, p: V3, regs: &mut Vec<f64>) -> f64 {
        self.eval_ops(&self.ops, p, regs)
    }

    pub fn eval(&self, p: V3) -> f64 {
        self.eval_with(p, &mut Vec::with_capacity(self.ops.len()))
    }

    fn push(&mut self, op: Op) -> u32 {
        self.ops.push(op);
        (self.ops.len() - 1) as u32
    }

    fn shape(&mut self, map: Affine, div: f64, kind: Kind) -> u32 {
        self.shapes.push(Shape { map, div, kind, bounding: false });
        let k = (self.shapes.len() - 1) as u32;
        self.push(Op::Shape(k))
    }

    fn infinity(&mut self, positive: bool) -> u32 {
        self.push(Op::Const(if positive { f64::INFINITY } else { f64::NEG_INFINITY }))
    }

    /// The solid read through `map`, divided by `div`.
    fn solid(&mut self, s: &Solid, map: Affine, div: f64) -> u32 {
        match s {
            Solid::Empty => self.infinity(true),
            Solid::Sphere { r } => self.shape(map, div, Kind::Sphere { r: *r }),
            Solid::Cuboid { half } => self.shape(map, div, Kind::Cuboid { half: *half }),
            Solid::Frustum { h, r1, r2 } => self.shape(map, div, Kind::Frustum { h: *h, r1: *r1, r2: *r2 }),
            Solid::Polyhedron(m) => self.shape(map, div, Kind::Polyhedron(Arc::new((**m).clone()))),
            Solid::Extrude { shape, h } => {
                let d = self.plane(shape, Lift::Xy, map, div, IDENTITY2, 1.0);
                let w = self.shape(map, div, Kind::Slab { h: *h });
                self.push(Op::Extrude(d, w))
            }
            Solid::Revolve(r) => self.plane(&r.field, Lift::Rz, map, div, IDENTITY2, 1.0),
            Solid::Twist(t) => {
                // extrude(G / L, max(slab, C's frustum)) (isc_field::sweep): the shapes,
                // lifted through the pulled-back point, give G / L.
                let m = t.map;
                let g = self.plane(&t.shape, Lift::Twist(m), map, div, IDENTITY2, 1.0);
                let w = self.shape(map, div, Kind::Slab { h: m.h });
                let c = self.shape(map, div, Kind::Frustum { h: m.h, r1: m.r0, r2: m.r1 });
                let wc = self.push(Op::Max(w, c));
                self.push(Op::Extrude(g, wc))
            }
            Solid::Sector(s) => {
                // The wedge picks max(d, -c_lo, -c_hi) or min(c_lo, c_hi) (isc_field::sweep).
                // A cap's plane coordinates (x_e, z, y_e) come from a rotation, so its shape is
                // an extrude's plane shape and |y_e| a slab of no height.
                let d = self.plane(&s.shape, Lift::Rz, map, div, IDENTITY2, 1.0);
                let mut cap = |u: V2| {
                    let turn = Affine { m: [[u.x, u.y, 0.0], [0.0, 0.0, 1.0], [-u.y, u.x, 0.0]], t: V3::ZERO };
                    let m2 = map.then(&turn);
                    let dd = self.plane(&s.shape, Lift::Xy, m2, div, IDENTITY2, 1.0);
                    let y = self.shape(m2, div, Kind::Slab { h: 0.0 });
                    self.push(Op::Extrude(dd, y))
                };
                let (c0, c1) = (cap(s.lo), cap(s.hi));
                let (n0, n1) = (self.push(Op::Neg(c0)), self.push(Op::Neg(c1)));
                let a = self.push(Op::Max(d, n0));
                let a = self.push(Op::Max(a, n1));
                let b = self.push(Op::Min(c0, c1));
                let w = self.shape(map, div, Kind::Wedge { lo: s.lo, hi: s.hi, reflex: s.reflex });
                self.push(Op::Sector(a, b, w))
            }
            // One shape each, read in the node's frame (an orthogonal map: no divisor).
            Solid::Spring(sp) => self.shape(map.then(&sp.frame), div, Kind::Spring(Arc::new((**sp).clone()))),
            Solid::Helix(h) => self.shape(map.then(&h.frame), div, Kind::Helix(Arc::new((**h).clone()))),
            Solid::Hull(h) => self.shape(map, div, Kind::Hull(Arc::new(h.convex.clone()))),
            Solid::Transform(t) => self.solid(&t.child, map.then(&t.to_child), div * t.norm),
            Solid::Union(u) => self.union3(u, map, div),
            Solid::Intersection(kids) => {
                let vs: Vec<u32> = kids.iter().map(|k| self.solid(k, map, div)).collect();
                self.fold(&vs, false)
            }
            Solid::Difference(d) => {
                let a = self.solid(&d.0, map, div);
                let b = self.solid(&d.1, map, div);
                let nb = self.push(Op::Neg(b));
                self.push(Op::Max(a, nb))
            }
        }
    }

    /// min (or max) over the values, in a balanced tree; the empty min is +inf and the empty
    /// max -inf, as `Solid::sd` folds them.
    fn fold(&mut self, vs: &[u32], min: bool) -> u32 {
        match vs.len() {
            0 => self.infinity(min),
            1 => vs[0],
            n => {
                let a = self.fold(&vs[..n / 2], min);
                let b = self.fold(&vs[n / 2..], min);
                self.push(if min { Op::Min(a, b) } else { Op::Max(a, b) })
            }
        }
    }

    /// A union's operand k: max(operand, distance to its box).
    fn term3(&mut self, u: &Union<Solid, Aabb>, k: usize, map: Affine, div: f64) -> Option<u32> {
        if matches!(u.kids[k], Solid::Empty) {
            return None;
        }
        let v = self.solid(&u.kids[k], map, div);
        let b = u.boxes[k];
        if b.is_empty() {
            return None;
        }
        if ![b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z].iter().all(|x| x.is_finite()) {
            return Some(v);
        }
        let c = b.center();
        let to_box = Affine { m: Affine::IDENTITY.m, t: -c };
        let bx = self.shape(map.then(&to_box), div, Kind::Cuboid { half: (b.max - b.min) * 0.5 });
        self.shapes.last_mut().expect("just pushed").bounding = true;
        Some(self.push(Op::Max(v, bx)))
    }

    fn union3(&mut self, u: &Union<Solid, Aabb>, map: Affine, div: f64) -> u32 {
        if u.tree.is_empty() {
            let vs: Vec<u32> = (0..u.kids.len()).filter_map(|k| self.term3(u, k, map, div)).collect();
            return self.fold(&vs, true);
        }
        self.tree3(u, 0, map, div)
    }

    fn tree3(&mut self, u: &Union<Solid, Aabb>, i: usize, map: Affine, div: f64) -> u32 {
        let n = u.tree[i];
        if n.count > 0 {
            let vs: Vec<u32> = u.order[n.start as usize..(n.start + n.count) as usize].iter().filter_map(|&k| self.term3(u, k as usize, map, div)).collect();
            return self.fold(&vs, true);
        }
        let a = self.tree3(u, i + 1, map, div);
        let b = self.tree3(u, n.right as usize, map, div);
        self.push(Op::Min(a, b))
    }

    /// A 2D shape lifted by `lift` from the 3D frame (`map`, `div`) and read through `map2`,
    /// divided by `div2`.
    fn plane(&mut self, s: &Shape2, lift: Lift, map: Affine, div: f64, map2: Affine2, div2: f64) -> u32 {
        let leaf = |t: &mut Tape, shape: Shape2| t.shape(map, div, Kind::Plane { lift, map2, div2, shape: Arc::new(shape) });
        match s {
            Shape2::Empty => self.infinity(true),
            Shape2::Circle { .. } | Shape2::Rect { .. } | Shape2::Polygon(_) | Shape2::Edges(_) | Shape2::Outline(_) | Shape2::Hull(_) => leaf(self, s.clone()),
            Shape2::Transform(t) => self.plane(&t.child, lift, map, div, then2(&map2, &t.to_child), div2 * t.norm),
            Shape2::Union(u) => {
                let mut vs = Vec::new();
                for (k, b) in u.kids.iter().zip(&u.boxes) {
                    if matches!(k, Shape2::Empty) || b.is_empty() {
                        continue;
                    }
                    let v = self.plane(k, lift, map, div, map2, div2);
                    if ![b.min.x, b.min.y, b.max.x, b.max.y].iter().all(|x| x.is_finite()) {
                        vs.push(v);
                        continue;
                    }
                    let c = V2::new((b.min.x + b.max.x) * 0.5, (b.min.y + b.max.y) * 0.5);
                    let to_box = Affine2 { m: IDENTITY2.m, t: V2::new(-c.x, -c.y) };
                    let half = V2::new((b.max.x - b.min.x) * 0.5, (b.max.y - b.min.y) * 0.5);
                    let bx = self.shape(map, div, Kind::Plane { lift, map2: then2(&map2, &to_box), div2, shape: Arc::new(Shape2::Rect { half }) });
                    self.shapes.last_mut().expect("just pushed").bounding = true;
                    vs.push(self.push(Op::Max(v, bx)));
                }
                self.fold(&vs, true)
            }
            Shape2::Intersection(kids) => {
                let vs: Vec<u32> = kids.iter().map(|k| self.plane(k, lift, map, div, map2, div2)).collect();
                self.fold(&vs, false)
            }
            Shape2::Difference(d) => {
                let a = self.plane(&d.0, lift, map, div, map2, div2);
                let b = self.plane(&d.1, lift, map, div, map2, div2);
                let nb = self.push(Op::Neg(b));
                self.push(Op::Max(a, nb))
            }
        }
    }
}

const IDENTITY2: Affine2 = Affine2 { m: [[1.0, 0.0], [0.0, 1.0]], t: V2::new(0.0, 0.0) };

/// What hull shape `sh` reads as over the region, if one of its aspects is proven
/// (`Tape::hull_aspects`).
fn aspect(k: u32, sh: &Shape, c: &Convex, a: &Aspects, center: V3, radius: f64, tol: f64) -> Option<Op> {
    let s = a.scale;
    let (m, rho, tol_h) = (sh.map.apply(center), radius * s, tol * s);
    let n = c.lead(m, 1e-3 * tol_h);
    let x = &sh.map.m;
    let lin = |v: V3| V3::new(x[0][0] * v.x + x[0][1] * v.y + x[0][2] * v.z, x[1][0] * v.x + x[1][1] * v.y + x[1][2] * v.z, x[2][0] * v.x + x[2][1] * v.y + x[2][2] * v.z);
    let lin_t = |v: V3| V3::new(x[0][0] * v.x + x[1][0] * v.y + x[2][0] * v.z, x[0][1] * v.x + x[1][1] * v.y + x[2][1] * v.z, x[0][2] * v.x + x[1][2] * v.y + x[2][2] * v.z);
    if c.spread(n, 1e-6) > rho {
        // In world coordinates the hull's half-space field (n . (M p + t) - h(n)) / s is
        // (M^T n / s) . p - (h(n) - n . t) / s.
        let e = oct_encode(lin_t(n) * (1.0 / s));
        let e = [e[0] as f32, e[1] as f32];
        let nw = oct_decode(e[0] as f64, e[1] as f64);
        let nh = lin(nw).unit();
        let d = (c.reach(nh) - nh.dot(sh.map.t)) / s;
        let d32 = d as f32;
        // The offset's rounding, and the hair between nw and M^T nh / s.
        let err = (d32 as f64 - d).abs() + 1e-14 * (d.abs() + center.abs().max_comp() + radius);
        if err < 0.5 * tol && c.holds_half(nh, m, rho, tol_h - err * s) {
            return Some(Op::Half(k, [e[0], e[1], d32]));
        }
    }
    let ranked = c.ranked(n);
    let j1 = ranked[0].0;
    if let Some(k) = a.parts[j1] {
        if c.holds_parts(&[j1], m, rho, n, tol_h) {
            return Some(Op::Shape(k));
        }
    }
    let j2 = ranked.get(1)?.0;
    let (lo, hi) = (j1.min(j2) as u32, j1.max(j2) as u32);
    let &(_, _, k) = a.pairs.iter().find(|&&(x, y, _)| (x, y) == (lo, hi))?;
    c.holds_parts(&[j1, j2], m, rho, n, tol_h).then_some(Op::Shape(k))
}

/// `o` after `a`: o.m (a.m x + a.t) + o.t.
fn then2(a: &Affine2, o: &Affine2) -> Affine2 {
    let mut m = [[0.0; 2]; 2];
    for (r, row) in m.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = (0..2).map(|k| o.m[r][k] * a.m[k][c]).sum();
        }
    }
    let lin = Affine2 { m: o.m, t: V2::new(0.0, 0.0) };
    let t = lin.apply(a.t);
    Affine2 { m, t: V2::new(t.x + o.t.x, t.y + o.t.y) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    /// Points through the model's box grown by a tenth, and points along lines through it
    /// stepped finely enough to land near the surface, the same for every run.
    fn points(s: &Solid, n: usize) -> Vec<V3> {
        let bb = s.bounds().grow(s.bounds().size().len() * 0.1);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut at = || bb.min + V3::new(next() * bb.size().x, next() * bb.size().y, next() * bb.size().z);
        let mut out: Vec<V3> = (0..n).map(|_| at()).collect();
        for _ in 0..n / 1000 {
            let (a, b) = (at(), at());
            out.extend((0..1000).map(|i| a + (b - a) * (i as f64 / 1000.0)));
        }
        out
    }

    /// The tape gives the tree's value: to rounding, and the same sign wherever the value is
    /// farther from zero than that.
    fn agrees(src: &str, n: usize) {
        let s = isc_field::read(src, &isc_field::Options::default()).unwrap().solid;
        agrees_with(&s, src, n);
    }

    fn agrees_with(s: &Solid, src: &str, n: usize) {
        let t = Tape::new(s);
        let bb = s.bounds();
        let scale = bb.size().len().max(bb.min.abs().max(bb.max.abs()).len());
        let tol = scale * 1e-12;
        let pts = points(s, n);
        let worst = pts
            .par_iter()
            .map(|&p| {
                let (a, b) = (s.sd(p), t.eval(p));
                if a.is_infinite() || b.is_infinite() {
                    assert_eq!(a, b, "at {p:?}");
                    return 0.0;
                }
                if a.abs() > tol {
                    assert_eq!(a < 0.0, b < 0.0, "the sign at {p:?}: tree {a}, tape {b}");
                }
                (a - b).abs()
            })
            .reduce(|| 0.0, f64::max);
        assert!(worst <= tol, "the tape is {worst} off the tree (tolerance {tol}) on {src}");
    }

    #[test]
    fn every_node_kind() {
        agrees(
            "difference() {
                cube(size = [10, 8, 6], center = false);
                multmatrix([[0.6, -0.8, 0, 5], [0.8, 0.6, 0, 4], [0, 0, 1, -1], [0, 0, 0, 1]]) {
                    cylinder($fn = 6, h = 8, r1 = 2, r2 = 2, center = false);
                    cylinder(h = 8, r1 = 2, r2 = 1, center = false);
                    sphere($fn = 5, r = 1.5);
                    sphere(r = 1);
                    cube(size = 1);
                }
                intersection() { sphere(r = 3); cube(size = 4, center = true); }
                multmatrix([[2, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0.5, 0], [0, 0, 0, 1]]) sphere(r = 1);
                rotate_extrude() { polygon(points = [[0, 0], [3, 0], [0, 4]]); }
                linear_extrude(height = 2) { difference() { circle(r = 3); square(size = [1, 1]); union() { circle(r = 0.2); multmatrix([[1, 0, 0, 2], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) square(0.1); } } }
                polyhedron(points = [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]], faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]);
            }",
            200_000,
        );
    }

    #[test]
    fn outlines() {
        agrees_with(&isc_field::outline::specimen_solid(), "the outline specimen", 100_000);
        // Two copies of one outline are the same shape: an edit that moves neither changes nothing.
        let (a, b) = (Tape::new(&isc_field::outline::specimen_solid()), Tape::new(&isc_field::outline::specimen_solid()));
        assert!(matches!(b.changes(&a), Changes::None));
        // The same pieces under the other fill rule are another shape.
        let eo = isc_field::outline::specimen()[4].clone();
        let mut nz = eo.clone();
        nz.fill = isc_field::solid::Fill::NonZero;
        let flat = |o: isc_field::solid::Outline| Solid::Extrude { shape: Box::new(Shape2::Outline(Box::new(o))), h: 1.0 };
        let (a, b) = (Tape::new(&flat(eo)), Tape::new(&flat(nz)));
        assert!(!matches!(b.changes(&a), Changes::None));
    }

    #[test]
    fn fixtures() {
        for f in ["bracket.csg", "holes-1000.csg"] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures").join(f);
            let src = std::fs::read_to_string(&path).unwrap();
            agrees(&src, 100_000);
        }
    }

    #[test]
    fn helices() {
        agrees_with(&isc_field::helix::specimen_solid(), "the helix specimen", 100_000);
        agrees(
            "difference() {
                cylinder(h = 6, r = 4);
                multmatrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]]) spring(r = 3, wire_r = 0.5, pitch = 1.5, turns = 2.5, start = 30);
                spring(r = 1.5, wire_r = 0.3, pitch = -1, turns = 6, center = true);
            }",
            100_000,
        );
        // Two copies of one spring are the same shape.
        let (a, b) = (Tape::new(&isc_field::helix::specimen_solid()), Tape::new(&isc_field::helix::specimen_solid()));
        assert!(matches!(b.changes(&a), Changes::None));
    }

    #[test]
    fn sweeps() {
        agrees_with(&isc_field::sweep::specimen_solid(), "the sweep specimen", 200_000);
        // Cut from a box, and cutting one, so they meet min, max and negation.
        agrees(
            "difference() {
                cube(size = [12, 12, 6], center = true);
                linear_extrude(height = 8, center = true, twist = 270, scale = 0.5) square(size = [6, 2], center = true);
                multmatrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]]) rotate_extrude(angle = 225, start = 45) multmatrix([[1, 0, 0, 4], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) circle(r = 1.5);
            }",
            200_000,
        );
    }
}

#[cfg(test)]
mod aspect_tests {
    use super::*;
    use crate::special::Special;
    use rayon::prelude::*;

    /// Regions of a brick's size near hulls' surfaces (as the viewer's descent makes them):
    /// where a hull is read as one of its aspects (`Tape::hull_aspects`), the region's tape
    /// gives the full tape's value clamped to the window, to the tolerance, all through the
    /// region; each kind of aspect is used; and the half-spaces read as the GPU reads them.
    /// A Minkowski sum is read the same way (its faces as half-spaces).
    #[test]
    fn hull_aspects_hold() {
        let at = |x: f64, y: f64, z: f64| format!("multmatrix([[1, 0, 0, {x}], [0, 1, 0, {y}], [0, 0, 1, {z}], [0, 0, 0, 1]])");
        let mut boxed = String::new();
        for k in 0..8 {
            let s = |b: usize, v: f64| if k & b == 0 { -v } else { v };
            boxed += &format!("{} sphere(r = 3);", at(s(1, 12.0), s(2, 8.0), s(4, 4.0)));
        }
        let mut plate = String::new();
        for k in 0..4 {
            let s = |b: usize, v: f64| if k & b == 0 { -v } else { v };
            plate += &format!("{} cylinder(h = 4, r1 = 4, r2 = 4, center = false);", at(s(1, 10.0), s(2, 6.0), 0.0));
        }
        // The box turned and scaled by 1.5 about a point (a similarity), the rest moved apart.
        let src = format!(
            "union() {{
                multmatrix([[1.2, -0.9, 0, 3], [0.9, 1.2, 0, 1], [0, 0, 1.5, -2], [0, 0, 0, 1]]) hull() {{ {boxed} }}
                {} hull() {{ {plate} }}
                {} hull() {{ cube(size = 8, center = true); {} sphere(r = 3); }}
                {} hull() {{ {} sphere(r = 3); {} sphere(r = 1.5); }}
                {} minkowski() {{ cube(size = [20, 12, 6], center = true); sphere(r = 2); }}
            }}",
            at(60.0, 0.0, 0.0),
            at(0.0, 50.0, 0.0),
            at(9.0, 2.0, 1.0),
            at(60.0, 50.0, 0.0),
            at(-6.0, 0.0, 0.0),
            at(6.0, 1.0, 0.0),
            at(0.0, -50.0, 0.0),
        );
        let s = isc_field::read(&src, &isc_field::Options::default()).unwrap().solid;
        let t = Tape::new(&s);
        assert_eq!(t.aspects.len(), 5);
        let bb = s.bounds();
        let results: Vec<([usize; 4], f64)> = (0..96u64)
            .into_par_iter()
            .map(|seed| {
                let mut state = (0x9e37_79b9_7f4a_7c15u64 ^ seed.wrapping_mul(0x2545_f491_4f6c_dd1d)) | 1;
                let mut next = || {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 11) as f64 / (1u64 << 53) as f64
                };
                let mut sc = crate::special::Scratch::default();
                let mut regs = Vec::new();
                let (mut counts, mut worst) = ([0usize; 4], 0.0f64);
                let mut tried = 0;
                while tried < 12 {
                    // A brick of 8 cells of side h, grown by the clamp, as the cache makes it.
                    let h = 0.02 + 0.1 * next();
                    let clamp = h * 3f64.sqrt();
                    let c = bb.min + V3::new(next() * bb.size().x, next() * bb.size().y, next() * bb.size().z);
                    if s.sd(c).abs() > 4.0 * h {
                        continue;
                    }
                    tried += 1;
                    let half = 4.0 * h + clamp;
                    let r = half * 3f64.sqrt();
                    let Special::Ops(o) = t.specialize(&t.ops, c, r, clamp, &mut sc) else { continue };
                    let tol = clamp / (256.0 * 3f64.sqrt());
                    let Some(a) = t.hull_aspects(&o, c, r, tol) else {
                        counts[3] += 1;
                        continue;
                    };
                    for op in &a {
                        match *op {
                            Op::Half(..) => counts[0] += 1,
                            Op::Shape(k) if matches!(t.shapes[k as usize].kind, Kind::RoundCone { .. }) => counts[2] += 1,
                            Op::Shape(k) if t.aspects.values().any(|x| x.parts.contains(&Some(k))) => counts[1] += 1,
                            _ => {}
                        }
                    }
                    for _ in 0..60 {
                        let q = c + V3::new((2.0 * next() - 1.0) * half, (2.0 * next() - 1.0) * half, (2.0 * next() - 1.0) * half);
                        // The reference read to a thousandth of the tolerance where it is within the
                        // window, and beyond it on the same side elsewhere (exact reads of far
                        // hulls can peak on a kink, where rounding makes them slow).
                        let full = t.eval_ops_within(&t.ops, q, &mut regs, 1e-3 * tol, clamp).clamp(-clamp, clamp);
                        let got = t.eval_ops_within(&a, q, &mut regs, 1e-3 * tol, clamp).clamp(-clamp, clamp);
                        worst = worst.max((full - got).abs() / tol);
                        assert!((full - got).abs() <= 1.002 * tol, "at {q:?} (region {half} about {c:?}): full {full}, with aspects {got} (tol {tol})");
                    }
                }
                (counts, worst)
            })
            .collect();
        let mut counts = [0usize; 4];
        let mut worst = 0.0f64;
        for (c, w) in &results {
            for k in 0..4 {
                counts[k] += c[k];
            }
            worst = worst.max(*w);
        }
        eprintln!("half-spaces {}, pieces {}, round cones {}, regions with none {}; worst {worst:.3} of the tolerance", counts[0], counts[1], counts[2], counts[3]);
        assert!(counts[0] > 0 && counts[1] > 0 && counts[2] > 0, "{counts:?}");
    }

    /// The GPU's octahedral decoding is the CPU's, and directions survive the round trip
    /// through single precision to within its rounding.
    #[test]
    fn octahedral() {
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        for _ in 0..100_000 {
            let n = V3::new(next(), next(), next());
            if n.len() < 0.1 {
                continue;
            }
            let n = n.unit();
            let e = oct_encode(n);
            assert!((oct_decode(e[0], e[1]) - n).len() < 1e-14);
            let back = oct_decode(e[0] as f32 as f64, e[1] as f32 as f64);
            assert!((back - n).len() < 3e-7, "{n:?}");
        }
    }
}
