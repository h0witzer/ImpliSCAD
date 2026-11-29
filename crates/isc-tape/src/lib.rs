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
//! - **2D shapes are plane shapes**: the point is lifted into the plane (x, y for an extrude;
//!   the distance from the axis and z for a revolve) and read through the shape's own 2D
//!   map. An extrude adds a slab shape for its height and an `Extrude` instruction.
//!
//! `Tape::eval` is the double-precision interpreter. It reads every instruction, so it is
//! slower than `Solid::sd`, which skips far operands through the box trees; its job is
//! to be the reference the specialized tapes and the GPU interpreter are tested against.

mod special;

pub use special::{Scratch, Special};

use std::sync::Arc;

use isc_field::geom::{Aabb, Affine, Affine2, V2, V3};
use isc_field::hull::Convex;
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
}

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
        t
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
