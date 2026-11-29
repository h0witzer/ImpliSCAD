//! The field tree and its evaluation.
//!
//! Every node's field is 1-Lipschitz, negative inside, and never larger in magnitude than
//! the distance to the node's boundary (a *bound*). Where a node is marked exact
//! (`exact()`), its field *is* the signed distance. Primitives are exact; a rigid or
//! uniformly scaled transform keeps exactness; booleans of two or more operands,
//! non-uniform transforms, twisted or scaled extrusions and helical sweeps give bounds (a
//! partial revolve is exact with its shape: sweep.rs; a spring is exact outside, and inside
//! where its wire is no thicker than its helix's reach: helix.rs; a hull is exact to a
//! tolerance of its size: hull.rs). The sign is exact wherever the value is not zero.
//! Where it is exactly zero the value cannot tell surface from a face two operands share
//! (a crack between parts placed face to face reads zero with material on both sides; a
//! skin left by a flush cut reads zero with air on both sides), so anything that asks
//! "inside?" asks `Solid::inside`, which decides zeros from the field around the point
//! (zero.rs, inside.rs).
//!
//! Unions of two or more operands read each operand as `max(child, box_sd)` with the
//! operand's own bounding box. That is the same set, still a bound, still 1-Lipschitz, and
//! it lets the CPU skip an operand whose box is farther than the best value so far
//! without changing the result by a single bit. The GPU code evaluates every operand and
//! gets the same value.

use crate::geom::{Aabb, Aabb2, Affine, Affine2, V2, V3};

/// A 3D field node.
#[derive(Clone, Debug)]
pub enum Solid {
    /// The empty set: +infinity everywhere.
    Empty,
    /// A ball about the origin.
    Sphere { r: f64 },
    /// A box centered on the origin with these half sides.
    Cuboid { half: V3 },
    /// A cone frustum about +z from z = 0 (radius r1) to z = h (radius r2).
    Frustum { h: f64, r1: f64, r2: f64 },
    /// A 2D shape in xy, extruded from z = 0 to z = h.
    Extrude { shape: Box<Shape2>, h: f64 },
    /// A 2D shape in the (rho, z) half plane, revolved about z.
    Revolve(Box<Revolve>),
    /// A 2D shape in xy extruded from z = 0 to z = h while it turns and scales
    /// (`linear_extrude` with a twist or a scale; sweep.rs): a bound.
    Twist(Box<Twist>),
    /// A 2D shape in the (rho, z) half plane revolved through less than a full turn
    /// (sweep.rs): exact where the shape's field is.
    Sector(Box<Sector>),
    /// A round wire along a helix (helix.rs): exact outside, and inside where the wire is no
    /// thicker than the helix's reach (`Spring::exact`).
    Spring(Box<Spring>),
    /// A 2D shape in the (rho, z) half plane carried along a helix by a screw motion
    /// (helix.rs): a bound.
    Helix(Box<HelixSweep>),
    /// A closed triangle mesh, exact as given.
    Polyhedron(Box<Polyhedron>),
    /// The convex hull of the child (hull.rs): exact, to `hull::TOL` of its size.
    Hull(Box<Hull<Solid>>),
    /// The child seen through an affine map.
    Transform(Box<Transform<Solid, Affine>>),
    Union(Box<Union<Solid, Aabb>>),
    Intersection(Vec<Solid>),
    /// The first minus the second (a union, or a single solid).
    Difference(Box<(Solid, Solid)>),
}

/// A 2D field node, in the plane.
#[derive(Clone, Debug)]
pub enum Shape2 {
    Empty,
    Circle { r: f64 },
    /// A rectangle centered on the origin with these half sides.
    Rect { half: V2 },
    /// Polygons filled by the even-odd rule, as OpenSCAD's `polygon(points, paths)`.
    Polygon(Box<Polygon>),
    /// Straight edges filled by the even-odd rule: a polygon's boundary as a set of pieces,
    /// used where a revolve drops the pieces on its axis.
    Edges(Box<Edges>),
    /// Closed contours of segments and quadratic and cubic Bezier curves filled by the
    /// nonzero rule: glyph outlines (outline.rs).
    Outline(Box<Outline>),
    /// The convex hull of the child (hull.rs): exact, to `hull::TOL` of its size.
    Hull(Box<Hull<Shape2>>),
    Transform(Box<Transform<Shape2, Affine2>>),
    Union(Box<Union<Shape2, Aabb2>>),
    Intersection(Vec<Shape2>),
    Difference(Box<(Shape2, Shape2)>),
}

#[derive(Clone, Debug)]
pub struct Transform<T, M> {
    /// Parent coordinates to the child's.
    pub to_child: M,
    /// The child's coordinates to the parent's (the matrix as written).
    pub to_parent: M,
    /// The Lipschitz constant of `to_child`; the child's value is divided by it.
    pub norm: f64,
    pub child: T,
}

#[derive(Clone, Debug)]
pub struct Union<T, B> {
    pub kids: Vec<T>,
    pub boxes: Vec<B>,
    /// A box tree over the operands (3D unions of more than `LEAF` operands; empty
    /// otherwise), so a point reads only the operands near it.
    pub tree: Vec<Node>,
    /// Operand numbers in leaf order.
    pub order: Vec<u32>,
}

/// A box tree node: a leaf holds `order[start..start + count]`; an inner node's left
/// child follows it and its right child is `right`.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub bb: Aabb,
    pub start: u32,
    pub count: u32,
    pub right: u32,
}

const LEAF: usize = 4;

impl<T> Union<T, Aabb2> {
    pub fn of2(kids: Vec<T>, boxes: Vec<Aabb2>) -> Self {
        Union { kids, boxes, tree: Vec::new(), order: Vec::new() }
    }
}

impl<T> Union<T, Aabb> {
    pub fn of3(kids: Vec<T>, boxes: Vec<Aabb>) -> Self {
        let mut u = Union { kids, boxes, tree: Vec::new(), order: Vec::new() };
        if u.kids.len() > LEAF {
            let mut order: Vec<u32> = (0..u.kids.len() as u32).collect();
            let n = order.len();
            build(&mut u.tree, &mut order, 0, n, &u.boxes);
            u.order = order;
        }
        u
    }
}

impl<T> Union<T, Aabb> {
    /// The operands whose own boxes hold or touch p (box distance <= 0): the only ones whose
    /// term can be at or below zero there. Found through the box tree, by exact comparisons
    /// (`Aabb::holds`): a box distance rounded a hair above zero once hid an operand whose
    /// surface touched a tree node's face, and the zero rule read nothing there.
    pub fn touching(&self, p: V3) -> Vec<usize> {
        if self.tree.is_empty() {
            return (0..self.kids.len()).filter(|&k| self.boxes[k].holds(p)).collect();
        }
        let mut out = Vec::new();
        let mut stack = vec![0u32];
        while let Some(i) = stack.pop() {
            let n = self.tree[i as usize];
            if !n.bb.holds(p) {
                continue;
            }
            if n.count > 0 {
                for &k in &self.order[n.start as usize..(n.start + n.count) as usize] {
                    if self.boxes[k as usize].holds(p) {
                        out.push(k as usize);
                    }
                }
            } else {
                stack.push(i + 1);
                stack.push(n.right);
            }
        }
        out.sort_unstable();
        out
    }
}

fn build(tree: &mut Vec<Node>, order: &mut [u32], start: usize, end: usize, boxes: &[Aabb]) -> u32 {
    let me = tree.len() as u32;
    let bb = order[start..end].iter().fold(Aabb::EMPTY, |b, &k| b.union(boxes[k as usize]));
    tree.push(Node { bb, start: start as u32, count: (end - start) as u32, right: 0 });
    if end - start <= LEAF {
        return me;
    }
    let cb = order[start..end].iter().fold(Aabb::EMPTY, |b, &k| b.add_point(boxes[k as usize].center()));
    let e = cb.size();
    let axis = if e.x >= e.y && e.x >= e.z { 0 } else if e.y >= e.z { 1 } else { 2 };
    let mid = (start + end) / 2;
    order[start..end].select_nth_unstable_by(mid - start, |&a, &b| boxes[a as usize].center().get(axis).total_cmp(&boxes[b as usize].center().get(axis)));
    tree[me as usize].count = 0;
    build(tree, order, start, mid, boxes);
    let right = build(tree, order, mid, end, boxes);
    tree[me as usize].right = right;
    me
}

#[derive(Clone, Debug)]
pub struct Polygon {
    pub points: Vec<V2>,
    /// Each path is a closed loop of point indices.
    pub paths: Vec<Vec<usize>>,
    pub bounds: Aabb2,
}

#[derive(Clone, Debug)]
pub struct Edges {
    pub edges: Vec<[V2; 2]>,
    pub bounds: Aabb2,
}

/// Closed contours of straight and curved pieces, filled by the nonzero rule (a point is
/// inside where the contours turn around it a nonzero number of times: glyph outlines) or
/// the even-odd rule (an odd number of times: DXF, and OpenSCAD's import). Pieces run in
/// their contour's direction, each starting where the one before it ends, so the contours
/// need no other record. Build one with `Outline::new` or `Outline::with_fill`, which fill
/// in `bounds` and `ends`.
#[derive(Clone, Debug)]
pub struct Outline {
    pub pieces: Vec<Piece>,
    pub bounds: Aabb2,
    pub fill: Fill,
    /// Each piece's ends as its contour joins them: a segment's or a Bezier curve's end
    /// control points; an arc's or an ellipse's computed ends (which its angles give only to
    /// rounding), or the point of the piece it joins where they agree to that rounding
    /// (`outline::joints`).
    pub ends: Vec<[V2; 2]>,
}

/// Which points an outline's contours fill, from the signed crossings of a ray.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Fill {
    /// Where the crossings do not sum to zero.
    #[default]
    NonZero,
    /// Where their count is odd.
    EvenOdd,
}

/// One piece of an outline: a segment, a quadratic or cubic Bezier curve given by its
/// control points (first and last on the curve), a circular arc, or an elliptical arc.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Piece {
    Line([V2; 2]),
    Quad([V2; 3]),
    Cubic([V2; 4]),
    /// c + r (cos a, sin a) for a from a0 to a1 (radians): counterclockwise where a1 > a0,
    /// clockwise where a1 < a0. A sweep of 2 pi (or more) is the full circle, ending where
    /// it starts.
    Arc { c: V2, r: f64, a0: f64, a1: f64 },
    /// c + major cos t + minor sin t for t from t0 to t1, directed as an arc's angles, with
    /// minor the major axis turned +90 degrees and scaled by ratio (0 < ratio <= 1): DXF's
    /// ELLIPSE.
    Ellipse { c: V2, major: V2, ratio: f64, t0: f64, t1: f64 },
}

#[derive(Clone, Debug)]
pub struct Revolve {
    /// The shape as written, for writing back out.
    pub shape: Shape2,
    /// The shape the field reads: the one written, or its boundary with the pieces on the
    /// axis dropped and their mirror images added, which makes a revolved polygon's field
    /// exact on the axis side too.
    pub field: Shape2,
    pub exact: bool,
}

pub use crate::hull::Hull;
pub use crate::mesh3::Polyhedron;
pub use crate::helix::{HelixMap, HelixSweep, Spring};
pub use crate::sweep::{Sector, Twist, TwistMap};

// ---- 2D -------------------------------------------------------------------------------

fn seg_dist2(p: V2, a: V2, b: V2) -> f64 {
    let ab = b - a;
    let l2 = ab.dot(ab);
    let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (p - a - ab * t).len()
}

/// Whether the ray from p toward +x crosses the segment, by the half-open rule (each
/// vertex belongs to the edge above it), so a ray through a vertex counts it once.
fn crosses(p: V2, a: V2, b: V2) -> bool {
    if (a.y > p.y) == (b.y > p.y) {
        return false;
    }
    let x = a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x);
    p.x < x
}

fn edge_field(p: V2, edges: impl Iterator<Item = (V2, V2)>) -> f64 {
    let mut d = f64::INFINITY;
    let mut inside = false;
    for (a, b) in edges {
        d = d.min(seg_dist2(p, a, b));
        if crosses(p, a, b) {
            inside = !inside;
        }
    }
    if inside {
        -d
    } else {
        d
    }
}

impl Polygon {
    pub fn edges(&self) -> impl Iterator<Item = (V2, V2)> + '_ {
        self.paths.iter().flat_map(move |path| (0..path.len()).map(move |i| (self.points[path[i]], self.points[path[(i + 1) % path.len()]])))
    }
}

impl Shape2 {
    pub fn sd(&self, p: V2) -> f64 {
        match self {
            Shape2::Empty => f64::INFINITY,
            Shape2::Circle { r } => p.len() - r,
            Shape2::Rect { half } => {
                let q = V2::new(p.x.abs() - half.x, p.y.abs() - half.y);
                q.max(V2::new(0.0, 0.0)).len() + q.x.max(q.y).min(0.0)
            }
            Shape2::Polygon(poly) => edge_field(p, poly.edges()),
            Shape2::Edges(e) => edge_field(p, e.edges.iter().map(|e| (e[0], e[1]))),
            Shape2::Outline(o) => o.sd(p),
            Shape2::Hull(h) => h.convex.sd2(p),
            Shape2::Transform(t) => t.child.sd(t.to_child.apply(p)) / t.norm,
            Shape2::Union(u) => union2(u, p, f64::INFINITY),
            Shape2::Intersection(kids) => kids.iter().map(|k| k.sd(p)).fold(f64::NEG_INFINITY, f64::max),
            Shape2::Difference(d) => {
                let a = d.0.sd(p);
                a.max(-cap2(&d.1, p, -a))
            }
        }
    }

    pub fn bounds(&self) -> Aabb2 {
        match self {
            Shape2::Empty => Aabb2::EMPTY,
            Shape2::Circle { r } => Aabb2 { min: V2::new(-r, -r), max: V2::new(*r, *r) },
            Shape2::Rect { half } => Aabb2 { min: -*half, max: *half },
            Shape2::Polygon(p) => p.bounds,
            Shape2::Edges(e) => e.bounds,
            Shape2::Outline(o) => o.bounds,
            Shape2::Hull(h) => h.bounds2(),
            Shape2::Transform(t) => t.to_parent.bounds(t.child.bounds()),
            Shape2::Union(u) => u.boxes.iter().fold(Aabb2::EMPTY, |a, &b| a.union(b)),
            Shape2::Intersection(kids) => kids.iter().fold(Aabb2 { min: V2::new(f64::NEG_INFINITY, f64::NEG_INFINITY), max: V2::new(f64::INFINITY, f64::INFINITY) }, |a, k| a.intersect(k.bounds())),
            Shape2::Difference(d) => d.0.bounds(),
        }
    }

    pub fn exact(&self) -> bool {
        match self {
            Shape2::Empty | Shape2::Circle { .. } | Shape2::Rect { .. } | Shape2::Polygon(_) | Shape2::Edges(_) | Shape2::Hull(_) => true,
            // Exact where every piece bounds the fill (`Outline::exact`).
            Shape2::Outline(o) => o.exact(),
            Shape2::Transform(t) => t.to_parent.is_similarity() && t.child.exact(),
            Shape2::Union(_) | Shape2::Intersection(_) | Shape2::Difference(_) => false,
        }
    }

    pub fn nodes(&self) -> usize {
        1 + match self {
            Shape2::Hull(h) => h.child.nodes(),
            Shape2::Transform(t) => t.child.nodes(),
            Shape2::Union(u) => u.kids.iter().map(Shape2::nodes).sum(),
            Shape2::Intersection(k) => k.iter().map(Shape2::nodes).sum(),
            Shape2::Difference(d) => d.0.nodes() + d.1.nodes(),
            _ => 0,
        }
    }
}

/// min(cap, the union's field).
fn union2(u: &Union<Shape2, Aabb2>, p: V2, cap: f64) -> f64 {
    let mut best = cap;
    for (k, b) in u.kids.iter().zip(&u.boxes) {
        let bd = b.sd(p);
        if bd >= best {
            continue;
        }
        best = best.min(k.sd(p).max(bd));
    }
    best
}

/// min(cap, the shape's field), skipping work a union can skip.
fn cap2(s: &Shape2, p: V2, cap: f64) -> f64 {
    match s {
        Shape2::Union(u) => union2(u, p, cap),
        _ => s.sd(p).min(cap),
    }
}

// ---- 3D -------------------------------------------------------------------------------

/// The exact distance of a frustum about +z from z = -hh (radius r1) to z = hh (r2)
/// (Quilez's capped cone).
pub(crate) fn frustum_centered(p: V3, hh: f64, r1: f64, r2: f64) -> f64 {
    let q = V2::new(p.x.hypot(p.y), p.z);
    let k1 = V2::new(r2, hh);
    let k2 = V2::new(r2 - r1, 2.0 * hh);
    let ca = V2::new(q.x - q.x.min(if q.y < 0.0 { r1 } else { r2 }), q.y.abs() - hh);
    let t = ((k1 - q).dot(k2) / k2.dot(k2)).clamp(0.0, 1.0);
    let cb = q - k1 + k2 * t;
    let s = if cb.x < 0.0 && ca.y < 0.0 { -1.0 } else { 1.0 };
    s * ca.dot(ca).min(cb.dot(cb)).sqrt()
}

/// The exact extrusion of a 2D distance d over |z - c| <= hh.
pub fn extrude(d: f64, wz: f64) -> f64 {
    d.max(wz).min(0.0) + V2::new(d.max(0.0), wz.max(0.0)).len()
}

impl Solid {
    /// The field at p.
    pub fn sd(&self, p: V3) -> f64 {
        match self {
            Solid::Empty => f64::INFINITY,
            Solid::Sphere { r } => p.len() - r,
            Solid::Cuboid { half } => {
                let q = p.abs() - *half;
                q.max(V3::ZERO).len() + q.max_comp().min(0.0)
            }
            Solid::Frustum { h, r1, r2 } => frustum_centered(V3::new(p.x, p.y, p.z - h / 2.0), h / 2.0, *r1, *r2),
            Solid::Extrude { shape, h } => extrude(shape.sd(V2::new(p.x, p.y)), (p.z - h / 2.0).abs() - h / 2.0),
            Solid::Revolve(r) => r.field.sd(V2::new(p.x.hypot(p.y), p.z)),
            Solid::Twist(t) => t.sd(p),
            Solid::Sector(s) => s.sd(p),
            Solid::Spring(s) => s.sd(p),
            Solid::Helix(h) => h.sd(p),
            Solid::Polyhedron(m) => m.sd(p),
            Solid::Hull(h) => h.convex.sd(p),
            Solid::Transform(t) => t.child.sd(t.to_child.apply(p)) / t.norm,
            Solid::Union(u) => union3(u, p, f64::INFINITY),
            Solid::Intersection(kids) => kids.iter().map(|k| k.sd(p)).fold(f64::NEG_INFINITY, f64::max),
            Solid::Difference(d) => {
                let a = d.0.sd(p);
                a.max(-cap3(&d.1, p, -a))
            }
        }
    }

    /// A box holding the solid (not always the tightest).
    pub fn bounds(&self) -> Aabb {
        match self {
            Solid::Empty => Aabb::EMPTY,
            Solid::Sphere { r } => Aabb::new(V3::new(-r, -r, -r), V3::new(*r, *r, *r)),
            Solid::Cuboid { half } => Aabb::new(-*half, *half),
            Solid::Frustum { h, r1, r2 } => {
                let r = r1.max(*r2);
                Aabb::new(V3::new(-r, -r, 0.0), V3::new(r, r, *h))
            }
            Solid::Extrude { shape, h } => {
                let b = shape.bounds();
                Aabb::new(V3::new(b.min.x, b.min.y, 0.0), V3::new(b.max.x, b.max.y, *h))
            }
            Solid::Revolve(r) => {
                let b = r.shape.bounds();
                let rho = b.max.x.abs().max(b.min.x.abs());
                Aabb::new(V3::new(-rho, -rho, b.min.y), V3::new(rho, rho, b.max.y))
            }
            Solid::Twist(t) => t.bounds(),
            Solid::Sector(s) => s.bounds(),
            Solid::Spring(s) => crate::helix::world_bounds(&s.frame, |d| s.support_local(d)),
            Solid::Helix(h) => crate::helix::world_bounds(&h.frame, |d| h.support_local(d).0),
            Solid::Polyhedron(m) => m.bounds,
            Solid::Hull(h) => h.convex.bounds,
            Solid::Transform(t) => t.to_parent.bounds(t.child.bounds()),
            Solid::Union(u) => u.boxes.iter().fold(Aabb::EMPTY, |a, &b| a.union(b)),
            Solid::Intersection(kids) => {
                let all = Aabb::new(V3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY), V3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY));
                kids.iter().fold(all, |a, k| a.intersect(k.bounds()))
            }
            Solid::Difference(d) => d.0.bounds(),
        }
    }

    /// Whether the field is the exact signed distance everywhere.
    pub fn exact(&self) -> bool {
        match self {
            Solid::Empty | Solid::Sphere { .. } | Solid::Cuboid { .. } | Solid::Frustum { .. } | Solid::Polyhedron(_) => true,
            // Within `hull::TOL` of its size, never larger in magnitude.
            Solid::Hull(_) => true,
            Solid::Extrude { shape, .. } => shape.exact(),
            Solid::Revolve(r) => r.exact,
            // A twisted or scaled extrusion's field is divided by its Lipschitz constant
            // (sweep.rs): a bound. A partial revolve is exact with its shape.
            Solid::Twist(_) => false,
            Solid::Sector(s) => s.shape.exact(),
            // Exact outside; inside where the wire is no thicker than the helix's reach.
            Solid::Spring(s) => s.exact,
            // Divided by the screw's shear everywhere (helix.rs): a bound.
            Solid::Helix(_) => false,
            Solid::Transform(t) => t.to_parent.is_similarity() && t.child.exact(),
            Solid::Union(_) | Solid::Intersection(_) | Solid::Difference(_) => false,
        }
    }

    /// Nodes in the tree, 2D ones included.
    pub fn nodes(&self) -> usize {
        1 + match self {
            Solid::Extrude { shape, .. } => shape.nodes(),
            Solid::Revolve(r) => r.field.nodes(),
            Solid::Twist(t) => t.shape.nodes(),
            Solid::Sector(s) => s.shape.nodes(),
            Solid::Helix(h) => h.field.nodes(),
            Solid::Hull(h) => h.child.nodes(),
            Solid::Transform(t) => t.child.nodes(),
            Solid::Union(u) => u.kids.iter().map(Solid::nodes).sum(),
            Solid::Intersection(k) => k.iter().map(Solid::nodes).sum(),
            Solid::Difference(d) => d.0.nodes() + d.1.nodes(),
            _ => 0,
        }
    }

    /// The field's gradient by central differences of step `h`: a unit normal on the
    /// surface wherever the surface is smooth at that scale.
    pub fn normal(&self, p: V3, h: f64) -> V3 {
        let dx = self.sd(p + V3::new(h, 0.0, 0.0)) - self.sd(p - V3::new(h, 0.0, 0.0));
        let dy = self.sd(p + V3::new(0.0, h, 0.0)) - self.sd(p - V3::new(0.0, h, 0.0));
        let dz = self.sd(p + V3::new(0.0, 0.0, h)) - self.sd(p - V3::new(0.0, 0.0, h));
        V3::new(dx, dy, dz).unit()
    }
}

/// min(cap, min over operands of max(operand, its box)). An operand or tree node whose
/// box reads at least the best value so far cannot lower it (a box holding another reads
/// no more than it anywhere), and min is exact, so the tree changes no bit of the value.
fn union3(u: &Union<Solid, Aabb>, p: V3, cap: f64) -> f64 {
    let mut best = cap;
    let visit = |k: usize, best: &mut f64| {
        let bd = u.boxes[k].sd(p);
        if bd < *best {
            *best = best.min(u.kids[k].sd(p).max(bd));
        }
    };
    if u.tree.is_empty() {
        for k in 0..u.kids.len() {
            visit(k, &mut best);
        }
        return best;
    }
    let mut stack = [0u32; 64];
    let mut top = 1;
    while top > 0 {
        top -= 1;
        let n = u.tree[stack[top] as usize];
        if n.bb.sd(p) >= best {
            continue;
        }
        if n.count > 0 {
            for &k in &u.order[n.start as usize..(n.start + n.count) as usize] {
                visit(k as usize, &mut best);
            }
        } else {
            // Nearer child last, so it is read first.
            let (l, r) = (stack[top] + 1, n.right);
            let (dl, dr) = (u.tree[l as usize].bb.sd(p), u.tree[r as usize].bb.sd(p));
            let (first, second) = if dl <= dr { (l, r) } else { (r, l) };
            stack[top] = second;
            stack[top + 1] = first;
            top += 2;
        }
    }
    best
}

fn cap3(s: &Solid, p: V3, cap: f64) -> f64 {
    match s {
        Solid::Union(u) => union3(u, p, cap),
        _ => s.sd(p).min(cap),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primitives_are_distances() {
        let c = Solid::Cuboid { half: V3::new(1.0, 2.0, 3.0) };
        assert_eq!(c.sd(V3::new(3.0, 0.0, 0.0)), 2.0);
        assert_eq!(c.sd(V3::ZERO), -1.0);
        assert!((c.sd(V3::new(2.0, 3.0, 0.0)) - 2f64.sqrt()).abs() < 1e-15);
        let f = Solid::Frustum { h: 2.0, r1: 1.0, r2: 1.0 };
        assert!((f.sd(V3::new(3.0, 0.0, 1.0)) - 2.0).abs() < 1e-15);
        assert!((f.sd(V3::new(0.0, 0.0, 1.0)) + 1.0).abs() < 1e-15);
        assert!((f.sd(V3::new(0.0, 0.0, 5.0)) - 3.0).abs() < 1e-15);
        // A cone of half angle 45 degrees: the point (2, 0, 0) is sqrt(2)/2... from its side.
        let cone = Solid::Frustum { h: 1.0, r1: 1.0, r2: 0.0 };
        assert!((cone.sd(V3::new(1.0, 0.0, 1.0)) - 0.5f64.sqrt()).abs() < 1e-15);
    }

    #[test]
    fn polygon_even_odd() {
        let sq = |s: f64| vec![V2::new(-s, -s), V2::new(s, -s), V2::new(s, s), V2::new(-s, s)];
        let mut pts = sq(2.0);
        pts.extend(sq(1.0));
        let poly = Polygon { points: pts, paths: vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]], bounds: Aabb2 { min: V2::new(-2.0, -2.0), max: V2::new(2.0, 2.0) } };
        let s = Shape2::Polygon(Box::new(poly));
        assert_eq!(s.sd(V2::new(0.0, 0.0)), 1.0);
        assert_eq!(s.sd(V2::new(1.5, 0.0)), -0.5);
        assert_eq!(s.sd(V2::new(3.0, 0.0)), 1.0);
        // On a vertex's height: counted once.
        assert_eq!(s.sd(V2::new(1.5, 1.0)), -0.5);
    }

    #[test]
    fn tetrahedron() {
        let pts = vec![V3::new(0.0, 0.0, 0.0), V3::new(1.0, 0.0, 0.0), V3::new(0.0, 1.0, 0.0), V3::new(0.0, 0.0, 1.0)];
        let m = Polyhedron::new(pts, vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]);
        assert!((m.sd(V3::new(0.1, 0.1, 0.1)) + 0.1).abs() < 1e-15);
        assert!((m.sd(V3::new(-1.0, 0.2, 0.2)) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn union_skip_changes_nothing() {
        let kids: Vec<Solid> = (0..20).map(|i| Solid::Transform(Box::new(Transform { to_child: Affine { t: V3::new(-(i as f64) * 3.0, 0.0, 0.0), ..Affine::IDENTITY }, to_parent: Affine { t: V3::new(i as f64 * 3.0, 0.0, 0.0), ..Affine::IDENTITY }, norm: 1.0, child: Solid::Sphere { r: 1.0 } }))).collect();
        let boxes: Vec<Aabb> = kids.iter().map(Solid::bounds).collect();
        let u = Union::of3(kids, boxes);
        for i in 0..200 {
            let p = V3::new(i as f64 * 0.31 - 3.0, (i as f64 * 0.7).sin() * 2.0, (i as f64 * 1.3).cos());
            let all = u.kids.iter().zip(&u.boxes).map(|(k, b)| k.sd(p).max(b.sd(p))).fold(f64::INFINITY, f64::min);
            assert_eq!(union3(&u, p, f64::INFINITY), all);
        }
    }
}
