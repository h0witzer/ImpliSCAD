//! `minkowski()` with convex operands: the sum of convex sets is convex, and its support
//! along n is the sum of theirs (the farthest point of A + B along n is the farthest of A
//! plus the farthest of B), so it is read exactly as a hull is (`Convex`), from one piece
//! whose support is that sum (`PartKind::Sum`).
//!
//! A sum distributes over unions, (A1 u A2) + B = (A1 + B) u (A2 + B), so an operand made of
//! convex pieces (a union, under any affine maps) gives one convex sum per choice of a piece
//! from each operand, and the node is their union. A piece must be convex in fact, not
//! read as its hull: a sphere, a box, a cylinder or cone, a polyhedron, polygon, circle or
//! square that is convex, a hull, or one of those extruded straight (or scaled without a
//! twist). Anything else (a difference, an intersection, a revolve, a convex shape whose
//! convexity is not checked here, such as an outline) is refused by name: a sum read from
//! its hull would be a different shape.

use std::sync::Arc;

use super::{flat_parts, solid_parts, unsupported, Convex, Hull, Part, PartKind};
use crate::geom::{Aabb, Aabb2, Affine, V2, V3};
use crate::lower::{transform2, transform3};
use crate::solid::{Polygon, Polyhedron, Shape2, Solid, Union};

/// The most convex sums one node may expand to (a product of the operands' piece counts).
const MOST_TERMS: usize = 4096;

/// A convex piece of an operand: as written (for writing the node back out), and its pieces
/// of support in the operand's frame.
type Piece<T> = (T, Vec<Part>);

/// The sum of the solids, as a union of convex sums; `Solid::Empty` where an operand is
/// empty.
pub fn sum_solids(kids: Vec<Solid>) -> Result<Solid, String> {
    let mut operands = Vec::with_capacity(kids.len());
    for k in &kids {
        operands.push(pieces3(k)?);
    }
    let terms = expand(operands, false)?;
    let mut out: Vec<Solid> = terms.into_iter().map(|(written, convex)| Solid::Hull(Box::new(Hull { child: union3(written), convex }))).collect();
    Ok(match out.len() {
        0 => Solid::Empty,
        1 => out.pop().expect("one"),
        _ => union3(out),
    })
}

/// The same for plane shapes.
pub fn sum_shapes(kids: Vec<Shape2>) -> Result<Shape2, String> {
    let mut operands = Vec::with_capacity(kids.len());
    for k in &kids {
        operands.push(pieces2(k)?);
    }
    let terms = expand(operands, true)?;
    let mut out: Vec<Shape2> = terms.into_iter().map(|(written, convex)| Shape2::Hull(Box::new(Hull { child: union2(written), convex }))).collect();
    Ok(match out.len() {
        0 => Shape2::Empty,
        1 => out.pop().expect("one"),
        _ => union2(out),
    })
}

/// One convex sum per choice of a piece from each operand.
fn expand<T: Clone>(operands: Vec<Vec<Piece<T>>>, planar: bool) -> Result<Vec<(Vec<T>, Convex)>, String> {
    if operands.iter().any(Vec::is_empty) {
        return Ok(Vec::new());
    }
    let count = operands.iter().try_fold(1usize, |n, o| n.checked_mul(o.len()).filter(|&n| n <= MOST_TERMS));
    let Some(count) = count else {
        return Err(format!("the operands' convex pieces make more than {MOST_TERMS} sums (one per choice of a piece from each operand)"));
    };
    let mut out = Vec::with_capacity(count);
    for mut k in 0..count {
        let mut written = Vec::with_capacity(operands.len());
        let mut terms: Vec<Vec<Part>> = Vec::new();
        for o in &operands {
            let (w, parts) = &o[k % o.len()];
            k /= o.len();
            written.push(w.clone());
            flatten(parts, &mut terms)?;
        }
        let sum = Part { map: Affine::IDENTITY, kind: PartKind::Sum(Arc::new(terms)) };
        out.push((written, Convex::new(vec![sum], planar)));
    }
    Ok(out)
}

/// An operand piece's support pieces as terms of a sum. A piece that is itself a sum (a
/// `minkowski()` operand that is one) gives its own terms: its map M carries a sum of points
/// x_t to M_lin (sum of x_t) + M_t, so the first term takes M and the rest its linear part.
/// A sum inside a hull with other pieces is not a term of a sum; it is refused.
fn flatten(parts: &[Part], terms: &mut Vec<Vec<Part>>) -> Result<(), String> {
    if let [Part { map, kind: PartKind::Sum(inner) }] = parts {
        let lin = Affine { m: map.m, t: V3::ZERO };
        for (i, t) in inner.iter().enumerate() {
            let m = if i == 0 { *map } else { lin };
            terms.push(t.iter().map(|p| Part { map: p.map.then(&m), kind: p.kind.clone() }).collect());
        }
        return Ok(());
    }
    if parts.iter().any(|p| matches!(p.kind, PartKind::Sum(_))) {
        return Err(unsupported("a hull of a minkowski() sum, inside a minkowski() sum"));
    }
    terms.push(parts.to_vec());
    Ok(())
}

fn not_convex(what: &str) -> String {
    format!("minkowski() of {what} is not supported yet: its operands are read as convex pieces")
}

/// A solid's convex pieces (`pieces3`'s rules in the module notes).
fn pieces3(s: &Solid) -> Result<Vec<Piece<Solid>>, String> {
    let one = |s: &Solid| -> Result<Vec<Piece<Solid>>, String> {
        let mut parts = Vec::new();
        solid_parts(s, &Affine::IDENTITY, &mut parts)?;
        Ok(if parts.is_empty() { Vec::new() } else { vec![(s.clone(), parts)] })
    };
    match s {
        Solid::Empty => Ok(Vec::new()),
        Solid::Sphere { .. } | Solid::Cuboid { .. } | Solid::Frustum { .. } | Solid::Hull(_) => one(s),
        Solid::Polyhedron(p) => {
            if convex3(p) {
                one(s)
            } else {
                Err(not_convex("a polyhedron that is not convex"))
            }
        }
        Solid::Extrude { shape, h } => {
            let mut out = Vec::new();
            for (piece, _) in pieces2(shape)? {
                out.extend(one(&Solid::Extrude { shape: Box::new(piece), h: *h })?);
            }
            Ok(out)
        }
        // A scaled extrusion of one convex piece is convex (each slice the piece under a map
        // affine in the height); its pieces apart would each need their own scaled map.
        Solid::Twist(t) if t.map.turn == 0.0 => match pieces2(&t.shape)?.len() {
            0 => Ok(Vec::new()),
            1 => one(s),
            _ => Err(not_convex("a scaled linear_extrude of a shape that is not convex")),
        },
        Solid::Transform(t) => pieces3(&t.child)?
            .into_iter()
            .map(|(w, parts)| {
                let w = transform3(w, t.to_parent).ok_or("a singular transform")?;
                Ok((w, parts.into_iter().map(|p| Part { map: p.map.then(&t.to_parent), kind: p.kind }).collect()))
            })
            .collect(),
        Solid::Union(u) => {
            let mut out = Vec::new();
            for k in &u.kids {
                out.extend(pieces3(k)?);
            }
            Ok(out)
        }
        Solid::Twist(_) => Err(not_convex("a twisted linear_extrude")),
        Solid::Revolve(_) | Solid::Sector(_) => Err(not_convex("a rotate_extrude")),
        Solid::Spring(_) | Solid::Helix(_) => Err(not_convex("a helix")),
        Solid::Intersection(_) => Err(not_convex("an intersection")),
        Solid::Difference(_) => Err(not_convex("a difference")),
    }
}

/// A plane shape's convex pieces.
fn pieces2(s: &Shape2) -> Result<Vec<Piece<Shape2>>, String> {
    let one = |s: &Shape2| -> Result<Vec<Piece<Shape2>>, String> {
        let mut parts = Vec::new();
        flat_parts(s, &Affine::IDENTITY, &mut parts)?;
        Ok(if parts.is_empty() { Vec::new() } else { vec![(s.clone(), parts)] })
    };
    match s {
        Shape2::Empty => Ok(Vec::new()),
        Shape2::Circle { .. } | Shape2::Rect { .. } | Shape2::Hull(_) => one(s),
        Shape2::Polygon(p) => {
            if convex2(p) {
                one(s)
            } else {
                Err(not_convex("a polygon that is not convex"))
            }
        }
        Shape2::Transform(t) => pieces2(&t.child)?
            .into_iter()
            .map(|(w, parts)| {
                let w = transform2(w, t.to_parent).ok_or("a singular transform")?;
                let m = super::lift(&t.to_parent);
                Ok((w, parts.into_iter().map(|p| Part { map: p.map.then(&m), kind: p.kind }).collect()))
            })
            .collect(),
        Shape2::Union(u) => {
            let mut out = Vec::new();
            for k in &u.kids {
                out.extend(pieces2(k)?);
            }
            Ok(out)
        }
        Shape2::Edges(_) => Err(not_convex("an outline of edges")),
        Shape2::Outline(_) => Err(not_convex("a curved outline (its convexity is not checked yet)")),
        Shape2::Intersection(_) => Err(not_convex("an intersection")),
        Shape2::Difference(_) => Err(not_convex("a difference")),
    }
}

/// Whether a polygon of one path is convex: every point it uses on one side of each of its
/// edges' lines (to rounding).
fn convex2(p: &Polygon) -> bool {
    let [path] = p.paths.as_slice() else { return false };
    let pts: Vec<V2> = path.iter().map(|&i| p.points[i]).collect();
    if pts.len() < 3 {
        return false;
    }
    let size = pts.iter().fold(0.0f64, |m, q| m.max(q.x.abs()).max(q.y.abs())).max(1e-300);
    let n = pts.len();
    (0..n).all(|i| {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        let e = V2::new(b.x - a.x, b.y - a.y);
        let eps = 1e-12 * size * e.len();
        let side = |q: V2| e.x * (q.y - a.y) - e.y * (q.x - a.x);
        pts.iter().all(|&q| side(q) >= -eps) || pts.iter().all(|&q| side(q) <= eps)
    })
}

/// Whether a polyhedron is convex: every point it uses on one side of each face's plane (to
/// rounding).
fn convex3(p: &Polyhedron) -> bool {
    let mut used = vec![false; p.points.len()];
    for t in &p.tris {
        for &i in t {
            used[i as usize] = true;
        }
    }
    let pts: Vec<V3> = p.points.iter().zip(&used).filter(|(_, &u)| u).map(|(&q, _)| q).collect();
    let size = pts.iter().fold(0.0f64, |m, q| m.max(q.abs().max_comp())).max(1e-300);
    p.tris.iter().all(|t| {
        let [a, b, c] = t.map(|i| p.points[i as usize]);
        let n = (b - a).cross(c - a);
        let eps = 1e-12 * size * n.len();
        pts.iter().all(|&q| n.dot(q - a) <= eps) || pts.iter().all(|&q| n.dot(q - a) >= -eps)
    })
}

fn union3(mut v: Vec<Solid>) -> Solid {
    if v.len() == 1 {
        return v.pop().expect("one");
    }
    let boxes: Vec<Aabb> = v.iter().map(Solid::bounds).collect();
    Solid::Union(Box::new(Union::of3(v, boxes)))
}

fn union2(mut v: Vec<Shape2>) -> Shape2 {
    if v.len() == 1 {
        return v.pop().expect("one");
    }
    let boxes: Vec<Aabb2> = v.iter().map(Shape2::bounds).collect();
    Shape2::Union(Box::new(Union::of2(v, boxes)))
}
