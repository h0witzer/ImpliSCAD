//! A closed triangle mesh as an exact field: `polyhedron()`, and the polyhedra that low
//! `$fn` spheres and cones lower to.
//!
//! The distance is to the nearest triangle, found through a box tree over the triangles.
//! The sign comes from the nearest feature's angle-weighted pseudo-normal (Baerentzen and
//! Aanaes 2005): the face's normal, an edge's two faces' normals summed, or a vertex's
//! faces' normals weighted by their angles there. For a closed, consistently oriented mesh
//! that sign is exact, and a query reads only the triangles near it.
//!
//! A mesh that is not closed and consistently oriented (an edge not shared by exactly two
//! faces in opposite directions) takes its sign from the winding number instead, summed
//! over every triangle: still exact for a closed mesh in either orientation, but linear in
//! the triangles. OpenSCAD writes faces clockwise from outside; the orientation is found
//! from the signed volume, so either way round reads the same.

use std::collections::HashMap;

use crate::geom::{Aabb, V3};

#[derive(Clone, Debug)]
pub struct Polyhedron {
    pub points: Vec<V3>,
    pub tris: Vec<[u32; 3]>,
    pub bounds: Aabb,
    /// The box tree: nodes over `order`.
    nodes: Vec<TNode>,
    order: Vec<u32>,
    /// Outward unit normal per triangle (orientation already applied).
    normals: Vec<V3>,
    /// Pseudo-normals, when the mesh is closed and consistently oriented.
    pseudo: Option<Pseudo>,
}

#[derive(Clone, Debug)]
struct Pseudo {
    /// Per edge (smaller index, larger index): its two faces' normals summed.
    edges: HashMap<(u32, u32), V3>,
    /// Per vertex: its faces' normals weighted by their angles at it.
    verts: Vec<V3>,
}

#[derive(Clone, Copy, Debug)]
struct TNode {
    bb: Aabb,
    start: u32,
    count: u32,
    right: u32,
}

const LEAF: usize = 4;

/// Where on a triangle its closest point to a query lies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Feature {
    Vertex(u32),
    Edge(u32, u32),
    Face,
}

/// Closest point on a triangle and the feature it lies on (Ericson, Real-Time Collision
/// Detection, 5.1.5, with the region kept).
pub fn closest_on_triangle(p: V3, a: V3, b: V3, c: V3) -> (V3, u8) {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, 0);
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return (b, 1);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return (a + ab * (d1 / (d1 - d3)), 3);
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return (c, 2);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return (a + ac * (d2 / (d2 - d6)), 5);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return (b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))), 4);
    }
    let den = 1.0 / (va + vb + vc);
    (a + ab * (vb * den) + ac * (vc * den), 6)
}

/// The solid angle the triangle subtends at p, signed by its orientation
/// (Van Oosterom and Strackee 1983).
pub fn solid_angle(p: V3, a: V3, b: V3, c: V3) -> f64 {
    let (a, b, c) = (a - p, b - p, c - p);
    let (la, lb, lc) = (a.len(), b.len(), c.len());
    let num = a.dot(b.cross(c));
    let den = la * lb * lc + a.dot(b) * lc + a.dot(c) * lb + b.dot(c) * la;
    2.0 * num.atan2(den)
}

fn angle_at(a: V3, b: V3, c: V3) -> f64 {
    let (u, v) = (b - a, c - a);
    u.cross(v).len().atan2(u.dot(v))
}

impl Polyhedron {
    pub fn new(points: Vec<V3>, tris: Vec<[u32; 3]>) -> Polyhedron {
        let bounds = tris.iter().flatten().fold(Aabb::EMPTY, |b, &i| b.add_point(points[i as usize]));
        let volume: f64 = tris.iter().map(|t| {
            let [a, b, c] = t.map(|i| points[i as usize]);
            a.dot(b.cross(c))
        }).sum();
        let flip = if volume < 0.0 { -1.0 } else { 1.0 };
        let normals: Vec<V3> = tris
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| points[i as usize]);
                (b - a).cross(c - a).unit() * flip
            })
            .collect();

        // Closed and consistently oriented: every directed edge once, its reverse once.
        let mut directed: HashMap<(u32, u32), u32> = HashMap::new();
        let mut consistent = true;
        for t in &tris {
            for k in 0..3 {
                let e = (t[k], t[(k + 1) % 3]);
                if e.0 == e.1 || directed.insert(e, 1).is_some() {
                    consistent = false;
                }
            }
        }
        if consistent {
            consistent = directed.keys().all(|&(a, b)| directed.contains_key(&(b, a)));
        }
        let pseudo = consistent.then(|| {
            let mut edges: HashMap<(u32, u32), V3> = HashMap::new();
            let mut verts = vec![V3::ZERO; points.len()];
            for (t, &n) in tris.iter().zip(&normals) {
                let [a, b, c] = t.map(|i| points[i as usize]);
                for (k, (p, q, r)) in [(a, b, c), (b, c, a), (c, a, b)].into_iter().enumerate() {
                    verts[t[k] as usize] = verts[t[k] as usize] + n * angle_at(p, q, r);
                    let (i, j) = (t[k], t[(k + 1) % 3]);
                    let key = (i.min(j), i.max(j));
                    let e = edges.entry(key).or_insert(V3::ZERO);
                    *e = *e + n;
                }
            }
            Pseudo { edges, verts }
        });

        let tri_boxes: Vec<Aabb> = tris.iter().map(|t| t.iter().fold(Aabb::EMPTY, |b, &i| b.add_point(points[i as usize]))).collect();
        let mut order: Vec<u32> = (0..tris.len() as u32).collect();
        let mut nodes = Vec::new();
        if !tris.is_empty() {
            let n = order.len();
            build(&mut nodes, &mut order, 0, n, &tri_boxes);
        }
        Polyhedron { points, tris, bounds, nodes, order, normals, pseudo }
    }

    /// Whether the sign comes from pseudo-normals (closed, consistently oriented).
    pub fn is_closed(&self) -> bool {
        self.pseudo.is_some()
    }

    fn tri(&self, t: u32) -> [V3; 3] {
        self.tris[t as usize].map(|i| self.points[i as usize])
    }

    /// The nearest triangle: (squared distance, closest point, triangle, region).
    fn nearest(&self, p: V3) -> (f64, V3, u32, u8) {
        let mut best = (f64::INFINITY, p, 0u32, 6u8);
        let mut stack = [0u32; 64];
        let mut top = 1;
        while top > 0 {
            top -= 1;
            let n = self.nodes[stack[top] as usize];
            let bd = n.bb.sd(p).max(0.0);
            if bd * bd > best.0 {
                continue;
            }
            if n.count > 0 {
                for &t in &self.order[n.start as usize..(n.start + n.count) as usize] {
                    let [a, b, c] = self.tri(t);
                    let (q, region) = closest_on_triangle(p, a, b, c);
                    let d2 = (q - p).dot(q - p);
                    // Ties go to the lower triangle number, so the answer is the same
                    // whatever order the tree visits them in.
                    if d2 < best.0 || (d2 == best.0 && t < best.2) {
                        best = (d2, q, t, region);
                    }
                }
            } else {
                let (l, r) = (stack[top] + 1, n.right);
                let (dl, dr) = (self.nodes[l as usize].bb.sd(p), self.nodes[r as usize].bb.sd(p));
                let (first, second) = if dl <= dr { (l, r) } else { (r, l) };
                stack[top] = second;
                stack[top + 1] = first;
                top += 2;
            }
        }
        best
    }

    /// The feature a triangle's region names.
    pub fn feature(&self, t: u32, region: u8) -> Feature {
        let [i, j, k] = self.tris[t as usize];
        match region {
            0 => Feature::Vertex(i),
            1 => Feature::Vertex(j),
            2 => Feature::Vertex(k),
            3 => Feature::Edge(i, j),
            4 => Feature::Edge(j, k),
            5 => Feature::Edge(k, i),
            _ => Feature::Face,
        }
    }

    /// The outward pseudo-normal of a triangle's feature (closed meshes only).
    pub fn pseudo_normal(&self, t: u32, f: Feature) -> Option<V3> {
        let ps = self.pseudo.as_ref()?;
        Some(match f {
            Feature::Face => self.normals[t as usize],
            Feature::Edge(i, j) => ps.edges[&(i.min(j), i.max(j))],
            Feature::Vertex(i) => ps.verts[i as usize],
        })
    }

    /// The feature's pseudo-normal, or for an open mesh the triangle's own normal.
    pub fn surface_normal(&self, t: u32, f: Feature) -> V3 {
        self.pseudo_normal(t, f).unwrap_or(self.normals[t as usize])
    }

    /// The nearest point and its feature, for the zero rule.
    pub fn nearest_feature(&self, p: V3) -> (V3, u32, Feature) {
        let (_, q, t, r) = self.nearest(p);
        (q, t, self.feature(t, r))
    }

    pub fn sd(&self, p: V3) -> f64 {
        if self.tris.is_empty() {
            return f64::INFINITY;
        }
        let (d2, q, t, region) = self.nearest(p);
        let d = d2.sqrt();
        let inside = match self.pseudo_normal(t, self.feature(t, region)) {
            Some(n) => (p - q).dot(n) < 0.0,
            None => {
                let w: f64 = (0..self.tris.len() as u32).map(|t| {
                    let [a, b, c] = self.tri(t);
                    solid_angle(p, a, b, c)
                }).sum();
                (w / (4.0 * std::f64::consts::PI)).abs() > 0.5
            }
        };
        if inside {
            -d
        } else {
            d
        }
    }
}

fn build(nodes: &mut Vec<TNode>, order: &mut [u32], start: usize, end: usize, boxes: &[Aabb]) -> u32 {
    let me = nodes.len() as u32;
    let bb = order[start..end].iter().fold(Aabb::EMPTY, |b, &k| b.union(boxes[k as usize]));
    nodes.push(TNode { bb, start: start as u32, count: (end - start) as u32, right: 0 });
    if end - start <= LEAF {
        return me;
    }
    let cb = order[start..end].iter().fold(Aabb::EMPTY, |b, &k| b.add_point(boxes[k as usize].center()));
    let e = cb.size();
    let axis = if e.x >= e.y && e.x >= e.z { 0 } else if e.y >= e.z { 1 } else { 2 };
    let mid = (start + end) / 2;
    order[start..end].select_nth_unstable_by(mid - start, |&a, &b| boxes[a as usize].center().get(axis).total_cmp(&boxes[b as usize].center().get(axis)));
    nodes[me as usize].count = 0;
    build(nodes, order, start, mid, boxes);
    let right = build(nodes, order, mid, end, boxes);
    nodes[me as usize].right = right;
    me
}

#[cfg(test)]
mod tests {
    use super::*;

    fn winding_sd(m: &Polyhedron, p: V3) -> f64 {
        let d = (0..m.tris.len() as u32).map(|t| {
            let [a, b, c] = m.tri(t);
            let q = closest_on_triangle(p, a, b, c).0 - p;
            q.dot(q)
        }).fold(f64::INFINITY, f64::min).sqrt();
        let w: f64 = (0..m.tris.len() as u32).map(|t| {
            let [a, b, c] = m.tri(t);
            solid_angle(p, a, b, c)
        }).sum();
        if (w / (4.0 * std::f64::consts::PI)).abs() > 0.5 { -d } else { d }
    }

    /// A closed, non-convex mesh: an n-gon star prism, either orientation.
    fn star(n: usize, flip: bool) -> Polyhedron {
        let mut pts = Vec::new();
        for z in [0.0, 2.0] {
            for i in 0..2 * n {
                let a = std::f64::consts::PI * i as f64 / n as f64;
                let r = if i % 2 == 0 { 3.0 } else { 1.2 };
                pts.push(V3::new(r * a.cos(), r * a.sin(), z));
            }
        }
        let m = 2 * n as u32;
        let mut tris = Vec::new();
        pts.push(V3::new(0.0, 0.0, 0.0));
        pts.push(V3::new(0.0, 0.0, 2.0));
        let (cb, ct) = (2 * m, 2 * m + 1);
        for i in 0..m {
            let j = (i + 1) % m;
            tris.push([i, j, m + j]);
            tris.push([i, m + j, m + i]);
            tris.push([cb, j, i]);
            tris.push([ct, m + i, m + j]);
        }
        if flip {
            for t in &mut tris {
                t.swap(1, 2);
            }
        }
        Polyhedron::new(pts, tris)
    }

    #[test]
    fn pseudo_normal_sign_matches_winding() {
        for flip in [false, true] {
            let m = star(7, flip);
            assert!(m.is_closed());
            for i in 0..4000 {
                let f = i as f64;
                let p = V3::new((f * 0.731).sin() * 4.0, (f * 0.377).cos() * 4.0, (f * 0.191).sin() * 2.0 + 1.0);
                let (a, b) = (m.sd(p), winding_sd(&m, p));
                assert_eq!(a.to_bits(), b.to_bits(), "at {p:?} flip {flip}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn open_mesh_falls_back() {
        let mut m = star(5, false);
        m = Polyhedron::new(m.points.clone(), m.tris[1..].to_vec());
        assert!(!m.is_closed());
    }
}
