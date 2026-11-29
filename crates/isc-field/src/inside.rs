//! `inside`: the field's sign, with exact zeros decided by the zero rule (zero.rs).
//!
//! Each node reads its own behaviour near a point where its value is exactly zero:
//! primitives from their surface normals (faces, caps, rims and corners as the max of
//! their planes), booleans by `lmin` and `lmax` over the operands that tie, transforms
//! by carrying normals through the map. Nodes whose value is not zero never reach here.

use crate::geom::{Aabb, Aabb2, V2, V3};
use crate::mesh3::Feature;
use crate::solid::{Shape2, Solid};
use crate::zero::{box_local, lmax, lmin, polygon_local, Local};

fn sgn(x: f64) -> f64 {
    if x < 0.0 {
        -1.0
    } else {
        1.0
    }
}

fn aabb_local(b: &Aabb, p: V3) -> Local {
    let c = b.center();
    let h = b.size() * 0.5;
    let d = p - c;
    let q = [d.x.abs() - h.x, d.y.abs() - h.y, d.z.abs() - h.z];
    box_local(&q, &[sgn(d.x), sgn(d.y), sgn(d.z)])
}

fn aabb2_local(b: &Aabb2, p: V2) -> Local {
    let c = (b.min + b.max) * 0.5;
    let h = (b.max - b.min) * 0.5;
    let d = p - c;
    box_local(&[d.x.abs() - h.x, d.y.abs() - h.y], &[sgn(d.x), sgn(d.y)])
}

impl Shape2 {
    /// The shape's cones at p (2D normals in x and y).
    pub fn local(&self, p: V2) -> Local {
        let v = self.sd(p);
        if v != 0.0 {
            return Local::of_value(v);
        }
        match self {
            Shape2::Empty => Local::of_value(v),
            Shape2::Circle { .. } => Local::surface(V3::new(p.x, p.y, 0.0)),
            Shape2::Rect { half } => box_local(&[p.x.abs() - half.x, p.y.abs() - half.y], &[sgn(p.x), sgn(p.y)]),
            Shape2::Polygon(poly) => polygon_local(p, &poly.edges().collect::<Vec<_>>()),
            Shape2::Edges(e) => polygon_local(p, &e.edges.iter().map(|e| (e[0], e[1])).collect::<Vec<_>>()),
            Shape2::Outline(o) => crate::outline::local(o, p),
            Shape2::Transform(t) => t.child.local(t.to_child.apply(p)).pull2(&t.to_child),
            Shape2::Union(u) => {
                let terms: Vec<(f64, Box<dyn Fn() -> Local + '_>)> = u
                    .kids
                    .iter()
                    .zip(&u.boxes)
                    .map(|(k, b)| {
                        let (kv, bv) = (k.sd(p), b.sd(p));
                        let f: Box<dyn Fn() -> Local + '_> = Box::new(move || lmax(vec![(kv, &|| k.local(p)), (bv, &|| aabb2_local(b, p))]));
                        (kv.max(bv), f)
                    })
                    .collect();
                lmin(terms.iter().map(|(v, f)| (*v, f.as_ref() as &dyn Fn() -> Local)).collect())
            }
            Shape2::Intersection(kids) => {
                let vals: Vec<f64> = kids.iter().map(|k| k.sd(p)).collect();
                let fs: Vec<Box<dyn Fn() -> Local + '_>> = kids.iter().map(|k| Box::new(move || k.local(p)) as Box<dyn Fn() -> Local + '_>).collect();
                lmax(vals.iter().zip(&fs).map(|(v, f)| (*v, f.as_ref())).collect())
            }
            Shape2::Difference(d) => {
                let (a, u) = (d.0.sd(p), d.1.sd(p));
                lmax(vec![(a, &|| d.0.local(p)), (-u, &|| d.1.local(p).flipped())])
            }
        }
    }
}

impl Solid {
    /// The solid's cones at p.
    pub fn local(&self, p: V3) -> Local {
        let v = self.sd(p);
        if v != 0.0 {
            return Local::of_value(v);
        }
        match self {
            Solid::Empty => Local::of_value(v),
            Solid::Sphere { .. } => Local::surface(p),
            Solid::Cuboid { half } => box_local(&[p.x.abs() - half.x, p.y.abs() - half.y, p.z.abs() - half.z], &[sgn(p.x), sgn(p.y), sgn(p.z)]),
            Solid::Frustum { h, r1, r2 } => frustum_local(V3::new(p.x, p.y, p.z - h / 2.0), h / 2.0, *r1, *r2),
            Solid::Extrude { shape, h } => {
                let q = V2::new(p.x, p.y);
                let (d, wz) = (shape.sd(q), (p.z - h / 2.0).abs() - h / 2.0);
                // The extrusion has the sign of max(d, wz) everywhere.
                lmax(vec![(d, &|| shape.local(q)), (wz, &|| Local::surface(V3::new(0.0, 0.0, sgn(p.z - h / 2.0))))])
            }
            Solid::Revolve(r) => {
                let rho = p.x.hypot(p.y);
                let l = r.field.local(V2::new(rho, p.z));
                // A normal (g_rho, g_z) in the meridian plane points along (x, y) / rho.
                // On the axis the radial part has no direction; only the axial part is kept.
                l.lift(|g| if rho > 0.0 { V3::new(g.x * p.x / rho, g.x * p.y / rho, g.y) } else { V3::new(0.0, 0.0, g.y) })
            }
            Solid::Polyhedron(m) => {
                let (_, t, f) = m.nearest_feature(p);
                // A face is a plane; an edge or vertex is read by its pseudo-normal, a plane
                // through it (exact for the sign off the mesh, first-order only here).
                match f {
                    Feature::Face | Feature::Edge(..) | Feature::Vertex(_) => Local::surface(m.surface_normal(t, f)),
                }
            }
            Solid::Transform(t) => t.child.local(t.to_child.apply(p)).pull3(&t.to_child),
            Solid::Union(u) => {
                // The union reads zero here, so only terms at zero tie, and a term is never
                // below its operand's box: only operands whose boxes hold or touch p count.
                let terms: Vec<(f64, Box<dyn Fn() -> Local + '_>)> = u
                    .touching(p)
                    .into_iter()
                    .map(|i| (&u.kids[i], &u.boxes[i]))
                    .map(|(k, b)| {
                        let (kv, bv) = (k.sd(p), b.sd(p));
                        let f: Box<dyn Fn() -> Local + '_> = Box::new(move || lmax(vec![(kv, &|| k.local(p)), (bv, &|| aabb_local(b, p))]));
                        (kv.max(bv), f)
                    })
                    .collect();
                lmin(terms.iter().map(|(v, f)| (*v, f.as_ref() as &dyn Fn() -> Local)).collect())
            }
            Solid::Intersection(kids) => {
                let vals: Vec<f64> = kids.iter().map(|k| k.sd(p)).collect();
                let fs: Vec<Box<dyn Fn() -> Local + '_>> = kids.iter().map(|k| Box::new(move || k.local(p)) as Box<dyn Fn() -> Local + '_>).collect();
                lmax(vals.iter().zip(&fs).map(|(v, f)| (*v, f.as_ref())).collect())
            }
            Solid::Difference(d) => {
                let (a, u) = (d.0.sd(p), d.1.sd(p));
                lmax(vec![(a, &|| d.0.local(p)), (-u, &|| d.1.local(p).flipped())])
            }
        }
    }

    /// The outward unit normals of the surface at a point where the field is exactly zero:
    /// one on a smooth face, every face's at an edge or corner, read from the same surface
    /// structure the zero rule reads. Empty where the point is not on the surface or no
    /// structure is known there.
    pub fn surface_normals(&self, p: V3) -> Vec<V3> {
        if self.sd(p) != 0.0 {
            return Vec::new();
        }
        let l = self.local(p);
        // The negative cone's conjunctions list outward normals g (g . d < 0 leads in); the
        // positive cone's list them reversed.
        let mut gs: Vec<V3> = l.n.0.iter().flatten().copied().collect();
        if gs.is_empty() {
            gs = l.p.0.iter().flatten().map(|&g| -g).collect();
        }
        let mut out: Vec<V3> = Vec::new();
        for g in gs {
            let u = g.unit();
            if u.len() > 0.0 && !out.contains(&u) {
                out.push(u);
            }
        }
        out
    }

    /// Whether p is in the solid: the field's sign, and at an exact zero, whether some
    /// direction from p leads into material (zero.rs). Cracks between parts placed face
    /// to face are inside, skins left by flush cuts are outside, and the surface itself
    /// belongs to the solid.
    pub fn inside(&self, p: V3) -> bool {
        self.side(p).1
    }

    /// The field at p and whether p is in the solid, for callers that need both: one
    /// evaluation, and the zero rule only at an exact zero.
    pub fn side(&self, p: V3) -> (f64, bool) {
        let v = self.sd(p);
        if v != 0.0 {
            return (v, v < 0.0);
        }
        (v, !self.local(p).n.is_empty())
    }
}

/// A frustum's surface at a point on it (centered: z from -hh, radius r1, to hh, r2):
/// a cap, the side, or the rim where they meet (the max of both).
fn frustum_local(p: V3, hh: f64, r1: f64, r2: f64) -> Local {
    let q = V2::new(p.x.hypot(p.y), p.z);
    let k1 = V2::new(r2, hh);
    let k2 = V2::new(r2 - r1, 2.0 * hh);
    let ca = V2::new(q.x - q.x.min(if q.y < 0.0 { r1 } else { r2 }), q.y.abs() - hh);
    let t = ((k1 - q).dot(k2) / k2.dot(k2)).clamp(0.0, 1.0);
    let cb = q - k1 + k2 * t;
    let cap = || Local::surface(V3::new(0.0, 0.0, sgn(q.y)));
    let side = || {
        // The side's outward normal in the meridian plane, then along (x, y) / rho.
        let n = V2::new(2.0 * hh, r1 - r2);
        if q.x > 0.0 {
            Local::surface(V3::new(n.x * p.x / q.x, n.x * p.y / q.x, n.y))
        } else {
            // The apex: only the axial part has a direction.
            Local::surface(V3::new(0.0, 0.0, n.y))
        }
    };
    let (on_cap, on_side) = (ca.dot(ca) == 0.0, cb.dot(cb) == 0.0);
    match (on_cap, on_side) {
        (true, true) => lmax(vec![(0.0, &cap), (0.0, &side)]),
        (true, false) => cap(),
        (false, true) => side(),
        // The value rounded to zero without either piece doing so: no structure known.
        (false, false) => Local::of_value(0.0),
    }
}

#[cfg(test)]
mod tests {
    use crate::geom::V3;
    use crate::Options;

    fn solid(src: &str) -> crate::Solid {
        crate::read(src, &Options::default()).unwrap().solid
    }

    /// A point on a hole's wall where the wall is tangent to the face of a box-tree node
    /// holding the hole (the bracket's cross hole at x = 22): the node's box distance rounds
    /// to 3.6e-15 there, which once hid the hole from the zero rule.
    #[test]
    fn surface_on_a_tree_nodes_face() {
        let s = crate::read(include_str!("../../../tests/fixtures/bracket.csg"), &Options::default()).unwrap().solid;
        let p = V3::new(22.0, 37.0, 24.0);
        assert_eq!(s.sd(p), 0.0);
        assert!(s.inside(p), "the wall of the cross hole belongs to the solid");
        assert!(!s.surface_normals(p).is_empty());
    }

    #[test]
    fn crack_is_inside_skin_is_outside() {
        let touching = solid("union() { cube(size = 10); multmatrix([[1, 0, 0, 10], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) cube(size = 10); }");
        assert_eq!(touching.sd(V3::new(10.0, 5.0, 5.0)), 0.0);
        assert!(touching.inside(V3::new(10.0, 5.0, 5.0)));
        // A true face belongs to the solid.
        assert!(touching.inside(V3::new(0.0, 5.0, 5.0)));
        assert!(!touching.inside(V3::new(-1.0, 5.0, 5.0)));

        let flush = solid("difference() { cube(size = 10); multmatrix([[1, 0, 0, 5], [0, 1, 0, 5], [0, 0, 1, 0], [0, 0, 0, 1]]) cylinder(h = 10, r = 2); }");
        assert_eq!(flush.sd(V3::new(5.0, 5.0, 10.0)), 0.0);
        assert!(!flush.inside(V3::new(5.0, 5.0, 10.0)));
        assert!(!flush.inside(V3::new(5.0, 5.0, 0.0)));
        assert!(flush.inside(V3::new(1.0, 1.0, 10.0)));

        let meeting = solid("intersection() { cube(size = 10); multmatrix([[1, 0, 0, 10], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) cube(size = 10); }");
        assert!(!meeting.inside(V3::new(10.0, 5.0, 5.0)));

        // Coaxial walls: a tube cut by a cylinder of its own outer radius is empty.
        let gone = solid("difference() { cylinder(h = 10, r = 3); multmatrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -1], [0, 0, 0, 1]]) cylinder(h = 12, r = 3); }");
        assert!(!gone.inside(V3::new(3.0, 0.0, 5.0)));
    }

    #[test]
    fn crack_inside_a_cutter_is_cut() {
        // The cutter is two touching cubes; the crack between them must cut too.
        let s = solid("difference() { cube(size = [20, 10, 10]); union() { multmatrix([[1, 0, 0, 5], [0, 1, 0, -1], [0, 0, 1, -1], [0, 0, 0, 1]]) cube(size = [5, 12, 12]); multmatrix([[1, 0, 0, 10], [0, 1, 0, -1], [0, 0, 1, -1], [0, 0, 0, 1]]) cube(size = [5, 12, 12]); } }");
        assert_eq!(s.sd(V3::new(10.0, 5.0, 5.0)), 0.0);
        assert!(!s.inside(V3::new(10.0, 5.0, 5.0)));
    }

    #[test]
    fn touching_extrusions_and_revolves() {
        let s = solid("union() { linear_extrude(height = 5) square(size = [4, 4]); multmatrix([[1, 0, 0, 4], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) linear_extrude(height = 5) polygon(points = [[0, 0], [4, 0], [4, 4], [0, 4]]); }");
        assert!(s.inside(V3::new(4.0, 2.0, 2.5)));
        let r = solid("union() { rotate_extrude() square(size = [2, 3]); multmatrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 3], [0, 0, 0, 1]]) cylinder(h = 3, r = 2); }");
        assert!(r.inside(V3::new(1.0, 0.0, 3.0)));
    }
}
