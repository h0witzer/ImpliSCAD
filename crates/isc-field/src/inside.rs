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
            Shape2::Hull(h) => Local::surface(h.convex.normal(V3::new(p.x, p.y, 0.0))),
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
            Solid::Twist(t) => twist_local(t, p),
            Solid::Sector(s) => sector_local(s, p),
            Solid::Spring(s) => spring_local(s, p),
            Solid::Helix(h) => helix_local(h, p),
            Solid::Polyhedron(m) => {
                let (_, t, f) = m.nearest_feature(p);
                // A face is a plane; an edge or vertex is read by its pseudo-normal, a plane
                // through it (exact for the sign off the mesh, first-order only here).
                match f {
                    Feature::Face | Feature::Edge(..) | Feature::Vertex(_) => Local::surface(m.surface_normal(t, f)),
                }
            }
            // A convex set near a point of its surface: the plane through its normal there
            // (first order at a corner, as a mesh's pseudo-normal).
            Solid::Hull(h) => Local::surface(h.convex.normal(p)),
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

/// A twisted or scaled extrusion's surface at a point on it: the side wall, where the shape
/// reads zero at the pulled-back point u = R(c) D^-1 q, and the caps, as the max of both.
/// A 2D normal g at u carries to the 3D normal of d(u(q, z)): (D^-1 R(-c) g, g . du/dz),
/// with du/dz = c' J u + R(c) w', w = D^-1 q (sweep.rs). At an apex (both scales 0 at the
/// top) only the cap's direction is kept, as at a cone's apex.
fn twist_local(t: &crate::solid::Twist, p: V3) -> Local {
    let m = &t.map;
    let (h, hh) = (m.h, m.h / 2.0);
    let wz = (p.z - hh).abs() - hh;
    let cap = || Local::surface(V3::new(0.0, 0.0, sgn(p.z - hh)));
    let tt = p.z.clamp(0.0, h) / h;
    let (sx, sy) = (1.0 + (m.scale.x - 1.0) * tt, 1.0 + (m.scale.y - 1.0) * tt);
    if sx.min(sy) <= 0.0 {
        return Local::surface(V3::new(0.0, 0.0, 1.0));
    }
    let w = V2::new(p.x / sx, p.y / sy);
    let (sn, cs) = (m.turn * tt).sin_cos();
    let u = V2::new(cs * w.x - sn * w.y, sn * w.x + cs * w.y);
    let dw = V2::new(-w.x * (m.scale.x - 1.0) / h / sx, -w.y * (m.scale.y - 1.0) / h / sy);
    let du = V2::new(-u.y * m.turn / h + cs * dw.x - sn * dw.y, u.x * m.turn / h + sn * dw.x + cs * dw.y);
    let side = || {
        t.shape.local(u).lift(|g| {
            let rg = V2::new(cs * g.x + sn * g.y, -sn * g.x + cs * g.y);
            V3::new(rg.x / sx, rg.y / sy, g.x * du.x + g.y * du.y)
        })
    };
    lmax(vec![(t.shape.sd(u), &side), (wz, &cap)])
}

/// A partial revolve's surface at a point on it: the revolved shape (as for a full revolve,
/// except on the axis, below) intersected with the wedge, whose surface is a cap's plane, or
/// on the axis both caps' (their max for a wedge up to a half turn, their min past one).
///
/// On the axis a direction d enters the revolved shape where (|d_xy|, d_z) enters the shape
/// at (0, z): a normal (g_rho, g_z) asks g_rho |d_xy| + g_z d_z < 0. A piece on the axis
/// (g_z = 0) is entered by every direction off the axis when g_rho < 0, so it drops out, and
/// by none when g_rho > 0; any other normal keeps its axial part, as for a full revolve.
fn sector_local(s: &crate::solid::Sector, p: V3) -> Local {
    use crate::zero::Cone;
    let rho = p.x.hypot(p.y);
    let q = V2::new(rho, p.z);
    let revolved = || {
        let l = s.shape.local(q);
        if rho > 0.0 {
            return l.lift(|g| V3::new(g.x * p.x / rho, g.x * p.y / rho, g.y));
        }
        let axis = |c: &Cone| {
            Cone(
                c.0.iter()
                    .filter_map(|conj| {
                        let mut out = Vec::new();
                        for g in conj {
                            if g.y != 0.0 {
                                out.push(V3::new(0.0, 0.0, g.y));
                            } else if g.x >= 0.0 {
                                return None;
                            }
                        }
                        Some(out)
                    })
                    .collect(),
            )
        };
        Local { n: axis(&l.n), p: axis(&l.p) }
    };
    // Outward normals of the caps: the wedge runs counterclockwise from lo to hi.
    let h_lo = || Local::surface(V3::new(s.lo.y, -s.lo.x, 0.0));
    let h_hi = || Local::surface(V3::new(-s.hi.y, s.hi.x, 0.0));
    let on = |u: V2| p.x * u.y == p.y * u.x && p.x * u.x + p.y * u.y >= 0.0;
    let (wv, wedge): (f64, Box<dyn Fn() -> Local + '_>) = if rho == 0.0 {
        let reflex = s.reflex;
        (0.0, Box::new(move || if reflex { lmin(vec![(0.0, &h_lo), (0.0, &h_hi)]) } else { lmax(vec![(0.0, &h_lo), (0.0, &h_hi)]) }))
    } else if on(s.lo) {
        (0.0, Box::new(h_lo))
    } else if on(s.hi) {
        (0.0, Box::new(h_hi))
    } else {
        let v = s.side(p.x, p.y);
        (v, Box::new(move || Local::of_value(v)))
    };
    lmax(vec![(s.shape.sd(q), &revolved), (wv, wedge.as_ref())])
}

/// A spring's surface at a point on it: the field is the least over the helix's points c of
/// |p - c| - wire, so the surface there is the sphere about each nearest c (one, except where
/// the wire meets itself), united (`lmin`). Read in the frame, carried back through it.
fn spring_local(s: &crate::solid::Spring, p: V3) -> Local {
    let q = s.frame.apply(p);
    let mut near: Vec<V3> = Vec::new();
    s.candidates(q, &mut |v| near.push(v));
    let d = near.iter().map(|v| v.len()).fold(f64::INFINITY, f64::min);
    let terms: Vec<(f64, Box<dyn Fn() -> Local>)> = near.into_iter().map(|v| (v.len(), Box::new(move || Local::surface(v)) as Box<dyn Fn() -> Local>)).collect();
    let l = if d > 0.0 { lmin(terms.iter().map(|(v, f)| (*v, f.as_ref() as &dyn Fn() -> Local)).collect()) } else { Local::of_value(0.0) };
    l.pull3(&s.frame)
}

/// A helical sweep's surface at a point on it (helix.rs), read from the solid's own
/// structure: near p it is the union of the profile's copies through p's half plane
/// (`lmin`), each the profile's shape lifted by the screw (a 2D normal (g_rho, g_zeta) is the
/// 3D gradient g_rho e_rho + g_zeta (e_z - (b / rho) e_phi)) and cut by its slab of heights
/// (`max(d, band)`), and a copy on an end's half plane cut by that half plane (`lmax`). The
/// field's other terms (the clamp, the guard, the hull) change no sign at a zero of the
/// solid's boundary, which lies at rho >= rho_min > 0 inside the hull.
fn helix_local(h: &crate::solid::HelixSweep, p: V3) -> Local {
    let m = &h.map;
    let q = h.frame.apply(p);
    let rho = q.x.hypot(q.y);
    if rho == 0.0 {
        return Local::of_value(0.0);
    }
    let phi = {
        let a = q.y.atan2(q.x);
        let a = if a < 0.0 { a + std::f64::consts::TAU } else { a };
        if a >= std::f64::consts::TAU {
            0.0
        } else {
            a
        }
    };
    let (er, ep) = (V3::new(q.x / rho, q.y / rho, 0.0), V3::new(-q.y / rho, q.x / rho, 0.0));
    let lift = move |g: V3| er * g.x + (V3::new(0.0, 0.0, 1.0) - ep * (m.b / rho)) * g.y;
    let n = m.whole as i64;
    let kmax = if phi <= m.rem { n } else { n - 1 };
    let z0 = q.z - m.b * phi;
    let mut terms: Vec<(f64, Box<dyn Fn() -> Local + '_>)> = Vec::new();
    for k in 0..=kmax {
        let z = m.zeta(z0, k);
        let bd = m.band(z);
        if bd > 0.0 {
            continue;
        }
        let u = V2::new(rho, z);
        let d = h.field.sd(u);
        let dv = d.max(bd);
        let (first, last) = (k == 0 && phi == 0.0, k == n && phi == m.rem);
        let val = if first || last { dv.max(0.0) } else { dv };
        let end = m.end;
        let f: Box<dyn Fn() -> Local + '_> = Box::new(move || {
            let copy = || h.field.local(u).lift(lift);
            let band = || Local::surface(lift(V3::new(0.0, if z >= m.zhi { 1.0 } else { -1.0 }, 0.0)));
            let start = || Local::surface(V3::new(0.0, -1.0, 0.0));
            let stop = || Local::surface(V3::new(-end.y, end.x, 0.0));
            let mut items: Vec<(f64, &dyn Fn() -> Local)> = vec![(d, &copy), (bd, &band)];
            if first {
                items.push((0.0, &start));
            }
            if last {
                items.push((0.0, &stop));
            }
            lmax(items)
        });
        terms.push((val, f));
    }
    let l = if terms.is_empty() { Local::of_value(0.0) } else { lmin(terms.iter().map(|(v, f)| (*v, f.as_ref() as &dyn Fn() -> Local)).collect()) };
    l.pull3(&h.frame)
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
