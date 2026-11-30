//! The field tree as WGSL: one generated module per model, with
//! `fn isc_field(p: vec3<f32>) -> f32`.
//!
//! The tree is written out as straight-line code: every node becomes a few `let`
//! statements with its constants inlined, so the kernel interprets no tape and branches
//! only inside the polygon, outline and mesh loops. Polygons, outlines and meshes are
//! module-scope private arrays read by a function of their own; an outline's curves are
//! solved by the fixed-bound functions of `OUTLINE_WGSL`. The values are the CPU
//! reference's (`isc_field::Solid::sd`) in single precision; unions evaluate every operand
//! where the CPU skips the far ones, which gives the same value.

use std::fmt::Write;

use isc_field::geom::{Affine, Affine2, V2, V3};
use isc_field::hull::{Convex, Part, PartKind, Plane};
use isc_field::solid::{Fill, HelixSweep, Outline, Piece, Polyhedron, Shape2, Solid};

/// The functions an outline's field reads (outline.wgsl): the distance to quadratic and
/// cubic pieces and circular and elliptical arcs, and their signed crossings, in single
/// precision. Shared with the viewer's interpreter.
pub const OUTLINE_WGSL: &str = include_str!("outline.wgsl");

/// The functions twisted and scaled extrusions, partial revolves, springs and helical sweeps
/// read (sweep.wgsl): the pulled-back point, the wedge's side, the spring's distance and the
/// helical sweep's frame, ends and finish, in single precision. Shared with the viewer's
/// interpreter.
pub const SWEEP_WGSL: &str = include_str!("sweep.wgsl");

/// The functions a hull's field reads (hull.wgsl): its pieces' support, and the branch and
/// bound over directions with its ceilings, in single precision. A port of the CPU's search
/// that validates but is not yet fit to run at scale: it reads its pieces from rows rather
/// than constants the compiler can fold, and its patch stack and tie tables spill out of
/// registers (2.4 ms a point on an integrated GPU), and single precision cannot close its
/// bracket to the tolerance everywhere. The viewer does not use it. It reads the pieces' rows
/// (`hull_rows`) through `fn isc_hull_row(i: u32) -> vec4<f32>`, which the module including
/// it defines. Shared with the viewer's interpreter.
pub const HULL_WGSL: &str = include_str!("hull.wgsl");

/// A plane piece of a hull as hull.wgsl reads it: its kind (0 circle, 1 rectangle, 2 points,
/// 3 outline), its numbers, and its points (x, y) or outline pieces (three rows each: kind
/// 0 segment, 1 quadratic, 2 cubic or 3 arc, with an arc's start and sweep; then the control
/// points, or an arc's center and axes).
fn plane_rows(pl: &Plane) -> (u32, [f64; 4], Vec<[f64; 4]>) {
    match pl {
        Plane::Circle { r } => (0, [*r, 0.0, 0.0, 0.0], Vec::new()),
        Plane::Rect { half } => (1, [half.x, half.y, 0.0, 0.0], Vec::new()),
        Plane::Points(pts) => (2, [0.0; 4], pts.iter().map(|q| [q.x, q.y, 0.0, 0.0]).collect()),
        Plane::Outline(o) => {
            let tau = std::f64::consts::TAU;
            let sweep = |a: f64| if a.abs() >= tau { tau.copysign(a) } else { a };
            let mut rows = Vec::new();
            for q in &o.pieces {
                rows.extend(match *q {
                    Piece::Line([a, b]) => [[0.0; 4], [a.x, a.y, b.x, b.y], [0.0; 4]],
                    Piece::Quad([a, b, c]) => [[1.0, 0.0, 0.0, 0.0], [a.x, a.y, b.x, b.y], [c.x, c.y, 0.0, 0.0]],
                    Piece::Cubic([a, b, c, d]) => [[2.0, 0.0, 0.0, 0.0], [a.x, a.y, b.x, b.y], [c.x, c.y, d.x, d.y]],
                    Piece::Arc { c, r, a0, a1 } => [[3.0, a0, sweep(a1 - a0), 0.0], [c.x, c.y, r, 0.0], [0.0, r, 0.0, 0.0]],
                    Piece::Ellipse { c, major, ratio, t0, t1 } => [[3.0, t0, sweep(t1 - t0), 0.0], [c.x, c.y, major.x, major.y], [-major.y * ratio, major.x * ratio, 0.0, 0.0]],
                });
            }
            (3, [0.0; 4], rows)
        }
    }
}

/// A hull's pieces as rows of four numbers (hull.wgsl `isc_hull_part`): for each piece a
/// header (kind, rows after the first nine), its map's rows (the linear part and the
/// translation), its numbers (sphere r; cuboid half sides; frustum h, r1, r2; a plane
/// piece's), a revolve's 2D map's rows (m00, m01, t0) and (m10, m11, t1), its wedge's
/// directions and then (whether it has one, whether it is reflex), and its points or outline
/// pieces. Kinds: 0 sphere, 1 cuboid, 2 frustum, 3 points, 4 + a plane piece's kind laid
/// flat, 8 + it revolved, 16 a Minkowski sum (its header's third number the terms; its
/// extra rows, for each term, a row holding its pieces' count and then those pieces).
pub fn hull_rows(c: &Convex) -> Vec<[f64; 4]> {
    let mut rows = Vec::new();
    for part in &c.parts {
        part_rows(part, &mut rows);
    }
    rows
}

fn part_rows(part: &Part, rows: &mut Vec<[f64; 4]>) {
    {
        let none2 = Affine2 { m: [[1.0, 0.0], [0.0, 1.0]], t: V2::new(0.0, 0.0) };
        let mut terms = 0.0;
        let (kind, a, map2, wedge, extra) = match &part.kind {
            PartKind::Sum(ts) => {
                let mut extra = Vec::new();
                for t in ts.iter() {
                    extra.push([t.len() as f64, 0.0, 0.0, 0.0]);
                    for p in t {
                        part_rows(p, &mut extra);
                    }
                }
                terms = ts.len() as f64;
                (16, [0.0; 4], none2, None, extra)
            }
            PartKind::Sphere { r } => (0, [*r, 0.0, 0.0, 0.0], none2, None, Vec::new()),
            PartKind::Cuboid { half } => (1, [half.x, half.y, half.z, 0.0], none2, None, Vec::new()),
            PartKind::Frustum { h, r1, r2 } => (2, [*h, *r1, *r2, 0.0], none2, None, Vec::new()),
            PartKind::Points(pts) => (3, [0.0; 4], none2, None, pts.iter().map(|q| [q.x, q.y, q.z, 0.0]).collect()),
            PartKind::Flat(pl) => {
                let (k, a, extra) = plane_rows(pl);
                (4 + k, a, none2, None, extra)
            }
            PartKind::Revolve { map2, plane, wedge } => {
                let (k, a, extra) = plane_rows(plane);
                (8 + k, a, *map2, *wedge, extra)
            }
        };
        let m = &part.map;
        rows.push([kind as f64, extra.len() as f64, terms, 0.0]);
        for r in 0..3 {
            rows.push([m.m[r][0], m.m[r][1], m.m[r][2], [m.t.x, m.t.y, m.t.z][r]]);
        }
        rows.push(a);
        rows.push([map2.m[0][0], map2.m[0][1], map2.t.x, 0.0]);
        rows.push([map2.m[1][0], map2.m[1][1], map2.t.y, 0.0]);
        match wedge {
            Some(w) => {
                rows.push([w.lo.x, w.lo.y, w.hi.x, w.hi.y]);
                rows.push([1.0, w.reflex as u32 as f64, 0.0, 0.0]);
            }
            None => rows.extend([[0.0; 4], [0.0; 4]]),
        }
        rows.extend(extra);
    }
}

/// An outline's pieces as rows of four numbers, grouped by kind so a kernel needs no tag:
/// each segment one row (a, b), then each quadratic two rows (p0, p1), (p2, 0), then each
/// cubic two rows (p0, p1), (p2, p3), then each circular arc and then each elliptical arc
/// four rows (`Piece::conic_rows`, with the ends as the contour joins them); and how many
/// of each. The order of pieces does not change the field (a min and a sum).
pub fn outline_rows(o: &Outline) -> (Vec<[f64; 4]>, [usize; 5]) {
    let mut rows = Vec::new();
    let mut counts = [0; 5];
    for (kind, count) in counts.iter_mut().enumerate() {
        for (q, &ends) in o.pieces.iter().zip(&o.ends) {
            match (kind, q) {
                (0, Piece::Line([a, b])) => rows.push([a.x, a.y, b.x, b.y]),
                (1, Piece::Quad([a, b, c])) => rows.extend([[a.x, a.y, b.x, b.y], [c.x, c.y, 0.0, 0.0]]),
                (2, Piece::Cubic([a, b, c, d])) => rows.extend([[a.x, a.y, b.x, b.y], [c.x, c.y, d.x, d.y]]),
                (3, Piece::Arc { .. }) | (4, Piece::Ellipse { .. }) => rows.extend(q.conic_rows(ends).expect("an arc")),
                _ => continue,
            }
            *count += 1;
        }
    }
    (rows, counts)
}

/// What WGSL reads as the empty set's value: past any distance in a model, finite in f32.
const FAR: f32 = 1.0e30;

const PRELUDE: &str = r#"
fn isc_box(p: vec3<f32>, h: vec3<f32>) -> f32 {
    let q = abs(p) - h;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn isc_aabb(p: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> f32 {
    return isc_box(p - (lo + hi) * 0.5, (hi - lo) * 0.5);
}

fn isc_rect(p: vec2<f32>, h: vec2<f32>) -> f32 {
    let q = abs(p) - h;
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0);
}

fn isc_aabb2(p: vec2<f32>, lo: vec2<f32>, hi: vec2<f32>) -> f32 {
    return isc_rect(p - (lo + hi) * 0.5, (hi - lo) * 0.5);
}

fn isc_frustum(p: vec3<f32>, hh: f32, r1: f32, r2: f32) -> f32 {
    let q = vec2<f32>(length(p.xy), p.z);
    let k1 = vec2<f32>(r2, hh);
    let k2 = vec2<f32>(r2 - r1, 2.0 * hh);
    let ca = vec2<f32>(q.x - min(q.x, select(r2, r1, q.y < 0.0)), abs(q.y) - hh);
    let cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / dot(k2, k2), 0.0, 1.0);
    let s = select(1.0, -1.0, cb.x < 0.0 && ca.y < 0.0);
    return s * sqrt(min(dot(ca, ca), dot(cb, cb)));
}

fn isc_extrude(d: f32, wz: f32) -> f32 {
    return min(max(d, wz), 0.0) + length(max(vec2<f32>(d, wz), vec2<f32>(0.0)));
}

fn isc_seg2(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let ab = b - a;
    let l2 = dot(ab, ab);
    var t = 0.0;
    if (l2 > 0.0) {
        t = clamp(dot(p - a, ab) / l2, 0.0, 1.0);
    }
    return length(p - a - ab * t);
}

fn isc_crosses(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> bool {
    if ((a.y > p.y) == (b.y > p.y)) {
        return false;
    }
    let x = a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x);
    return p.x < x;
}

fn isc_tri_closest(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return a; }
    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { return b; }
    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { return a + ab * (d1 / (d1 - d3)); }
    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return c; }
    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { return a + ac * (d2 / (d2 - d6)); }
    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let den = 1.0 / (va + vb + vc);
    return a + ab * (vb * den) + ac * (vc * den);
}

fn isc_solid_angle(p: vec3<f32>, a0: vec3<f32>, b0: vec3<f32>, c0: vec3<f32>) -> f32 {
    let a = a0 - p;
    let b = b0 - p;
    let c = c0 - p;
    let la = length(a);
    let lb = length(b);
    let lc = length(c);
    let num = dot(a, cross(b, c));
    let den = la * lb * lc + dot(a, b) * lc + dot(a, c) * lb + dot(b, c) * la;
    return 2.0 * atan2(num, den);
}
"#;

fn f(x: f64) -> String {
    let v = x as f32;
    let s = if v.is_finite() { format!("{v:?}") } else if v > 0.0 { format!("{FAR:?}") } else { format!("-{FAR:?}") };
    if s.starts_with('-') {
        format!("({s})")
    } else {
        s
    }
}

fn v3(v: V3) -> String {
    format!("vec3<f32>({}, {}, {})", f(v.x), f(v.y), f(v.z))
}

fn v2(v: V2) -> String {
    format!("vec2<f32>({}, {})", f(v.x), f(v.y))
}

fn mat3(m: &Affine) -> String {
    let col = |c: usize| format!("vec3<f32>({}, {}, {})", f(m.m[0][c]), f(m.m[1][c]), f(m.m[2][c]));
    format!("mat3x3<f32>({}, {}, {})", col(0), col(1), col(2))
}

fn mat2(m: &Affine2) -> String {
    format!("mat2x2<f32>(vec2<f32>({}, {}), vec2<f32>({}, {}))", f(m.m[0][0]), f(m.m[1][0]), f(m.m[0][1]), f(m.m[1][1]))
}

struct Gen {
    globals: String,
    body: String,
    next: usize,
    tables: usize,
    /// Every hull's rows, one table (`isc_hull_row` reads it).
    hull_rows: Vec<[f64; 4]>,
}

impl Gen {
    fn var(&mut self, prefix: &str) -> String {
        self.next += 1;
        format!("{prefix}{}", self.next)
    }

    fn emit(&mut self, prefix: &str, expr: String) -> String {
        let v = self.var(prefix);
        let _ = writeln!(self.body, "    let {v} = {expr};");
        v
    }

    /// A hull's field at the point (3D, or a 2D hull's point with z 0), its rows added to the
    /// table.
    fn hull(&mut self, c: &Convex, p: &str) -> String {
        let first = self.hull_rows.len();
        self.hull_rows.extend(hull_rows(c));
        self.emit("v", format!("isc_hull({p}, {first}u, {}u, {}, {})", c.parts.len(), f(c.scale), c.planar))
    }

    fn solid(&mut self, s: &Solid, p: &str) -> String {
        match s {
            Solid::Hull(h) => self.hull(&h.convex, p),
            Solid::Empty => self.emit("v", f(f64::INFINITY)),
            Solid::Sphere { r } => self.emit("v", format!("length({p}) - {}", f(*r))),
            Solid::Cuboid { half } => self.emit("v", format!("isc_box({p}, {})", v3(*half))),
            Solid::Frustum { h, r1, r2 } => self.emit("v", format!("isc_frustum({p} - vec3<f32>(0.0, 0.0, {}), {}, {}, {})", f(h / 2.0), f(h / 2.0), f(*r1), f(*r2))),
            Solid::Extrude { shape, h } => {
                let q = self.emit("q", format!("{p}.xy"));
                let d = self.shape(shape, &q);
                self.emit("v", format!("isc_extrude({d}, abs({p}.z - {}) - {})", f(h / 2.0), f(h / 2.0)))
            }
            Solid::Revolve(r) => {
                let q = self.emit("q", format!("vec2<f32>(length({p}.xy), {p}.z)"));
                self.shape(&r.field, &q)
            }
            Solid::Twist(t) => {
                // isc_field::sweep::Twist::sd.
                let m = &t.map;
                let fun = self.shape_fn(&t.shape);
                let u = self.emit("u", format!("isc_twist_pull({p}, vec4<f32>({}, {}, {}, {}), vec2<f32>({}, {}))", f(m.h), f(m.turn), f(m.scale.x), f(m.scale.y), f(m.r0), f(m.r1)));
                let g = self.emit("v", format!("select({fun}({u}.xy) * {u}.z / {}, 0.0, {u}.z <= 0.0)", f(m.lip)));
                let hh = f(m.h / 2.0);
                self.emit("v", format!("isc_extrude({g}, max(abs({p}.z - {hh}) - {hh}, isc_frustum({p} - vec3<f32>(0.0, 0.0, {hh}), {hh}, {}, {})))", f(m.r0), f(m.r1)))
            }
            Solid::Sector(s) => {
                // isc_field::sweep::Sector::sd: the shape read in p's meridian and in each
                // cap's plane.
                let fun = self.shape_fn(&s.shape);
                let d = self.emit("v", format!("{fun}(vec2<f32>(length({p}.xy), {p}.z))"));
                let cap = |g: &mut Gen, u: V2| g.emit("v", format!("isc_extrude({fun}(vec2<f32>(dot({p}.xy, {}), {p}.z)), abs({} * {p}.y - {} * {p}.x))", v2(u), f(u.x), f(u.y)));
                let (c0, c1) = (cap(self, s.lo), cap(self, s.hi));
                let side = self.emit("v", format!("isc_wedge_side({p}.xy, vec4<f32>({}, {}, {}, {}), {})", f(s.lo.x), f(s.lo.y), f(s.hi.x), f(s.hi.y), s.reflex));
                self.emit("v", format!("select(min({c0}, {c1}), max(max({d}, -{c0}), -{c1}), {side} <= 0.0)"))
            }
            Solid::Spring(sp) => {
                // isc_field::helix::Spring::sd: read in its frame.
                let q = self.emit("p", format!("{} * {p}", mat3(&sp.frame)));
                self.emit("v", format!("isc_spring({q}, vec4<f32>({}, {}, {}, {}), {})", f(sp.r), f(sp.wire), f(sp.p), f(sp.whole), f(sp.rem)))
            }
            Solid::Helix(h) => {
                let fun = self.helix_fn(h);
                let q = self.emit("p", format!("{} * {p}", mat3(&h.frame)));
                self.emit("v", format!("{fun}({q})"))
            }
            Solid::Polyhedron(m) => {
                let fun = self.mesh_fn(m);
                self.emit("v", format!("{fun}({p})"))
            }
            Solid::Transform(t) => {
                let q = self.emit("p", format!("{} * {p} + {}", mat3(&t.to_child), v3(t.to_child.t)));
                let c = self.solid(&t.child, &q);
                self.emit("v", format!("{c} / {}", f(t.norm)))
            }
            Solid::Union(u) => {
                let mut acc: Option<String> = None;
                for (k, b) in u.kids.iter().zip(&u.boxes) {
                    let c = self.solid(k, p);
                    let w = self.emit("v", format!("max({c}, isc_aabb({p}, {}, {}))", v3(b.min), v3(b.max)));
                    acc = Some(match acc {
                        None => w,
                        Some(a) => self.emit("v", format!("min({a}, {w})")),
                    });
                }
                acc.unwrap_or_else(|| self.emit("v", f(f64::INFINITY)))
            }
            Solid::Intersection(kids) => {
                let mut acc: Option<String> = None;
                for k in kids {
                    let c = self.solid(k, p);
                    acc = Some(match acc {
                        None => c,
                        Some(a) => self.emit("v", format!("max({a}, {c})")),
                    });
                }
                acc.unwrap_or_else(|| self.emit("v", f(f64::INFINITY)))
            }
            Solid::Difference(d) => {
                let a = self.solid(&d.0, p);
                let b = self.solid(&d.1, p);
                self.emit("v", format!("max({a}, -{b})"))
            }
        }
    }

    fn shape(&mut self, s: &Shape2, q: &str) -> String {
        match s {
            Shape2::Hull(h) => {
                let p = self.emit("p", format!("vec3<f32>({q}, 0.0)"));
                self.hull(&h.convex, &p)
            }
            Shape2::Empty => self.emit("d", f(f64::INFINITY)),
            Shape2::Circle { r } => self.emit("d", format!("length({q}) - {}", f(*r))),
            Shape2::Rect { half } => self.emit("d", format!("isc_rect({q}, {})", v2(*half))),
            Shape2::Polygon(p) => {
                let edges: Vec<[V2; 2]> = p.edges().map(|(a, b)| [a, b]).collect();
                let fun = self.edges_fn(&edges);
                self.emit("d", format!("{fun}({q})"))
            }
            Shape2::Edges(e) => {
                let fun = self.edges_fn(&e.edges);
                self.emit("d", format!("{fun}({q})"))
            }
            Shape2::Outline(o) if o.pieces.is_empty() => self.emit("d", f(f64::INFINITY)),
            Shape2::Outline(o) => {
                let fun = self.outline_fn(o);
                self.emit("d", format!("{fun}({q})"))
            }
            Shape2::Transform(t) => {
                let r = self.emit("q", format!("{} * {q} + {}", mat2(&t.to_child), v2(t.to_child.t)));
                let c = self.shape(&t.child, &r);
                self.emit("d", format!("{c} / {}", f(t.norm)))
            }
            Shape2::Union(u) => {
                let mut acc: Option<String> = None;
                for (k, b) in u.kids.iter().zip(&u.boxes) {
                    let c = self.shape(k, q);
                    let w = self.emit("d", format!("max({c}, isc_aabb2({q}, {}, {}))", v2(b.min), v2(b.max)));
                    acc = Some(match acc {
                        None => w,
                        Some(a) => self.emit("d", format!("min({a}, {w})")),
                    });
                }
                acc.unwrap_or_else(|| self.emit("d", f(f64::INFINITY)))
            }
            Shape2::Intersection(kids) => {
                let mut acc: Option<String> = None;
                for k in kids {
                    let c = self.shape(k, q);
                    acc = Some(match acc {
                        None => c,
                        Some(a) => self.emit("d", format!("max({a}, {c})")),
                    });
                }
                acc.unwrap_or_else(|| self.emit("d", f(f64::INFINITY)))
            }
            Shape2::Difference(d) => {
                let a = self.shape(&d.0, q);
                let b = self.shape(&d.1, q);
                self.emit("d", format!("max({a}, -{b})"))
            }
        }
    }

    /// A 2D shape as a function of its own, `fn isc_plane_N(q: vec2<f32>) -> f32`, for the
    /// sweeps that read it at points of their own (a partial revolve reads it three times).
    fn shape_fn(&mut self, s: &Shape2) -> String {
        let outer = std::mem::take(&mut self.body);
        let d = self.shape(s, "q");
        let body = std::mem::replace(&mut self.body, outer);
        self.tables += 1;
        let fun = format!("isc_plane_{}", self.tables);
        let _ = write!(self.globals, "\nfn {fun}(q: vec2<f32>) -> f32 {{\n{body}    return {d};\n}}\n");
        fun
    }

    /// A helical sweep's field as a function of the point in its frame
    /// (isc_field::helix::HelixMap::inner): the profile read in each end's plane, then in the
    /// copies outward from the one nearest the profile's middle height until a copy's slab of
    /// heights reaches the best value so far, as on the CPU.
    fn helix_fn(&mut self, h: &HelixSweep) -> String {
        let plane = self.shape_fn(&h.field);
        let m = &h.map;
        self.tables += 1;
        let fun = format!("isc_helix_{}", self.tables);
        let _ = write!(
            self.globals,
            "
fn {fun}(q: vec3<f32>) -> f32 {{
    let h0 = vec4<f32>({}, {}, {}, {});
    let h1 = vec4<f32>({}, {}, {}, {});
    let h = isc_helix_at(q, h0, h1, {});
    let c0 = isc_helix_cap({plane}(h.c0.xy), h.c0.z);
    let c1 = isc_helix_cap({plane}(h.c1.xy), h.c1.z);
    var best = min(c0, c1);
    var din = {far};
    for (var k = max(h.k0, 0); k <= h.kmax; k++) {{
        let z = h.z0 - f32(k) * h0.x;
        let bd = max(h1.z - z, z - h1.w);
        if (bd >= best) {{
            if (k > h.k0) {{
                break;
            }}
            continue;
        }}
        let v = max({plane}(vec2<f32>(h.rho, z)), bd);
        din = min(din, v);
        best = min(best, v);
    }}
    for (var k = min(h.k0 - 1, h.kmax); k >= 0; k--) {{
        let z = h.z0 - f32(k) * h0.x;
        let bd = max(h1.z - z, z - h1.w);
        if (bd >= best) {{
            break;
        }}
        let v = max({plane}(vec2<f32>(h.rho, z)), bd);
        din = min(din, v);
        best = min(best, v);
    }}
    return isc_helix_end(h, din, c0, c1, h0, h1);
}}
",
            f(m.p),
            f(m.whole),
            f(m.rem),
            f(m.eps),
            f(m.rho_min),
            f(m.rho_max),
            f(m.zlo),
            f(m.zhi),
            f(m.grow),
            far = f(f64::INFINITY),
        );
        fun
    }

    fn edges_fn(&mut self, edges: &[[V2; 2]]) -> String {
        self.tables += 1;
        let (t, fun, n) = (format!("ISC_EDGES_{}", self.tables), format!("isc_edges_{}", self.tables), edges.len());
        let items: Vec<String> = edges.iter().map(|e| format!("vec4<f32>({}, {}, {}, {})", f(e[0].x), f(e[0].y), f(e[1].x), f(e[1].y))).collect();
        let _ = write!(
            self.globals,
            "\nvar<private> {t}: array<vec4<f32>, {n}> = array<vec4<f32>, {n}>(\n    {}\n);\n\nfn {fun}(q: vec2<f32>) -> f32 {{\n    var d = {far};\n    var inside = false;\n    for (var i = 0u; i < {n}u; i++) {{\n        let e = {t}[i];\n        d = min(d, isc_seg2(q, e.xy, e.zw));\n        if (isc_crosses(q, e.xy, e.zw)) {{ inside = !inside; }}\n    }}\n    return select(d, -d, inside);\n}}\n",
            items.join(",\n    "),
            far = f(f64::INFINITY),
        );
        fun
    }

    /// An outline's table and the function that reads it: the nearest piece (curves whose
    /// hull or disc is no nearer than the best so far skipped, as on the CPU) and the
    /// outline's fill rule.
    fn outline_fn(&mut self, o: &Outline) -> String {
        self.tables += 1;
        let (t, fun) = (format!("ISC_OUTLINE_{}", self.tables), format!("isc_outline_{}", self.tables));
        let (rows, [nl, nq, nc, na, ne]) = outline_rows(o);
        let n = rows.len();
        let items: Vec<String> = rows.iter().map(|r| format!("vec4<f32>({}, {}, {}, {})", f(r[0]), f(r[1]), f(r[2]), f(r[3]))).collect();
        let mut body = String::new();
        if nl > 0 {
            let _ = write!(body, "    for (var i = 0u; i < {nl}u; i++) {{
        let e = {t}[i];
        d = min(d, isc_seg2(q, e.xy, e.zw));
        crossings += isc_line_cross(q, e.xy, e.zw);
    }}
");
        }
        if nq > 0 {
            let _ = write!(body, "    for (var i = 0u; i < {nq}u; i++) {{
        let r0 = {t}[{nl}u + 2u * i];
        let r1 = {t}[{nl}u + 2u * i + 1u];
        d = isc_quad_near(q, r0.xy, r0.zw, r1.xy, d);
        crossings += isc_quad_cross(q, r0.xy, r0.zw, r1.xy);
    }}
");
        }
        if nc > 0 {
            let base = nl + 2 * nq;
            let _ = write!(body, "    for (var i = 0u; i < {nc}u; i++) {{
        let r0 = {t}[{base}u + 2u * i];
        let r1 = {t}[{base}u + 2u * i + 1u];
        d = isc_cubic_near(q, r0.xy, r0.zw, r1.xy, r1.zw, d);
        crossings += isc_cubic_cross(q, r0.xy, r0.zw, r1.xy, r1.zw);
    }}
");
        }
        for (count, base, near) in [(na, nl + 2 * nq + 2 * nc, "isc_arc_near"), (ne, nl + 2 * nq + 2 * nc + 4 * na, "isc_ellipse_near")] {
            if count > 0 {
                let _ = write!(body, "    for (var i = 0u; i < {count}u; i++) {{
        let r0 = {t}[{base}u + 4u * i];
        let r1 = {t}[{base}u + 4u * i + 1u];
        let r2 = {t}[{base}u + 4u * i + 2u];
        let r3 = {t}[{base}u + 4u * i + 3u];
        d = {near}(q, r0, r1, r2, r3, d);
        crossings += isc_conic_cross(q, r0, r1, r2, r3);
    }}
");
            }
        }
        let filled = match o.fill {
            Fill::NonZero => "crossings != 0",
            Fill::EvenOdd => "(crossings & 1) != 0",
        };
        let _ = write!(
            self.globals,
            "
var<private> {t}: array<vec4<f32>, {n}> = array<vec4<f32>, {n}>(
    {}
);

fn {fun}(q: vec2<f32>) -> f32 {{
    var d = {far};
    var crossings = 0;
{body}    return select(d, -d, {filled});
}}
",
            items.join(",
    "),
            far = f(f64::INFINITY),
        );
        fun
    }

    fn mesh_fn(&mut self, m: &Polyhedron) -> String {
        self.tables += 1;
        let (t, fun, n) = (format!("ISC_TRIS_{}", self.tables), format!("isc_mesh_{}", self.tables), m.tris.len());
        let items: Vec<String> = m.tris.iter().flat_map(|tri| tri.iter().map(|&i| v3(m.points[i as usize]))).collect();
        let _ = write!(
            self.globals,
            "\nvar<private> {t}: array<vec3<f32>, {}> = array<vec3<f32>, {}>(\n    {}\n);\n\nfn {fun}(p: vec3<f32>) -> f32 {{\n    var d2 = {far};\n    var w = 0.0;\n    for (var i = 0u; i < {n}u; i++) {{\n        let a = {t}[3u * i];\n        let b = {t}[3u * i + 1u];\n        let c = {t}[3u * i + 2u];\n        let k = isc_tri_closest(p, a, b, c) - p;\n        d2 = min(d2, dot(k, k));\n        w += isc_solid_angle(p, a, b, c);\n    }}\n    let d = sqrt(d2);\n    return select(d, -d, abs(w / 12.566370614359172) > 0.5);\n}}\n",
            3 * n,
            3 * n,
            items.join(",\n    "),
            far = f(f64::INFINITY),
        );
        fun
    }
}

/// The model's WGSL module: the prelude, its tables, and `isc_field`.
pub fn generate(s: &Solid) -> String {
    generate_with_table(s).0
}

/// The model's WGSL module and its hulls' rows (`hull_rows`), which the module reads from a
/// storage buffer at `@group(0) @binding(2)` (`isc_hull_table`) when there are any: an
/// array in the module itself, indexed at run time, is copied whole into each invocation's
/// memory on some drivers, which made a hull's thousands of row reads take seconds.
pub fn generate_with_table(s: &Solid) -> (String, Vec<[f32; 4]>) {
    let mut g = Gen { globals: String::new(), body: String::new(), next: 0, tables: 0, hull_rows: Vec::new() };
    let v = g.solid(s, "p");
    let mut out = String::from("// Generated by ImpliSCAD from the field tree. Do not edit.\n");
    out.push_str(PRELUDE);
    out.push_str(OUTLINE_WGSL);
    out.push_str(SWEEP_WGSL);
    out.push_str(HULL_WGSL);
    let rows: Vec<[f32; 4]> = g.hull_rows.iter().map(|r| r.map(|x| x as f32)).collect();
    if rows.is_empty() {
        out.push_str("\nfn isc_hull_row(i: u32) -> vec4<f32> {\n    return vec4<f32>(0.0);\n}\n");
    } else {
        out.push_str("\n// The hulls' rows (isc_wgsl::hull_rows), bound by the caller.\n@group(0) @binding(2) var<storage, read> isc_hull_table: array<vec4<f32>>;\n\nfn isc_hull_row(i: u32) -> vec4<f32> {\n    return isc_hull_table[i];\n}\n");
    }
    out.push_str(&g.globals);
    let _ = write!(out, "\nfn isc_field(p: vec3<f32>) -> f32 {{\n{}    return {v};\n}}\n", g.body);
    (out, rows)
}


#[cfg(test)]
mod tests {
    use super::*;

    fn validate(src: &str) {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}\n{src}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
    }

    #[test]
    fn every_node_kind_validates() {
        let src = "difference() {
            cube(size = [10, 8, 6], center = false);
            multmatrix([[0.6, -0.8, 0, 5], [0.8, 0.6, 0, 4], [0, 0, 1, -1], [0, 0, 0, 1]]) {
                cylinder($fn = 6, h = 8, r1 = 2, r2 = 2, center = false);
                cylinder(h = 8, r1 = 2, r2 = 1, center = false);
                sphere($fn = 5, r = 1.5);
            }
            intersection() { sphere(r = 3); cube(size = 4, center = true); }
            rotate_extrude() { polygon(points = [[0, 0], [3, 0], [0, 4]]); }
            linear_extrude(height = 2) { difference() { circle(r = 3); square(size = [1, 1]); union() { circle(r = 0.2); square(0.1); } } }
        }";
        let m = isc_field::read(src, &isc_field::Options::default()).unwrap();
        validate(&generate(&m.solid));
    }

    #[test]
    fn sweeps_validate() {
        // Twists with and without scales, partial revolves of every kind, outlines both ways.
        let src = generate(&isc_field::sweep::specimen_solid());
        for f in ["isc_twist_pull(", "isc_wedge_side(", "fn isc_plane_"] {
            assert!(src.contains(f), "{f}");
        }
        validate(&src);
    }

    #[test]
    fn helices_validate() {
        // Springs of every kind and helical sweeps of polygons, circles, rectangles and
        // outlines, under maps and in a union; and a sweep of a boolean profile.
        let src = generate(&isc_field::helix::specimen_solid());
        for f in ["isc_spring(", "fn isc_helix_", "isc_helix_at(", "isc_helix_end("] {
            assert!(src.contains(f), "{f}");
        }
        validate(&src);
        let profile = isc_field::read("linear_extrude(height = 1) union() { square(size = [1, 1]); circle(r = 0.4); }", &isc_field::Options::default()).unwrap().solid;
        let Solid::Extrude { shape, .. } = profile else { panic!() };
        validate(&generate(&isc_field::helix::helix_sweep(*shape, 2.0, 1.5, 10.0, 500.0, true).unwrap()));
    }

    #[test]
    fn hulls_validate() {
        // Every kind of piece: spheres, boxes, cones, meshes, polygons, circles and outlines
        // laid flat and revolved through a wedge, and a 2D hull extruded.
        let s = isc_field::hull::specimen_solid();
        let src = generate(&s);
        assert!(src.contains("isc_hull(p"), "a solid hull");
        assert!(src.contains(", true)"), "a 2D hull");
        validate(&src);
        // The rows go to a buffer; with no hull there is none, and no binding.
        assert!(!generate_with_table(&s).1.is_empty());
        let none = generate_with_table(&isc_field::read("cube(size = 1);", &isc_field::Options::default()).unwrap().solid);
        assert!(none.1.is_empty() && !none.0.contains("@binding(2)"));
        validate(&none.0);
    }

    #[test]
    fn outlines_validate() {
        // Segments, quadratic and cubic pieces, circular and elliptical arcs, both fill
        // rules, under a union, a 2D and a 3D transform, an extrusion and a revolve; and an
        // empty outline.
        let s = isc_field::outline::specimen_solid();
        let src = generate(&s);
        for f in ["isc_quad_near", "isc_cubic_near", "isc_line_cross", "isc_arc_near", "isc_ellipse_near", "isc_conic_cross", "(crossings & 1) != 0", "select(d, -d, crossings != 0)"] {
            assert!(src.contains(f), "{f}");
        }
        validate(&src);
        let empty = Solid::Extrude { shape: Box::new(Shape2::Outline(Box::new(isc_field::solid::Outline::new(Vec::new())))), h: 1.0 };
        validate(&generate(&empty));
    }
}
