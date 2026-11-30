//! From OpenSCAD's evaluated CSG tree to the field tree.
//!
//! Circles, spheres, cylinders and revolves are exact: `$fa` and `$fs` are ignored, and so
//! is `$fn`, except that a small explicit `$fn` (3 to `Options::fn_polygon_max`) is read as
//! an intended polygon (a hex nut's `cylinder($fn = 6)`), built the way OpenSCAD builds it.

use isc_csg::{Call, Value};

use crate::geom::{Aabb2, Affine, Affine2, V2, V3};
use crate::solid::{Edges, Hull, Polygon, Polyhedron, Revolve, Sector, Shape2, Solid, Spring, Transform, Twist, Union};

#[derive(Clone, Debug)]
pub struct Options {
    /// The largest explicit `$fn` read as a polygon rather than a circle.
    pub fn_polygon_max: u32,
}

impl Default for Options {
    fn default() -> Options {
        Options { fn_polygon_max: 8 }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Error {
    pub line: usize,
    pub message: String,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for Error {}

/// The lowered model.
#[derive(Clone, Debug)]
pub struct Model {
    pub solid: Solid,
    pub notes: Vec<String>,
}

enum Lowered {
    Empty,
    S3(Solid),
    S2(Shape2),
}

struct Cx<'a> {
    opts: &'a Options,
    notes: Vec<String>,
}

fn err(c: &Call, message: impl Into<String>) -> Error {
    Error { line: c.line, message: format!("{}(): {}", c.name, message.into()) }
}

/// Operations OpenSCAD has that v0 does not read yet, with where they are planned.
const PLANNED: &[(&str, &str)] = &[
    ("offset", "v1: 2D offsets need the exact distance of a boolean result"),
    ("projection", "v1"),
    ("surface", "v1: height maps as polyhedra"),
    ("roof", "not planned yet"),
    ("fill", "not planned yet"),
];

/// Lowers a .csg file's top-level calls.
pub fn lower(calls: &[Call], opts: &Options) -> Result<Model, Error> {
    let mut cx = Cx { opts, notes: Vec::new() };
    // The root modifier: the first call marked `!` is the whole design.
    let roots = match find_root(calls) {
        Some(c) => {
            cx.notes.push(format!("line {}: the root modifier '!' makes {}() the whole design", c.line, c.name));
            std::slice::from_ref(c)
        }
        None => calls,
    };
    let solid = match cx.group(roots, None)? {
        Lowered::Empty => Solid::Empty,
        Lowered::S3(s) => s,
        Lowered::S2(_) => {
            return Err(Error { line: roots.first().map_or(1, |c| c.line), message: "the design is 2D; extrude it (DXF and SVG output are not in v0)".into() });
        }
    };
    Ok(Model { solid, notes: cx.notes })
}

fn find_root(calls: &[Call]) -> Option<&Call> {
    for c in calls {
        if c.has('*') || c.has('%') {
            continue;
        }
        if c.has('!') {
            return Some(c);
        }
        if let Some(r) = find_root(&c.children) {
            return Some(r);
        }
    }
    None
}

fn num(c: &Call, name: &str, pos: usize, default: Option<f64>) -> Result<f64, Error> {
    match c.arg(name, pos) {
        Some(Value::Num(x)) if x.is_finite() => Ok(*x),
        Some(Value::Num(x)) => Err(err(c, format!("{name} = {x} is not finite"))),
        Some(Value::Undef) | None => default.ok_or_else(|| err(c, format!("{name} is missing"))),
        Some(v) => Err(err(c, format!("{name} = {v} is not a number"))),
    }
}

fn flag(c: &Call, name: &str, default: bool) -> bool {
    c.named(name).and_then(Value::as_bool).unwrap_or(default)
}

impl Cx<'_> {
    /// The fragments an explicit small `$fn` asks for, when it is read as a polygon.
    fn polygon_fn(&mut self, c: &Call) -> Option<usize> {
        let n = c.named("$fn")?.as_num()?;
        if n < 1.0 || n > self.opts.fn_polygon_max as f64 {
            return None;
        }
        let n = (n.floor() as usize).max(3);
        self.notes.push(format!("line {}: {}($fn = {n}) read as a {n}-sided polygon, as OpenSCAD draws it", c.line, c.name));
        Some(n)
    }

    /// The union of calls, as one node.
    fn group(&mut self, calls: &[Call], parent: Option<&Call>) -> Result<Lowered, Error> {
        let kids = self.kids(calls)?;
        self.union_of(kids, parent)
    }

    fn kids(&mut self, calls: &[Call]) -> Result<Vec<Lowered>, Error> {
        let mut out = Vec::new();
        for c in calls {
            if c.has('*') || c.has('%') {
                continue;
            }
            let l = self.call(c)?;
            if !matches!(l, Lowered::Empty) {
                out.push(l);
            }
        }
        Ok(out)
    }

    fn split(&self, kids: Vec<Lowered>, at: Option<&Call>) -> Result<Split, Error> {
        let mut s3 = Vec::new();
        let mut s2 = Vec::new();
        for k in kids {
            match k {
                Lowered::S3(s) => s3.push(s),
                Lowered::S2(s) => s2.push(s),
                Lowered::Empty => {}
            }
        }
        match (s3.is_empty(), s2.is_empty()) {
            (true, true) => Ok(Split::Empty),
            (false, true) => Ok(Split::S3(s3)),
            (true, false) => Ok(Split::S2(s2)),
            (false, false) => Err(Error { line: at.map_or(1, |c| c.line), message: format!("{}2D and 3D children mixed", at.map_or(String::new(), |c| format!("{}(): ", c.name))) }),
        }
    }

    fn union_of(&mut self, kids: Vec<Lowered>, at: Option<&Call>) -> Result<Lowered, Error> {
        Ok(match self.split(kids, at)? {
            Split::Empty => Lowered::Empty,
            Split::S3(v) => Lowered::S3(union3(v)),
            Split::S2(v) => Lowered::S2(union2(v)),
        })
    }

    fn call(&mut self, c: &Call) -> Result<Lowered, Error> {
        match c.name.as_str() {
            "group" | "union" | "render" | "color" => self.group(&c.children, Some(c)),
            // The hull of the children's union (hull.rs).
            "hull" => {
                let kids = self.kids(&c.children)?;
                Ok(match self.split(kids, Some(c))? {
                    Split::Empty => Lowered::Empty,
                    Split::S3(v) => Hull::of_solid(union3(v)).map_err(|m| err(c, m))?.map_or(Lowered::Empty, |h| Lowered::S3(Solid::Hull(Box::new(h)))),
                    Split::S2(v) => Hull::of_shape(union2(v)).map_err(|m| err(c, m))?.map_or(Lowered::Empty, |h| Lowered::S2(Shape2::Hull(Box::new(h)))),
                })
            }
            // The sum of the children, each a union of convex pieces (hull/minkowski.rs).
            "minkowski" => {
                let kids = self.kids(&c.children)?;
                Ok(match self.split(kids, Some(c))? {
                    Split::Empty => Lowered::Empty,
                    Split::S3(mut v) if v.len() == 1 => Lowered::S3(v.pop().expect("one")),
                    Split::S2(mut v) if v.len() == 1 => Lowered::S2(v.pop().expect("one")),
                    Split::S3(v) => match crate::hull::sum_solids(v).map_err(|m| err(c, m))? {
                        Solid::Empty => Lowered::Empty,
                        s => Lowered::S3(s),
                    },
                    Split::S2(v) => match crate::hull::sum_shapes(v).map_err(|m| err(c, m))? {
                        Shape2::Empty => Lowered::Empty,
                        s => Lowered::S2(s),
                    },
                })
            }
            "difference" | "intersection" => {
                let kids = self.kids_keep_first(c)?;
                let inter = c.name == "intersection";
                Ok(match self.split(kids, Some(c))? {
                    Split::Empty => Lowered::Empty,
                    Split::S3(mut v) => {
                        if v.len() == 1 {
                            Lowered::S3(v.pop().unwrap())
                        } else if inter {
                            Lowered::S3(Solid::Intersection(v))
                        } else {
                            let first = v.remove(0);
                            Lowered::S3(Solid::Difference(Box::new((first, union3(v)))))
                        }
                    }
                    Split::S2(mut v) => {
                        if v.len() == 1 {
                            Lowered::S2(v.pop().unwrap())
                        } else if inter {
                            Lowered::S2(Shape2::Intersection(v))
                        } else {
                            let first = v.remove(0);
                            Lowered::S2(Shape2::Difference(Box::new((first, union2(v)))))
                        }
                    }
                })
            }
            "multmatrix" => {
                let m = matrix(c)?;
                let inner = self.group(&c.children, Some(c))?;
                Ok(match inner {
                    Lowered::Empty => Lowered::Empty,
                    Lowered::S3(s) => match transform3(s, m) {
                        Some(s) => Lowered::S3(s),
                        None => {
                            self.notes.push(format!("line {}: a singular multmatrix flattens its children to nothing", c.line));
                            Lowered::Empty
                        }
                    },
                    Lowered::S2(s) => {
                        let m2 = Affine2 { m: [[m.m[0][0], m.m[0][1]], [m.m[1][0], m.m[1][1]]], t: V2::new(m.t.x, m.t.y) };
                        match transform2(s, m2) {
                            Some(s) => Lowered::S2(s),
                            None => Lowered::Empty,
                        }
                    }
                })
            }
            "cube" => {
                let size = match c.arg("size", 0) {
                    Some(Value::Num(s)) => V3::new(*s, *s, *s),
                    Some(v @ Value::Vec(_)) => {
                        let n = v.as_nums().filter(|n| n.len() == 3).ok_or_else(|| err(c, format!("size = {v} is not three numbers")))?;
                        V3::new(n[0], n[1], n[2])
                    }
                    None | Some(Value::Undef) => V3::new(1.0, 1.0, 1.0),
                    Some(v) => return Err(err(c, format!("size = {v}"))),
                };
                if !(size.x > 0.0 && size.y > 0.0 && size.z > 0.0) {
                    return Ok(Lowered::Empty);
                }
                let half = size * 0.5;
                let s = Solid::Cuboid { half };
                Ok(Lowered::S3(if flag(c, "center", false) { s } else { translate3(s, half) }))
            }
            "sphere" => {
                let r = match c.named("d") {
                    Some(Value::Num(d)) => d / 2.0,
                    _ => num(c, "r", 0, Some(1.0))?,
                };
                if r <= 0.0 {
                    return Ok(Lowered::Empty);
                }
                if let Some(n) = self.polygon_fn(c) {
                    let rings = n.div_ceil(2).max(1);
                    let rows: Vec<(f64, f64)> = (0..rings)
                        .map(|i| {
                            let phi = std::f64::consts::PI * (i as f64 + 0.5) / rings as f64;
                            (r * phi.sin(), r * phi.cos())
                        })
                        .collect();
                    return Ok(Lowered::S3(ring_solid(n, &rows)));
                }
                Ok(Lowered::S3(Solid::Sphere { r }))
            }
            "cylinder" => {
                let h = num(c, "h", 0, Some(1.0))?;
                let r = num(c, "r", usize::MAX, Some(1.0))?;
                let r1 = num(c, "r1", 1, Some(r))?;
                let r2 = num(c, "r2", 2, Some(r))?;
                if h <= 0.0 || r1 < 0.0 || r2 < 0.0 || (r1 == 0.0 && r2 == 0.0) {
                    return Ok(Lowered::Empty);
                }
                let s = if let Some(n) = self.polygon_fn(c) {
                    if r1 == r2 {
                        Solid::Extrude { shape: Box::new(regular_polygon(n, r1)), h }
                    } else {
                        ring_solid(n, &[(r2, h), (r1, 0.0)])
                    }
                } else {
                    Solid::Frustum { h, r1, r2 }
                };
                Ok(Lowered::S3(if flag(c, "center", false) { translate3(s, V3::new(0.0, 0.0, -h / 2.0)) } else { s }))
            }
            "polyhedron" => {
                let pts = c.arg("points", 0).and_then(Value::as_vec).ok_or_else(|| err(c, "points is missing"))?;
                let points: Vec<V3> = pts
                    .iter()
                    .map(|p| p.as_nums().filter(|n| n.len() == 3).map(|n| V3::new(n[0], n[1], n[2])).ok_or_else(|| err(c, format!("point {p} is not three numbers"))))
                    .collect::<Result<_, _>>()?;
                let faces = c.named("faces").or_else(|| c.named("triangles")).or_else(|| c.arg("faces", 1)).and_then(Value::as_vec).ok_or_else(|| err(c, "faces is missing"))?;
                let mut tris = Vec::new();
                for f in faces {
                    let idx = f.as_nums().ok_or_else(|| err(c, format!("face {f} is not a list of indices")))?;
                    let idx: Vec<u32> = idx
                        .iter()
                        .map(|&i| if i >= 0.0 && (i as usize) < points.len() && i.fract() == 0.0 { Ok(i as u32) } else { Err(err(c, format!("face index {i} is out of range"))) })
                        .collect::<Result<_, _>>()?;
                    // A fan: exact for the planar convex faces OpenSCAD writes; a
                    // non-convex face would need its own triangulation.
                    for k in 1..idx.len().saturating_sub(1) {
                        tris.push([idx[0], idx[k], idx[k + 1]]);
                    }
                }
                if tris.is_empty() {
                    return Ok(Lowered::Empty);
                }
                Ok(Lowered::S3(Solid::Polyhedron(Box::new(Polyhedron::new(points, tris)))))
            }
            "circle" => {
                let r = match c.named("d") {
                    Some(Value::Num(d)) => d / 2.0,
                    _ => num(c, "r", 0, Some(1.0))?,
                };
                if r <= 0.0 {
                    return Ok(Lowered::Empty);
                }
                if let Some(n) = self.polygon_fn(c) {
                    return Ok(Lowered::S2(regular_polygon(n, r)));
                }
                Ok(Lowered::S2(Shape2::Circle { r }))
            }
            "square" => {
                let size = match c.arg("size", 0) {
                    Some(Value::Num(s)) => V2::new(*s, *s),
                    Some(v @ Value::Vec(_)) => {
                        let n = v.as_nums().filter(|n| n.len() == 2).ok_or_else(|| err(c, format!("size = {v} is not two numbers")))?;
                        V2::new(n[0], n[1])
                    }
                    None | Some(Value::Undef) => V2::new(1.0, 1.0),
                    Some(v) => return Err(err(c, format!("size = {v}"))),
                };
                if !(size.x > 0.0 && size.y > 0.0) {
                    return Ok(Lowered::Empty);
                }
                let half = size * 0.5;
                let s = Shape2::Rect { half };
                Ok(Lowered::S2(if flag(c, "center", false) { s } else { translate2(s, half) }))
            }
            "polygon" => {
                let pts = c.arg("points", 0).and_then(Value::as_vec).ok_or_else(|| err(c, "points is missing"))?;
                let points: Vec<V2> = pts
                    .iter()
                    .map(|p| p.as_nums().filter(|n| n.len() == 2).map(|n| V2::new(n[0], n[1])).ok_or_else(|| err(c, format!("point {p} is not two numbers"))))
                    .collect::<Result<_, _>>()?;
                let paths = match c.arg("paths", 1) {
                    None | Some(Value::Undef) => vec![(0..points.len()).collect()],
                    Some(v) => {
                        let ps = v.as_vec().ok_or_else(|| err(c, format!("paths = {v}")))?;
                        ps.iter()
                            .map(|p| {
                                let idx = p.as_nums().ok_or_else(|| err(c, format!("path {p}")))?;
                                idx.iter().map(|&i| if i >= 0.0 && (i as usize) < points.len() && i.fract() == 0.0 { Ok(i as usize) } else { Err(err(c, format!("path index {i} is out of range"))) }).collect()
                            })
                            .collect::<Result<Vec<Vec<usize>>, Error>>()?
                    }
                };
                let paths: Vec<Vec<usize>> = paths.into_iter().filter(|p| p.len() >= 3).collect();
                if paths.is_empty() {
                    return Ok(Lowered::Empty);
                }
                Ok(Lowered::S2(polygon(points, paths)))
            }
            "text" => {
                // The font's own curves, laid out as OpenSCAD lays them out (`text.rs`).
                let laid = crate::text::layout_call(c).map_err(|m| err(c, m))?;
                for n in &laid.notes {
                    self.notes.push(format!("line {}: text(): {n}", c.line));
                }
                Ok(match laid.outline {
                    Some(o) => Lowered::S2(Shape2::Outline(Box::new(o))),
                    None => Lowered::Empty,
                })
            }
            "import" => {
                // DXF as exact outlines, STL, OFF and OBJ as polyhedra (`import.rs`).
                Ok(match crate::import::import(c, &mut self.notes).map_err(|m| err(c, m))? {
                    crate::import::Imported::Empty => Lowered::Empty,
                    crate::import::Imported::Flat(s) => Lowered::S2(s),
                    crate::import::Imported::Solid(s) => Lowered::S3(s),
                })
            }
            "linear_extrude" => {
                // OpenSCAD's rules (LinearExtrudeNode.cc): the extrusion runs along v
                // (normalized when a height is given) times the height, and a z extent at or
                // below 0 makes nothing; scale components below 0 read as 0. Without a twist
                // or a scale it is a prism (exact); with them, sweep.rs's bound.
                let h = num(c, "height", 0, Some(100.0))?;
                let v = match c.named("v") {
                    None | Some(Value::Undef) => None,
                    Some(v) => Some(v.as_nums().filter(|n| n.len() == 3).map(|n| V3::new(n[0], n[1], n[2])).ok_or_else(|| err(c, format!("v = {v}")))?),
                };
                let hv = match v {
                    None => V3::new(0.0, 0.0, h),
                    Some(v) if matches!(c.arg("height", 0), Some(Value::Num(_))) => {
                        let n = v.len();
                        let u = if n > 0.0 { V3::new(v.x / n, v.y / n, v.z / n) } else { v };
                        u * h
                    }
                    Some(v) => v,
                };
                let twist = num(c, "twist", usize::MAX, Some(0.0))?;
                let scale = match c.named("scale") {
                    None | Some(Value::Undef) => V2::new(1.0, 1.0),
                    Some(Value::Num(s)) => V2::new(*s, *s),
                    Some(v) => v.as_nums().filter(|n| n.len() == 2).map(|n| V2::new(n[0], n[1])).ok_or_else(|| err(c, format!("scale = {v}")))?,
                };
                if !(scale.x.is_finite() && scale.y.is_finite()) {
                    return Err(err(c, format!("scale = [{}, {}] is not finite", scale.x, scale.y)));
                }
                let scale = V2::new(scale.x.max(0.0), scale.y.max(0.0));
                if hv.z <= 0.0 {
                    return Ok(Lowered::Empty);
                }
                let shape = match self.group(&c.children, Some(c))? {
                    Lowered::Empty => return Ok(Lowered::Empty),
                    Lowered::S2(s) => s,
                    Lowered::S3(_) => return Err(err(c, "children are 3D; linear_extrude takes 2D children")),
                };
                let hz = hv.z;
                let s = if twist == 0.0 && scale == V2::new(1.0, 1.0) {
                    Solid::Extrude { shape: Box::new(shape), h: hz }
                } else {
                    Solid::Twist(Box::new(Twist::new(shape, hz, twist, scale).map_err(|m| err(c, m))?))
                };
                let center = flag(c, "center", false);
                if hv.x == 0.0 && hv.y == 0.0 {
                    return Ok(Lowered::S3(if center { translate3(s, V3::new(0.0, 0.0, -hz / 2.0)) } else { s }));
                }
                // Along a slanted v, the slice at height z moves by z (vx, vy) / vz: a shear
                // of the upright solid (a bound, as any non-similar map).
                let shear = Affine { m: [[1.0, 0.0, hv.x / hz], [0.0, 1.0, hv.y / hz], [0.0, 0.0, 1.0]], t: if center { hv * -0.5 } else { V3::ZERO } };
                Ok(Lowered::S3(transform3(s, shear).expect("a shear is invertible")))
            }
            "rotate_extrude" => {
                // OpenSCAD's rules (RotateExtrudeNode.cc): with an angle the sweep starts at
                // 0, without one it is a full turn from 180, and `start` overrides either; an
                // angle at or below -360 or above 360 is a full turn, and 0 makes nothing.
                let has_angle = matches!(c.named("angle"), Some(Value::Num(_)));
                let mut angle = num(c, "angle", usize::MAX, Some(360.0))?;
                if angle <= -360.0 || angle > 360.0 {
                    angle = 360.0;
                }
                let start = num(c, "start", usize::MAX, Some(if has_angle { 0.0 } else { 180.0 }))?;
                if angle == 0.0 {
                    return Ok(Lowered::Empty);
                }
                let shape = match self.group(&c.children, Some(c))? {
                    Lowered::Empty => return Ok(Lowered::Empty),
                    Lowered::S2(s) => s,
                    Lowered::S3(_) => return Err(err(c, "children are 3D; rotate_extrude takes 2D children")),
                };
                Ok(Lowered::S3(if angle == 360.0 { revolve(shape) } else { sector(shape, start, angle) }.map_err(|m| err(c, m))?))
            }
            "spring" => {
                // ImpliSCAD's own module (isc-scad's extensions.rs writes it normalized): a
                // round wire along a helix starting at angle `start` on height 0, rising
                // |pitch| a turn (left-handed where pitch < 0); `center` centers the helix in
                // z. Exact (helix.rs).
                let r = num(c, "r", 0, None)?;
                let wire = num(c, "wire_r", 1, None)?;
                let pitch = num(c, "pitch", 2, None)?;
                let turns = num(c, "turns", 3, None)?;
                let start = num(c, "start", 4, Some(0.0))?;
                let s = Solid::Spring(Box::new(Spring::new(r, wire, pitch, turns, start).map_err(|m| err(c, m))?));
                Ok(Lowered::S3(if flag(c, "center", false) { translate3(s, V3::new(0.0, 0.0, -pitch.abs() * turns / 2.0)) } else { s }))
            }
            "resize" => {
                let newsize = match c.arg("newsize", 0) {
                    Some(v @ Value::Vec(_)) => {
                        let mut n = v.as_nums().ok_or_else(|| err(c, format!("newsize = {v}")))?;
                        n.resize(3, 0.0);
                        [n[0], n[1], n[2]]
                    }
                    Some(Value::Num(x)) => [*x, *x, *x],
                    _ => [0.0; 3],
                };
                let flag_of = |v: &Value| match v {
                    Value::Bool(b) => *b,
                    Value::Num(x) => *x != 0.0,
                    _ => false,
                };
                let auto = match c.arg("auto", 1) {
                    Some(Value::Vec(v)) => {
                        let mut a: Vec<bool> = v.iter().map(flag_of).collect();
                        a.resize(3, false);
                        [a[0], a[1], a[2]]
                    }
                    Some(v) => [flag_of(v); 3],
                    None => [false; 3],
                };
                let inner = self.group(&c.children, Some(c))?;
                let (probe, dims) = match &inner {
                    Lowered::Empty => return Ok(Lowered::Empty),
                    Lowered::S3(s) => (s.clone(), 3),
                    Lowered::S2(s) => (Solid::Extrude { shape: Box::new(s.clone()), h: 1.0 }, 2),
                };
                let rough = probe.bounds();
                let tol = rough.size().max_comp() / 256.0;
                let (tight, certified) = crate::bounds::tight_report(&probe, tol).map_err(|m| err(c, m))?;
                let size = tight.size();
                let size = [size.x, size.y, size.z];
                // OpenSCAD's rule: each axis asked for takes its new size; an axis not
                // asked for keeps its size, or with `auto` takes the scale of the largest
                // axis asked for. In 2D only x and y count.
                let mut maxdim = 0;
                for i in 1..dims {
                    if newsize[i] > newsize[maxdim] {
                        maxdim = i;
                    }
                }
                let mut scale = [1.0; 3];
                for i in 0..dims {
                    if newsize[i] > 0.0 {
                        if size[i] <= 0.0 {
                            return Err(err(c, format!("the child has no extent along axis {i} to resize")));
                        }
                        scale[i] = newsize[i] / size[i];
                    }
                }
                let autoscale = scale[maxdim];
                for i in 0..dims {
                    if auto[i] && newsize[i] <= 0.0 {
                        scale[i] = autoscale;
                    }
                }
                self.notes.push(if certified {
                    format!("line {}: resize() measured its child (faces a cut shaped: certified to {tol:.1e} mm, then climbed to the surface)", c.line)
                } else {
                    format!("line {}: resize() measured its child by climbing to the surface; a flat face a cut left was not certified to {tol:.1e} mm", c.line)
                });
                Ok(match inner {
                    Lowered::S3(s) => Lowered::S3(transform3(s, Affine { m: [[scale[0], 0.0, 0.0], [0.0, scale[1], 0.0], [0.0, 0.0, scale[2]]], t: V3::ZERO }).ok_or_else(|| err(c, "a zero scale"))?),
                    Lowered::S2(s) => Lowered::S2(transform2(s, Affine2 { m: [[scale[0], 0.0], [0.0, scale[1]]], t: V2::new(0.0, 0.0) }).ok_or_else(|| err(c, "a zero scale"))?),
                    Lowered::Empty => Lowered::Empty,
                })
            }
            name => {
                if let Some((_, plan)) = PLANNED.iter().find(|(n, _)| *n == name) {
                    Err(err(c, format!("not in v0 ({plan})")))
                } else {
                    Err(err(c, "unknown module (is this OpenSCAD's .csg output?)"))
                }
            }
        }
    }

    /// Children of a difference or intersection: an empty first child empties a
    /// difference, so it is kept as a marker.
    fn kids_keep_first(&mut self, c: &Call) -> Result<Vec<Lowered>, Error> {
        let live: Vec<&Call> = c.children.iter().filter(|k| !k.has('*') && !k.has('%')).collect();
        let mut out = Vec::new();
        for (i, k) in live.iter().enumerate() {
            let l = self.call(k)?;
            if matches!(l, Lowered::Empty) {
                if i == 0 || c.name == "intersection" {
                    return Ok(Vec::new());
                }
                continue;
            }
            out.push(l);
        }
        Ok(out)
    }
}

enum Split {
    Empty,
    S3(Vec<Solid>),
    S2(Vec<Shape2>),
}

fn union3(mut v: Vec<Solid>) -> Solid {
    if v.len() == 1 {
        return v.pop().unwrap();
    }
    let boxes = v.iter().map(Solid::bounds).collect();
    Solid::Union(Box::new(Union::of3(v, boxes)))
}

fn union2(mut v: Vec<Shape2>) -> Shape2 {
    if v.len() == 1 {
        return v.pop().unwrap();
    }
    let boxes = v.iter().map(Shape2::bounds).collect();
    Shape2::Union(Box::new(Union::of2(v, boxes)))
}

fn matrix(c: &Call) -> Result<Affine, Error> {
    let rows = c.arg("m", 0).and_then(Value::as_vec).ok_or_else(|| err(c, "m is missing"))?;
    let rows: Vec<Vec<f64>> = rows.iter().map(|r| r.as_nums().filter(|r| r.len() == 4)).collect::<Option<_>>().ok_or_else(|| err(c, "m is not rows of four numbers"))?;
    if rows.len() < 3 || rows.iter().flatten().any(|x| !x.is_finite()) {
        return Err(err(c, "m is not a finite 3 x 4 or 4 x 4 matrix"));
    }
    if rows.len() == 4 && rows[3] != [0.0, 0.0, 0.0, 1.0] {
        return Err(err(c, "a projective multmatrix (last row not 0 0 0 1) is not supported"));
    }
    Ok(Affine { m: [[rows[0][0], rows[0][1], rows[0][2]], [rows[1][0], rows[1][1], rows[1][2]], [rows[2][0], rows[2][1], rows[2][2]]], t: V3::new(rows[0][3], rows[1][3], rows[2][3]) })
}

fn translate3(s: Solid, t: V3) -> Solid {
    transform3(s, Affine { t, ..Affine::IDENTITY }).unwrap()
}

fn translate2(s: Shape2, t: V2) -> Shape2 {
    transform2(s, Affine2 { m: [[1.0, 0.0], [0.0, 1.0]], t }).unwrap()
}

/// The solid seen through `m`, folding into a child transform or into a mesh's points
/// (exact for any affine map). None for a singular map.
pub fn transform3(s: Solid, m: Affine) -> Option<Solid> {
    if m == Affine::IDENTITY {
        return Some(s);
    }
    m.inverse()?;
    Some(match s {
        Solid::Empty => Solid::Empty,
        Solid::Polyhedron(p) => Solid::Polyhedron(Box::new(Polyhedron::new(p.points.iter().map(|&q| m.apply(q)).collect(), p.tris))),
        Solid::Transform(t) => {
            let to_parent = t.to_parent.then(&m);
            return finish3(t.child, to_parent);
        }
        other => return finish3(other, m),
    })
}

fn finish3(child: Solid, to_parent: Affine) -> Option<Solid> {
    if to_parent == Affine::IDENTITY {
        return Some(child);
    }
    let to_child = to_parent.inverse()?;
    Some(Solid::Transform(Box::new(Transform { norm: to_child.norm(), to_child, to_parent, child })))
}

pub fn transform2(s: Shape2, m: Affine2) -> Option<Shape2> {
    if m == (Affine2 { m: [[1.0, 0.0], [0.0, 1.0]], t: V2::new(0.0, 0.0) }) {
        return Some(s);
    }
    m.inverse()?;
    Some(match s {
        Shape2::Empty => Shape2::Empty,
        Shape2::Polygon(p) => polygon(p.points.iter().map(|&q| m.apply(q)).collect(), p.paths),
        Shape2::Edges(e) => edges(e.edges.iter().map(|e| [m.apply(e[0]), m.apply(e[1])]).collect()),
        // Mapped exactly under any map, so the field stays exact (`Piece::map`): Bezier
        // curves by their control points, an arc as an arc under a similarity and as an
        // elliptical arc otherwise, an elliptical arc with its axes recomputed.
        Shape2::Outline(o) => Shape2::Outline(Box::new(o.map(&m))),
        Shape2::Transform(t) => {
            let to_parent = Affine2 {
                m: [
                    [m.m[0][0] * t.to_parent.m[0][0] + m.m[0][1] * t.to_parent.m[1][0], m.m[0][0] * t.to_parent.m[0][1] + m.m[0][1] * t.to_parent.m[1][1]],
                    [m.m[1][0] * t.to_parent.m[0][0] + m.m[1][1] * t.to_parent.m[1][0], m.m[1][0] * t.to_parent.m[0][1] + m.m[1][1] * t.to_parent.m[1][1]],
                ],
                t: m.apply(t.to_parent.t),
            };
            return finish2(t.child, to_parent);
        }
        other => return finish2(other, m),
    })
}

fn finish2(child: Shape2, to_parent: Affine2) -> Option<Shape2> {
    let to_child = to_parent.inverse()?;
    Some(Shape2::Transform(Box::new(Transform { norm: to_child.norm(), to_child, to_parent, child })))
}

pub fn polygon(points: Vec<V2>, paths: Vec<Vec<usize>>) -> Shape2 {
    let bounds = paths.iter().flatten().fold(Aabb2::EMPTY, |b, &i| b.add_point(points[i]));
    Shape2::Polygon(Box::new(Polygon { points, paths, bounds }))
}

fn edges(edges: Vec<[V2; 2]>) -> Shape2 {
    let bounds = edges.iter().fold(Aabb2::EMPTY, |b, e| b.add_point(e[0]).add_point(e[1]));
    Shape2::Edges(Box::new(Edges { edges, bounds }))
}

/// OpenSCAD's n-gon of a circle: vertices at 360 i / n degrees.
fn regular_polygon(n: usize, r: f64) -> Shape2 {
    let pts = (0..n).map(|i| {
        let a = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
        V2::new(r * a.cos(), r * a.sin())
    });
    polygon(pts.collect(), vec![(0..n).collect()])
}

/// A closed mesh of n-gon rings (radius, z), top to bottom, capped at both ends; a ring
/// of radius 0 is one point.
fn ring_solid(n: usize, rings: &[(f64, f64)]) -> Solid {
    let mut points = Vec::new();
    let mut starts = Vec::new();
    for &(r, z) in rings {
        starts.push(points.len() as u32);
        if r == 0.0 {
            points.push(V3::new(0.0, 0.0, z));
        } else {
            for i in 0..n {
                let a = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
                points.push(V3::new(r * a.cos(), r * a.sin(), z));
            }
        }
    }
    let size = |k: usize| if rings[k].0 == 0.0 { 1 } else { n };
    let at = |k: usize, i: usize| starts[k] + (i % size(k)) as u32;
    let mut tris = Vec::new();
    for k in 0..rings.len() - 1 {
        for i in 0..n {
            let (a, b, c, d) = (at(k, i), at(k, i + 1), at(k + 1, i + 1), at(k + 1, i));
            if a != b {
                tris.push([a, b, c]);
            }
            if c != d {
                tris.push([a, c, d]);
            }
        }
    }
    for (k, top) in [(0, true), (rings.len() - 1, false)] {
        if size(k) == n {
            for i in 1..n - 1 {
                let (b, c) = (at(k, i), at(k, i + 1));
                tris.push(if top { [at(k, 0), c, b] } else { [at(k, 0), b, c] });
            }
        }
    }
    Solid::Polyhedron(Box::new(Polyhedron::new(points, tris)))
}

/// A revolve, with its field made exact for polygons that touch the axis.
pub(crate) fn revolve(shape: Shape2) -> Result<Solid, String> {
    let b = shape.bounds();
    let shape = if b.max.x <= 0.0 {
        // All on the negative side: OpenSCAD revolves its mirror image.
        transform2(shape, Affine2 { m: [[-1.0, 0.0], [0.0, 1.0]], t: V2::new(0.0, 0.0) }).unwrap()
    } else if b.min.x < 0.0 {
        return Err("the 2D shape crosses the axis (x < 0 and x > 0); OpenSCAD refuses that too".into());
    } else {
        shape
    };
    let b = shape.bounds();
    let (field, exact) = match (as_polygon(&shape), b.min.x == 0.0) {
        (Some(p), true) => {
            // The pieces on the axis are not boundary in 3D. Dropping them and adding the
            // mirror image of the rest gives the boundary of the shape united with its
            // mirror, whose distance at (rho, z), rho >= 0, is the 3D distance.
            let mut es = Vec::new();
            for (a, c) in p.edges() {
                if a.x == 0.0 && c.x == 0.0 {
                    continue;
                }
                es.push([a, c]);
                es.push([V2::new(-a.x, a.y), V2::new(-c.x, c.y)]);
            }
            (edges(es), true)
        }
        (_, touches) => (shape.clone(), shape.exact() && !touches),
    };
    Ok(Solid::Revolve(Box::new(Revolve { shape, field, exact })))
}

/// A partial revolve (sweep.rs), its shape on the positive side. OpenSCAD puts a point
/// (x, z) at (x cos a, x sin a, z), so a shape on the negative side lands half a turn on: it
/// is mirrored and its start moved by 180 degrees.
pub(crate) fn sector(shape: Shape2, start: f64, angle: f64) -> Result<Solid, String> {
    let b = shape.bounds();
    let (shape, start) = if b.max.x <= 0.0 {
        (transform2(shape, Affine2 { m: [[-1.0, 0.0], [0.0, 1.0]], t: V2::new(0.0, 0.0) }).unwrap(), start + 180.0)
    } else if b.min.x < 0.0 {
        return Err("the 2D shape crosses the axis (x < 0 and x > 0); OpenSCAD refuses that too".into());
    } else {
        (shape, start)
    };
    Ok(Solid::Sector(Box::new(Sector::new(shape, start, angle))))
}

/// A polygon or rectangle under any affine maps, as one polygon (exact: an affine map
/// takes a polygon's edges to edges).
fn as_polygon(s: &Shape2) -> Option<Polygon> {
    match s {
        Shape2::Polygon(p) => Some((**p).clone()),
        Shape2::Rect { half } => {
            let (x, y) = (half.x, half.y);
            Some(Polygon { points: vec![V2::new(-x, -y), V2::new(x, -y), V2::new(x, y), V2::new(-x, y)], paths: vec![vec![0, 1, 2, 3]], bounds: s.bounds() })
        }
        Shape2::Transform(t) => {
            let p = as_polygon(&t.child)?;
            let points: Vec<V2> = p.points.iter().map(|&q| t.to_parent.apply(q)).collect();
            let bounds = points.iter().fold(Aabb2::EMPTY, |b, &q| b.add_point(q));
            Some(Polygon { points, paths: p.paths, bounds })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(src: &str) -> Model {
        lower(&isc_csg::parse(src).unwrap(), &Options::default()).unwrap()
    }

    #[test]
    fn cube_and_hole() {
        let m = model(
            "difference() {
                cube(size = [10, 10, 10], center = false);
                multmatrix([[1, 0, 0, 5], [0, 1, 0, 5], [0, 0, 1, -1], [0, 0, 0, 1]]) {
                    cylinder($fn = 0, $fa = 12, $fs = 2, h = 12, r1 = 2, r2 = 2, center = false);
                }
            }",
        );
        let s = &m.solid;
        assert!((s.sd(V3::new(5.0, 5.0, 5.0)) - 2.0).abs() < 1e-14);
        assert!((s.sd(V3::new(1.0, 5.0, 5.0)) + 1.0).abs() < 1e-14);
        assert!((s.sd(V3::new(-3.0, 5.0, 5.0)) - 3.0).abs() < 1e-14);
        assert!(!s.exact());
        let b = s.bounds();
        assert_eq!((b.min, b.max), (V3::ZERO, V3::new(10.0, 10.0, 10.0)));
    }

    #[test]
    fn hex_nut_is_a_polygon() {
        let m = model("cylinder($fn = 6, $fa = 12, $fs = 2, h = 3, r1 = 5, r2 = 5, center = false);");
        // Across flats of a hexagon of circumradius 5: 5 cos 30.
        let flat = 5.0 * (std::f64::consts::PI / 6.0).cos();
        let p = V3::new(0.0, flat + 1.0, 1.5);
        assert!((m.solid.sd(p) - 1.0).abs() < 1e-12);
        assert_eq!(m.notes.len(), 1);
        let round = model("cylinder($fn = 64, h = 3, r1 = 5, r2 = 5, center = false);");
        assert!((round.solid.sd(V3::new(0.0, 6.0, 1.5)) - 1.0).abs() < 1e-14);
    }

    #[test]
    fn low_fn_sphere_and_cone_are_closed() {
        for src in ["sphere($fn = 6, r = 2);", "cylinder($fn = 5, h = 2, r1 = 1, r2 = 0, center = true);", "cylinder($fn = 7, h = 2, r1 = 1, r2 = 2);"] {
            let m = model(src);
            assert!(m.solid.sd(V3::new(0.0, 0.0, 0.5)) < 0.0, "{src}");
            assert!(m.solid.sd(V3::new(0.0, 0.0, 9.0)) > 0.0, "{src}");
            assert!(m.solid.sd(V3::new(9.0, 0.0, 0.0)) > 0.0, "{src}");
        }
    }

    #[test]
    fn revolved_square_is_exact_on_the_axis_side() {
        // A cylinder of radius 2 and height 4 as a revolved square touching the axis.
        let m = model("rotate_extrude(angle = 360, convexity = 2) { square(size = [2, 4], center = false); }");
        assert!(m.solid.exact());
        // On the axis, mid height: 2 from the side, 2 from the caps.
        assert!((m.solid.sd(V3::new(0.0, 0.0, 2.0)) + 2.0).abs() < 1e-14);
        assert!((m.solid.sd(V3::new(0.0, 0.0, 1.0)) + 1.0).abs() < 1e-14);
        assert!((m.solid.sd(V3::new(0.5, 0.0, 2.0)) + 1.5).abs() < 1e-14);
        let f = Solid::Frustum { h: 4.0, r1: 2.0, r2: 2.0 };
        for i in 0..100 {
            let p = V3::new((i as f64 * 0.37).sin() * 3.0, (i as f64 * 0.91).cos() * 3.0, i as f64 * 0.07 - 1.0);
            assert!((m.solid.sd(p) - f.sd(p)).abs() < 1e-12, "{p:?}");
        }
    }

    #[test]
    fn torus() {
        let m = model("rotate_extrude() { multmatrix([[1, 0, 0, 5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) { circle(r = 1); } }");
        assert!(m.solid.exact());
        assert!((m.solid.sd(V3::new(0.0, 5.0, 0.0)) + 1.0).abs() < 1e-14);
        assert!((m.solid.sd(V3::ZERO) - 4.0).abs() < 1e-14);
    }

    #[test]
    fn modifiers() {
        let m = model("union() { cube(size = 1); %sphere(r = 5); *sphere(r = 5); }");
        assert!(m.solid.sd(V3::new(3.0, 0.5, 0.5)) > 1.9);
        let m = model("union() { cube(size = 1); !multmatrix([[1, 0, 0, 10], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) sphere(r = 1); }");
        assert!(m.solid.sd(V3::new(10.0, 0.0, 0.0)) < 0.0);
        assert!(m.solid.sd(V3::new(0.5, 0.5, 0.5)) > 0.0);
        let m = model("difference() { %cube(size = 1); sphere(r = 1); cube(size = 9); }");
        // '%' removes the first child, so the sphere is the base.
        assert!(m.solid.sd(V3::new(-0.5, -0.5, -0.5)) < 0.0);
    }

    #[test]
    fn unsupported_is_named() {
        let e = lower(&isc_csg::parse("group() {\n projection() { sphere(r = 1); }\n}").unwrap(), &Options::default()).unwrap_err();
        assert_eq!(e.line, 2);
        assert!(e.message.contains("projection") && e.message.contains("v1"), "{e}");
    }

    #[test]
    fn resize_follows_openscad() {
        // x to 20 (a scale of 2), y follows x by auto, z untouched.
        let m = model("resize(newsize = [20,0,0], auto = [0,1,0], convexity = 2) { sphere(r = 5); }");
        let b = crate::bounds::tight(&m.solid, 0.05).unwrap();
        assert!((b.size().x - 20.0).abs() < 1e-7 && (b.size().y - 20.0).abs() < 1e-7 && (b.size().z - 10.0).abs() < 1e-7, "{b:?}");
        // The extent is the solid's, not its operands' boxes: a sphere cut in half.
        let m = model("resize(newsize = [0,0,10]) difference() { sphere(r = 5); multmatrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 2.5], [0, 0, 0, 1]]) cube(size = 10, center = true); }");
        let b = crate::bounds::tight(&m.solid, 0.05).unwrap();
        // What is left is the cap below z = -2.5: 2.5 high, widest where it was cut.
        assert!((b.size().z - 10.0).abs() < 1e-7 && (b.size().x - 2.0 * 18.75f64.sqrt()).abs() < 1e-7, "{b:?}");
        // 2D.
        let m = model("linear_extrude(height = 1) resize(newsize = [8, 0], auto = true) circle(r = 1);");
        let b = crate::bounds::tight(&m.solid, 0.05).unwrap();
        assert!((b.size().y - 8.0).abs() < 1e-7, "{b:?}");
    }

    #[test]
    fn nonuniform_scale_is_a_bound() {
        let m = model("multmatrix([[3, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) sphere(r = 1);");
        assert!(!m.solid.exact());
        // The ellipsoid's true distance from (0, 2, 0) is 1; the bound reads less.
        let v = m.solid.sd(V3::new(0.0, 2.0, 0.0));
        assert!(v > 0.0 && v <= 1.0);
    }
}
