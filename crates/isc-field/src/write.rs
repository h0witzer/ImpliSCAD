//! The field tree written back as canonical CSG text: ImpliSCAD's field file.
//!
//! The file is the lowered tree (every `$fn` already decided, every transform folded) in
//! the same grammar OpenSCAD writes, so OpenSCAD itself opens it, and reading it back
//! gives the same field bit for bit. ImpliSCAD's own modules (`spring`) are written as
//! themselves; a file holding one opens in ImpliSCAD only.

use isc_csg::{Arg, Call, Value};

use crate::geom::{Affine, Affine2};
use crate::solid::{Shape2, Solid};

fn call(name: &str, args: Vec<(&str, Value)>, children: Vec<Call>) -> Call {
    Call { name: name.into(), modifiers: Vec::new(), args: args.into_iter().map(|(n, value)| Arg { name: Some(n.into()), value }).collect(), children, line: 0 }
}

fn n(x: f64) -> Value {
    Value::Num(x)
}

fn nums(v: &[f64]) -> Value {
    Value::Vec(v.iter().map(|&x| n(x)).collect())
}

fn matrix3(m: &Affine) -> Value {
    Value::Vec(vec![
        nums(&[m.m[0][0], m.m[0][1], m.m[0][2], m.t.x]),
        nums(&[m.m[1][0], m.m[1][1], m.m[1][2], m.t.y]),
        nums(&[m.m[2][0], m.m[2][1], m.m[2][2], m.t.z]),
        nums(&[0.0, 0.0, 0.0, 1.0]),
    ])
}

fn matrix2(m: &Affine2) -> Value {
    Value::Vec(vec![nums(&[m.m[0][0], m.m[0][1], 0.0, m.t.x]), nums(&[m.m[1][0], m.m[1][1], 0.0, m.t.y]), nums(&[0.0, 0.0, 1.0, 0.0]), nums(&[0.0, 0.0, 0.0, 1.0])])
}

/// Flattens a union's operands into the children of the call that holds them.
fn operands3(s: &Solid) -> Result<Vec<Call>, String> {
    match s {
        Solid::Union(u) => u.kids.iter().map(solid).collect(),
        other => Ok(vec![solid(other)?]),
    }
}

fn operands2(s: &Shape2) -> Result<Vec<Call>, String> {
    match s {
        Shape2::Union(u) => u.kids.iter().map(shape).collect(),
        other => Ok(vec![shape(other)?]),
    }
}

/// The solid as a call, or why it has none (a node OpenSCAD's grammar cannot state).
pub fn solid(s: &Solid) -> Result<Call, String> {
    Ok(match s {
        Solid::Empty => call("group", vec![], vec![]),
        Solid::Sphere { r } => call("sphere", vec![("r", n(*r))], vec![]),
        Solid::Cuboid { half } => call("cube", vec![("size", nums(&[2.0 * half.x, 2.0 * half.y, 2.0 * half.z])), ("center", Value::Bool(true))], vec![]),
        Solid::Frustum { h, r1, r2 } => call("cylinder", vec![("h", n(*h)), ("r1", n(*r1)), ("r2", n(*r2)), ("center", Value::Bool(false))], vec![]),
        Solid::Extrude { shape: s2, h } => call("linear_extrude", vec![("height", n(*h)), ("center", Value::Bool(false))], vec![shape(s2)?]),
        Solid::Revolve(r) => call("rotate_extrude", vec![("angle", n(360.0))], vec![shape(&r.shape)?]),
        // The numbers as read, so the field reads back bit for bit (sweep.rs derives the rest).
        Solid::Twist(t) => call(
            "linear_extrude",
            vec![("height", n(t.h)), ("center", Value::Bool(false)), ("twist", n(t.twist)), ("scale", nums(&[t.scale.x, t.scale.y]))],
            vec![shape(&t.shape)?],
        ),
        Solid::Sector(s) => call("rotate_extrude", vec![("angle", n(s.angle)), ("start", n(s.start))], vec![shape(&s.shape)?]),
        // ImpliSCAD's own module, not OpenSCAD's: OpenSCAD cannot open a field file holding
        // one. The numbers as read, so it reads back bit for bit.
        Solid::Spring(s) => call(
            "spring",
            vec![("r", n(s.r)), ("wire_r", n(s.wire)), ("pitch", n(s.pitch)), ("turns", n(s.turns)), ("start", n(s.start)), ("center", Value::Bool(false))],
            vec![],
        ),
        // No source module reaches a helical sweep yet (it is built from Rust; library calls
        // such as BOSL2's spiral_sweep are to map onto it), so there is nothing to write.
        Solid::Helix(_) => return Err("the field file cannot hold a helical sweep: no source module states one yet".into()),
        Solid::Polyhedron(m) => call(
            "polyhedron",
            vec![
                ("points", Value::Vec(m.points.iter().map(|p| nums(&[p.x, p.y, p.z])).collect())),
                ("faces", Value::Vec(m.tris.iter().map(|t| nums(&[t[0] as f64, t[1] as f64, t[2] as f64])).collect())),
            ],
            vec![],
        ),
        // A sum's child is its operands' convex pieces, one each (`hull::sum_solids`).
        Solid::Hull(h) => call(if h.convex.is_sum() { "minkowski" } else { "hull" }, vec![], operands3(&h.child)?),
        Solid::Transform(t) => call("multmatrix", vec![("m", matrix3(&t.to_parent))], vec![solid(&t.child)?]),
        Solid::Union(u) => call("union", vec![], u.kids.iter().map(solid).collect::<Result<_, _>>()?),
        Solid::Intersection(k) => call("intersection", vec![], k.iter().map(solid).collect::<Result<_, _>>()?),
        Solid::Difference(d) => {
            let mut kids = vec![solid(&d.0)?];
            kids.extend(operands3(&d.1)?);
            call("difference", vec![], kids)
        }
    })
}

pub fn shape(s: &Shape2) -> Result<Call, String> {
    Ok(match s {
        Shape2::Empty => call("group", vec![], vec![]),
        Shape2::Circle { r } => call("circle", vec![("r", n(*r))], vec![]),
        Shape2::Rect { half } => call("square", vec![("size", nums(&[2.0 * half.x, 2.0 * half.y])), ("center", Value::Bool(true))], vec![]),
        Shape2::Polygon(p) => call(
            "polygon",
            vec![
                ("points", Value::Vec(p.points.iter().map(|q| nums(&[q.x, q.y])).collect())),
                ("paths", Value::Vec(p.paths.iter().map(|path| Value::Vec(path.iter().map(|&i| n(i as f64)).collect())).collect())),
            ],
            vec![],
        ),
        // Edges exist only inside a revolve's field, which writes its shape instead.
        Shape2::Edges(_) => unreachable!("edge sets are never written"),
        // OpenSCAD's grammar has no curve: a glyph's Bezier pieces could be written only as
        // a polygon through points sampled on them, which is a different shape, and the
        // field file must read back to the same field bit for bit. So it is an error.
        Shape2::Outline(_) => return Err("the field file cannot hold text outlines: OpenSCAD's CSG grammar has no curves, and writing them as polygons would change the shape".into()),
        Shape2::Hull(h) => call(if h.convex.is_sum() { "minkowski" } else { "hull" }, vec![], operands2(&h.child)?),
        Shape2::Transform(t) => call("multmatrix", vec![("m", matrix2(&t.to_parent))], vec![shape(&t.child)?]),
        Shape2::Union(u) => call("union", vec![], u.kids.iter().map(shape).collect::<Result<_, _>>()?),
        Shape2::Intersection(k) => call("intersection", vec![], k.iter().map(shape).collect::<Result<_, _>>()?),
        Shape2::Difference(d) => {
            let mut kids = vec![shape(&d.0)?];
            kids.extend(operands2(&d.1)?);
            call("difference", vec![], kids)
        }
    })
}

/// The field file's text, or why the model has none.
pub fn field_file(s: &Solid, source: &str) -> Result<String, String> {
    let body = isc_csg::write(&[solid(s)?]);
    let opens = if own_modules(s) { "It uses ImpliSCAD's own modules (spring): only ImpliSCAD opens it." } else { "OpenSCAD opens this file too." };
    Ok(format!("// ImpliSCAD field file v0, lowered from {source}
// Every circle is exact; $fn has been decided. {opens}
{body}"))
}

/// Whether the tree holds a node only ImpliSCAD's own modules write.
fn own_modules(s: &Solid) -> bool {
    match s {
        Solid::Spring(_) | Solid::Helix(_) => true,
        Solid::Transform(t) => own_modules(&t.child),
        Solid::Hull(h) => own_modules(&h.child),
        Solid::Union(u) => u.kids.iter().any(own_modules),
        Solid::Intersection(k) => k.iter().any(own_modules),
        Solid::Difference(d) => own_modules(&d.0) || own_modules(&d.1),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use crate::geom::V3;
    use crate::lower::{lower, Options};

    #[test]
    fn round_trip_is_bitwise() {
        let src = "difference() {
            cube(size = [10, 8, 6], center = false);
            multmatrix([[0.6, -0.8, 0, 5], [0.8, 0.6, 0, 4], [0, 0, 1, -1], [0, 0, 0, 1]]) {
                cylinder($fn = 6, h = 8, r1 = 2, r2 = 2, center = false);
                multmatrix([[2, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 3], [0, 0, 0, 1]]) sphere(r = 1.5);
            }
            rotate_extrude() { polygon(points = [[0, 0], [3, 0], [0, 4]]); }
            linear_extrude(height = 2) { difference() { circle(r = 3); square(size = [1, 1]); } }
        }";
        let a = lower(&isc_csg::parse(src).unwrap(), &Options::default()).unwrap().solid;
        let text = super::field_file(&a, "test").unwrap();
        let b = lower(&isc_csg::parse(&text).unwrap(), &Options::default()).unwrap().solid;
        for i in 0..500 {
            let p = V3::new((i as f64 * 0.731).sin() * 8.0 + 5.0, (i as f64 * 0.377).cos() * 7.0 + 4.0, (i as f64 * 0.191).sin() * 5.0 + 3.0);
            assert_eq!(a.sd(p).to_bits(), b.sd(p).to_bits(), "at {p:?}\n{text}");
        }
    }

    #[test]
    fn outlines_are_an_error() {
        use crate::geom::V2;
        use crate::solid::{Outline, Piece, Shape2, Solid};
        let o = Outline::new(vec![Piece::Quad([V2::new(0.0, 0.0), V2::new(1.0, 2.0), V2::new(2.0, 0.0)]), Piece::Line([V2::new(2.0, 0.0), V2::new(0.0, 0.0)])]);
        let s = Solid::Extrude { shape: Box::new(Shape2::Outline(Box::new(o))), h: 1.0 };
        let e = super::field_file(&s, "test").unwrap_err();
        assert!(e.contains("text outlines"), "{e}");
    }
}
