//! `import()`: files read into the tree.
//!
//! - **DXF** (through `isc_dxf`, which reads and joins the drawing as OpenSCAD does) is an
//!   `Outline` of exact segments, circular arcs and elliptical arcs under the even-odd rule
//!   (OpenSCAD fills an import by that rule), where OpenSCAD draws the curves as polygons
//!   of `$fn`, `$fa` and `$fs`. `layer`, `origin`, `scale` and `center` are applied as
//!   OpenSCAD applies them.
//! - **STL** (ASCII and binary), **OFF** and **OBJ** are polyhedra: the files' points and
//!   faces as OpenSCAD reads them (STL and OBJ points that repeat exactly are one point;
//!   OFF's are kept as listed), each face in its file's order, a polygon cut into
//!   triangles in its plane. `center` moves the box's centre to the origin.
//!
//! What OpenSCAD reports as an error while reading is an error here too, in its words;
//! its warnings are notes. SVG, 3MF and NEF3 are not read yet.

use isc_csg::{Call, Value};

use crate::geom::{Aabb, Affine2, V2, V3};
use crate::solid::{Fill, Outline, Piece, Polyhedron, Shape2, Solid};

/// What an import makes.
pub enum Imported {
    Empty,
    Flat(Shape2),
    Solid(Solid),
}

/// A polyhedral surface as a file lists it: points, and faces as indices into them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shell {
    pub points: Vec<V3>,
    pub faces: Vec<Vec<u32>>,
}

/// Lowers an `import(...)` call as OpenSCAD's .csg writes it: `file` relative to the
/// directory OpenSCAD (or ImpliSCAD's evaluator) ran in, which is this process's current
/// directory. Notes go to `notes`.
pub fn import(c: &Call, notes: &mut Vec<String>) -> Result<Imported, String> {
    let file = match c.arg("file", 0) {
        Some(Value::Str(s)) => s.clone(),
        _ => String::new(),
    };
    let ext = std::path::Path::new(&file).extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let mut note = |m: String| notes.push(format!("line {}: import(): {m}", c.line));
    let center = c.named("center").and_then(Value::as_bool).unwrap_or(false);
    match ext.as_str() {
        "dxf" => dxf(c, &file, center, &mut note),
        "stl" | "off" | "obj" => {
            let bytes = std::fs::read(&file).map_err(|_| format!("Can't open import file '{file}'"))?;
            let (shell, warnings) = match ext.as_str() {
                "stl" => read_stl(&bytes, &file)?,
                "off" => read_off(&bytes, &file)?,
                _ => read_obj(&bytes, &file)?,
            };
            warnings.into_iter().for_each(&mut note);
            Ok(solid(shell, center))
        }
        "svg" => Err(format!("SVG import is not supported yet ('{file}')")),
        "3mf" => Err(format!("3MF import is not supported yet ('{file}')")),
        "nef3" => Err(format!("NEF3 import is not supported ('{file}': CGAL's exact polyhedra)")),
        _ => Err(format!("Unsupported file format while trying to import file '{file}'")),
    }
}

// ---- DXF ------------------------------------------------------------------------------

fn dxf(c: &Call, file: &str, center: bool, note: &mut impl FnMut(String)) -> Result<Imported, String> {
    let layer = match c.named("layer") {
        Some(Value::Str(s)) => Some(s.as_str()),
        _ => None,
    };
    let origin = c.named("origin").and_then(Value::as_nums).filter(|v| v.len() == 2 && v.iter().all(|x| x.is_finite())).map_or(isc_dxf::P2::ZERO, |v| isc_dxf::P2::new(v[0], v[1]));
    let scale = c.named("scale").and_then(Value::as_num).filter(|s| *s > 0.0).unwrap_or(1.0);
    let d = isc_dxf::read_file(std::path::Path::new(file), file, &isc_dxf::Options { layer, origin, scale })?;
    for w in d.warnings.iter().chain(&d.notes) {
        note(w.clone());
    }
    let mut pieces = Vec::new();
    let (mut open, mut flat, mut gap) = (0, 0, 0.0f64);
    for l in &d.loops {
        if l.is_flat() {
            flat += 1;
            continue;
        }
        if l.open {
            open += 1;
        }
        if l.cuts_curve() {
            note("a path passes a point where more than two pieces meet and does not come back to its start; OpenSCAD drops a point of a curve there to close it, which here closes with a segment".into());
        }
        let (contour, g) = contour(&l.contour());
        gap = gap.max(g);
        pieces.extend(contour);
    }
    if open > 0 {
        note(format!("{open} open path(s) closed with a straight segment, as OpenSCAD closes them"));
    }
    if flat > 0 {
        note(format!("{flat} path(s) enclosing nothing (a lone line, say) left out, as OpenSCAD's fill leaves them"));
    }
    if gap > 0.0 {
        note(format!("pieces whose ends OpenSCAD's 1/1024 grid joins were joined where they lie (gaps up to {gap:.1e})"));
    }
    if pieces.is_empty() {
        return Ok(Imported::Empty);
    }
    let mut o = Outline::with_fill(pieces, Fill::EvenOdd);
    if center {
        let mid = V2::new(0.5 * (o.bounds.min.x + o.bounds.max.x), 0.5 * (o.bounds.min.y + o.bounds.max.y));
        o = o.map(&Affine2 { m: [[1.0, 0.0], [0.0, 1.0]], t: V2::new(-mid.x, -mid.y) });
    }
    Ok(Imported::Flat(Shape2::Outline(Box::new(o))))
}

fn v2(p: isc_dxf::P2) -> V2 {
    V2::new(p.x, p.y)
}

/// A DXF piece as an outline piece. An elliptical arc is put in the form the outline
/// takes (0 < ratio <= 1); None for one with no minor axis, which encloses nothing.
fn piece(p: &isc_dxf::Piece) -> Option<Piece> {
    use std::f64::consts::FRAC_PI_2;
    Some(match *p {
        isc_dxf::Piece::Line { a, b } => Piece::Line([v2(a), v2(b)]),
        isc_dxf::Piece::Arc { c, r, a0, a1 } => Piece::Arc { c: v2(c), r, a0, a1 },
        isc_dxf::Piece::Ellipse { c, major, ratio, t0, t1 } => {
            let (mut major, mut ratio, mut t0, mut t1) = (major, ratio, t0, t1);
            if ratio < 0.0 {
                // c + M cos t - |r| M' sin t: the parameter runs the other way.
                (ratio, t0, t1) = (-ratio, -t0, -t1);
            }
            if ratio > 1.0 {
                // The minor axis is the longer: c + M cos t + N sin t = c + N cos s - M sin s
                // with s = t - pi/2, and -M is N turned +90 degrees, scaled by 1/ratio.
                (major, ratio, t0, t1) = (major.perp() * ratio, 1.0 / ratio, t0 - FRAC_PI_2, t1 - FRAC_PI_2);
            }
            if ratio == 0.0 || !ratio.is_finite() {
                return None;
            }
            Piece::Ellipse { c: v2(c), major: v2(major), ratio, t0, t1 }
        }
    })
}

/// A contour's pieces, joined exactly: a segment takes its end from the curve it meets
/// (as the curve computes it) or from the segment before it; two curves whose ends lie
/// apart by more than their rounding are joined by a segment. Segments of no length are
/// dropped. Returns the pieces and the largest gap closed.
fn contour(c: &[isc_dxf::Piece]) -> (Vec<Piece>, f64) {
    let mut out: Vec<Piece> = c.iter().filter_map(piece).collect();
    let n = out.len();
    let mut gap = 0.0f64;
    let mut bridges = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        let (e, s) = (out[i].end(), out[j].start());
        if e == s {
            continue;
        }
        let d = (e - s).len();
        // Gaps at rounding (a segment's end against an arc's computed end) are not news.
        let seen = if d > 1e-9 * (1.0 + e.x.abs().max(e.y.abs())) { d } else { 0.0 };
        match (out[i], out[j]) {
            (_, Piece::Line([_, b])) => {
                gap = gap.max(seen);
                out[j] = Piece::Line([e, b]);
            }
            (Piece::Line([a, _]), _) => {
                gap = gap.max(seen);
                out[i] = Piece::Line([a, s]);
            }
            (p, q) => {
                if d > p.slack().max(q.slack()) {
                    gap = gap.max(seen);
                    bridges.push((i, Piece::Line([e, s])));
                }
            }
        }
    }
    for (i, b) in bridges.into_iter().rev() {
        out.insert(i + 1, b);
    }
    out.retain(|p| !matches!(p, Piece::Line([a, b]) if a == b));
    (out, gap)
}

// ---- Polyhedra ------------------------------------------------------------------------

fn solid(mut s: Shell, center: bool) -> Imported {
    if center && !s.points.is_empty() {
        let b = s.points.iter().fold(Aabb::EMPTY, |b, &p| b.add_point(p));
        let mid = b.center();
        for p in &mut s.points {
            *p = *p - mid;
        }
    }
    let mut tris = Vec::new();
    for f in &s.faces {
        tris.extend(triangles(&s.points, f));
    }
    if tris.is_empty() {
        return Imported::Empty;
    }
    Imported::Solid(Solid::Polyhedron(Box::new(Polyhedron::new(s.points, tris))))
}

/// A planar polygon face cut into triangles that keep its orientation: a convex face as a
/// fan, any other by clipping ears in its plane. Triangles that repeat a point are left
/// out (they bound nothing).
pub fn triangles(points: &[V3], f: &[u32]) -> Vec<[u32; 3]> {
    let mut out = Vec::new();
    let distinct = |t: &[u32; 3]| t[0] != t[1] && t[1] != t[2] && t[0] != t[2];
    if f.len() < 3 {
        return out;
    }
    let p = |i: u32| points[i as usize];
    // Newell's normal, and the polygon in the plane across its largest component.
    let mut nrm = V3::ZERO;
    for k in 0..f.len() {
        let (a, b) = (p(f[k]), p(f[(k + 1) % f.len()]));
        nrm = nrm + V3::new((a.y - b.y) * (a.z + b.z), (a.z - b.z) * (a.x + b.x), (a.x - b.x) * (a.y + b.y));
    }
    let ax = if nrm.x.abs() >= nrm.y.abs() && nrm.x.abs() >= nrm.z.abs() {
        0
    } else if nrm.y.abs() >= nrm.z.abs() {
        1
    } else {
        2
    };
    let sign = if nrm.get(ax) < 0.0 { -1.0 } else { 1.0 };
    let flat = |i: u32| {
        let q = p(i);
        match ax {
            0 => V2::new(q.y, q.z * sign),
            1 => V2::new(q.z, q.x * sign),
            _ => V2::new(q.x, q.y * sign),
        }
    };
    let turn = |a: V2, b: V2, c: V2| (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    let n = f.len();
    let convex = nrm.get(ax) != 0.0 && (0..n).all(|k| turn(flat(f[k]), flat(f[(k + 1) % n]), flat(f[(k + 2) % n])) >= 0.0);
    if convex || nrm.get(ax) == 0.0 {
        for k in 1..n - 1 {
            let t = [f[0], f[k], f[k + 1]];
            if distinct(&t) {
                out.push(t);
            }
        }
        return out;
    }
    let mut ring: Vec<u32> = f.to_vec();
    while ring.len() > 3 {
        let m = ring.len();
        let ear = (0..m).find(|&k| {
            let (a, b, c) = (flat(ring[(k + m - 1) % m]), flat(ring[k]), flat(ring[(k + 1) % m]));
            if turn(a, b, c) <= 0.0 {
                return false;
            }
            (0..m).filter(|&j| j != k && j != (k + m - 1) % m && j != (k + 1) % m).all(|j| {
                let q = flat(ring[j]);
                !(turn(a, b, q) >= 0.0 && turn(b, c, q) >= 0.0 && turn(c, a, q) >= 0.0)
            })
        });
        let Some(k) = ear else { break };
        let t = [ring[(k + m - 1) % m], ring[k], ring[(k + 1) % m]];
        if distinct(&t) {
            out.push(t);
        }
        ring.remove(k);
    }
    for k in 1..ring.len().saturating_sub(1) {
        let t = [ring[0], ring[k], ring[k + 1]];
        if distinct(&t) {
            out.push(t);
        }
    }
    out
}

/// Points that repeat exactly are one point (OpenSCAD's PolySetBuilder), and a face
/// skips a point equal to the one before it or to its first.
#[derive(Default)]
struct Builder {
    shell: Shell,
    index: std::collections::HashMap<[u64; 3], u32>,
    face: Vec<u32>,
}

impl Builder {
    fn point(&mut self, p: V3) -> u32 {
        // -0 and 0 are one value.
        let key = [p.x + 0.0, p.y + 0.0, p.z + 0.0].map(f64::to_bits);
        let next = self.shell.points.len() as u32;
        *self.index.entry(key).or_insert_with(|| {
            self.shell.points.push(p);
            next
        })
    }

    fn begin(&mut self) {
        self.end();
    }

    fn add(&mut self, i: u32) {
        if self.face.first().is_none_or(|&f| f != i) && self.face.last().is_none_or(|&l| l != i) {
            self.face.push(i);
        }
    }

    fn end(&mut self) {
        let f = std::mem::take(&mut self.face);
        if f.len() >= 3 {
            self.shell.faces.push(f);
        }
    }

    fn build(mut self) -> Shell {
        self.end();
        self.shell
    }
}

/// Lines as std::getline gives them, numbered from 1, with whether the stream reached its
/// end in reading each.
fn lines(bytes: &[u8]) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        match bytes[pos..].iter().position(|&b| b == b'\n') {
            Some(i) => {
                out.push((String::from_utf8_lossy(&bytes[pos..pos + i]).into_owned(), false));
                pos += i + 1;
            }
            None => {
                out.push((String::from_utf8_lossy(&bytes[pos..]).into_owned(), true));
                pos = bytes.len();
            }
        }
    }
    out
}

fn num(s: &str) -> Option<f64> {
    s.parse::<f64>().ok()
}

/// Reads an STL file, ASCII or binary (binary where its size is 84 bytes and 50 per facet
/// its header counts). Returns the surface and OpenSCAD's warnings.
pub fn read_stl(bytes: &[u8], file: &str) -> Result<(Shell, Vec<String>), String> {
    let mut b = Builder::default();
    // OpenSCAD reads the facet count at byte 80 first; a shorter file fails that read, and
    // the stream with it.
    if bytes.len() < 84 {
        return Err(format!("STL format not recognized in '{file}'."));
    }
    {
        let n = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if bytes.len() == 84 + 50 * n {
            for k in 0..n {
                let at = 84 + 50 * k;
                let f = |i: usize| f32::from_le_bytes([bytes[at + 4 * i], bytes[at + 4 * i + 1], bytes[at + 4 * i + 2], bytes[at + 4 * i + 3]]) as f64;
                b.begin();
                for v in 0..3 {
                    let p = b.point(V3::new(f(3 + 3 * v), f(4 + 3 * v), f(5 + 3 * v)));
                    b.add(p);
                }
            }
            return Ok((b.build(), Vec::new()));
        }
    }
    if !bytes.starts_with(b"solid") {
        return Err(format!("STL format not recognized in '{file}'."));
    }
    let err = |lineno: usize, what: &str, line: &str| format!("STL line {lineno}, {what} line '{line}' importing file '{file}'");
    let ls = lines(bytes);
    let mut i = 0;
    let mut v = [V3::ZERO; 3];
    let mut reached_end = false;
    let mut lineno = 1;
    let mut last = String::new();
    // The first line names the solid; the loop reads the rest.
    for (raw, _) in ls.iter().skip(1) {
        lineno += 1;
        let line = raw.trim();
        last = line.to_string();
        let word = |w: &str| line.starts_with(w);
        if line.is_empty() || word("solid") || word("facet") || word("endfacet") {
            continue;
        } else if line == "outer loop" {
            i = 0;
        } else if line == "endloop" {
            if i < 3 {
                return Err(err(lineno, "missing vertex", line));
            }
        } else if word("endsolid") {
            reached_end = true;
            break;
        } else if i >= 3 {
            return Err(err(lineno, "extra vertex", line));
        } else if let Some(rest) = line.strip_prefix("vertex").filter(|r| r.starts_with(char::is_whitespace)) {
            let w: Vec<&str> = rest.split_whitespace().collect();
            if w.len() == 3 {
                let xyz: Option<Vec<f64>> = w.iter().map(|s| num(s)).collect();
                let Some(xyz) = xyz else { return Err(err(lineno, "can't parse vertex", line)) };
                v[i] = V3::new(xyz[0], xyz[1], xyz[2]);
                i += 1;
                if i == 3 {
                    b.begin();
                    for p in v {
                        let k = b.point(p);
                        b.add(k);
                    }
                }
            }
        }
    }
    if !reached_end {
        // OpenSCAD counts one line more for the empty read that ends the file.
        return Err(err(lineno + usize::from(bytes.ends_with(b"\n")), "file incomplete", if bytes.ends_with(b"\n") { "" } else { &last }));
    }
    Ok((b.build(), Vec::new()))
}

/// Reads an OFF file (ASCII; the ST, C, N, 4 and n header prefixes as OpenSCAD reads
/// them, colours skipped). Points are kept as listed.
pub fn read_off(bytes: &[u8], file: &str) -> Result<(Shell, Vec<String>), String> {
    let ls = lines(bytes);
    let mut at = 0;
    let mut lineno = 0;
    let mut line = String::new();
    let mut eof = false;
    let err = |lineno: usize, what: &str, line: &str| format!("OFF File line {lineno}, {what} line '{line}' importing file '{file}'");
    // The next line with something left once comments are cut.
    let mut clean = |what: &str, lineno: &mut usize, line: &mut String, eof: &mut bool| -> Result<(), String> {
        loop {
            *lineno += 1;
            let (raw, hit_end) = match ls.get(at) {
                Some((l, e)) => (l.clone(), *e),
                None => (String::new(), true),
            };
            at += 1;
            *eof = hit_end;
            if raw.is_empty() && hit_end {
                *line = raw;
                return Err(err(*lineno, what, ""));
            }
            let mut l = raw.strip_suffix('\r').unwrap_or(&raw).to_string();
            if let Some(h) = l.find('#') {
                l.truncate(h);
            }
            *line = l.trim().to_string();
            if !line.is_empty() {
                return Ok(());
            }
        }
    };
    let words = |l: &str| l.split([' ', '\t']).filter(|w| !w.is_empty()).map(str::to_string).collect::<Vec<_>>();
    clean("bad header: end of file", &mut lineno, &mut line, &mut eof)?;
    // ^(ST)?(C)?(N)?(4)?(n)?OFF( BINARY)? *
    let mut dimension = 3u32;
    let mut has_ndim = false;
    {
        let mut rest = line.as_str();
        let mut take = |p: &str| -> bool {
            if let Some(r) = rest.strip_prefix(p) {
                rest = r;
                true
            } else {
                false
            }
        };
        let (_st, _c, _n) = (take("ST"), take("C"), take("N"));
        let four = take("4");
        let ndim = take("n");
        if take("OFF") {
            let binary = take(" BINARY");
            if binary {
                return Err(err(lineno, "binary OFF format not supported", &line));
            }
            if four {
                dimension = 4;
            }
            has_ndim = ndim;
            line = rest.trim_start_matches(' ').to_string();
        }
    }
    if has_ndim {
        line = line.trim_start().to_string();
        if line.is_empty() {
            clean("bad header: end of file", &mut lineno, &mut line, &mut eof)?;
        }
        let w = words(&line);
        if eof || w.is_empty() {
            return Err(err(lineno, "bad header: missing Ndim", &line));
        }
        let nd: u32 = w[0].parse().map_err(|_| err(lineno, "bad header: bad data for Ndim", &line))?;
        dimension = nd + dimension - 3;
        line = line[w[0].len()..].trim_start().to_string();
    }
    if dimension != 3 {
        return Err(err(lineno, &format!("unhandled vertex dimensions ({dimension})"), &line));
    }
    if line.is_empty() {
        clean("bad header: end of file", &mut lineno, &mut line, &mut eof)?;
    }
    let w = words(&line);
    if eof || w.len() < 3 {
        return Err(err(lineno, "bad header: missing data", &line));
    }
    // OpenSCAD reads the counts as unsigned long, 32 bits on Windows.
    let counts: Option<Vec<u64>> = w[..3].iter().map(|s| s.parse::<u32>().ok().map(u64::from)).collect();
    let Some(counts) = counts else { return Err(err(lineno, "bad header: bad data", &line)) };
    let (nv, nf) = (counts[0], counts[1]);
    if eof || nv < 1 || nf < 1 {
        return Err(err(lineno, "bad header: not enough data", &line));
    }
    let mut shell = Shell::default();
    let mut k = 0;
    while !eof && k < nv {
        k += 1;
        clean("reading vertices: end of file", &mut lineno, &mut line, &mut eof)?;
        let w = words(&line);
        if w.len() < 3 {
            return Err(err(lineno, "can't parse vertex: not enough data", &line));
        }
        let xyz: Option<Vec<f64>> = w[..3].iter().map(|s| num(s)).collect();
        let Some(xyz) = xyz else { return Err(err(lineno, "can't parse vertex: bad data", &line)) };
        shell.points.push(V3::new(xyz[0], xyz[1], xyz[2]));
    }
    let mut k = 0;
    while !eof && k < nf {
        k += 1;
        clean("reading faces: end of file", &mut lineno, &mut line, &mut eof)?;
        let w = words(&line);
        let bad = || err(lineno, "can't parse face: bad data", &line);
        let size: usize = w[0].parse().map_err(|_| bad())?;
        if w.len() - 1 < size {
            return Err(err(lineno, "can't parse face: missing indices", &line));
        }
        let mut face = Vec::with_capacity(size);
        for s in &w[1..=size] {
            let ind: i64 = s.parse::<i32>().map_err(|_| bad())? as i64;
            if ind >= 0 && (ind as usize) < shell.points.len() {
                face.push(ind as u32);
            } else {
                return Err(err(lineno, &format!("ignored bad face vertex index: {ind}"), &line));
            }
        }
        // Colours (r g b [a]) are read and not kept.
        if w.len() >= size + 4 {
            for s in w[size + 1..].iter().take(4) {
                if s.contains('.') {
                    if s.parse::<f32>().is_err() {
                        return Err(err(lineno, "Parse error", &line));
                    }
                } else if s.parse::<i32>().is_err() {
                    return Err(bad());
                }
            }
        }
        shell.faces.push(face);
    }
    Ok((shell, Vec::new()))
}

/// Reads an OBJ file: `v` points and `f` faces (1-based, negative from the end), the
/// rest skipped or warned about as OpenSCAD does.
pub fn read_obj(bytes: &[u8], file: &str) -> Result<(Shell, Vec<String>), String> {
    let mut b = Builder::default();
    let mut map: Vec<u32> = Vec::new();
    let mut warnings = Vec::new();
    for (k, (raw, _)) in lines(bytes).iter().enumerate() {
        let lineno = k + 1;
        let line = raw.trim();
        let err = |what: &str| format!("OBJ File line {lineno}, {what} line '{line}' importing file '{file}'");
        let key = |w: &str| line.strip_prefix(w).filter(|r| r.starts_with(char::is_whitespace)).map(str::trim_start);
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = key("v").filter(|r| r.split_whitespace().count() >= 3) {
            let w: Vec<&str> = rest.split_whitespace().take(3).collect();
            let xyz: Option<Vec<f64>> = w.iter().map(|s| num(s)).collect();
            let Some(xyz) = xyz else { return Err(err("can't parse vertex")) };
            map.push(b.point(V3::new(xyz[0], xyz[1], xyz[2])));
        } else if let Some(rest) = key("f") {
            b.begin();
            for word in rest.split([' ', '\t']).filter(|w| !w.is_empty()) {
                let first = word.split('/').next().unwrap_or("");
                let n = map.len() as i64;
                let mut ind: i64 = first.parse::<i32>().map_err(|_| err("can't parse face"))? as i64;
                if ind < 0 {
                    ind += n + 1;
                }
                if ind >= 1 && ind <= n {
                    b.add(map[ind as usize - 1]);
                } else {
                    warnings.push(format!("Index {first} out of range in file '{file}', line {lineno}"));
                }
            }
        } else if ["vt", "vn", "mtllib", "usemtl", "o", "s", "g"].iter().any(|p| line.starts_with(p)) {
        } else {
            warnings.push(format!("Unrecognized line '{line}' in file '{file}', line {lineno}"));
        }
    }
    Ok((b.build(), warnings))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stl_ascii_and_binary_agree() {
        let ascii = b"solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nfacet normal 0 0 1\nouter loop\nvertex 1 0 0\nvertex 1 1 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid t\n";
        let (a, _) = read_stl(ascii, "t.stl").unwrap();
        assert_eq!(a.points.len(), 4);
        assert_eq!(a.faces, vec![vec![0, 1, 2], vec![1, 3, 2]]);
        let mut bin = vec![0u8; 80];
        bin.extend(2u32.to_le_bytes());
        for t in [[[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]] {
            bin.extend([0u8; 12]);
            for p in t {
                for x in p {
                    bin.extend(x.to_le_bytes());
                }
            }
            bin.extend([0u8; 2]);
        }
        let (b, _) = read_stl(&bin, "t.stl").unwrap();
        assert_eq!(a, b);
        assert!(read_stl(b"hello", "t.stl").unwrap_err().contains("not recognized"));
        let extra = b"solid t\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nvertex 0 1 1\nendloop\nendsolid\n";
        assert_eq!(read_stl(extra, "t.stl").unwrap_err(), "STL line 6, extra vertex line 'vertex 0 1 1' importing file 't.stl'");
    }

    #[test]
    fn off_and_obj() {
        let off = b"OFF\n# a square\n4 1 0\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n4 0 1 2 3\n";
        let (s, _) = read_off(off, "t.off").unwrap();
        assert_eq!((s.points.len(), s.faces.clone()), (4, vec![vec![0, 1, 2, 3]]));
        let obj = b"# t\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 0 0\nf 1 2 3 4\nl 1 2\n";
        let (s, w) = read_obj(obj, "t.obj").unwrap();
        // The repeated point is the first: the face loses it.
        assert_eq!((s.points.len(), s.faces.clone()), (3, vec![vec![0, 1, 2]]));
        assert_eq!(w, vec!["Unrecognized line 'l 1 2' in file 't.obj', line 7".to_string()]);
        assert!(read_off(b"OFF\n4 1 0\n0 0 0\n", "t.off").unwrap_err().contains("reading vertices: end of file"));
    }

    #[test]
    fn concave_faces_are_cut_in_their_plane() {
        // An L in the plane x = 1, listed clockwise seen from +x.
        let pts: Vec<V3> = [(0.0, 0.0), (0.0, 2.0), (1.0, 2.0), (1.0, 1.0), (2.0, 1.0), (2.0, 0.0)].iter().map(|&(y, z)| V3::new(1.0, y, z)).collect();
        let f: Vec<u32> = (0..6).collect();
        let t = triangles(&pts, &f);
        assert_eq!(t.len(), 4);
        let area: f64 = t.iter().map(|t| (pts[t[1] as usize] - pts[t[0] as usize]).cross(pts[t[2] as usize] - pts[t[0] as usize]).x / 2.0).sum();
        assert!((area + 3.0).abs() < 1e-12, "{area}");
    }

    #[test]
    fn dxf_contours_join_exactly() {
        // A half disc: an arc whose ends a line joins, given a little apart.
        let c = [
            isc_dxf::Piece::Arc { c: isc_dxf::P2::ZERO, r: 1.0, a0: 0.0, a1: std::f64::consts::PI },
            isc_dxf::Piece::Line { a: isc_dxf::P2::new(-1.0, 1e-4), b: isc_dxf::P2::new(1.0, 0.0) },
        ];
        let (p, gap) = contour(&c);
        assert_eq!(p.len(), 2);
        assert!(gap > 0.9e-4 && gap < 1.1e-4);
        assert_eq!(p[0].end(), p[1].start());
        assert_eq!(p[1].end(), p[0].start());
    }
}
