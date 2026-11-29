//! DXF drawings, read the way OpenSCAD's `import()`, `dxf_dim()` and `dxf_cross()` read
//! them, with every curve kept exact.
//!
//! **What is read.** The entities OpenSCAD reads and no others: LINE, LWPOLYLINE (its
//! bulges are ignored, so every span is straight, as OpenSCAD draws it), CIRCLE, ARC,
//! ELLIPSE, INSERT (a block placed with a position, x and y scales and a rotation; the
//! block's own base point is ignored, as OpenSCAD ignores it), the BLOCK definitions
//! INSERT reads, and DIMENSION. Every other entity in the ENTITIES section (on the layer
//! asked for) or in the BLOCKS section is counted and reported in OpenSCAD's warning.
//! Coordinates in the ENTITIES section are read as (x - origin) * scale; blocks are read
//! as written and placed by INSERT. OpenSCAD discretizes circles, arcs and ellipses by
//! `$fn`, `$fa` and `$fs`; here they stay arcs and elliptical arcs.
//!
//! **How pieces are joined.** As OpenSCAD joins its segments: every end point is put on a
//! grid of 1/1024 units, taking an occupied neighbouring cell when its own is empty, and
//! two ends meet where they land in the same cell. Paths are traced in two passes: first
//! from every end that meets no other piece (open paths, which OpenSCAD closes with a
//! straight segment), lowest piece first; then the rest, each from the start of its lowest
//! piece. At each step the next piece is the first one, in the order they were read, that
//! has an end in the cell. Pieces are only joined, never moved, so where two ends meet
//! within the grid's tolerance but not exactly, the contour has a small gap that the
//! caller closes (`Loop::gap`).
//!
//! Where this differs from OpenSCAD: an ELLIPSE read with a nonzero origin or a scale
//! other than 1 is placed by the same map as everything else (OpenSCAD shifts its axis
//! vector by the origin and scales its axis ratio, distorting it); and the cells the
//! interior points of a discretized curve fall in are not occupied (they depend on `$fn`).

mod piece;

pub use piece::{sin_cos_degrees, Map, Piece, P2};

use piece::{ccw_end, FULL_TURN};
use std::collections::HashMap;
use std::path::Path;

/// The grid OpenSCAD puts DXF points on (GRID_COARSE, 1/1024).
pub const GRID: f64 = 1.0 / 1024.0;

/// What to read: one layer or all of them (None or ""), and the map OpenSCAD's `origin`
/// and `scale` make.
#[derive(Clone, Debug)]
pub struct Options<'a> {
    pub layer: Option<&'a str>,
    pub origin: P2,
    pub scale: f64,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Options { layer: None, origin: P2::ZERO, scale: 1.0 }
    }
}

/// A DIMENSION entity, its numbers as OpenSCAD keeps them for `dxf_dim`.
#[derive(Clone, Debug, PartialEq)]
pub struct Dim {
    /// Group code 70: the dimension type and flags.
    pub kind: i32,
    /// Group codes 10 to 16 (x) and 20 to 26 (y). In the ENTITIES section codes 11, 12
    /// and 16 are scaled and the others moved by the origin and scaled; in BLOCKS, as
    /// written.
    pub coords: [P2; 7],
    /// Group code 50.
    pub angle: f64,
    /// Group code 40, scaled outside BLOCKS.
    pub length: f64,
    /// Group code 1, the name `dxf_dim(name = ...)` looks for.
    pub name: String,
}

/// One traced path.
#[derive(Clone, Debug, PartialEq)]
pub struct Loop {
    /// The pieces in path order, each run in the path's direction. Each starts where the
    /// one before it ends, to the grid's tolerance.
    pub pieces: Vec<Piece>,
    /// The path's points as OpenSCAD keeps them, on the grid: the first piece's start,
    /// then each piece's end.
    pub points: Vec<P2>,
    /// Traced from a free end. OpenSCAD closes it with a straight segment.
    pub open: bool,
    /// OpenSCAD turns this path around before filling it (where no path is open, a
    /// path whose points turn one way at its leftmost point). That decides which end
    /// a path that does not return to its start loses.
    pub turned: bool,
}

impl Loop {
    /// Whether the last piece ends in the cell the first starts in.
    pub fn returns(&self) -> bool {
        self.points.first() == self.points.last()
    }

    /// The closed contour OpenSCAD fills for this path: the pieces, with a straight
    /// segment from the last end back to the first start where they do not meet.
    ///
    /// A path of the second pass that does not come back to its start (it passed a point
    /// where more than two pieces meet) loses a point in OpenSCAD: its first, or its last
    /// where OpenSCAD turned it around. Where that point ends a line, the line is dropped
    /// here too; where it ends a curve, the curve is kept (OpenSCAD drops one of its
    /// segments, which depends on `$fn`): `Loop::cuts_curve` says so.
    pub fn contour(&self) -> Vec<Piece> {
        let mut out = self.pieces.clone();
        if !self.returns() {
            if !self.open && out.len() > 1 {
                if !self.turned && out[0].is_line() {
                    out.remove(0);
                } else if self.turned && out[out.len() - 1].is_line() {
                    out.pop();
                }
            }
            let (a, b) = (out.last().unwrap().end(), out[0].start());
            out.push(Piece::Line { a, b });
        }
        out
    }

    /// Whether OpenSCAD drops a point of a curve to close this path (see `contour`), so
    /// that its outline differs from this one by a segment of that curve.
    pub fn cuts_curve(&self) -> bool {
        !self.open && !self.returns() && self.pieces.len() > 1 && !(if self.turned { self.pieces[self.pieces.len() - 1] } else { self.pieces[0] }).is_line()
    }

    /// The largest distance between one piece's end and the next one's start, around the
    /// contour.
    pub fn gap(&self) -> f64 {
        let c = self.contour();
        (0..c.len()).map(|i| (c[i].end() - c[(i + 1) % c.len()].start()).len()).fold(0.0, f64::max)
    }

    /// Whether the contour encloses nothing: no width or no height (a circle of radius
    /// 0), or straight pieces only, all on one line (a single LINE closed back on itself).
    pub fn is_flat(&self) -> bool {
        let c = self.contour();
        let (lo, hi) = c.iter().map(Piece::bounds).fold((P2::new(f64::INFINITY, f64::INFINITY), P2::new(f64::NEG_INFINITY, f64::NEG_INFINITY)), |(a, b), (lo, hi)| {
            (P2::new(a.x.min(lo.x), a.y.min(lo.y)), P2::new(b.x.max(hi.x), b.y.max(hi.y)))
        });
        if !(hi.x > lo.x && hi.y > lo.y) {
            return true;
        }
        if !c.iter().all(Piece::is_line) {
            return false;
        }
        let pts: Vec<P2> = c.iter().map(Piece::start).collect();
        let Some(&far) = pts.iter().max_by(|a, b| (**a - pts[0]).len().total_cmp(&(**b - pts[0]).len())) else { return true };
        let d = far - pts[0];
        d.len() == 0.0 || pts.iter().all(|&p| (p - pts[0]).cross(d) == 0.0)
    }
}

/// A drawing as read: its paths, its dimensions, and what OpenSCAD would warn about.
#[derive(Clone, Debug, Default)]
pub struct Drawing {
    pub loops: Vec<Loop>,
    pub dims: Vec<Dim>,
    /// OpenSCAD's warnings, in its words.
    pub warnings: Vec<String>,
    /// What was read differently from OpenSCAD, or kept that OpenSCAD drops silently.
    pub notes: Vec<String>,
}

impl Drawing {
    /// The exact bounding box of every piece (None for an empty drawing).
    pub fn bounds(&self) -> Option<(P2, P2)> {
        let mut out: Option<(P2, P2)> = None;
        for l in &self.loops {
            for p in l.contour() {
                let (lo, hi) = p.bounds();
                out = Some(match out {
                    None => (lo, hi),
                    Some((a, b)) => (P2::new(a.x.min(lo.x), a.y.min(lo.y)), P2::new(b.x.max(hi.x), b.y.max(hi.y))),
                });
            }
        }
        out
    }
}

/// Reads the file at `path`. `shown` is the name messages use.
pub fn read_file(path: &Path, shown: &str, opts: &Options) -> Result<Drawing, String> {
    let bytes = std::fs::read(path).map_err(|_| format!("Can't open DXF file '{shown}'."))?;
    Ok(read(&bytes, shown, opts))
}

/// Reads DXF text. `shown` is the file name messages use.
pub fn read(src: &[u8], shown: &str, opts: &Options) -> Drawing {
    let mut r = Reader::new(shown, opts);
    r.run(src);
    let mut d = Drawing { loops: Vec::new(), dims: std::mem::take(&mut r.dims), warnings: std::mem::take(&mut r.warnings), notes: std::mem::take(&mut r.notes) };
    d.loops = r.trace(&mut d.warnings);
    d
}

/// A grid cell.
type Key = (i64, i64);

/// One entity's group codes, as far as they matter.
#[derive(Default)]
struct Entity {
    kind: String,
    layer: String,
    name: String,
    id: String,
    flags: i32,
    coords: [P2; 7],
    xs: Vec<f64>,
    ys: Vec<f64>,
    /// Code 40: radius, ellipse ratio, dimension length.
    c40: f64,
    /// Codes 41 and 42: ellipse parameters, insert scales, polyline bulges.
    c41: f64,
    c42: f64,
    /// Codes 50 and 51: arc angles, insert rotation, dimension angle.
    c50: f64,
    c51: f64,
    /// A nonzero code 42 was read (an LWPOLYLINE bulge).
    bulge: bool,
}

struct Reader<'a> {
    shown: &'a str,
    layer: &'a str,
    origin: P2,
    scale: f64,
    in_entities: bool,
    in_blocks: bool,
    block: String,
    blocks: HashMap<String, Vec<Piece>>,
    /// The pieces read in the ENTITIES section, and their ends' cells.
    pieces: Vec<Piece>,
    ends: Vec<[Key; 2]>,
    /// Per occupied cell, the pieces with an end in it, in the order they were put there
    /// (a piece twice when both its ends are in it). A piece read in a block puts the
    /// index the next piece will take, as OpenSCAD does.
    cells: HashMap<Key, Vec<usize>>,
    dims: Vec<Dim>,
    unsupported: Vec<(String, usize)>,
    warnings: Vec<String>,
    notes: Vec<String>,
    bulges: bool,
    ellipse_note: bool,
    base_note: bool,
    flattened: usize,
}

impl<'a> Reader<'a> {
    fn new(shown: &'a str, opts: &Options<'a>) -> Reader<'a> {
        Reader {
            shown,
            layer: opts.layer.unwrap_or(""),
            origin: opts.origin,
            scale: opts.scale,
            in_entities: false,
            in_blocks: false,
            block: String::new(),
            blocks: HashMap::new(),
            pieces: Vec::new(),
            ends: Vec::new(),
            cells: HashMap::new(),
            dims: Vec::new(),
            unsupported: Vec::new(),
            warnings: Vec::new(),
            notes: Vec::new(),
            bulges: false,
            ellipse_note: false,
            base_note: false,
            flattened: 0,
        }
    }

    fn layer_ok(&self, e: &Entity) -> bool {
        self.layer.is_empty() || self.layer == e.layer
    }

    /// A point as read: in BLOCKS as written, elsewhere moved by the origin and scaled.
    fn place(&self, v: f64, origin: f64) -> f64 {
        if self.in_blocks {
            v
        } else {
            (v - origin) * self.scale
        }
    }

    /// The group-code pairs, read line by line as OpenSCAD reads them.
    fn run(&mut self, src: &[u8]) {
        let mut lines = Lines { src, pos: 0, eof: false };
        let mut e = Entity::default();
        while !lines.eof {
            let code = lines.next();
            let data = lines.next();
            let (code, data) = (code.trim(), data.trim());
            let Ok(code) = code.parse::<i32>() else {
                if !lines.eof {
                    self.warnings.push(format!("Illegal ID '{code}' in `{}'", self.shown));
                }
                break;
            };
            if let Err(()) = self.pair(&mut e, code, data) {
                self.warnings.push(format!("Illegal value '{data}'in `{}'", self.shown));
            }
        }
        for (kind, n) in std::mem::take(&mut self.unsupported) {
            self.warnings.push(if self.layer.is_empty() {
                format!("Unsupported DXF Entity '{kind}' ({n:x}) in \"{}\".", self.shown)
            } else {
                format!("Unsupported DXF Entity '{kind}' ({n:x}) in layer '{}' of {}", self.layer, self.shown)
            });
        }
        if self.bulges {
            self.notes.push("LWPOLYLINE bulges are ignored (each span is straight), as OpenSCAD reads them".into());
        }
        if self.ellipse_note {
            self.notes.push("an ELLIPSE is placed by origin and scale like every other entity; OpenSCAD distorts it (it moves the axis vector by the origin and scales the axis ratio)".into());
        }
        if self.base_note {
            self.notes.push("a BLOCK's base point is ignored, as OpenSCAD ignores it".into());
        }
        if self.flattened > 0 {
            self.notes.push(format!("{} curve(s) flattened to a segment by an INSERT's zero scale were dropped", self.flattened));
        }
    }

    fn pair(&mut self, e: &mut Entity, code: i32, data: &str) -> Result<(), ()> {
        let num = || data.parse::<f64>().map_err(|_| ());
        match code {
            10..=16 => {
                let v = num()?;
                e.coords[(code - 10) as usize].x = if matches!(code, 11 | 12 | 16) && !self.in_blocks { v * self.scale } else { self.place(v, self.origin.x) };
            }
            20..=26 => {
                let v = num()?;
                e.coords[(code - 20) as usize].y = if matches!(code, 21 | 22 | 26) && !self.in_blocks { v * self.scale } else { self.place(v, self.origin.y) };
            }
            _ => {}
        }
        match code {
            0 => {
                self.finish(e, data);
                *e = Entity { kind: data.to_string(), ..Entity::default() };
                if e.kind == "INSERT" {
                    e.c41 = 1.0;
                    e.c42 = 1.0;
                }
            }
            1 => e.name = data.to_string(),
            2 => e.id = data.to_string(),
            8 => e.layer = data.to_string(),
            10 | 11 => e.xs.push(self.place(num()?, self.origin.x)),
            20 | 21 => e.ys.push(self.place(num()?, self.origin.y)),
            40 => e.c40 = if self.in_blocks { num()? } else { num()? * self.scale },
            41 => e.c41 = num()?,
            42 => {
                e.c42 = num()?;
                e.bulge |= e.c42 != 0.0;
            }
            50 => e.c50 = num()?,
            51 => e.c51 = num()?,
            70 => e.flags = data.parse::<i32>().map_err(|_| ())?,
            _ => {}
        }
        Ok(())
    }

    /// An entity's group codes are all read (`next` names the entity after it): make what
    /// it makes.
    fn finish(&mut self, e: &Entity, next: &str) {
        let point = |i: usize| -> Option<P2> { Some(P2::new(*e.xs.get(i)?, *e.ys.get(i)?)) };
        // OpenSCAD's message names the data it was reading: the next entity's name.
        let short = |r: &mut Self| r.warnings.push(format!("Not enough input values for {next}. in '{}'", r.shown));
        match e.kind.as_str() {
            "SECTION" => {
                self.in_entities = e.id == "ENTITIES";
                self.in_blocks = e.id == "BLOCKS";
            }
            "LINE" => match (point(0), point(1)) {
                (Some(a), Some(b)) => self.add(e, Piece::Line { a, b }),
                _ => short(self),
            },
            "LWPOLYLINE" => {
                let n = e.xs.len().max(e.ys.len());
                if e.xs.len() != e.ys.len() {
                    short(self);
                }
                let m = e.xs.len().min(e.ys.len());
                for i in 1..m {
                    self.add(e, Piece::Line { a: point(i - 1).unwrap(), b: point(i).unwrap() });
                }
                if e.flags & 1 != 0 && m == n && n > 0 {
                    self.add(e, Piece::Line { a: point(n - 1).unwrap(), b: point(0).unwrap() });
                }
                if e.bulge && (self.in_blocks || (self.in_entities && self.layer_ok(e))) {
                    self.bulges = true;
                }
            }
            "CIRCLE" => match point(0) {
                Some(c) => self.add(e, Piece::Arc { c, r: e.c40, a0: 0.0, a1: FULL_TURN }),
                None => short(self),
            },
            "ARC" => match point(0) {
                Some(c) => {
                    let end = ccw_end(e.c50, e.c51, 360.0);
                    if end == e.c50 {
                        // No sweep: OpenSCAD draws one segment of no length.
                        let (s, co) = sin_cos_degrees(e.c50);
                        let p = c + P2::new(co, s) * e.c40;
                        self.add(e, Piece::Line { a: p, b: p });
                    } else {
                        self.add(e, Piece::Arc { c, r: e.c40, a0: e.c50.to_radians(), a1: e.c50.to_radians() + (end - e.c50).to_radians() });
                    }
                }
                None => short(self),
            },
            "ELLIPSE" => match (point(0), e.xs.get(1), e.ys.get(1)) {
                (Some(c), Some(&mx), Some(&my)) => {
                    // The axis is a vector: undo the origin the point reading applied, and
                    // keep the ratio unscaled.
                    let (major, ratio) = if self.in_blocks { (P2::new(mx, my), e.c40) } else { (P2::new(mx + self.origin.x * self.scale, my + self.origin.y * self.scale), e.c40 / self.scale) };
                    let end = ccw_end(e.c41, e.c42, FULL_TURN);
                    if major.len() > 0.0 && major.is_finite() && ratio.is_finite() {
                        if !self.in_blocks && (self.origin != P2::ZERO || self.scale != 1.0) && self.layer_ok(e) {
                            self.ellipse_note = true;
                        }
                        if end == e.c41 {
                            let p = c + major * e.c41.cos() + major.perp() * (ratio * e.c41.sin());
                            self.add(e, Piece::Line { a: p, b: p });
                        } else {
                            self.add(e, Piece::Ellipse { c, major, ratio, t0: e.c41, t1: end });
                        }
                    }
                }
                _ => short(self),
            },
            "INSERT" => {
                let parts = self.blocks.get(&e.id).cloned().unwrap_or_default();
                if parts.is_empty() {
                    return;
                }
                let Some(at) = point(0) else {
                    short(self);
                    return;
                };
                let (s, c) = sin_cos_degrees(e.c50);
                let (sx, sy) = (e.c41 * self.scale, e.c42 * self.scale);
                let m = Map { m: [[c * sx, -s * sy], [s * sx, c * sy]], t: at };
                for p in parts {
                    match p.map(&m) {
                        Some(q) => self.add(e, q),
                        None => self.flattened += 1,
                    }
                }
            }
            "DIMENSION" if self.layer_ok(e) => {
                self.dims.push(Dim { kind: e.flags, coords: e.coords, angle: e.c50, length: e.c40, name: e.name.clone() });
            }
            "BLOCK" => {
                self.block = e.id.clone();
                if point(0).is_some_and(|p| p != P2::ZERO) {
                    self.base_note = true;
                }
            }
            "ENDBLK" => self.block.clear(),
            "ENDSEC" => {}
            kind => {
                if self.in_blocks || (self.in_entities && self.layer_ok(e)) {
                    match self.unsupported.iter_mut().find(|(k, _)| k == kind) {
                        Some((_, n)) => *n += 1,
                        None => self.unsupported.push((kind.to_string(), 1)),
                    }
                    self.unsupported.sort();
                }
            }
        }
    }

    /// Puts a piece of entity `e` where it belongs: in the drawing, in the block being
    /// defined, or nowhere (another layer, another section, not finite).
    fn add(&mut self, e: &Entity, p: Piece) {
        if !self.in_entities && !self.in_blocks {
            return;
        }
        if self.in_entities && !self.layer_ok(e) {
            return;
        }
        let finite = match p {
            Piece::Line { a, b } => a.is_finite() && b.is_finite(),
            Piece::Arc { c, r, a0, a1 } => c.is_finite() && r.is_finite() && a0.is_finite() && a1.is_finite(),
            Piece::Ellipse { c, major, ratio, t0, t1 } => c.is_finite() && major.is_finite() && ratio.is_finite() && t0.is_finite() && t1.is_finite(),
        };
        if !finite {
            return;
        }
        let k0 = self.align(p.start());
        let k1 = self.align(p.end());
        let index = self.pieces.len();
        self.cells.get_mut(&k0).unwrap().push(index);
        self.cells.get_mut(&k1).unwrap().push(index);
        if self.in_entities {
            self.pieces.push(p);
            self.ends.push([k0, k1]);
        }
        if self.in_blocks && !self.block.is_empty() {
            self.blocks.entry(self.block.clone()).or_default().push(p);
        }
    }

    /// The cell a point lands in: its own when occupied or when no neighbour is, else the
    /// nearest occupied neighbour (fewest steps, then lowest x, then lowest y).
    fn align(&mut self, p: P2) -> Key {
        let own = ((p.x / GRID).round() as i64, (p.y / GRID).round() as i64);
        let mut key = own;
        if !self.cells.contains_key(&own) {
            let mut best = i64::MAX;
            for jx in own.0 - 1..=own.0 + 1 {
                for jy in own.1 - 1..=own.1 + 1 {
                    let d = (own.0 - jx).abs() + (own.1 - jy).abs();
                    if d < best && self.cells.contains_key(&(jx, jy)) {
                        best = d;
                        key = (jx, jy);
                    }
                }
            }
        }
        self.cells.entry(key).or_default();
        key
    }

    /// Traces the paths.
    fn trace(&self, warnings: &mut Vec<String>) -> Vec<Loop> {
        let n = self.pieces.len();
        let mut used = vec![false; n];
        let mut left = n;
        let mut out = Vec::new();
        // A curve both of whose ends are in one cell (a circle) meets itself there: in
        // OpenSCAD it is a ring of segments.
        let ring = |i: usize| !self.pieces[i].is_line() && self.ends[i][0] == self.ends[i][1];
        // OpenSCAD warns at every look at such an index; once is enough.
        let mut bad = |warnings: &mut Vec<String>| {
            let w = format!("Bad DXF line index in \"{}\".", self.shown);
            if !warnings.contains(&w) {
                warnings.push(w);
            }
        };
        // First pass: from free ends.
        'open: while left > 0 {
            for i in 0..n {
                if used[i] {
                    continue;
                }
                for end in 0..2 {
                    let mut meets = ring(i);
                    for &k in &self.cells[&self.ends[i][end]] {
                        if k >= n {
                            bad(warnings);
                            continue;
                        }
                        if k != i && !used[k] {
                            meets = true;
                            break;
                        }
                    }
                    if !meets {
                        out.push(self.walk(i, end, true, &mut used, &mut left, &mut bad, warnings));
                        continue 'open;
                    }
                }
            }
            break;
        }
        // Second pass: the rest, from the lowest piece's start.
        while left > 0 {
            let i = (0..n).find(|&i| !used[i]).unwrap();
            out.push(self.walk(i, 0, false, &mut used, &mut left, &mut bad, warnings));
        }
        // OpenSCAD then turns paths to one orientation, stopping at the first open path
        // (and the open paths come first).
        if !out.iter().any(|l| l.open) {
            for l in &mut out {
                l.turned = turns(&l.points);
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn walk(&self, first: usize, from: usize, open: bool, used: &mut [bool], left: &mut usize, bad: &mut impl FnMut(&mut Vec<String>), warnings: &mut Vec<String>) -> Loop {
        let key_point = |k: Key| P2::new(k.0 as f64 * GRID, k.1 as f64 * GRID);
        let n = self.pieces.len();
        let mut pieces = Vec::new();
        let mut points = vec![key_point(self.ends[first][from])];
        let (mut i, mut end) = (first, from);
        loop {
            pieces.push(if end == 0 { self.pieces[i] } else { self.pieces[i].reversed() });
            used[i] = true;
            *left -= 1;
            let at = self.ends[i][1 - end];
            points.push(key_point(at));
            let mut next = None;
            for &k in &self.cells[&at] {
                if k >= n {
                    bad(warnings);
                    continue;
                }
                if used[k] {
                    continue;
                }
                if self.ends[k][0] == at {
                    next = Some((k, 0));
                    break;
                }
                if self.ends[k][1] == at {
                    next = Some((k, 1));
                    break;
                }
            }
            match next {
                Some((k, e)) => (i, end) = (k, e),
                None => break,
            }
        }
        Loop { pieces, points, open, turned: false }
    }
}

/// Whether OpenSCAD turns a closed path around: at its leftmost point (the first of
/// them), the directions back to the point before and on to the point after, each read
/// as atan2(dx, dy), increase. The first and last points stand for the same point.
fn turns(points: &[P2]) -> bool {
    let n = points.len();
    if n < 3 {
        return false;
    }
    let mut b = 0;
    for j in 1..n {
        if points[j].x < points[b].x {
            b = j;
        }
    }
    let a = if b == 0 { n - 2 } else { b - 1 };
    let c = if b == n - 1 { 1 } else { b + 1 };
    let (u, v) = (points[a] - points[b], points[c] - points[b]);
    u.x.atan2(u.y) < v.x.atan2(v.y)
}

/// Lines as std::getline reads them, with its end-of-file flag.
struct Lines<'a> {
    src: &'a [u8],
    pos: usize,
    eof: bool,
}

impl Lines<'_> {
    fn next(&mut self) -> String {
        if self.pos >= self.src.len() {
            self.eof = true;
            return String::new();
        }
        let rest = &self.src[self.pos..];
        let line = match rest.iter().position(|&b| b == b'\n') {
            Some(i) => {
                self.pos += i + 1;
                &rest[..i]
            }
            None => {
                self.pos = self.src.len();
                self.eof = true;
                rest
            }
        };
        String::from_utf8_lossy(line).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dxf(entities: &str) -> String {
        let body: String = entities.split_whitespace().collect::<Vec<_>>().chunks(2).map(|p| format!("{}\n{}\n", p[0], p[1])).collect();
        format!("0\nSECTION\n2\nENTITIES\n{body}0\nENDSEC\n0\nEOF\n")
    }

    #[test]
    fn square_of_lines_and_a_circle() {
        let src = dxf("0 LINE 8 0 10 0 20 0 11 10 21 0 \
                       0 LINE 8 0 10 10 20 10 11 10 21 0 \
                       0 LINE 8 0 10 10 20 10 11 0 21 10 \
                       0 LINE 8 0 10 0 20 10 11 0 21 0 \
                       0 CIRCLE 8 0 10 5 20 5 40 2");
        let d = read(src.as_bytes(), "t.dxf", &Options::default());
        assert!(d.warnings.is_empty(), "{:?}", d.warnings);
        assert_eq!(d.loops.len(), 2);
        let sq = &d.loops[0];
        assert!(!sq.open && sq.returns() && sq.pieces.len() == 4 && sq.gap() == 0.0);
        let c = &d.loops[1];
        assert!(c.returns() && matches!(c.pieces[0], Piece::Arc { r, .. } if r == 2.0));
    }

    #[test]
    fn open_paths_close_straight_and_flat_ones_are_flagged() {
        let src = dxf("0 LINE 8 0 10 0 20 0 11 10 21 0 \
                       0 LINE 8 0 10 10 20 0 11 10 21 10 \
                       0 LINE 8 0 10 20 20 0 11 30 21 0");
        let d = read(src.as_bytes(), "t.dxf", &Options::default());
        assert_eq!(d.loops.len(), 2);
        assert!(d.loops.iter().all(|l| l.open));
        assert_eq!(d.loops[0].contour().len(), 3);
        assert!(!d.loops[0].is_flat() && d.loops[1].is_flat());
    }

    #[test]
    fn layers_origin_scale_and_unsupported() {
        let src = dxf("0 LINE 8 A 10 1 20 1 11 3 21 1 0 POINT 8 A 10 0 20 0 0 POINT 8 B 10 0 20 0 0 SPLINE 8 B");
        let d = read(src.as_bytes(), "t.dxf", &Options { layer: Some("A"), origin: P2::new(1.0, 1.0), scale: 2.0 });
        assert_eq!(d.loops.len(), 1);
        assert_eq!(d.loops[0].pieces[0], Piece::Line { a: P2::new(0.0, 0.0), b: P2::new(4.0, 0.0) });
        assert_eq!(d.warnings, vec!["Unsupported DXF Entity 'POINT' (1) in layer 'A' of t.dxf".to_string()]);
        let d = read(src.as_bytes(), "t.dxf", &Options::default());
        assert_eq!(d.warnings, vec!["Unsupported DXF Entity 'POINT' (2) in \"t.dxf\".".to_string(), "Unsupported DXF Entity 'SPLINE' (1) in \"t.dxf\".".to_string()]);
    }

    #[test]
    fn insert_places_a_block() {
        let src = "0\nSECTION\n2\nBLOCKS\n0\nBLOCK\n2\nB\n10\n0\n20\n0\n0\nARC\n10\n0\n20\n0\n40\n1\n50\n0\n51\n90\n0\nENDBLK\n0\nENDSEC\n\
                   0\nSECTION\n2\nENTITIES\n0\nINSERT\n8\n0\n2\nB\n10\n5\n20\n5\n41\n2\n42\n2\n50\n90\n0\nENDSEC\n0\nEOF\n";
        let d = read(src.as_bytes(), "t.dxf", &Options::default());
        let p = d.loops[0].pieces[0];
        match p {
            Piece::Arc { c, r, .. } => assert!(c == P2::new(5.0, 5.0) && r == 2.0),
            _ => panic!("{p:?}"),
        }
        // The quarter arc from 0 to 90 degrees turned a quarter: from (5, 7) to (3, 5).
        let (s, e) = if d.loops[0].open { (p.start(), p.end()) } else { unreachable!() };
        assert!((s - P2::new(5.0, 7.0)).len() < 1e-12 || (e - P2::new(5.0, 7.0)).len() < 1e-12);
    }

    #[test]
    fn non_finite_and_degenerate_are_skipped() {
        let src = dxf("0 LINE 8 0 10 nan 20 0 11 10 21 10 0 ELLIPSE 8 0 10 5 20 5 11 0 21 0 40 0.5");
        let d = read(src.as_bytes(), "t.dxf", &Options::default());
        assert!(d.loops.is_empty() && d.warnings.is_empty(), "{d:?}");
        let d = read(b"0\nSECTION\n2\nENTITIES\n0\nLINE\n10\n1,5\n", "t.dxf", &Options::default());
        assert_eq!(d.warnings[0], "Illegal value '1,5'in `t.dxf'");
    }
}
