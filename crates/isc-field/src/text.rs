//! `text()`: a string laid out into one glyph outline, in OpenSCAD's coordinates.
//!
//! The glyphs are the font's own curves: TrueType quadratics become `Piece::Quad`, CFF
//! cubics `Piece::Cubic`. Nothing is sampled. Where OpenSCAD's text lands is a fact of the
//! libraries it reads fonts with, so this module reproduces their numbers, not just the
//! idea:
//!
//! - OpenSCAD asks FreeType for a 100000-unit character size at 100 dpi, so an em is
//!   `size * 100 / 72` long: `size` is about the height of a capital, not the em.
//! - FreeType hands back every outline point and HarfBuzz every advance on a grid of 1/64
//!   of a pixel (26.6 fixed point), and OpenSCAD divides those integers by 100000 before
//!   scaling by `size`. One grid step is therefore `size * 1e-5`. The control points here
//!   are computed on that same grid with FreeType's and HarfBuzz's integer rounding, so the
//!   curves pass exactly through the points OpenSCAD samples instead of within a grid step
//!   of them.
//! - Most TrueType fonts ask for whole pixels per em (bit 3 of `head.flags`); FreeType
//!   then scales outlines by the rounded ppem (2170), while advances keep the requested
//!   scale. CFF outlines are scaled by the requested scale and rounded to the grid.
//! - OpenSCAD loads glyphs hinted, but at 2170 pixels per em most fonts' own programs turn
//!   hinting off, and FreeType's v40 interpreter never moves points across anyway. A font
//!   whose program keeps vertical hinting on at that size (Tahoma, among those measured)
//!   has its points moved by up to a pixel (about `size * 6e-4`) in OpenSCAD; that is not
//!   reproduced here: no bytecode interpreter runs.
//!
//! Shaping is rustybuzz (a port of HarfBuzz, OpenSCAD's shaper) on the font's own
//! tables; kerning and mark offsets come from it in font units and are moved onto the grid
//! the way HarfBuzz scales them. Vertical layouts take their advances and origins from the
//! vertical metrics OpenSCAD's libraries make up for a font without them: the typographic
//! height as the advance, each glyph's box centered in it, half the advance width across.
//!
//! Fonts are found the way OpenSCAD's fontconfig setup finds them: its bundled Liberation
//! fonts, OPENSCAD_FONT_PATH, then the user's and the system's font folders; names are
//! fontconfig patterns such as `"Liberation Sans:style=Bold"`. A name no installed family
//! answers to is an error: fontconfig would draw whichever installed font scores best.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use crate::geom::V2;
use crate::solid::{Outline, Piece};

/// The arguments of a `text()` call, as OpenSCAD's .csg output normalizes them.
#[derive(Clone, Debug)]
pub struct Text<'a> {
    pub text: &'a str,
    pub size: f64,
    pub spacing: f64,
    pub font: &'a str,
    /// `ltr`, `rtl`, `ttb` or `btt` (only the first letter counts, as in HarfBuzz).
    pub direction: &'a str,
    pub language: &'a str,
    /// An ISO 15924 tag such as `Latn`, or empty to let the text decide.
    pub script: &'a str,
    pub halign: &'a str,
    pub valign: &'a str,
}

impl Default for Text<'_> {
    fn default() -> Self {
        Text { text: "", size: 10.0, spacing: 1.0, font: "", direction: "ltr", language: "en", script: "", halign: "default", valign: "default" }
    }
}

/// A laid-out string.
#[derive(Clone, Debug)]
pub struct Laid {
    /// The glyphs in OpenSCAD's coordinates; `None` when the string has no ink.
    pub outline: Option<Outline>,
    /// The face used: family and style, and the file it came from.
    pub face: String,
    /// What OpenSCAD would warn about.
    pub notes: Vec<String>,
}

/// Lays out a `text()` call from its .csg arguments (`em`, when present, sets the size as
/// OpenSCAD reads it: an em of `em` is a `size` of `em * 72 / 100`).
pub fn layout_call(c: &isc_csg::Call) -> Result<Laid, String> {
    use isc_csg::Value;
    let s = |name: &str, pos: usize, default: &'static str| -> Result<String, String> {
        match c.arg(name, pos) {
            None | Some(Value::Undef) => Ok(default.to_string()),
            Some(Value::Str(s)) => Ok(s.clone()),
            Some(v) => Err(format!("{name} = {v} is not a string")),
        }
    };
    let n = |name: &str, pos: usize, default: f64| -> Result<f64, String> {
        match c.arg(name, pos) {
            None | Some(Value::Undef) => Ok(default),
            Some(Value::Num(x)) if x.is_finite() => Ok(*x),
            Some(v) => Err(format!("{name} = {v} is not a finite number")),
        }
    };
    let text = s("text", 0, "")?;
    let size = match c.named("em") {
        Some(Value::Num(em)) if em.is_finite() => em * 72.0 / 100.0,
        _ => n("size", 1, 10.0)?,
    };
    let font = s("font", 2, "")?;
    let (direction, language, script) = (s("direction", usize::MAX, "")?, s("language", usize::MAX, "en")?, s("script", usize::MAX, "")?);
    let (halign, valign) = (s("halign", usize::MAX, "default")?, s("valign", usize::MAX, "default")?);
    let spacing = n("spacing", usize::MAX, 1.0)?;
    layout(&Text { text: &text, size, spacing, font: &font, direction: &direction, language: &language, script: &script, halign: &halign, valign: &valign })
}

/// Lays out a `text()` call.
pub fn layout(t: &Text) -> Result<Laid, String> {
    let mut notes = Vec::new();
    let found = find_face(t.font)?;
    let data = font_data(&found.path)?;
    let face_name = format!("{} {} ({})", found.family, found.style, found.path.display());
    let font = Font::new(&data, found.index).ok_or_else(|| format!("{}: not a font this reader can parse", found.path.display()))?;

    // Shape.
    let mut buf = rustybuzz::UnicodeBuffer::new();
    buf.push_str(t.text);
    if let Ok(d) = t.direction.parse::<rustybuzz::Direction>() {
        buf.set_direction(d);
    }
    if t.script.len() == 4 {
        let b = t.script.as_bytes();
        if let Some(s) = rustybuzz::Script::from_iso15924_tag(ttf_parser::Tag::from_bytes(&[b[0], b[1], b[2], b[3]])) {
            buf.set_script(s);
        }
    }
    if let Ok(l) = t.language.parse::<rustybuzz::Language>() {
        buf.set_language(l);
    }
    let shaped = rustybuzz::shape(&font.shaper, &[], buf);
    let vertical = matches!(t.direction.parse::<rustybuzz::Direction>(), Ok(rustybuzz::Direction::TopToBottom | rustybuzz::Direction::BottomToTop));

    // Place: pen positions in em-relative units (26.6 grid steps / 1e5), as OpenSCAD keeps them.
    const STEP: f64 = 1e5;
    let mut glyphs = Vec::new();
    let mut cache: HashMap<u16, Arc<Glyph>> = HashMap::new();
    let (mut adv_x, mut adv_y) = (0.0f64, 0.0f64);
    let (mut ascent, mut descent) = (f64::MIN, f64::MAX);
    let (mut left, mut right) = (f64::MAX, f64::MIN);
    for (info, pos) in shaped.glyph_infos().iter().zip(shaped.glyph_positions()) {
        let gid = info.glyph_id as u16;
        let g = match cache.get(&gid) {
            Some(g) => g.clone(),
            None => {
                let g = Arc::new(font.glyph(gid)?);
                cache.insert(gid, g.clone());
                g
            }
        };
        let m = font.place(gid, pos, vertical);
        let (gx, gy) = (m.x_off as f64 / STEP, m.y_off as f64 / STEP);
        if let Some([x0, y0, x1, y1]) = g.grid_box {
            ascent = ascent.max(y1 as f64 / STEP);
            descent = descent.min(y0 as f64 / STEP);
            left = left.min(adv_x + gx + x0 as f64 / STEP);
            right = right.max(adv_x + gx + x1 as f64 / STEP);
        }
        glyphs.push((g, gx, gy, adv_x, adv_y));
        adv_x += m.x_adv as f64 / STEP * t.spacing;
        adv_y += m.y_adv as f64 / STEP * t.spacing;
    }

    // Align (only when there is ink; otherwise nothing is drawn anyway).
    let (mut off_x, mut off_y) = (0.0, 0.0);
    if right >= left {
        if !vertical {
            off_x = match t.halign {
                "right" => -adv_x,
                "center" => -adv_x / 2.0,
                "left" | "default" => 0.0,
                h => {
                    notes.push(format!("unknown halign \"{h}\" (use \"left\", \"right\" or \"center\"); OpenSCAD reads it as left"));
                    0.0
                }
            };
            off_y = match t.valign {
                "top" => -ascent,
                "center" => -(ascent - descent) / 2.0 - descent,
                "bottom" => -descent,
                "baseline" | "default" => 0.0,
                v => {
                    notes.push(format!("unknown valign \"{v}\" (use \"baseline\", \"bottom\", \"top\" or \"center\"); OpenSCAD reads it as baseline"));
                    0.0
                }
            };
        } else {
            off_x = match t.halign {
                "right" => -right,
                "left" => -left,
                "center" | "default" => 0.0,
                h => {
                    notes.push(format!("unknown halign \"{h}\" (use \"left\", \"right\" or \"center\"); OpenSCAD reads it as center in a vertical layout"));
                    0.0
                }
            };
            off_y = match t.valign {
                "center" => -adv_y / 2.0,
                "bottom" => -adv_y,
                "top" | "default" => 0.0,
                "baseline" => {
                    notes.push("valign = \"baseline\" in a vertical layout; OpenSCAD warns and reads it as top".into());
                    0.0
                }
                v => {
                    notes.push(format!("unknown valign \"{v}\" (use \"baseline\", \"bottom\", \"top\" or \"center\"); OpenSCAD reads it as top in a vertical layout"));
                    0.0
                }
            };
        }
    }

    // Emit, in OpenSCAD's order of operations: size * ((point + offset) + pen).
    let size = t.size;
    let mut pieces = Vec::new();
    for (g, gx, gy, px, py) in &glyphs {
        let (ox, oy) = (off_x + gx, off_y + gy);
        let at = |p: [f64; 2]| V2::new(size * ((p[0] / STEP + ox) + px), size * ((p[1] / STEP + oy) + py));
        for p in &g.pieces {
            pieces.push(match p {
                Raw::Line(a, b) => Piece::Line([at(*a), at(*b)]),
                Raw::Quad(a, b, c) => Piece::Quad([at(*a), at(*b), at(*c)]),
                Raw::Cubic(a, b, c, d) => Piece::Cubic([at(*a), at(*b), at(*c), at(*d)]),
            });
        }
    }
    // Drop pieces that are single points (a contour closed onto its own start, or every
    // piece when the size is zero).
    pieces.retain(|p| match p {
        Piece::Line([a, b]) => a != b,
        Piece::Quad([a, b, c]) => !(a == b && b == c),
        Piece::Cubic([a, b, c, d]) => !(a == b && b == c && c == d),
        // Fonts have none.
        Piece::Arc { .. } | Piece::Ellipse { .. } => true,
    });
    let outline = (!pieces.is_empty()).then(|| Outline::new(pieces));
    Ok(Laid { outline, face: face_name, notes })
}

// ---- fixed-point arithmetic, as FreeType and HarfBuzz round -----------------------------

/// a*b/65536, rounded half away from zero (FreeType's FT_MulFix).
fn mul_fix(a: i64, b: i64) -> i64 {
    let ab = a * b;
    (ab + 0x8000 - i64::from(ab < 0)) >> 16
}

/// a*65536/b, rounded half away from zero (FreeType's FT_DivFix).
fn div_fix(a: i64, b: i64) -> i64 {
    let s = (a < 0) != (b < 0);
    let (a, b) = (a.abs(), b.abs());
    let q = if b == 0 { 0x7FFF_FFFF } else { ((a << 16) + (b >> 1)) / b };
    if s {
        -q
    } else {
        q
    }
}

/// a*b/c, rounded half away from zero (FreeType's FT_MulDiv).
fn mul_div(a: i64, b: i64, c: i64) -> i64 {
    let s = (a < 0) != (b < 0);
    let (a, b) = (a.abs(), b.abs());
    let d = if c > 0 { (a * b + (c >> 1)) / c } else { 0x7FFF_FFFF };
    if s {
        -d
    } else {
        d
    }
}

fn pix_floor(x: i64) -> i64 {
    x & !63
}

fn pix_ceil(x: i64) -> i64 {
    (x + 63) & !63
}

// ---- one font at OpenSCAD's size ----------------------------------------------------------

/// A piece in 26.6 grid units, relative to the glyph origin.
#[derive(Clone, Copy, Debug)]
enum Raw {
    Line([f64; 2], [f64; 2]),
    Quad([f64; 2], [f64; 2], [f64; 2]),
    Cubic([f64; 2], [f64; 2], [f64; 2], [f64; 2]),
}

struct Glyph {
    pieces: Vec<Raw>,
    /// The control box snapped out to whole pixels, `[x0, y0, x1, y1]` in grid units;
    /// `None` when the glyph has no ink.
    grid_box: Option<[i64; 4]>,
}

/// Where one shaped glyph goes, in grid units.
struct Placed {
    x_adv: i64,
    y_adv: i64,
    x_off: i64,
    y_off: i64,
}

struct Font<'a> {
    shaper: rustybuzz::Face<'a>,
    /// The scale of advances and metrics (16.16, font units to grid units).
    metric_scale: i64,
    /// The scale of outline points: the metric scale, or that of the rounded ppem.
    outline_scale: i64,
    /// HarfBuzz's multiplier for values in font units (16.16 of its own scale).
    hb_mult: i64,
    glyf: Option<Glyf<'a>>,
    /// Typographic ascender and descender from OS/2 (or hhea), for vertical metrics.
    v_ascender: i64,
    v_descender: i64,
}

/// The character size OpenSCAD requests (26.6 points) and the resolution it requests it at.
const CHAR_SIZE: i64 = 100_000;
const DPI: i64 = 100;

impl<'a> Font<'a> {
    fn new(data: &'a [u8], index: u32) -> Option<Font<'a>> {
        let shaper = rustybuzz::Face::from_slice(data, index)?;
        let raw = shaper.raw_face();
        let upem = i64::from(shaper.units_per_em());
        let head = raw.table(ttf_parser::Tag::from_bytes(b"head"))?;
        let head_flags = u16::from_be_bytes([*head.get(16)?, *head.get(17)?]);
        let long_loca = i16::from_be_bytes([*head.get(50)?, *head.get(51)?]) != 0;

        // The pixel size FreeType derives from the request, and its scales.
        let pixels = (CHAR_SIZE * DPI + 36) / 72;
        let ppem = (pixels + 32) >> 6;
        let metric_scale = div_fix(pixels, upem);
        let glyf = match (raw.table(ttf_parser::Tag::from_bytes(b"glyf")), raw.table(ttf_parser::Tag::from_bytes(b"loca"))) {
            (Some(glyf), Some(loca)) => Some(Glyf { glyf, loca, long: long_loca }),
            _ => None,
        };
        // The whole-ppem request only exists in FreeType's TrueType driver.
        let outline_scale = if glyf.is_some() && head_flags & 8 != 0 { div_fix(ppem << 6, upem) } else { metric_scale };
        let hb_scale = (metric_scale * upem + (1 << 15)) >> 16;
        let hb_mult = (hb_scale << 16) / upem;
        let (v_ascender, v_descender) = match raw.table(ttf_parser::Tag::from_bytes(b"OS/2")).and_then(ttf_parser::os2::Table::parse) {
            Some(os2) => (i64::from(os2.typographic_ascender()), i64::from(os2.typographic_descender())),
            None => (i64::from(shaper.ascender()), i64::from(shaper.descender())),
        };
        Some(Font { shaper, metric_scale, outline_scale, hb_mult, glyf, v_ascender, v_descender })
    }

    /// A value in font units the way HarfBuzz scales GPOS values.
    fn hb(&self, v: i32) -> i64 {
        (i64::from(v) * self.hb_mult + 32768) >> 16
    }

    /// An advance in font units as HarfBuzz's FreeType backend reports it: FreeType's
    /// unhinted 16.16 advance, rounded to the grid.
    fn ft_advance(&self, units: i64) -> i64 {
        let v = mul_div(units, self.metric_scale, 64);
        (v + (1 << 9)) >> 10
    }

    fn place(&self, gid: u16, pos: &rustybuzz::GlyphPosition, vertical: bool) -> Placed {
        let id = ttf_parser::GlyphId(gid);
        if !vertical {
            let hmtx = i32::from(self.shaper.glyph_hor_advance(id).unwrap_or(0));
            let x_adv = if pos.x_advance == hmtx {
                self.ft_advance(i64::from(hmtx))
            } else if pos.x_advance == 0 {
                0
            } else {
                self.ft_advance(i64::from(hmtx)) + self.hb(pos.x_advance - hmtx)
            };
            Placed { x_adv, y_adv: self.hb(pos.y_advance), x_off: self.hb(pos.x_offset), y_off: self.hb(pos.y_offset) }
        } else {
            // The vertical metrics OpenSCAD's libraries make up for a font without them
            // (fitted to OpenSCAD's output, every glyph of the tested strings to the grid
            // step): the advance is the typographic height, the glyph's box sits centered
            // in it in whole font units, and the origin is half the advance width across.
            // GPOS adjustments of a vertical run are not applied.
            let (y_min, y_max) = self.shaper.glyph_bounding_box(id).map_or((0, 0), |b| (i64::from(b.y_min), i64::from(b.y_max)));
            let (tsb, ah) = match (self.shaper.glyph_ver_advance(id), self.shaper.glyph_ver_side_bearing(id)) {
                (Some(ah), Some(tsb)) => (i64::from(tsb), i64::from(ah)),
                _ => {
                    let ah = (self.v_ascender - self.v_descender).abs();
                    ((ah - (y_max - y_min)) / 2, ah)
                }
            };
            let v = mul_div(ah, self.metric_scale, 64);
            let y_adv = (-v + (1 << 9)) >> 10;
            let hmtx = i64::from(self.shaper.glyph_hor_advance(id).unwrap_or(0));
            let origin_x = mul_fix(hmtx, self.metric_scale) / 2;
            let origin_y = mul_fix(y_max, self.metric_scale) + mul_fix(tsb, self.metric_scale);
            Placed { x_adv: 0, y_adv, x_off: -origin_x, y_off: -origin_y }
        }
    }

    fn glyph(&self, gid: u16) -> Result<Glyph, String> {
        match &self.glyf {
            Some(glyf) => {
                let mut pts = Vec::new();
                let mut ends = Vec::new();
                glyf.load(gid, self.outline_scale, &mut pts, &mut ends, 0)?;
                let grid_box = control_box(pts.iter().map(|p| (p.0, p.1)));
                Ok(Glyph { pieces: decompose(&pts, &ends), grid_box })
            }
            None => {
                // CFF: the font's cubics at the requested scale, each point rounded to the
                // grid (what OpenSCAD's output shows FreeType doing at this size).
                let s = self.metric_scale as f64 / 65536.0;
                let mut b = Collect { s, pieces: Vec::new(), start: [0.0; 2], pen: [0.0; 2], points: Vec::new() };
                self.shaper.outline_glyph(ttf_parser::GlyphId(gid), &mut b);
                let grid_box = control_box(b.points.into_iter());
                Ok(Glyph { pieces: b.pieces, grid_box })
            }
        }
    }
}

/// The control box of a glyph's points, snapped out to whole pixels; `None` without ink.
fn control_box(pts: impl Iterator<Item = (i64, i64)>) -> Option<[i64; 4]> {
    let mut b: Option<[i64; 4]> = None;
    for (x, y) in pts {
        b = Some(match b {
            None => [x, y, x, y],
            Some([x0, y0, x1, y1]) => [x0.min(x), y0.min(y), x1.max(x), y1.max(y)],
        });
    }
    let [x0, y0, x1, y1] = b?;
    let g = [pix_floor(x0), pix_floor(y0), pix_ceil(x1), pix_ceil(y1)];
    (g[2] > g[0] && g[3] > g[1]).then_some(g)
}

/// Collects a CFF outline in grid units.
struct Collect {
    s: f64,
    pieces: Vec<Raw>,
    start: [f64; 2],
    pen: [f64; 2],
    /// Every point, on the curve or not, for the control box.
    points: Vec<(i64, i64)>,
}

impl Collect {
    fn pt(&mut self, x: f32, y: f32) -> [f64; 2] {
        let (x, y) = ((f64::from(x) * self.s).round() as i64, (f64::from(y) * self.s).round() as i64);
        self.points.push((x, y));
        [x as f64, y as f64]
    }
}

impl ttf_parser::OutlineBuilder for Collect {
    fn move_to(&mut self, x: f32, y: f32) {
        let p = self.pt(x, y);
        self.start = p;
        self.pen = p;
    }
    fn line_to(&mut self, x: f32, y: f32) {
        let p = self.pt(x, y);
        self.pieces.push(Raw::Line(self.pen, p));
        self.pen = p;
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let (c, p) = (self.pt(x1, y1), self.pt(x, y));
        self.pieces.push(Raw::Quad(self.pen, c, p));
        self.pen = p;
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let (c1, c2, p) = (self.pt(x1, y1), self.pt(x2, y2), self.pt(x, y));
        self.pieces.push(Raw::Cubic(self.pen, c1, c2, p));
        self.pen = p;
    }
    fn close(&mut self) {
        if self.pen != self.start {
            self.pieces.push(Raw::Line(self.pen, self.start));
        }
        self.pen = self.start;
    }
}

/// Turns TrueType contours (grid points flagged on or off the curve) into pieces the way
/// FreeType walks them: two off-curve points in a row imply an on-curve point halfway,
/// halved by integer division, and a contour that starts off the curve starts at its last
/// point, or halfway to it when that is off the curve too.
fn decompose(pts: &[(i64, i64, bool)], ends: &[usize]) -> Vec<Raw> {
    let f = |p: (i64, i64)| [p.0 as f64, p.1 as f64];
    let mid = |a: (i64, i64), b: (i64, i64)| ((a.0 + b.0) / 2, (a.1 + b.1) / 2);
    let mut out = Vec::new();
    let mut first = 0;
    for &last in ends {
        if last < first || last >= pts.len() {
            break;
        }
        let c = &pts[first..=last];
        first = last + 1;
        let xy = |i: usize| (c[i].0, c[i].1);
        let n = c.len();
        // The start point and the order the rest are visited in.
        let (start, order): ((i64, i64), Vec<usize>) = if c[0].2 {
            (xy(0), (1..n).collect())
        } else if c[n - 1].2 {
            (xy(n - 1), (0..n - 1).collect())
        } else {
            (mid(xy(0), xy(n - 1)), (0..n).collect())
        };
        let mut pen = start;
        let mut ctrl: Option<(i64, i64)> = None;
        for i in order {
            let p = xy(i);
            match (c[i].2, ctrl) {
                (true, None) => {
                    out.push(Raw::Line(f(pen), f(p)));
                    pen = p;
                }
                (true, Some(k)) => {
                    out.push(Raw::Quad(f(pen), f(k), f(p)));
                    pen = p;
                    ctrl = None;
                }
                (false, None) => ctrl = Some(p),
                (false, Some(k)) => {
                    let m = mid(k, p);
                    out.push(Raw::Quad(f(pen), f(k), f(m)));
                    pen = m;
                    ctrl = Some(p);
                }
            }
        }
        match ctrl {
            Some(k) => out.push(Raw::Quad(f(pen), f(k), f(start))),
            None => out.push(Raw::Line(f(pen), f(start))),
        }
    }
    out
}

/// The `glyf` and `loca` tables.
struct Glyf<'a> {
    glyf: &'a [u8],
    loca: &'a [u8],
    long: bool,
}

struct Reader<'a> {
    d: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn u8(&mut self) -> Result<u8, String> {
        let v = *self.d.get(self.at).ok_or("glyph data ends early")?;
        self.at += 1;
        Ok(v)
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_be_bytes([self.u8()?, self.u8()?]))
    }
    fn i16(&mut self) -> Result<i16, String> {
        Ok(self.u16()? as i16)
    }
}

impl Glyf<'_> {
    fn data(&self, gid: u16) -> Option<&[u8]> {
        let i = usize::from(gid);
        let (a, b) = if self.long {
            let r = |k: usize| self.loca.get(4 * k..4 * k + 4).map(|s| u32::from_be_bytes([s[0], s[1], s[2], s[3]]) as usize);
            (r(i)?, r(i + 1)?)
        } else {
            let r = |k: usize| self.loca.get(2 * k..2 * k + 2).map(|s| 2 * u16::from_be_bytes([s[0], s[1]]) as usize);
            (r(i)?, r(i + 1)?)
        };
        if b <= a {
            return None;
        }
        self.glyf.get(a..b)
    }

    /// Appends glyph `gid`'s points, scaled to grid units the way FreeType's TrueType
    /// loader does under OpenSCAD's load flags, and its contour ends.
    fn load(&self, gid: u16, scale: i64, pts: &mut Vec<(i64, i64, bool)>, ends: &mut Vec<usize>, depth: u32) -> Result<(), String> {
        if depth > 16 {
            return Err(format!("glyph {gid}: composite glyphs nest too deep"));
        }
        let Some(d) = self.data(gid) else { return Ok(()) };
        let mut r = Reader { d, at: 0 };
        let contours = r.i16()?;
        r.at = 10;
        if contours >= 0 {
            let base = pts.len();
            let mut last = 0usize;
            for _ in 0..contours {
                last = usize::from(r.u16()?);
                ends.push(base + last);
            }
            let n = if contours > 0 { last + 1 } else { 0 };
            let ins = usize::from(r.u16()?);
            r.at += ins;
            let mut flags = Vec::with_capacity(n);
            while flags.len() < n {
                let f = r.u8()?;
                flags.push(f);
                if f & 8 != 0 {
                    for _ in 0..r.u8()? {
                        flags.push(f);
                    }
                }
            }
            flags.truncate(n);
            let mut xs = Vec::with_capacity(n);
            let mut v = 0i64;
            for &f in &flags {
                v += match (f & 2 != 0, f & 16 != 0) {
                    (true, true) => i64::from(r.u8()?),
                    (true, false) => -i64::from(r.u8()?),
                    (false, true) => 0,
                    (false, false) => i64::from(r.i16()?),
                };
                xs.push(v);
            }
            let mut v = 0i64;
            for (k, &f) in flags.iter().enumerate() {
                v += match (f & 4 != 0, f & 32 != 0) {
                    (true, true) => i64::from(r.u8()?),
                    (true, false) => -i64::from(r.u8()?),
                    (false, true) => 0,
                    (false, false) => i64::from(r.i16()?),
                };
                pts.push((mul_fix(xs[k], scale), mul_fix(v, scale), f & 1 != 0));
            }
            return Ok(());
        }
        // A composite: each component loaded in turn, transformed, then moved.
        loop {
            let flags = r.u16()?;
            let child = r.u16()?;
            let (a1, a2) = if flags & 1 != 0 {
                if flags & 2 != 0 {
                    (i64::from(r.i16()?), i64::from(r.i16()?))
                } else {
                    (i64::from(r.u16()?), i64::from(r.u16()?))
                }
            } else if flags & 2 != 0 {
                (i64::from(r.u8()? as i8), i64::from(r.u8()? as i8))
            } else {
                (i64::from(r.u8()?), i64::from(r.u8()?))
            };
            // The 2x2 matrix in 16.16 (F2Dot14 times 4): [xx, xy; yx, yy].
            let mut m: Option<[i64; 4]> = None;
            if flags & 8 != 0 {
                let s = i64::from(r.i16()?) * 4;
                m = Some([s, 0, 0, s]);
            } else if flags & 0x40 != 0 {
                let sx = i64::from(r.i16()?) * 4;
                let sy = i64::from(r.i16()?) * 4;
                m = Some([sx, 0, 0, sy]);
            } else if flags & 0x80 != 0 {
                let xx = i64::from(r.i16()?) * 4;
                let yx = i64::from(r.i16()?) * 4;
                let xy = i64::from(r.i16()?) * 4;
                let yy = i64::from(r.i16()?) * 4;
                m = Some([xx, xy, yx, yy]);
            }
            let base = pts.len();
            self.load(child, scale, pts, ends, depth + 1)?;
            if let Some([xx, xy, yx, yy]) = m {
                for p in &mut pts[base..] {
                    let (x, y) = (p.0, p.1);
                    p.0 = mul_fix(x, xx) + mul_fix(y, xy);
                    p.1 = mul_fix(x, yx) + mul_fix(y, yy);
                }
            }
            let (dx, dy) = if flags & 2 != 0 {
                let (mut x, mut y) = (a1, a2);
                if let (Some([xx, xy, yx, yy]), true) = (m, flags & 0x800 != 0) {
                    // Offsets scaled by the component's own scale (the Apple convention),
                    // only when the font asks for it.
                    let hx = ((xx as f64).hypot(xy as f64)).round() as i64;
                    let hy = ((yy as f64).hypot(yx as f64)).round() as i64;
                    x = mul_fix(x, hx);
                    y = mul_fix(y, hy);
                }
                // Not rounded to the pixel grid even where the component asks for it
                // (ROUND_XY_TO_GRID): at OpenSCAD's size the fonts' own programs turn
                // hinting off, and its output (an accent at 136 units up) shows no rounding.
                (mul_fix(x, scale), mul_fix(y, scale))
            } else {
                // Point matching: a point of the glyph so far meets a point of the component.
                let (k, l) = (a1 as usize, base + a2 as usize);
                let p1 = pts.get(k).ok_or_else(|| format!("glyph {gid}: component anchor point {a1} is out of range"))?;
                let p2 = pts.get(l).ok_or_else(|| format!("glyph {gid}: component anchor point {a2} is out of range"))?;
                (p1.0 - p2.0, p1.1 - p2.1)
            };
            if dx != 0 || dy != 0 {
                for p in &mut pts[base..] {
                    p.0 += dx;
                    p.1 += dy;
                }
            }
            if flags & 0x20 == 0 {
                break;
            }
        }
        Ok(())
    }
}

// ---- finding fonts ------------------------------------------------------------------------

/// A face in a font file, with the names fontconfig would index it by.
#[derive(Clone, Debug)]
struct FaceInfo {
    path: PathBuf,
    index: u32,
    families: Vec<String>,
    styles: Vec<String>,
    weight: u16,
    width: u16,
    slant: u16,
}

/// The face OpenSCAD's fontconfig lookup picks.
#[derive(Clone, Debug)]
pub struct Found {
    pub path: PathBuf,
    pub index: u32,
    pub family: String,
    pub style: String,
}

/// What a fontconfig pattern such as `"Liberation Sans:style=Bold"` asks for.
#[derive(Clone, Debug, Default, PartialEq)]
struct Pattern {
    families: Vec<String>,
    style: Option<String>,
    weight: Option<u16>,
    slant: Option<u16>,
}

/// OpenSCAD's font when `font` is empty.
pub const DEFAULT_FONT: &str = "Liberation Sans:style=Regular";

fn parse_pattern(s: &str) -> Pattern {
    // Split on unescaped ':' and ','; a backslash escapes the next character.
    let mut parts: Vec<String> = vec![String::new()];
    let mut fams: Vec<String> = Vec::new();
    let mut in_family = true;
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                if let Some(n) = chars.next() {
                    parts.last_mut().unwrap().push(n);
                }
            }
            ',' if in_family => {
                fams.push(std::mem::take(parts.last_mut().unwrap()));
            }
            ':' => {
                if in_family {
                    fams.push(std::mem::take(parts.last_mut().unwrap()));
                    in_family = false;
                    parts.clear();
                }
                parts.push(String::new());
            }
            c => parts.last_mut().unwrap().push(c),
        }
    }
    if in_family {
        fams.push(parts.pop().unwrap_or_default());
        parts.clear();
    }
    let mut p = Pattern { families: fams.into_iter().map(|f| f.trim().to_string()).filter(|f| !f.is_empty()).collect(), ..Default::default() };
    for part in parts {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        match part.split_once('=') {
            Some((k, v)) => {
                let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
                match k.as_str() {
                    "style" => p.style = Some(v.to_string()),
                    "weight" => p.weight = v.parse::<f64>().ok().map(fc_weight_to_os2).or_else(|| named_weight(v)),
                    "slant" => p.slant = v.parse::<u16>().ok().or_else(|| named_slant(v)),
                    _ => {}
                }
            }
            None => {
                if let Some(w) = named_weight(part) {
                    p.weight = Some(w);
                } else if let Some(s) = named_slant(part) {
                    p.slant = Some(s);
                }
            }
        }
    }
    p
}

/// fontconfig's weight names, on the OpenType 100-900 scale.
fn named_weight(s: &str) -> Option<u16> {
    Some(match squash(s).as_str() {
        "thin" => 100,
        "extralight" | "ultralight" => 200,
        "light" => 300,
        "demilight" | "semilight" => 350,
        "book" => 380,
        "regular" | "normal" => 400,
        "medium" => 500,
        "demibold" | "semibold" => 600,
        "bold" => 700,
        "extrabold" | "ultrabold" => 800,
        "black" | "heavy" => 900,
        "extrablack" | "ultrablack" => 1000,
        _ => return None,
    })
}

/// fontconfig's slants: roman 0, italic 100, oblique 110.
fn named_slant(s: &str) -> Option<u16> {
    Some(match squash(s).as_str() {
        "roman" => 0,
        "italic" => 100,
        "oblique" => 110,
        _ => return None,
    })
}

/// A fontconfig weight (0-215) on the OpenType scale, by fontconfig's own table.
fn fc_weight_to_os2(w: f64) -> u16 {
    const MAP: [(f64, f64); 12] = [(0.0, 100.0), (40.0, 200.0), (50.0, 300.0), (55.0, 350.0), (75.0, 380.0), (80.0, 400.0), (100.0, 500.0), (180.0, 600.0), (200.0, 700.0), (205.0, 800.0), (210.0, 900.0), (215.0, 1000.0)];
    let w = w.clamp(0.0, 215.0);
    for k in 1..MAP.len() {
        let (a, b) = (MAP[k - 1], MAP[k]);
        if w <= b.0 {
            return (a.1 + (w - a.0) / (b.0 - a.0) * (b.1 - a.1)).round() as u16;
        }
    }
    1000
}

/// Case and blanks ignored, as fontconfig compares family and style names.
fn squash(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).flat_map(char::to_lowercase).collect()
}

/// Words of a style name read as a weight and a slant.
fn style_words(style: &str) -> (Option<u16>, Option<u16>) {
    let s = squash(style);
    let slant = if s.contains("italic") {
        Some(100)
    } else if s.contains("oblique") {
        Some(110)
    } else {
        None
    };
    let mut weight = None;
    for (word, w) in [("extralight", 200), ("ultralight", 200), ("semibold", 600), ("demibold", 600), ("extrabold", 800), ("ultrabold", 800), ("thin", 100), ("light", 300), ("medium", 500), ("bold", 700), ("black", 900), ("heavy", 900), ("regular", 400), ("book", 380)] {
        if s.contains(word) {
            weight = Some(w);
            break;
        }
    }
    (weight, slant)
}

/// Generic families OpenSCAD's bundled configuration maps to its Liberation fonts. Its
/// `sans-serif` rule is not listed: OpenSCAD's fontconfig does not apply it (on Windows
/// it answers `sans-serif` with whatever installed font scores best), so that name is an
/// error here rather than a different font.
const ALIASES: [(&str, &str); 2] = [("serif", "Liberation Serif"), ("monospace", "Liberation Mono")];

/// Finds the face a font name names.
pub fn find_face(font: &str) -> Result<Found, String> {
    let name = font.trim();
    let name = if name.is_empty() { DEFAULT_FONT } else { name };
    let mut pat = parse_pattern(name);
    if pat.families.is_empty() {
        pat.families.push("Liberation Sans".into());
    }
    let faces = font_index();
    for fam in &pat.families {
        let key = squash(fam);
        let key = ALIASES.iter().find(|(a, _)| squash(a) == key).map_or(key, |(_, to)| squash(to));
        let cands: Vec<&FaceInfo> = faces.iter().filter(|f| f.families.iter().any(|n| squash(n) == key)).collect();
        if cands.is_empty() {
            continue;
        }
        let pick = pick_style(&cands, &pat);
        let family = pick.families.iter().find(|n| squash(n) == key).cloned().unwrap_or_else(|| fam.clone());
        return Ok(Found { path: pick.path.clone(), index: pick.index, family, style: pick.styles.first().cloned().unwrap_or_default() });
    }
    Err(format!(
        "font \"{name}\" was not found (searched {}); OpenSCAD's fontconfig would draw some other installed font instead",
        font_dirs().iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
    ))
}

fn pick_style<'f>(cands: &[&'f FaceInfo], pat: &Pattern) -> &'f FaceInfo {
    if let Some(style) = &pat.style {
        let s = squash(style);
        if let Some(f) = cands.iter().find(|f| f.styles.iter().any(|n| squash(n) == s)) {
            return f;
        }
    }
    let (sw, ss) = pat.style.as_deref().map_or((None, None), style_words);
    let want_w = pat.weight.or(sw).unwrap_or(400);
    let want_s = pat.slant.or(ss).unwrap_or(0);
    // fontconfig's order of importance: slant before weight before width.
    cands.iter().min_by_key(|f| (u16::from(f.slant != want_s), (i32::from(f.weight) - i32::from(want_w)).abs(), (i32::from(f.width) - 5).abs())).copied().unwrap_or(cands[0])
}

/// The folders searched, in order: OpenSCAD's bundled fonts, OPENSCAD_FONT_PATH, then the
/// user's and the system's font folders.
pub fn font_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let home = env("HOME").or_else(|| env("USERPROFILE"));
    // OpenSCAD's own fonts folder, next to the executable.
    if let Some(exe) = env("OPENSCAD").or_else(|| env("ISC_OPENSCAD")) {
        if let Some(dir) = exe.parent() {
            dirs.push(dir.join("fonts"));
        }
    }
    for k in ["ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"] {
        if let Some(pf) = env(k) {
            dirs.push(pf.join("OpenSCAD").join("fonts"));
            dirs.push(pf.join("OpenSCAD (Nightly)").join("fonts"));
        }
    }
    for d in ["/usr/share/openscad/fonts", "/usr/local/share/openscad/fonts", "/Applications/OpenSCAD.app/Contents/Resources/fonts"] {
        dirs.push(PathBuf::from(d));
    }
    if let Some(paths) = std::env::var_os("OPENSCAD_FONT_PATH") {
        dirs.extend(std::env::split_paths(&paths));
    }
    if let Some(h) = &home {
        dirs.push(h.join(".fonts"));
    }
    if let Some(w) = env("WINDIR").or_else(|| env("SystemRoot")) {
        dirs.push(w.join("Fonts"));
    }
    if let Some(l) = env("LOCALAPPDATA") {
        dirs.push(l.join("Microsoft").join("Windows").join("Fonts"));
    }
    if let Some(h) = &home {
        dirs.push(h.join(".local").join("share").join("fonts"));
        dirs.push(h.join("Library").join("Fonts"));
    }
    for d in ["/usr/local/share/fonts", "/usr/share/fonts", "/System/Library/Fonts", "/Library/Fonts"] {
        dirs.push(PathBuf::from(d));
    }
    let mut seen = std::collections::HashSet::new();
    dirs.retain(|d| d.is_dir() && seen.insert(d.canonicalize().unwrap_or_else(|_| d.clone())));
    dirs
}

/// Every face in the font folders, read once.
fn font_index() -> &'static [FaceInfo] {
    static INDEX: OnceLock<Vec<FaceInfo>> = OnceLock::new();
    INDEX.get_or_init(|| {
        let mut files = Vec::new();
        for d in font_dirs() {
            collect_files(&d, 0, &mut files);
        }
        let mut faces = Vec::new();
        for f in files {
            read_faces(&f, &mut faces);
        }
        faces
    })
}

fn collect_files(dir: &Path, depth: u32, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            if depth < 8 {
                collect_files(&p, depth + 1, out);
            }
        } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
            if matches!(ext.to_ascii_lowercase().as_str(), "ttf" | "otf" | "ttc" | "otc") {
                out.push(p);
            }
        }
    }
}

/// Reads the names of each face in a font file without reading the whole file.
fn read_faces(path: &Path, out: &mut Vec<FaceInfo>) {
    let Ok(mut f) = File::open(path) else { return };
    let mut at = |off: u64, len: usize| -> Option<Vec<u8>> {
        f.seek(SeekFrom::Start(off)).ok()?;
        let mut b = vec![0u8; len];
        f.read_exact(&mut b).ok()?;
        Some(b)
    };
    let Some(head) = at(0, 12) else { return };
    let be32 = |b: &[u8], i: usize| u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let offsets: Vec<u32> = if &head[0..4] == b"ttcf" {
        let n = be32(&head, 8).min(256) as usize;
        match at(12, 4 * n) {
            Some(b) => (0..n).map(|i| be32(&b, 4 * i)).collect(),
            None => return,
        }
    } else {
        vec![0]
    };
    for (index, off) in offsets.into_iter().enumerate() {
        let Some(dir) = at(u64::from(off), 12) else { continue };
        let n = usize::from(u16::from_be_bytes([dir[4], dir[5]])).min(512);
        let Some(recs) = at(u64::from(off) + 12, 16 * n) else { continue };
        let mut table = |tag: &[u8; 4]| -> Option<Vec<u8>> {
            (0..n).find(|i| &recs[16 * i..16 * i + 4] == tag).and_then(|i| {
                let (o, l) = (be32(&recs, 16 * i + 8), be32(&recs, 16 * i + 12));
                if l > 1 << 22 {
                    return None;
                }
                at(u64::from(o), l as usize)
            })
        };
        let (Some(name), os2) = (table(b"name"), table(b"OS/2")) else { continue };
        let Some(names) = ttf_parser::name::Table::parse(&name) else { continue };
        let mut families = Vec::new();
        let mut styles = Vec::new();
        for id in [16u16, 1, 21] {
            for n in names.names.into_iter().filter(|n| n.name_id == id && n.is_unicode()) {
                if let Some(s) = n.to_string() {
                    if !families.contains(&s) {
                        families.push(s);
                    }
                }
            }
        }
        for id in [17u16, 2, 22] {
            for n in names.names.into_iter().filter(|n| n.name_id == id && n.is_unicode()) {
                if let Some(s) = n.to_string() {
                    if !styles.contains(&s) {
                        styles.push(s);
                    }
                }
            }
        }
        let (mut weight, mut width, mut slant) = (400, 5, 0);
        if let Some(t) = os2.as_deref().and_then(ttf_parser::os2::Table::parse) {
            weight = t.weight().to_number();
            width = t.width().to_number();
            slant = match t.style() {
                ttf_parser::Style::Normal => 0,
                ttf_parser::Style::Italic => 100,
                ttf_parser::Style::Oblique => 110,
            };
        }
        if !families.is_empty() {
            out.push(FaceInfo { path: path.to_path_buf(), index: index as u32, families, styles, weight, width, slant });
        }
    }
}

/// Font files, read once each.
fn font_data(path: &Path) -> Result<Arc<Vec<u8>>, String> {
    static DATA: OnceLock<Mutex<HashMap<PathBuf, Arc<Vec<u8>>>>> = OnceLock::new();
    let map = DATA.get_or_init(Default::default);
    if let Some(d) = map.lock().unwrap().get(path) {
        return Ok(d.clone());
    }
    let d = Arc::new(std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?);
    map.lock().unwrap().insert(path.to_path_buf(), d.clone());
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns() {
        let p = parse_pattern("Liberation Sans:style=Bold");
        assert_eq!(p.families, vec!["Liberation Sans"]);
        assert_eq!(p.style.as_deref(), Some("Bold"));
        let p = parse_pattern("Liberation Mono:bold:italic");
        assert_eq!((p.weight, p.slant), (Some(700), Some(100)));
        let p = parse_pattern("A,B\\:C:weight=200");
        assert_eq!(p.families, vec!["A", "B:C"]);
        assert_eq!(p.weight, Some(700));
    }

    #[test]
    fn fixed_point() {
        assert_eq!(mul_fix(1409, 4444160), 95548);
        assert_eq!(mul_fix(-0x8000, 1), -1);
        assert_eq!(div_fix(138880, 2048), 4444160);
        assert_eq!((pix_floor(-1), pix_ceil(1)), (-64, 64));
    }
}
