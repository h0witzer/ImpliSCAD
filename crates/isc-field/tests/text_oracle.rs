//! `text()` against OpenSCAD: the nightly at `C:\Program Files\OpenSCAD (Nightly)\openscad.com`
//! (or ISC_OPENSCAD) lays out every case in one run; skipped when it is not installed.
//!
//! OpenSCAD's own text is polygons whose vertices it samples on the glyph curves. Each case
//! is extruded to its own layer, so one STL holds them all and a vertex's height says which
//! case it belongs to; the same run writes the .csg, whose normalized `text()` calls are
//! what `text::layout_call` reads. Checked for each case:
//!
//! - every OpenSCAD vertex lies within `PLACE * size` of one of our pieces, plus `SNAP *
//!   size` where OpenSCAD aligns by a pixel-snapped box, plus the vertex's own
//!   single-precision rounding (the STL);
//! - our bounds match the bounds of OpenSCAD's vertices within the same allowance plus how
//!   far a chord of the sampled curve can fall inside it.
//!
//! Our curves are the font's own, unrounded; OpenSCAD's are FreeType's and HarfBuzz's,
//! rounded to a grid of `size * 1e-5` and, for most TrueType fonts, scaled by a whole
//! number of pixels per em (about 6.4e-5 smaller). Measured over these cases the
//! placement differs by at most 9.8e-5 * size (`PLACE` leaves a margin for longer strings,
//! whose rounded advances add up); the box `valign` reads (or a vertical layout's
//! `halign`) is snapped out to a whole pixel, `size * 6.4e-4`.

use std::path::PathBuf;
use std::process::Command;

use isc_field::geom::{Aabb2, V2};
use isc_field::solid::Piece;
use isc_field::text;

fn openscad() -> Option<PathBuf> {
    let p = std::env::var_os("ISC_OPENSCAD").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Program Files\OpenSCAD (Nightly)\openscad.com"));
    p.exists().then_some(p)
}

/// The placement allowance, as a multiple of `size`.
const PLACE: f64 = 1.5e-4;
/// One pixel at OpenSCAD's request, as a multiple of `size`: the most an aligned box moves.
const SNAP: f64 = 6.4e-4;

/// `$fn` for every case: OpenSCAD then samples each curve in `FN / 8 + 1` chords.
const FN: u32 = 80;
const SEGMENTS: f64 = (FN / 8 + 1) as f64;

/// The cases, as `text()` argument lists; `true` marks a case asserted within the allowance.
const CASES: &[(&str, bool)] = &[
    // Default font, kerning, words, digits, punctuation.
    (r#""AV""#, true),
    (r#""To Ty Wa LT""#, true),
    (r#""Hello, World""#, true),
    (r#""0123456789""#, true),
    (r#""(.,;:!?) [x] {y} #$%&*+-=/@ ~^_|""#, true),
    (r#""The quick brown fox jumps over the lazy dog""#, true),
    // Fonts and styles.
    (r#""Bold AV", font = "Liberation Sans:style=Bold""#, true),
    (r#""Italic Wy", font = "Liberation Sans:style=Italic""#, true),
    (r#""Serif To", font = "Liberation Serif""#, true),
    (r#""Serif Bold", font = "Liberation Serif:style=Bold""#, true),
    (r#""Mono 123", font = "Liberation Mono""#, true),
    (r#""Mono Bold", font = "Liberation Mono:style=Bold""#, true),
    (r#""BoldItalic", font = "Liberation Serif:style=Bold Italic""#, true),
    (r#""Weight", font = "Liberation Sans:weight=bold""#, true),
    (r#""Const", font = "Liberation Mono:bold""#, true),
    (r#""Alias", font = "serif""#, true),
    (r#""Alias", font = "monospace""#, true),
    (r#""Nope", font = "Liberation Sans:style=Nope""#, true),
    // Sizes, spacing, em.
    (r#""Small", size = 0.5"#, true),
    (r#""Inch", size = 25.4"#, true),
    (r#""Wide", size = 4, spacing = 1.5"#, true),
    (r#""Tight AV", spacing = 0.8"#, true),
    (r#""Em", em = 12"#, true),
    // Alignment.
    (r#""Agj", halign = "left", valign = "baseline""#, true),
    (r#""Agj", halign = "center", valign = "top""#, true),
    (r#""Agj", halign = "right", valign = "center""#, true),
    (r#""Agj", halign = "center", valign = "bottom""#, true),
    (r#""Agj", halign = "right", valign = "top", spacing = 1.3"#, true),
    // Directions.
    (r#""abc AV", direction = "rtl""#, true),
    (r#""AbCg", direction = "ttb""#, true),
    (r#""AbCg", direction = "btt""#, true),
    (r#""Ttb", direction = "ttb", halign = "left", valign = "center""#, true),
    (r#""Ttb", direction = "ttb", halign = "right", valign = "bottom""#, true),
    (r#""Ttb", direction = "ttb", halign = "center", valign = "top", spacing = 1.2"#, true),
    // Composite glyphs (accents) and other scripts.
    (r#""Ťéšt ÅÄÖ ñ ç ĳ""#, true),
    (r#""é""#, true),
    (r#""Å""#, true),
    (r#""Ä""#, true),
    (r#""ñ""#, true),
    (r#""ç""#, true),
    (r#""Ť""#, true),
    (r#""ĳ""#, true),
    (r#""š""#, true),
    (r#""Αλφάβητο""#, true),
    (r#""Привет, мир""#, true),
    (r#""שלום עולם""#, true),
    (r#""שָׁלוֹם""#, true),
    (r#""fi ffl", language = "tr""#, true),
    (r#""Script", script = "latn""#, true),
    (r#""""#, true),
    (r#"" ""#, true),
    // System fonts, when installed (skipped when ours does not find them).
    (r#""Arial AV", font = "Arial""#, true),
    (r#""مرحبا بالعالم", font = "Arial""#, true),
    (r#""Times To", font = "Times New Roman:style=Bold""#, true),
    (r#""Consolas {}", font = "Consolas""#, true),
    (r#""Segoe UI", font = "Segoe UI""#, true),
    // CFF (cubic) outlines.
    (r#""日本語 AV", font = "Source Han Sans JP""#, true),
    (r#""ゴシック体", font = "Source Han Sans JP:style=Bold", halign = "center", valign = "center""#, true),
    // Odd inputs.
    (r#""abc שלום""#, true),
    // Overlapping glyphs: OpenSCAD's union adds vertices where two glyphs' chords cross,
    // which are off the curves by up to a chord's sag; measured, not asserted.
    (r#""Overlap", spacing = 0.3"#, false),
    (r#""Neg", size = -5"#, true),
    (r#""Zero", size = 0"#, true),
    (r#""Base", direction = "ttb", valign = "baseline""#, true),
    (r#""rtl AV", direction = "rtl", halign = "right", valign = "top""#, true),
    (r#""עברית", font = "Liberation Serif:style=Bold""#, true),
    (r#""עברית", font = "Liberation Mono""#, true),
    // Tahoma's own hinting program stays on at OpenSCAD's 2170 pixels per em, so FreeType
    // moves its points vertically by up to a pixel; measured, not asserted.
    (r#""سلام عليكم", font = "Tahoma""#, false),
    (r#""Tahoma AV", font = "Tahoma""#, false),
    // A control character draws the font's missing-glyph box. (Not a newline: OpenSCAD's
    // .csg export writes it raw, and on Windows as CR LF, so it does not survive the trip.)
    (r#""b\tc""#, true),
];

fn dist_piece(p: V2, piece: &Piece) -> f64 {
    let eval = |t: f64| -> (V2, V2, V2) {
        match *piece {
            Piece::Line([a, b]) => (a + (b - a) * t, b - a, V2::new(0.0, 0.0)),
            Piece::Quad([a, b, c]) => {
                let s = 1.0 - t;
                (a * (s * s) + b * (2.0 * s * t) + c * (t * t), ((b - a) * s + (c - b) * t) * 2.0, (a - b * 2.0 + c) * 2.0)
            }
            Piece::Cubic([a, b, c, d]) => {
                let s = 1.0 - t;
                let pt = a * (s * s * s) + b * (3.0 * s * s * t) + c * (3.0 * s * t * t) + d * (t * t * t);
                let d1 = ((b - a) * (s * s) + (c - b) * (2.0 * s * t) + (d - c) * (t * t)) * 3.0;
                let d2 = ((c - b * 2.0 + a) * s + (d - c * 2.0 + b) * t) * 6.0;
                (pt, d1, d2)
            }
            Piece::Arc { .. } | Piece::Ellipse { .. } => unreachable!("glyphs have no arcs"),
        }
    };
    if let Piece::Line([a, b]) = *piece {
        let ab = b - a;
        let l2 = ab.dot(ab);
        let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
        return (a + ab * t - p).len();
    }
    const N: usize = 48;
    let mut best = (f64::INFINITY, 0.0);
    for k in 0..=N {
        let t = k as f64 / N as f64;
        let d = (eval(t).0 - p).len();
        if d < best.0 {
            best = (d, t);
        }
    }
    // Newton on (B(t) - p) . B'(t) = 0 from the best sample.
    let mut t = best.1;
    for _ in 0..30 {
        let (b, d1, d2) = eval(t);
        let f = (b - p).dot(d1);
        let fp = d1.dot(d1) + (b - p).dot(d2);
        if fp.abs() < 1e-300 {
            break;
        }
        let nt = (t - f / fp).clamp(0.0, 1.0);
        if (nt - t).abs() < 1e-16 {
            t = nt;
            break;
        }
        t = nt;
    }
    best.0.min((eval(t).0 - p).len())
}

/// The box of a piece's control points, which holds the curve.
fn hull_box(p: &Piece) -> Aabb2 {
    let pts: &[V2] = match p {
        Piece::Line(q) => q,
        Piece::Quad(q) => q,
        Piece::Cubic(q) => q,
        Piece::Arc { .. } | Piece::Ellipse { .. } => unreachable!("glyphs have no arcs"),
    };
    pts.iter().fold(Aabb2::EMPTY, |b, &q| b.add_point(q))
}

fn box_dist(p: V2, b: &Aabb2) -> f64 {
    let dx = (b.min.x - p.x).max(0.0).max(p.x - b.max.x);
    let dy = (b.min.y - p.y).max(0.0).max(p.y - b.max.y);
    (dx * dx + dy * dy).sqrt()
}

/// How far, along an axis, a curve's extreme can lie beyond its `SEGMENTS` uniform samples.
fn chord_sag(p: &Piece) -> f64 {
    let n2 = SEGMENTS * SEGMENTS;
    match *p {
        Piece::Line(_) => 0.0,
        Piece::Quad([a, b, c]) => (a - b * 2.0 + c).len() / (4.0 * n2),
        Piece::Cubic([a, b, c, d]) => 3.0 * (a - b * 2.0 + c).len().max((b - c * 2.0 + d).len()) / (4.0 * n2),
        Piece::Arc { .. } | Piece::Ellipse { .. } => unreachable!("glyphs have no arcs"),
    }
}

fn read_stl(src: &str) -> Vec<[f64; 3]> {
    src.lines()
        .filter_map(|l| {
            let mut w = l.split_whitespace();
            (w.next() == Some("vertex")).then(|| {
                let v: Vec<f64> = w.map(|x| x.parse().unwrap()).collect();
                [v[0], v[1], v[2]]
            })
        })
        .collect()
}

#[test]
fn lowers_to_an_outline() {
    let src = r#"linear_extrude(height = 2) { text(text = "Hi", size = 10, spacing = 1, font = "", direction = "ltr", language = "en", script = "Latn", halign = "center", valign = "default", $fn = 0, $fa = 12, $fs = 2); }"#;
    let m = isc_field::read(src, &Default::default()).unwrap();
    let isc_field::Solid::Extrude { shape, h } = &m.solid else { panic!("{:?}", m.solid) };
    assert_eq!(*h, 2.0);
    let isc_field::Shape2::Outline(o) = &**shape else { panic!("{shape:?}") };
    // "Hi" centered: H and i in Liberation Sans, straight pieces only.
    assert!(o.pieces.iter().all(|p| matches!(p, Piece::Line(_))));
    assert!(o.bounds.min.x < 0.0 && o.bounds.max.x > 0.0 && (o.bounds.min.y - 0.0).abs() < 1e-12);
    // An empty string draws nothing.
    let m = isc_field::read(r#"linear_extrude(height = 2) text(text = "");"#, &Default::default()).unwrap();
    assert!(matches!(m.solid, isc_field::Solid::Empty), "{:?}", m.solid);
}

#[test]
fn unknown_font_is_an_error() {
    let t = text::Text { text: "x", font: "No Such Font Anywhere", ..Default::default() };
    let e = text::layout(&t).unwrap_err();
    assert!(e.contains("No Such Font Anywhere") && e.contains("not found"), "{e}");
}

#[test]
fn text_matches_openscad() {
    let Some(exe) = openscad() else {
        eprintln!("OpenSCAD not found; skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("isc-text-oracle-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut scad = String::new();
    for (k, (args, _)) in CASES.iter().enumerate() {
        scad.push_str(&format!("translate([0, 0, {}]) linear_extrude(1) text({args}, $fn = {FN});\n", 3 * k));
    }
    let src = dir.join("cases.scad");
    std::fs::write(&src, &scad).unwrap();
    let (csg, stl) = (dir.join("cases.csg"), dir.join("cases.stl"));
    let out = Command::new(&exe).arg("-o").arg(&csg).arg("-o").arg(&stl).arg(&src).output().unwrap();
    assert!(stl.exists() && csg.exists(), "OpenSCAD failed: {}", String::from_utf8_lossy(&out.stderr));
    let verts = read_stl(&std::fs::read_to_string(&stl).unwrap());
    let calls = isc_csg::parse(&std::fs::read_to_string(&csg).unwrap()).unwrap();
    assert_eq!(calls.len(), CASES.len(), "one top-level call per case");

    let f32_err = |v: V2| (v.x.abs() + v.y.abs()) * f64::powi(2.0, -24);
    let (mut checked, mut passed, mut skipped) = (0, 0, 0);
    // The worst vertex where alignment reads no box, and where it reads a snapped one.
    let (mut worst, mut worst_snap) = ((0.0f64, ""), (0.0f64, ""));
    let mut failures = Vec::new();
    for (k, (args, exact)) in CASES.iter().enumerate() {
        // multmatrix { linear_extrude { text } }
        let mut c = &calls[k];
        while c.name != "text" {
            c = &c.children[0];
        }
        let size = c.named("size").and_then(|v| v.as_num()).unwrap().abs();
        let arg = |n: &str| match c.named(n) {
            Some(isc_csg::Value::Str(s)) => s.clone(),
            _ => String::new(),
        };
        let vertical = matches!(arg("direction").as_str(), "ttb" | "btt");
        let snaps = if vertical { matches!(arg("halign").as_str(), "left" | "right") } else { matches!(arg("valign").as_str(), "top" | "center" | "bottom") };
        let allow = (PLACE + if snaps { SNAP } else { 0.0 }) * size;
        // For reporting as a multiple of the size (a zero size draws nothing).
        let per = if size > 0.0 { size } else { 1.0 };
        let laid = match text::layout_call(c) {
            Ok(l) => l,
            Err(e) if e.contains("not found") => {
                eprintln!("skip  {args}: {e}");
                skipped += 1;
                continue;
            }
            Err(e) => panic!("{args}: {e}"),
        };
        checked += 1;
        let z = (3 * k) as f64;
        let mut pts: Vec<V2> = verts.iter().filter(|v| v[2] == z).map(|v| V2::new(v[0], v[1])).collect();
        pts.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
        pts.dedup();
        let pieces: &[Piece] = laid.outline.as_ref().map_or(&[], |o| &o.pieces);
        let ours = laid.outline.as_ref().map_or(Aabb2::EMPTY, |o| o.bounds);
        let boxes: Vec<Aabb2> = pieces.iter().map(hull_box).collect();

        // Vertices on pieces.
        let mut case_worst = 0.0f64;
        let mut over = 0;
        for &p in &pts {
            let mut d = f64::INFINITY;
            for (piece, b) in pieces.iter().zip(&boxes) {
                if box_dist(p, b) < d {
                    d = d.min(dist_piece(p, piece));
                }
            }
            case_worst = case_worst.max(d / per);
            if d > allow + f32_err(p) {
                over += 1;
            }
        }

        // Bounds.
        let theirs = pts.iter().fold(Aabb2::EMPTY, |b, &p| b.add_point(p));
        let sag = pieces.iter().map(chord_sag).fold(0.0, f64::max);
        let mut bounds_off = 0.0f64;
        if !pts.is_empty() || !pieces.is_empty() {
            for (a, b) in [(ours.min.x, theirs.min.x), (ours.min.y, theirs.min.y), (ours.max.x, theirs.max.x), (ours.max.y, theirs.max.y)] {
                bounds_off = bounds_off.max((a - b).abs());
            }
        }
        let far = V2::new(theirs.max.x.abs().max(theirs.min.x.abs()), theirs.max.y.abs().max(theirs.min.y.abs()));
        let bounds_tol = sag + allow + f32_err(far);
        let bounds_ok = (pts.is_empty() && pieces.is_empty()) || bounds_off <= bounds_tol;

        let ok = over == 0 && bounds_ok;
        println!(
            "{} {args}: {} vertices, {} pieces, worst {:.2e} * size (allowed {:.2e}), {over} beyond, bounds off {:.2e} * size (allowed {:.2e})",
            if ok {
                "ok  "
            } else if *exact {
                "FAIL"
            } else {
                "off "
            },
            pts.len(),
            pieces.len(),
            case_worst,
            allow / per,
            bounds_off / per,
            bounds_tol / per
        );
        if *exact {
            let w = if snaps { &mut worst_snap } else { &mut worst };
            if case_worst > w.0 {
                *w = (case_worst, args);
            }
            if ok {
                passed += 1;
            } else {
                failures.push(*args);
            }
        }
    }
    println!(
        "{checked} cases checked ({skipped} skipped for fonts not found), {passed} asserted cases passed; worst vertex {:.3e} * size in {} ({:.3e} * size in {} where alignment snaps)",
        worst.0, worst.1, worst_snap.0, worst_snap.1
    );
    let _ = std::fs::remove_dir_all(&dir);
    assert!(failures.is_empty(), "cases off: {failures:?}");
}
