use super::*;
use crate::geom::V3;
use crate::solid::{Shape2, Solid, Union};
use crate::zero::Cone;

fn v(x: f64, y: f64) -> V2 {
    V2::new(x, y)
}

fn casteljau(pts: &[V2], t: f64) -> V2 {
    let mut q = [ZERO; 4];
    q[..pts.len()].copy_from_slice(pts);
    for n in (1..pts.len()).rev() {
        for i in 0..n {
            q[i] = q[i] * (1.0 - t) + q[i + 1] * t;
        }
    }
    q[0]
}

/// The piece at t in [0, 1], written out from its fields alone (de Casteljau, or the angle
/// a0 + t (a1 - a0) put into cos and sin): what the brute forces below sample.
fn sample(q: &Piece, t: f64) -> V2 {
    match *q {
        Piece::Arc { c, r, a0, a1 } => {
            let a = a0 + t * (a1 - a0).clamp(-TAU, TAU);
            c + v(a.cos(), a.sin()) * r
        }
        Piece::Ellipse { c, major, ratio, t0, t1 } => {
            let a = t0 + t * (t1 - t0).clamp(-TAU, TAU);
            c + major * a.cos() + v(-major.y, major.x) * (ratio * a.sin())
        }
        _ => casteljau(q.points(), t),
    }
}

/// The least of d over [0, 1] by brute force: n samples, then a golden-section search
/// about every local minimum among them.
fn least(d: impl Fn(f64) -> f64, n: usize) -> f64 {
    let s: Vec<f64> = (0..=n).map(|i| d(i as f64 / n as f64)).collect();
    let mut best = f64::INFINITY;
    for i in 0..=n {
        if (i > 0 && s[i - 1] < s[i]) || (i < n && s[i + 1] < s[i]) {
            continue;
        }
        let (mut lo, mut hi) = (i.saturating_sub(1) as f64 / n as f64, (i + 1).min(n) as f64 / n as f64);
        let g = (5f64.sqrt() - 1.0) / 2.0;
        for _ in 0..100 {
            let (a, b) = (hi - g * (hi - lo), lo + g * (hi - lo));
            if d(a) < d(b) {
                hi = b;
            } else {
                lo = a;
            }
        }
        best = best.min(d(0.5 * (lo + hi))).min(s[i]);
    }
    best
}

/// The distance by brute force: dense samples of every piece, refined.
fn brute(o: &Outline, p: V2) -> f64 {
    o.pieces.iter().map(|q| least(|t| (sample(q, t) - p).len(), 1000)).fold(f64::INFINITY, f64::min)
}

/// Dense chords of an outline's pieces, each piece's first and last chord ending at its
/// contour's joints, and its fill rule: the fill by brute force.
struct Chords {
    segs: Vec<(V2, V2)>,
    fill: Fill,
}

impl Chords {
    fn of(o: &Outline) -> Chords {
        const N: usize = 4000;
        let mut segs = Vec::new();
        for (q, e) in o.pieces.iter().zip(&o.ends) {
            let pts: Vec<V2> = (0..=N).map(|i| if i == 0 { e[0] } else if i == N { e[1] } else { sample(q, i as f64 / N as f64) }).collect();
            segs.extend(pts.windows(2).map(|w| (w[0], w[1])));
        }
        Chords { segs, fill: o.fill }
    }

    /// The chords' signed crossings of the level line at y, as (x, sign).
    fn level(&self, y: f64) -> Vec<(f64, i32)> {
        self.segs.iter().filter(|(a, b)| (a.y > y) != (b.y > y)).map(|&(a, b)| (a.x + (y - a.y) / (b.y - a.y) * (b.x - a.x), if b.y > a.y { 1 } else { -1 })).collect()
    }

    fn inside_on(&self, level: &[(f64, i32)], p: V2) -> bool {
        self.fill.filled(level.iter().filter(|c| p.x < c.0).map(|c| c.1).sum())
    }

    fn inside(&self, p: V2) -> bool {
        self.inside_on(&self.level(p.y), p)
    }
}

/// The fill rule by brute force, once.
fn brute_inside(o: &Outline, p: V2) -> bool {
    Chords::of(o).inside(p)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn points(b: Aabb2, n: usize, seed: u64) -> Vec<V2> {
    let mut r = Rng(seed);
    let (lo, sz) = (b.min - (b.max - b.min) * 0.2, (b.max - b.min) * 1.4);
    (0..n).map(|_| lo + v(r.next() * sz.x, r.next() * sz.y)).collect()
}

/// Points on the pieces and just off them, both ways, at several distances.
fn near(o: &Outline) -> Vec<V2> {
    let mut out = Vec::new();
    for q in &o.pieces {
        for i in 0..=8 {
            let t = i as f64 / 8.0;
            let e = q.taylor(t)[0];
            let nrm = v(-e.y, e.x) * (1.0 / e.len());
            for h in [0.0, 1e-9, -1e-9, 1e-4, -1e-4, 0.05, -0.05, 0.7, -0.7] {
                out.push(q.at(t) + nrm * h);
            }
        }
    }
    out
}

/// The distance against brute force and the sign against the brute-force fill rule;
/// returns the worst difference in the distance.
fn check(o: &Outline, n: usize) -> f64 {
    let mut pts = points(o.bounds, n, 0x9e37_79b9_7f4a_7c15);
    pts.extend(near(o));
    let chords = Chords::of(o);
    let mut worst = 0.0f64;
    for p in pts {
        let (s, b) = (o.sd(p), brute(o, p));
        worst = worst.max((s.abs() - b).abs());
        assert!((s.abs() - b).abs() <= 1e-12 * (1.0 + b), "distance at {p:?}: {} against {b}", s.abs());
        // Beyond the chords' sag.
        if b > 1e-4 {
            assert_eq!(s < 0.0, chords.inside(p), "sign at {p:?} ({s})");
        }
    }
    worst
}

/// Signs along level lines at the given heights (the rays through ends, joints and
/// extremes) against brute force, away from the pieces by more than the chords' sag.
fn rays(o: &Outline, ys: &[f64]) {
    let (lo, hi) = (o.bounds.min.x - 2.0, o.bounds.max.x + 2.0);
    let chords = Chords::of(o);
    for &y in ys {
        let level = chords.level(y);
        for i in 0..=200 {
            let p = v(lo + (hi - lo) * i as f64 / 200.0, y);
            let s = o.sd(p);
            if s.abs() > 1e-4 {
                assert_eq!(s < 0.0, chords.inside_on(&level, p), "at {p:?}: {s}");
            }
        }
    }
}

/// The heights of every piece's joints and of its center, and a hair either side.
fn heights(o: &Outline) -> Vec<f64> {
    let mut ys = Vec::new();
    for (q, e) in o.pieces.iter().zip(&o.ends) {
        ys.extend([e[0].y, e[1].y, q.extent().min.y, q.extent().max.y]);
        if let Piece::Arc { c, .. } | Piece::Ellipse { c, .. } = q {
            ys.push(c.y);
        }
    }
    let mut out = Vec::new();
    for y in ys {
        out.extend([y, y + 1e-12, y - 1e-12]);
    }
    out
}

fn glyph_o() -> Outline {
    let mut p = quad_circle(v(10.0, 10.0), 10.0, 8, true);
    p.extend(quad_circle(v(10.0, 10.0), 6.0, 8, false));
    Outline::new(p)
}

#[test]
fn distances_are_exact() {
    let mut worst = 0.0f64;
    worst = worst.max(check(&glyph_o(), 400));
    let mut blob = cubic_blob(v(0.0, 0.0), 5.0, true, 2.0);
    blob.extend(cubic_blob(v(0.5, 0.3), 2.0, false, -0.7));
    worst = worst.max(check(&Outline::new(blob), 400));
    worst = worst.max(check(&Outline::new(d_shape()), 400));
    // Nearly straight curves, where the closed form for a quadratic is ill-conditioned.
    let flat = vec![
        Piece::Quad([v(0.0, 0.0), v(1.0, 1e-9), v(2.0, 0.0)]),
        Piece::Cubic([v(2.0, 0.0), v(2.0, 1.0), v(2.0 + 1e-10, 2.0), v(2.0, 3.0)]),
        Piece::Quad([v(2.0, 3.0), v(1.0, 3.0), v(0.0, 3.0)]),
        Piece::Cubic([v(0.0, 3.0), v(-1e-12, 2.0), v(0.0, 1.0), v(0.0, 0.0)]),
    ];
    worst = worst.max(check(&Outline::new(flat), 300));
    // A cubic bent back on itself.
    let bend = vec![Piece::Cubic([v(0.0, 0.0), v(6.0, 4.0), v(-2.0, 4.0), v(4.0, 0.0)]), Piece::Line([v(4.0, 0.0), v(0.0, 0.0)])];
    worst = worst.max(check(&Outline::new(bend), 300));
    eprintln!("worst | |sd| - brute force |: {worst:e}");
}

/// Random quadratic and cubic pieces (loops, cusps, near-straight ones among them), each
/// alone, against brute force.
#[test]
fn random_pieces_against_brute_force() {
    let r = points(Aabb2 { min: v(-1.0, -1.0), max: v(1.0, 1.0) }, 4000, 99);
    let mut worst = 0.0f64;
    for k in 0..200 {
        let c = &r[8 * k..8 * k + 8];
        let q = if k % 2 == 0 { Piece::Quad([c[0], c[1], c[2]]) } else { Piece::Cubic([c[0], c[1], c[2], c[3]]) };
        let o = Outline::new(vec![q]);
        for &p in &r[8 * k + 4..8 * k + 8] {
            let (s, b) = (q.nearest(p).0, brute(&o, p));
            worst = worst.max((s - b).abs());
            assert!((s - b).abs() <= 1e-12, "{q:?} at {p:?}: {s} against {b}");
        }
    }
    eprintln!("random pieces: worst |nearest - brute force|: {worst:e}");
}

/// Random arcs (either way, up to and including full circles) and elliptical arcs (ratios
/// from 1 down to 1e-6, the nearly round and the nearly flat), each alone, against brute
/// force: at random points, on and off the curve, at the center and on the axes.
#[test]
fn arcs_and_ellipses_against_brute_force() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let ratios = [1.0, 1.0 - 1e-12, 1.0 - 1e-7, 0.9, 0.5, 0.05, 1e-3, 1e-6];
    let mut worst = (0.0f64, 0.0f64);
    let mut count = 0;
    for k in 0..240 {
        let c = v(rng.next() * 4.0 - 2.0, rng.next() * 4.0 - 2.0);
        let t0 = rng.next() * 14.0 - 7.0;
        let sweep = match k % 6 {
            0 => TAU,
            1 => -TAU,
            _ => (rng.next() * 2.0 - 1.0) * TAU,
        };
        let size = 0.2 + 3.0 * rng.next();
        let q = if k % 2 == 0 {
            Piece::Arc { c, r: size, a0: t0, a1: t0 + sweep }
        } else {
            let a = rng.next() * TAU;
            Piece::Ellipse { c, major: v(a.cos(), a.sin()) * size, ratio: ratios[(k / 2) % ratios.len()], t0, t1: t0 + sweep }
        };
        let o = Outline::new(vec![q]);
        let mut pts = points(o.bounds, 12, k as u64 + 1);
        pts.extend([c, c + v(size, 0.0), c - v(0.0, 0.7 * size)]);
        if let Piece::Ellipse { major, .. } = q {
            // On the major axis inside the curve, where up to four normals meet.
            pts.extend([c + major * 0.3, c - major * 0.97, c + perp(major) * 1e-3 + major * 0.5]);
        }
        for i in 0..=6 {
            let t = i as f64 / 6.0;
            let e = q.taylor(t)[0];
            let n = v(-e.y, e.x) * (1.0 / e.len());
            for h in [0.0, 1e-9, -1e-6, 0.03, -0.03, 0.4] {
                pts.push(sample(&q, t) + n * h);
            }
        }
        for p in pts {
            let s = q.nearest(p).0;
            let b = least(|t| (sample(&q, t) - p).len(), 20000);
            let err = (s - b).abs();
            count += 1;
            if err > worst.0 {
                worst = (err, err / (1.0 + b));
            }
            assert!(err <= 1e-12 * (1.0 + b), "{q:?} at {p:?}: {s} against {b}");
        }
    }
    eprintln!("{count} points on random arcs and ellipses: worst |nearest - brute force| {:e} ({:e} relative)", worst.0, worst.1);
}

/// Outlines of segments, arcs and ellipses: distances and signs against brute force, and
/// rays at every joint's, extreme's and center's height.
#[test]
fn outlines_of_arcs_are_exact() {
    let mut worst = 0.0f64;
    let sp = specimen();
    for o in &sp[4..] {
        worst = worst.max(check(o, 400));
        rays(o, &heights(o));
    }
    // A slot running clockwise, and inside it a full circle starting at its top and an
    // ellipse starting at its minor vertex, both counterclockwise: holes under the nonzero
    // rule.
    let mut p = reversed(&rounded(v(0.0, 0.0), v(12.0, 8.0), 2.5, true));
    p.push(Piece::Arc { c: v(4.0, 4.0), r: 2.0, a0: FRAC_PI_2, a1: FRAC_PI_2 + TAU });
    p.push(Piece::Ellipse { c: v(8.5, 4.0), major: v(0.0, 2.5), ratio: 0.6, t0: FRAC_PI_2, t1: FRAC_PI_2 + TAU });
    let o = Outline::new(p);
    worst = worst.max(check(&o, 400));
    rays(&o, &heights(&o));
    assert!(o.sd(v(4.0, 4.0)) > 0.0 && o.sd(v(8.5, 4.0)) > 0.0 && o.sd(v(1.0, 1.0)) < 0.0, "the circle and the ellipse run against the slot: holes");
    eprintln!("outlines of arcs: worst | |sd| - brute force |: {worst:e}");
}

#[test]
fn nonzero_rule() {
    let o = glyph_o();
    // The hole runs the other way: outside; the ring: inside.
    assert!(o.sd(v(10.0, 10.0)) > 0.0);
    assert!(o.sd(v(18.0, 10.0)) < 0.0);
    assert!(o.sd(v(25.0, 10.0)) > 0.0);
    // A hole running the same way is filled (two turns), unlike under even-odd.
    let mut same = quad_circle(v(10.0, 10.0), 10.0, 8, true);
    same.extend(quad_circle(v(10.0, 10.0), 6.0, 8, true));
    let same = Outline::new(same);
    assert!(same.sd(v(10.0, 10.0)) < 0.0);
    assert!(!same.exact(), "a contour inside another running the same way leaves pieces inside the fill");
    // Overlapping contours: the lens is inside.
    let mut two = cubic_blob(v(0.0, 0.0), 3.0, true, 0.0);
    two.extend(cubic_blob(v(4.0, 0.0), 3.0, true, 0.0));
    let two = Outline::new(two);
    assert!(two.sd(v(2.0, 0.0)) < 0.0 && two.sd(v(-2.0, 0.0)) < 0.0 && two.sd(v(6.0, 0.0)) < 0.0);
    assert!(two.sd(v(2.0, 3.0)) > 0.0);
    assert!(!two.exact(), "overlapping contours are a bound");
    assert!(o.exact() && Outline::new(d_shape()).exact());
    let sp = specimen();
    assert!(sp[0].exact() && sp[1].exact() && sp[2].exact() && !sp[3].exact());
    // The washer's holes are exact under even-odd; the lens's ellipses cross, which the
    // check reports as a bound; the sheared arch is exact.
    assert!(sp[4].exact() && !sp[5].exact() && sp[6].exact());
    // Opposite directions overlapping: the lens cancels.
    let mut cancel = cubic_blob(v(0.0, 0.0), 3.0, true, 0.0);
    cancel.extend(cubic_blob(v(4.0, 0.0), 3.0, false, 0.0));
    let cancel = Outline::new(cancel);
    assert!(cancel.sd(v(2.0, 0.0)) > 0.0 && cancel.sd(v(-2.0, 0.0)) < 0.0 && cancel.sd(v(6.0, 0.0)) < 0.0);
}

/// The two rules on nested and overlapping contours of arcs and ellipses: the same
/// distance, the sign by each rule (against brute force), and what each certifies.
#[test]
fn even_odd_against_nonzero() {
    let circle = |c: V2, r: f64, ccw: bool| Piece::Arc { c, r, a0: 0.0, a1: if ccw { TAU } else { -TAU } };
    let ring = |ccw: [bool; 3]| vec![circle(v(0.0, 0.0), 9.0, ccw[0]), circle(v(0.0, 0.0), 6.0, ccw[1]), circle(v(0.5, 0.0), 3.0, ccw[2])];
    let probe = [v(7.5, 0.0), v(4.5, 0.0), v(0.5, 0.0), v(12.0, 0.0)];
    for ccw in [[true, true, true], [true, false, true], [false, true, false], [true, true, false]] {
        let (nz, eo) = (Outline::new(ring(ccw)), Outline::with_fill(ring(ccw), Fill::EvenOdd));
        let turns = |k: usize| ccw[..k].iter().map(|&c| if c { 1 } else { -1 }).sum::<i32>();
        for (k, &p) in probe.iter().enumerate() {
            let n = if k < 3 { turns(k + 1) } else { 0 };
            let (a, b) = (nz.sd(p), eo.sd(p));
            assert_eq!(a.abs(), b.abs(), "the same distance at {p:?}");
            assert_eq!(a < 0.0, n != 0, "nonzero at {p:?}, {ccw:?}");
            assert_eq!(b < 0.0, n % 2 != 0, "even-odd at {p:?}, {ccw:?}");
        }
        // Nested contours never cross, so even-odd is exact; nonzero only where each
        // contour runs against the one around it.
        assert!(eo.exact());
        assert_eq!(nz.exact(), ccw[0] != ccw[1] && ccw[1] != ccw[2], "{ccw:?}");
        check(&nz, 150);
        check(&eo, 150);
    }
    // Overlapping full ellipses: the lens filled twice, a hole under even-odd.
    let two = vec![
        Piece::Ellipse { c: v(0.0, 0.0), major: v(5.0, 1.0), ratio: 0.5, t0: 0.0, t1: TAU },
        Piece::Ellipse { c: v(4.0, 0.5), major: v(-1.0, 4.0), ratio: 0.8, t0: 2.0, t1: 2.0 + TAU },
    ];
    let (nz, eo) = (Outline::new(two.clone()), Outline::with_fill(two, Fill::EvenOdd));
    let lens = v(3.5, 0.6);
    assert!(nz.sd(lens) < 0.0 && eo.sd(lens) > 0.0 && nz.sd(v(-3.0, -0.5)) < 0.0 && eo.sd(v(-3.0, -0.5)) < 0.0);
    assert!(!nz.exact() && !eo.exact());
    check(&nz, 300);
    check(&eo, 300);
    rays(&eo, &heights(&eo));
}

#[test]
fn rays_through_ends_tangents_and_flats() {
    // The "O": its pieces' ends lie at multiples of 45 degrees; its top and bottom are
    // ends where the tangent is horizontal.
    let o = glyph_o();
    for &y in &[10.0, 0.0, 20.0, 4.0, 16.0, 10.0 + 10.0 * (std::f64::consts::PI / 4.0).sin()] {
        for i in 0..=60 {
            let p = v(-5.0 + i as f64 * 0.5, y);
            let s = o.sd(p);
            if s.abs() > 1e-9 {
                assert_eq!(s < 0.0, brute_inside(&o, p), "at {p:?}: {s}");
            }
        }
    }
    // Horizontal pieces, the quadratic's top (y = 10.5) and the pieces' ends.
    let d = Outline::new(d_shape());
    for &y in &[0.0, 10.0, 10.5, 5.0] {
        for i in 0..=40 {
            let p = v(-3.0 + i as f64 * 0.35, y);
            let s = d.sd(p);
            if s.abs() > 1e-9 {
                assert_eq!(s < 0.0, brute_inside(&d, p), "at {p:?}: {s}");
            }
        }
    }
    assert!(d.sd(v(-1.0, 0.0)) > 0.0 && d.sd(v(-1.0, 10.0)) > 0.0 && d.sd(v(2.0, 10.25)) < 0.0);
}

/// A contour of arcs and segments turned by an angle that is not a quarter: its arcs' ends,
/// computed from the turned angles, miss the turned segments' ends by rounding, and the
/// outline reads each joint as one point.
#[test]
fn joints_are_read_as_one_point() {
    let base = Outline::with_fill(washer(v(0.0, 0.0)), Fill::EvenOdd);
    for a in [0.3f64, 1.0, 2.5, -0.7] {
        let m = Affine2 { m: [[a.cos(), -a.sin()], [a.sin(), a.cos()]], t: v(0.25, -3.0) };
        let o = base.map(&m);
        assert!(o.pieces.iter().all(|q| !matches!(q, Piece::Ellipse { .. }) || matches!(q, Piece::Ellipse { ratio, .. } if *ratio == 0.5)));
        let mut missed = 0;
        for i in 0..8 {
            let (e, s) = (o.ends[i][1], o.ends[(i + 1) % 8][0]);
            assert_eq!(e, s, "joint {i} at {a}");
            missed += (o.pieces[i].end() != o.pieces[(i + 1) % 8].start()) as usize;
        }
        // A full circle and a full ellipse close on themselves.
        assert!(o.ends[8][0] == o.ends[8][1] && o.ends[9][0] == o.ends[9][1]);
        assert!(o.exact(), "turned by {a}");
        eprintln!("turned by {a}: {missed} of 8 joints read as one point from ends that differ by rounding");
        check(&o, 200);
        rays(&o, &heights(&o));
        // A rotation keeps the field.
        for p in points(base.bounds, 100, 3) {
            let (x, y) = (o.sd(m.apply(p)), base.sd(p));
            assert!((x - y).abs() <= 1e-12 * (1.0 + y.abs()), "at {p:?}: {x} against {y}");
        }
    }
}

/// The distance from p to the original pieces mapped by m, by brute force.
fn brute_mapped(o: &Outline, m: &Affine2, p: V2) -> f64 {
    o.pieces.iter().map(|q| least(|t| (m.apply(sample(q, t)) - p).len(), 1000)).fold(f64::INFINITY, f64::min)
}

#[test]
fn transforms_keep_the_field_exact() {
    let o = glyph_o();
    // A rotation and a uniform scale: the field scales.
    let (c, s) = (0.6 * 2.0, 0.8 * 2.0);
    let m = Affine2 { m: [[c, -s], [s, c]], t: v(3.0, -1.0) };
    let t = crate::lower::transform2(Shape2::Outline(Box::new(o.clone())), m).unwrap();
    assert!(matches!(t, Shape2::Outline(_)) && t.exact());
    for p in points(o.bounds, 300, 7) {
        let (a, b) = (t.sd(m.apply(p)), 2.0 * o.sd(p));
        assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "at {p:?}: {a} against {b}");
    }
    // A shear with a reflection: still exact, read against brute force.
    let m = Affine2 { m: [[-1.5, 0.7], [0.2, 0.9]], t: v(0.0, 2.0) };
    let Shape2::Outline(mo) = crate::lower::transform2(Shape2::Outline(Box::new(Outline::new(d_shape()))), m).unwrap() else { panic!("not an outline") };
    check(&mo, 300);
}

/// Arcs and ellipses under rotations, mirrors, nonuniform scales and shears: the mapped
/// outline against the original pieces mapped point by point (brute force), its sign
/// against the original's, its certificate kept, and arcs staying arcs exactly where the
/// map is a similarity.
#[test]
fn transforms_of_arcs_and_ellipses() {
    let mut p = washer(v(0.0, 0.0));
    p.extend(arch(v(24.0, 2.0)));
    p.push(Piece::Ellipse { c: v(40.0, 8.0), major: v(1.0, -3.0), ratio: 0.3, t0: -0.4, t1: 1.9 });
    p.push(Piece::Line([v(40.0, 8.0) + v(1.0, -3.0) * 1.9f64.cos() + v(3.0, 1.0) * (0.3 * 1.9f64.sin()), v(40.0, 8.0) + v(1.0, -3.0) * (-0.4f64).cos() + v(3.0, 1.0) * (0.3 * (-0.4f64).sin())]));
    let base = Outline::with_fill(p, Fill::EvenOdd);
    assert!(base.exact());
    let (c30, s30) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
    let maps = [
        ("rotation", Affine2 { m: [[c30, -s30], [s30, c30]], t: v(1.0, 2.0) }, true),
        ("rotation and scale", Affine2 { m: [[0.6 * 1.5, -0.8 * 1.5], [0.8 * 1.5, 0.6 * 1.5]], t: v(-4.0, 0.5) }, true),
        ("mirror", Affine2 { m: [[-1.0, 0.0], [0.0, 1.0]], t: v(0.0, 0.0) }, true),
        ("turned mirror", Affine2 { m: [[0.6, 0.8], [0.8, -0.6]], t: v(3.0, 3.0) }, true),
        ("nonuniform scale", Affine2 { m: [[2.0, 0.0], [0.0, 0.5]], t: v(0.0, 1.0) }, false),
        ("shear", Affine2 { m: [[1.0, 0.7], [0.0, 1.0]], t: v(0.0, 0.0) }, false),
        ("shear and reflection", Affine2 { m: [[-1.5, 0.7], [0.2, 0.9]], t: v(0.0, 2.0) }, false),
        ("strong squash", Affine2 { m: [[0.3, 2.0], [0.01, 0.05]], t: v(5.0, -1.0) }, false),
    ];
    let mut pts = points(base.bounds, 300, 11);
    pts.extend(near(&base));
    for (name, m, similar) in maps {
        let Shape2::Outline(mo) = crate::lower::transform2(Shape2::Outline(Box::new(base.clone())), m).unwrap() else { panic!("not an outline") };
        let arcs = |o: &Outline| o.pieces.iter().filter(|q| matches!(q, Piece::Arc { .. })).count();
        assert_eq!(arcs(&mo), if similar { arcs(&base) } else { 0 }, "{name}");
        // A map that reverses orientation reverses every arc's direction.
        for (a, b) in base.pieces.iter().zip(&mo.pieces) {
            let sweep = |q: &Piece| match *q {
                Piece::Arc { a0, a1, .. } => a1 - a0,
                Piece::Ellipse { t0, t1, .. } => t1 - t0,
                _ => 0.0,
            };
            if sweep(a) != 0.0 {
                assert_eq!(sweep(a) > 0.0, (sweep(b) > 0.0) == (m.det() > 0.0), "{name}: {a:?} to {b:?}");
            }
            if let Piece::Ellipse { ratio, .. } = b {
                assert!(*ratio > 0.0 && *ratio <= 1.0);
            }
        }
        assert!(mo.exact(), "{name}");
        let (k, kmin) = (m.norm(), m.det().abs() / m.norm());
        let mut worst = 0.0f64;
        for &p in &pts {
            let q = m.apply(p);
            let (s, b) = (mo.sd(q), brute_mapped(&base, &m, q));
            worst = worst.max((s.abs() - b).abs() / (1.0 + b));
            assert!((s.abs() - b).abs() <= 1e-12 * (1.0 + b), "{name} at {q:?}: {} against {b}", s.abs());
            let s0 = base.sd(p);
            if s0.abs() * kmin > 1e-9 {
                assert_eq!(s < 0.0, s0 < 0.0, "{name}: the sign at {q:?}");
            }
            if similar {
                assert!((s - k * s0).abs() <= 1e-12 * (1.0 + s.abs()), "{name}: a similarity scales the field");
            }
        }
        rays(&mo, &heights(&mo));
        eprintln!("{name}: worst relative | |sd| - brute force | {worst:e}");
    }
}

#[test]
fn bounds_and_support() {
    let mut blob = cubic_blob(v(1.0, -2.0), 5.0, true, 2.5);
    blob.extend(d_shape());
    let o = Outline::new(blob);
    let samples: Vec<V2> = o.pieces.iter().flat_map(|q| (0..=20000).map(move |i| casteljau(q.points(), i as f64 / 20000.0))).collect();
    let sampled = samples.iter().fold(Aabb2::EMPTY, |b, &q| b.add_point(q));
    let hull = o.pieces.iter().fold(Aabb2::EMPTY, |b, q| b.union(q.hull()));
    for (got, want, h) in [(o.bounds.max.x, sampled.max.x, hull.max.x), (o.bounds.max.y, sampled.max.y, hull.max.y), (-o.bounds.min.x, -sampled.min.x, -hull.min.x), (-o.bounds.min.y, -sampled.min.y, -hull.min.y)] {
        assert!(got >= want - 1e-12 && got <= want + 1e-7, "bound {got}, sampled {want}");
        assert!(got <= h);
    }
    // Tighter than the control points.
    assert!(o.bounds.max.y < hull.max.y && o.bounds.max.x < hull.max.x);
    for k in 0..32 {
        let a = k as f64 * 0.2;
        let d = v(a.cos(), a.sin()) * 1.7;
        let (s, exact) = crate::bounds::support2(&Shape2::Outline(Box::new(o.clone())), d);
        let want = samples.iter().map(|q| q.dot(d)).fold(f64::NEG_INFINITY, f64::max);
        assert!(exact && s >= want - 1e-12 && s <= want + 1e-6, "support {s}, sampled {want}");
    }
}

/// Arcs' and ellipses' boxes and support from their extremes, against dense samples:
/// partial arcs either way, arcs that hold an extreme and arcs that stop short of one.
#[test]
fn bounds_and_support_of_arcs() {
    let mut p = specimen()[6].pieces.clone();
    p.extend(washer(v(-30.0, 0.0)));
    p.push(Piece::Arc { c: v(0.0, -20.0), r: 4.0, a0: 2.0, a1: 0.5 });
    p.push(Piece::Ellipse { c: v(10.0, -20.0), major: v(2.0, 3.0), ratio: 0.25, t0: 3.5, t1: 5.0 });
    p.push(Piece::Ellipse { c: v(20.0, -20.0), major: v(-3.0, 0.5), ratio: 0.9, t0: 1.0, t1: -2.5 });
    for q in &p {
        let samples: Vec<V2> = (0..=200000).map(|i| sample(q, i as f64 / 200000.0)).collect();
        for k in 0..24 {
            let a = k as f64 * 0.27;
            let d = v(a.cos(), a.sin()) * 1.3;
            let want = samples.iter().map(|s| s.dot(d)).fold(f64::NEG_INFINITY, f64::max);
            let got = q.reach(d);
            assert!(got >= want - 1e-12 && got <= want + 1e-8, "{q:?}: reach {got}, sampled {want}");
        }
        let (b, sb) = (q.extent(), samples.iter().fold(Aabb2::EMPTY, |b, &s| b.add_point(s)));
        for (got, want) in [(b.max.x, sb.max.x), (b.max.y, sb.max.y), (-b.min.x, -sb.min.x), (-b.min.y, -sb.min.y)] {
            assert!(got >= want - 1e-12 && got <= want + 1e-8, "{q:?}: bound {got}, sampled {want}");
        }
    }
    let o = Outline::with_fill(p, Fill::EvenOdd);
    let d = v(0.3, -0.9);
    let (s, exact) = crate::bounds::support2(&Shape2::Outline(Box::new(o.clone())), d);
    assert!(exact && s == o.support(d));
}

/// Whether the cone holds a direction within the open half plane toward d.
fn toward(c: &Cone, d: V2) -> bool {
    !c.and(&Cone::below(V3::new(-d.x, -d.y, 0.0))).is_empty()
}

#[test]
fn cones_at_zeros() {
    // A shared end on the "O" where the tangent is vertical: material toward -x only.
    let o = glyph_o();
    let p = v(20.0, 10.0);
    assert_eq!(o.sd(p), 0.0);
    let l = local(&o, p);
    assert!(toward(&l.n, v(-1.0, 0.0)) && !toward(&l.n, v(1.0, 0.0)) && toward(&l.p, v(1.0, 0.0)), "{l:?}");
    // An arch's top, inside a quadratic piece, where the tangent is horizontal and only
    // the curvature says which side is which: material below.
    let arch = Outline::new(vec![Piece::Quad([v(0.0, 0.0), v(1.0, 2.0), v(2.0, 0.0)]), Piece::Line([v(2.0, 0.0), v(0.0, 0.0)])]);
    let top = v(1.0, 1.0);
    assert_eq!(arch.sd(top), 0.0);
    let l = local(&arch, top);
    assert!(toward(&l.n, v(0.0, -1.0)) && !toward(&l.n, v(0.0, 1.0)) && toward(&l.p, v(0.0, 1.0)), "{l:?}");
    // The corner between the line and the arch at the origin: material between them.
    let l = local(&arch, v(0.0, 0.0));
    assert!(!l.n.and(&Cone::below(V3::new(-1.0, -0.5, 0.0))).and(&Cone::below(V3::new(1.0, -1.0, 0.0))).is_empty(), "{l:?}");
    assert!(!toward(&l.n, v(-1.0, 0.0)) && !toward(&l.n, v(0.0, -1.0)), "{l:?}");
    // A vertical edge: the probes run horizontally.
    let sq = Outline::new(vec![Piece::Line([v(0.0, 0.0), v(1.0, 0.0)]), Piece::Line([v(1.0, 0.0), v(1.0, 1.0)]), Piece::Line([v(1.0, 1.0), v(0.0, 1.0)]), Piece::Line([v(0.0, 1.0), v(0.0, 0.0)])]);
    let l = local(&sq, v(0.0, 0.5));
    assert!(toward(&l.n, v(1.0, 0.0)) && !toward(&l.n, v(-1.0, 0.0)) && toward(&l.p, v(-1.0, 0.0)), "{l:?}");
    // Two squares in one outline sharing an edge, both counterclockwise: the shared edge
    // lies inside the fill, so material on both sides, and the field is a bound.
    let shift = Affine2 { m: [[1.0, 0.0], [0.0, 1.0]], t: v(1.0, 0.0) };
    let mut two = sq.pieces.clone();
    two.extend(sq.pieces.iter().map(|q| q.map(&shift)));
    let two = Outline::new(two);
    let l = local(&two, v(1.0, 0.5));
    assert!(l.p.is_empty() && !l.n.is_empty(), "{l:?}");
    assert!(!two.exact());
    // Under even-odd too: a point on either side is in one square.
    let two_eo = Outline::with_fill(two.pieces.clone(), Fill::EvenOdd);
    let l = local(&two_eo, v(1.0, 0.5));
    assert!(l.p.is_empty() && !l.n.is_empty(), "{l:?}");
    // Separate outlines placed edge to edge fuse; the surface belongs to the solid.
    let right = crate::lower::transform2(Shape2::Outline(Box::new(sq.clone())), shift).unwrap();
    let kids = vec![Shape2::Outline(Box::new(sq.clone())), right];
    let boxes = kids.iter().map(Shape2::bounds).collect();
    let u = Solid::Extrude { shape: Box::new(Shape2::Union(Box::new(Union::of2(kids, boxes)))), h: 1.0 };
    assert_eq!(u.sd(V3::new(1.0, 0.5, 0.5)), 0.0);
    assert!(u.inside(V3::new(1.0, 0.5, 0.5)) && u.inside(V3::new(0.0, 0.5, 0.5)) && !u.inside(V3::new(-1e-9, 0.5, 0.5)));
    let arch3 = Solid::Extrude { shape: Box::new(Shape2::Outline(Box::new(arch))), h: 1.0 };
    assert!(arch3.inside(V3::new(1.0, 1.0, 0.5)));
    assert_eq!(arch3.surface_normals(V3::new(1.0, 1.0, 0.5)), vec![V3::new(0.0, 1.0, 0.0)]);
}

/// Cones on arcs and ellipses: a full circle's top inside its piece (level tangent, the
/// curvature deciding), the same circle's start (where its one piece starts and ends), an
/// ellipse's vertex, a corner between an arc and a segment, a joint between two arcs, and
/// the washer's hole under even-odd.
#[test]
fn cones_at_arc_zeros() {
    for fill in [Fill::NonZero, Fill::EvenOdd] {
        let o = Outline::with_fill(vec![Piece::Arc { c: v(0.0, 0.0), r: 2.0, a0: 0.0, a1: TAU }], fill);
        let top = v(0.0, 2.0);
        assert_eq!(o.sd(top), 0.0);
        let l = local(&o, top);
        assert!(toward(&l.n, v(0.0, -1.0)) && !toward(&l.n, v(0.0, 1.0)) && toward(&l.p, v(0.0, 1.0)), "{l:?}");
        // Its bottom, clockwise: the same circle filled the same way under either rule.
        let cw = Outline::with_fill(vec![Piece::Arc { c: v(0.0, 0.0), r: 2.0, a0: 1.0, a1: 1.0 - TAU }], fill);
        let l = local(&cw, v(0.0, -2.0));
        assert!(toward(&l.n, v(0.0, 1.0)) && !toward(&l.n, v(0.0, -1.0)), "{l:?}");
        let l = local(&o, v(2.0, 0.0));
        assert!(toward(&l.n, v(-1.0, 0.0)) && !toward(&l.n, v(1.0, 0.0)) && toward(&l.p, v(1.0, 0.0)), "{l:?}");
        let s3 = Solid::Extrude { shape: Box::new(Shape2::Outline(Box::new(o.clone()))), h: 1.0 };
        assert_eq!(s3.surface_normals(V3::new(0.0, 2.0, 0.5)), vec![V3::new(0.0, 1.0, 0.0)]);
    }
    // An ellipse's vertices, at its start and inside it.
    let e = Outline::new(vec![Piece::Ellipse { c: v(0.0, 0.0), major: v(3.0, 0.0), ratio: 0.5, t0: 0.0, t1: TAU }]);
    let l = local(&e, v(3.0, 0.0));
    assert!(toward(&l.n, v(-1.0, 0.0)) && !toward(&l.n, v(1.0, 0.0)), "{l:?}");
    let l = local(&e, v(0.0, 1.5));
    assert!(toward(&l.n, v(0.0, -1.0)) && !toward(&l.n, v(0.0, 1.0)), "{l:?}");
    // The arch's corner at (1, 0), where the bite's arc arrives going down and the floor
    // leaves going right: material between them.
    let a = Outline::new(arch(v(0.0, 0.0)));
    assert!(a.exact());
    let l = local(&a, v(1.0, 0.0));
    assert!(toward(&l.n, v(1.0, 1.0)) && !toward(&l.n, v(-1.0, -1.0)), "{l:?}");
    // The arch's top, inside its elliptical piece: material below.
    let l = local(&a, v(5.0, 6.0));
    assert!(toward(&l.n, v(0.0, -1.0)) && !toward(&l.n, v(0.0, 1.0)), "{l:?}");
    // The washer's slot at a joint of a segment and an arc, and its hole's top.
    let w = Outline::with_fill(washer(v(0.0, 0.0)), Fill::EvenOdd);
    let l = local(&w, v(17.0, 0.0));
    assert!(toward(&l.n, v(0.0, 1.0)) && !toward(&l.n, v(0.0, -1.0)), "{l:?}");
    let hole_top = v(6.0, 10.0);
    assert_eq!(w.sd(hole_top), 0.0);
    let l = local(&w, hole_top);
    assert!(toward(&l.n, v(0.0, 1.0)) && !toward(&l.n, v(0.0, -1.0)), "material above the hole: {l:?}");
    // Two arcs meeting smoothly (an S): material on one side only.
    let s = Outline::new(vec![
        Piece::Arc { c: v(0.0, 0.0), r: 1.0, a0: PI, a1: 0.0 },
        Piece::Arc { c: v(2.0, 0.0), r: 1.0, a0: PI, a1: TAU },
        // Leaving the arc's end at an angle: a cusp (the segment straight back down along
        // the arc's tangent) is a contact the subdivision cannot separate.
        Piece::Line([v(3.0, 0.0), v(4.0, -3.0)]),
        Piece::Line([v(4.0, -3.0), v(-1.0, -3.0)]),
        Piece::Line([v(-1.0, -3.0), v(-1.0, 0.0)]),
    ]);
    assert!(s.exact());
    let l = local(&s, v(1.0, 0.0));
    assert!(toward(&l.n, v(-1.0, 0.0)) && !toward(&l.n, v(1.0, 0.0)) && toward(&l.p, v(1.0, 0.0)), "{l:?}");
    check(&s, 200);
}
