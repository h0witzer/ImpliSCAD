//! Outlines: closed contours of segments, quadratic and cubic Bezier curves, circular arcs
//! and elliptical arcs, filled by the nonzero or the even-odd rule (`solid::Outline`: glyph
//! outlines, DXF drawings), as signed distances.
//!
//! **Distance to a Bezier curve.** The point of a curve B(t), t in [0, 1], nearest to p is
//! an endpoint or a root of f(t) = (B(t) - p) . B'(t), a polynomial of degree 3 for a
//! quadratic curve and 5 for a cubic. Its roots in [0, 1] are isolated by the derivative
//! chain: the roots of f' cut [0, 1] into intervals on which f is monotone, so each holds at
//! most one root, which Newton's method, kept inside its interval by bisection, settles to
//! the last bit; f' is cut the same way by the roots of f'', down to a quadratic, which has
//! a closed form. For a quadratic curve f is a cubic, whose roots have a closed form too
//! (Cardano's, or the trigonometric one when all three are real): those start Newton, and
//! the monotone intervals keep a root from being lost where the closed form is
//! ill-conditioned (a nearly straight curve). The distance is the least over the endpoints,
//! the roots of f, and the roots of f' (where f only touches zero), so it is the exact
//! minimum, to rounding.
//!
//! **Distance to an arc** is closed form: | |p - c| - r | where the direction of p from c is
//! on the sweep, else the nearer end. **To an elliptical arc** c + u cos t + v sin t (u and v
//! the axes, of lengths a and b): in the axes' frame p is (x, y), and the feet of the normals
//! from p are the roots of f(t) = (b^2 - a^2) sin t cos t + a x sin t - b y cos t. On each
//! quarter turn t = k pi / 2 + s, s in [0, pi / 2], the substitution w = tan(s / 2) in [0, 1]
//! turns f (times (1 + w^2)^2) into the quartic e (1 - w^4) + 2 (q + g) w + 2 (g - q) w^3,
//! with q = +-(b^2 - a^2) and (e, g) = (-b y, a x) turned with the quarter, whose roots the
//! derivative chain above isolates and settles to the last bit. The distance is the least
//! over the ends and every root (and root of the quartic's derivative) whose direction is on
//! the sweep, the four vertices among them: the exact minimum, to rounding, for any ratio
//! (a circle's quartic has a double factor and drops a degree; a thin ellipse's roots crowd
//! but stay isolated).
//!
//! **Sign.** The crossings of the ray from p toward +x, each +1 where the outline runs up
//! and -1 where it runs down, summed: under the nonzero rule p is inside where the sum is
//! not zero, under the even-odd rule where it is odd. A piece is cut at its extremes in y
//! into arcs monotone in y, and an arc is crossed when its ends lie on opposite sides of the
//! ray by the half-open rule polygons use (a point at p's height counts as below). The
//! pieces' ends are read as their contour joins them (`Outline::ends`), and the cut points
//! once for both arcs they end, so a ray through a shared endpoint, a tangency or a
//! horizontal piece counts each crossing once. Where a crossing's x matters, it is read at
//! the arc's root of y(t) = p.y: a Bezier curve's by Newton in its monotone interval, a
//! circular or elliptical arc's in closed form (the horizontal line meets the unit circle of
//! its parameters at two points, one on each side of the extremes).
//!
//! **Arcs' ends.** An arc's ends come from its angles, so they are known only to rounding
//! (pi / 2 and 2 pi are not doubles). Two conventions make them exact where it matters: an
//! angle that is a whole number of quarter turns to within its last few bits is read as
//! exactly that (`cis`), so a full circle closes and a quarter turn's tangent is exactly
//! level; and a computed end that agrees with the point its contour joins it at to within
//! that rounding (`Piece::slack`) is read as that point (`joints`), so the crossings see the
//! contour arrive at a joint and leave it at the same height.
//!
//! **Exactness.** The field is the distance to the nearest piece. That is the distance to
//! the filled set only where every piece bounds it. Under the nonzero rule, where contours
//! overlap, or one lies in another running the same way, pieces lie inside the fill, and
//! the field there is a bound (1-Lipschitz, never larger than the distance, its sign exact)
//! that reads less than the distance. Under the even-odd rule every crossing of a piece
//! flips the parity, so every piece bounds the fill unless two pieces run along each other.
//! `Outline::exact` says which: it certifies that no two pieces meet except at shared ends,
//! and under the nonzero rule that each piece has the fill on one side only.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::geom::{Aabb2, Affine2, V2};
use crate::solid::{Fill, Outline, Piece};
use crate::zero::{sectors, Local};

const ZERO: V2 = V2::new(0.0, 0.0);

// ---- Polynomials on [0, 1], lowest coefficient first ---------------------------------

/// Up to five parameters in (0, 1), ascending.
#[derive(Clone, Copy, Debug, Default)]
struct Roots {
    t: [f64; 5],
    n: usize,
}

impl Roots {
    fn push(&mut self, t: f64) {
        if self.n < 5 && (self.n == 0 || self.t[self.n - 1] != t) {
            self.t[self.n] = t;
            self.n += 1;
        }
    }

    fn all(&self) -> &[f64] {
        &self.t[..self.n]
    }
}

fn poly(c: &[f64], t: f64) -> f64 {
    c.iter().rev().fold(0.0, |v, &x| v * t + x)
}

/// The value and the derivative.
fn poly_d(c: &[f64], t: f64) -> (f64, f64) {
    let (mut v, mut d) = (0.0, 0.0);
    for &x in c.iter().rev() {
        d = d * t + v;
        v = v * t + x;
    }
    (v, d)
}

fn derivative(c: &[f64]) -> ([f64; 6], usize) {
    let mut d = [0.0; 6];
    for i in 1..c.len() {
        d[i - 1] = i as f64 * c[i];
    }
    (d, c.len().saturating_sub(1))
}

/// Without its zero leading coefficients.
fn trim(c: &[f64]) -> &[f64] {
    let mut n = c.len();
    while n > 0 && c[n - 1] == 0.0 {
        n -= 1;
    }
    &c[..n]
}

/// The roots in (0, 1), ascending: closed forms up to degree 2, the derivative chain above.
fn roots01(c: &[f64]) -> Roots {
    let c = trim(c);
    let mut r = Roots::default();
    match c.len() {
        0 | 1 => {}
        2 => {
            let t = -c[0] / c[1];
            if t > 0.0 && t < 1.0 {
                r.push(t);
            }
        }
        3 => r = quadratic(c[0], c[1], c[2]),
        _ => {
            let (d, n) = derivative(c);
            r = isolate(c, &roots01(&d[..n]), &[]);
        }
    }
    r
}

/// The roots in (0, 1) of c0 + c1 t + c2 t^2 (c2 not zero), by the formula that does not
/// cancel.
fn quadratic(c0: f64, c1: f64, c2: f64) -> Roots {
    let mut r = Roots::default();
    let disc = c1 * c1 - 4.0 * c2 * c0;
    if disc < 0.0 {
        return r;
    }
    let q = -0.5 * (c1 + if c1 >= 0.0 { 1.0 } else { -1.0 } * disc.sqrt());
    let mut a = q / c2;
    let mut b = if q != 0.0 { c0 / q } else { a };
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    for t in [a, b] {
        if t > 0.0 && t < 1.0 {
            r.push(t);
        }
    }
    r
}

/// The roots in (0, 1) of c, given the roots of its derivative there: one in each interval
/// between them whose ends differ in sign, and each of them where c is exactly zero.
/// `guesses` start Newton where one falls in an interval.
fn isolate(c: &[f64], crit: &Roots, guesses: &[f64]) -> Roots {
    let mut r = Roots::default();
    let (mut lo, mut vlo) = (0.0, poly(c, 0.0));
    for i in 0..=crit.n {
        let hi = if i < crit.n { crit.t[i] } else { 1.0 };
        let vhi = poly(c, hi);
        if (vlo < 0.0 && vhi > 0.0) || (vlo > 0.0 && vhi < 0.0) {
            let g = guesses.iter().copied().find(|&g| g > lo && g < hi).unwrap_or(0.5 * (lo + hi));
            r.push(solve(c, lo, hi, vlo < 0.0, g));
        } else if vhi == 0.0 && i < crit.n {
            r.push(hi);
        }
        lo = hi;
        vlo = vhi;
    }
    r
}

/// The root of c in (lo, hi), where c is monotone and changes sign (negative at lo when
/// `neg_lo`): Newton from `guess`, replaced by bisection whenever a step leaves the bracket
/// or fails to halve the last, until the step or the bracket is below one ulp.
fn solve(c: &[f64], mut lo: f64, mut hi: f64, neg_lo: bool, guess: f64) -> f64 {
    let mut t = guess;
    let mut last = hi - lo;
    for _ in 0..200 {
        let (v, dv) = poly_d(c, t);
        if v == 0.0 {
            return t;
        }
        if (v < 0.0) == neg_lo {
            lo = t;
        } else {
            hi = t;
        }
        let mid = 0.5 * (lo + hi);
        if !(mid > lo && mid < hi) {
            return t;
        }
        let mut next = mid;
        if dv != 0.0 {
            let nt = t - v / dv;
            if nt > lo && nt < hi && (nt - t).abs() <= 0.5 * last {
                next = nt;
            }
        }
        last = (next - t).abs();
        if next == t {
            return t;
        }
        t = next;
    }
    t
}

/// The real roots of a cubic (coefficients lowest first, the leading one not zero) in
/// closed form: Cardano's with the cube root that does not cancel where one is real, the
/// trigonometric form where three are. Starting points only: they are not trusted alone.
fn cubic_guesses(c: &[f64]) -> ([f64; 3], usize) {
    if c.len() != 4 || c[3] == 0.0 {
        return ([0.0; 3], 0);
    }
    let (b, cc, d) = (c[2] / c[3], c[1] / c[3], c[0] / c[3]);
    let p = cc - b * b / 3.0;
    let q = 2.0 * b * b * b / 27.0 - b * cc / 3.0 + d;
    let shift = -b / 3.0;
    let disc = q * q / 4.0 + p * p * p / 27.0;
    if disc > 0.0 {
        let u = (-q / 2.0 - if q >= 0.0 { 1.0 } else { -1.0 } * disc.sqrt()).cbrt();
        let x = if u != 0.0 { u - p / (3.0 * u) } else { 0.0 };
        ([x + shift, 0.0, 0.0], 1)
    } else if p == 0.0 {
        ([shift, 0.0, 0.0], 1)
    } else {
        let m = 2.0 * (-p / 3.0).sqrt();
        let phi = ((3.0 * q / (2.0 * p)) * (-3.0 / p).sqrt()).clamp(-1.0, 1.0).acos() / 3.0;
        let tau = 2.0 * std::f64::consts::PI / 3.0;
        ([m * phi.cos() + shift, m * (phi - tau).cos() + shift, m * (phi - 2.0 * tau).cos() + shift], 3)
    }
}

// ---- Circular and elliptical arcs ----------------------------------------------------

fn cross(a: V2, b: V2) -> f64 {
    a.x * b.y - a.y * b.x
}

/// a turned +90 degrees.
fn perp(a: V2) -> V2 {
    V2::new(-a.y, a.x)
}

/// (cos a, sin a), with an angle that is a whole number of quarter turns to within its own
/// rounding (a few units in its last place) read as exactly that many: so a full turn ends
/// exactly where it starts, and an end at a quarter turn has exactly the level or upright
/// tangent its angle names (pi / 2 and 2 pi are not doubles, and sin(2 pi) reads 2.4e-16).
fn cis(a: f64) -> V2 {
    let k = (a / FRAC_PI_2).round();
    if k.abs() <= 1.0e6 && (a - k * FRAC_PI_2).abs() <= 4.0 * f64::EPSILON * a.abs() {
        match (k as i64).rem_euclid(4) {
            0 => V2::new(1.0, 0.0),
            1 => V2::new(0.0, 1.0),
            2 => V2::new(-1.0, 0.0),
            _ => V2::new(0.0, -1.0),
        }
    } else {
        V2::new(a.cos(), a.sin())
    }
}

/// w turned by k quarter turns.
fn quarter(k: usize, w: V2) -> V2 {
    match k {
        0 => w,
        1 => V2::new(-w.y, w.x),
        2 => V2::new(-w.x, -w.y),
        _ => V2::new(w.y, -w.x),
    }
}

/// An arc or an elliptical arc in one form: c + u cos t + v sin t for t from t0 along a
/// signed sweep of at most a full turn. A direction w stands for the parameter whose
/// (cos t, sin t) it points along, so whether a parameter is on the sweep is a matter of the
/// signs of cross products, with no angle reduced.
#[derive(Clone, Copy, Debug)]
struct Conic {
    c: V2,
    u: V2,
    v: V2,
    /// |u| and |v|.
    a: f64,
    b: f64,
    t0: f64,
    sweep: f64,
    full: bool,
    circle: bool,
    /// (cos t, sin t) at the start and the end.
    s: V2,
    e: V2,
}

impl Conic {
    #[allow(clippy::too_many_arguments)]
    fn new(c: V2, u: V2, v: V2, a: f64, b: f64, t0: f64, t1: f64, circle: bool) -> Conic {
        let full = (t1 - t0).abs() >= TAU;
        let sweep = if full { TAU.copysign(t1 - t0) } else { t1 - t0 };
        let s = cis(t0);
        Conic { c, u, v, a, b, t0, sweep, full, circle, s, e: if full { s } else { cis(t1) } }
    }

    fn span(&self) -> f64 {
        self.sweep.abs()
    }

    fn ccw(&self) -> bool {
        self.sweep >= 0.0
    }

    fn point(&self, w: V2) -> V2 {
        self.c + self.u * w.x + self.v * w.y
    }

    /// Whether the direction w (of any length) is on the sweep, its ends included.
    fn holds(&self, w: V2) -> bool {
        if self.full {
            return true;
        }
        let (a, b) = if self.ccw() { (self.s, self.e) } else { (self.e, self.s) };
        let (ca, cb, span) = (cross(a, w), cross(w, b), self.span());
        // Past a and short of b picks the sweep out exactly, but for a sweep (or a gap)
        // under a quarter turn the antipode can pass too, by rounding: there a + b is long,
        // and the side of it w lies on settles it (elsewhere a + b may be rounding only).
        let m = w.dot(a + b);
        if span <= PI {
            ca >= 0.0 && cb >= 0.0 && (span > FRAC_PI_2 || m >= 0.0)
        } else {
            // Not in the gap from b round to a.
            !(ca < 0.0 && cb < 0.0 && (span < 3.0 * FRAC_PI_2 || m > 0.0))
        }
    }

    /// How far along the sweep the direction w lies, in radians from the start.
    fn progress(&self, w: V2) -> f64 {
        let a = cross(self.s, w).atan2(self.s.dot(w));
        let a = if self.ccw() { a } else { -a };
        (if a < 0.0 { a + TAU } else { a }).min(self.span())
    }

    /// The direction at the fraction t of the sweep: the ends' exactly.
    fn unit_at(&self, t: f64) -> V2 {
        if t == 0.0 {
            self.s
        } else if t == 1.0 {
            self.e
        } else {
            cis(self.t0 + t * self.sweep)
        }
    }

    /// The direction of a point on the curve, as a unit vector (exactly (0, 1) at a
    /// circle's top).
    fn unit_of(&self, p: V2) -> V2 {
        let q = p - self.c;
        let w = if self.circle { q } else { V2::new(q.dot(self.u) / (self.a * self.a), q.dot(self.v) / (self.b * self.b)) };
        let l = w.len();
        V2::new(w.x / l, w.y / l)
    }

    /// The distance from p to the curve, and the fraction of the sweep where it is reached.
    fn nearest(&self, p: V2) -> (f64, f64) {
        let mut best = ((self.point(self.s) - p).len(), 0.0);
        let de = (self.point(self.e) - p).len();
        if de < best.0 {
            best = (de, 1.0);
        }
        let span = self.span();
        if span == 0.0 {
            return best;
        }
        let mut take = |d: f64, w: V2| {
            if d < best.0 {
                best = (d, self.progress(w) / span);
            }
        };
        let q = p - self.c;
        if self.circle {
            let l = q.len();
            if l == 0.0 {
                take(self.a, self.s);
            } else if self.holds(q) {
                take((l - self.a).abs(), V2::new(q.x / l, q.y / l));
            }
            return best;
        }
        let (a, b) = (self.a, self.b);
        let (x, y) = (q.dot(self.u) / a, q.dot(self.v) / b);
        let k = (b - a) * (b + a);
        for quad in 0..4 {
            // f on this quarter turn as (q, e, g): q cs + e c + g s in s's cos and sin.
            let (fq, fe, fg) = match quad {
                0 => (k, -b * y, a * x),
                1 => (-k, a * x, b * y),
                2 => (k, b * y, -a * x),
                _ => (-k, -a * x, -b * y),
            };
            let g = [fe, 2.0 * (fq + fg), 0.0, 2.0 * (fg - fq), -fe];
            let g = trim(&g);
            let (dg, dn) = derivative(g);
            let crit = roots01(&dg[..dn]);
            let roots = if g.len() > 3 { isolate(g, &crit, &[]) } else { roots01(g) };
            for &t in [0.0].iter().chain(roots.all()).chain(crit.all()) {
                let den = 1.0 + t * t;
                let w = quarter(quad, V2::new((1.0 - t * t) / den, 2.0 * t / den));
                if self.holds(w) {
                    take(V2::new(a * w.x - x, b * w.y - y).len(), w);
                }
            }
        }
        best
    }

    /// How far the curve reaches along d: the ends, and the parameter of the full curve's
    /// farthest point where it is on the sweep.
    fn reach(&self, d: V2) -> f64 {
        let w = V2::new(self.u.dot(d), self.v.dot(d));
        let r = self.point(self.s).dot(d).max(self.point(self.e).dot(d));
        if w != ZERO && self.holds(w) {
            r.max(self.c.dot(d) + w.len())
        } else {
            r
        }
    }

    /// The point `reach` measures: the farthest point along d.
    fn extreme(&self, d: V2) -> V2 {
        let (a, b) = (self.point(self.s), self.point(self.e));
        let mut best = if a.dot(d) >= b.dot(d) { a } else { b };
        let w = V2::new(self.u.dot(d), self.v.dot(d));
        if w != ZERO && self.holds(w) {
            let l = w.len();
            let q = self.point(V2::new(w.x / l, w.y / l));
            if q.dot(d) > best.dot(d) {
                best = q;
            }
        }
        best
    }

    /// The signed crossings of the ray from p toward +x, from the ends as the contour joins
    /// them, by the rule `Piece::crossings` states.
    fn crossings(&self, ends: [V2; 2], p: V2, eq_above: bool, skip: &[f64]) -> i32 {
        let above = |y: f64| y > 0.0 || (eq_above && y == 0.0);
        let span = self.span();
        let ay = V2::new(self.u.y, self.v.y);
        let amp = ay.len();
        if span == 0.0 || amp == 0.0 {
            return 0;
        }
        // The direction of the top: y(t) = c.y + amp (n . (cos t, sin t)).
        let n = V2::new(ay.x / amp, ay.y / amp);
        let (a, b) = (ends[0] - p, ends[1] - p);
        // The knots, as (progress, y, x, skip) relative to p: the ends, the extremes in y
        // between them, and the parameters to skip.
        let mut knots: Vec<(f64, f64, f64, bool)> = vec![(0.0, a.y, a.x, false)];
        for w in [n, -n] {
            if self.holds(w) {
                let pr = self.progress(w);
                if pr > 0.0 && pr < span {
                    let q = self.point(w) - p;
                    knots.push((pr, q.y, q.x, false));
                }
            }
        }
        knots.sort_by(|x, y| x.0.total_cmp(&y.0));
        knots.push((span, b.y, b.x, false));
        for &t in skip {
            let s = if t == 1.0 { span } else { t * span };
            match knots.iter().position(|k| k.0 >= s) {
                Some(i) if knots[i].0 == s => knots[i].3 = true,
                Some(i) => knots.insert(i, (s, 0.0, 0.0, true)),
                None => {}
            }
        }
        if !skip.is_empty() {
            // A knot at p is on p's own branches, whatever its progress rounded to.
            for k in &mut knots {
                if k.1 == 0.0 && k.2 == 0.0 {
                    k.3 = true;
                }
            }
        }
        let mut total = 0;
        for w in knots.windows(2) {
            let ((_, ya, xa, sa), (_, yb, xb, sb)) = (w[0], w[1]);
            if sa || sb || above(ya) == above(yb) {
                continue;
            }
            let up = above(yb);
            let x = if ya == 0.0 {
                xa
            } else if yb == 0.0 {
                xb
            } else {
                // The line y = p.y meets the parameters' unit circle at n wv +- n' h, the
                // point behind n (turning the parameter on) where y rises with it.
                let wv = ((p.y - self.c.y) / amp).clamp(-1.0, 1.0);
                let h = ((1.0 - wv) * (1.0 + wv)).max(0.0).sqrt();
                let rising = up == self.ccw();
                let w = n * wv + perp(n) * if rising { -h } else { h };
                (self.point(w) - p).x
            };
            if x > 0.0 {
                total += if up { 1 } else { -1 };
            }
        }
        total
    }

    /// The Taylor coefficients in the fraction of the sweep at the direction w.
    fn taylor(&self, w: V2) -> [V2; 3] {
        let s = self.sweep;
        [(self.v * w.x - self.u * w.y) * s, (self.u * w.x + self.v * w.y) * (-0.5 * s * s), (self.u * w.y - self.v * w.x) * (s * s * s / 6.0)]
    }

    /// The lengths of a point's axes in the plane: within this of c holds the curve.
    fn radius(&self) -> f64 {
        self.a.max(self.b)
    }
}

/// A map's scale, rotation angle and whether it reflects, where it is exactly a similarity
/// (its columns exactly orthogonal and of exactly equal length, as a rotation, a mirror or
/// a uniform scale written out is).
fn similarity(m: &Affine2) -> Option<(f64, f64, bool)> {
    let [[a, b], [c, d]] = m.m;
    let s = a * a + c * c;
    (s > 0.0 && s == b * b + d * d && a * b + c * d == 0.0).then(|| (a.hypot(c), c.atan2(a), a * d - b * c < 0.0))
}

/// A parameter range moved: t + shift, or shift - t (reversing its direction) where
/// `flip`; a full turn stays exactly one.
fn moved(t0: f64, t1: f64, shift: f64, flip: bool) -> (f64, f64) {
    let f = |t: f64| if flip { shift - t } else { t + shift };
    let (b0, b1) = (f(t0), f(t1));
    if (t1 - t0).abs() >= TAU {
        (b0, b0 + TAU.copysign(b1 - b0))
    } else {
        (b0, b1)
    }
}

// ---- Pieces --------------------------------------------------------------------------

fn horner(c: &[V2], t: f64) -> V2 {
    c.iter().rev().fold(ZERO, |v, &x| v * t + x)
}

/// A lower bound on the distance from p to anything in the box (0 inside it).
fn gap(b: &Aabb2, p: V2) -> f64 {
    let gx = (b.min.x - p.x).max(p.x - b.max.x).max(0.0);
    let gy = (b.min.y - p.y).max(p.y - b.max.y).max(0.0);
    V2::new(gx, gy).len()
}

impl Piece {
    /// A segment's or a Bezier curve's control points, first and last on the curve; none
    /// for an arc or an ellipse.
    pub fn points(&self) -> &[V2] {
        match self {
            Piece::Line(p) => p,
            Piece::Quad(p) => p,
            Piece::Cubic(p) => p,
            Piece::Arc { .. } | Piece::Ellipse { .. } => &[],
        }
    }

    fn conic(&self) -> Option<Conic> {
        match *self {
            Piece::Arc { c, r, a0, a1 } => Some(Conic::new(c, V2::new(r, 0.0), V2::new(0.0, r), r, r, a0, a1, true)),
            Piece::Ellipse { c, major, ratio, t0, t1 } => {
                let v = perp(major) * ratio;
                Some(Conic::new(c, major, v, major.len(), v.len(), t0, t1, false))
            }
            _ => None,
        }
    }

    /// The first point, as the piece computes it (an outline reads its contour's joints
    /// from `Outline::ends`).
    pub fn start(&self) -> V2 {
        match self.conic() {
            Some(k) => k.point(k.s),
            None => self.points()[0],
        }
    }

    pub fn end(&self) -> V2 {
        match self.conic() {
            Some(k) => k.point(k.e),
            None => {
                let p = self.points();
                p[p.len() - 1]
            }
        }
    }

    /// How far an arc's or an ellipse's computed ends may lie from the points they stand
    /// for: a few hundred units in the last place of its size. Its angles give its ends only
    /// to rounding, so an outline reads an end that close to the point its contour joins it
    /// at as that point (`joints`); a reader building contours from arcs should make the
    /// pieces at a joint agree this well (a segment's end taken from the arc's `start` or
    /// `end` does). 0 for segments and Bezier curves, whose ends are exact.
    pub fn slack(&self) -> f64 {
        match self.conic() {
            Some(k) => 1024.0 * f64::EPSILON * (k.c.x.abs().max(k.c.y.abs()) + k.radius()),
            None => 0.0,
        }
    }

    /// B(t) - o in powers of t, lowest first, and how many there are (Bezier pieces).
    fn power(&self, o: V2) -> ([V2; 4], usize) {
        match *self {
            Piece::Line([a, b]) => ([a - o, b - a, ZERO, ZERO], 2),
            Piece::Quad([a, b, c]) => ([a - o, (b - a) * 2.0, (c - b) - (b - a), ZERO], 3),
            Piece::Cubic([a, b, c, d]) => ([a - o, (b - a) * 3.0, ((c - b) - (b - a)) * 3.0, (d - c) - (c - b) * 2.0 + (b - a)], 4),
            Piece::Arc { .. } | Piece::Ellipse { .. } => ([ZERO; 4], 0),
        }
    }

    /// The point at parameter t in [0, 1] (an arc's or an ellipse's fraction of its sweep).
    pub fn at(&self, t: f64) -> V2 {
        if let Some(k) = self.conic() {
            return k.point(k.unit_at(t));
        }
        let (c, n) = self.power(ZERO);
        horner(&c[..n], t)
    }

    /// The piece under an affine map, exactly. Bezier curves are affine invariant, so the
    /// map moves the control points. An arc under a similarity is an arc (its angles turned,
    /// or mirrored and so reversed); under any other map it is an elliptical arc. An
    /// elliptical arc under any map is one: the images of its axes are conjugate semi-axes
    /// u and w, and the parameter shift phi with tan 2 phi = 2 u.w / (|u|^2 - |w|^2) turns
    /// them into the principal ones, the longer first; where the map reverses orientation
    /// the parameter is mirrored, which reverses the direction.
    pub fn map(&self, m: &Affine2) -> Piece {
        match *self {
            Piece::Line(p) => Piece::Line(p.map(|q| m.apply(q))),
            Piece::Quad(p) => Piece::Quad(p.map(|q| m.apply(q))),
            Piece::Cubic(p) => Piece::Cubic(p.map(|q| m.apply(q))),
            Piece::Arc { c, r, a0, a1 } => match similarity(m) {
                Some((k, phi, flip)) => {
                    let (b0, b1) = moved(a0, a1, phi, flip);
                    Piece::Arc { c: m.apply(c), r: r * k, a0: b0, a1: b1 }
                }
                None => Piece::Ellipse { c, major: V2::new(r, 0.0), ratio: 1.0, t0: a0, t1: a1 }.map(m),
            },
            Piece::Ellipse { c, major, ratio, t0, t1 } => {
                let lin = |q: V2| V2::new(m.m[0][0] * q.x + m.m[0][1] * q.y, m.m[1][0] * q.x + m.m[1][1] * q.y);
                let (u, w) = (lin(major), lin(perp(major) * ratio));
                let c = m.apply(c);
                if let Some((_, _, flip)) = similarity(m) {
                    // The axes stay principal; a mirror turns the minor axis the other way.
                    let (b0, b1) = moved(t0, t1, 0.0, flip);
                    return Piece::Ellipse { c, major: u, ratio, t0: b0, t1: b1 };
                }
                let phi = 0.5 * (2.0 * u.dot(w)).atan2(u.dot(u) - w.dot(w));
                let (cp, sp) = (phi.cos(), phi.sin());
                // c + u cos t + w sin t = c + u2 cos(t - phi) + w2 sin(t - phi).
                let (u2, w2) = (u * cp + w * sp, w * cp - u * sp);
                let ratio = (w2.len() / u2.len()).min(1.0);
                let flip = cross(u2, w2) < 0.0;
                let (b0, b1) = moved(t0, t1, if flip { phi } else { -phi }, flip);
                Piece::Ellipse { c, major: u2, ratio, t0: b0, t1: b1 }
            }
        }
    }

    /// A box that holds the curve: the control points' for a Bezier piece, the curve's own
    /// for an arc or an ellipse.
    pub fn hull(&self) -> Aabb2 {
        if self.conic().is_some() {
            return self.extent();
        }
        self.points().iter().fold(Aabb2::EMPTY, |b, &q| b.add_point(q))
    }

    /// How far the curve reaches along d (the max of d . B(t)), exactly: for a Bezier piece
    /// the endpoints and the roots of the derivative of d . B; for an arc or an ellipse the
    /// ends and the farthest point of the whole curve where it is on the sweep.
    pub fn reach(&self, d: V2) -> f64 {
        if let Some(k) = self.conic() {
            return k.reach(d);
        }
        let (a, b) = (self.start().dot(d), self.end().dot(d));
        let mut r = a.max(b);
        if let Piece::Line(_) = self {
            return r;
        }
        let (c, n) = self.power(ZERO);
        let mut s = [0.0; 4];
        for i in 0..n {
            s[i] = c[i].dot(d);
        }
        let (ds, dn) = derivative(&s[..n]);
        for &t in roots01(&ds[..dn]).all() {
            r = r.max(poly(&s[..n], t));
        }
        r
    }

    /// The point `reach` measures: the curve's farthest point along d (the first of
    /// several that tie).
    pub fn extreme(&self, d: V2) -> V2 {
        if let Some(k) = self.conic() {
            return k.extreme(d);
        }
        let (a, b) = (self.start(), self.end());
        let mut best = if a.dot(d) >= b.dot(d) { a } else { b };
        if let Piece::Line(_) = self {
            return best;
        }
        let (c, n) = self.power(ZERO);
        let mut s = [0.0; 4];
        for i in 0..n {
            s[i] = c[i].dot(d);
        }
        let (ds, dn) = derivative(&s[..n]);
        for &t in roots01(&ds[..dn]).all() {
            let q = c[..n].iter().rev().fold(ZERO, |v, &x| v * t + x);
            if q.dot(d) > best.dot(d) {
                best = q;
            }
        }
        best
    }

    /// The curve's own box, from its extremes in x and y (not its control points').
    pub fn extent(&self) -> Aabb2 {
        let (x, y) = (V2::new(1.0, 0.0), V2::new(0.0, 1.0));
        Aabb2 { min: V2::new(-self.reach(-x), -self.reach(-y)), max: V2::new(self.reach(x), self.reach(y)) }
    }

    /// A lower bound on the distance from p to the curve, to skip it by.
    fn far(&self, p: V2) -> f64 {
        match self {
            Piece::Line(_) => f64::NEG_INFINITY,
            Piece::Quad(_) | Piece::Cubic(_) => gap(&self.hull(), p),
            Piece::Arc { c, .. } | Piece::Ellipse { c, .. } => (p - *c).len() - self.conic().map_or(0.0, |k| k.radius()),
        }
    }

    /// The distance from p to the curve, and a parameter where it is reached.
    pub fn nearest(&self, p: V2) -> (f64, f64) {
        if let Some(k) = self.conic() {
            return k.nearest(p);
        }
        if let Piece::Line([a, b]) = *self {
            // As a polygon's edge reads it (`solid::seg_dist2`), to the bit.
            let ab = b - a;
            let l2 = ab.dot(ab);
            let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
            return ((p - a - ab * t).len(), t);
        }
        let mut best = ((self.start() - p).len(), 0.0);
        let e = (self.end() - p).len();
        if e < best.0 {
            best = (e, 1.0);
        }
        let (c, n) = self.power(p);
        // f = Q . Q' with Q = B - p.
        let mut f = [0.0; 6];
        let m = if n == 3 {
            f[0] = c[0].dot(c[1]);
            f[1] = 2.0 * c[0].dot(c[2]) + c[1].dot(c[1]);
            f[2] = 3.0 * c[1].dot(c[2]);
            f[3] = 2.0 * c[2].dot(c[2]);
            4
        } else {
            f[0] = c[0].dot(c[1]);
            f[1] = 2.0 * c[0].dot(c[2]) + c[1].dot(c[1]);
            f[2] = 3.0 * (c[0].dot(c[3]) + c[1].dot(c[2]));
            f[3] = 4.0 * c[1].dot(c[3]) + 2.0 * c[2].dot(c[2]);
            f[4] = 5.0 * c[2].dot(c[3]);
            f[5] = 3.0 * c[3].dot(c[3]);
            6
        };
        let f = trim(&f[..m]);
        let (df, dn) = derivative(f);
        let crit = roots01(&df[..dn]);
        let (g, gn) = cubic_guesses(f);
        let roots = isolate(f, &crit, &g[..gn]);
        for &t in roots.all().iter().chain(crit.all()) {
            let d = horner(&c[..n], t).len();
            if d < best.0 {
                best = (d, t);
            }
        }
        best
    }

    /// The signed crossings of the ray from p toward +x with the piece (+1 where it runs
    /// up), its ends read as `ends` (its contour's joints, `Outline::ends`), by the
    /// half-open rule: a point at p's height counts as below, or as above when `eq_above`.
    /// The arcs that end at a parameter in `skip` are left out (the branches of a piece
    /// through p, which `local` reads from the curve's derivatives).
    pub fn crossings(&self, ends: [V2; 2], p: V2, eq_above: bool, skip: &[f64]) -> i32 {
        if let Some(k) = self.conic() {
            return k.crossings(ends, p, eq_above, skip);
        }
        let above = |y: f64| y > 0.0 || (eq_above && y == 0.0);
        let pts = self.points();
        if skip.is_empty() {
            // The curve lies in its control points' hull.
            let first = above(pts[0].y - p.y);
            if pts.iter().all(|q| above(q.y - p.y) == first) || pts.iter().all(|q| q.x - p.x <= 0.0) {
                return 0;
            }
        }
        let (a, b) = (self.start() - p, self.end() - p);
        if let Piece::Line([pa, pb]) = *self {
            // A segment through p is all branch; otherwise as a polygon's edge.
            if !skip.is_empty() || above(a.y) == above(b.y) {
                return 0;
            }
            let x = pa.x + (p.y - pa.y) / (pb.y - pa.y) * (pb.x - pa.x);
            return if p.x < x { if above(b.y) { 1 } else { -1 } } else { 0 };
        }
        let (c, n) = self.power(p);
        let (mut cx, mut cy) = ([0.0; 4], [0.0; 4]);
        for i in 0..n {
            cx[i] = c[i].x;
            cy[i] = c[i].y;
        }
        let (cx, cy) = (&cx[..n], &cy[..n]);
        // The knots: the ends, the extremes in y, and the parameters to skip.
        let (dy, dn) = derivative(cy);
        let mut knots: Vec<(f64, f64, bool)> = vec![(0.0, a.y, false)];
        for &t in roots01(&dy[..dn]).all() {
            knots.push((t, poly(cy, t), false));
        }
        knots.push((1.0, b.y, false));
        for &s in skip {
            match knots.iter().position(|k| k.0 >= s) {
                Some(i) if knots[i].0 == s => knots[i].2 = true,
                Some(i) => knots.insert(i, (s, 0.0, true)),
                None => {}
            }
        }
        let xlo = pts.iter().map(|q| q.x - p.x).fold(f64::INFINITY, f64::min);
        let mut total = 0;
        for w in knots.windows(2) {
            let ((ta, ya, sa), (tb, yb, sb)) = (w[0], w[1]);
            if sa || sb || above(ya) == above(yb) {
                continue;
            }
            let ahead = xlo > 0.0 || {
                let t = if ya == 0.0 {
                    ta
                } else if yb == 0.0 {
                    tb
                } else {
                    solve(cy, ta, tb, ya < 0.0, 0.5 * (ta + tb))
                };
                let x = if t == 0.0 {
                    a.x
                } else if t == 1.0 {
                    b.x
                } else {
                    poly(cx, t)
                };
                x > 0.0
            };
            if ahead {
                total += if above(yb) { 1 } else { -1 };
            }
        }
        total
    }

    /// The Taylor coefficients of B at t: B(t + u) = B(t) + e0 u + e1 u^2 + e2 u^3.
    fn taylor(&self, t: f64) -> [V2; 3] {
        if let Some(k) = self.conic() {
            return k.taylor(k.unit_at(t));
        }
        let (c, n) = self.power(ZERO);
        const BINOM: [[f64; 4]; 4] = [[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [1.0, 2.0, 1.0, 0.0], [1.0, 3.0, 3.0, 1.0]];
        let mut e = [ZERO; 3];
        for k in 1..4 {
            for (i, &ci) in c.iter().enumerate().take(n).skip(k) {
                e[k - 1] = e[k - 1] + ci * (BINOM[i][k] * t.powi((i - k) as i32));
            }
        }
        e
    }

    /// The Taylor coefficients at p, a point on the piece at parameter t: an arc's and an
    /// ellipse's from p's own direction, so a circle's top has an exactly level tangent.
    fn taylor_through(&self, p: V2, t: f64) -> [V2; 3] {
        match self.conic() {
            Some(k) => k.taylor(k.unit_of(p)),
            None => self.taylor(t),
        }
    }

    fn is_point(&self) -> bool {
        match self.conic() {
            Some(k) => k.span() == 0.0 || k.radius() == 0.0,
            None => {
                let p = self.points();
                p.iter().all(|&q| q == p[0])
            }
        }
    }

    fn is_full(&self) -> bool {
        self.conic().is_some_and(|k| k.full)
    }

    /// An arc or an ellipse as the GPU kernels read it (`isc_wgsl::outline_rows`), as
    /// c + u cos t + v sin t: rows (c, u), (v, code, span), (the directions (cos t, sin t)
    /// at its start and end), (its ends as its contour joins them). code's sign is the
    /// direction; its size 1 for a sweep of at most half a turn, 2 for more, 3 for a full
    /// turn; span the sweep's size. None for a segment or a Bezier curve.
    pub fn conic_rows(&self, ends: [V2; 2]) -> Option<[[f64; 4]; 4]> {
        let k = self.conic()?;
        let class = if k.full {
            3.0
        } else if k.span() <= PI {
            1.0
        } else {
            2.0
        };
        let code = if k.ccw() { class } else { -class };
        Some([[k.c.x, k.c.y, k.u.x, k.u.y], [k.v.x, k.v.y, code, k.span()], [k.s.x, k.s.y, k.e.x, k.e.y], [ends[0].x, ends[0].y, ends[1].x, ends[1].y]])
    }
}

// ---- The outline ---------------------------------------------------------------------

impl Fill {
    /// Whether signed crossings summing to n fill a point.
    pub fn filled(self, n: i32) -> bool {
        match self {
            Fill::NonZero => n != 0,
            Fill::EvenOdd => n % 2 != 0,
        }
    }
}

/// Each piece's ends as its contour joins them (`Outline::ends`). A segment's or a Bezier
/// curve's ends are its control points, exact; an arc's or an ellipse's are computed from
/// its angles and land within rounding of the point they join, which the crossings must
/// read as one point (a ray through a joint's height must see the contour arrive and leave
/// there at one height). So where a piece's end is not exactly the next piece's start, nor
/// (closing its contour) its contour's first start, but agrees with the nearer of them to
/// within the pieces' `slack`, the two are made one: the segment's or Bezier curve's point
/// where one of them is, else the earlier piece's. Ends that agree exactly are left as they
/// are, so an outline of segments and Bezier curves keeps every end as given.
pub fn joints(pieces: &[Piece]) -> Vec<[V2; 2]> {
    let mut ends: Vec<[V2; 2]> = pieces.iter().map(|q| [q.start(), q.end()]).collect();
    let n = pieces.len();
    let mut first = 0;
    for i in 0..n {
        let e = ends[i][1];
        if e == ends[first][0] {
            first = i + 1;
            continue;
        }
        if i + 1 < n && e == ends[i + 1][0] {
            continue;
        }
        let off = |j: usize| {
            let s = ends[j][0];
            let d = (s.x - e.x).abs().max((s.y - e.y).abs());
            (d <= pieces[i].slack().max(pieces[j].slack())).then_some(d)
        };
        let j = match (off(first), if i + 1 < n { off(i + 1) } else { None }) {
            (Some(a), Some(b)) if a <= b => first,
            (Some(_), None) => first,
            (_, Some(_)) => i + 1,
            (None, None) => continue,
        };
        if pieces[i].conic().is_some() && pieces[j].conic().is_none() {
            ends[i][1] = ends[j][0];
        } else {
            ends[j][0] = e;
        }
        if j == first {
            first = i + 1;
        }
    }
    ends
}

impl Outline {
    /// The outline of these pieces under the nonzero rule (glyphs).
    pub fn new(pieces: Vec<Piece>) -> Outline {
        Outline::with_fill(pieces, Fill::NonZero)
    }

    /// The outline of these pieces under a fill rule, its box from the curves' own extremes
    /// and its joints from `joints`.
    pub fn with_fill(pieces: Vec<Piece>, fill: Fill) -> Outline {
        let bounds = pieces.iter().fold(Aabb2::EMPTY, |b, q| b.union(q.extent()));
        let ends = joints(&pieces);
        Outline { pieces, bounds, fill, ends }
    }

    /// The signed distance: to the nearest piece, negative where the crossings of the ray
    /// toward +x fill the point. A curve that cannot be nearer than the best so far (its
    /// hull's box, or an arc's or ellipse's disc, no nearer) is skipped, which changes no
    /// value (min is exact and the box or disc holds the curve).
    pub fn sd(&self, p: V2) -> f64 {
        let mut d = f64::INFINITY;
        let mut crossed = 0i32;
        for (q, &ends) in self.pieces.iter().zip(&self.ends) {
            crossed += q.crossings(ends, p, false, &[]);
            if q.far(p) < d {
                d = d.min(q.nearest(p).0);
            }
        }
        if self.fill.filled(crossed) {
            -d
        } else {
            d
        }
    }

    /// The outline under an affine map, exactly (`Piece::map`), its joints read again.
    pub fn map(&self, m: &Affine2) -> Outline {
        Outline::with_fill(self.pieces.iter().map(|q| q.map(m)).collect(), self.fill)
    }

    /// How far the outline reaches along d, exactly.
    pub fn support(&self, d: V2) -> f64 {
        self.pieces.iter().map(|q| q.reach(d)).fold(f64::NEG_INFINITY, f64::max)
    }

    /// The outline's farthest point along d (`support`'s point).
    pub fn extreme(&self, d: V2) -> V2 {
        let mut best = (f64::NEG_INFINITY, ZERO);
        for q in &self.pieces {
            let x = q.extreme(d);
            let v = x.dot(d);
            if v > best.0 {
                best = (v, x);
            }
        }
        best.1
    }

    /// Whether the field is the exact distance: certified when no two pieces meet except
    /// at ends they share, and, under the nonzero rule, each piece has the fill on one side
    /// and not the other (under the even-odd rule crossing any piece flips the parity, so
    /// that holds already). Otherwise (overlapping contours, a contour inside another
    /// running the same way, or pieces that come too close for the check to separate) the
    /// field is a bound. Under the even-odd rule contours that cross are exact too (every
    /// piece still bounds the fill), but the check cannot tell a crossing from pieces
    /// running along each other, so it reports them as a bound.
    pub fn exact(&self) -> bool {
        let n = self.pieces.len();
        let ends: Vec<V2> = (0..n).filter(|&k| !self.pieces[k].is_point()).flat_map(|k| self.ends[k]).collect();
        // A piece that is one point bounds nothing; it is harmless where it sits on another
        // piece's end.
        if (0..n).any(|k| self.pieces[k].is_point() && !ends.contains(&self.ends[k][0])) {
            return false;
        }
        let real: Vec<usize> = (0..n).filter(|&i| !self.pieces[i].is_point()).collect();
        let boxes: Vec<Aabb2> = (0..n).map(|k| self.pieces[k].hull().add_point(self.ends[k][0]).add_point(self.ends[k][1])).collect();
        let mut order = real.clone();
        order.sort_by(|&i, &j| boxes[i].min.x.total_cmp(&boxes[j].min.x));
        for (k, &i) in order.iter().enumerate() {
            for &j in &order[k + 1..] {
                if boxes[j].min.x > boxes[i].max.x {
                    break;
                }
                if boxes[j].min.y > boxes[i].max.y || boxes[i].min.y > boxes[j].max.y {
                    continue;
                }
                if may_meet(&self.pieces[i], self.ends[i], &self.pieces[j], self.ends[j]) {
                    return false;
                }
            }
        }
        if self.fill == Fill::EvenOdd {
            return true;
        }
        // No piece crosses another, so the crossings on each side of a piece are the same
        // all along it: one look at its middle settles it.
        for &k in &real {
            let q = &self.pieces[k];
            let e = q.taylor(0.5);
            if e[0] == ZERO {
                return false;
            }
            let at = q.at(0.5);
            let mut on = vec![Vec::new(); n];
            on[k] = vec![0.5];
            let br = [Branch::new(e, true), Branch::new(e, false)];
            let left = V2::new(-e[0].y, e[0].x);
            let (l, r) = (probe(self, at, left, &on, &br), probe(self, at, -left, &on, &br));
            if self.fill.filled(l) == self.fill.filled(r) {
                return false;
            }
        }
        true
    }
}

// ---- Exact zeros ---------------------------------------------------------------------

/// One side of a piece through p, as a series in s > 0: the piece at p + x(s), y(s) with
/// x = x0 s + x1 s^2 + x2 s^3 (and y the same), leaving p (`forward`) or arriving at it.
#[derive(Clone, Copy, Debug)]
struct Branch {
    x: [f64; 3],
    y: [f64; 3],
    forward: bool,
}

impl Branch {
    fn new(e: [V2; 3], forward: bool) -> Branch {
        // Arriving: B(t - s), so odd powers change sign.
        let s = if forward { [1.0, 1.0, 1.0] } else { [-1.0, 1.0, -1.0] };
        Branch { x: [e[0].x * s[0], e[1].x * s[1], e[2].x * s[2]], y: [e[0].y * s[0], e[1].y * s[1], e[2].y * s[2]], forward }
    }

    /// The direction the branch leaves p in: its first term that is not zero.
    fn ray(&self) -> Option<V2> {
        (0..3).map(|k| V2::new(self.x[k], self.y[k])).find(|&v| v != ZERO)
    }

    /// The branch's crossing of the ray toward +x from p + t m, t > 0 infinitesimal: the
    /// branch reaches the ray's height p.y + t m.y where its first term in y has that sign
    /// (m.y = 0 reads as just above, as the half-open rule does), at s of order
    /// t^(1/(k+1)), and the crossing is ahead where its x there passes p.x + t m.x, read
    /// from the first terms of each.
    fn crossing(&self, m: V2) -> i32 {
        let Some(k) = (0..3).find(|&k| self.y[k] != 0.0) else { return 0 };
        let a = self.y[k];
        let up = m.y >= 0.0;
        if (a > 0.0) != up {
            return 0;
        }
        let ahead = if m.y == 0.0 {
            m.x < 0.0
        } else {
            match (0..3).find(|&j| self.x[j] != 0.0) {
                Some(j) if j < k => self.x[j] > 0.0,
                Some(j) if j == k => self.x[j] * (m.y / a) > m.x,
                _ => m.x < 0.0,
            }
        };
        if !ahead {
            return 0;
        }
        let s = if up { 1 } else { -1 };
        if self.forward {
            s
        } else {
            -s
        }
    }
}

/// The crossings at p + t m (t > 0 infinitesimal): the pieces away from p by the half-open
/// rule at the probe's height, the pieces through p by their other arcs and their branches.
fn probe(o: &Outline, p: V2, m: V2, on: &[Vec<f64>], branches: &[Branch]) -> i32 {
    let low = m.y < 0.0;
    let far: i32 = o.pieces.iter().zip(&o.ends).zip(on).map(|((q, &e), s)| q.crossings(e, p, low, s)).sum();
    far + branches.iter().map(|b| b.crossing(m)).sum::<i32>()
}

/// The outline's cones at a point where its value is exactly zero: the pieces through p
/// cut the directions around it into sectors, each inside or outside by the outline's fill
/// rule read an infinitesimal step into it. A piece through p leaves it along its tangent
/// (or its first derivative that is not zero), and reaches the probes' heights by its first
/// terms, so a horizontal tangent with curvature is read right.
pub fn local(o: &Outline, p: V2) -> Local {
    let mut on = vec![Vec::new(); o.pieces.len()];
    let mut branches = Vec::new();
    for (k, q) in o.pieces.iter().enumerate() {
        if q.is_point() {
            continue;
        }
        let ends = o.ends[k];
        let mut ts = Vec::new();
        if ends[0] == p {
            ts.push((0.0, q.taylor(0.0)));
        }
        if ends[1] == p {
            ts.push((1.0, q.taylor(1.0)));
        }
        if ts.is_empty() {
            let (d, t) = q.nearest(p);
            if d != 0.0 {
                continue;
            }
            if q.is_full() && (t == 0.0 || t == 1.0) {
                // A full turn's start is its end too.
                ts.extend([(0.0, q.taylor(0.0)), (1.0, q.taylor(1.0))]);
            } else {
                ts.push((t, q.taylor_through(p, t)));
            }
        }
        for &(t, e) in &ts {
            if t < 1.0 {
                branches.push(Branch::new(e, true));
            }
            if t > 0.0 {
                branches.push(Branch::new(e, false));
            }
        }
        on[k] = ts.iter().map(|x| x.0).collect();
    }
    let rays: Vec<V2> = branches.iter().filter_map(Branch::ray).collect();
    sectors(rays, |m| o.fill.filled(probe(o, p, m, &on, &branches)))
}

// ---- Pieces that may meet (for `exact`) ----------------------------------------------

/// Halvings below which two pieces that still may meet are taken to meet.
const SPLIT_DEPTH: u32 = 24;

/// Part of a piece: points whose hull holds it (a Bezier part's control points; an arc
/// part's ends and the meeting point of its end tangents), whether it holds the piece's
/// start and end, and for an arc part its curve and parameter range.
#[derive(Clone, Copy, Debug)]
struct Sub {
    p: [V2; 4],
    n: usize,
    ends: [bool; 2],
    arc: Option<(Conic, f64, f64)>,
}

impl Sub {
    /// The piece as parts, its ends at the contour's joints: a Bezier piece whole, an arc
    /// or an ellipse in parts of at most a quarter turn, each the image of a circular arc
    /// and so inside the triangle of its ends and its end tangents' meeting point.
    fn parts(q: &Piece, ends: [V2; 2]) -> Vec<Sub> {
        let Some(k) = q.conic() else {
            let pts = q.points();
            let mut p = [ZERO; 4];
            p[..pts.len()].copy_from_slice(pts);
            return vec![Sub { p, n: pts.len(), ends: [true, true], arc: None }];
        };
        let m = ((k.span() / FRAC_PI_2).ceil() as usize).max(1);
        let ang = |i: usize| k.t0 + k.sweep * (i as f64 / m as f64);
        let at = |i: usize| {
            if i == 0 {
                ends[0]
            } else if i == m {
                ends[1]
            } else {
                k.point(V2::new(ang(i).cos(), ang(i).sin()))
            }
        };
        (0..m).map(|i| Sub::arc_part(k, ang(i), ang(i + 1), at(i), at(i + 1), [i == 0, i + 1 == m])).collect()
    }

    fn arc_part(k: Conic, a: f64, b: f64, pa: V2, pb: V2, ends: [bool; 2]) -> Sub {
        let (mid, h) = (0.5 * (a + b), 0.5 * (b - a));
        let ctrl = k.c + (k.u * mid.cos() + k.v * mid.sin()) * (1.0 / h.cos());
        Sub { p: [pa, ctrl, pb, ZERO], n: 3, ends, arc: Some((k, a, b)) }
    }

    fn end(&self, e: usize) -> V2 {
        if e == 0 {
            self.p[0]
        } else {
            self.p[self.n - 1]
        }
    }

    fn bbox(&self) -> Aabb2 {
        self.p[..self.n].iter().fold(Aabb2::EMPTY, |b, &q| b.add_point(q))
    }

    /// The two halves (de Casteljau at 1/2, or an arc's parameter range halved), which keep
    /// the ends exactly.
    fn halves(&self) -> (Sub, Sub) {
        if let Some((k, a, b)) = self.arc {
            let m = 0.5 * (a + b);
            let pm = k.point(V2::new(m.cos(), m.sin()));
            return (Sub::arc_part(k, a, m, self.p[0], pm, [self.ends[0], false]), Sub::arc_part(k, m, b, pm, self.p[2], [false, self.ends[1]]));
        }
        let n = self.n;
        let mut rows = [[ZERO; 4]; 4];
        rows[0] = self.p;
        for r in 1..n {
            for i in 0..n - r {
                rows[r][i] = (rows[r - 1][i] + rows[r - 1][i + 1]) * 0.5;
            }
        }
        let (mut l, mut h) = ([ZERO; 4], [ZERO; 4]);
        for i in 0..n {
            l[i] = rows[i][0];
            h[i] = rows[n - 1 - i][i];
        }
        (Sub { p: l, n, ends: [self.ends[0], false], arc: None }, Sub { p: h, n, ends: [false, self.ends[1]], arc: None })
    }

    /// The unit direction the part leaves v in (v one of its ends), from its first control
    /// point that is not v.
    fn leaving(&self, v: V2) -> Option<V2> {
        let pts = &self.p[..self.n];
        let q = if pts[0] == v { pts.iter().find(|&&q| q != v) } else { pts.iter().rev().find(|&&q| q != v) }?;
        let d = *q - v;
        Some(d * (1.0 / d.len()))
    }
}

/// Two parts sharing the end v meet nowhere else when a line through v separates them: the
/// one across the difference of the directions they leave v in.
fn separated(x: &Sub, y: &Sub, v: V2) -> bool {
    let (Some(u), Some(w)) = (x.leaving(v), y.leaving(v)) else { return false };
    let s = u - w;
    if s == ZERO {
        return false;
    }
    x.p[..x.n].iter().all(|&q| q == v || (q - v).dot(s) > 0.0) && y.p[..y.n].iter().all(|&q| q == v || (q - v).dot(s) < 0.0)
}

/// Whether two pieces may meet anywhere but at ends they share: their parts are halved
/// while their hulls' boxes overlap and no line through a shared end separates them.
fn may_meet(a: &Piece, ea: [V2; 2], b: &Piece, eb: [V2; 2]) -> bool {
    let (pa, pb) = (Sub::parts(a, ea), Sub::parts(b, eb));
    let mut stack: Vec<(Sub, Sub, u32)> = pa.iter().flat_map(|&x| pb.iter().map(move |&y| (x, y, 0u32))).collect();
    while let Some((x, y, depth)) = stack.pop() {
        let (bx, by) = (x.bbox(), y.bbox());
        if bx.max.x < by.min.x || by.max.x < bx.min.x || bx.max.y < by.min.y || by.max.y < bx.min.y {
            continue;
        }
        let mut shared = Vec::new();
        for ex in 0..2 {
            for ey in 0..2 {
                if x.ends[ex] && y.ends[ey] && x.end(ex) == y.end(ey) && !shared.contains(&x.end(ex)) {
                    shared.push(x.end(ex));
                }
            }
        }
        if shared.len() == 1 && separated(&x, &y, shared[0]) {
            continue;
        }
        if depth == SPLIT_DEPTH {
            return true;
        }
        let ((x0, x1), (y0, y1)) = (x.halves(), y.halves());
        for (s, t) in [(x0, y0), (x0, y1), (x1, y0), (x1, y1)] {
            stack.push((s, t, depth + 1));
        }
    }
    false
}

// ---- Glyph-like shapes, for checking other evaluators against this one ---------------

/// A circle about c of n quadratic pieces, counterclockwise or not.
fn quad_circle(c: V2, r: f64, n: usize, ccw: bool) -> Vec<Piece> {
    let s = if ccw { 1.0 } else { -1.0 };
    let at = |a: f64, rr: f64| c + V2::new(a.cos(), s * a.sin()) * rr;
    let h = std::f64::consts::PI / n as f64;
    // Each piece ends exactly where the next starts (sin 2 pi is not 0).
    (0..n).map(|i| Piece::Quad([at(2.0 * h * i as f64, r), at(2.0 * h * i as f64 + h, r / h.cos()), at(2.0 * h * ((i + 1) % n) as f64, r)])).collect()
}

/// A circle-like contour of four cubic pieces, some control points pushed by `wobble`.
fn cubic_blob(c: V2, r: f64, ccw: bool, wobble: f64) -> Vec<Piece> {
    let k = 0.552_284_749_830_793_6 * r;
    let s = if ccw { 1.0 } else { -1.0 };
    let p = |x: f64, y: f64| c + V2::new(x, s * y);
    let pts = [p(r, 0.0), p(r, k + wobble), p(k, r), p(0.0, r), p(-k - wobble, r), p(-r, k), p(-r, 0.0), p(-r, -k), p(-k, -r - wobble), p(0.0, -r), p(k, -r), p(r + wobble, -k)];
    (0..4).map(|i| Piece::Cubic([pts[3 * i], pts[3 * i + 1], pts[3 * i + 2], pts[(3 * i + 3) % 12]])).collect()
}

/// A "D": a straight back and a cubic bowl, with a line and a quadratic on top.
fn d_shape() -> Vec<Piece> {
    vec![
        Piece::Line([V2::new(0.0, 0.0), V2::new(4.0, 0.0)]),
        Piece::Cubic([V2::new(4.0, 0.0), V2::new(9.0, 0.0), V2::new(9.0, 10.0), V2::new(4.0, 10.0)]),
        Piece::Quad([V2::new(4.0, 10.0), V2::new(2.0, 11.0), V2::new(0.0, 10.0)]),
        Piece::Line([V2::new(0.0, 10.0), V2::new(0.0, 0.0)]),
    ]
}

/// A rounded rectangle lo..hi with corner radius r: segments and quarter arcs,
/// counterclockwise (or not), as a DXF drawing gives one.
fn rounded(lo: V2, hi: V2, r: f64, ccw: bool) -> Vec<Piece> {
    let v = V2::new;
    let (q1, q2, q3) = (FRAC_PI_2, PI, 3.0 * FRAC_PI_2);
    let p = vec![
        Piece::Line([v(lo.x + r, lo.y), v(hi.x - r, lo.y)]),
        Piece::Arc { c: v(hi.x - r, lo.y + r), r, a0: -q1, a1: 0.0 },
        Piece::Line([v(hi.x, lo.y + r), v(hi.x, hi.y - r)]),
        Piece::Arc { c: v(hi.x - r, hi.y - r), r, a0: 0.0, a1: q1 },
        Piece::Line([v(hi.x - r, hi.y), v(lo.x + r, hi.y)]),
        Piece::Arc { c: v(lo.x + r, hi.y - r), r, a0: q1, a1: q2 },
        Piece::Line([v(lo.x, hi.y - r), v(lo.x, lo.y + r)]),
        Piece::Arc { c: v(lo.x + r, lo.y + r), r, a0: q2, a1: q3 },
    ];
    if ccw {
        p
    } else {
        reversed(&p)
    }
}

/// A contour run the other way.
fn reversed(p: &[Piece]) -> Vec<Piece> {
    p.iter()
        .rev()
        .map(|q| match *q {
            Piece::Line([a, b]) => Piece::Line([b, a]),
            Piece::Quad([a, b, c]) => Piece::Quad([c, b, a]),
            Piece::Cubic([a, b, c, d]) => Piece::Cubic([d, c, b, a]),
            Piece::Arc { c, r, a0, a1 } => Piece::Arc { c, r, a0: a1, a1: a0 },
            Piece::Ellipse { c, major, ratio, t0, t1 } => Piece::Ellipse { c, major, ratio, t0: t1, t1: t0 },
        })
        .collect()
}

/// A slot with a full circle and a full ellipse inside it, all running the same way: holes
/// under the even-odd rule. The circle starts off its quarter turns; the ellipse runs
/// clockwise.
fn washer(at: V2) -> Vec<Piece> {
    let mut p = rounded(at, at + V2::new(20.0, 14.0), 3.0, true);
    p.push(Piece::Arc { c: at + V2::new(6.0, 7.0), r: 3.0, a0: 0.3, a1: 0.3 + TAU });
    p.push(Piece::Ellipse { c: at + V2::new(14.5, 7.0), major: V2::new(3.0, 2.0), ratio: 0.5, t0: 0.0, t1: -TAU });
    p
}

/// An arch: a half ellipse over a segment, and a quarter circle bitten out of a corner,
/// each through the ray at its ends' and extremes' heights.
fn arch(at: V2) -> Vec<Piece> {
    let v = V2::new;
    vec![
        Piece::Line([at + v(1.0, 0.0), at + v(10.0, 0.0)]),
        Piece::Line([at + v(10.0, 0.0), at + v(10.0, 2.0)]),
        Piece::Ellipse { c: at + v(5.0, 2.0), major: v(5.0, 0.0), ratio: 0.8, t0: 0.0, t1: PI },
        Piece::Line([at + v(0.0, 2.0), at + v(0.0, 1.0)]),
        // Clockwise, bulging into the arch.
        Piece::Arc { c: at, r: 1.0, a0: FRAC_PI_2, a1: 0.0 },
    ]
}

/// Glyph-like outlines that other evaluators (the GPU kernels, the tape) are checked
/// against: an "O" of quadratic pieces with its hole running the other way, a "D" of
/// segments, a cubic and a quadratic, a cubic blob with a hole, two overlapping contours (a
/// bound); and, of DXF's kind, a washer of segments, arcs, a full circle and a full ellipse
/// under the even-odd rule, two overlapping full ellipses under the even-odd rule (their
/// lens a hole), and an arch of an elliptical and a circular arc sheared, so its arcs are
/// ellipses mapped.
#[doc(hidden)]
pub fn specimen() -> Vec<Outline> {
    let mut o = quad_circle(V2::new(10.0, 10.0), 10.0, 8, true);
    o.extend(quad_circle(V2::new(10.0, 10.0), 6.0, 8, false));
    let mut blob = cubic_blob(V2::new(32.0, 10.0), 8.0, true, 3.0);
    blob.extend(cubic_blob(V2::new(32.5, 10.3), 3.0, false, -1.0));
    let d = d_shape().iter().map(|q| q.map(&Affine2 { m: [[1.0, 0.0], [0.0, 1.0]], t: V2::new(44.0, 2.0) })).collect();
    let mut two = cubic_blob(V2::new(62.0, 10.0), 5.0, true, 0.0);
    two.extend(cubic_blob(V2::new(68.0, 10.0), 5.0, true, 1.0));
    let lens = vec![
        Piece::Ellipse { c: V2::new(104.0, 10.0), major: V2::new(6.0, 0.0), ratio: 0.6, t0: 0.0, t1: TAU },
        Piece::Ellipse { c: V2::new(109.0, 10.5), major: V2::new(1.5, 5.0), ratio: 0.7, t0: 1.0, t1: 1.0 + TAU },
    ];
    let shear = Affine2 { m: [[1.2, 0.5], [0.1, 0.8]], t: V2::new(118.0, 3.0) };
    vec![
        Outline::new(o),
        Outline::new(blob),
        Outline::new(d),
        Outline::new(two),
        Outline::with_fill(washer(V2::new(75.0, 3.0)), Fill::EvenOdd),
        Outline::with_fill(lens, Fill::EvenOdd),
        Outline::new(arch(V2::new(0.0, 0.0))).map(&shear),
    ]
}

/// The specimen as a solid, under every node an outline meets: extruded in a union, read
/// through a 2D transform node and a 3D one, and revolved.
#[doc(hidden)]
pub fn specimen_solid() -> crate::solid::Solid {
    use crate::geom::{Affine, V3};
    use crate::solid::{Revolve, Shape2, Solid, Transform, Union};
    let sp = specimen();
    let m = Affine2 { m: [[0.6 * 1.5, -0.8 * 1.5], [0.8 * 1.5, 0.6 * 1.5]], t: V2::new(20.0, 30.0) };
    let to_child = m.inverse().expect("a rotation and scale");
    let turned = Shape2::Transform(Box::new(Transform { norm: to_child.norm(), to_child, to_parent: m, child: Shape2::Outline(Box::new(sp[2].clone())) }));
    let mut kids = vec![Shape2::Outline(Box::new(sp[0].clone())), Shape2::Outline(Box::new(sp[1].clone())), turned, Shape2::Outline(Box::new(sp[3].clone()))];
    kids.extend(sp[4..].iter().map(|o| Shape2::Outline(Box::new(o.clone()))));
    let boxes = kids.iter().map(Shape2::bounds).collect();
    let flat = Solid::Extrude { shape: Box::new(Shape2::Union(Box::new(Union::of2(kids, boxes)))), h: 4.0 };
    let d = Shape2::Outline(Box::new(sp[2].clone()));
    let spun = Solid::Revolve(Box::new(Revolve { exact: d.exact(), shape: d.clone(), field: d }));
    let a = Affine { m: [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], t: V3::new(0.0, -20.0, 0.0) };
    let ai = a.inverse().expect("a rotation");
    let stood = Solid::Transform(Box::new(Transform { norm: ai.norm(), to_child: ai, to_parent: a, child: Solid::Extrude { shape: Box::new(Shape2::Outline(Box::new(sp[0].clone()))), h: 2.0 } }));
    let kids = vec![flat, spun, stood];
    let boxes = kids.iter().map(Solid::bounds).collect();
    Solid::Union(Box::new(Union::of3(kids, boxes)))
}

#[cfg(test)]
mod tests;
