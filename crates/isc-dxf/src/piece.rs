//! Points, affine maps and the exact pieces a drawing is made of.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct P2 {
    pub x: f64,
    pub y: f64,
}

impl P2 {
    pub const ZERO: P2 = P2 { x: 0.0, y: 0.0 };

    pub const fn new(x: f64, y: f64) -> P2 {
        P2 { x, y }
    }

    pub fn dot(self, o: P2) -> f64 {
        self.x * o.x + self.y * o.y
    }

    pub fn cross(self, o: P2) -> f64 {
        self.x * o.y - self.y * o.x
    }

    pub fn len(self) -> f64 {
        self.x.hypot(self.y)
    }

    /// Rotated a quarter turn counterclockwise.
    pub fn perp(self) -> P2 {
        P2::new(-self.y, self.x)
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }
}

impl std::ops::Add for P2 {
    type Output = P2;
    fn add(self, o: P2) -> P2 {
        P2::new(self.x + o.x, self.y + o.y)
    }
}

impl std::ops::Sub for P2 {
    type Output = P2;
    fn sub(self, o: P2) -> P2 {
        P2::new(self.x - o.x, self.y - o.y)
    }
}

impl std::ops::Mul<f64> for P2 {
    type Output = P2;
    fn mul(self, s: f64) -> P2 {
        P2::new(self.x * s, self.y * s)
    }
}

/// An affine map p -> m p + t (m by rows).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Map {
    pub m: [[f64; 2]; 2],
    pub t: P2,
}

impl Map {
    pub const IDENTITY: Map = Map { m: [[1.0, 0.0], [0.0, 1.0]], t: P2::ZERO };

    pub fn linear(&self, v: P2) -> P2 {
        P2::new(self.m[0][0] * v.x + self.m[0][1] * v.y, self.m[1][0] * v.x + self.m[1][1] * v.y)
    }

    pub fn apply(&self, p: P2) -> P2 {
        self.linear(p) + self.t
    }

    pub fn det(&self) -> f64 {
        self.m[0][0] * self.m[1][1] - self.m[0][1] * self.m[1][0]
    }

    /// The linear part as a scale times a rotation (and a reflection where the
    /// determinant is negative): Some((scale, angle of the image of +x)), or None where it
    /// stretches one way more than another.
    fn similarity(&self) -> Option<(f64, f64)> {
        let (a, b, c, d) = (self.m[0][0], self.m[0][1], self.m[1][0], self.m[1][1]);
        let k = a.hypot(c);
        let tol = 1e-14 * k;
        let same = if self.det() >= 0.0 { (a - d).abs() <= tol && (b + c).abs() <= tol } else { (a + d).abs() <= tol && (b - c).abs() <= tol };
        (k > 0.0 && same).then(|| (k, c.atan2(a)))
    }
}

/// Sine and cosine of an angle in degrees, exact at multiples of 90 degrees and
/// symmetric about them, so that a quarter turn maps axis-aligned lines to axis-aligned
/// lines exactly.
pub fn sin_cos_degrees(deg: f64) -> (f64, f64) {
    if !deg.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let mut x = deg % 360.0;
    if x < 0.0 {
        x += 360.0;
    }
    let quadrant = (x / 90.0).floor();
    let r = x - quadrant * 90.0;
    let (s, c) = if r == 0.0 { (0.0, 1.0) } else { (r.to_radians().sin(), r.to_radians().cos()) };
    match quadrant as i32 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// One exact piece of a drawing.
///
/// - `Line`: from `a` to `b`.
/// - `Arc`: centre `c`, radius `r`, from angle `a0` to `a1` in radians, counterclockwise
///   where a1 > a0; a full circle sweeps 2 pi.
/// - `Ellipse`: c + major cos t + minor sin t for t from `t0` to `t1`, where minor is
///   `major` turned a quarter counterclockwise and scaled by `ratio` (DXF's ELLIPSE).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Piece {
    Line { a: P2, b: P2 },
    Arc { c: P2, r: f64, a0: f64, a1: f64 },
    Ellipse { c: P2, major: P2, ratio: f64, t0: f64, t1: f64 },
}

impl Piece {
    /// The point at parameter `t` (an angle for arcs and ellipses, 0 to 1 for lines).
    pub fn eval(&self, t: f64) -> P2 {
        match *self {
            Piece::Line { a, b } => a + (b - a) * t,
            Piece::Arc { c, r, .. } => c + P2::new(t.cos(), t.sin()) * r,
            Piece::Ellipse { c, major, ratio, .. } => c + major * t.cos() + major.perp() * (ratio * t.sin()),
        }
    }

    /// The parameter interval, start to end.
    pub fn span(&self) -> (f64, f64) {
        match *self {
            Piece::Line { .. } => (0.0, 1.0),
            Piece::Arc { a0, a1, .. } => (a0, a1),
            Piece::Ellipse { t0, t1, .. } => (t0, t1),
        }
    }

    /// The point a fraction `s` of the way along the parameter interval.
    pub fn at(&self, s: f64) -> P2 {
        let (t0, t1) = self.span();
        self.eval(t0 + (t1 - t0) * s)
    }

    pub fn start(&self) -> P2 {
        match *self {
            Piece::Line { a, .. } => a,
            _ => self.eval(self.span().0),
        }
    }

    pub fn end(&self) -> P2 {
        match *self {
            Piece::Line { b, .. } => b,
            _ => self.eval(self.span().1),
        }
    }

    pub fn is_line(&self) -> bool {
        matches!(self, Piece::Line { .. })
    }

    /// The same set, run the other way.
    pub fn reversed(&self) -> Piece {
        match *self {
            Piece::Line { a, b } => Piece::Line { a: b, b: a },
            Piece::Arc { c, r, a0, a1 } => Piece::Arc { c, r, a0: a1, a1: a0 },
            Piece::Ellipse { c, major, ratio, t0, t1 } => Piece::Ellipse { c, major, ratio, t0: t1, t1: t0 },
        }
    }

    /// The piece seen through `m`, exactly: a line stays a line, an arc stays an arc under
    /// a similarity and becomes an elliptical arc otherwise, and an elliptical arc is put
    /// back on its principal axes. None where `m` flattens a curve to a segment.
    pub fn map(&self, m: &Map) -> Option<Piece> {
        match *self {
            Piece::Line { a, b } => Some(Piece::Line { a: m.apply(a), b: m.apply(b) }),
            Piece::Arc { c, r, a0, a1 } => match m.similarity() {
                Some((k, rot)) if m.det() > 0.0 => Some(Piece::Arc { c: m.apply(c), r: r * k, a0: a0 + rot, a1: a1 + rot }),
                // A reflection: the angle phi goes to rot - phi.
                Some((k, rot)) => Some(Piece::Arc { c: m.apply(c), r: r * k, a0: rot - a0, a1: rot - a1 }),
                None => conjugate(m.apply(c), m.linear(P2::new(r, 0.0)), m.linear(P2::new(0.0, r)), a0, a1),
            },
            Piece::Ellipse { c, major, ratio, t0, t1 } => conjugate(m.apply(c), m.linear(major), m.linear(major.perp() * ratio), t0, t1),
        }
    }

    /// The exact bounding box: the ends and the extremes in x and y inside the sweep.
    pub fn bounds(&self) -> (P2, P2) {
        let mut lo = self.start();
        let mut hi = lo;
        let mut add = |p: P2| {
            lo = P2::new(lo.x.min(p.x), lo.y.min(p.y));
            hi = P2::new(hi.x.max(p.x), hi.y.max(p.y));
        };
        add(self.end());
        let (t0, t1) = self.span();
        let (lo_t, hi_t) = (t0.min(t1), t0.max(t1));
        // Where dx/dt = 0 and dy/dt = 0, every half turn from a first one.
        let firsts: [f64; 2] = match *self {
            Piece::Line { .. } => return (lo, hi),
            Piece::Arc { .. } => [0.0, FRAC_PI_2],
            Piece::Ellipse { major, ratio, .. } => {
                let n = major.perp() * ratio;
                [n.x.atan2(major.x), n.y.atan2(major.y)]
            }
        };
        for f in firsts {
            let mut t = f + ((lo_t - f) / PI).ceil() * PI;
            while t <= hi_t {
                add(self.eval(t));
                t += PI;
            }
        }
        (lo, hi)
    }
}

/// The elliptical arc c + p cos t + q sin t, t from t0 to t1, for any two independent
/// conjugate semi-diameters p and q, on its principal axes in `Piece::Ellipse` form.
fn conjugate(c: P2, p: P2, q: P2, t0: f64, t1: f64) -> Option<Piece> {
    if !(p.cross(q) != 0.0 && p.is_finite() && q.is_finite()) {
        return None;
    }
    // |p cos s + q sin s|^2 is largest at s = theta.
    let theta = 0.5 * (2.0 * p.dot(q)).atan2(p.dot(p) - q.dot(q));
    let (s, co) = theta.sin_cos();
    let u = p * co + q * s;
    let v = q * co - p * s;
    // c + p cos t + q sin t = c + u cos(t - theta) + v sin(t - theta).
    let ratio = v.len() / u.len();
    if u.cross(v) > 0.0 {
        Some(Piece::Ellipse { c, major: u, ratio, t0: t0 - theta, t1: t1 - theta })
    } else {
        // v runs clockwise of u: with t' = theta - t the minor axis is -v.
        Some(Piece::Ellipse { c, major: u, ratio, t0: theta - t0, t1: theta - t1 })
    }
}

/// An arc's sweep normalized as DXF reads it: the end angle raised by whole turns until it
/// is not below the start. Degrees in, degrees out.
pub(crate) fn ccw_end(start: f64, mut end: f64, turn: f64) -> f64 {
    if start.is_finite() && end.is_finite() {
        while start > end {
            end += turn;
        }
    }
    end
}

pub(crate) const FULL_TURN: f64 = TAU;

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: P2, b: P2) -> bool {
        (a - b).len() < 1e-12
    }

    #[test]
    fn maps_keep_the_curve() {
        let maps = [
            Map { m: [[0.0, -2.0], [2.0, 0.0]], t: P2::new(1.0, 2.0) },
            Map { m: [[-1.0, 0.0], [0.0, 1.0]], t: P2::new(0.0, 0.0) },
            Map { m: [[3.0, 0.5], [0.2, -1.0]], t: P2::new(-4.0, 1.0) },
            Map { m: [[2.0, 0.0], [0.0, 0.5]], t: P2::new(0.0, 0.0) },
        ];
        let pieces = [
            Piece::Arc { c: P2::new(1.0, 1.0), r: 2.0, a0: 0.3, a1: 2.5 },
            Piece::Ellipse { c: P2::new(-1.0, 0.0), major: P2::new(3.0, 1.0), ratio: 0.4, t0: -0.5, t1: 4.0 },
        ];
        for m in &maps {
            for p in &pieces {
                let q = p.map(m).unwrap();
                for i in 0..=20 {
                    let s = i as f64 / 20.0;
                    assert!(close(q.at(s), m.apply(p.at(s))), "{m:?} {p:?} {q:?} at {s}");
                }
                if let Piece::Ellipse { major, ratio, .. } = q {
                    assert!(ratio > 0.0 && ratio <= 1.0 + 1e-12 && major.len() > 0.0);
                }
            }
        }
    }

    #[test]
    fn exact_quarter_turns() {
        assert_eq!(sin_cos_degrees(90.0), (1.0, 0.0));
        assert_eq!(sin_cos_degrees(-90.0), (-1.0, 0.0));
        assert_eq!(sin_cos_degrees(540.0), (0.0, -1.0));
        let (s, c) = sin_cos_degrees(30.0);
        assert!((s - 0.5).abs() < 1e-15 && (c - 0.75f64.sqrt()).abs() < 1e-15);
    }

    #[test]
    fn arc_bounds() {
        let a = Piece::Arc { c: P2::ZERO, r: 1.0, a0: 0.0, a1: PI };
        let (lo, hi) = a.bounds();
        assert!(close(lo, P2::new(-1.0, 0.0)) && close(hi, P2::new(1.0, 1.0)), "{lo:?} {hi:?}");
        let e = Piece::Ellipse { c: P2::ZERO, major: P2::new(2.0, 0.0), ratio: 0.5, t0: 0.0, t1: TAU };
        let (lo, hi) = e.bounds();
        assert!(close(lo, P2::new(-2.0, -1.0)) && close(hi, P2::new(2.0, 1.0)), "{lo:?} {hi:?}");
    }
}
