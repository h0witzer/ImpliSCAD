//! Points, boxes and affine maps in double precision.

use std::ops::{Add, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V2 {
    pub x: f64,
    pub y: f64,
}

impl V3 {
    pub const ZERO: V3 = V3 { x: 0.0, y: 0.0, z: 0.0 };

    pub const fn new(x: f64, y: f64, z: f64) -> V3 {
        V3 { x, y, z }
    }

    pub fn dot(self, o: V3) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    pub fn cross(self, o: V3) -> V3 {
        V3::new(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }

    pub fn len(self) -> f64 {
        self.dot(self).sqrt()
    }

    pub fn unit(self) -> V3 {
        let l = self.len();
        if l > 0.0 {
            self * (1.0 / l)
        } else {
            self
        }
    }

    pub fn min(self, o: V3) -> V3 {
        V3::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }

    pub fn max(self, o: V3) -> V3 {
        V3::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }

    pub fn abs(self) -> V3 {
        V3::new(self.x.abs(), self.y.abs(), self.z.abs())
    }

    pub fn max_comp(self) -> f64 {
        self.x.max(self.y).max(self.z)
    }

    pub fn get(self, i: usize) -> f64 {
        [self.x, self.y, self.z][i]
    }

    pub fn with(self, i: usize, v: f64) -> V3 {
        let mut a = [self.x, self.y, self.z];
        a[i] = v;
        V3::new(a[0], a[1], a[2])
    }
}

impl V2 {
    pub const fn new(x: f64, y: f64) -> V2 {
        V2 { x, y }
    }

    pub fn dot(self, o: V2) -> f64 {
        self.x * o.x + self.y * o.y
    }

    pub fn len(self) -> f64 {
        self.x.hypot(self.y)
    }

    pub fn max(self, o: V2) -> V2 {
        V2::new(self.x.max(o.x), self.y.max(o.y))
    }

    pub fn min(self, o: V2) -> V2 {
        V2::new(self.x.min(o.x), self.y.min(o.y))
    }
}

macro_rules! ops {
    ($t:ident, $($f:ident),+) => {
        impl Add for $t {
            type Output = $t;
            fn add(self, o: $t) -> $t { $t { $($f: self.$f + o.$f),+ } }
        }
        impl Sub for $t {
            type Output = $t;
            fn sub(self, o: $t) -> $t { $t { $($f: self.$f - o.$f),+ } }
        }
        impl Mul<f64> for $t {
            type Output = $t;
            fn mul(self, s: f64) -> $t { $t { $($f: self.$f * s),+ } }
        }
        impl Neg for $t {
            type Output = $t;
            fn neg(self) -> $t { $t { $($f: -self.$f),+ } }
        }
    };
}
ops!(V3, x, y, z);
ops!(V2, x, y);

/// An axis-aligned box; `EMPTY` has min above max.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: V3,
    pub max: V3,
}

impl Aabb {
    pub const EMPTY: Aabb = Aabb { min: V3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY), max: V3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY) };

    pub fn new(min: V3, max: V3) -> Aabb {
        Aabb { min, max }
    }

    pub fn is_empty(self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y || self.min.z > self.max.z
    }

    pub fn union(self, o: Aabb) -> Aabb {
        Aabb::new(self.min.min(o.min), self.max.max(o.max))
    }

    pub fn intersect(self, o: Aabb) -> Aabb {
        Aabb::new(self.min.max(o.min), self.max.min(o.max))
    }

    pub fn add_point(self, p: V3) -> Aabb {
        Aabb::new(self.min.min(p), self.max.max(p))
    }

    pub fn grow(self, r: f64) -> Aabb {
        let d = V3::new(r, r, r);
        Aabb::new(self.min - d, self.max + d)
    }

    pub fn center(self) -> V3 {
        (self.min + self.max) * 0.5
    }

    pub fn size(self) -> V3 {
        self.max - self.min
    }

    pub fn corners(self) -> [V3; 8] {
        let (a, b) = (self.min, self.max);
        [
            V3::new(a.x, a.y, a.z),
            V3::new(b.x, a.y, a.z),
            V3::new(a.x, b.y, a.z),
            V3::new(b.x, b.y, a.z),
            V3::new(a.x, a.y, b.z),
            V3::new(b.x, a.y, b.z),
            V3::new(a.x, b.y, b.z),
            V3::new(b.x, b.y, b.z),
        ]
    }

    /// Whether p is in the closed box, by exact comparisons. (`sd(p) <= 0` says the same
    /// in exact arithmetic, but its rounding can read a point on the box's face a hair
    /// outside.)
    pub fn holds(self, p: V3) -> bool {
        self.min.x <= p.x && p.x <= self.max.x && self.min.y <= p.y && p.y <= self.max.y && self.min.z <= p.z && p.z <= self.max.z
    }

    /// The box's exact signed distance: negative inside, 1-Lipschitz.
    pub fn sd(self, p: V3) -> f64 {
        let c = self.center();
        let h = self.size() * 0.5;
        let q = (p - c).abs() - h;
        q.max(V3::ZERO).len() + q.max_comp().min(0.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb2 {
    pub min: V2,
    pub max: V2,
}

impl Aabb2 {
    pub const EMPTY: Aabb2 = Aabb2 { min: V2::new(f64::INFINITY, f64::INFINITY), max: V2::new(f64::NEG_INFINITY, f64::NEG_INFINITY) };

    pub fn is_empty(self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y
    }

    pub fn union(self, o: Aabb2) -> Aabb2 {
        Aabb2 { min: self.min.min(o.min), max: self.max.max(o.max) }
    }

    pub fn intersect(self, o: Aabb2) -> Aabb2 {
        Aabb2 { min: self.min.max(o.min), max: self.max.min(o.max) }
    }

    pub fn add_point(self, p: V2) -> Aabb2 {
        Aabb2 { min: self.min.min(p), max: self.max.max(p) }
    }

    pub fn sd(self, p: V2) -> f64 {
        let c = (self.min + self.max) * 0.5;
        let h = (self.max - self.min) * 0.5;
        let q = V2::new((p.x - c.x).abs() - h.x, (p.y - c.y).abs() - h.y);
        q.max(V2::new(0.0, 0.0)).len() + q.x.max(q.y).min(0.0)
    }
}

/// y = m x + t.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine {
    pub m: [[f64; 3]; 3],
    pub t: V3,
}

impl Affine {
    pub const IDENTITY: Affine = Affine { m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], t: V3::ZERO };

    pub fn apply(&self, p: V3) -> V3 {
        let m = &self.m;
        V3::new(
            m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + self.t.x,
            m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + self.t.y,
            m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + self.t.z,
        )
    }

    pub fn det(&self) -> f64 {
        let m = &self.m;
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    /// The inverse, or None for a singular map.
    pub fn inverse(&self) -> Option<Affine> {
        let d = self.det();
        if d == 0.0 || !d.is_finite() {
            return None;
        }
        let m = &self.m;
        let c = |r0: usize, c0: usize, r1: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
        let inv = [
            [c(1, 1, 2, 2) / d, -c(0, 1, 2, 2) / d, c(0, 1, 1, 2) / d],
            [-c(1, 0, 2, 2) / d, c(0, 0, 2, 2) / d, -c(0, 0, 1, 2) / d],
            [c(1, 0, 2, 1) / d, -c(0, 0, 2, 1) / d, c(0, 0, 1, 1) / d],
        ];
        let lin = Affine { m: inv, t: V3::ZERO };
        let t = -lin.apply(self.t);
        Some(Affine { m: inv, t })
    }

    pub fn then(&self, o: &Affine) -> Affine {
        // o after self: o.m (self.m x + self.t) + o.t
        let mut m = [[0.0; 3]; 3];
        for (r, row) in m.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                *v = (0..3).map(|k| o.m[r][k] * self.m[k][c]).sum();
            }
        }
        let lin = Affine { m: o.m, t: V3::ZERO };
        Affine { m, t: lin.apply(self.t) + o.t }
    }

    /// The largest singular value of the linear part: the map's Lipschitz constant.
    pub fn norm(&self) -> f64 {
        let m = &self.m;
        let mut s = [[0.0; 3]; 3];
        for (i, row) in s.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = (0..3).map(|k| m[k][i] * m[k][j]).sum();
            }
        }
        largest_eigenvalue_sym3(s).max(0.0).sqrt()
    }

    /// Whether the linear part is a rotation or reflection times one scale, so that a
    /// distance read through it and divided by `norm` stays a distance. A label for
    /// reports only: no value depends on it.
    pub fn is_similarity(&self) -> bool {
        let m = &self.m;
        let mut s = [[0.0; 3]; 3];
        for (i, row) in s.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = (0..3).map(|k| m[k][i] * m[k][j]).sum();
            }
        }
        let k = (s[0][0] + s[1][1] + s[2][2]) / 3.0;
        let off = (0..3).flat_map(|i| (0..3).map(move |j| (i, j))).map(|(i, j)| (s[i][j] - if i == j { k } else { 0.0 }).abs()).fold(0.0, f64::max);
        off <= 1e-12 * k
    }

    pub fn bounds(&self, b: Aabb) -> Aabb {
        if b.is_empty() {
            return b;
        }
        b.corners().iter().fold(Aabb::EMPTY, |acc, &c| acc.add_point(self.apply(c)))
    }
}

/// The largest eigenvalue of a symmetric 3 x 3 matrix, in closed form (Smith 1961).
fn largest_eigenvalue_sym3(a: [[f64; 3]; 3]) -> f64 {
    let p1 = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    if p1 == 0.0 {
        return a[0][0].max(a[1][1]).max(a[2][2]);
    }
    let q = (a[0][0] + a[1][1] + a[2][2]) / 3.0;
    let p2 = (a[0][0] - q).powi(2) + (a[1][1] - q).powi(2) + (a[2][2] - q).powi(2) + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();
    let b = |i: usize, j: usize| (a[i][j] - if i == j { q } else { 0.0 }) / p;
    let det = b(0, 0) * (b(1, 1) * b(2, 2) - b(1, 2) * b(2, 1)) - b(0, 1) * (b(1, 0) * b(2, 2) - b(1, 2) * b(2, 0)) + b(0, 2) * (b(1, 0) * b(2, 1) - b(1, 1) * b(2, 0));
    let r = (det / 2.0).clamp(-1.0, 1.0);
    let phi = r.acos() / 3.0;
    // The upper bound of the three is q + 2p cos(phi); also never below the largest
    // diagonal entry, which rounding can otherwise undercut.
    (q + 2.0 * p * phi.cos()).max(a[0][0].max(a[1][1]).max(a[2][2]))
}

/// y = m x + t in the plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine2 {
    pub m: [[f64; 2]; 2],
    pub t: V2,
}

impl Affine2 {
    pub fn apply(&self, p: V2) -> V2 {
        V2::new(self.m[0][0] * p.x + self.m[0][1] * p.y + self.t.x, self.m[1][0] * p.x + self.m[1][1] * p.y + self.t.y)
    }

    pub fn det(&self) -> f64 {
        self.m[0][0] * self.m[1][1] - self.m[0][1] * self.m[1][0]
    }

    pub fn inverse(&self) -> Option<Affine2> {
        let d = self.det();
        if d == 0.0 || !d.is_finite() {
            return None;
        }
        let m = [[self.m[1][1] / d, -self.m[0][1] / d], [-self.m[1][0] / d, self.m[0][0] / d]];
        let lin = Affine2 { m, t: V2::new(0.0, 0.0) };
        let t = -lin.apply(self.t);
        Some(Affine2 { m, t })
    }

    /// The largest singular value of the linear part.
    pub fn norm(&self) -> f64 {
        let [[a, b], [c, d]] = self.m;
        let s = a * a + b * b + c * c + d * d;
        let det = a * d - b * c;
        let disc = (s * s - 4.0 * det * det).max(0.0).sqrt();
        ((s + disc) / 2.0).sqrt()
    }

    pub fn is_similarity(&self) -> bool {
        let [[a, b], [c, d]] = self.m;
        let (s00, s11, s01) = (a * a + c * c, b * b + d * d, a * b + c * d);
        let k = (s00 + s11) / 2.0;
        (s00 - k).abs().max((s11 - k).abs()).max(s01.abs()) <= 1e-12 * k
    }

    pub fn bounds(&self, b: Aabb2) -> Aabb2 {
        if b.is_empty() {
            return b;
        }
        [V2::new(b.min.x, b.min.y), V2::new(b.max.x, b.min.y), V2::new(b.min.x, b.max.y), V2::new(b.max.x, b.max.y)]
            .iter()
            .fold(Aabb2::EMPTY, |acc, &c| acc.add_point(self.apply(c)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norms() {
        let r = Affine { m: [[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]], t: V3::new(1.0, 2.0, 3.0) };
        assert!((r.norm() - 1.0).abs() < 1e-14);
        assert!(r.is_similarity());
        let s = Affine { m: [[2.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]], t: V3::ZERO };
        assert!((s.norm() - 2.0).abs() < 1e-14);
        assert!(!s.is_similarity());
        let sh = Affine { m: [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], t: V3::ZERO };
        assert!((sh.norm() - (1.5 + 1.25f64.sqrt()).sqrt()).abs() < 1e-14);
        let i = r.inverse().unwrap();
        let p = V3::new(0.3, -2.0, 7.0);
        assert!((r.then(&i).apply(p) - p).len() < 1e-14);
        let a2 = Affine2 { m: [[1.0, 1.0], [0.0, 1.0]], t: V2::new(0.0, 0.0) };
        assert!((a2.norm() - (1.5 + 1.25f64.sqrt()).sqrt()).abs() < 1e-14);
    }
}
