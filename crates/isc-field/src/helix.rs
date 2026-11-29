//! Helical fields, ImpliSCAD's own (OpenSCAD has neither): `Spring`, a round wire whose
//! center runs along a helix (exact), and `HelixSweep`, a 2D profile carried along a helix
//! by a screw motion (a bound). Neither is ported from anywhere.
//!
//! # The frame
//!
//! Both are evaluated in a normalized frame: right-handed, the sweep starting at angle 0.
//! A sweep from angle `start` (degrees) turning counterclockwise as it rises (right-handed)
//! puts its points at angle `start + t`; turning clockwise (left-handed), at `start - t`.
//! Mirroring y (left-handed only) and then turning by -start (right) or +start (left) takes
//! either to angle t, rising by b t, b = pitch / 2 pi per radian. That map (`frame`) is
//! orthogonal, so distances read in the frame are distances in the world. In the frame the
//! sweep runs over t in [0, Theta], Theta = 2 pi turns, kept as N whole turns plus a
//! remainder `rem` in [0, 2 pi), so that whether t = phi + 2 pi k lies in [0, Theta] is
//! decided by integers (k in 0..=N, and k = N only where phi <= rem), exactly at any count of
//! turns, on the GPU too.
//!
//! # The spring: exact
//!
//! The wire's center is the helix segment C(t) = (r cos t, r sin t, b t), t in [0, Theta],
//! and the field is dist(p, C) - w. For a point p = (rho, phi, z) in cylinder coordinates,
//! write t = phi + 2 pi k + u. The squared distance is
//!
//!   f = rho^2 + r^2 - 2 rho r cos u + (z_k - b u)^2,   z_k = z - b phi - k P,  P = 2 pi b,
//!
//! and f'/2 = G(u) = rho r sin u + b^2 u - b z_k, G' = rho r cos u + b^2.
//!
//! **Where the minima are.** G' > 0 on |u| < alpha, alpha = acos(-b^2 / (rho r)) (alpha = pi
//! where rho r <= b^2, when G is increasing everywhere), and G' < 0 on alpha < |u| <= pi.
//! A local minimum of f inside the domain is a root of G where G rises through zero, so it
//! lies in the increasing piece |u| <= alpha of some copy k, and there is at most one per
//! copy (G is monotone on the piece). Clipped to the domain, the piece holds that root
//! exactly when G <= 0 at its lower end and >= 0 at its upper end; it is found by Newton's
//! method kept inside that bracket, to the last bit (`root`). Every other minimum of f on
//! [0, Theta] is an endpoint, and both endpoints are candidates. (Where G > 0 at the lower
//! end of a piece that the domain does not clip, G was already positive on the decreasing
//! piece before it, so that end is no minimum; likewise at the upper end.)
//!
//! **Which copies.** Let t_n be the lattice point phi + 2 pi k nearest z / b in the domain.
//! There f = (rho - r)^2 + (z - b t_n)^2. Everywhere f >= (rho - r)^2 + (z - b t)^2, so the
//! global minimum t* has |z - b t*| <= |z - b t_n|: |t* - z/b| <= |t_n - z/b|. If z / b lies
//! in [0, Theta] that is at most 2 pi (the lattice covers the domain with gaps of 2 pi, and
//! its first point lies within 2 pi of 0, its last within 2 pi of Theta), so
//! |t* - t_n| <= 4 pi. If z / b > Theta, t_n is the last lattice point (within 2 pi of Theta)
//! and t* lies in [t_n, Theta]; likewise below. Without a lattice point in the domain (less
//! than a turn, phi outside it) the domain lies in [0, 2 pi) and copies -1..1 hold it. In
//! every case t* lies within pi of a copy center phi + 2 pi k with |k - k_n| <= 2, so five
//! copies (k_n - 2 ..= k_n + 2) and the two endpoints are a fixed, complete candidate set:
//! the cost is bounded for any count of turns (a 50-turn spring reads as fast as one), and
//! the GPU runs the same set. Near and on the axis rho r <= b^2 and G is monotone: one root.
//! At rho = 0 the angle phi is taken as 0; every copy then sees the same rho = 0 distance.
//! Distances are read from the difference vector (rho - r cos u, -r sin u, z_k - b u), never
//! from f, so a point on the wire's center reads 0 without cancellation.
//!
//! So the distance to C is exact (to rounding), and outside the wire dist(p, C) - w is the
//! exact signed distance for any set C. Inside, the true distance to the wire's surface is at
//! least w - dist(p, C) (dist(., C) is 1-Lipschitz and reads w on the surface), so the field
//! is always a bound with exact sign, 1-Lipschitz. It is exact inside too exactly when w is
//! at most the reach of C: then every point within w has one nearest point c on C, and the
//! point c + w (p - c) / |p - c| still has c nearest (Federer 1959, 4.8), so it is on the
//! surface at distance w - |p - c|. Ends are round: a point beyond an end has that endpoint
//! nearest, as a capsule's does.
//!
//! **The reach** (`tube_exact`, a label only: `Solid::exact`). By Federer's formula (4.18),
//! reach(C) = inf over x != y in C of |y - x|^2 / (2 dist(y - x, Tan(C, x))). A screw motion
//! carries the helix into itself, so for interior x the quotient depends only on the
//! parameter gap D: with v = C(t + D) - C(t),
//!
//!   |v|^2 = 2 r^2 (1 - cos D) + b^2 D^2,   |v_perp|^2 = |v|^2 - (r^2 sin D + b^2 D)^2 / (r^2 + b^2),
//!
//! g(D) = |v|^2 / (2 |v_perp|). At an endpoint the tangent cone is a half line, which can only
//! raise the quotient, and gaps up to Theta all occur with an interior x, so
//! reach = inf over 0 < D <= Theta of g. g >= |v| / 2 >= b D / 2, so gaps past 2 w / b cannot
//! go below w. For small gaps, with s the arc length and kappa = r / (r^2 + b^2) the
//! curvature, the tangent turns by at most kappa s, so |v_perp| <= kappa s^2 / 2 and
//! |v| >= sin(kappa s) / kappa (kappa s <= pi): g >= R sinc^2(kappa s), R = 1 / kappa. The
//! rest of the range is covered by intervals on which interval bounds of |v|^2 and
//! |v_perp|^2 (Taylor bounds of sin and cos about each midpoint) bound g below; an interval
//! whose bound falls short is split, and a point where g itself is below w disproves the
//! claim. Undecided after a fixed budget, the spring is labelled a bound.
//!
//! # The helical sweep: a bound
//!
//! The profile S (a 2D shape with field d: 1-Lipschitz, never larger than the distance,
//! exact in sign) lies in the (rho, zeta) half plane at rho >= rho_min > 0. The solid is
//! H = { (rho, theta, zeta + b theta) : (rho, zeta) in S, theta in [0, Theta] }. Its ends are
//! the profile's flat faces S_0 and S_Theta in the half planes at angles 0 and Theta.
//!
//! **A field with H's sign.** At p = (rho, phi, z) the copies of S in p's half plane are the
//! profile lifted to theta_k = phi + 2 pi k for each k with theta_k in [0, Theta], at
//! zeta_k = z - b theta_k. Let c_0 and c_Theta be the exact distances to the end faces (the
//! profile's field read in the end's plane and extruded across it, as `Sector::cap`), and
//!
//!   D = min over those copies of d'(rho, zeta_k),   d' = max(d, band),
//!   Phi = min(max(D, -c_0, -c_Theta), c_0, c_Theta),
//!
//! with band(zeta) = max(zeta_lo - zeta, zeta - zeta_hi) the slab of the profile's heights:
//! max(d, band) is again a field of S (S lies in the slab), equal to d where d is exact. Phi
//! is negative exactly in H's interior (a copy holds p and p is on neither end face) and
//! positive exactly outside H. It is continuous: a copy enters or leaves the set only as p
//! crosses an end's half plane, where that copy reads max(d, ...) = c_0 (or c_Theta), and
//! |Phi| <= min(c_0, c_Theta) everywhere, so nothing jumps. Off the axis each copy's gradient
//! is d_rho e_rho + d_zeta (e_z - (b / rho) e_phi), of length at most
//! L(rho) = sqrt(1 + b^2 / rho^2) (|grad d| <= 1); the caps are 1-Lipschitz. So
//! |grad Phi| <= L(rho) almost everywhere.
//!
//! **Making it 1-Lipschitz.** With sigma(rho) = 1 / L(rho) = rho / sqrt(rho^2 + b^2),
//! |sigma grad Phi| <= 1, but sigma Phi also has the term sigma' Phi e_rho,
//! sigma' = b^2 / (rho^2 + b^2)^(3/2). It is kept small by a clamp:
//!
//!   g = clamp(sigma Phi, -beta(rho), beta(rho)) / (1 + eps),
//!
//! where beta is the largest (1 + eps)-Lipschitz function below eps sigma / sigma' =
//! eps rho (rho^2 + b^2) / b^2 (that cubic up to rho_t = b / sqrt(3 eps), where its slope
//! reaches 1 + eps, then its tangent line). Where the clamp is idle, |Phi| <= beta / sigma, so
//! |sigma' Phi| <= eps and |grad| <= 1 + eps; where it acts, |grad| = |beta'| <= 1 + eps. g is
//! continuous (at the axis sigma Phi -> 0 and beta -> 0), so it is 1-Lipschitz. Its sign is
//! Phi's, since beta > 0 off the axis. Finally
//!
//!   f = max(g, rho_min - rho):
//!
//! H lies in rho >= rho_min, so rho_min - rho is a sound 1-Lipschitz bound outside H and is
//! negative inside it. f keeps H's sign, reads exactly zero exactly on H's boundary (on the
//! axis it reads rho_min > 0), and is 1-Lipschitz. A 1-Lipschitz function with H's sign and
//! zero set is never larger in magnitude than the distance to H's boundary along a segment
//! it is defined on, so f is a bound.
//!
//! **Far away.** f is read at P(p), the nearest point of a cylinder C holding H (the profile's
//! radii and heights swept, grown by half the profile's size m:
//! C = { rho <= rho_max + m, zeta_lo - m <= z <= zeta_hi + b Theta + m }), and combined with
//! C's exact distance as `Twist` does: F = extrude(f(P p), B_C(p)). The proof is Twist's
//! (sweep.rs): C is convex, P is 1-Lipschitz and constant along the normal rays outside C,
//! and inside H, B_C >= -dist(p, boundary of H). This keeps the copies read near the profile
//! (a few) and makes the field exact in distance to C far away. Outside C the combination
//! loses the angle between p - P(p) and P(p)'s way to the solid (down to 1 / sqrt 2, as
//! Twist's); the margin m keeps points near the surface inside C, where F is f.
//!
//! **Tightness.** Near the surface at radius rho, F ~ d / (L(rho) (1 + eps)), and the true
//! distance is d / sqrt(1 + n_zeta^2 b^2 / rho^2) for a surface whose meridian normal is
//! (n_rho, n_zeta): flanks (n_zeta near 1) read their true distance up to 1 + eps, crests
//! (n_zeta = 0) lose the factor L(rho). eps is chosen per sweep so that beta at rho_min is at
//! least half the profile's size or pitch (so the clamp is idle near the material), at most
//! 1/4: eps changes no sign and no zero, only how tight the bound is (and so does m). It is
//! never exact: `Solid::exact` reports false.
//!
//! **A circle profile is not a spring.** A circle of radius w about (r, 0) in the meridian
//! plane, swept, is not the wire `Spring` makes: the helix crosses the meridian plane
//! obliquely (at the angle atan(b / r) from its normal), so the spring's own meridian
//! section is an oval of height about 2 w sqrt(1 + b^2 / r^2), and the swept circle is the
//! thinner solid. The two agree only at b = 0. So the sweep is not routed to the spring's
//! exact distance; the spring is its own node.

use std::f64::consts::{PI, TAU};

use crate::geom::{Aabb, Affine, Affine2, V2, V3};
use crate::solid::{extrude, frustum_centered, Shape2, Solid};
use crate::sweep::cis_degrees;

/// The world-to-frame map (module notes): mirror y for a left-handed sweep, then turn so the
/// sweep starts at angle 0.
fn frame_of(start: f64, left: bool) -> Affine {
    let s = if left { -1.0 } else { 1.0 };
    let a = cis_degrees(if left { start } else { -start });
    Affine { m: [[a.x, -a.y * s, 0.0], [a.y, a.x * s, 0.0], [0.0, 0.0, 1.0]], t: V3::ZERO }
}

/// Turns as N whole turns and a remainder in radians, [0, 2 pi).
fn split_turns(turns: f64) -> (f64, f64) {
    let n = turns.floor();
    (n, (turns - n) * TAU)
}

/// p's angle about z in [0, 2 pi) (0 on the axis).
fn angle(x: f64, y: f64) -> f64 {
    let a = y.atan2(x);
    let a = if a < 0.0 { a + TAU } else { a };
    if a >= TAU {
        0.0
    } else {
        a
    }
}

/// The root of g, increasing on [lo, hi] with g(lo) <= 0 <= g(hi), by Newton's method kept
/// in the bracket (a bisection where a step leaves it), to the last bit.
fn root(g: impl Fn(f64) -> f64, dg: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    if g(lo) == 0.0 {
        return lo;
    }
    if g(hi) == 0.0 {
        return hi;
    }
    let mut u = 0.5 * (lo + hi);
    for _ in 0..200 {
        let v = g(u);
        if v == 0.0 {
            return u;
        }
        if v < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        let d = dg(u);
        let mut next = if d > 0.0 { u - v / d } else { f64::NAN };
        if !(next > lo && next < hi) {
            next = 0.5 * (lo + hi);
        }
        if next == u || next <= lo || next >= hi {
            break;
        }
        u = next;
    }
    u
}

// ---- the spring -------------------------------------------------------------------------

/// A round wire of radius `wire` whose center runs along a helix of radius `r` (module
/// notes): exact outside, and inside where the wire is no thicker than the helix's reach.
#[derive(Clone, Debug, PartialEq)]
pub struct Spring {
    pub r: f64,
    pub wire: f64,
    /// The rise per turn, as written: negative for a left-handed spring.
    pub pitch: f64,
    pub turns: f64,
    /// Degrees: the angle of the helix's first point.
    pub start: f64,
    pub frame: Affine,
    /// The rise per radian, >= 0, and per turn.
    pub b: f64,
    pub p: f64,
    /// Theta as whole turns and a remainder in radians (a pitch of 0 closes at one turn).
    pub whole: f64,
    pub rem: f64,
    /// The last point's direction and height in the frame.
    pub end: V2,
    pub lift: f64,
    /// Whether the field is the exact signed distance inside too (`tube_exact`).
    pub exact: bool,
}

impl Spring {
    /// The spring starting at angle `start` (degrees), on the helix's height 0, rising
    /// |pitch| per turn for `turns` turns (left-handed where pitch < 0).
    pub fn new(r: f64, wire: f64, pitch: f64, turns: f64, start: f64) -> Result<Spring, String> {
        for (name, x) in [("r", r), ("wire_r", wire), ("pitch", pitch), ("turns", turns), ("start", start)] {
            if !x.is_finite() {
                return Err(format!("{name} = {x} is not finite"));
            }
        }
        if r <= 0.0 || wire <= 0.0 || turns < 0.0 {
            return Err(format!("r = {r} and wire_r = {wire} must be above 0, turns = {turns} at least 0"));
        }
        let p = pitch.abs();
        let b = p / TAU;
        // A flat spring repeats itself after one turn.
        let (whole, rem) = split_turns(if p == 0.0 { turns.min(1.0) } else { turns });
        let (s, c) = rem.sin_cos();
        let lift = b * rem + whole * p;
        let exact = tube_exact(r, b, whole * TAU + rem, wire);
        Ok(Spring { r, wire, pitch, turns, start, frame: frame_of(start, pitch < 0.0), b, p, whole, rem, end: V2::new(c, s), lift, exact })
    }

    /// Visits the difference p - c (in the frame) for each candidate nearest point c of the
    /// helix segment to q (module notes): both ends, and the one local minimum each of five
    /// copies can hold.
    pub fn candidates(&self, q: V3, visit: &mut dyn FnMut(V3)) {
        let (r, b, pp) = (self.r, self.b, self.p);
        visit(q - V3::new(r, 0.0, 0.0));
        visit(q - V3::new(r * self.end.x, r * self.end.y, self.lift));
        if self.whole == 0.0 && self.rem == 0.0 {
            return;
        }
        let rho = q.x.hypot(q.y);
        let phi = angle(q.x, q.y);
        let (cp, sp) = if rho > 0.0 { (q.x / rho, q.y / rho) } else { (1.0, 0.0) };
        let n = self.whole as i64;
        let kmax = if phi <= self.rem { n } else { n - 1 };
        let z0 = q.z - b * phi;
        let kn = if b > 0.0 && kmax >= 0 { ((z0 / pp).round().clamp(-1.0, n as f64 + 1.0) as i64).clamp(0, kmax) } else { 0 };
        let (rr, bb) = (rho * r, b * b);
        let alpha = if rr <= bb { PI } else { (-bb / rr).acos() };
        for k in kn - 2..=kn + 2 {
            let (lo_end, hi_end) = (-phi - TAU * k as f64, (n - k) as f64 * TAU + self.rem - phi);
            let (lo, hi) = ((-alpha).max(lo_end), alpha.min(hi_end));
            if lo > hi {
                continue;
            }
            let zk = z0 - k as f64 * pp;
            let g = |u: f64| rr * u.sin() + bb * u - b * zk;
            if !(g(lo) <= 0.0 && g(hi) >= 0.0) {
                continue;
            }
            let u = root(g, |u| rr * u.cos() + bb, lo, hi);
            if u == lo_end || u == hi_end {
                // An end, visited already.
                continue;
            }
            let (su, cu) = u.sin_cos();
            let (dx, dy, dz) = (rho - r * cu, -r * su, zk - b * u);
            visit(V3::new(dx * cp - dy * sp, dx * sp + dy * cp, dz));
        }
    }

    /// The distance from q (in the frame) to the wire's center.
    pub fn center_dist(&self, q: V3) -> f64 {
        let mut d = f64::INFINITY;
        self.candidates(q, &mut |v| d = d.min(v.len()));
        d
    }

    /// The field at q in the frame.
    pub fn sd_local(&self, q: V3) -> f64 {
        self.center_dist(q) - self.wire
    }

    pub fn sd(&self, p: V3) -> f64 {
        self.sd_local(self.frame.apply(p))
    }

    /// How far the spring reaches along d (in the frame): the helix's farthest point plus
    /// the wire. A r |d_xy| cos(t - psi) + b d_z t is largest at an end or at
    /// t = psi + asin(b d_z / A) + 2 pi n; it grows by 2 pi b d_z a turn, so only the first
    /// two and last two such t can win. Exact.
    pub fn support_local(&self, d: V3) -> f64 {
        let theta = self.whole * TAU + self.rem;
        let a = self.r * d.x.hypot(d.y);
        let psi = angle(d.x, d.y);
        let at = |t: f64| a * (t - psi).cos() + self.b * d.z * t;
        let mut best = at(0.0).max(self.r * (self.end.x * d.x + self.end.y * d.y) + self.lift * d.z);
        let s = self.b * d.z;
        if a > 0.0 && s.abs() <= a {
            let u = (s / a).asin();
            let n0 = ((-psi - u) / TAU).ceil() as i64;
            let n1 = ((theta - psi - u) / TAU).floor() as i64;
            for n in [n0, n0 + 1, n1 - 1, n1] {
                if n >= n0 && n <= n1 {
                    let t = psi + u + TAU * n as f64;
                    if (0.0..=theta).contains(&t) {
                        best = best.max(at(t));
                    }
                }
            }
        }
        best + self.wire * d.len()
    }

    /// The frame's box holding the spring.
    pub fn local_bounds(&self) -> Aabb {
        let e = self.r + self.wire;
        Aabb::new(V3::new(-e, -e, -self.wire), V3::new(e, e, self.lift + self.wire))
    }
}

/// g(D) at a point (module notes on the reach).
fn reach_quotient(r2: f64, b2: f64, d: f64) -> f64 {
    let vv = 2.0 * r2 * (1.0 - d.cos()) + b2 * d * d;
    let a = r2 * d.sin() + b2 * d;
    let perp = vv - a * a / (r2 + b2);
    if perp <= 0.0 {
        f64::INFINITY
    } else {
        vv / (2.0 * perp.sqrt())
    }
}

/// Whether w is certainly at most the reach of the helix segment of radius r, rise b per
/// radian and parameter length theta (module notes): the label `Spring::exact` reports.
pub fn tube_exact(r: f64, b: f64, theta: f64, w: f64) -> bool {
    if theta <= 0.0 {
        // One point: the wire is a ball.
        return true;
    }
    let (r2, b2) = (r * r, b * b);
    let big_r = (r2 + b2) / r;
    if w >= big_r || w.is_nan() {
        return false;
    }
    if b == 0.0 {
        // A circular arc: every pair's quotient is r (= R), its reach.
        return true;
    }
    let speed = (r2 + b2).sqrt();
    // The largest x = kappa s <= pi with R sinc^2(x) >= w, by bisection (sinc falls on
    // [0, pi]); below the gap D0 = x / kappa / speed, g >= w.
    let need = w / big_r;
    let (mut lo, mut hi) = (0.0f64, PI);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let s = mid.sin() / mid;
        if s * s >= need {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let d0 = lo * big_r / speed;
    let dmax = if b > 0.0 { theta.min(2.0 * w / b) } else { theta };
    if d0 >= dmax {
        return true;
    }
    let mut stack = vec![(d0, dmax, 0u32)];
    let mut budget = 200_000;
    while let Some((l, h, depth)) = stack.pop() {
        budget -= 1;
        if budget == 0 || depth > 60 {
            return false;
        }
        let m = 0.5 * (l + h);
        let hw = 0.5 * (h - l);
        let (sm, cm) = m.sin_cos();
        let ec = sm.abs() * hw + 0.5 * hw * hw;
        let es = cm.abs() * hw + 0.5 * hw * hw;
        let vv_lo = 2.0 * r2 * (1.0 - (cm + ec)) + b2 * l * l;
        let vv_hi = 2.0 * r2 * (1.0 - (cm - ec)) + b2 * h * h;
        let (a_lo, a_hi) = (r2 * (sm - es) + b2 * l, r2 * (sm + es) + b2 * h);
        let a2_lo = if a_lo <= 0.0 && a_hi >= 0.0 { 0.0 } else { a_lo.abs().min(a_hi.abs()).powi(2) };
        let perp_hi = vv_hi - a2_lo / (r2 + b2);
        let g_lo = if perp_hi <= 0.0 { f64::INFINITY } else { vv_lo.max(0.0) / (2.0 * perp_hi.sqrt()) * (1.0 - 1e-9) };
        if g_lo >= w {
            continue;
        }
        if reach_quotient(r2, b2, m) < w * (1.0 - 1e-12) {
            return false;
        }
        stack.push((l, m, depth + 1));
        stack.push((m, h, depth + 1));
    }
    true
}

// ---- the helical sweep --------------------------------------------------------------------

/// The numbers a helical sweep's field reads (module notes), shared by the CPU reference,
/// the tape and the GPU kernels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HelixMap {
    /// The rise per turn (> 0) and per radian.
    pub p: f64,
    pub b: f64,
    /// Theta as whole turns and a remainder in radians.
    pub whole: f64,
    pub rem: f64,
    /// The far end's direction and lift.
    pub end: V2,
    pub lift: f64,
    /// The profile's least and greatest x, and its heights.
    pub rho_min: f64,
    pub rho_max: f64,
    pub zlo: f64,
    pub zhi: f64,
    /// How far the hull C reaches past the profile's extent.
    pub grow: f64,
    /// The clamp's eps (module notes).
    pub eps: f64,
}

impl HelixMap {
    /// beta(rho) (module notes).
    pub fn beta(&self, rho: f64) -> f64 {
        let (b2, eps) = (self.b * self.b, self.eps);
        let c = eps / b2;
        let rho_t = self.b / (3.0 * eps).sqrt();
        if rho <= rho_t {
            c * rho * (rho * rho + b2)
        } else {
            c * rho_t * (rho_t * rho_t + b2) + (1.0 + eps) * (rho - rho_t)
        }
    }

    /// The hull C: its radius, bottom and top.
    pub fn hull_r(&self) -> f64 {
        self.rho_max + self.grow
    }

    pub fn bottom(&self) -> f64 {
        self.zlo - self.grow
    }

    pub fn top(&self) -> f64 {
        self.zhi + self.lift + self.grow
    }

    /// The hull C's exact signed distance at q (in the frame).
    pub fn hull(&self, q: V3) -> f64 {
        let hh = 0.5 * (self.top() - self.bottom());
        frustum_centered(V3::new(q.x, q.y, q.z - (self.bottom() + hh)), hh, self.hull_r(), self.hull_r())
    }

    /// The nearest point of C to q.
    pub fn onto_hull(&self, q: V3) -> V3 {
        let (rq, rc) = (q.x.hypot(q.y), self.hull_r());
        let (x, y) = if rq > rc { (q.x * (rc / rq), q.y * (rc / rq)) } else { (q.x, q.y) };
        V3::new(x, y, q.z.clamp(self.bottom(), self.top()))
    }

    /// The copy k's height in p's half plane, zeta_k = z - b phi - k P.
    pub fn zeta(&self, z0: f64, k: i64) -> f64 {
        z0 - k as f64 * self.p
    }

    pub fn band(&self, zeta: f64) -> f64 {
        (self.zlo - zeta).max(zeta - self.zhi)
    }

    /// The point in each end's plane: (x along the end's direction, height less the end's
    /// lift, distance across).
    pub fn caps(&self, p: V3) -> [(V2, f64); 2] {
        let e = self.end;
        [(V2::new(p.x, p.z), p.y.abs()), (V2::new(p.x * e.x + p.y * e.y, p.z - self.lift), (e.x * p.y - e.y * p.x).abs())]
    }

    /// f at a point p of C (module notes), with `d` the profile's field.
    pub fn inner(&self, p: V3, d: &dyn Fn(V2) -> f64) -> f64 {
        let rho = p.x.hypot(p.y);
        let phi = angle(p.x, p.y);
        let [(a0, y0), (a1, y1)] = self.caps(p);
        let (c0, c1) = (extrude(d(a0), y0), extrude(d(a1), y1));
        let n = self.whole as i64;
        let kmax = if phi <= self.rem { n } else { n - 1 };
        let z0 = p.z - self.b * phi;
        let k0 = (((z0 - 0.5 * (self.zlo + self.zhi)) / self.p).round().clamp(-2.0, n as f64 + 2.0)) as i64;
        let mut best = c0.min(c1);
        let mut din = f64::INFINITY;
        // Copies outward from the one nearest the profile's middle height: the band only
        // grows each way, and a copy reads no less than its band (`d'`), so the first copy
        // whose band reaches the best value so far ends that way without changing the min.
        let mut k = k0.max(0);
        while k <= kmax {
            let z = self.zeta(z0, k);
            let bd = self.band(z);
            if bd >= best {
                if k > k0 {
                    break;
                }
            } else {
                let v = d(V2::new(rho, z)).max(bd);
                din = din.min(v);
                best = best.min(v);
            }
            k += 1;
        }
        let mut k = (k0 - 1).min(kmax);
        while k >= 0 {
            let z = self.zeta(z0, k);
            let bd = self.band(z);
            if bd >= best {
                break;
            }
            let v = d(V2::new(rho, z)).max(bd);
            din = din.min(v);
            best = best.min(v);
            k -= 1;
        }
        self.finish(rho, din, c0, c1)
    }

    /// f from D and the caps.
    pub fn finish(&self, rho: f64, din: f64, c0: f64, c1: f64) -> f64 {
        let phi = din.max(-c0).max(-c1).min(c0).min(c1);
        let sigma = rho / rho.hypot(self.b);
        let beta = self.beta(rho);
        let g = (sigma * phi).max(-beta).min(beta) / (1.0 + self.eps);
        g.max(self.rho_min - rho)
    }
}

/// A 2D profile in the (rho, z) half plane carried along a helix (module notes): a bound.
#[derive(Clone, Debug)]
pub struct HelixSweep {
    /// The profile as given, and the radius added to its x.
    pub shape: Shape2,
    pub radius: f64,
    /// The rise per turn (> 0), the first angle and the sweep (degrees, > 0), handedness.
    pub pitch: f64,
    pub start: f64,
    pub angle: f64,
    pub left: bool,
    /// The profile the field reads: `shape` moved out by `radius`.
    pub field: Shape2,
    pub frame: Affine,
    pub map: HelixMap,
}

impl HelixSweep {
    /// The profile `shape`, moved out by `radius`, swept from angle `start` through `angle`
    /// degrees while rising `pitch` per turn, counterclockwise (right-handed) or clockwise
    /// (`left`) as it rises. The profile at the first angle sits at its own heights.
    /// Refused: a pitch or angle not above 0, and a profile reaching the axis.
    pub fn new(shape: Shape2, radius: f64, pitch: f64, start: f64, angle: f64, left: bool) -> Result<HelixSweep, String> {
        for (name, x) in [("radius", radius), ("pitch", pitch), ("start", start), ("angle", angle)] {
            if !x.is_finite() {
                return Err(format!("{name} = {x} is not finite"));
            }
        }
        if pitch <= 0.0 || angle <= 0.0 {
            return Err(format!("pitch = {pitch} and angle = {angle} must be above 0 (a flat sweep is a revolve: `helix_sweep`)"));
        }
        let field = crate::lower::transform2(shape.clone(), Affine2 { m: [[1.0, 0.0], [0.0, 1.0]], t: V2::new(radius, 0.0) }).ok_or("the profile's map is singular")?;
        let s2 = |d: V2| crate::bounds::support2(&field, d).0;
        let (rho_min, rho_max, zlo, zhi) = (-s2(V2::new(-1.0, 0.0)), s2(V2::new(1.0, 0.0)), -s2(V2::new(0.0, -1.0)), s2(V2::new(0.0, 1.0)));
        if ![rho_min, rho_max, zlo, zhi].iter().all(|x| x.is_finite()) {
            return Err("the profile is empty or unbounded".into());
        }
        if rho_min <= 0.0 {
            return Err(format!("the profile reaches the axis (its least x, {rho_min}, is not above 0); a helical sweep's field there is not supported yet: keep the profile off the axis (overlap a core instead)"));
        }
        let b = pitch / TAU;
        let (whole, rem) = split_turns(angle / 360.0);
        let (s, c) = rem.sin_cos();
        // The hull C, grown by half the profile's size so that points near the surface read
        // f itself, and eps: beta(rho_min) at least half the profile's size or pitch (module
        // notes), at most 1/4. Neither changes a sign or a zero.
        let size = (rho_max - rho_min).max(zhi - zlo);
        let grow = 0.5 * size;
        let eps = (0.5 * size.max(pitch) * b * b / (rho_min * (rho_min * rho_min + b * b))).min(0.25);
        let map = HelixMap { p: pitch, b, whole, rem, end: V2::new(c, s), lift: b * rem + whole * pitch, rho_min, rho_max, zlo, zhi, grow, eps };
        Ok(HelixSweep { shape, radius, pitch, start, angle, left, field, frame: frame_of(start, left), map })
    }

    /// The field at q in the frame.
    pub fn sd_local(&self, q: V3) -> f64 {
        let m = &self.map;
        let f = m.inner(m.onto_hull(q), &|u| self.field.sd(u));
        extrude(f, m.hull(q))
    }

    pub fn sd(&self, p: V3) -> f64 {
        self.sd_local(self.frame.apply(p))
    }

    /// How far the sweep reaches along d (in the frame), and whether that is exact. For each
    /// angle theta the profile reaches h_S(k_theta, d_z) + b theta d_z with
    /// k_theta = d_xy . e(theta), which h_S grows with (S lies at rho > 0). k_theta is at most
    /// K = |d_xy| where d_xy's direction is swept, else the larger end's component (as
    /// `Sector::support`). Exact along the axis and across it (d_z = 0); an upper bound
    /// otherwise.
    pub fn support_local(&self, d: V3) -> (f64, bool) {
        let m = &self.map;
        let rise = m.lift;
        let dxy = d.x.hypot(d.y);
        if dxy == 0.0 {
            let (v, e) = crate::bounds::support2(&self.field, V2::new(0.0, d.z));
            return (v + (rise * d.z).max(0.0), e);
        }
        let k = if m.whole >= 1.0 || angle(d.x, d.y) <= m.rem { dxy } else { d.x.max(d.x * m.end.x + d.y * m.end.y) };
        let (v, e) = crate::bounds::support2(&self.field, V2::new(k, d.z));
        (v + (rise * d.z).max(0.0), e && d.z == 0.0)
    }

    /// The frame's box holding the sweep (C before it is grown).
    pub fn local_bounds(&self) -> Aabb {
        let m = &self.map;
        Aabb::new(V3::new(-m.rho_max, -m.rho_max, m.zlo), V3::new(m.rho_max, m.rho_max, m.zhi + m.lift))
    }
}

/// A box in the world from a frame's support.
pub(crate) fn world_bounds(frame: &Affine, support: impl Fn(V3) -> f64) -> Aabb {
    // The frame is orthogonal: the world's direction d is F d in the frame.
    let e = |d: V3| support(V3::new(frame.m[0][0] * d.x + frame.m[0][1] * d.y, frame.m[1][0] * d.x + frame.m[1][1] * d.y, d.z));
    Aabb::new(V3::new(-e(V3::new(-1.0, 0.0, 0.0)), -e(V3::new(0.0, -1.0, 0.0)), -e(V3::new(0.0, 0.0, -1.0))), V3::new(e(V3::new(1.0, 0.0, 0.0)), e(V3::new(0.0, 1.0, 0.0)), e(V3::new(0.0, 0.0, 1.0))))
}

/// The frame's direction for a world direction d (the frame is orthogonal and fixes z).
pub(crate) fn frame_dir(frame: &Affine, d: V3) -> V3 {
    V3::new(frame.m[0][0] * d.x + frame.m[0][1] * d.y, frame.m[1][0] * d.x + frame.m[1][1] * d.y, d.z)
}

/// A helical sweep as a solid: the profile `shape` moved out by `radius`, from angle `start`
/// through `angle` degrees, rising `pitch` (>= 0) per turn, clockwise as it rises where
/// `left`. A pitch of 0 is a revolve: a partial one (`Sector`) or, from a full turn, a full
/// one. A sweep of 0 degrees is empty.
pub fn helix_sweep(shape: Shape2, radius: f64, pitch: f64, start: f64, angle: f64, left: bool) -> Result<Solid, String> {
    if matches!(shape, Shape2::Empty) || angle == 0.0 {
        return Ok(Solid::Empty);
    }
    if pitch == 0.0 && angle.is_finite() && angle > 0.0 {
        let field = crate::lower::transform2(shape, Affine2 { m: [[1.0, 0.0], [0.0, 1.0]], t: V2::new(radius, 0.0) }).ok_or("the profile's map is singular")?;
        return if angle >= 360.0 { crate::lower::revolve(field) } else { crate::lower::sector(field, start, if left { -angle } else { angle }) };
    }
    Ok(Solid::Helix(Box::new(HelixSweep::new(shape, radius, pitch, start, angle, left)?)))
}

/// Springs and helical sweeps for the other crates' tests (all of whose profiles are one
/// polygon, circle, rectangle or outline, as the viewer reads them): springs right- and
/// left-handed, fractional, with start angles, many-turned, flat, tight and centered; sweeps
/// of a thread's trapezoid, a circle, a polygon with a hole, an even-odd outline ring and a
/// rectangle, right- and left-handed, under a turn and over several; under rigid, scaled and
/// sheared maps and in a union.
#[doc(hidden)]
pub fn specimen_solid() -> Solid {
    use crate::solid::{Fill, Outline, Piece, Union};
    let at = |s: Solid, m: Affine| crate::lower::transform3(s, m).expect("an invertible map");
    let shift = |s: Solid, x: f64, y: f64, z: f64| at(s, Affine { t: V3::new(x, y, z), ..Affine::IDENTITY });
    let spring = |r, w, pitch, turns, start| Solid::Spring(Box::new(Spring::new(r, w, pitch, turns, start).expect("a spring")));
    let poly = |pts: &[(f64, f64)], paths: Vec<Vec<usize>>| crate::lower::polygon(pts.iter().map(|&(x, y)| V2::new(x, y)).collect(), paths);
    let sweep = |s: Shape2, radius, pitch, start, angle, left| helix_sweep(s, radius, pitch, start, angle, left).expect("a sweep");
    let trapezoid = poly(&[(-0.3, -0.45), (0.5, -0.15), (0.5, 0.15), (-0.3, 0.45)], vec![vec![0, 1, 2, 3]]);
    let holed = poly(&[(0.0, -0.8), (1.6, -0.8), (1.6, 0.8), (0.0, 0.8), (0.5, -0.3), (1.1, -0.3), (1.1, 0.3), (0.5, 0.3)], vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]);
    let ring = Shape2::Outline(Box::new(Outline::with_fill(vec![Piece::Arc { c: V2::new(0.0, 0.0), r: 0.7, a0: 0.0, a1: TAU }, Piece::Arc { c: V2::new(0.0, 0.0), r: 0.3, a0: 0.0, a1: TAU }], Fill::EvenOdd)));
    let circle = crate::lower::transform2(Shape2::Circle { r: 0.4 }, Affine2 { m: [[1.0, 0.0], [0.0, 1.0]], t: V2::new(0.0, 0.2) }).unwrap();
    let kids = vec![
        spring(2.0, 0.3, 1.5, 3.25, 0.0),
        shift(spring(1.5, 0.25, -1.0, 2.6, 40.0), 7.0, 0.0, 0.0),
        shift(spring(1.0, 0.2, 0.45, 6.0, 200.0), 0.0, 7.0, -1.0),
        shift(spring(2.0, 0.4, 0.0, 0.7, 30.0), 7.0, 7.0, 0.0),
        at(spring(1.2, 0.15, 0.6, 9.5, 0.0), Affine { m: [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], t: V3::new(-4.0, 0.0, 2.0) }),
        shift(sweep(trapezoid.clone(), 2.0, 1.0, 0.0, 4.0 * 360.0, false), -7.0, -7.0, 0.0),
        shift(sweep(circle, 1.8, 1.5, 70.0, 300.0, true), 0.0, -7.0, 0.0),
        shift(sweep(holed, 1.0, 2.5, -30.0, 1.6 * 360.0, false), 7.0, -7.0, 0.0),
        at(sweep(ring, 2.0, 2.0, 15.0, 2.3 * 360.0, true), Affine { m: [[0.8, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 0.8]], t: V3::new(-7.0, 7.0, 0.0) }),
        at(sweep(Shape2::Rect { half: V2::new(0.4, 0.3) }, 1.5, 1.2, 0.0, 540.0, false), Affine { m: [[1.0, 0.0, 0.3], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], t: V3::new(-14.0, 0.0, 0.0) }),
    ];
    let boxes = kids.iter().map(Solid::bounds).collect();
    Solid::Union(Box::new(Union::of3(kids, boxes)))
}

#[cfg(test)]
mod tests;
