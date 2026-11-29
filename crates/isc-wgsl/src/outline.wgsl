// Outlines in single precision: isc_field::outline's functions, step for step.
//
// The distance to a quadratic or cubic piece: f(t) = (B(t) - p) . B'(t) is a polynomial of
// degree 3 or 5. Its roots in [0, 1] are isolated by the derivative chain (the roots of f'
// cut [0, 1] into intervals on which f is monotone; f' is cut the same way by f'', down to
// a quadratic's closed form), and each is found by Newton kept in its interval by
// bisection. The distance is the least over the ends, the roots of f and those of f'. A
// circular arc's distance is closed form; an elliptical arc's is the same derivative chain
// on a quartic per quarter turn (below). Every loop has a fixed bound and every function
// one exit; the work per point is independent of every other point.
//
// The sign: signed crossings of the ray toward +x, each curve cut at its extremes in y
// into arcs monotone in y, by the half-open rule (a point at p's height counts as below);
// the caller reads them by the outline's fill rule (nonzero, or odd).

struct IscRoots {
    t: array<f32, 5>,
    n: u32,
}

// The polynomial c (n coefficients, lowest first) at t.
fn isc_poly(c: array<f32, 6>, n: u32, t: f32) -> f32 {
    var k = c;
    var v = 0.0;
    for (var i = 0u; i < n; i++) {
        v = v * t + k[n - 1u - i];
    }
    return v;
}

// The root of c in (lo, hi), where c is monotone and changes sign (negative at lo when
// neg_lo): Newton from the middle, replaced by bisection whenever a step leaves the bracket
// or fails to halve the last, until the step or the bracket stops shrinking.
fn isc_solve(c: array<f32, 6>, n: u32, lo0: f32, hi0: f32, neg_lo: bool) -> f32 {
    var k = c;
    var lo = lo0;
    var hi = hi0;
    var t = 0.5 * (lo + hi);
    var last = hi - lo;
    var going = true;
    for (var it = 0u; it < 48u; it++) {
        if (going) {
            var v = 0.0;
            var dv = 0.0;
            for (var i = 0u; i < n; i++) {
                dv = dv * t + v;
                v = v * t + k[n - 1u - i];
            }
            if ((v < 0.0) == neg_lo) {
                lo = t;
            } else {
                hi = t;
            }
            let mid = 0.5 * (lo + hi);
            var next = mid;
            if (dv != 0.0) {
                let nt = t - v / dv;
                if (nt > lo && nt < hi && abs(nt - t) <= 0.5 * last) {
                    next = nt;
                }
            }
            last = abs(next - t);
            if (v == 0.0 || !(mid > lo && mid < hi) || next == t) {
                going = false;
            } else {
                t = next;
            }
        }
    }
    return t;
}

// The roots in (0, 1) of c0 + c1 t + c2 t^2, ascending, by the formula that does not cancel.
fn isc_roots2(c0: f32, c1: f32, c2: f32) -> IscRoots {
    // 2 stands for no root.
    var a = 2.0;
    var b = 2.0;
    if (c2 == 0.0) {
        if (c1 != 0.0) {
            // Not (-c0) / c1: with c0 and c1 from a curve's coefficients, AMD's Vulkan
            // compiler (Radeon integrated, 2026-11) dropped that sign; -(c0 / c1) reads right.
            a = -(c0 / c1);
        }
    } else {
        let disc = c1 * c1 - 4.0 * c2 * c0;
        if (disc >= 0.0) {
            let q = -0.5 * (c1 + select(-1.0, 1.0, c1 >= 0.0) * sqrt(disc));
            a = q / c2;
            b = select(a, c0 / q, q != 0.0);
        }
    }
    let lo = min(a, b);
    let hi = max(a, b);
    let klo = lo > 0.0 && lo < 1.0;
    let khi = hi > 0.0 && hi < 1.0 && hi != lo;
    var r = IscRoots();
    r.t[0] = select(hi, lo, klo);
    r.t[1] = hi;
    r.n = select(0u, 1u, klo) + select(0u, 1u, khi);
    return r;
}

// The roots in (0, 1) of c (n coefficients), given its derivative's there.
fn isc_isolate(c: array<f32, 6>, n: u32, crit: IscRoots) -> IscRoots {
    var k = crit;
    var r = IscRoots();
    var lo = 0.0;
    var vlo = isc_poly(c, n, 0.0);
    for (var i = 0u; i <= k.n; i++) {
        var hi = 1.0;
        if (i < k.n) {
            hi = k.t[i];
        }
        let vhi = isc_poly(c, n, hi);
        if ((vlo < 0.0 && vhi > 0.0) || (vlo > 0.0 && vhi < 0.0)) {
            r.t[r.n] = isc_solve(c, n, lo, hi, vlo < 0.0);
            r.n += 1u;
        } else if (vhi == 0.0 && i < k.n) {
            r.t[r.n] = hi;
            r.n += 1u;
        }
        lo = hi;
        vlo = vhi;
    }
    return r;
}

fn isc_bez(q0: vec2<f32>, q1: vec2<f32>, q2: vec2<f32>, q3: vec2<f32>, t: f32) -> vec2<f32> {
    return q0 + t * (q1 + t * (q2 + t * q3));
}

// A lower bound on the distance from p to the box lo..hi.
fn isc_gap(p: vec2<f32>, lo: vec2<f32>, hi: vec2<f32>) -> f32 {
    return length(max(max(lo - p, p - hi), vec2<f32>(0.0)));
}

// min(best, the distance from p to the quadratic piece a b c).
fn isc_quad_near(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, best: f32) -> f32 {
    var d = best;
    if (isc_gap(p, min(min(a, b), c), max(max(a, b), c)) < best) {
        d = isc_quad_dist(p, a, b, c, best);
    }
    return d;
}

fn isc_quad_dist(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, best: f32) -> f32 {
    let q0 = a - p;
    let q1 = 2.0 * (b - a);
    let q2 = (c - b) - (b - a);
    var f = array<f32, 6>();
    f[0] = dot(q0, q1);
    f[1] = 2.0 * dot(q0, q2) + dot(q1, q1);
    f[2] = 3.0 * dot(q1, q2);
    f[3] = 2.0 * dot(q2, q2);
    let r1 = isc_roots2(f[1], 2.0 * f[2], 3.0 * f[3]);
    var r0 = isc_isolate(f, 4u, r1);
    var k1 = r1;
    var d = min(best, min(length(q0), length(c - p)));
    let z = vec2<f32>(0.0);
    for (var i = 0u; i < r0.n; i++) {
        d = min(d, length(isc_bez(q0, q1, q2, z, r0.t[i])));
    }
    for (var i = 0u; i < k1.n; i++) {
        d = min(d, length(isc_bez(q0, q1, q2, z, k1.t[i])));
    }
    return d;
}

// min(best, the distance from p to the cubic piece a b c d).
fn isc_cubic_near(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, e: vec2<f32>, best: f32) -> f32 {
    var d = best;
    if (isc_gap(p, min(min(a, b), min(c, e)), max(max(a, b), max(c, e))) < best) {
        d = isc_cubic_dist(p, a, b, c, e, best);
    }
    return d;
}

fn isc_cubic_dist(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, e: vec2<f32>, best: f32) -> f32 {
    let q0 = a - p;
    let q1 = 3.0 * (b - a);
    let q2 = 3.0 * ((c - b) - (b - a));
    let q3 = (e - c) - 2.0 * (c - b) + (b - a);
    var f = array<f32, 6>();
    f[0] = dot(q0, q1);
    f[1] = 2.0 * dot(q0, q2) + dot(q1, q1);
    f[2] = 3.0 * (dot(q0, q3) + dot(q1, q2));
    f[3] = 4.0 * dot(q1, q3) + 2.0 * dot(q2, q2);
    f[4] = 5.0 * dot(q2, q3);
    f[5] = 3.0 * dot(q3, q3);
    var f1 = array<f32, 6>();
    for (var i = 0u; i < 5u; i++) {
        f1[i] = f32(i + 1u) * f[i + 1u];
    }
    var f2 = array<f32, 6>();
    for (var i = 0u; i < 4u; i++) {
        f2[i] = f32(i + 1u) * f1[i + 1u];
    }
    let r3 = isc_roots2(f2[1], 2.0 * f2[2], 3.0 * f2[3]);
    let r2 = isc_isolate(f2, 4u, r3);
    var r1 = isc_isolate(f1, 5u, r2);
    var r0 = isc_isolate(f, 6u, r1);
    var d = min(best, min(length(q0), length(e - p)));
    for (var i = 0u; i < r0.n; i++) {
        d = min(d, length(isc_bez(q0, q1, q2, q3, r0.t[i])));
    }
    for (var i = 0u; i < r1.n; i++) {
        d = min(d, length(isc_bez(q0, q1, q2, q3, r1.t[i])));
    }
    return d;
}

// The signed crossings of the ray from p toward +x with a segment, as a polygon's edge.
fn isc_line_cross(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> i32 {
    var n = 0;
    if ((a.y > p.y) != (b.y > p.y)) {
        let x = a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x);
        if (p.x < x) {
            n = select(-1, 1, b.y > a.y);
        }
    }
    return n;
}

// The signed crossings of a curve given relative to p by its powers (cx, cy, n of them),
// its ends e0, e1 (relative, exact) and its control points' least x (relative).
fn isc_curve_cross(cx: array<f32, 6>, cy: array<f32, 6>, n: u32, e0: vec2<f32>, e1: vec2<f32>, xlo: f32) -> i32 {
    var ky = cy;
    var ext = isc_roots2(ky[1], 2.0 * ky[2], 3.0 * ky[3]);
    var total = 0;
    var ta = 0.0;
    var ya = e0.y;
    for (var i = 0u; i <= ext.n; i++) {
        var tb = 1.0;
        var yb = e1.y;
        if (i < ext.n) {
            tb = ext.t[i];
            yb = isc_poly(cy, n, tb);
        }
        if ((ya > 0.0) != (yb > 0.0)) {
            var ahead = xlo > 0.0;
            if (!ahead) {
                var t = ta;
                if (ya == 0.0) {
                    t = ta;
                } else if (yb == 0.0) {
                    t = tb;
                } else {
                    t = isc_solve(cy, n, ta, tb, ya < 0.0);
                }
                var x = 0.0;
                if (t == 0.0) {
                    x = e0.x;
                } else if (t == 1.0) {
                    x = e1.x;
                } else {
                    x = isc_poly(cx, n, t);
                }
                ahead = x > 0.0;
            }
            if (ahead) {
                total += select(-1, 1, yb > 0.0);
            }
        }
        ta = tb;
        ya = yb;
    }
    return total;
}

fn isc_quad_cross(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> i32 {
    let ra = a - p;
    let rb = b - p;
    let rc = c - p;
    var n = 0;
    // The curve lies in its control points' hull.
    if (!(((ra.y > 0.0) == (rb.y > 0.0) && (rb.y > 0.0) == (rc.y > 0.0)) || max(max(ra.x, rb.x), rc.x) <= 0.0)) {
        let q1 = 2.0 * (b - a);
        let q2 = (c - b) - (b - a);
        let cx = array<f32, 6>(ra.x, q1.x, q2.x, 0.0, 0.0, 0.0);
        let cy = array<f32, 6>(ra.y, q1.y, q2.y, 0.0, 0.0, 0.0);
        n = isc_curve_cross(cx, cy, 3u, ra, rc, min(min(ra.x, rb.x), rc.x));
    }
    return n;
}

fn isc_cubic_cross(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, e: vec2<f32>) -> i32 {
    let ra = a - p;
    let rb = b - p;
    let rc = c - p;
    let re = e - p;
    let up = ra.y > 0.0;
    var n = 0;
    if (!(((rb.y > 0.0) == up && (rc.y > 0.0) == up && (re.y > 0.0) == up) || max(max(ra.x, rb.x), max(rc.x, re.x)) <= 0.0)) {
        let q1 = 3.0 * (b - a);
        let q2 = 3.0 * ((c - b) - (b - a));
        let q3 = (e - c) - 2.0 * (c - b) + (b - a);
        let cx = array<f32, 6>(ra.x, q1.x, q2.x, q3.x, 0.0, 0.0);
        let cy = array<f32, 6>(ra.y, q1.y, q2.y, q3.y, 0.0, 0.0);
        n = isc_curve_cross(cx, cy, 4u, ra, re, min(min(ra.x, rb.x), min(rc.x, re.x)));
    }
    return n;
}

// ---- Circular and elliptical arcs ------------------------------------------------------
//
// An arc or an ellipse is c + u cos t + v sin t, four rows (isc_field's
// `Piece::conic_rows`): (c, u), (v, code, span), (the directions (cos t, sin t) at its
// start and end), (its ends as its contour joins them). code's sign is the direction, its
// size 1 for a sweep of at most half a turn, 2 for more, 3 for a full turn; span is the
// sweep's size. A direction w stands for the parameter whose (cos t, sin t) it points
// along, so whether one is on the sweep is the signs of cross products.

fn isc_cross(a: vec2<f32>, b: vec2<f32>) -> f32 {
    return a.x * b.y - a.y * b.x;
}

// Whether the direction w is on the sweep from s to e (span its size): past a and short of
// b, and, for a sweep or a gap under a quarter turn, on the right side of a + b.
fn isc_holds(w: vec2<f32>, s: vec2<f32>, e: vec2<f32>, code: f32, span: f32) -> bool {
    var a = s;
    var b = e;
    if (code < 0.0) {
        a = e;
        b = s;
    }
    let ca = isc_cross(a, w);
    let cb = isc_cross(w, b);
    let m = dot(w, a + b);
    let k = abs(code);
    var r = true;
    if (k < 1.5) {
        r = ca >= 0.0 && cb >= 0.0 && (span > 1.5707964 || m >= 0.0);
    } else if (k < 2.5) {
        r = !(ca < 0.0 && cb < 0.0 && (span < 4.712389 || m > 0.0));
    }
    return r;
}

// How far along the sweep from s the direction w lies, in radians.
fn isc_progress(w: vec2<f32>, s: vec2<f32>, code: f32) -> f32 {
    var a = atan2(isc_cross(s, w), dot(s, w));
    if (code < 0.0) {
        a = -a;
    }
    if (a < 0.0) {
        a = a + 6.2831855;
    }
    return a;
}

// min(best, the distance from p to the circular arc): | |p - c| - r | where p's direction
// is on the sweep, else the nearer end.
fn isc_arc_near(p: vec2<f32>, r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, r3: vec4<f32>, best: f32) -> f32 {
    let q = p - r0.xy;
    let l = length(q);
    var d = min(best, min(length(r3.xy - p), length(r3.zw - p)));
    if (l == 0.0) {
        d = min(d, r0.z);
    } else if (isc_holds(q, r2.xy, r2.zw, r1.z, r1.w)) {
        d = min(d, abs(l - r0.z));
    }
    return d;
}

// The direction at tan(s / 2) = t on quarter turn k: (cos, sin) of k pi / 2 + s.
fn isc_quarter(k: u32, t: f32) -> vec2<f32> {
    let den = 1.0 + t * t;
    let w = vec2<f32>((1.0 - t * t) / den, 2.0 * t / den);
    var r = w;
    if (k == 1u) {
        r = vec2<f32>(-w.y, w.x);
    } else if (k == 2u) {
        r = vec2<f32>(-w.x, -w.y);
    } else if (k == 3u) {
        r = vec2<f32>(w.y, -w.x);
    }
    return r;
}

// min(d, the distance from (x, y) to the ellipse's point (a w.x, b w.y) in its axes' frame)
// where w is on the sweep.
fn isc_ell_try(w: vec2<f32>, x: f32, y: f32, a: f32, b: f32, r1: vec4<f32>, r2: vec4<f32>, d: f32) -> f32 {
    var out = d;
    if (isc_holds(w, r2.xy, r2.zw, r1.z, r1.w)) {
        out = min(d, length(vec2<f32>(a * w.x - x, b * w.y - y)));
    }
    return out;
}

// min(best, the distance from p to the elliptical arc): skipped where its disc is no
// nearer than best.
fn isc_ellipse_near(p: vec2<f32>, r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, r3: vec4<f32>, best: f32) -> f32 {
    let a = length(r0.zw);
    let b = length(r1.xy);
    var d = min(best, min(length(r3.xy - p), length(r3.zw - p)));
    if (length(p - r0.xy) - max(a, b) < d) {
        d = isc_ellipse_dist(p, r0, r1, r2, a, b, d);
    }
    return d;
}

// The feet of the normals from p: on each quarter turn k pi / 2 + s, with t = tan(s / 2)
// in [0, 1], the roots of e (1 - t^4) + 2 (q + g) t + 2 (g - q) t^3 (isc_field's
// `Conic::nearest`), isolated by the derivative chain; the vertices, the roots and the
// roots of the derivative are tried.
fn isc_ellipse_dist(p: vec2<f32>, r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, a: f32, b: f32, best: f32) -> f32 {
    let q = p - r0.xy;
    let x = dot(q, r0.zw) / a;
    let y = dot(q, r1.xy) / b;
    let k = (b - a) * (b + a);
    var d = best;
    for (var quad = 0u; quad < 4u; quad++) {
        var fq = k;
        var fe = -(b * y);
        var fg = a * x;
        if (quad == 1u) {
            fq = -k;
            fe = a * x;
            fg = b * y;
        } else if (quad == 2u) {
            fq = k;
            fe = b * y;
            fg = -(a * x);
        } else if (quad == 3u) {
            fq = -k;
            fe = -(a * x);
            fg = -(b * y);
        }
        let g = array<f32, 6>(fe, 2.0 * (fq + fg), 0.0, 2.0 * (fg - fq), -fe, 0.0);
        let g1 = array<f32, 6>(g[1], 0.0, 3.0 * g[3], 4.0 * g[4], 0.0, 0.0);
        let r2s = isc_roots2(0.0, 6.0 * g[3], 12.0 * g[4]);
        var k1 = isc_isolate(g1, 4u, r2s);
        var k0 = isc_isolate(g, 5u, k1);
        d = isc_ell_try(isc_quarter(quad, 0.0), x, y, a, b, r1, r2, d);
        for (var i = 0u; i < k0.n; i++) {
            d = isc_ell_try(isc_quarter(quad, k0.t[i]), x, y, a, b, r1, r2, d);
        }
        for (var i = 0u; i < k1.n; i++) {
            d = isc_ell_try(isc_quarter(quad, k1.t[i]), x, y, a, b, r1, r2, d);
        }
    }
    return d;
}

// The signed crossings of the ray from p toward +x with an arc or an ellipse: cut at its
// extremes in y (the directions +-n, n = (u.y, v.y) / |(u.y, v.y)|) on the sweep, ordered
// along it, into arcs monotone in y, each crossed by the half-open rule; a crossing's x in
// closed form, where y = p.y meets the parameters' unit circle on the arc's side of n.
fn isc_conic_cross(p: vec2<f32>, r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, r3: vec4<f32>) -> i32 {
    let c = r0.xy;
    let u = r0.zw;
    let v = r1.xy;
    let code = r1.z;
    let span = r1.w;
    let ay = vec2<f32>(u.y, v.y);
    let amp = length(ay);
    var total = 0;
    if (amp > 0.0 && span > 0.0) {
        let n = ay / amp;
        let top = n;
        let bot = vec2<f32>(-n.x, -n.y);
        let pt = isc_progress(top, r2.xy, code);
        let pb = isc_progress(bot, r2.xy, code);
        let it = isc_holds(top, r2.xy, r2.zw, code, span) && pt > 0.0 && pt < span;
        let ib = isc_holds(bot, r2.xy, r2.zw, code, span) && pb > 0.0 && pb < span;
        var w1 = top;
        var w2 = bot;
        var i1 = it;
        var i2 = ib;
        if (ib && (!it || pb < pt)) {
            w1 = bot;
            w2 = top;
            i1 = ib;
            i2 = it;
        }
        var ky = array<f32, 4>();
        var kx = array<f32, 4>();
        let ra = r3.xy - p;
        ky[0] = ra.y;
        kx[0] = ra.x;
        var m = 1u;
        if (i1) {
            let k = c + u * w1.x + v * w1.y - p;
            ky[m] = k.y;
            kx[m] = k.x;
            m += 1u;
        }
        if (i2) {
            let k = c + u * w2.x + v * w2.y - p;
            ky[m] = k.y;
            kx[m] = k.x;
            m += 1u;
        }
        let rb = r3.zw - p;
        ky[m] = rb.y;
        kx[m] = rb.x;
        m += 1u;
        let wv = clamp((p.y - c.y) / amp, -1.0, 1.0);
        let h = sqrt(max((1.0 - wv) * (1.0 + wv), 0.0));
        for (var i = 0u; i < 3u; i++) {
            if (i + 1u < m) {
                let ya = ky[i];
                let yb = ky[i + 1u];
                if ((ya > 0.0) != (yb > 0.0)) {
                    let up = yb > 0.0;
                    var x = 0.0;
                    if (ya == 0.0) {
                        x = kx[i];
                    } else if (yb == 0.0) {
                        x = kx[i + 1u];
                    } else {
                        // Behind n (turning the parameter on) y rises with the parameter.
                        let rising = up == (code > 0.0);
                        let w = n * wv + vec2<f32>(-n.y, n.x) * select(h, -h, rising);
                        x = c.x + u.x * w.x + v.x * w.y - p.x;
                    }
                    if (x > 0.0) {
                        total += select(-1, 1, up);
                    }
                }
            }
        }
    }
    return total;
}
