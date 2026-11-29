// Twisted and scaled extrusions and partial revolves (isc_field::sweep), in single
// precision. Shared by the generated kernels (isc-wgsl) and the viewer's interpreter
// (isc-view's field.wgsl).

fn isc_sweep_near(x: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let ab = b - a;
    let l2 = dot(ab, ab);
    var t = 0.0;
    if (l2 > 0.0) {
        t = clamp(dot(x - a, ab) / l2, 0.0, 1.0);
    }
    return a + ab * t;
}

// A twisted or scaled extrusion's point p moved to the nearest point of the frustum C,
// pulled back into the shape's plane: (u, sigma), sigma the least scale there (0, with u at
// the origin, only at an apex). l0 = (h, the twist in radians, the top scale's x and y);
// r = C's radius at the bottom and at the top (`TwistMap::pull`).
fn isc_twist_pull(p: vec3<f32>, l0: vec4<f32>, r: vec2<f32>) -> vec3<f32> {
    let h = l0.x;
    let rq = length(p.xy);
    var q = p.xy;
    var z = p.z;
    if (!(p.z >= 0.0 && p.z <= h && rq <= r.x + (r.y - r.x) * (p.z / h))) {
        // Onto the top above it, the bottom below it, else the side (chosen by position).
        let x = vec2<f32>(rq, p.z);
        var best = vec2<f32>(x.x, h);
        if (x.y >= h && x.x <= r.y) {
            best = vec2<f32>(x.x, h);
        } else if (x.y <= 0.0 && x.x <= r.x) {
            best = vec2<f32>(x.x, 0.0);
        } else {
            best = isc_sweep_near(x, vec2<f32>(r.x, 0.0), vec2<f32>(r.y, h));
        }
        q = select(vec2<f32>(0.0), p.xy * (best.x / rq), rq > 0.0);
        z = best.y;
    }
    let t = z / h;
    let sx = 1.0 + (l0.z - 1.0) * t;
    let sy = 1.0 + (l0.w - 1.0) * t;
    let s = min(sx, sy);
    if (!(s > 0.0)) {
        return vec3<f32>(0.0);
    }
    let w = vec2<f32>(q.x / sx, q.y / sy);
    // The angle reduced to within half a turn first: WGSL promises sin and cos only there.
    let c0 = l0.y * t;
    let c = c0 - 6.2831855 * round(c0 / 6.2831855);
    let cs = cos(c);
    let sn = sin(c);
    return vec3<f32>(cs * w.x - sn * w.y, sn * w.x + cs * w.y, s);
}

// A partial revolve's wedge, from lo (w.xy) counterclockwise to hi (w.zw): <= 0 in the closed
// wedge (`Sector::side`).
fn isc_wedge_side(q: vec2<f32>, w: vec4<f32>, reflex: bool) -> f32 {
    let y0 = w.x * q.y - w.y * q.x;
    let y1 = w.z * q.y - w.w * q.x;
    return select(max(-y0, y1), min(-y0, y1), reflex);
}

// ---- springs and helical sweeps (isc_field::helix), in their frames ----

// A spring's field (`Spring::candidates`): the distance to the helix (r cos t, r sin t, b t),
// t in [0, Theta], less the wire. s0 = (r, wire, the rise per turn P, whole turns N), rem the
// remainder of Theta in radians. Both ends, and in each of five copies about the lattice
// point nearest z / b the one root its increasing piece can hold, by Newton's method kept in
// its bracket.
fn isc_spring(q: vec3<f32>, s0: vec4<f32>, rem: f32) -> f32 {
    let tau = 6.2831855;
    let r = s0.x;
    let pp = s0.z;
    let n = i32(s0.w);
    let b = pp / tau;
    let lift = b * rem + s0.w * pp;
    var d = min(length(q - vec3<f32>(r, 0.0, 0.0)), length(q - vec3<f32>(r * cos(rem), r * sin(rem), lift)));
    if (s0.w > 0.0 || rem > 0.0) {
        let rho = length(q.xy);
        var phi = atan2(q.y, q.x);
        if (phi < 0.0) {
            phi += tau;
        }
        if (phi >= tau) {
            phi = 0.0;
        }
        var cp = 1.0;
        var sp = 0.0;
        if (rho > 0.0) {
            cp = q.x / rho;
            sp = q.y / rho;
        }
        var kmax = n - 1;
        if (phi <= rem) {
            kmax = n;
        }
        let z0 = q.z - b * phi;
        var kn = 0;
        if (b > 0.0 && kmax >= 0) {
            kn = clamp(i32(clamp(round(z0 / pp), -1.0, s0.w + 1.0)), 0, kmax);
        }
        let rr = rho * r;
        let bb = b * b;
        var alpha = 3.1415927;
        if (rr > bb) {
            alpha = acos(-(bb / rr));
        }
        for (var k = kn - 2; k <= kn + 2; k++) {
            let lo_end = -phi - tau * f32(k);
            let hi_end = f32(n - k) * tau + rem - phi;
            var lo = max(-alpha, lo_end);
            var hi = min(alpha, hi_end);
            if (!(lo <= hi)) {
                continue;
            }
            let zk = z0 - f32(k) * pp;
            let bz = b * zk;
            if (!(rr * sin(lo) + bb * lo - bz <= 0.0 && rr * sin(hi) + bb * hi - bz >= 0.0)) {
                continue;
            }
            var u = 0.5 * (lo + hi);
            for (var i = 0; i < 40; i++) {
                let g = rr * sin(u) + bb * u - bz;
                if (g == 0.0) {
                    break;
                }
                if (g < 0.0) {
                    lo = u;
                } else {
                    hi = u;
                }
                let dg = rr * cos(u) + bb;
                var next = 0.5 * (lo + hi);
                if (dg > 0.0) {
                    let t = u - g / dg;
                    if (t > lo && t < hi) {
                        next = t;
                    }
                }
                if (next == u) {
                    break;
                }
                u = next;
            }
            let su = sin(u);
            let cu = cos(u);
            d = min(d, length(vec3<f32>(rho - r * cu, -r * su, zk - b * u)));
        }
    }
    return d - s0.y;
}

// A helical sweep's point (`HelixMap`): h0 = (P, N, rem, eps), h1 = (rho_min, rho_max, zlo,
// zhi), grow the hull's margin. The point moved onto the hull C, its radius, z - b phi, the
// copy nearest the profile's middle height and the last copy in range, C's distance at the
// point itself, and each end's plane point (x, height, distance across).
struct IscHelixAt {
    p: vec3<f32>,
    rho: f32,
    z0: f32,
    k0: i32,
    kmax: i32,
    hull: f32,
    c0: vec3<f32>,
    c1: vec3<f32>,
};

fn isc_helix_at(q: vec3<f32>, h0: vec4<f32>, h1: vec4<f32>, grow: f32) -> IscHelixAt {
    let tau = 6.2831855;
    let b = h0.x / tau;
    let lift = b * h0.z + h0.y * h0.x;
    let rc = h1.y + grow;
    let bottom = h1.z - grow;
    let top = h1.w + lift + grow;
    let hh = 0.5 * (top - bottom);
    let dc = vec2<f32>(length(q.xy) - rc, abs(q.z - (bottom + hh)) - hh);
    var out: IscHelixAt;
    out.hull = min(max(dc.x, dc.y), 0.0) + length(max(dc, vec2<f32>(0.0)));
    let rq = length(q.xy);
    var xy = q.xy;
    if (rq > rc) {
        xy = q.xy * (rc / rq);
    }
    let p = vec3<f32>(xy, clamp(q.z, bottom, top));
    out.p = p;
    out.rho = length(p.xy);
    var phi = atan2(p.y, p.x);
    if (phi < 0.0) {
        phi += tau;
    }
    if (phi >= tau) {
        phi = 0.0;
    }
    let n = i32(h0.y);
    out.kmax = n - 1;
    if (phi <= h0.z) {
        out.kmax = n;
    }
    out.z0 = p.z - b * phi;
    out.k0 = i32(clamp(round((out.z0 - 0.5 * (h1.z + h1.w)) / h0.x), -2.0, h0.y + 2.0));
    let e = vec2<f32>(cos(h0.z), sin(h0.z));
    out.c0 = vec3<f32>(p.x, p.z, abs(p.y));
    out.c1 = vec3<f32>(dot(p.xy, e), p.z - lift, abs(e.x * p.y - e.y * p.x));
    return out;
}

// An end's distance from the profile's field d there and the distance across its plane.
fn isc_helix_cap(d: f32, y: f32) -> f32 {
    return min(max(d, y), 0.0) + length(max(vec2<f32>(d, y), vec2<f32>(0.0)));
}

// The sweep's field from the copies' least value din and the ends' distances
// (`HelixMap::finish`, then the hull).
fn isc_helix_end(h: IscHelixAt, din: f32, c0: f32, c1: f32, h0: vec4<f32>, h1: vec4<f32>) -> f32 {
    let b = h0.x / 6.2831855;
    let eps = h0.w;
    let phi = min(min(max(max(din, -c0), -c1), c0), c1);
    let rho = h.rho;
    let b2 = b * b;
    let sigma = rho / sqrt(rho * rho + b2);
    let c = eps / b2;
    let rho_t = b / sqrt(3.0 * eps);
    var beta = c * rho * (rho * rho + b2);
    if (rho > rho_t) {
        beta = c * rho_t * (rho_t * rho_t + b2) + (1.0 + eps) * (rho - rho_t);
    }
    let g = clamp(sigma * phi, -beta, beta) / (1.0 + eps);
    let f = max(g, h1.x - rho);
    return min(max(f, h.hull), 0.0) + length(max(vec2<f32>(f, h.hull), vec2<f32>(0.0)));
}
