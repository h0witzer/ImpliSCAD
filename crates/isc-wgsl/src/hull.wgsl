// ---- hulls (isc_field::hull), in single precision ----
//
// A hull's field is the max over unit directions n of its supporting half-space's field,
// g(n) = n . p - h(n), with h the support. The pieces' support is read from rows
// (`isc_wgsl::hull_rows`) through `isc_hull_row`, which each module defines (the generated
// module from its own table, the viewer's interpreter from its tables buffer). The max is
// found by branch and bound over patches of directions as on the CPU (`Convex::bracket`),
// depth first on a fixed stack: a patch's floor is g at its center and corners, its ceiling
// the max over the patch of the min of the half-space fields n . (p - x) of the support
// points x found there (`isc_hull_ceiling`), and a patch is split until its ceiling is
// within the tolerance of the best floor. Outside the value is the floor, inside the
// ceiling: never larger in magnitude than the distance.

const ISC_HULL_EPS: f32 = 1.1920929e-7;
// Pending patches: a word and a ceiling each.
const ISC_HULL_STACK: u32 = 48u;
// Splits per point before the bracket so far is used: a fixed bound on the work, so a
// dispatch's time is bounded too (a display driver resets a GPU busy too long).
const ISC_HULL_SPLITS: u32 = 96u;

fn isc_hull_sgn(x: f32) -> f32 {
    return select(1.0, -1.0, x < 0.0);
}

// A piece of an outline (three rows from `first`: kind, t0, sweep; then points) at its
// farthest along d.
fn isc_hull_piece(first: u32, d: vec2<f32>) -> vec2<f32> {
    let h = isc_hull_row(first);
    let r1 = isc_hull_row(first + 1u);
    let r2 = isc_hull_row(first + 2u);
    let kind = u32(h.x);
    if (kind == 3u) {
        // c + u cos t + v sin t for t from t0 over the sweep.
        let c = r1.xy;
        let u = r1.zw;
        let v = r2.xy;
        let t0 = h.y;
        let sw = h.z;
        let a = c + u * cos(t0) + v * sin(t0);
        let b = c + u * cos(t0 + sw) + v * sin(t0 + sw);
        var best = select(b, a, dot(a, d) >= dot(b, d));
        let w = vec2<f32>(dot(u, d), dot(v, d));
        if (dot(w, w) > 0.0) {
            let t = atan2(w.y, w.x);
            let tau = 6.283185307179586;
            var off = (t - t0) - tau * floor((t - t0) / tau);
            if (sw < 0.0) {
                off = (t0 - t) - tau * floor((t0 - t) / tau);
            }
            if (off <= abs(sw)) {
                let q = c + u * cos(t) + v * sin(t);
                if (dot(q, d) > dot(best, d)) {
                    best = q;
                }
            }
        }
        return best;
    }
    // Segments and Bezier curves by their power-basis coefficients along d.
    let p0 = r1.xy;
    let p1 = r1.zw;
    let p2 = r2.xy;
    let p3 = r2.zw;
    var c1 = vec2<f32>(0.0);
    var c2 = vec2<f32>(0.0);
    var c3 = vec2<f32>(0.0);
    var end = p1;
    if (kind == 1u) {
        c1 = 2.0 * (p1 - p0);
        c2 = (p2 - p1) - (p1 - p0);
        end = p2;
    } else if (kind == 2u) {
        c1 = 3.0 * (p1 - p0);
        c2 = 3.0 * ((p2 - p1) - (p1 - p0));
        c3 = (p3 - p2) - 2.0 * (p2 - p1) + (p1 - p0);
        end = p3;
    }
    var best = select(end, p0, dot(p0, d) >= dot(end, d));
    if (kind == 0u) {
        return best;
    }
    // Roots in (0, 1) of s1 + 2 s2 t + 3 s3 t^2.
    let s1 = dot(c1, d);
    let s2 = dot(c2, d);
    let s3 = dot(c3, d);
    var ts = array<f32, 2>(-1.0, -1.0);
    if (abs(s3) > 0.0) {
        let disc = 4.0 * s2 * s2 - 12.0 * s3 * s1;
        if (disc >= 0.0) {
            let r = sqrt(disc);
            ts[0] = (-2.0 * s2 + r) / (6.0 * s3);
            ts[1] = (-2.0 * s2 - r) / (6.0 * s3);
        }
    } else if (abs(s2) > 0.0) {
        ts[0] = -s1 / (2.0 * s2);
    }
    for (var i = 0u; i < 2u; i++) {
        let t = ts[i];
        if (t > 0.0 && t < 1.0) {
            let q = p0 + c1 * t + c2 * t * t + c3 * t * t * t;
            if (dot(q, d) > dot(best, d)) {
                best = q;
            }
        }
    }
    return best;
}

// A plane piece (kind 0 circle, 1 rectangle, 2 points, 3 outline) at its farthest along d;
// its numbers in row base + 4, its points or pieces from row base + 9.
fn isc_hull_plane(kind: u32, base: u32, n: u32, d: vec2<f32>) -> vec2<f32> {
    let a = isc_hull_row(base + 4u);
    if (kind == 0u) {
        let l = length(d);
        return select(vec2<f32>(0.0), d * (a.x / l), l > 0.0);
    }
    if (kind == 1u) {
        return vec2<f32>(isc_hull_sgn(d.x) * a.x, isc_hull_sgn(d.y) * a.y);
    }
    var best = vec2<f32>(0.0);
    var bv = -3.4e38;
    if (kind == 2u) {
        for (var i = 0u; i < n; i++) {
            let q = isc_hull_row(base + 9u + i).xy;
            if (dot(q, d) > bv) {
                bv = dot(q, d);
                best = q;
            }
        }
        return best;
    }
    for (var i = 0u; i < n; i += 3u) {
        let q = isc_hull_piece(base + 9u + i, d);
        if (dot(q, d) > bv) {
            bv = dot(q, d);
            best = q;
        }
    }
    return best;
}

// The piece at `base`: a sum's (kind 16) or any other's.
fn isc_hull_part(base: u32, d: vec3<f32>) -> vec3<f32> {
    let h = isc_hull_row(base);
    if (u32(h.x) != 16u) {
        return isc_hull_basic(base, d);
    }
    // A Minkowski sum (isc_field::hull::PartKind::Sum): after its nine rows, each term's
    // header (its pieces' count) and its pieces; the farthest of each term's pieces, summed,
    // under the sum's map.
    let m0 = isc_hull_row(base + 1u);
    let m1 = isc_hull_row(base + 2u);
    let m2 = isc_hull_row(base + 3u);
    let dl = m0.xyz * d.x + m1.xyz * d.y + m2.xyz * d.z;
    var x = vec3<f32>(0.0);
    var at = base + 9u;
    for (var t = 0u; t < u32(h.z); t++) {
        let count = u32(isc_hull_row(at).x);
        at += 1u;
        var best = vec3<f32>(0.0);
        var bv = -3.4e38;
        for (var i = 0u; i < count; i++) {
            let q = isc_hull_basic(at, dl);
            if (dot(q, dl) > bv) {
                bv = dot(q, dl);
                best = q;
            }
            at += 9u + u32(isc_hull_row(at).y);
        }
        x += best;
    }
    return vec3<f32>(dot(m0.xyz, x) + m0.w, dot(m1.xyz, x) + m1.w, dot(m2.xyz, x) + m2.w);
}

// The piece at `base` (its header row: kind, extra rows) at its farthest along d, in the
// hull's frame (isc_field::hull::Part::support), for every kind but a sum.
fn isc_hull_basic(base: u32, d: vec3<f32>) -> vec3<f32> {
    let h = isc_hull_row(base);
    let kind = u32(h.x);
    let n = u32(h.y);
    let m0 = isc_hull_row(base + 1u);
    let m1 = isc_hull_row(base + 2u);
    let m2 = isc_hull_row(base + 3u);
    let a = isc_hull_row(base + 4u);
    // The direction in the piece's frame: the map's transpose.
    let dl = m0.xyz * d.x + m1.xyz * d.y + m2.xyz * d.z;
    var x = vec3<f32>(0.0);
    if (kind == 0u) {
        let l = length(dl);
        x = select(vec3<f32>(0.0), dl * (a.x / l), l > 0.0);
    } else if (kind == 1u) {
        x = vec3<f32>(isc_hull_sgn(dl.x) * a.x, isc_hull_sgn(dl.y) * a.y, isc_hull_sgn(dl.z) * a.z);
    } else if (kind == 2u) {
        let dr = length(dl.xy);
        let u = select(vec2<f32>(1.0, 0.0), dl.xy / dr, dr > 0.0);
        if (a.y * dr >= a.z * dr + a.x * dl.z) {
            x = vec3<f32>(a.y * u, 0.0);
        } else {
            x = vec3<f32>(a.z * u, a.x);
        }
    } else if (kind == 3u) {
        var bv = -3.4e38;
        for (var i = 0u; i < n; i++) {
            let q = isc_hull_row(base + 9u + i).xyz;
            if (dot(q, dl) > bv) {
                bv = dot(q, dl);
                x = q;
            }
        }
    } else if (kind < 8u) {
        x = vec3<f32>(isc_hull_plane(kind - 4u, base, n, dl.xy), 0.0);
    } else {
        // Revolved: a meridian point (rho, z) reaches rho k + z d_z at its best angle u.
        let w0 = isc_hull_row(base + 7u);
        let w1 = isc_hull_row(base + 8u);
        let dr = length(dl.xy);
        var k = dr;
        var u = select(vec2<f32>(1.0, 0.0), dl.xy / dr, dr > 0.0);
        if (w1.x > 0.5 && !(dr > 0.0 && isc_wedge_side(dl.xy, w0, w1.y > 0.5) <= 0.0)) {
            let ka = dot(w0.xy, dl.xy);
            let kb = dot(w0.zw, dl.xy);
            k = max(ka, kb);
            u = select(w0.zw, w0.xy, ka >= kb);
        }
        let q0 = isc_hull_row(base + 5u);
        let q1 = isc_hull_row(base + 6u);
        let md = vec2<f32>(k, dl.z);
        let ml = vec2<f32>(q0.x * md.x + q1.x * md.y, q0.y * md.x + q1.y * md.y);
        let s = isc_hull_plane(kind - 8u, base, n, ml);
        let q = vec2<f32>(q0.x * s.x + q0.y * s.y + q0.z, q1.x * s.x + q1.y * s.y + q1.z);
        x = vec3<f32>(q.x * u, q.y);
    }
    return vec3<f32>(dot(m0.xyz, x) + m0.w, dot(m1.xyz, x) + m1.w, dot(m2.xyz, x) + m2.w);
}

// The hull's support point along d: the farthest of its pieces'.
fn isc_hull_support(first: u32, parts: u32, d: vec3<f32>) -> vec3<f32> {
    var best = vec3<f32>(0.0);
    var bv = -3.4e38;
    var base = first;
    for (var i = 0u; i < parts; i++) {
        let x = isc_hull_part(base, d);
        if (dot(x, d) > bv) {
            bv = dot(x, d);
            best = x;
        }
        base += 9u + u32(isc_hull_row(base).y);
    }
    return best;
}

// The cube of directions' faces: axis, then two directions across it.
fn isc_hull_axes(f: u32) -> mat3x3<f32> {
    switch f {
        case 0u: { return mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0)); }
        case 1u: { return mat3x3<f32>(vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0)); }
        case 2u: { return mat3x3<f32>(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0)); }
        case 3u: { return mat3x3<f32>(vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0)); }
        case 4u: { return mat3x3<f32>(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0)); }
        default: { return mat3x3<f32>(vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0)); }
    }
}

fn isc_hull_dir(f: u32, u: f32, v: f32) -> vec3<f32> {
    let b = isc_hull_axes(f);
    return normalize(b[0] + b[1] * u + b[2] * v);
}

// Every field of the patch at (u, v) clamped into it, as (L_j / N).
struct IscHullRead {
    f: array<f32, 5>,
};

fn isc_hull_read(l: array<vec3<f32>, 5>, k: u32, b: vec4<f32>, u0: f32, v0: f32) -> IscHullRead {
    let u = select(clamp(u0, b.x, b.y), b.x, u0 != u0);
    let v = select(clamp(v0, b.z, b.w), b.z, v0 != v0);
    let n = inverseSqrt(1.0 + u * u + v * v);
    var r: IscHullRead;
    for (var j = 0u; j < 5u; j++) {
        r.f[j] = select(3.4e38, (l[j].x + l[j].y * u + l[j].z * v) * n, j < k);
    }
    return r;
}

fn isc_hull_least(r: IscHullRead) -> f32 {
    return min(min(min(r.f[0], r.f[1]), min(r.f[2], r.f[3])), r.f[4]);
}

// The best of (p + q t) / sqrt(r + 2 s t + w t^2) over t (isc_field::hull::ceiling).
fn isc_hull_crit(p: f32, q: f32, r: f32, s: f32, w: f32) -> f32 {
    let den = q * s - p * w;
    return select((p * s - q * r) / den, 0.0, den == 0.0);
}

// Smooth point s of the square b for the fields l: the corners, then for each field its
// peak and its best point along each edge, as (u, v, 1), or z 0 where there is none.
fn isc_hull_smooth(l: array<vec3<f32>, 5>, b: vec4<f32>, s: u32) -> vec3<f32> {
    if (s < 4u) {
        return vec3<f32>(select(b.x, b.y, s == 1u || s == 2u), select(b.z, b.w, s >= 2u), 1.0);
    }
    let c = l[(s - 4u) / 5u];
    let e = (s - 4u) % 5u;
    if (e == 0u) {
        return select(vec3<f32>(0.0), vec3<f32>(c.y / c.x, c.z / c.x, 1.0), c.x > 0.0);
    }
    if (e < 3u) {
        let u = select(b.x, b.y, e == 2u);
        return vec3<f32>(u, isc_hull_crit(c.x + c.y * u, c.z, 1.0 + u * u, 0.0, 1.0), 1.0);
    }
    let v = select(b.z, b.w, e == 4u);
    return vec3<f32>(isc_hull_crit(c.x + c.z * v, c.y, 1.0 + v * v, 0.0, 1.0), v, 1.0);
}

// The ceiling on g over the square b = (u0, u1, v0, v1) of face f from the half-space
// fields n . a_j (isc_field::hull::ceiling): each field's own maximum, then ties of two
// and three with their rounding allowance, never above the bounds the fewer give.
fn isc_hull_ceiling(f: u32, b: vec4<f32>, a: array<vec3<f32>, 5>, k: u32, enough: f32) -> f32 {
    let ax = isc_hull_axes(f);
    var l: array<vec3<f32>, 5>;
    var scale = 0.0;
    var lmax = 0.0;
    for (var j = 0u; j < 5u; j++) {
        if (j < k) {
            l[j] = vec3<f32>(dot(a[j], ax[0]), dot(a[j], ax[1]), dot(a[j], ax[2]));
            scale = max(scale, length(a[j]));
            lmax = max(lmax, abs(l[j].x) + abs(l[j].y) + abs(l[j].z));
        }
    }
    let margin = 16.0 * ISC_HULL_EPS * scale;
    var best = -3.4e38;
    var one = array<f32, 5>(-3.4e38, -3.4e38, -3.4e38, -3.4e38, -3.4e38);
    // Smooth points: the corners, each field's peak and its best point along each edge.
    for (var s = 0u; s < 4u + 5u * k; s++) {
        let q = isc_hull_smooth(l, b, s);
        if (q.z == 0.0) {
            continue;
        }
        let r = isc_hull_read(l, k, b, q.x, q.y);
        best = max(best, isc_hull_least(r));
        for (var j = 0u; j < k; j++) {
            one[j] = max(one[j], r.f[j]);
        }
    }
    var first = 3.4e38;
    for (var j = 0u; j < k; j++) {
        one[j] += margin;
        first = min(first, one[j]);
    }
    if (first <= enough) {
        return first;
    }
    let slope = 2.0 * lmax;
    let err = 8.0 * ISC_HULL_EPS * lmax;
    var two: array<f32, 25>;
    for (var i = 0u; i < k; i++) {
        for (var j = i + 1u; j < k; j++) {
            let c = l[i];
            let t = l[i] - l[j];
            let tt = t.y * t.y + t.z * t.z;
            let cap = min(one[i], one[j]);
            var pair = -3.4e38;
            // The pair's min at the smooth points.
            for (var s = 0u; s < 4u + 5u * k; s++) {
                let q = isc_hull_smooth(l, b, s);
                if (q.z == 0.0) {
                    continue;
                }
                let r = isc_hull_read(l, k, b, q.x, q.y);
                pair = max(pair, min(r.f[i], r.f[j]));
            }
            if (tt > 0.0) {
                let tl = sqrt(tt);
                let pu = -t.x * t.y / tt;
                let pv = -t.x * t.z / tt;
                let du = -t.z / tl;
                let dv = t.y / tl;
                let sv = isc_hull_crit(c.x + c.y * pu + c.z * pv, c.y * du + c.z * dv, 1.0 + pu * pu + pv * pv, pu * du + pv * dv, 1.0);
                for (var e = 0u; e < 5u; e++) {
                    var u = pu + sv * du;
                    var v = pv + sv * dv;
                    var w = tl;
                    if (e == 1u || e == 2u) {
                        if (t.z == 0.0) {
                            continue;
                        }
                        u = select(b.x, b.y, e == 2u);
                        v = -(t.x + t.y * u) / t.z;
                        w = abs(t.z);
                    } else if (e >= 3u) {
                        if (t.y == 0.0) {
                            continue;
                        }
                        v = select(b.z, b.w, e == 4u);
                        u = -(t.x + t.z * v) / t.y;
                        w = abs(t.y);
                    }
                    let r = isc_hull_read(l, k, b, u, v);
                    let allow = slope * err * (1.0 + min(abs(u), 1e3) + min(abs(v), 1e3)) / w;
                    pair = max(pair, min(min(r.f[i], r.f[j]) + allow, cap));
                    best = max(best, min(isc_hull_least(r) + allow, cap));
                }
            }
            two[i * 5u + j] = min(pair, cap) + margin;
        }
    }
    for (var i = 0u; i < k; i++) {
        for (var j = i + 1u; j < k; j++) {
            for (var m = j + 1u; m < k; m++) {
                let t = l[i] - l[j];
                let h = l[i] - l[m];
                let det = t.y * h.z - t.z * h.y;
                if (det != 0.0) {
                    let u = (t.z * h.x - t.x * h.z) / det;
                    let v = (t.x * h.y - t.y * h.x) / det;
                    let w = sqrt(t.y * t.y + t.z * t.z) + sqrt(h.y * h.y + h.z * h.z);
                    let allow = slope * err * (1.0 + min(abs(u), 1e3) + min(abs(v), 1e3)) * w / abs(det);
                    let cap = min(two[i * 5u + j], min(two[i * 5u + m], two[j * 5u + m]));
                    best = max(best, min(isc_hull_least(isc_hull_read(l, k, b, u, v)) + allow, cap));
                }
            }
        }
    }
    return best + margin;
}

// The same on the arc [b.x, b.y] of the circle (a 2D hull): three fields at most two of
// which tie at a time (isc_field::hull::ceiling2).
fn isc_hull_ceiling2(b: vec4<f32>, a: array<vec3<f32>, 5>, k: u32, enough: f32) -> f32 {
    let half = 0.5 * (b.y - b.x);
    let mid = 0.5 * (b.x + b.y);
    var scale = 0.0;
    for (var j = 0u; j < k; j++) {
        scale = max(scale, length(a[j]));
    }
    let margin = 16.0 * ISC_HULL_EPS * scale;
    // n . a over the arc: a's own angle if it is on the arc, else the nearer end.
    var peak: array<f32, 5>;
    var at: array<f32, 5>;
    for (var j = 0u; j < k; j++) {
        let t = atan2(a[j].y, a[j].x);
        let tau = 6.283185307179586;
        let off = t - mid - tau * round((t - mid) / tau);
        at[j] = mid + clamp(off, -half, half);
        peak[j] = dot(vec2<f32>(cos(at[j]), sin(at[j])), a[j].xy) + margin;
    }
    var best = 3.4e38;
    for (var j = 0u; j < k; j++) {
        best = min(best, peak[j]);
    }
    if (best <= enough) {
        return best;
    }
    for (var i = 0u; i < k; i++) {
        for (var j = i + 1u; j < k; j++) {
            var v = -3.4e38;
            for (var e = 0u; e < 4u; e++) {
                let t = select(select(select(at[j], at[i], e == 0u), b.x, e == 2u), b.y, e == 3u);
                let n = vec2<f32>(cos(t), sin(t));
                v = max(v, min(dot(n, a[i].xy), dot(n, a[j].xy)));
            }
            let m = a[i].xy - a[j].xy;
            let pl = length(m);
            if (pl > 0.0) {
                let allow = 16.0 * ISC_HULL_EPS * scale * scale / pl;
                let t0 = atan2(m.x, -m.y);
                for (var e = 0u; e < 2u; e++) {
                    let t = t0 + select(0.0, 3.141592653589793, e == 1u);
                    let tau = 6.283185307179586;
                    let off = t - mid - tau * round((t - mid) / tau);
                    if (abs(off) <= half * (1.0 + 1e-5)) {
                        let n = vec2<f32>(cos(t), sin(t));
                        v = max(v, min(min(dot(n, a[i].xy), dot(n, a[j].xy)) + allow, min(peak[i], peak[j])));
                    }
                }
            }
            best = min(best, v + margin);
        }
    }
    return best;
}

// The fields of a patch's support points (isc_field::hull::fields): two whose points are
// within `close` merge, the one higher at the center dropped.
fn isc_hull_fields(a: ptr<function, array<vec3<f32>, 5>>, k: u32, c: vec3<f32>, theta: f32) -> u32 {
    var scale = 0.0;
    for (var j = 0u; j < k; j++) {
        scale = max(scale, length((*a)[j]));
    }
    let close = scale * sqrt(16.0 * ISC_HULL_EPS / max(theta, 1e-30));
    var n = 0u;
    for (var j = 0u; j < k; j++) {
        let x = (*a)[j];
        var merged = false;
        for (var i = 0u; i < n; i++) {
            if (!merged && length(x - (*a)[i]) < close) {
                if (dot(x, c) < dot((*a)[i], c)) {
                    (*a)[i] = x;
                }
                merged = true;
            }
        }
        if (!merged) {
            (*a)[n] = x;
            n += 1u;
        }
    }
    return n;
}

// One half-space field L / N, L = c.x + c.y u + c.z v, at (u, v) clamped into the square b.
fn isc_hull_fval(c: vec3<f32>, b: vec4<f32>, u0: f32, v0: f32) -> f32 {
    let u = select(clamp(u0, b.x, b.y), b.x, u0 != u0);
    let v = select(clamp(v0, b.z, b.w), b.z, v0 != v0);
    return (c.x + c.y * u + c.z * v) * inverseSqrt(1.0 + u * u + v * v);
}

// One field's maximum over the square b: at its own candidates (the corners, its peak, its
// best point along each edge). Straight-line code on one vec3, so it stays in registers.
fn isc_hull_fmax(c: vec3<f32>, b: vec4<f32>) -> f32 {
    var m = max(max(isc_hull_fval(c, b, b.x, b.z), isc_hull_fval(c, b, b.y, b.z)), max(isc_hull_fval(c, b, b.y, b.w), isc_hull_fval(c, b, b.x, b.w)));
    if (c.x > 0.0) {
        m = max(m, isc_hull_fval(c, b, c.y / c.x, c.z / c.x));
    }
    m = max(m, isc_hull_fval(c, b, b.x, isc_hull_crit(c.x + c.y * b.x, c.z, 1.0 + b.x * b.x, 0.0, 1.0)));
    m = max(m, isc_hull_fval(c, b, b.y, isc_hull_crit(c.x + c.y * b.y, c.z, 1.0 + b.y * b.y, 0.0, 1.0)));
    m = max(m, isc_hull_fval(c, b, isc_hull_crit(c.x + c.z * b.z, c.y, 1.0 + b.z * b.z, 0.0, 1.0), b.z));
    m = max(m, isc_hull_fval(c, b, isc_hull_crit(c.x + c.z * b.w, c.y, 1.0 + b.w * b.w, 0.0, 1.0), b.w));
    return m;
}

// n . a's maximum over the arc [b.x, b.y] (in the plane): at a's own angle if on the arc, else
// the nearer end.
fn isc_hull_amax(a: vec3<f32>, b: vec4<f32>) -> f32 {
    let half = 0.5 * (b.y - b.x);
    let mid = 0.5 * (b.x + b.y);
    let tau = 6.283185307179586;
    let t = atan2(a.y, a.x);
    let off = t - mid - tau * round((t - mid) / tau);
    let s = mid + clamp(off, -half, half);
    return cos(s) * a.x + sin(s) * a.y;
}

// A patch's floor (with its direction in xyz) and ceiling, given the best floor so far.
struct IscHullBound {
    floor: vec4<f32>,
    ceiling: f32,
};

// The patch b of face f (or the arc b, in the plane): the support points along its center and
// corners, the floor among g there, and a ceiling. The common case, where each field's own
// maximum already settles it, is straight-line code; only where it does not are the fields
// merged and their ties solved (`isc_hull_ceiling`, `isc_hull_ceiling2`).
fn isc_hull_bound(p: vec3<f32>, first: u32, parts: u32, f: u32, b: vec4<f32>, best: f32, tol: f32, planar: bool) -> IscHullBound {
    var d0: vec3<f32>;
    var d1: vec3<f32>;
    var d2: vec3<f32>;
    var d3 = vec3<f32>(0.0);
    var d4 = vec3<f32>(0.0);
    if (planar) {
        let mid = 0.5 * (b.x + b.y);
        d0 = vec3<f32>(cos(mid), sin(mid), 0.0);
        d1 = vec3<f32>(cos(b.x), sin(b.x), 0.0);
        d2 = vec3<f32>(cos(b.y), sin(b.y), 0.0);
    } else {
        d0 = isc_hull_dir(f, 0.5 * (b.x + b.y), 0.5 * (b.z + b.w));
        d1 = isc_hull_dir(f, b.x, b.z);
        d2 = isc_hull_dir(f, b.y, b.z);
        d3 = isc_hull_dir(f, b.y, b.w);
        d4 = isc_hull_dir(f, b.x, b.w);
    }
    let a0 = p - isc_hull_support(first, parts, d0);
    let a1 = p - isc_hull_support(first, parts, d1);
    let a2 = p - isc_hull_support(first, parts, d2);
    var a3 = vec3<f32>(0.0);
    var a4 = vec3<f32>(0.0);
    var out: IscHullBound;
    out.floor = vec4<f32>(d0, dot(d0, a0));
    if (dot(d1, a1) > out.floor.w) {
        out.floor = vec4<f32>(d1, dot(d1, a1));
    }
    if (dot(d2, a2) > out.floor.w) {
        out.floor = vec4<f32>(d2, dot(d2, a2));
    }
    var scale = max(length(a0), max(length(a1), length(a2)));
    var first_ceiling = 0.0;
    if (planar) {
        first_ceiling = min(isc_hull_amax(a0, b), min(isc_hull_amax(a1, b), isc_hull_amax(a2, b)));
    } else {
        a3 = p - isc_hull_support(first, parts, d3);
        a4 = p - isc_hull_support(first, parts, d4);
        if (dot(d3, a3) > out.floor.w) {
            out.floor = vec4<f32>(d3, dot(d3, a3));
        }
        if (dot(d4, a4) > out.floor.w) {
            out.floor = vec4<f32>(d4, dot(d4, a4));
        }
        scale = max(scale, max(length(a3), length(a4)));
        let ax = isc_hull_axes(f);
        let l = mat3x3<f32>(ax[0], ax[1], ax[2]);
        let c0 = vec3<f32>(dot(a0, l[0]), dot(a0, l[1]), dot(a0, l[2]));
        let c1 = vec3<f32>(dot(a1, l[0]), dot(a1, l[1]), dot(a1, l[2]));
        let c2 = vec3<f32>(dot(a2, l[0]), dot(a2, l[1]), dot(a2, l[2]));
        let c3 = vec3<f32>(dot(a3, l[0]), dot(a3, l[1]), dot(a3, l[2]));
        let c4 = vec3<f32>(dot(a4, l[0]), dot(a4, l[1]), dot(a4, l[2]));
        first_ceiling = min(min(isc_hull_fmax(c0, b), isc_hull_fmax(c1, b)), min(min(isc_hull_fmax(c2, b), isc_hull_fmax(c3, b)), isc_hull_fmax(c4, b)));
    }
    first_ceiling += 16.0 * ISC_HULL_EPS * scale;
    let enough = max(best, out.floor.w) + tol;
    if (first_ceiling <= enough) {
        out.ceiling = first_ceiling;
        return out;
    }
    // The fields' ties: merged first, as on the CPU (`isc_field::hull::fields`).
    var a = array<vec3<f32>, 5>(a0, a1, a2, a3, a4);
    var theta = 0.5 * (b.y - b.x);
    if (!planar) {
        theta = 2.0 * asin(min(0.5 * max(max(length(d1 - d0), length(d2 - d0)), max(length(d3 - d0), length(d4 - d0))), 1.0));
    }
    let n = isc_hull_fields(&a, select(5u, 3u, planar), d0, theta);
    if (planar) {
        out.ceiling = min(first_ceiling, isc_hull_ceiling2(b, a, n, enough));
    } else {
        out.ceiling = min(first_ceiling, isc_hull_ceiling(f, b, a, n, enough));
    }
    return out;
}

// A patch as one word: face (3 bits), level (5), and its row and column on that level (12
// each); in the plane, level (5) and the arc's number (27).
fn isc_hull_patch(id: u32, planar: bool) -> vec4<f32> {
    let level = (id >> 24u) & 31u;
    let k = f32(1u << level);
    if (planar) {
        let w = 6.283185307179586 / (4.0 * k);
        let i = f32(id & 0xffffffu);
        return vec4<f32>(i * w, (i + 1.0) * w, 0.0, 0.0);
    }
    let w = 2.0 / k;
    let i = f32((id >> 12u) & 4095u);
    let j = f32(id & 4095u);
    return vec4<f32>(-1.0 + i * w, -1.0 + (i + 1.0) * w, -1.0 + j * w, -1.0 + (j + 1.0) * w);
}

// The hull's field at p to `tol` (absolute), and only until it is proven beyond `band`
// (isc_field::hull::Convex::sd_within): `parts` pieces from row `first`, its size, and whether
// it is a 2D hull read in the plane (p.z = 0). Depth first, the highest ceiling first, on a
// stack of words; the work is capped (`ISC_HULL_SPLITS`), past which the bracket so far is
// used, a bound on the right side.
fn isc_hull_within(p: vec3<f32>, first: u32, parts: u32, scale: f32, planar: bool, tol_in: f32, band: f32) -> f32 {
    // Single precision cannot settle a bracket much under this.
    let tol = max(tol_in, 2e-6 * scale);
    var ids: array<u32, ISC_HULL_STACK>;
    var tops: array<f32, ISC_HULL_STACK>;
    var sp = 0u;
    var floor = -3.4e38;
    var closed = -3.4e38;
    let roots = select(6u, 4u, planar);
    for (var i = 0u; i < roots; i++) {
        // Level 0: a whole face (its row and column 0), or a quarter of the circle.
        let id = select(i << 29u, i, planar);
        let r = isc_hull_bound(p, first, parts, i, isc_hull_patch(id, planar), floor, tol, planar);
        floor = max(floor, r.floor.w);
        ids[sp] = id;
        tops[sp] = r.ceiling;
        sp += 1u;
    }
    var splits = 0u;
    loop {
        if (sp == 0u) {
            break;
        }
        sp -= 1u;
        let id = ids[sp];
        let c = tops[sp];
        if (c <= floor + tol || floor > band || c < -band) {
            closed = max(closed, c);
            continue;
        }
        let level = (id >> 24u) & 31u;
        if (level >= 12u || sp + 4u > ISC_HULL_STACK || splits >= ISC_HULL_SPLITS) {
            // Too fine to split, or the work is spent: its ceiling stands.
            closed = max(closed, c);
            continue;
        }
        splits += 1u;
        let f = id >> 29u;
        var kid: array<u32, 4>;
        var kc: array<f32, 4>;
        var nk = 4u;
        if (planar) {
            nk = 2u;
            let i = id & 0xffffffu;
            for (var q = 0u; q < 2u; q++) {
                kid[q] = ((level + 1u) << 24u) | (2u * i + q);
            }
        } else {
            let i = (id >> 12u) & 4095u;
            let j = id & 4095u;
            for (var q = 0u; q < 4u; q++) {
                kid[q] = (f << 29u) | ((level + 1u) << 24u) | ((2u * i + (q & 1u)) << 12u) | (2u * j + (q >> 1u));
            }
        }
        for (var q = 0u; q < nk; q++) {
            let r = isc_hull_bound(p, first, parts, f, isc_hull_patch(kid[q], planar), floor, tol, planar);
            floor = max(floor, r.floor.w);
            kc[q] = r.ceiling;
        }
        // Lowest first, so the highest is on top.
        for (var q = 0u; q < nk; q++) {
            var lo = 0u;
            for (var t = 1u; t < nk - q; t++) {
                if (kc[t] < kc[lo]) {
                    lo = t;
                }
            }
            ids[sp] = kid[lo];
            tops[sp] = kc[lo];
            sp += 1u;
            kid[lo] = kid[nk - q - 1u];
            kc[lo] = kc[nk - q - 1u];
        }
    }
    let upper = max(closed, floor);
    if (floor > 0.0) {
        return floor;
    }
    return select(0.0, upper, upper < 0.0);
}

// The hull's field at p to 1e-5 of its size.
fn isc_hull(p: vec3<f32>, first: u32, parts: u32, scale: f32, planar: bool) -> f32 {
    return isc_hull_within(p, first, parts, scale, planar, 1e-5 * scale, 3.4e38);
}
