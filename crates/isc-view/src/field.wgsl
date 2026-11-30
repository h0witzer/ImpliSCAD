// The model's field on the GPU: its shapes (`isc_tape::Shape`, packed by bake.rs) and one
// interpreter for tapes of them (instructions of four words: code, a, b, constant bits).
// Shared by the bake (bake.wgsl), which reads bricks' tapes from a batch, and the caster
// (caster.wgsl), which reads the tape each brick was baked from to finish its hits on the
// exact field. Each declares REGS, the registers a tape may use (bake.rs `REGS`), and binds:
//   4 `shapes`, 5 `tables`, 6 `tape` (the instructions `field` reads).
//
// An instruction is (code | register written << 8, a, b, constant bits), its operands a and
// b registers: the tapes are given registers when packed (bake.rs `pack_tape`), each value's
// freed after its last use, so a tape of 64 instructions needs a handful, and the array
// below stays small (an array indexed at run time is kept in slow memory on many GPUs, and
// a large one slows the whole shader).

struct Shape {
    // The map's rows (xyz) and translation (w).
    m0: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
    // The kind's numbers: sphere r; cuboid half sides; frustum h, r1, r2; slab h; circle r;
    // rectangle half sides; how many segments, quadratics, cubics and arcs an outline has.
    a: vec4<f32>,
    // A plane shape's 2D map: rows (m00, m01, t0) and (m10, m11, t1); p0.w its divisor.
    p0: vec4<f32>,
    p1: vec4<f32>,
    // x kind, y lift (0 x y, 1 rho z, 2 a twisted or scaled extrusion's pulled-back point,
    // 3 a helical sweep's profile), z first table entry, w table entries.
    k: vec4<u32>,
    // x the shape's divisor; an outline's ellipses in y, and z 1 for the even-odd rule; w a
    // helical sweep's hull margin.
    d: vec4<f32>,
    // A twisted extrusion's lift: l0 (h, twist in radians, top scale x, y), l1 (its
    // Lipschitz constant, C's radii at the bottom and the top). A wedge's directions lo
    // (l0.xy) and hi (l0.zw), and a.x 1 for a reflex wedge. A spring (kind 10): l0 (r, wire,
    // pitch, whole turns), l1.x the remaining turn in radians. A helical sweep: l0 (pitch,
    // whole turns, remainder, eps), l1 (rho_min, rho_max, zlo, zhi) (isc_field::helix).
    l0: vec4<f32>,
    l1: vec4<f32>,
};

@group(0) @binding(4) var<storage, read> shapes: array<Shape>;
// Polygon edges (a.xy, b.xy), triangle corners (xyz) and outline pieces (a segment one row,
// a quadratic or cubic two, an arc or ellipse four: isc_wgsl::outline_rows), by the
// shapes' table ranges.
@group(0) @binding(5) var<storage, read> tables: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> tape: array<vec4<u32>>;

fn box3(p: vec3<f32>, h: vec3<f32>) -> f32 {
    let q = abs(p) - h;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn rect(p: vec2<f32>, h: vec2<f32>) -> f32 {
    let q = abs(p) - h;
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0);
}

// A frustum about +z from z = -hh (radius r1) to z = hh (r2) (Quilez's capped cone).
fn frustum(p: vec3<f32>, hh: f32, r1: f32, r2: f32) -> f32 {
    let q = vec2<f32>(length(p.xy), p.z);
    let k1 = vec2<f32>(r2, hh);
    let k2 = vec2<f32>(r2 - r1, 2.0 * hh);
    let ca = vec2<f32>(q.x - min(q.x, select(r2, r1, q.y < 0.0)), abs(q.y) - hh);
    let cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / dot(k2, k2), 0.0, 1.0);
    let s = select(1.0, -1.0, cb.x < 0.0 && ca.y < 0.0);
    return s * sqrt(min(dot(ca, ca), dot(cb, cb)));
}

// The hull of two balls, of radius r1 about the origin and r2 about (0, 0, h)
// (isc_field::hull::round_cone).
fn round_cone(p: vec3<f32>, h: f32, r1: f32, r2: f32) -> f32 {
    let b = (r1 - r2) / h;
    let a = sqrt(max(1.0 - b * b, 0.0));
    let rho = length(p.xy);
    let k = a * p.z - b * rho;
    if (k < 0.0) {
        return length(vec2<f32>(rho, p.z)) - r1;
    }
    if (k > a * h) {
        return length(vec2<f32>(rho, p.z - h)) - r2;
    }
    return a * rho + b * p.z - r1;
}

// The unit direction with these octahedral coordinates (isc_tape::oct_decode).
fn oct(e: vec2<f32>) -> vec3<f32> {
    let z = 1.0 - abs(e.x) - abs(e.y);
    let t = max(-z, 0.0);
    return normalize(vec3<f32>(select(e.x + t, e.x - t, e.x >= 0.0), select(e.y + t, e.y - t, e.y >= 0.0), z));
}

fn extrude(d: f32, wz: f32) -> f32 {
    return min(max(d, wz), 0.0) + length(max(vec2<f32>(d, wz), vec2<f32>(0.0)));
}

fn seg2(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let ab = b - a;
    let l2 = dot(ab, ab);
    var t = 0.0;
    if (l2 > 0.0) {
        t = clamp(dot(p - a, ab) / l2, 0.0, 1.0);
    }
    return length(p - a - ab * t);
}

// Even-odd edges: the distance to the nearest, negative inside.
fn edges(p: vec2<f32>, first: u32, n: u32) -> f32 {
    var d = 1.0e30;
    var inside = false;
    for (var i = 0u; i < n; i++) {
        let e = tables[first + i];
        d = min(d, seg2(p, e.xy, e.zw));
        if ((e.y > p.y) != (e.w > p.y)) {
            let x = e.x + (p.y - e.y) / (e.w - e.y) * (e.z - e.x);
            if (p.x < x) {
                inside = !inside;
            }
        }
    }
    return select(d, -d, inside);
}

// An outline: the distance to the nearest piece, negative where the signed crossings of
// the ray toward +x do not sum to zero (the nonzero rule), or are odd (`even_odd`). The
// curve functions are isc_wgsl's (outline.wgsl), put before this shader (bake.rs
// `field_wgsl`).
fn outline(p: vec2<f32>, first: u32, nl: u32, nq: u32, nc: u32, na: u32, ne: u32, even_odd: bool) -> f32 {
    var d = 1.0e30;
    var crossings = 0;
    for (var i = 0u; i < nl; i++) {
        let e = tables[first + i];
        d = min(d, seg2(p, e.xy, e.zw));
        crossings += isc_line_cross(p, e.xy, e.zw);
    }
    let q = first + nl;
    for (var i = 0u; i < nq; i++) {
        let r0 = tables[q + 2u * i];
        let r1 = tables[q + 2u * i + 1u];
        d = isc_quad_near(p, r0.xy, r0.zw, r1.xy, d);
        crossings += isc_quad_cross(p, r0.xy, r0.zw, r1.xy);
    }
    let c = q + 2u * nq;
    for (var i = 0u; i < nc; i++) {
        let r0 = tables[c + 2u * i];
        let r1 = tables[c + 2u * i + 1u];
        d = isc_cubic_near(p, r0.xy, r0.zw, r1.xy, r1.zw, d);
        crossings += isc_cubic_cross(p, r0.xy, r0.zw, r1.xy, r1.zw);
    }
    let a = c + 2u * nc;
    for (var i = 0u; i < na; i++) {
        let r0 = tables[a + 4u * i];
        let r1 = tables[a + 4u * i + 1u];
        let r2 = tables[a + 4u * i + 2u];
        let r3 = tables[a + 4u * i + 3u];
        d = isc_arc_near(p, r0, r1, r2, r3, d);
        crossings += isc_conic_cross(p, r0, r1, r2, r3);
    }
    let e = a + 4u * na;
    for (var i = 0u; i < ne; i++) {
        let r0 = tables[e + 4u * i];
        let r1 = tables[e + 4u * i + 1u];
        let r2 = tables[e + 4u * i + 2u];
        let r3 = tables[e + 4u * i + 3u];
        d = isc_ellipse_near(p, r0, r1, r2, r3, d);
        crossings += isc_conic_cross(p, r0, r1, r2, r3);
    }
    var filled = crossings != 0;
    if (even_odd) {
        filled = (crossings & 1) != 0;
    }
    return select(d, -d, filled);
}

fn tri_closest(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return a; }
    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { return b; }
    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { return a + ab * (d1 / (d1 - d3)); }
    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return c; }
    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { return a + ac * (d2 / (d2 - d6)); }
    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let den = 1.0 / (va + vb + vc);
    return a + ab * (vb * den) + ac * (vc * den);
}

fn solid_angle(p: vec3<f32>, a0: vec3<f32>, b0: vec3<f32>, c0: vec3<f32>) -> f32 {
    let a = a0 - p;
    let b = b0 - p;
    let c = c0 - p;
    let la = length(a);
    let lb = length(b);
    let lc = length(c);
    let num = dot(a, cross(b, c));
    let den = la * lb * lc + dot(a, b) * lc + dot(a, c) * lb + dot(b, c) * la;
    return 2.0 * atan2(num, den);
}

// A closed mesh: the distance to the nearest triangle, signed by the winding number.
fn mesh(p: vec3<f32>, first: u32, n: u32) -> f32 {
    var d2 = 1.0e30;
    var w = 0.0;
    for (var i = 0u; i < n; i++) {
        let a = tables[first + 3u * i].xyz;
        let b = tables[first + 3u * i + 1u].xyz;
        let c = tables[first + 3u * i + 2u].xyz;
        let k = tri_closest(p, a, b, c) - p;
        d2 = min(d2, dot(k, k));
        w += solid_angle(p, a, b, c);
    }
    let d = sqrt(d2);
    return select(d, -d, abs(w / 12.566370614359172) > 0.5);
}

// A plane shape's value at l (its plane's point, before the shape's own 2D map).
fn plane_leaf(s: Shape, l: vec2<f32>) -> f32 {
    let r = vec2<f32>(dot(s.p0.xy, l) + s.p0.z, dot(s.p1.xy, l) + s.p1.z);
    var d = 0.0;
    if (s.k.x == 5u) {
        d = length(r) - s.a.x;
    } else if (s.k.x == 6u) {
        d = rect(r, s.a.xy);
    } else if (s.k.x == 8u) {
        d = outline(r, s.k.z, u32(s.a.x), u32(s.a.y), u32(s.a.z), u32(s.a.w), u32(s.d.y), s.d.z > 0.5);
    } else {
        d = edges(r, s.k.z, s.k.w);
    }
    return d / s.p0.w;
}

// A helical sweep in its frame (isc_field::helix::HelixMap::inner, as isc_wgsl writes it).
fn helix_sweep(s: Shape, q: vec3<f32>) -> f32 {
    let h0 = s.l0;
    let h1 = s.l1;
    let h = isc_helix_at(q, h0, h1, s.d.w);
    let c0 = isc_helix_cap(plane_leaf(s, h.c0.xy), h.c0.z);
    let c1 = isc_helix_cap(plane_leaf(s, h.c1.xy), h.c1.z);
    var best = min(c0, c1);
    var din = 1.0e30;
    for (var k = max(h.k0, 0); k <= h.kmax; k++) {
        let z = h.z0 - f32(k) * h0.x;
        let bd = max(h1.z - z, z - h1.w);
        if (bd >= best) {
            if (k > h.k0) {
                break;
            }
            continue;
        }
        let v = max(plane_leaf(s, vec2<f32>(h.rho, z)), bd);
        din = min(din, v);
        best = min(best, v);
    }
    for (var k = min(h.k0 - 1, h.kmax); k >= 0; k--) {
        let z = h.z0 - f32(k) * h0.x;
        let bd = max(h1.z - z, z - h1.w);
        if (bd >= best) {
            break;
        }
        let v = max(plane_leaf(s, vec2<f32>(h.rho, z)), bd);
        din = min(din, v);
        best = min(best, v);
    }
    return isc_helix_end(h, din, c0, c1, h0, h1);
}

fn shape_sd(k: u32, p: vec3<f32>) -> f32 {
    let s = shapes[k];
    let q = vec3<f32>(dot(s.m0.xyz, p) + s.m0.w, dot(s.m1.xyz, p) + s.m1.w, dot(s.m2.xyz, p) + s.m2.w);
    var v = 0.0;
    switch s.k.x {
        case 0u: {
            v = length(q) - s.a.x;
        }
        case 1u: {
            v = box3(q, s.a.xyz);
        }
        case 2u: {
            v = frustum(q - vec3<f32>(0.0, 0.0, 0.5 * s.a.x), 0.5 * s.a.x, s.a.y, s.a.z);
        }
        case 3u: {
            v = mesh(q, s.k.z, s.k.w);
        }
        case 4u: {
            v = abs(q.z - 0.5 * s.a.x) - 0.5 * s.a.x;
        }
        case 9u: {
            v = isc_wedge_side(q.xy, s.l0, s.a.x > 0.5);
        }
        case 10u: {
            v = isc_spring(q, s.l0, s.l1.x);
        }
        case 11u: {
            v = round_cone(q, s.a.x, s.a.y, s.a.z);
        }
        default: {
            if (s.k.y == 3u) {
                return helix_sweep(s, q) / s.d.x;
            }
            var l = q.xy;
            // A twisted extrusion's factor sigma / L (0 at an apex): isc_tape::Lift::Twist.
            var kf = 1.0;
            if (s.k.y == 1u) {
                l = vec2<f32>(length(q.xy), q.z);
            } else if (s.k.y == 2u) {
                let u = isc_twist_pull(q, s.l0, s.l1.yz);
                l = u.xy;
                kf = u.z / s.l1.x;
            }
            v = select(plane_leaf(s, l) * kf, 0.0, kf <= 0.0);
        }
    }
    return v / s.d.x;
}

fn field(first: u32, n: u32, p: vec3<f32>) -> f32 {
    var reg: array<f32, REGS>;
    var last = 0u;
    for (var i = 0u; i < n; i++) {
        let op = tape[first + i];
        var v = 0.0;
        switch op.x & 0xffu {
            case 0u: {
                v = bitcast<f32>(op.w);
            }
            case 1u: {
                v = shape_sd(op.y, p);
            }
            case 2u: {
                v = min(reg[op.y], reg[op.z]);
            }
            case 3u: {
                v = max(reg[op.y], reg[op.z]);
            }
            case 4u: {
                v = -reg[op.y];
            }
            case 5u: {
                v = extrude(reg[op.y], reg[op.z]);
            }
            case 7u: {
                // A hull's half-space (isc_tape::Op::Half): n . p - d.
                v = dot(oct(vec2<f32>(bitcast<f32>(op.y), bitcast<f32>(op.z))), p) - bitcast<f32>(op.w);
            }
            default: {
                // A partial revolve's choice: the wedge's side in w.
                v = select(reg[op.z], reg[op.y], reg[op.w] <= 0.0);
            }
        }
        last = op.x >> 8u;
        reg[last] = v;
    }
    return reg[last];
}
