// Bricks read on the GPU from their own tapes (M2 step 3, docs/ROADMAP.md).
//
// One fixed interpreter for every model: shapes are records (`isc_tape::Shape`), tapes are
// instructions of four words (code, a, b, constant bits), and a workgroup reads one brick,
// its threads two nodes at a time, all of them walking the brick's tape in step. Values are
// packed as the cache stores them (cache.rs): F over the clamp in 16 bits, never zero, two
// to a word; a node within `resolve` of zero is marked 0x8000 for the CPU to read again in
// double precision (single precision may have its sign wrong there).

struct Shape {
    // The map's rows (xyz) and translation (w).
    m0: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
    // The kind's numbers: sphere r; cuboid half sides; frustum h, r1, r2; slab h; circle r;
    // rectangle half sides.
    a: vec4<f32>,
    // A plane shape's 2D map: rows (m00, m01, t0) and (m10, m11, t1); p0.w its divisor.
    p0: vec4<f32>,
    p1: vec4<f32>,
    // x kind, y lift (0 x y, 1 rho z), z first table entry, w table entries.
    k: vec4<u32>,
    // x the shape's divisor.
    d: vec4<f32>,
};

struct Brick {
    // First node (xyz) and cell side (w).
    o: vec4<f32>,
    // x first instruction, y instructions, z the atlas slot its values go to.
    t: vec4<u32>,
};

struct Params {
    clamp: f32,
    resolve: f32,
    bricks: u32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> shapes: array<Shape>;
// Polygon edges (a.xy, b.xy) and triangle corners (xyz), by the shapes' table ranges.
@group(0) @binding(1) var<storage, read> tables: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> ops: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bricks: array<Brick>;
@group(0) @binding(4) var<storage, read> params: Params;
// The atlas: WORDS words a slot.
@group(0) @binding(5) var<storage, read_write> words: array<u32>;
@group(0) @binding(6) var<storage, read_write> flags: array<u32>;
// The nodes left to the CPU: [0] how many, then (brick in the batch) * 1024 + node.
@group(0) @binding(7) var<storage, read_write> rechecks: array<atomic<u32>>;

var<workgroup> seen: atomic<u32>;

// The longest tape a brick may have here (longer ones are read on the CPU).
const REGS: u32 = 64u;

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
        default: {
            var l = q.xy;
            if (s.k.y == 1u) {
                l = vec2<f32>(length(q.xy), q.z);
            }
            let r = vec2<f32>(dot(s.p0.xy, l) + s.p0.z, dot(s.p1.xy, l) + s.p1.z);
            var d = 0.0;
            if (s.k.x == 5u) {
                d = length(r) - s.a.x;
            } else if (s.k.x == 6u) {
                d = rect(r, s.a.xy);
            } else {
                d = edges(r, s.k.z, s.k.w);
            }
            v = d / s.p0.w;
        }
    }
    return v / s.d.x;
}

fn field(first: u32, n: u32, p: vec3<f32>) -> f32 {
    var reg: array<f32, REGS>;
    for (var i = 0u; i < n; i++) {
        let op = ops[first + i];
        var v = 0.0;
        switch op.x {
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
            default: {
                v = extrude(reg[op.y], reg[op.z]);
            }
        }
        reg[i] = v;
    }
    return reg[n - 1u];
}

fn quantize(v: f32) -> u32 {
    if (!(abs(v) > params.resolve) || !(abs(v) < 1.0e29)) {
        // Within resolve of zero, or a NaN: read again on the CPU. (+-1e30 stands for
        // infinity and stores as full air or material.)
        if (abs(v) >= 1.0e29) {
            return select(0x7fffu, 0x8001u, v < 0.0);
        }
        return 0x8000u;
    }
    var q = i32(round(clamp(v / params.clamp, -1.0, 1.0) * 32767.0));
    if (q == 0) {
        q = select(1, -1, v < 0.0);
    }
    return u32(q) & 0xffffu;
}

fn seen_bits(q: u32) -> u32 {
    var b = 0u;
    if (q != 0x7fffu) { b |= 1u; }
    if (q != 0x8001u) { b |= 2u; }
    if (q == 0x8000u) { b |= 4u; }
    // At or below zero, or left to the CPU (which may make it so).
    if ((q & 0x8000u) != 0u) { b |= 8u; }
    return b;
}

fn node(b: Brick, n: u32) -> f32 {
    let c = vec3<f32>(f32(n % 9u), f32((n / 9u) % 9u), f32(n / 81u));
    return field(b.t.x, b.t.y, b.o.xyz + b.o.w * c);
}

// A node's stored value; a node left to the CPU is listed.
fn stored(b: Brick, i: u32, n: u32) -> u32 {
    let q = quantize(node(b, n));
    if (q == 0x8000u) {
        let at = atomicAdd(&rechecks[0], 1u) + 1u;
        if (at < arrayLength(&rechecks)) {
            atomicStore(&rechecks[at], i * 1024u + n);
        }
    }
    return q;
}

@compute @workgroup_size(64)
fn bake(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let i = wg.x + 65535u * wg.y;
    if (t == 0u) {
        atomicStore(&seen, 0u);
    }
    workgroupBarrier();
    if (i < params.bricks) {
        let b = bricks[i];
        var s = 0u;
        for (var w = t; w < 365u; w += 64u) {
            let lo = stored(b, i, 2u * w);
            s |= seen_bits(lo);
            var hi = 0u;
            if (2u * w + 1u < 729u) {
                hi = stored(b, i, 2u * w + 1u);
                s |= seen_bits(hi);
            }
            words[b.t.z * 365u + w] = lo | (hi << 16u);
        }
        atomicOr(&seen, s);
    }
    workgroupBarrier();
    if (t == 0u && i < params.bricks) {
        flags[i] = atomicLoad(&seen);
    }
}
