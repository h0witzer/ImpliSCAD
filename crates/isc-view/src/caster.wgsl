// The model drawn from its cached field, never meshed.
//
// Ported from ImplicitCAM's icam-sim caster (crates/icam-sim/src/cache.wgsl at 5aa4c06,
// the part's view), with the stock, the tool and the shop colors taken out. The design is
// ImplicitCAM's docs/SIM_VISUALIZATION_ENGINE.md, sections 4.4 and 4.7:
//
// The cache comes in levels around the view, each twice the cell of the one before; a ray
// is drawn from the finest level that holds it, piece by piece: each piece ends where its
// level ends or a finer one begins, all decided along the ray (in t), so no level is passed
// over. Within a level the ray walks the brick map, skipping bricks with no surface, and
// steps cell by cell through bricks with values. Inside a cell the surface is the zero of
// the trilinear interpolant of the cell's eight corner values, which along a ray is a cubic:
// read at four even points it is known exactly, split at its turning points, and the first
// span that changes sign is bisected (after Soderlund, Evans and Akenine-Moller 2022). A ray
// that enters a cell, or a level, already inside meets it there, so no ray slips between
// two cells or two levels. The light reads the cache's gradient by central differences half
// a cell either side of the hit (`lit_normal`), so it changes smoothly from cell to cell.
// An air brick that knows the air around it (SKIP) lets the ray cross the whole air cube.
//
// Every coordinate here is in the model's frame: the low corner of its box is the origin,
// which keeps single precision where the model is.
//
// ImpliSCAD's cache never stores a node's value as zero (isc-view cache.rs): a node on the
// surface is stored a step to the side the zero rule puts it on, so "<= 0 is material"
// below never draws a crack or a skin.

struct View {
    // The ray through the pixel at ndc (x, y) leaves the eye along fwd + x right + y up.
    right: vec4<f32>,
    up: vec4<f32>,
    fwd: vec4<f32>,
    eye: vec4<f32>,
    // xyz the light's direction; w a pixel's width over distance.
    light: vec4<f32>,
    // The model's color (xyz).
    base: vec4<f32>,
    // x: switches for measuring the caster, stage by stage (0 in use; see `Renderer::bench`):
    // 1 flat light (no smooth normal), 2 no hit search, 4 no in-cell solve, 8 the coarsest
    // level alone, 16 the finest level alone, 32 a picture of the work each ray does (red
    // bricks stepped, green level pieces, blue cells marched), 256 each pixel colored by the
    // level that drew it, 2048 each hit colored by its brick's cache error as the bake
    // measured it (green none; yellow 4, orange 16, red 63 64ths of a cell or more).
    flags: vec4<u32>,
    // The model frame's origin in world coordinates (xyz); w 1 where the bricks' tapes are
    // bound (6: `tape`; entry [slot] says where a slot's tape is and how long; unread here
    // now).
    origin: vec4<f32>,
};

// The registers a tape may use (field.wgsl; bake.rs `REGS`).
const REGS: u32 = 16u;

const MAX_LEVELS: u32 = 16u;

// A level: lo.xyz its first node, lo.w its cell side; dims.xyz its bricks, dims.w where its
// brick map starts in `bricks`; at.x where its bricks start in `atlas`.
struct Level {
    lo: vec4<f32>,
    dims: vec4<u32>,
    at: vec4<u32>,
};

// count.x levels, finest first.
struct Levels {
    count: vec4<u32>,
    level: array<Level, 16>,
};

@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<uniform> L: Levels;
@group(0) @binding(2) var<storage, read> bricks: array<u32>;
@group(0) @binding(3) var<storage, read> atlas: array<u32>;
// (4, 5 and 6 in field.wgsl: the model's shapes, their tables, and each slot's tape.)

const AIR: u32 = 0xffffffffu;
const SOLID: u32 = 0xfffffffeu;
// A brick this level does not have (not baked yet, or left to another level): the ray
// reads the next coarser level there.
const ABSENT: u32 = 0xfffffffdu;
// Set on a slot whose nodes are all above zero (no hit in it): crossed as air.
const POSITIVE: u32 = 0x40000000u;
// A map entry below SKIP: the slot in its low bits, POSITIVE, and in bits 24..29 how far the
// brick's cached field strays from the exact one, in 64ths of a cell (63: that or more;
// bake.wgsl measures it).
const SLOT_MASK: u32 = 0x00ffffffu;
const SKIP: u32 = 0xffff0000u;
// Words to a slot, and to its values; each cell's error class follows (cache.rs `WORDS`).
const WORDS: u32 = 429u;
const VALUE_WORDS: u32 = 365u;
const BIG: f32 = 1e30;
// Cells between FACET_PX and SMOOTH_PX pixels on screen are lit by the smooth normal
// (`lit_normal`); under half FACET_PX and past twice SMOOTH_PX by their own gradient, and
// between by a blend of the two.
const FACET_PX: f32 = 3.0;
const SMOOTH_PX: f32 = 16.0;

// The brick of the last hit `walk` returned: its slot (AIR for none) and first node.
var<private> dbg_bricks: u32;
var<private> dbg_pieces: u32;
var<private> dbg_cells: u32;
var<private> hit_slot: u32;
var<private> hit_base: vec3<f32>;
// Where `walk` met an ABSENT brick: the span [absent_from, absent_to] along the ray.
var<private> absent_from: f32;
var<private> absent_to: f32;

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

// One triangle over the whole screen.
@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    var o: VOut;
    o.clip = vec4<f32>(xy, 0.0, 1.0);
    o.ndc = xy;
    return o;
}

fn value(slot: u32, n: u32) -> f32 {
    let pair = unpack2x16snorm(atlas[(slot & SLOT_MASK) * WORDS + n / 2u]);
    return select(pair.x, pair.y, (n & 1u) == 1u);
}

// 1 / d, huge where d is zero (an axis the ray never crosses).
fn reciprocal(d: vec3<f32>) -> vec3<f32> {
    return select(1.0 / d, sign(d + vec3<f32>(1e-30)) * BIG, abs(d) < vec3<f32>(1e-12));
}

// Where the ray is inside the box: (enter, leave).
fn slab(o: vec3<f32>, inv: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> vec2<f32> {
    let a = (lo - o) * inv;
    let b = (hi - o) * inv;
    let n = min(a, b);
    let f = max(a, b);
    return vec2<f32>(max(max(n.x, n.y), n.z), min(min(f.x, f.y), f.z));
}

// The trilinear interpolant at q in the cell, bottom corners a (000, 100, 010, 110) and
// top corners b (001, 101, 011, 111).
fn tri(a: vec4<f32>, b: vec4<f32>, q: vec3<f32>) -> f32 {
    let bottom = mix(mix(a.x, a.y, q.x), mix(a.z, a.w, q.x), q.y);
    let top = mix(mix(b.x, b.y, q.x), mix(b.z, b.w, q.x), q.y);
    return mix(bottom, top, q.z);
}

fn grad(a: vec4<f32>, b: vec4<f32>, q: vec3<f32>) -> vec3<f32> {
    let gx = mix(mix(a.y - a.x, a.w - a.z, q.y), mix(b.y - b.x, b.w - b.z, q.y), q.z);
    let gy = mix(mix(a.z - a.x, a.w - a.y, q.x), mix(b.z - b.x, b.w - b.y, q.x), q.z);
    let gz = mix(mix(b.x - a.x, b.y - a.y, q.x), mix(b.z - a.z, b.w - a.w, q.x), q.y);
    return vec3<f32>(gx, gy, gz);
}

fn cubic(c: vec4<f32>, u: f32) -> f32 {
    return ((c.w * u + c.z) * u + c.y) * u + c.x;
}

// The first u in [0, 1] where the interpolant along q0 + u dq reaches zero, or -1.
fn cell_hit(a: vec4<f32>, b: vec4<f32>, q0: vec3<f32>, dq: vec3<f32>) -> f32 {
    let f0 = tri(a, b, q0);
    if (f0 <= 0.0) {
        return 0.0;
    }
    let f1 = tri(a, b, q0 + dq / 3.0);
    let f2 = tri(a, b, q0 + dq * (2.0 / 3.0));
    let f3 = tri(a, b, q0 + dq);
    // The cubic through the four, in x = 3u, then in u.
    let d1 = f1 - f0;
    let d2 = f2 - 2.0 * f1 + f0;
    let d3 = f3 - 3.0 * f2 + 3.0 * f1 - f0;
    let c = vec4<f32>(f0, 3.0 * (d1 - 0.5 * d2 + d3 / 3.0), 9.0 * (0.5 * d2 - 0.5 * d3), 27.0 * d3 / 6.0);
    // Turning points: 3 c3 u^2 + 2 c2 u + c1 = 0, solved in the form that does not cancel
    // when the cubic is nearly a parabola. The span's middle is cut too, so every piece is
    // monotone and short.
    var r1 = 0.5;
    var r2 = 0.5;
    let qa = 3.0 * c.w;
    let qb = 2.0 * c.z;
    let disc = qb * qb - 4.0 * qa * c.y;
    if (disc >= 0.0) {
        let q = -0.5 * (qb + select(-1.0, 1.0, qb >= 0.0) * sqrt(disc));
        if (abs(qa) > 1e-20) {
            r1 = q / qa;
        }
        if (abs(q) > 1e-20) {
            r2 = c.y / q;
        }
    }
    let x = clamp(min(r1, r2), 0.0, 1.0);
    let y = clamp(max(r1, r2), 0.0, 1.0);
    // The span's ends in order, the middle (0.5) among them, written out: a small array
    // indexed in a loop is kept in slow local memory on some GPUs.
    var a1 = x;
    var a2 = y;
    var a3 = 0.5;
    if (0.5 < x) {
        a1 = 0.5;
        a2 = x;
        a3 = y;
    } else if (0.5 < y) {
        a2 = 0.5;
        a3 = y;
    }
    var r = span_root(c, 0.0, a1);
    if (r < 0.0) {
        r = span_root(c, a1, a2);
    }
    if (r < 0.0) {
        r = span_root(c, a2, a3);
    }
    if (r < 0.0) {
        r = span_root(c, a3, 1.0);
    }
    return r;
}

// The first zero of the cubic c in the span [lo, hi] where it is positive at lo, when it
// is not positive at hi; else -1. The span is monotone: ten halvings bracket the zero to a
// thousandth of the span, and the line through the bracket's ends finds it to about a
// millionth (the cubic is smooth, its error the square of the bracket).
fn span_root(c: vec4<f32>, lo_in: f32, hi_in: f32) -> f32 {
    if (hi_in <= lo_in || cubic(c, hi_in) > 0.0) {
        return -1.0;
    }
    var lo = lo_in;
    var hi = hi_in;
    for (var it = 0; it < 10; it++) {
        let m = 0.5 * (lo + hi);
        if (cubic(c, m) > 0.0) {
            lo = m;
        } else {
            hi = m;
        }
    }
    let fl = cubic(c, lo);
    let fh = cubic(c, hi);
    return clamp(lo + (hi - lo) * fl / max(fl - fh, 1e-30), lo, hi);
}

// Within the brick `slot` whose first node is `base`, cells of side h, the first hit along
// the ray between t_in and t_out: (t, normal), t < 0 when none.
fn march(slot: u32, base: vec3<f32>, h: f32, o: vec3<f32>, d: vec3<f32>, inv: vec3<f32>, t_in: f32, t_out: f32) -> vec4<f32> {
    let p = o + d * t_in;
    var c = vec3<i32>(clamp(floor((p - base) / h), vec3<f32>(0.0), vec3<f32>(7.0)));
    let stp = vec3<i32>(sign(d));
    var tmax = (base + (vec3<f32>(c) + select(vec3<f32>(0.0), vec3<f32>(1.0), d > vec3<f32>(0.0))) * h - o) * inv;
    let tdelta = abs(h * inv);
    var t = t_in;
    for (var s = 0u; s < 32u; s++) {
        dbg_cells += 1u;
        let tc = min(min(tmax.x, tmax.y), tmax.z);
        let te = min(tc, t_out);
        let n0 = u32(c.x) + 9u * (u32(c.y) + 9u * u32(c.z));
        let a = vec4<f32>(value(slot, n0), value(slot, n0 + 1u), value(slot, n0 + 9u), value(slot, n0 + 10u));
        let b = vec4<f32>(value(slot, n0 + 81u), value(slot, n0 + 82u), value(slot, n0 + 90u), value(slot, n0 + 91u));
        if (min(min(a.x, a.y), min(a.z, a.w)) <= 0.0 || min(min(b.x, b.y), min(b.z, b.w)) <= 0.0) {
            let cl = base + vec3<f32>(c) * h;
            let q0 = (o + d * t - cl) / h;
            let dq = d * (te - t) / h;
            if ((V.flags.x & 4u) != 0u) {
                return vec4<f32>(t, grad(a, b, vec3<f32>(0.5)));
            }
            let u = cell_hit(a, b, q0, dq);
            if (u >= 0.0) {
                let q = q0 + dq * u;
                return vec4<f32>(t + u * (te - t), grad(a, b, q));
            }
        }
        if (tc >= t_out) {
            break;
        }
        t = tc;
        if (tmax.x <= tmax.y && tmax.x <= tmax.z) {
            c.x += stp.x;
            tmax.x += tdelta.x;
        } else if (tmax.y <= tmax.z) {
            c.y += stp.y;
            tmax.y += tdelta.y;
        } else {
            c.z += stp.z;
            tmax.z += tdelta.z;
        }
        if (any(c < vec3<i32>(0)) || any(c > vec3<i32>(7))) {
            break;
        }
    }
    return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
}

fn level_count() -> u32 {
    return min(L.count.x, MAX_LEVELS);
}

// The brick map entry at brick `cell` of level `lv`, slots made absolute in `atlas`.
fn entry_at(lv: Level, cell: vec3<i32>) -> u32 {
    let idx = u32(cell.x) + lv.dims.x * (u32(cell.y) + lv.dims.y * u32(cell.z));
    var entry = bricks[lv.dims.w + idx];
    if (entry < SKIP) {
        entry += lv.at.x;
    }
    return entry;
}

// The first hit in level k between t0 and t1: (t, normal), t = -1 when none, t = -2 when
// the ray reaches a brick the level does not have (`absent_from`, `absent_to`).
fn walk(k: u32, o: vec3<f32>, d: vec3<f32>, inv: vec3<f32>, t0: f32, t1: f32) -> vec4<f32> {
    let lv = L.level[k];
    let h = lv.lo.w;
    let side = 8.0 * h;
    let dims = vec3<i32>(lv.dims.xyz);
    let stp = vec3<i32>(sign(d));
    let tdelta = abs(side * inv);
    var t = t0;
    var cell = vec3<i32>(0);
    var tmax = vec3<f32>(0.0);
    var fresh = true;
    for (var s = 0u; s < 4096u; s++) {
        if (fresh) {
            // The brick the ray is in just past t, and where it next crosses a brick face.
            let p0 = o + d * (t + 1e-4 * h);
            cell = vec3<i32>(clamp(floor((p0 - lv.lo.xyz) / side), vec3<f32>(0.0), vec3<f32>(dims) - 1.0));
            tmax = (lv.lo.xyz + (vec3<f32>(cell) + select(vec3<f32>(0.0), vec3<f32>(1.0), d > vec3<f32>(0.0))) * side - o) * inv;
            fresh = false;
        }
        dbg_bricks += 1u;
        let entry = entry_at(lv, cell);
        let t_out = min(min(min(tmax.x, tmax.y), tmax.z), t1);
        if (entry == ABSENT) {
            absent_from = t;
            absent_to = t_out;
            return vec4<f32>(-2.0, 0.0, 0.0, 0.0);
        }
        if (entry >= SKIP && entry < SOLID) {
            // Air for (entry & 255) - 1 bricks all round: on to where the ray leaves that cube.
            let r = f32((entry & 255u) - 1u);
            let cube = slab(o, inv, lv.lo.xyz + (vec3<f32>(cell) - r) * side, lv.lo.xyz + (vec3<f32>(cell) + r + 1.0) * side);
            if (cube.y >= t1) {
                break;
            }
            t = max(cube.y, t_out);
            fresh = true;
            continue;
        }
        if (entry == SOLID) {
            hit_slot = AIR;
            return vec4<f32>(t, -d);
        } else if (entry != AIR && (entry & POSITIVE) == 0u) {
            let base = lv.lo.xyz + vec3<f32>(cell) * side;
            let r = march(entry, base, h, o, d, inv, t, t_out);
            if (r.x >= 0.0) {
                hit_slot = entry;
                hit_base = base;
                return r;
            }
        }
        if (t_out >= t1) {
            break;
        }
        t = t_out;
        if (tmax.x <= tmax.y && tmax.x <= tmax.z) {
            cell.x += stp.x;
            tmax.x += tdelta.x;
        } else if (tmax.y <= tmax.z) {
            cell.y += stp.y;
            tmax.y += tdelta.y;
        } else {
            cell.z += stp.z;
            tmax.z += tdelta.z;
        }
        if (any(cell < vec3<i32>(0)) || any(cell >= dims)) {
            break;
        }
    }
    return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
}

// What a pixel's ray meets: (t along the unit ray, -1 for nothing; the normal there; the
// cell side of the level it met; the brick's slot, AIR for none, and first node), the ray
// itself, and the level it met.
struct Hit {
    t: f32,
    n: vec3<f32>,
    h: f32,
    slot: u32,
    base: vec3<f32>,
    o: vec3<f32>,
    d: vec3<f32>,
    k: u32,
};

// Where the ray is in level i: (enter, leave), (BIG, -BIG) where it misses the level or the
// stage switches leave it out. Worked out again where needed rather than kept in arrays
// (an array indexed by a loop is kept in slow memory on many GPUs).
fn span(i: u32, o: vec3<f32>, inv: vec3<f32>, only: u32) -> vec2<f32> {
    let lv = L.level[i];
    let s = slab(o, inv, lv.lo.xyz, lv.lo.xyz + vec3<f32>(lv.dims.xyz) * 8.0 * lv.lo.w);
    let ok = s.x <= s.y && s.y >= 0.0 && (only == 0xffffffffu || only == i);
    return select(vec2<f32>(BIG, -BIG), vec2<f32>(max(s.x, 0.0), s.y), ok);
}

fn trace_ray(ndc: vec2<f32>) -> Hit {
    let o = V.eye.xyz;
    let d = normalize(V.fwd.xyz + ndc.x * V.right.xyz + ndc.y * V.up.xyz);
    var hit = Hit(-1.0, vec3<f32>(0.0), 0.0, AIR, vec3<f32>(0.0), o, d, 0u);
    let inv = reciprocal(d);
    var n = level_count();
    var only = 0xffffffffu;
    if ((V.flags.x & 8u) != 0u) {
        only = n - 1u;
    }
    if ((V.flags.x & 16u) != 0u) {
        only = 0u;
    }
    if ((V.flags.x & 2u) != 0u) {
        n = 0u;
    }
    var t = BIG;
    for (var i = 0u; i < n; i++) {
        t = min(t, span(i, o, inv, only).x);
    }
    // Levels finer than `floor_k` are passed over until `floor_t`: a finer level lacked the
    // brick there (ABSENT).
    var floor_k = 0u;
    var floor_t = -BIG;
    for (var piece = 0u; piece < 128u && t < BIG; piece++) {
        dbg_pieces += 1u;
        let past = t + max(abs(t), 1.0) * 1e-6;
        if (past >= floor_t) {
            floor_k = 0u;
        }
        // The finest level allowed holding the ray just past t, and where it ends.
        var k = n;
        var t1 = BIG;
        for (var i = floor_k; i < n; i++) {
            let sp = span(i, o, inv, only);
            if (sp.x <= past && past < sp.y) {
                k = i;
                t1 = sp.y;
                break;
            }
        }
        if (k == n) {
            // Between levels: on to the next one the ray enters, or to where finer levels
            // are allowed again.
            var next = BIG;
            for (var i = 0u; i < n; i++) {
                let e = span(i, o, inv, only).x;
                if (e > past) {
                    next = min(next, e);
                }
            }
            if (floor_k > 0u) {
                next = min(next, floor_t);
            }
            t = next;
            continue;
        }
        // The piece ends where level k does, where a finer one begins, or where finer
        // levels are allowed again.
        for (var i = 0u; i < k; i++) {
            let e = span(i, o, inv, only).x;
            if (e > past) {
                t1 = min(t1, e);
            }
        }
        if (floor_k > 0u) {
            t1 = min(t1, max(floor_t, past));
        }
        let r = walk(k, o, d, inv, t, t1);
        if (r.x == -2.0) {
            // Level k lacks this brick: read the coarser levels across it, out to where the
            // ray leaves the next coarser level's brick (its neighbors in level k are likely
            // missing too while a view sharpens, and turning back for each costs a frame).
            floor_k = k + 1u;
            floor_t = absent_to;
            if (k + 1u < n) {
                let lv2 = L.level[k + 1u];
                let side2 = 8.0 * lv2.lo.w;
                let p2 = o + d * (absent_from + 1e-4 * lv2.lo.w);
                let c2 = floor((p2 - lv2.lo.xyz) / side2);
                let out2 = slab(o, inv, lv2.lo.xyz + c2 * side2, lv2.lo.xyz + (c2 + 1.0) * side2);
                floor_t = max(floor_t, out2.y);
            }
            t = absent_from;
            continue;
        }
        if (r.x >= 0.0) {
            hit.t = r.x;
            hit.n = r.yzw;
            hit.h = L.level[k].lo.w;
            hit.slot = hit_slot;
            hit.base = hit_base;
            hit.k = k;
            return hit;
        }
        t = t1;
    }
    return hit;
}


// Level k's cached field at p, mm: (value, 1) where a brick of that level with values
// holds p, (0, 0) where none does.
fn level_value(k: u32, p: vec3<f32>) -> vec2<f32> {
    let lv = L.level[k];
    let h = lv.lo.w;
    let side = 8.0 * h;
    let q = (p - lv.lo.xyz) / side;
    if (any(q < vec3<f32>(0.0)) || any(q >= vec3<f32>(lv.dims.xyz))) {
        return vec2<f32>(0.0);
    }
    let entry = entry_at(lv, vec3<i32>(q));
    if (entry >= SKIP) {
        return vec2<f32>(0.0);
    }
    let base = lv.lo.xyz + vec3<f32>(vec3<u32>(q)) * side;
    let u = (p - base) / h;
    let c = min(vec3<u32>(max(floor(u), vec3<f32>(0.0))), vec3<u32>(7u));
    let n0 = c.x + 9u * (c.y + 9u * c.z);
    let a = vec4<f32>(value(entry, n0), value(entry, n0 + 1u), value(entry, n0 + 9u), value(entry, n0 + 10u));
    let b = vec4<f32>(value(entry, n0 + 81u), value(entry, n0 + 82u), value(entry, n0 + 90u), value(entry, n0 + 91u));
    return vec2<f32>(tri(a, b, u - vec3<f32>(c)) * h * 1.7320508, 1.0);
}

// The cache's slope at p along the step s (length e), mm a mm: centered where both sides
// hold values, one-sided from p where only one does, `own` (the cell's own) where neither.
fn slope(k: u32, p: vec3<f32>, s: vec3<f32>, e: f32, own: f32) -> f32 {
    let up = level_value(k, p + s);
    let down = level_value(k, p - s);
    if (up.y > 0.0 && down.y > 0.0) {
        return (up.x - down.x) / (2.0 * e);
    }
    if (up.y > 0.0 || down.y > 0.0) {
        let mid = level_value(k, p).x;
        return select(mid - down.x, up.x - mid, up.y > 0.0) / e;
    }
    return own;
}

// The normal the light reads at a hit in a brick with values: the cache's gradient by
// central differences half a cell either side, read at the four corners of a tetrahedron
// about the hit (after Quilez); where one of them holds no values, axis by axis (`slope`).
fn lit_normal(hit: Hit) -> vec3<f32> {
    let p = hit.o + hit.d * hit.t;
    let e = 0.5 * hit.h;
    let k0 = vec3<f32>(1.0, -1.0, -1.0);
    let k1 = vec3<f32>(-1.0, -1.0, 1.0);
    let k2 = vec3<f32>(-1.0, 1.0, -1.0);
    let k3 = vec3<f32>(1.0, 1.0, 1.0);
    let v0 = level_value(hit.k, p + e * k0);
    let v1 = level_value(hit.k, p + e * k1);
    let v2 = level_value(hit.k, p + e * k2);
    let v3 = level_value(hit.k, p + e * k3);
    if (v0.y > 0.0 && v1.y > 0.0 && v2.y > 0.0 && v3.y > 0.0) {
        let g = k0 * v0.x + k1 * v1.x + k2 * v2.x + k3 * v3.x;
        if (dot(g, g) > 1e-12 * e * e) {
            return g;
        }
        return hit.n;
    }
    let own = hit.n * 1.7320508;
    let g = vec3<f32>(slope(hit.k, p, vec3<f32>(e, 0.0, 0.0), e, own.x), slope(hit.k, p, vec3<f32>(0.0, e, 0.0), e, own.y), slope(hit.k, p, vec3<f32>(0.0, 0.0, e), e, own.z));
    if (dot(g, g) < 1e-12) {
        return hit.n;
    }
    return g;
}

fn shaded(base: vec3<f32>, p: vec3<f32>, n_in: vec3<f32>) -> vec3<f32> {
    let view = normalize(V.eye.xyz - p);
    var n = normalize(n_in);
    if (dot(n, view) < 0.0) {
        n = -n;
    }
    let l = normalize(V.light.xyz);
    let half = normalize(l + view);
    let spec = pow(max(dot(n, half), 0.0), 48.0);
    let shade = 0.22 + 0.58 * max(dot(n, l), 0.0) + 0.22 * max(dot(n, view), 0.0);
    return base * shade + vec3<f32>(0.22 * spec);
}

@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
    // The screen's height in ndc per pixel.
    let ndc_px = fwidth(i.ndc.y);
    let hit = trace_ray(i.ndc);
    if ((V.flags.x & 256u) != 0u && hit.t >= 0.0) {
        // Which level drew the pixel: finest red, then orange, yellow, green, cyan, blue,
        // violet, grey; shaded so the surface still reads.
        let pal = array<vec3<f32>, 8>(vec3<f32>(1.0, 0.2, 0.2), vec3<f32>(1.0, 0.6, 0.1), vec3<f32>(1.0, 1.0, 0.2), vec3<f32>(0.3, 0.9, 0.3), vec3<f32>(0.2, 0.9, 0.9), vec3<f32>(0.3, 0.4, 1.0), vec3<f32>(0.7, 0.3, 1.0), vec3<f32>(0.6, 0.6, 0.6));
        let lit = 0.4 + 0.6 * max(dot(normalize(hit.n), -hit.d), 0.0);
        return vec4<f32>(pal[min(hit.k, 7u)] * lit, 1.0);
    }
    if ((V.flags.x & 2048u) != 0u && hit.t >= 0.0 && hit.slot != AIR) {
        // The cache's error in the brick hit: green none, then yellow, orange, red to 63.
        let e = (hit.slot >> 24u) & 63u;
        let lit = 0.4 + 0.6 * max(dot(normalize(hit.n), -hit.d), 0.0);
        var col = vec3<f32>(0.2, 0.9, 0.2);
        if (e >= 63u) { col = vec3<f32>(1.0, 0.1, 0.1); } else if (e >= 16u) { col = vec3<f32>(1.0, 0.5, 0.1); } else if (e >= 4u) { col = vec3<f32>(1.0, 0.9, 0.1); } else if (e >= 1u) { col = vec3<f32>(0.6, 0.9, 0.6); }
        return vec4<f32>(col * lit, 1.0);
    }
    if ((V.flags.x & 32u) != 0u) {
        return vec4<f32>(f32(dbg_bricks) / 256.0, f32(dbg_pieces) / 32.0, f32(dbg_cells) / 512.0, 1.0);
    }
    if (hit.t < 0.0) {
        let g = 0.93 - 0.05 * (i.ndc.y * 0.5 + 0.5);
        return vec4<f32>(g, g, g + 0.01, 1.0);
    }
    let p = hit.o + hit.d * hit.t;
    var lit = hit.n;
    if (hit.slot != AIR && (V.flags.x & 1u) == 0u) {
        let cell_px = hit.h / max(hit.t * length(V.up.xyz) * ndc_px, 1e-12);
        let w = smoothstep(0.5 * FACET_PX, FACET_PX, cell_px) * (1.0 - smoothstep(SMOOTH_PX, 2.0 * SMOOTH_PX, cell_px));
        if (w > 0.0) {
            lit = mix(normalize(hit.n), normalize(lit_normal(hit)), w);
        }
    }
    return vec4<f32>(shaded(V.base.xyz, p, lit), 1.0);
}

// What `fs` meets at the pixel, for checking the caster against the field: the point met,
// in the model's frame, and t (t = -1: none).
@fragment
fn fs_hit(i: VOut) -> @location(0) vec4<f32> {
    let hit = trace_ray(i.ndc);
    return vec4<f32>(hit.o + hit.d * max(hit.t, 0.0), hit.t);
}
