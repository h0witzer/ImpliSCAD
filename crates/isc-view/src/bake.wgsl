// Bricks read on the GPU from their own tapes (M2 step 3, docs/ROADMAP.md).
//
// One fixed interpreter for every model: shapes are records (`isc_tape::Shape`), tapes are
// instructions of four words (code, a, b, constant bits), and a workgroup reads one brick,
// its threads two nodes at a time, all of them walking the brick's tape in step. Values are
// packed as the cache stores them (cache.rs): F over the clamp in 16 bits, never zero, two
// to a word; a node within `resolve` of zero is marked 0x8000 for the CPU to read again in
// double precision (single precision may have its sign wrong there).

struct Brick {
    // First node (xyz) and cell side (w).
    o: vec4<f32>,
    // x first instruction, y instructions, z the atlas slot its values go to, w where its
    // tape goes for the caster (NONE: nowhere).
    t: vec4<u32>,
};

struct Params {
    clamp: f32,
    resolve: f32,
    bricks: u32,
    // 1: copy each brick's tape to `tapes` at its slot (for the caster), 0: not.
    keep_tapes: u32,
};

@group(0) @binding(0) var<storage, read> bricks: array<Brick>;
@group(0) @binding(1) var<uniform> params: Params;
// The atlas: WORDS words a slot.
@group(0) @binding(2) var<storage, read_write> words: array<u32>;
@group(0) @binding(3) var<storage, read_write> flags: array<u32>;
// (4, 5 and 6 in field.wgsl: shapes, tables, and the batch's tapes.)
// The nodes left to the CPU: [0] how many, then (brick in the batch) * 1024 + node.
@group(0) @binding(7) var<storage, read_write> rechecks: array<atomic<u32>>;
// The bricks' tapes for the caster (`store::Pool`): entry [slot] is the slot's header
// (where its tape starts, its length; 0: none), and the tapes are in chunks after the
// headers, at the offset the store chose (the brick's t.w; NONE: no room).
@group(0) @binding(8) var<storage, read_write> tapes: array<vec4<u32>>;

var<workgroup> seen: atomic<u32>;
// The most the cached surface strays from the exact one in the brick (f32 bits; `bake`).
var<workgroup> worst: atomic<u32>;
// Each cell's error class, two bits a cell (cache.rs `WORDS`).
var<workgroup> classes: array<atomic<u32>, 32>;
// The same, each cell given the largest class among it and its neighbors in the brick.
var<workgroup> wide: array<atomic<u32>, 32>;

// The registers a tape may use (bake.rs `REGS`; tapes needing more are read on the CPU).
const REGS: u32 = 16u;
const NONE: u32 = 0xffffffffu;
// Words to a slot, and to its values (cache.rs `WORDS`, `VALUE_WORDS`).
const WORDS: u32 = 429u;
const VALUE_WORDS: u32 = 365u;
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

// A node's stored value read back from the atlas, as a fraction of the clamp (a node left
// to the CPU, within single precision of zero, as zero).
fn stored_at(slot: u32, n: u32) -> f32 {
    let w = words[slot * WORDS + n / 2u];
    let q = (w >> (16u * (n % 2u))) & 0xffffu;
    if (q == 0x8000u) {
        return 0.0;
    }
    return f32(i32(q << 16u) >> 16u) / 32767.0;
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
        atomicStore(&worst, 0u);
    }
    if (t < 32u) {
        atomicStore(&classes[t], 0u);
        atomicStore(&wide[t], 0u);
    }
    workgroupBarrier();
    if (i < params.bricks) {
        let b = bricks[i];
        var s = 0u;
        for (var w = t; w < VALUE_WORDS; w += 64u) {
            let lo = stored(b, i, 2u * w);
            s |= seen_bits(lo);
            var hi = 0u;
            if (2u * w + 1u < 729u) {
                hi = stored(b, i, 2u * w + 1u);
                s |= seen_bits(hi);
            }
            words[b.t.z * WORDS + w] = lo | (hi << 16u);
        }
        atomicOr(&seen, s);
        // The brick's tape, for the caster to finish hits on.
        if (params.keep_tapes != 0u) {
            let at = b.t.w;
            let n = select(b.t.y, 0u, at == NONE);
            if (t == 0u) {
                tapes[b.t.z] = vec4<u32>(select(at, 0u, at == NONE), n, 0u, 0u);
            }
            for (var k = t; k < n; k += 64u) {
                tapes[at + k] = tape[b.t.x + k];
            }
        }
    }
    storageBarrier();
    workgroupBarrier();
    // How far the cache's surface strays from the exact one: at the center of each cell
    // either surface may cross (its stored corners change sign, or the exact field there is
    // within half the cell's diagonal), the trilinear value of its stored corners against
    // the exact field. Such a cell's corners are all within the clamp, so the clamp adds no
    // error of its own (a cell wholly to one side, its corners cut at the clamp, would read
    // as wrong where nothing is drawn). The caster traces a brick on the exact field where
    // this is more than a fraction of a pixel (caster.wgsl `walk`).
    if (i < params.bricks && params.keep_tapes != 0u) {
        let b = bricks[i];
        let c = params.clamp;
        var most = 0.0;
        for (var k = t; k < 512u; k += 64u) {
            let x = k % 8u;
            let y = (k / 8u) % 8u;
            let z = k / 64u;
            let n0 = x + 9u * (y + 9u * z);
            var sum = 0.0;
            var lo = 1.0;
            var hi = -1.0;
            for (var j = 0u; j < 8u; j++) {
                let v = stored_at(b.t.z, n0 + (j & 1u) + 9u * ((j >> 1u) & 1u) + 81u * (j >> 2u));
                sum += v;
                lo = min(lo, v);
                hi = max(hi, v);
            }
            let cached = sum / 8.0 * c;
            let exact = clamp(field(b.t.x, b.t.y, b.o.xyz + b.o.w * (vec3<f32>(f32(x), f32(y), f32(z)) + 0.5)), -c, c);
            if ((lo <= 0.0 && hi > 0.0) || abs(exact) <= 0.8660254 * b.o.w) {
                let e = abs(cached - exact);
                most = max(most, e);
                let h = b.o.w;
                let cls = select(select(select(3u, 2u, e <= 0.5 * h), 1u, e <= 0.125 * h), 0u, e <= 0.03125 * h);
                atomicOr(&classes[k / 16u], cls << (2u * (k % 16u)));
            }
        }
        atomicMax(&worst, bitcast<u32>(most));
    }
    workgroupBarrier();
    // A cell's error is read at its center, and a rim's is largest at the edge itself, which
    // may pass near the cell's corner: each cell takes the largest class of its neighbors.
    for (var k = t; k < 512u; k += 64u) {
        let x = i32(k % 8u);
        let y = i32((k / 8u) % 8u);
        let z = i32(k / 64u);
        var cls = 0u;
        for (var dz = -1; dz <= 1; dz++) {
            for (var dy = -1; dy <= 1; dy++) {
                for (var dx = -1; dx <= 1; dx++) {
                    let q = vec3<i32>(x + dx, y + dy, z + dz);
                    if (all(q >= vec3<i32>(0)) && all(q < vec3<i32>(8))) {
                        let m = u32(q.x + 8 * (q.y + 8 * q.z));
                        cls = max(cls, (atomicLoad(&classes[m / 16u]) >> (2u * (m % 16u))) & 3u);
                    }
                }
            }
        }
        atomicOr(&wide[k / 16u], cls << (2u * (k % 16u)));
    }
    workgroupBarrier();
    if (i < params.bricks && t < 32u) {
        let at = bricks[i].t.z * WORDS + VALUE_WORDS + t;
        let keep = params.keep_tapes != 0u;
        words[at] = select(0u, atomicLoad(&classes[t]), keep);
        words[at + 32u] = select(0u, atomicLoad(&wide[t]), keep);
    }
    if (t == 0u && i < params.bricks) {
        // The error in 64ths of a cell, at most 63, in bits 16 to 21.
        let err = bitcast<f32>(atomicLoad(&worst));
        let e64 = u32(min(ceil(err / bricks[i].o.w * 64.0), 63.0));
        flags[i] = atomicLoad(&seen) | (e64 << 16u);
    }
}
