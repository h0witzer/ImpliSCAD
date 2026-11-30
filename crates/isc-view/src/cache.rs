//! The model's field cached for drawing: sparse bricks in levels around the view.
//!
//! Ported from ImplicitCAM's icam-sim part cache (`crates/icam-sim/src/partcache.rs` and
//! `crates/icam-sweep/src/cache.rs` at 5aa4c06): the layout, the box decisions, the value
//! packing, the air skips and the placement are theirs; the brick reading is ImpliSCAD's
//! (`FieldSource`).
//!
//! - **Bricks** of 8 x 8 x 8 cells of side h, each holding its 9 x 9 x 9 node values (a face
//!   two bricks share is stored in both, so the drawn surface is continuous across them),
//!   as 16-bit signed fractions of the clamp, two to a word. The clamp is a cell's
//!   diagonal: every corner of a cell the surface crosses is within it, so clamping never
//!   bends the drawn surface.
//! - **No node is stored as zero.** The caster takes a value at or below zero as material.
//!   A node whose value rounds to zero is stored one step to its own side, and a node whose
//!   value *is* zero one step to the side the zero rule puts it on: a crack between parts
//!   placed face to face is drawn as material, a skin a flush cut leaves as air.
//! - **Finding the bricks**: space is split coarse to fine. A box of bricks, grown by the
//!   clamp, whose center reads beyond its half diagonal holds no surface and is marked whole,
//!   air or material (the field is 1-Lipschitz); every other box splits, down to bricks,
//!   whose nodes are read.
//! - **Levels** around the view, each twice the cell of the one before (clipmaps): each at
//!   most `LEVEL_BRICKS` bricks a side, on the grid of bricks that starts a cell below the
//!   model's box, so a level placed anew meets bricks it has read before (`kept`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use isc_tape::{Op, Scratch, Special};

use isc_field::geom::{Aabb, V3};
use rayon::prelude::*;

use crate::source::FieldSource;

/// Cells to a brick's side, and nodes.
pub const B: i64 = 8;
pub const NB: i64 = B + 1;
pub const NODES: usize = (NB * NB * NB) as usize;
/// 32-bit words to a brick's slot: its 9 x 9 x 9 values, two to a word (VALUE_WORDS), then
/// how far each of its 512 cells strays from the exact field, two bits a cell (0: at most a
/// 32nd of a cell, 1: an 8th, 2: half, 3: more), as read at the cell's center (32 words),
/// then the same widened to the largest among the cell and its neighbors (32 words; a rim's
/// error is largest at the edge, which may pass near a corner). bake.wgsl measures them, the
/// caster reads them to choose between the cache and the exact field; 0 where a brick is
/// read on the CPU.
pub const WORDS: usize = 429;
pub const VALUE_WORDS: usize = 365;
/// Brick map entries with no values.
pub const AIR: u32 = u32::MAX;
pub const SOLID: u32 = u32::MAX - 1;
/// A brick the level does not have yet (`store`): the caster reads the next coarser level
/// there.
pub const ABSENT: u32 = u32::MAX - 2;
/// Set on a map entry with values (a slot) whose nodes are all above zero: its trilinear
/// value is never below its least node, so no ray meets the surface in it, and the caster
/// crosses it as air (reading its values only for the normals of hits beside it).
pub const POSITIVE: u32 = 1 << 30;
/// A map entry with values: its atlas slot is its low 24 bits; bits 24 to 29 say how far
/// the brick's cached surface strays from the exact one, in 64ths of a cell (the caster
/// traces the brick on the exact field where that is visible); bit 30 is `POSITIVE`.
pub const SLOT_MASK: u32 = 0x00ff_ffff;
pub const ERROR_SHIFT: u32 = 24;

/// Whether every node of these packed words is above zero (no 16-bit value has its sign
/// bit set; the last word's unused half is zero).
pub fn positive(words: &[u32]) -> bool {
    words.iter().all(|w| w & 0x8000_8000 == 0)
}
/// Air with `SKIP | k`: the nearest brick that is not air is k bricks off (Chebyshev,
/// 2 <= k <= 255), so the k - 1 bricks all round are air and a ray can cross them at once.
pub const SKIP: u32 = 0xffff_0000;
/// Bricks a level holds along each side, at most.
pub const LEVEL_BRICKS: i64 = 64;
/// Levels drawn at once, at most (the caster's array).
pub const MAX_LEVELS: usize = 16;
/// Bricks whose nodes are read in one batch (about 1.5M nodes).
const READ_BRICKS: usize = 2048;
/// Bricks kept across placements, at most, before the store starts again.
const KEPT: usize = 1 << 17;

/// One level: cells of side `h` = 2^e, `nb` bricks from the node `lo`; the brick map
/// (x fastest: AIR, SOLID, SKIP | k, or a slot) and the slots' words.
#[derive(Clone, Debug)]
pub struct Level {
    pub e: i32,
    pub h: f64,
    pub lo: V3,
    pub nb: [i64; 3],
    pub map: Vec<u32>,
    pub atlas: Vec<u32>,
}

impl Level {
    pub fn bricks_with_values(&self) -> usize {
        self.atlas.len() / WORDS
    }

    /// The level's value at a node (brick b, node n), mm, for checks; None in a brick with
    /// no values.
    pub fn node(&self, b: [i64; 3], n: usize) -> Option<f64> {
        let e = self.map[(b[0] + self.nb[0] * (b[1] + self.nb[1] * b[2])) as usize];
        if e >= SKIP {
            return None;
        }
        let w = self.atlas[(e & SLOT_MASK) as usize * WORDS + n / 2];
        let q = (if n.is_multiple_of(2) { w & 0xffff } else { w >> 16 }) as u16 as i16;
        Some(q as f64 / 32767.0 * clamp_of(self.h))
    }
}

#[derive(Clone)]
pub enum Brick {
    Air,
    Solid,
    /// Shared, so keeping a brick costs no copy.
    Words(Arc<[u32]>),
}

impl Brick {
    /// The brick of these stored node values.
    pub fn of(q: &[i16]) -> Brick {
        if q.iter().all(|&x| x == 32767) {
            Brick::Air
        } else if q.iter().all(|&x| x == -32767) {
            Brick::Solid
        } else {
            let mut w = vec![0u32; WORDS];
            for (n, &x) in q.iter().enumerate() {
                w[n / 2] |= (x as u16 as u32) << (16 * (n % 2));
            }
            Brick::Words(w.into())
        }
    }
}

/// A level split coarse to fine (`Cache::descend`).
pub struct Descent {
    /// The brick map: boxes decided whole are AIR or SOLID; the bricks in `read` are AIR
    /// until read.
    pub map: Vec<u32>,
    /// The bricks whose nodes must be read.
    pub read: Vec<[i64; 3]>,
    /// The tape made for each of them, with a tape.
    pub tapes: HashMap<[i64; 3], Arc<Vec<Op>>>,
    /// The level's first brick on the grid every placement of it shares.
    pub g0: [i64; 3],
    /// Boxes looked at.
    pub boxes: usize,
}

/// The tape made for a box of bricks (None without a tape, or for a box decided whole).
type BoxTape = Option<Arc<Vec<Op>>>;

/// A brick's node n, from its first node and cell side.
pub fn node_at(first: V3, h: f64, n: usize) -> V3 {
    let (x, y, z) = ((n as i64) % NB, (n as i64 / NB) % NB, n as i64 / (NB * NB));
    first + V3::new(h * x as f64, h * y as f64, h * z as f64)
}

pub fn clamp_of(h: f64) -> f64 {
    h * 3f64.sqrt()
}

/// The tolerance a node's value is read to, h / 256 (`Cache::stored`).
pub fn read_tol(clamp: f64) -> f64 {
    clamp / (256.0 * 3f64.sqrt())
}

/// Where a level of cells of side `h` lies: on the grid of bricks that starts a cell below
/// the box's low corner, at most `n` bricks a side, centered on `at` as nearly as the box
/// allows. Returns the first node, the bricks along each axis, and whether the level spans
/// the whole box. (icam_sweep::cache::place.)
pub fn place(bounds: Aabb, h: f64, at: V3, n: i64) -> (V3, [i64; 3], bool) {
    let side = B as f64 * h;
    let o = bounds.min - V3::new(h, h, h);
    let full = |a: f64, z: f64| (((z - a + 2.0 * h) / h).ceil() as i64 + B - 1) / B;
    let full = [full(bounds.min.x, bounds.max.x), full(bounds.min.y, bounds.max.y), full(bounds.min.z, bounds.max.z)];
    let (from, to) = ([o.x, o.y, o.z], [at.x, at.y, at.z]);
    let mut first = [0i64; 3];
    let mut nb = full;
    for k in 0..3 {
        if full[k] > n {
            nb[k] = n;
            first[k] = (((to[k] - from[k]) / side).round() as i64 - n / 2).clamp(0, full[k] - n);
        }
    }
    let lo = o + V3::new(side * first[0] as f64, side * first[1] as f64, side * first[2] as f64);
    (lo, nb, full.iter().all(|&f| f <= n))
}

/// The levels to draw a view whose pixels are `pixel` mm wide at `at`: from cells about a
/// pixel wide there, coarser by twos until a level holds the whole box. Cells are never
/// finer than 2^`floor` mm, nor coarser at the first level than a quarter of the box's
/// thinnest side unless no level that fine holds the whole box.
/// (icam-sim's `levels_for`.)
pub fn levels_for(b: Aabb, at: V3, pixel: f64, floor: i32) -> Vec<(i32, V3, [i64; 3])> {
    let thin = (b.max.x - b.min.x).min(b.max.y - b.min.y).min(b.max.z - b.min.z).max(1e-9);
    let mut coarsest = (0.25 * thin).log2().floor() as i32;
    while !place(b, 2f64.powi(coarsest), at, LEVEL_BRICKS).2 {
        coarsest += 1;
    }
    let first = (pixel.max(1e-12).log2().round() as i32).min(coarsest).max(floor);
    let mut out = Vec::new();
    for e in first..first + MAX_LEVELS as i32 {
        let (lo, nb, whole) = place(b, 2f64.powi(e), at, LEVEL_BRICKS);
        out.push((e, lo, nb));
        if whole {
            break;
        }
    }
    out
}

/// Marks every air brick with how far off the nearest brick that is not air lies (`SKIP`):
/// the chessboard distance transform, two passes over the 26 neighbors (exact for that
/// distance). Bricks past the map's edge do not count: the caster leaves the level there.
/// (icam_sweep::cache::skips.)
pub fn skips(map: &mut [u32], nb: [i64; 3]) {
    let at = |x: i64, y: i64, z: i64| (x + nb[0] * (y + nb[1] * z)) as usize;
    let mut d: Vec<u8> = map.iter().map(|&x| if x == AIR { 255 } else { 0 }).collect();
    let before: Vec<[i64; 3]> = (-1..=1).flat_map(|z| (-1..=1).flat_map(move |y| (-1..=1).map(move |x| [x, y, z]))).filter(|o| (o[2], o[1], o[0]) < (0, 0, 0)).collect();
    let mut pass = |order: &mut dyn Iterator<Item = (i64, i64, i64)>, sign: i64| {
        for (x, y, z) in order {
            let i = at(x, y, z);
            if d[i] == 0 {
                continue;
            }
            let mut m = d[i];
            for o in &before {
                let (u, v, w) = (x + sign * o[0], y + sign * o[1], z + sign * o[2]);
                if u >= 0 && v >= 0 && w >= 0 && u < nb[0] && v < nb[1] && w < nb[2] {
                    m = m.min(d[at(u, v, w)].saturating_add(1));
                }
            }
            d[i] = m;
        }
    };
    let (a, b, c) = (nb[0], nb[1], nb[2]);
    pass(&mut (0..c).flat_map(|z| (0..b).flat_map(move |y| (0..a).map(move |x| (x, y, z)))), 1);
    pass(&mut (0..c).rev().flat_map(|z| (0..b).rev().flat_map(move |y| (0..a).rev().map(move |x| (x, y, z)))), -1);
    for (m, &k) in map.iter_mut().zip(&d) {
        if *m == AIR && k >= 2 {
            *m = SKIP | k as u32;
        }
    }
}

/// A node's stored value: F over the clamp in 16 bits, never zero (see the module notes).
fn quantize(v: f64, clamp: f64, inside: impl FnOnce() -> bool) -> i16 {
    if v == 0.0 {
        return if inside() { -1 } else { 1 };
    }
    let q = ((v / clamp).clamp(-1.0, 1.0) * 32767.0).round() as i64;
    let q = if q == 0 { if v < 0.0 { -1 } else { 1 } } else { q };
    q as i16
}

/// The cache of one source: its levels are baked on request, its bricks kept.
pub struct Cache<S: FieldSource> {
    pub src: S,
    bounds: Aabb,
    kept: Mutex<HashMap<(i32, [i64; 3]), Brick>>,
}

/// What a bake did, for reports.
#[derive(Clone, Copy, Debug, Default)]
pub struct Baked {
    pub boxes: usize,
    pub bricks_read: usize,
    pub bricks_kept: usize,
    pub nodes: usize,
    /// Instructions in the tapes the read bricks were read from, summed, and the most in
    /// one (M2; 0 without a tape).
    pub brick_ops: usize,
    pub brick_ops_max: usize,
    /// Bricks read on the GPU, and nodes it left to the CPU (M2 step 3).
    pub bricks_gpu: usize,
    pub rechecked: usize,
    pub seconds: f64,
}

impl<S: FieldSource> Cache<S> {
    pub fn new(src: S) -> Cache<S> {
        let bounds = src.bounds();
        Cache { src, bounds, kept: Mutex::new(HashMap::new()) }
    }

    pub fn bounds(&self) -> Aabb {
        self.bounds
    }

    /// The level of cells of side 2^e with `nb` bricks from the node `lo` (a placement
    /// `place` made), split coarse to fine: the map with every box decided whole marked AIR
    /// or SOLID (the rest AIR, to be overwritten), the bricks whose nodes must be read, and,
    /// with a tape, the tape made for each of them.
    pub fn descend(&self, e: i32, lo: V3, nb: [i64; 3]) -> Descent {
        let h = 2f64.powi(e);
        let side = B as f64 * h;
        let clamp = clamp_of(h);
        let mut boxes_seen = 0;
        // The level's first brick on the grid every placement of it shares.
        let o = self.bounds.min - V3::new(h, h, h);
        let g0 = [((lo.x - o.x) / side).round() as i64, ((lo.y - o.y) / side).round() as i64, ((lo.z - o.z) / side).round() as i64];
        let first = |b: [i64; 3]| lo + V3::new(side * b[0] as f64, side * b[1] as f64, side * b[2] as f64);
        let at = |b: [i64; 3]| (b[0] + nb[0] * (b[1] + nb[1] * b[2])) as usize;
        let mut map = vec![AIR; (nb[0] * nb[1] * nb[2]) as usize];

        // Coarse to fine: boxes of `size` bricks on the shared grid, decided whole or split.
        let mut size = 1i64;
        while size < *nb.iter().max().unwrap_or(&1) {
            size *= 2;
        }
        let start = |k: usize| g0[k].div_euclid(size) * size - g0[k];
        let tape = self.src.tape();
        let whole: BoxTape = tape.map(|t| Arc::new(t.ops.clone()));
        let mut boxes: Vec<([i64; 3], BoxTape)> = Vec::new();
        for z in (start(2)..nb[2]).step_by(size as usize) {
            for y in (start(1)..nb[1]).step_by(size as usize) {
                for x in (start(0)..nb[0]).step_by(size as usize) {
                    boxes.push(([x, y, z], whole.clone()));
                }
            }
        }
        let mut read: Vec<[i64; 3]> = Vec::new();
        let mut tapes: HashMap<[i64; 3], Arc<Vec<Op>>> = HashMap::new();
        while !boxes.is_empty() {
            boxes_seen += boxes.len();
            // Each box of bricks [a, a + size), grown by the clamp: decided whole when its
            // field stays beyond the clamp, and, with a tape, given the tape made for it
            // (`isc_tape::Tape::specialize`: settled is decided, as the bound alone decides).
            // A brick's own tape reads each hull as one of its aspects where that is proven
            // over the brick (`isc_tape::Tape::hull_aspects`), to the tolerance its nodes are
            // read to (`stored`), so that the brick is baked on the GPU. Proven over the
            // brick's own cube, not grown: its tape is read only at its nodes and cells.
            let decided: Vec<(f64, f64, BoxTape)> = boxes
                .par_iter()
                .map_init(Scratch::default, |sc, (a, ops)| {
                    let p = first(*a) - V3::new(clamp, clamp, clamp);
                    let q = first([a[0] + size, a[1] + size, a[2] + size]) + V3::new(clamp, clamp, clamp);
                    let r = 0.5 * (q - p).len();
                    match (tape, ops) {
                        (Some(t), Some(ops)) => match t.specialize(ops, (p + q) * 0.5, r, clamp, sc) {
                            Special::Above => (f64::INFINITY, f64::INFINITY, None),
                            Special::Below => (f64::NEG_INFINITY, f64::NEG_INFINITY, None),
                            Special::Ops(o) => {
                                let o = if size == 1 && !t.aspects.is_empty() {
                                    let own = 0.5 * 3f64.sqrt() * side * (1.0 + 1e-9);
                                    t.hull_aspects(&o, (p + q) * 0.5, own, read_tol(clamp)).unwrap_or(o)
                                } else {
                                    o
                                };
                                (-clamp, clamp, Some(Arc::new(o)))
                            }
                        },
                        _ => {
                            let v = self.src.sd((p + q) * 0.5);
                            (v - r, v + r, None)
                        }
                    }
                })
                .collect();
            let mut next = Vec::new();
            for ((a, _), (lo_f, hi_f, ops)) in boxes.iter().zip(decided) {
                let a = *a;
                if lo_f > clamp || hi_f < -clamp {
                    let v = if lo_f > clamp { AIR } else { SOLID };
                    for z in a[2].max(0)..(a[2] + size).min(nb[2]) {
                        for y in a[1].max(0)..(a[1] + size).min(nb[1]) {
                            for x in a[0].max(0)..(a[0] + size).min(nb[0]) {
                                map[at([x, y, z])] = v;
                            }
                        }
                    }
                } else if size == 1 {
                    read.push(a);
                    if let Some(o) = ops {
                        tapes.insert(a, o);
                    }
                } else {
                    let half = size / 2;
                    for q in 0..8 {
                        let k = [a[0] + half * (q & 1), a[1] + half * ((q >> 1) & 1), a[2] + half * ((q >> 2) & 1)];
                        if (0..3).all(|i| k[i] < nb[i] && k[i] + half > 0) {
                            next.push((k, ops.clone()));
                        }
                    }
                }
            }
            boxes = next;
            size /= 2;
        }

        let _ = (side, clamp);
        Descent { map, read, tapes, g0, boxes: boxes_seen }
    }

    /// A node's stored value read in double precision from `ops` (a tape made for its
    /// brick), exact zeros by the zero rule (`isc_tape::Tape::lone_zero`, else the model's).
    pub fn stored(&self, t: &isc_tape::Tape, ops: &[Op], p: V3, clamp: f64, regs: &mut Vec<f64>) -> i16 {
        // Read to h / 256 (hulls stop there, and beyond the clamp sooner:
        // `Tape::eval_ops_within`): a cell is drawn by trilinear interpolation of its corners,
        // whose own error on a curved surface is near h / 32, so nodes read to h / 256 sit an
        // order below what the cache can show. (The 16-bit step, a 32767th of the clamp, is
        // the storage's resolution, not an accuracy the picture can use.)
        let v = t.eval_ops_within(ops, p, regs, read_tol(clamp), clamp);
        quantize(v, clamp, || t.lone_zero(ops, regs).unwrap_or_else(|| self.src.inside(p)))
    }

    /// The level of cells of side 2^e with `nb` bricks from the node `lo` (a placement
    /// `place` made).
    pub fn level(&self, e: i32, lo: V3, nb: [i64; 3]) -> (Level, Baked) {
        let t0 = std::time::Instant::now();
        let h = 2f64.powi(e);
        let side = B as f64 * h;
        let clamp = clamp_of(h);
        let mut report = Baked::default();
        if self.bounds.is_empty() {
            let n = (nb[0] * nb[1] * nb[2]) as usize;
            return (Level { e, h, lo, nb, map: vec![AIR; n], atlas: Vec::new() }, report);
        }
        let Descent { mut map, read, tapes, g0, boxes } = self.descend(e, lo, nb);
        let tape = self.src.tape();
        report.boxes = boxes;
        let first = |b: [i64; 3]| lo + V3::new(side * b[0] as f64, side * b[1] as f64, side * b[2] as f64);
        let at = |b: [i64; 3]| (b[0] + nb[0] * (b[1] + nb[1] * b[2])) as usize;

        // The bricks: kept ones as they were, the rest read in one batch.
        let name = |b: [i64; 3]| (e, [b[0] + g0[0], b[1] + g0[1], b[2] + g0[2]]);
        // Kept bricks are copied out now: the store may start again before this level is
        // assembled.
        let mut have: HashMap<[i64; 3], Brick> = HashMap::new();
        let mut todo: Vec<[i64; 3]> = Vec::new();
        {
            let kept = self.kept.lock().unwrap_or_else(|p| p.into_inner());
            for &b in &read {
                match kept.get(&name(b)) {
                    Some(k) => {
                        have.insert(b, k.clone());
                    }
                    None => todo.push(b),
                }
            }
        }
        report.bricks_kept = have.len();
        report.bricks_read = todo.len();
        // Read in batches of bricks, so a level's memory stays bounded however much
        // surface it holds (a level of a plate of holes is tens of thousands of bricks,
        // millions of nodes, and one batch of them all failed to allocate).
        let mut fresh: Vec<Brick> = Vec::with_capacity(todo.len());
        if let Some(t) = tape {
            // Each brick from its own tape, in double precision; exact zeros by the zero rule.
            report.nodes += todo.len() * NODES;
            for b in &todo {
                let n = tapes.get(b).map_or(0, |o| o.len());
                report.brick_ops += n;
                report.brick_ops_max = report.brick_ops_max.max(n);
            }
            let on_cpu = |b: &[i64; 3], regs: &mut Vec<f64>| {
                let ops = &tapes[b];
                let p0 = first(*b);
                let q: Vec<i16> = (0..NODES)
                    .map(|n| {
                        let p = node_at(p0, h, n);
self.stored(t, ops, p, clamp, regs)
                    })
                    .collect();
                Brick::of(&q)
            };
            // On the GPU where there is one and the brick's tape fits it (`bake::on_gpu`).
            let gpu: Vec<usize> = match self.src.gpu_bake() {
                Some(_) => (0..todo.len()).filter(|&i| crate::bake::on_gpu(t, &tapes[&todo[i]])).collect(),
                None => Vec::new(),
            };
            let mut got: Vec<Option<Brick>> = vec![None; todo.len()];
            if let (Some((g, resolve)), false) = (self.src.gpu_bake(), gpu.is_empty()) {
                let origins: Vec<V3> = gpu.iter().map(|&i| first(todo[i])).collect();
                let ts: Vec<&[Op]> = gpu.iter().map(|&i| tapes[&todo[i]].as_slice()).collect();
                // Bricks read as hulls' aspects: their nodes near zero back to the CPU
                // (`bake::reads_aspects`).
                let resolve = if ts.iter().any(|ops| crate::bake::reads_aspects(t, ops)) { resolve + read_tol(clamp) } else { resolve };
                if let Ok(baked) = g.bake(&origins, &ts, h, clamp, resolve) {
                    report.bricks_gpu = gpu.len();
                    let done: Vec<(Brick, usize)> = gpu
                        .par_iter()
                        .enumerate()
                        .map_init(Vec::new, |regs, (j, &i)| {
                            let flags = baked.flags[j];
                            if flags & crate::bake::NOT_AIR == 0 {
                                return (Brick::Air, 0);
                            }
                            if flags & crate::bake::NOT_SOLID == 0 {
                                return (Brick::Solid, 0);
                            }
                            let w = &baked.words[j * WORDS..(j + 1) * WORDS];
                            if flags & crate::bake::RECHECKS == 0 {
                                return (Brick::Words(w.into()), 0);
                            }
                            // Nodes within single precision of zero: read again here.
                            let (ops, p0) = (&tapes[&todo[i]], first(todo[i]));
                            let mut again = 0;
                            let q: Vec<i16> = (0..NODES)
                                .map(|n| {
                                    let x = (w[n / 2] >> (16 * (n % 2))) as u16;
                                    if x == crate::bake::RECHECK {
                                        again += 1;
                                        let p = node_at(p0, h, n);
                self.stored(t, ops, p, clamp, regs)
                                    } else {
                                        x as i16
                                    }
                                })
                                .collect();
                            (Brick::of(&q), again)
                        })
                        .collect();
                    for (&i, (b, again)) in gpu.iter().zip(done) {
                        report.rechecked += again;
                        got[i] = Some(b);
                    }
                }
            }
            fresh = todo
                .par_iter()
                .zip(got)
                .map_init(Vec::new, |regs, (b, g)| g.unwrap_or_else(|| on_cpu(b, regs)))
                .collect();
        }
        for batch in todo.chunks(READ_BRICKS).filter(|_| tape.is_none()) {
            let pts: Vec<V3> = batch
                .iter()
                .flat_map(|&b| {
                    let p0 = first(b);
                    (0..NODES).map(move |n| {
                        let (x, y, z) = ((n as i64) % NB, (n as i64 / NB) % NB, n as i64 / (NB * NB));
                        p0 + V3::new(h * x as f64, h * y as f64, h * z as f64)
                    })
                })
                .collect();
            report.nodes += pts.len();
            let vals = self.src.read(&pts);
            fresh.par_extend(batch.par_iter().enumerate().map(|(i, _)| {
                let vs = &vals[i * NODES..(i + 1) * NODES];
                let ps = &pts[i * NODES..(i + 1) * NODES];
                let q: Vec<i16> = vs.iter().zip(ps).map(|(&v, &p)| quantize(v, clamp, || self.src.inside(p))).collect();
                Brick::of(&q)
            }));
        }
        {
            let mut kept = self.kept.lock().unwrap_or_else(|p| p.into_inner());
            if kept.len() + fresh.len() > KEPT {
                kept.clear();
            }
            for (&b, brick) in todo.iter().zip(&fresh) {
                kept.insert(name(b), brick.clone());
            }
        }
        // Assemble: slots in brick order.
        let mut atlas = Vec::new();
        let mut fresh_at: HashMap<[i64; 3], usize> = HashMap::new();
        for (i, &b) in todo.iter().enumerate() {
            fresh_at.insert(b, i);
        }
        let mut all: Vec<[i64; 3]> = read.clone();
        all.sort_by_key(|b| at(*b));
        for b in all {
            let brick = match fresh_at.get(&b) {
                Some(&i) => &fresh[i],
                None => &have[&b],
            };
            map[at(b)] = match brick {
                Brick::Air => AIR,
                Brick::Solid => SOLID,
                Brick::Words(w) => {
                    let slot = (atlas.len() / WORDS) as u32;
                    atlas.extend_from_slice(w);
                    if positive(w) {
                        slot | POSITIVE
                    } else {
                        slot
                    }
                }
            };
        }
        skips(&mut map, nb);
        report.seconds = t0.elapsed().as_secs_f64();
        (Level { e, h, lo, nb, map, atlas }, report)
    }

    /// The levels for a view (`levels_for`), coarsest baked first, finest first in the
    /// result.
    pub fn levels(&self, at: V3, pixel: f64, floor: i32) -> Vec<(Level, Baked)> {
        let mut out: Vec<(Level, Baked)> = levels_for(self.bounds, at, pixel, floor).into_iter().rev().map(|(e, lo, nb)| self.level(e, lo, nb)).collect();
        out.reverse();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::Model;

    fn cache(src: &str) -> Cache<Model> {
        let s = isc_field::read(src, &Default::default()).unwrap().solid;
        Cache::new(Model::new(s, crate::source::Read::Cpu))
    }

    /// Every stored node has the field's sign (the zero rule's at exact zeros), and every
    /// brick decided whole is wholly on its side.
    #[test]
    fn levels_keep_the_sign() {
        let c = cache("union() { cube(size = 10); multmatrix([[1, 0, 0, 10], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) cube(size = 10); }");
        for e in [-2, -1, 0] {
            let (lo, nb, _) = place(c.bounds(), 2f64.powi(e), c.bounds().center(), LEVEL_BRICKS);
            let (lv, rep) = c.level(e, lo, nb);
            assert!(rep.bricks_read > 0);
            let h = lv.h;
            let mut checked = 0;
            for z in 0..nb[2] {
                for y in 0..nb[1] {
                    for x in 0..nb[0] {
                        let b = [x, y, z];
                        let p0 = lo + V3::new(8.0 * h * x as f64, 8.0 * h * y as f64, 8.0 * h * z as f64);
                        let entry = lv.map[(x + nb[0] * (y + nb[1] * z)) as usize];
                        for n in (0..NODES).step_by(37) {
                            let (i, j, k) = ((n as i64) % NB, (n as i64 / NB) % NB, n as i64 / (NB * NB));
                            let p = p0 + V3::new(h * i as f64, h * j as f64, h * k as f64);
                            let inside = c.src.inside(p);
                            match lv.node(b, n) {
                                Some(v) => {
                                    assert!(v != 0.0, "a stored zero at {p:?}");
                                    assert_eq!(v < 0.0, inside, "the sign at {p:?} (e {e}): {v}");
                                    checked += 1;
                                }
                                None => {
                                    if entry == SOLID {
                                        assert!(inside, "solid brick has air at {p:?}");
                                    } else {
                                        assert!(!inside, "air brick has material at {p:?}");
                                    }
                                }
                            }
                        }
                    }
                }
            }
            assert!(checked > 0);
            // The crack at x = 10 is stored as material: nodes on it read below zero.
            let (lv2, _) = c.level(e, lo, nb);
            assert_eq!(lv.atlas, lv2.atlas, "a second bake from kept bricks differs");
        }
    }

    /// The GPU's bricks are the CPU's: the same sign at every node (near-zero nodes are read
    /// again in double precision, exact zeros by the zero rule), values within single
    /// precision, on a model using every kind of shape the interpreter reads. Skips without
    /// a GPU.
    #[test]
    fn gpu_bricks_are_the_cpu_bricks() {
        let src = "difference() {
            cube(size = [10, 8, 6], center = false);
            multmatrix([[0.6, -0.8, 0, 5], [0.8, 0.6, 0, 4], [0, 0, 1, -1], [0, 0, 0, 1]]) {
                cylinder($fn = 6, h = 8, r1 = 2, r2 = 2, center = false);
                cylinder(h = 8, r1 = 2, r2 = 1, center = false);
                sphere(r = 1);
                cube(size = 1);
                cube(size = [1, 2, 3]);
            }
            multmatrix([[2, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0.5, 0], [0, 0, 0, 1]]) sphere(r = 1);
            rotate_extrude() { polygon(points = [[0, 0], [3, 0], [0, 4]]); }
            linear_extrude(height = 2) { difference() { circle(r = 3); square(size = [1, 1]); } }
            polyhedron(points = [[6, 0, 0], [8, 0, 0], [6, 2, 0], [6, 0, 2]], faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]);
        }";
        gpu_bricks_match(isc_field::read(src, &Default::default()).unwrap().solid, &[-3, -2]);
    }

    /// The same for outlines: segments, quadratic and cubic pieces under the nonzero rule,
    /// extruded, through 2D and 3D maps, and revolved.
    #[test]
    fn gpu_outline_bricks_are_the_cpu_bricks() {
        gpu_bricks_match(isc_field::outline::specimen_solid(), &[-1, 0]);
    }

    /// The same for twisted and scaled extrusions and partial revolves (their lifts, the
    /// wedge's side and the sector choice).
    #[test]
    fn gpu_sweep_bricks_are_the_cpu_bricks() {
        gpu_bricks_match(isc_field::sweep::specimen_solid(), &[-2, -1]);
    }

    /// The same for springs and helical sweeps.
    #[test]
    fn gpu_helix_bricks_are_the_cpu_bricks() {
        gpu_bricks_match(isc_field::helix::specimen_solid(), &[-3, -2]);
    }

    /// The same for hulls: their bricks read as half-spaces, pieces' own fields and round
    /// cones on the GPU (`isc_tape::Tape::hull_aspects`) agree with the CPU's reads of the
    /// same tapes, and the rest are read on the CPU in both.
    #[test]
    fn gpu_hull_bricks_are_the_cpu_bricks() {
        let at = |x: f64, y: f64, z: f64| format!("multmatrix([[1, 0, 0, {x}], [0, 1, 0, {y}], [0, 0, 1, {z}], [0, 0, 0, 1]])");
        let mut corners = String::new();
        for k in 0..8 {
            let s = |b: usize, v: f64| if k & b == 0 { -v } else { v };
            corners += &format!("{} sphere(r = 1.5);", at(s(1, 4.0), s(2, 3.0), s(4, 1.5)));
        }
        let src = format!(
            "union() {{
                hull() {{ {corners} }}
                {} hull() {{ {} cylinder(h = 2, r1 = 2, r2 = 2, center = false); {} cylinder(h = 2, r1 = 2, r2 = 2, center = false); cube(size = [3, 3, 4], center = true); }}
            }}",
            at(0.0, 10.0, 0.0),
            at(-4.0, 0.0, 0.0),
            at(4.0, 1.0, 0.0),
        );
        let s = isc_field::read(&src, &isc_field::Options::default()).unwrap().solid;
        gpu_bricks_match(s, &[-4, -3]);
    }

    /// GPU bricks against CPU bricks of the same tapes. A brick that still reads a hull is
    /// read on the CPU in both caches, each to `read_tol` (its carried search stops where
    /// that is settled, which depends on the points read before), so two reads of a node may
    /// differ by twice that; the sign is the same everywhere (aspects included:
    /// `bake::reads_aspects`).
    fn gpu_bricks_match(s: isc_field::Solid, levels: &[i32]) {
        let gpu = Cache::new(Model::new(s.clone(), crate::source::Read::Gpu));
        if gpu.src.gpu_bake().is_none() {
            eprintln!("skipped: no GPU");
            return;
        }
        let cpu = Cache::new(Model::new(s, crate::source::Read::Cpu));
        let b = cpu.bounds();
        let scale = b.size().len().max(b.min.abs().max(b.max.abs()).len());
        for &e in levels {
            let (lo, nb, _) = place(b, 2f64.powi(e), b.center(), LEVEL_BRICKS);
            let ((g, rep), (c, _)) = (gpu.level(e, lo, nb), cpu.level(e, lo, nb));
            assert!(rep.bricks_gpu > 0);
            let clamp = clamp_of(g.h);
            let hulls = cpu.src.tape().is_some_and(|t| !t.aspects.is_empty());
            let tol = 3.0 * clamp / 32767.0 + 1e-6 * scale + if hulls { 2.0 * read_tol(clamp) } else { 0.0 };
            let whole = |lv: &Level, bk: [i64; 3]| match lv.map[(bk[0] + nb[0] * (bk[1] + nb[1] * bk[2])) as usize] {
                SOLID => -clamp,
                _ => clamp,
            };
            let mut compared = 0;
            for z in 0..nb[2] {
                for y in 0..nb[1] {
                    for x in 0..nb[0] {
                        let bk = [x, y, z];
                        for n in 0..NODES {
                            let (vg, vc) = (g.node(bk, n).unwrap_or_else(|| whole(&g, bk)), c.node(bk, n).unwrap_or_else(|| whole(&c, bk)));
                            // A hull's read leaves the sign to the zero rule within
                            // `isc_field::hull::SIGN` of its size of its surface, and at a
                            // point on a face's plane within the read tolerance past its edge
                            // (`Convex::sd_within`): there two reads may differ.
                            let gray = read_tol(clamp) + 1.5 * clamp / 32767.0;
                            assert!((vg < 0.0) == (vc < 0.0) || (hulls && vg.abs() <= gray && vc.abs() <= gray), "the sign at brick {bk:?} node {n} (e {e}): GPU {vg}, CPU {vc}");
                            assert!((vg - vc).abs() <= tol, "brick {bk:?} node {n} (e {e}): GPU {vg}, CPU {vc}");
                            compared += 1;
                        }
                    }
                }
            }
            assert!(compared > 0);
        }
    }

    #[test]
    fn placement_and_levels() {
        let b = Aabb::new(V3::ZERO, V3::new(200.0, 125.0, 5.0));
        let ls = levels_for(b, V3::new(100.0, 60.0, 2.5), 0.05, -20);
        assert!(ls.len() > 1);
        assert_eq!(ls[0].0, (0.05f64).log2().round() as i32);
        let last = ls.last().unwrap();
        assert!(place(b, 2f64.powi(last.0), V3::new(100.0, 60.0, 2.5), LEVEL_BRICKS).2);
    }
}
