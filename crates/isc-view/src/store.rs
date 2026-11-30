//! The cache kept on the GPU, baked a batch at a time (M2 steps 3b and 4, docs/ROADMAP.md).
//!
//! - **One atlas on the renderer's device.** Bricks are baked straight into their slots
//!   (`GpuBake::bake_into`); nothing but a word of flags a brick and the nodes left to the
//!   double-precision read come back.
//! - **Bricks are kept** by level and grid position (`resident`). A level placed anew finds
//!   every brick it had before and bakes only those it gains, so a pan or a zoom bakes the
//!   new ground, not the whole level again.
//! - **A batch at a time.** Bricks waiting to be baked are ABSENT in their level's map, and
//!   the caster reads the next coarser level there, so the view never shows a hole. Each
//!   `step` bakes at most a batch, a few milliseconds of GPU time, coarse levels before fine
//!   and the bricks nearest the view's center first; `publish` hands the maps that changed
//!   to the window, which writes them and draws.
//! - **A level is shown whole.** Each cell size has two regions in the map buffer: one
//!   holds the version on screen, the other the next version while its bricks bake. A
//!   version reaches the window only once complete (`publish`), so the view sharpens a
//!   level at a time, never as a patchwork of cell sizes; only the coarsest level's first
//!   version is shown as it comes, so the screen is never empty.
//! - **Splits are kept too** (`Chunk`): how a level's space splits into air, material and
//!   bricks to read, with each brick's tape, depends on the model alone, so it is kept in
//!   chunks of 8 x 8 x 8 bricks on the level's grid. A level placed anew (the view moved)
//!   splits only the chunks it gains, as a game's clipmap scrolls; which bricks it wants (in
//!   view, outside the finer level) is chosen again, every level at once.
//! - **A slot is reused only once no drawn map points at it.** Slots evicted from bricks no
//!   current level uses wait until the window has applied a publish made after they were
//!   dropped (`applied`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use isc_field::geom::V3;
use isc_field::Solid;
use isc_tape::Op;
use rayon::prelude::*;

use crate::bake::{GpuBake, BATCH, NOT_AIR, NOT_POSITIVE, NOT_SOLID};
use crate::cache::{clamp_of, levels_for, node_at, positive, skips, Brick, Cache, ABSENT, AIR, B, LEVEL_BRICKS, MAX_LEVELS, NODES, POSITIVE, SKIP, SLOT_MASK, SOLID, WORDS, ERROR_SHIFT};
use crate::source::{FieldSource, Model, Read};

/// Bricks a step bakes: a few milliseconds of GPU time, so frames keep coming while a view
/// sharpens.
pub const STEP_BRICKS: usize = 2048;

/// Map entries a level's region of the map buffer holds (its most bricks).
pub const REGION: usize = (LEVEL_BRICKS * LEVEL_BRICKS * LEVEL_BRICKS) as usize;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Res {
    /// The map entry: a slot, with `POSITIVE` where every node is above zero.
    Slot(u32),
    Air,
    Solid,
}

type Key = (i32, [i64; 3]);

/// A quick hash for grid keys (Rust's default hash is made to resist attack, at a cost the
/// planner pays on every brick).
#[derive(Default)]
struct Quick(u64);

impl Hasher for Quick {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut w = [0u8; 8];
            w[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(w));
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_i64(&mut self, x: i64) {
        self.write_u64(x as u64);
    }
    fn write_i32(&mut self, x: i32) {
        self.write_u64(x as u64);
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(x as u64);
    }
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }
}

type QuickMap<K, V> = HashMap<K, V, BuildHasherDefault<Quick>>;

/// A level's bricks chosen for a view: its exponent, its map, the bricks to bake, and how
/// many it found baked.
type Chosen = (i32, Vec<u32>, Vec<[i64; 3]>, usize);

/// Bricks to a chunk's side.
const CHUNK: i64 = 8;
/// Chunks kept, at most, before the store of them starts again.
const CHUNKS: usize = 20_000;

/// How a chunk of a level splits (`Cache::descend` over it): each brick's map entry (boxes
/// decided whole AIR or SOLID) and, for the bricks to read, its tape.
struct Chunk {
    map: Vec<u32>,
    tapes: Vec<Option<Arc<Vec<Op>>>>,
}

fn chunk_at(b: [i64; 3]) -> usize {
    (b[0] + CHUNK * (b[1] + CHUNK * b[2])) as usize
}

struct Placed {
    /// Which of its cell size's two map regions this version is written to.
    side: u32,
    h: f64,
    lo: V3,
    nb: [i64; 3],
    g0: [i64; 3],
    /// The split's map (boxes decided whole), the bricks it would read, and their tapes
    /// (by map entry): kept, so a view that moves without moving the level only chooses
    /// bricks again.
    base: Vec<u32>,
    read: Vec<[i64; 3]>,
    map: Vec<u32>,
    /// Bricks still to bake, the nearest the view's center last.
    todo: Vec<[i64; 3]>,
    tapes: Vec<Option<Arc<Vec<Op>>>>,
    dirty: bool,
}

impl Placed {
    fn at(&self, b: [i64; 3]) -> usize {
        (b[0] + self.nb[0] * (b[1] + self.nb[1] * b[2])) as usize
    }

    fn first(&self, b: [i64; 3]) -> V3 {
        let side = B as f64 * self.h;
        self.lo + V3::new(side * b[0] as f64, side * b[1] as f64, side * b[2] as f64)
    }
}

/// How levels are chosen for a view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lod {
    /// Each level about the orbit's center, cells a pixel wide there (icam-sim's clipmaps).
    Pivot,
    /// By distance from the eye: each level where its cells are about a pixel wide, only
    /// the bricks the view can see (the default).
    Eye,
}

/// The choice of levels in use: `Lod::Eye`, or `Lod::Pivot` where the ISC_LOD environment
/// variable says `pivot` (to compare the two on the same views).
pub fn lod() -> Lod {
    match std::env::var("ISC_LOD").as_deref() {
        Ok("pivot") => Lod::Pivot,
        _ => Lod::Eye,
    }
}

/// How much wider than the screen, and how far either side of its band of distance, a
/// level's bricks are chosen: a small turn or zoom needs no new bake.
const MARGIN: f64 = 1.25;

/// What a view sees, for choosing levels and bricks by distance from the eye.
#[derive(Clone, Copy, Debug)]
pub struct Sight {
    pub eye: V3,
    fwd: V3,
    right: V3,
    up: V3,
    /// Half the view's width and height over depth.
    tx: f64,
    ty: f64,
    /// A pixel's width over distance.
    pub alpha: f64,
}

impl Sight {
    pub fn new(cam: &crate::gpu::Camera, w: u32, h: u32) -> Sight {
        let (fwd, right, up) = cam.frame();
        let ty = (cam.fov.to_radians() / 2.0).tan();
        let tx = ty * w.max(1) as f64 / h.max(1) as f64;
        Sight { eye: cam.eye(), fwd, right, up, tx, ty, alpha: 2.0 * ty / h.max(1) as f64 }
    }

    /// Whether any of the box may be in view, the view widened by MARGIN all round.
    pub fn sees(&self, b: isc_field::geom::Aabb) -> bool {
        let cs = b.corners();
        let rel: Vec<(f64, f64, f64)> = cs.iter().map(|&c| {
            let v = c - self.eye;
            (v.dot(self.fwd), v.dot(self.right), v.dot(self.up))
        }).collect();
        let (tx, ty) = (self.tx * MARGIN, self.ty * MARGIN);
        !(rel.iter().all(|r| r.0 <= 0.0)
            || rel.iter().all(|r| r.1 > tx * r.0)
            || rel.iter().all(|r| -r.1 > tx * r.0)
            || rel.iter().all(|r| r.2 > ty * r.0)
            || rel.iter().all(|r| -r.2 > ty * r.0))
    }
}

/// A level's placement, and the box of the finer level inside it (whose bricks it need not
/// bake: the caster reads the finest level holding a point).
#[derive(Clone, Copy, Debug)]
struct Choice {
    e: i32,
    lo: V3,
    nb: [i64; 3],
    inner: Option<isc_field::geom::Aabb>,
}

/// Points of the model the view sees: the exact field traced along a coarse grid of rays
/// (`isc_render::trace`), with their distances from the eye.
fn seen(solid: &Solid, s: &Sight, reach: f64) -> Vec<(V3, f64)> {
    let (nx, ny) = (24, 16);
    (0..nx * ny)
        .into_par_iter()
        .filter_map(|i| {
            let (x, y) = ((i % nx) as f64 + 0.5, (i / nx) as f64 + 0.5);
            let (u, v) = (2.0 * x / nx as f64 - 1.0, 1.0 - 2.0 * y / ny as f64);
            let d = (s.fwd + s.right * (u * s.tx) + s.up * (v * s.ty)).unit();
            let p = isc_render::trace(solid, s.eye, d, 0.0, reach, reach * 1e-6).0?;
            Some((p, (p - s.eye).len()))
        })
        .collect()
}

/// The levels for a view by distance from the eye, finest first.
///
/// A level of cells of side h is right where a pixel is about h wide: from h / alpha /
/// sqrt 2 to h / alpha * sqrt 2 from the eye. A level of `n` bricks a side cannot cover all
/// of that at a pixel a cell (the view's width there is about 150 bricks of it), so the
/// levels nest outward from the surface nearest the eye: the finest is the one the nearest
/// visible point wants, placed about it; each coarser one is placed about the nearest
/// visible point in its own band (or beyond), as near it as still holds the finer level's
/// box, so whatever a level cannot reach falls to the next, twice its cell, and no further.
/// The coarsest holds the whole model. Near surfaces get the fine cells, far ones the
/// coarse, as perspective asks.
fn choose(b: isc_field::geom::Aabb, s: &Sight, seen: &[(V3, f64)], floor: i32, n: i64) -> Vec<Choice> {
    // The finest cell at which one level holds the whole model: the coarsest level.
    let mut whole = floor;
    while !crate::cache::place(b, 2f64.powi(whole), b.center(), n).2 {
        whole += 1;
    }
    let near = seen.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let first = if near.is_finite() { ((near * s.alpha).log2().round() as i32).clamp(floor, whole) } else { whole };
    let mut out: Vec<Choice> = Vec::new();
    let mut held: Option<isc_field::geom::Aabb> = None;
    for e in first..whole {
        let h = 2f64.powi(e);
        let d0 = if e == first { 0.0 } else { h / s.alpha / std::f64::consts::SQRT_2 / MARGIN };
        let side = B as f64 * h;
        let extent = side * n as f64;
        // The nearest visible point at or beyond the band's near edge.
        let mut at = seen.iter().filter(|p| p.1 >= d0).min_by(|a, c| a.1.total_cmp(&c.1)).map_or_else(|| held.map_or(b.center(), |f| f.center()), |p| p.0);
        if let Some(f) = held {
            // As near that as still holds the finer level's box (grown by a brick).
            let f = f.grow(side);
            let lo = V3::new(f.max.x - extent * 0.5, f.max.y - extent * 0.5, f.max.z - extent * 0.5);
            let hi = V3::new(f.min.x + extent * 0.5, f.min.y + extent * 0.5, f.min.z + extent * 0.5);
            at = V3::new(
                if lo.x <= hi.x { at.x.clamp(lo.x, hi.x) } else { f.center().x },
                if lo.y <= hi.y { at.y.clamp(lo.y, hi.y) } else { f.center().y },
                if lo.z <= hi.z { at.z.clamp(lo.z, hi.z) } else { f.center().z },
            );
        }
        let (lo, nb, _) = crate::cache::place(b, h, at, n);
        out.push(Choice { e, lo, nb, inner: held });
        held = Some(isc_field::geom::Aabb::new(lo, lo + V3::new(side * nb[0] as f64, side * nb[1] as f64, side * nb[2] as f64)));
    }
    let (lo, nb, _) = crate::cache::place(b, 2f64.powi(whole), b.center(), n);
    out.push(Choice { e: whole, lo, nb, inner: held });
    out
}

/// Where the bricks' tapes are kept for the caster, in one buffer of 16-byte entries:
/// first a header for each atlas slot (where its tape starts, how long; 0: none), then
/// chunks of 16, 32 and 64 instructions, one taken for each brick baked with a tape and
/// given back when its slot is baked into again. Most tapes are short (the plate's finer
/// levels nearly all under 8), so chunks of each size are kept in proportion: a slot's
/// worth of 16s, an eighth of 32s, a sixteenth of 64s. Where a size runs out, a brick keeps
/// no tape and its hits stay as the cache has them.
struct Pool {
    base: [u32; 3],
    count: [u32; 3],
    fresh: [u32; 3],
    free: [Vec<u32>; 3],
    held: QuickMap<u32, (usize, u32)>,
}

const CHUNKS_OF: [u32; 3] = [16, 32, 64];

impl Pool {
    fn new(slots: u32) -> Pool {
        let count = [slots, slots / 8 + 1, slots / 16 + 1];
        let mut base = [0u32; 3];
        let mut at = slots;
        for k in 0..3 {
            base[k] = at;
            at += count[k] * CHUNKS_OF[k];
        }
        Pool { base, count, fresh: [0; 3], free: [Vec::new(), Vec::new(), Vec::new()], held: QuickMap::default() }
    }

    /// Entries the buffer takes.
    fn entries(&self) -> u64 {
        (self.base[2] + self.count[2] * CHUNKS_OF[2]) as u64
    }

    /// A chunk for a tape of n instructions, held for `slot`: where it starts.
    fn take(&mut self, slot: u32, n: usize) -> Option<u32> {
        let k = CHUNKS_OF.iter().position(|&c| n <= c as usize)?;
        let c = match self.free[k].pop() {
            Some(c) => c,
            None if self.fresh[k] < self.count[k] => {
                self.fresh[k] += 1;
                self.fresh[k] - 1
            }
            None => return None,
        };
        self.held.insert(slot, (k, c));
        Some(self.base[k] + c * CHUNKS_OF[k])
    }

    fn release(&mut self, slot: u32) {
        if let Some((k, c)) = self.held.remove(&slot) {
            self.free[k].push(c);
        }
    }
}

/// The version of a cell size on screen.
struct Shown {
    lo: V3,
    h: f64,
    nb: [i64; 3],
    g0: [i64; 3],
    side: u32,
    map: Vec<u32>,
}

/// A level as the caster reads it.
#[derive(Clone, Copy, Debug)]
pub struct LevelMeta {
    pub lo: V3,
    pub h: f64,
    pub nb: [u32; 3],
    /// Where its map starts in the map buffer (entries).
    pub offset: u32,
}

/// What the window applies: the levels (finest first) and the maps that changed.
pub struct Publish {
    pub gen: u64,
    pub levels: Vec<LevelMeta>,
    pub maps: Vec<(u32, Vec<u32>)>,
}

/// What a store has done, for reports.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// Bricks baked, on the GPU and on the CPU (tapes too long for the GPU).
    pub baked: usize,
    pub on_cpu: usize,
    /// Bricks a placement found already baked.
    pub reused: usize,
    /// Nodes read again in double precision.
    pub rechecked: usize,
    /// Bricks the store holds with values, and its capacity.
    pub held: usize,
    pub capacity: usize,
    /// The longest a step's dispatch took on the GPU, read back included (seconds): what a
    /// frame may wait behind.
    pub longest_bake: f64,
}

pub struct Store {
    pub cache: Arc<Cache<Model>>,
    bake: GpuBake,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: String,
    pub atlas: wgpu::Buffer,
    pub map: wgpu::Buffer,
    /// The bricks' tapes, for the caster to trace the exact field on (`Pool`).
    pub tapes: wgpu::Buffer,
    pool: Pool,
    /// The frame the caster reads in (the model's low corner), for single precision.
    pub origin: V3,
    capacity: u32,
    /// Slots never used start here.
    fresh: u32,
    free: Vec<u32>,
    /// Slots free once the window has applied this publish.
    waiting: Vec<(u64, u32)>,
    resident: QuickMap<Key, Res>,
    owner: QuickMap<u32, Key>,
    /// Levels' splits, by chunk.
    chunks: QuickMap<Key, Arc<Chunk>>,
    placed: BTreeMap<i32, Placed>,
    /// The versions on screen, by cell exponent.
    shown: BTreeMap<i32, Shown>,
    gen: u64,
    /// The newest publish the window has applied (set by the window).
    pub applied: Arc<AtomicU64>,
    resolve: f64,
    pub stats: Stats,
}

/// Works a map's air skips out again: skip entries back to air, then `skips`.
fn reskip(map: &mut [u32], nb: [i64; 3]) {
    for m in map.iter_mut() {
        if *m >= SKIP && *m <= SKIP | 255 {
            *m = AIR;
        }
    }
    skips(map, nb);
}

/// The map buffer's region for a version of a level of cell exponent e on `side` (0 or
/// 1): the levels of one view are at most MAX_LEVELS consecutive exponents, so no two
/// share one.
fn region(e: i32, side: u32) -> u32 {
    ((e.rem_euclid(MAX_LEVELS as i32) as usize * 2 + side as usize) * REGION) as u32
}

impl Store {
/// The most bytes the brick atlas may take: ISC_ATLAS_MB megabytes, 256 by default (the
/// device's own limits cap it further). A large, finely detailed surface can need more for
/// its finest levels; 1024 made such a model render cleanly but crawled an integrated GPU,
/// so more is opt-in.
pub fn atlas_budget() -> u64 {
    std::env::var("ISC_ATLAS_MB").ok().and_then(|v| v.parse::<u64>().ok()).filter(|&m| m > 0).unwrap_or(256) << 20
}

    /// A store for this model on the renderer's device, its atlas at most `budget` bytes.
    pub fn new(solid: Solid, device: wgpu::Device, queue: wgpu::Queue, adapter: String, budget: u64) -> Result<Store, String> {
        let model = Model::new(solid, Read::Cpu);
        let resolve = model.resolve();
        let cache = Arc::new(Cache::new(model));
        let tape = cache.src.tape().ok_or("the model has no tape")?;
        let bake = GpuBake::on(device.clone(), queue.clone(), adapter.clone(), tape)?;
        let limits = device.limits();
        let most = budget.min(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let slot_bytes = (WORDS * 4) as u64;
        let capacity = (most / slot_bytes).min(u32::MAX as u64 / 2) as u32;
        let atlas = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("brick atlas"),
            size: capacity as u64 * slot_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let pool = Pool::new(capacity);
        let tapes = device.create_buffer(&wgpu::BufferDescriptor { label: Some("brick tapes"), size: pool.entries() * 16, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let map = device.create_buffer(&wgpu::BufferDescriptor { label: Some("brick map"), size: (2 * MAX_LEVELS * REGION * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let b = cache.bounds();
        let origin = if b.is_empty() { V3::ZERO } else { b.min };
        Ok(Store {
            cache,
            bake,
            device,
            queue,
            adapter,
            atlas,
            map,
            tapes,
            pool,
            origin,
            capacity,
            fresh: 0,
            free: Vec::new(),
            waiting: Vec::new(),
            resident: QuickMap::default(),
            owner: QuickMap::default(),
            chunks: QuickMap::default(),
            placed: BTreeMap::new(),
            shown: BTreeMap::new(),
            gen: 0,
            applied: Arc::new(AtomicU64::new(0)),
            resolve,
            stats: Stats { capacity: capacity as usize, ..Default::default() },
        })
    }

    /// The levels for a view whose pixels are `pixel` mm wide at `at` (`levels_for`): those
    /// placed as before stay as they are; the rest are split anew, every brick already
    /// baked found, the others queued, nearest `at` first.
    pub fn plan(&mut self, at: V3, pixel: f64) {
        let b = self.cache.bounds();
        if b.is_empty() {
            self.placed.clear();
            return;
        }
        let floor = (b.size().len() * 1e-6).log2().floor() as i32;
        let want: Vec<Choice> = levels_for(b, at, pixel, floor).into_iter().map(|(e, lo, nb)| Choice { e, lo, nb, inner: None }).collect();
        self.place(want, None, at);
    }

    /// The levels for a view (`Lod`): of a w x h view through `cam`.
    pub fn plan_view(&mut self, cam: &crate::gpu::Camera, w: u32, h: u32, lod: Lod) {
        let b = self.cache.bounds();
        if b.is_empty() {
            self.placed.clear();
            return;
        }
        match lod {
            Lod::Pivot => self.plan(cam.target, cam.pixel(h)),
            Lod::Eye => {
                let s = Sight::new(cam, w, h);
                let floor = (b.size().len() * 1e-6).log2().floor() as i32;
                let reach = (s.eye - b.center()).len() + b.size().len();
                let pts = seen(&self.cache.src.solid, &s, reach);
                let want = choose(b, &s, &pts, floor, LEVEL_BRICKS);
                // Bricks nearest the eye first: they are the largest on screen.
                self.place(want, Some(s), s.eye);
            }
        }
    }

    /// Places these levels: those placed as before keep their descent; the rest are split
    /// anew. In each, every brick it wants (with `sight`, those in view and not inside the
    /// finer level's box) is found baked or queued, nearest `at` first; the rest are ABSENT.
    fn place(&mut self, want: Vec<Choice>, sight: Option<Sight>, at: V3) {
        self.placed.retain(|e, _| want.iter().any(|w| w.e == *e));
        self.shown.retain(|e, _| want.iter().any(|w| w.e == *e));
        let fresh: Vec<Choice> = want.iter().copied().filter(|c| self.placed.get(&c.e).is_none_or(|p| p.lo != c.lo || p.nb != c.nb)).collect();
        // The chunks the fresh placements need and the store lacks: split, all at once.
        let b = self.cache.bounds();
        let grid = |e: i32, lo: V3| {
            let h = 2f64.powi(e);
            let (o, side) = (b.min - V3::new(h, h, h), B as f64 * h);
            [((lo.x - o.x) / side).round() as i64, ((lo.y - o.y) / side).round() as i64, ((lo.z - o.z) / side).round() as i64]
        };
        let needed = |chunks: &QuickMap<Key, Arc<Chunk>>| {
            let mut need: HashSet<Key, BuildHasherDefault<Quick>> = HashSet::default();
            for c in &fresh {
                let g0 = grid(c.e, c.lo);
                let (c0, c1) = ([0, 1, 2].map(|k| g0[k].div_euclid(CHUNK)), [0, 1, 2].map(|k| (g0[k] + c.nb[k] - 1).div_euclid(CHUNK)));
                for z in c0[2]..=c1[2] {
                    for y in c0[1]..=c1[1] {
                        for x in c0[0]..=c1[0] {
                            if !chunks.contains_key(&(c.e, [x, y, z])) {
                                need.insert((c.e, [x, y, z]));
                            }
                        }
                    }
                }
            }
            need
        };
        let mut need = needed(&self.chunks);
        if self.chunks.len() + need.len() > CHUNKS {
            self.chunks.clear();
            need = needed(&self.chunks);
        }
        let cache = &self.cache;
        let made: Vec<(Key, Arc<Chunk>)> = need
            .into_par_iter()
            .map(|(e, cp)| {
                let h = 2f64.powi(e);
                let side = B as f64 * h;
                let lo = b.min - V3::new(h, h, h) + V3::new(side * (cp[0] * CHUNK) as f64, side * (cp[1] * CHUNK) as f64, side * (cp[2] * CHUNK) as f64);
                let d = cache.descend(e, lo, [CHUNK; 3]);
                let mut tapes = vec![None; (CHUNK * CHUNK * CHUNK) as usize];
                for (bk, t) in d.tapes {
                    tapes[chunk_at(bk)] = Some(t);
                }
                ((e, cp), Arc::new(Chunk { map: d.map, tapes }))
            })
            .collect();
        self.chunks.extend(made);
        // Fresh placements put together from their chunks.
        let chunks = &self.chunks;
        let built: Vec<(i32, Placed)> = fresh
            .par_iter()
            .map(|c| {
                let g0 = grid(c.e, c.lo);
                let n = (c.nb[0] * c.nb[1] * c.nb[2]) as usize;
                let (mut base, mut read, mut tapes) = (vec![AIR; n], Vec::new(), vec![None; n]);
                for z in 0..c.nb[2] {
                    for y in 0..c.nb[1] {
                        for x in 0..c.nb[0] {
                            let gp = [x + g0[0], y + g0[1], z + g0[2]];
                            let ck = chunks.get(&(c.e, gp.map(|v| v.div_euclid(CHUNK)))).expect("split above");
                            let li = chunk_at(gp.map(|v| v.rem_euclid(CHUNK)));
                            let i = (x + c.nb[0] * (y + c.nb[1] * z)) as usize;
                            base[i] = ck.map[li];
                            if let Some(t) = &ck.tapes[li] {
                                read.push([x, y, z]);
                                tapes[i] = Some(t.clone());
                            }
                        }
                    }
                }
                (c.e, Placed { side: 0, h: 2f64.powi(c.e), lo: c.lo, nb: c.nb, g0, base: base.clone(), read, map: base, todo: Vec::new(), tapes, dirty: true })
            })
            .collect();
        self.placed.extend(built);
        // Each level's bricks chosen: those it wants found baked or queued, nearest `at`
        // first; every level at once.
        let coarsest = want.last().map(|l| l.e);
        let (placed, resident) = (&self.placed, &self.resident);
        let chosen: Vec<Chosen> = want
            .par_iter()
            .map(|c| {
                let p = &placed[&c.e];
                let mut map = p.base.clone();
                let side = B as f64 * p.h;
                let mut keyed: Vec<(f64, [i64; 3])> = Vec::new();
                let mut found = 0;
                for &bk in &p.read {
                    let i = p.at(bk);
                    let lo = p.first(bk);
                    let brick = isc_field::geom::Aabb::new(lo, lo + V3::new(side, side, side));
                    // The coarsest level keeps every brick: there is always a level to draw
                    // from, whatever the view turns to before it is planned again.
                    let wanted = match sight {
                        Some(s) if Some(c.e) != coarsest => s.sees(brick) && !c.inner.is_some_and(|f| f.min.x <= brick.min.x && f.min.y <= brick.min.y && f.min.z <= brick.min.z && f.max.x >= brick.max.x && f.max.y >= brick.max.y && f.max.z >= brick.max.z),
                        _ => true,
                    };
                    if !wanted {
                        map[i] = ABSENT;
                        continue;
                    }
                    let key = (c.e, [bk[0] + p.g0[0], bk[1] + p.g0[1], bk[2] + p.g0[2]]);
                    map[i] = match resident.get(&key) {
                        Some(Res::Slot(s)) => {
                            found += 1;
                            *s
                        }
                        Some(Res::Air) => {
                            found += 1;
                            AIR
                        }
                        Some(Res::Solid) => {
                            found += 1;
                            SOLID
                        }
                        None => {
                            keyed.push(((lo + V3::new(side, side, side) * 0.5 - at).len(), bk));
                            ABSENT
                        }
                    };
                }
                keyed.sort_by(|a, c| c.0.total_cmp(&a.0));
                // Air skips now, ABSENT counting as not air: they stay right as bricks come
                // (one baked to air only leaves them shorter than they could be), and are
                // worked out again once the level is whole.
                skips(&mut map, p.nb);
                (c.e, map, keyed.into_iter().map(|(_, bk)| bk).collect(), found)
            })
            .collect();
        for (e, map, todo, found) in chosen {
            let side = self.shown.get(&e).map_or(0, |v| 1 - v.side);
            let p = self.placed.get_mut(&e).expect("placed above");
            // The next version goes beside the one on screen.
            p.side = side;
            p.map = map;
            p.todo = todo;
            p.dirty = true;
            self.stats.reused += found;
        }
    }

    /// The model edited (M2 step 4, the engine's edit invalidation): its new tape is compared
    /// with the last (`isc_tape::Tape::changes`), and only bricks within a clamp of what
    /// changed are dropped; the rest stay, and the levels are placed again from them.
    /// Returns how many kept bricks were dropped, or None where everything was (a change
    /// with no box, or a model whose box moved, which moves every level's grid).
    pub fn reload(&mut self, solid: Solid) -> Result<Option<usize>, String> {
        let model = Model::new(solid, Read::Cpu);
        let cache = Arc::new(Cache::new(model));
        let (old, new) = (self.cache.src.tape().ok_or("no tape")?, cache.src.tape().ok_or("no tape")?);
        let moved = cache.bounds() != self.cache.bounds();
        let changes = if moved { isc_tape::Changes::All } else { new.changes(old) };
        let bake = GpuBake::on(self.device.clone(), self.queue.clone(), self.adapter.clone(), new)?;
        let dropped = match &changes {
            isc_tape::Changes::None => Some(0),
            isc_tape::Changes::All => None,
            isc_tape::Changes::Boxes(boxes) => {
                let b = cache.bounds();
                let hit = |key: &Key| {
                    let h = 2f64.powi(key.0);
                    let side = B as f64 * h;
                    let o = b.min - V3::new(h, h, h);
                    let lo = o + V3::new(side * key.1[0] as f64, side * key.1[1] as f64, side * key.1[2] as f64);
                    let brick = isc_field::geom::Aabb::new(lo, lo + V3::new(side, side, side)).grow(clamp_of(h));
                    boxes.iter().any(|x| !x.intersect(brick).is_empty())
                };
                let gone: Vec<Key> = self.resident.keys().filter(|k| hit(k)).copied().collect();
                // Splits of chunks near what changed go too.
                self.chunks.retain(|(e, cp), _| {
                    let h = 2f64.powi(*e);
                    let side = B as f64 * h * CHUNK as f64;
                    let lo = b.min - V3::new(h, h, h) + V3::new(side * cp[0] as f64, side * cp[1] as f64, side * cp[2] as f64);
                    let chunk = isc_field::geom::Aabb::new(lo, lo + V3::new(side, side, side)).grow(clamp_of(h));
                    !boxes.iter().any(|x| !x.intersect(chunk).is_empty())
                });
                Some(gone.len()).inspect(|_| {
                    for k in &gone {
                        if let Some(Res::Slot(s)) = self.resident.remove(k) {
                            self.owner.remove(&(s & SLOT_MASK));
                            self.waiting.push((self.gen + 1, s & SLOT_MASK));
                        }
                    }
                })
            }
        };
        if dropped.is_none() {
            self.chunks.clear();
            for (s, _) in self.owner.drain() {
                self.waiting.push((self.gen + 1, s));
            }
            self.resident.clear();
        }
        let resolve = cache.src.resolve();
        self.cache = cache;
        self.bake = bake;
        self.resolve = resolve;
        // Every level placed again: their tapes, and the boxes decided whole, are the new
        // model's; what is on screen shows the old model, and goes as the new versions come.
        self.placed.clear();
        self.shown.clear();
        Ok(dropped)
    }

    /// Whether every brick of every level placed is baked.
    pub fn done(&self) -> bool {
        self.placed.values().all(|p| p.todo.is_empty())
    }

    /// Whether the atlas is full of bricks the view uses: baking stops there, the finest
    /// levels short of bricks (read from coarser ones).
    pub fn full(&self) -> bool {
        self.free.is_empty() && self.fresh >= self.capacity && self.waiting.is_empty()
    }

    /// Bricks waiting, over all levels.
    pub fn waiting(&self) -> usize {
        self.placed.values().map(|p| p.todo.len()).sum()
    }

    /// A slot to bake into, or None until the window catches up (or the store is full of
    /// bricks the view uses).
    fn slot(&mut self) -> Option<u32> {
        if self.free.is_empty() {
            let applied = self.applied.load(Ordering::Acquire);
            let free = &mut self.free;
            self.waiting.retain(|&(g, s)| {
                if g <= applied {
                    free.push(s);
                }
                g > applied
            });
        }
        if let Some(s) = self.free.pop() {
            return Some(s);
        }
        if self.fresh < self.capacity {
            self.fresh += 1;
            return Some(self.fresh - 1);
        }
        None
    }

    /// Drops up to `n` kept bricks no level placed now uses; their slots come free once the
    /// window has applied the next publish.
    fn evict(&mut self, n: usize) {
        let (placed, shown) = (&self.placed, &self.shown);
        let holds = |g0: [i64; 3], nb: [i64; 3], map: &[u32], key: &Key, s: u32| {
            let bk = [key.1[0] - g0[0], key.1[1] - g0[1], key.1[2] - g0[2]];
            (0..3).all(|i| bk[i] >= 0 && bk[i] < nb[i]) && {
                let m = map[(bk[0] + nb[0] * (bk[1] + nb[1] * bk[2])) as usize];
                m < SKIP && m & SLOT_MASK == s
            }
        };
        // Bricks the versions being baked use, and those on screen (maybe older placements).
        let used = |key: &Key, s: u32| {
            placed.get(&key.0).is_some_and(|p| holds(p.g0, p.nb, &p.map, key, s)) || shown.get(&key.0).is_some_and(|v| holds(v.g0, v.nb, &v.map, key, s))
        };
        let gone: Vec<(u32, Key)> = self.owner.iter().filter(|(s, k)| !used(k, **s)).take(n).map(|(s, k)| (*s, *k)).collect();
        for (s, k) in gone {
            self.owner.remove(&s);
            self.resident.remove(&k);
            self.waiting.push((self.gen + 1, s));
        }
    }

    /// Bakes at most `most` bricks of the coarsest level with bricks waiting, nearest the
    /// view's center first. Returns how many it baked (0: nothing waiting, or no slot free
    /// until the window applies the next publish).
    pub fn step(&mut self, most: usize) -> Result<usize, String> {
        let Some((&e, _)) = self.placed.iter().rev().find(|(_, p)| !p.todo.is_empty()) else { return Ok(0) };
        let want = most.min(BATCH).min(self.placed[&e].todo.len());
        // Slots for them: free ones, fresh ones, then evicted ones once the window lets go.
        let mut slots = Vec::with_capacity(want);
        while slots.len() < want {
            match self.slot() {
                Some(s) => slots.push(s),
                None => break,
            }
        }
        if slots.len() < want && self.waiting.len() < BATCH {
            self.evict(2 * BATCH);
        }
        if slots.is_empty() {
            return Ok(0);
        }
        let p = self.placed.get_mut(&e).expect("chosen above");
        let take = slots.len();
        let bricks: Vec<[i64; 3]> = (0..take).filter_map(|_| p.todo.pop()).collect();
        let (h, clamp) = (p.h, clamp_of(p.h));
        let tape = self.cache.src.tape().expect("a store's model has a tape");
        let tapes: Vec<Arc<Vec<Op>>> = bricks.iter().map(|&b| p.tapes[p.at(b)].clone().expect("a brick to read has a tape")).collect();
        let origins: Vec<V3> = bricks.iter().map(|&b| p.first(b)).collect();
        let (gpu, cpu): (Vec<usize>, Vec<usize>) = (0..bricks.len()).partition(|&i| crate::bake::on_gpu(tape, &tapes[i]));
        let mut done: Vec<(usize, Res)> = Vec::with_capacity(bricks.len());
        if !gpu.is_empty() {
            let o: Vec<V3> = gpu.iter().map(|&i| origins[i]).collect();
            let t: Vec<&[Op]> = gpu.iter().map(|&i| tapes[i].as_slice()).collect();
            let s: Vec<u32> = gpu.iter().map(|&i| slots[i]).collect();
            let tb = std::time::Instant::now();
            // Room for each tape: the slot's last one goes back first.
            let at: Vec<u32> = gpu.iter().map(|&i| {
                self.pool.release(slots[i]);
                self.pool.take(slots[i], tapes[i].len()).unwrap_or(u32::MAX)
            }).collect();
            // A batch with bricks read as hulls' aspects sends back their nodes within the
            // read tolerance of zero, where only the hulls' own reads prove the sign.
            let resolve = if t.iter().any(|ops| crate::bake::reads_aspects(tape, ops)) { self.resolve + crate::cache::read_tol(clamp) } else { self.resolve };
            let placed = self.bake.bake_into(&self.atlas, Some((&self.tapes, &at)), &o, &t, &s, h, clamp, resolve)?;
            self.stats.longest_bake = self.stats.longest_bake.max(tb.elapsed().as_secs_f64());
            // Nodes within single precision of zero: read again here, written back in place.
            let cache = &self.cache;
            let fixes: Vec<(u32, u32, u32)> = placed
                .rechecks
                .par_iter()
                .map_init(Vec::new, |regs, &(j, n)| {
                    let i = gpu[j as usize];
                    let q = cache.stored(tape, &tapes[i], node_at(origins[i], h, n as usize), clamp, regs);
                    let word = slots[i] * WORDS as u32 + n / 2;
                    let shift = 16 * (n % 2);
                    (word, 0xffffu32 << shift, (q as u16 as u32) << shift)
                })
                .collect();
            self.stats.rechecked += fixes.len();
            let mut by_word: HashMap<u32, (u32, u32)> = HashMap::with_capacity(fixes.len());
            for (w, m, v) in fixes {
                let e = by_word.entry(w).or_insert((0, 0));
                e.0 |= m;
                e.1 |= v;
            }
            let patches: Vec<(u32, u32, u32)> = by_word.into_iter().map(|(w, (m, v))| (w, m, v)).collect();
            self.bake.patch(&self.atlas, &patches);
            for (j, &i) in gpu.iter().enumerate() {
                let f = placed.flags[j];
                // The map entry: the slot, how far the cache strays from the exact surface
                // there, and whether every node is above zero.
                let err = ((f >> crate::bake::ERROR_SHIFT) & 63) << ERROR_SHIFT;
                let pos = if f & NOT_POSITIVE == 0 { POSITIVE } else { 0 };
                done.push((i, if f & NOT_AIR == 0 { Res::Air } else if f & NOT_SOLID == 0 { Res::Solid } else { Res::Slot(slots[i] | err | pos) }));
            }
        }
        if !cpu.is_empty() {
            let cache = &self.cache;
            let read: Vec<(usize, Brick)> = cpu
                .par_iter()
                .map_init(Vec::new, |regs, &i| {
                    let q: Vec<i16> = (0..NODES).map(|n| cache.stored(tape, &tapes[i], node_at(origins[i], h, n), clamp, regs)).collect();
                    (i, Brick::of(&q))
                })
                .collect();
            for (i, b) in read {
                done.push((
                    i,
                    match b {
                        Brick::Air => Res::Air,
                        Brick::Solid => Res::Solid,
                        Brick::Words(w) => {
                            self.bake.write(&self.atlas, slots[i], &w);
                            // Its tape is too long for the GPU or still reads a hull (one
                            // not proven to read as one of its aspects over the brick:
                            // `bake::on_gpu`): none for the caster, which draws it from the
                            // cache.
                            self.pool.release(slots[i]);
                            self.queue.write_buffer(&self.tapes, slots[i] as u64 * 16, &[0u8; 16]);
                            Res::Slot(if positive(&w) { slots[i] | POSITIVE } else { slots[i] })
                        }
                    },
                ));
            }
            self.stats.on_cpu += cpu.len();
        }
        let p = self.placed.get_mut(&e).expect("chosen above");
        for (i, r) in done {
            let bk = bricks[i];
            let key = (e, [bk[0] + p.g0[0], bk[1] + p.g0[1], bk[2] + p.g0[2]]);
            let idx = p.at(bk);
            p.map[idx] = match r {
                Res::Slot(s) => {
                    self.owner.insert(s & SLOT_MASK, key);
                    s
                }
                Res::Air => {
                    // Never drawn: the slot is free at once.
                    self.free.push(slots[i]);
                    AIR
                }
                Res::Solid => {
                    self.free.push(slots[i]);
                    SOLID
                }
            };
            self.resident.insert(key, r);
        }
        p.dirty = true;
        if p.todo.is_empty() {
            reskip(&mut p.map, p.nb);
        }
        self.stats.baked += take;
        self.stats.held = self.owner.len();
        Ok(take)
    }

    /// The levels on screen (finest first), with the maps of versions completed since the
    /// last: a version is shown once all its bricks are baked, except the coarsest level's
    /// first, shown as it comes.
    pub fn publish(&mut self) -> Publish {
        self.gen += 1;
        let mut maps = Vec::new();
        let coarsest = self.placed.keys().next_back().copied();
        for (&e, p) in self.placed.iter_mut() {
            if !p.dirty {
                continue;
            }
            let first = Some(e) == coarsest && self.shown.get(&e).is_none_or(|v| v.side == p.side);
            if p.todo.is_empty() || first {
                maps.push((region(e, p.side), p.map.clone()));
                self.shown.insert(e, Shown { lo: p.lo, h: p.h, nb: p.nb, g0: p.g0, side: p.side, map: p.map.clone() });
                p.dirty = false;
            }
        }
        let levels = self.shown.iter().map(|(&e, v)| LevelMeta { lo: v.lo, h: v.h, nb: [v.nb[0] as u32, v.nb[1] as u32, v.nb[2] as u32], offset: region(e, v.side) }).collect();
        Publish { gen: self.gen, levels, maps }
    }

    /// A kept brick's stored words, read back (for tests): None for a brick not kept, or
    /// kept as all air or all material.
    pub fn words(&self, key: (i32, [i64; 3])) -> Option<Vec<u32>> {
        let Some(Res::Slot(s)) = self.resident.get(&key) else { return None };
        let bytes = (WORDS * 4) as u64;
        let raw = crate::bake::read_range(&self.device, &self.queue, &self.atlas, (*s & SLOT_MASK) as u64 * bytes, bytes).ok()?;
        Some(bytemuck::cast_slice::<u8, u32>(&raw).to_vec())
    }

    /// The model's shapes and their tables on the GPU (they change on a reload).
    pub fn shapes(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        self.bake.shapes()
    }

    /// The levels' cell sides, finest first.
    pub fn cells(&self) -> Vec<f64> {
        self.placed.values().map(|p| p.h).collect()
    }

    /// Bakes every brick waiting, publishing to `apply` (which must apply it) when done, and
    /// whenever slots wait on the window. For shots and measurements.
    pub fn settle(&mut self, mut apply: impl FnMut(&Publish)) -> Result<(), String> {
        loop {
            let n = self.step(STEP_BRICKS)?;
            let finished = self.done() || (n == 0 && self.full());
            if n == 0 || finished {
                let p = self.publish();
                apply(&p);
                self.applied.store(p.gen, Ordering::Release);
            }
            if finished {
                return Ok(());
            }
        }
    }

    /// A line for the title.
    pub fn status(&self) -> String {
        let finest = self.placed.values().next().map_or(0.0, |p| p.h);
        let waiting = self.waiting();
        let s = self.stats;
        let tail = if waiting > 0 { format!(", {waiting} bricks to bake") } else { String::new() };
        format!("{} levels, finest {finest} mm, {} of {} bricks held{tail}", self.placed.len(), s.held, s.capacity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A view planned again bakes nothing, and a pan finds the bricks the moved levels
    /// already had. Skips without a GPU.
    #[test]
    fn kept_bricks_are_found() {
        let solid = isc_field::read(include_str!("../../../tests/fixtures/bracket.csg"), &Default::default()).unwrap().solid;
        let Ok((device, queue, adapter)) = crate::gpu::headless() else {
            eprintln!("skipped: no GPU");
            return;
        };
        let mut st = Store::new(solid, device, queue, adapter, 256 << 20).unwrap();
        let cam = crate::gpu::Camera::fit(st.cache.bounds());
        // Zoomed in, so the finest levels hold part of the model.
        let pixel = cam.pixel(400) / 8.0;
        st.plan(cam.target, pixel);
        st.settle(|_| {}).unwrap();
        let first = st.stats;
        assert!(first.baked > 0 && st.done());
        // The same view, placed again from scratch: everything is found.
        st.placed.clear();
        st.plan(cam.target, pixel);
        assert!(st.done(), "{} bricks to bake for a view already baked", st.waiting());
        assert_eq!(st.stats.baked, first.baked);
        assert!(st.stats.reused > first.reused);
        // Panned by a few bricks of the finest level: its moved levels find most of theirs.
        let before = st.stats;
        let shift = 8.0 * 4.0 * st.cells()[0];
        st.plan(cam.target + V3::new(shift, 0.0, 0.0), pixel);
        let (found, waiting) = (st.stats.reused - before.reused, st.waiting());
        assert!(found > waiting, "a pan found {found} bricks baked and has {waiting} to bake");
        st.settle(|_| {}).unwrap();
    }

    /// An edit that moves one hole half a millimetre: the reload drops only bricks near the
    /// hole's old and new places, and every kept brick is, bit for bit, what a store baked
    /// from the edited model holds. Skips without a GPU.
    #[test]
    fn an_edit_keeps_what_it_did_not_touch() {
        let src = include_str!("../../../tests/fixtures/bracket.csg");
        let edited = src.replacen("multmatrix([[1, 0, 0, 12], [0, 1, 0, 14], [0, 0, 1, -1]", "multmatrix([[1, 0, 0, 12.5], [0, 1, 0, 14], [0, 0, 1, -1]", 1);
        assert_ne!(src, edited);
        let read = |s: &str| isc_field::read(s, &Default::default()).unwrap().solid;
        let Ok((device, queue, adapter)) = crate::gpu::headless() else {
            eprintln!("skipped: no GPU");
            return;
        };
        let mut st = Store::new(read(src), device.clone(), queue.clone(), adapter.clone(), 256 << 20).unwrap();
        let cam = crate::gpu::Camera::fit(st.cache.bounds());
        let pixel = cam.pixel(400) / 2.0;
        st.plan(cam.target, pixel);
        st.settle(|_| {}).unwrap();
        let held = st.resident.len();
        let dropped = st.reload(read(&edited)).unwrap().expect("a moved hole has a box");
        assert!(dropped > 0 && dropped < held / 4, "{dropped} of {held} bricks dropped");
        st.plan(cam.target, pixel);
        eprintln!("an edit: {dropped} of {held} kept bricks dropped, {} to bake", st.waiting());
        // Bricks dropped near the hole, and bricks new to the surface where the hole went
        // (boxes decided whole before): a small part of a full bake.
        assert!(st.waiting() > 0 && st.waiting() < held / 4, "{} bricks to bake after dropping {dropped} of {held}", st.waiting());
        st.settle(|_| {}).unwrap();
        let mut fresh = Store::new(read(&edited), device, queue, adapter, 256 << 20).unwrap();
        fresh.plan(cam.target, pixel);
        fresh.settle(|_| {}).unwrap();
        assert_eq!(fresh.resident.len(), st.resident.len());
        let mut compared = 0;
        for (k, r) in fresh.resident.iter().step_by(37) {
            assert_eq!(Some(r).map(|r| *r != Res::Air && *r != Res::Solid), st.resident.get(k).map(|r| *r != Res::Air && *r != Res::Solid), "brick {k:?}");
            if let (Some(a), Some(b)) = (fresh.words(*k), st.words(*k)) {
                assert_eq!(a, b, "brick {k:?} differs from a fresh bake of the edited model");
                compared += 1;
            }
        }
        assert!(compared > 50, "only {compared} bricks compared");
    }

    /// A level reaches the screen whole: mid-bake only the coarsest level's first version
    /// is shown, and a view moved keeps showing the complete versions until the new ones
    /// are done. Skips without a GPU.
    #[test]
    fn levels_are_shown_whole() {
        let solid = isc_field::read(include_str!("../../../tests/fixtures/holes-1000.csg"), &Default::default()).unwrap().solid;
        let Ok((device, queue, adapter)) = crate::gpu::headless() else {
            eprintln!("skipped: no GPU");
            return;
        };
        let mut st = Store::new(solid, device, queue, adapter, 256 << 20).unwrap();
        let mut cam = crate::gpu::Camera::fit(st.cache.bounds());
        cam.dist /= 6.0;
        st.plan_view(&cam, 600, 400, Lod::Eye);
        let levels = st.placed.len();
        assert!(levels > 2);
        st.step(STEP_BRICKS).unwrap();
        let p = st.publish();
        assert!(p.levels.len() <= 1, "{} levels shown mid-bake", p.levels.len());
        st.settle(|_| {}).unwrap();
        assert_eq!(st.publish().levels.len(), levels);
        // Moved: what was shown stays until each new version is complete.
        let before: Vec<V3> = st.shown.values().map(|v| v.lo).collect();
        cam.az += 25.0;
        st.plan_view(&cam, 600, 400, Lod::Eye);
        if !st.done() {
            st.step(STEP_BRICKS).unwrap();
            let p = st.publish();
            assert!(p.levels.len() >= levels - 1, "{} levels shown after a move, {levels} before", p.levels.len());
            for (e, v) in &st.shown {
                let q = &st.placed[e];
                assert!(q.todo.is_empty() || v.side != q.side, "level {e} shown while incomplete");
            }
        }
        st.settle(|_| {}).unwrap();
        let after: Vec<V3> = st.shown.values().map(|v| v.lo).collect();
        assert_eq!(before.len(), after.len());
    }
}
