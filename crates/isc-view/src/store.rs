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
//! - **A slot is reused only once no drawn map points at it.** Slots evicted from bricks no
//!   current level uses wait until the window has applied a publish made after they were
//!   dropped (`applied`).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use isc_field::geom::V3;
use isc_field::Solid;
use isc_tape::Op;
use rayon::prelude::*;

use crate::bake::{GpuBake, BATCH, MAX_OPS, NOT_AIR, NOT_SOLID};
use crate::cache::{clamp_of, levels_for, node_at, skips, Brick, Cache, Descent, ABSENT, AIR, B, LEVEL_BRICKS, MAX_LEVELS, NODES, SKIP, SOLID, WORDS};
use crate::source::{FieldSource, Model, Read};

/// Bricks a step bakes: a few milliseconds of GPU time, so frames keep coming while a view
/// sharpens.
pub const STEP_BRICKS: usize = 2048;

/// Map entries a level's region of the map buffer holds (its most bricks).
pub const REGION: usize = (LEVEL_BRICKS * LEVEL_BRICKS * LEVEL_BRICKS) as usize;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Res {
    Slot(u32),
    Air,
    Solid,
}

type Key = (i32, [i64; 3]);

struct Placed {
    h: f64,
    lo: V3,
    nb: [i64; 3],
    g0: [i64; 3],
    map: Vec<u32>,
    /// Bricks still to bake, the nearest the view's center last.
    todo: Vec<[i64; 3]>,
    tapes: HashMap<[i64; 3], Arc<Vec<Op>>>,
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
    /// The frame the caster reads in (the model's low corner), for single precision.
    pub origin: V3,
    capacity: u32,
    /// Slots never used start here.
    fresh: u32,
    free: Vec<u32>,
    /// Slots free once the window has applied this publish.
    waiting: Vec<(u64, u32)>,
    resident: HashMap<Key, Res>,
    owner: HashMap<u32, Key>,
    placed: BTreeMap<i32, Placed>,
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

/// The map buffer's region for a level of cell exponent e: the levels of one view are at
/// most MAX_LEVELS consecutive exponents, so no two share one.
fn region(e: i32) -> u32 {
    (e.rem_euclid(MAX_LEVELS as i32) as usize * REGION) as u32
}

impl Store {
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
        let map = device.create_buffer(&wgpu::BufferDescriptor { label: Some("brick map"), size: (MAX_LEVELS * REGION * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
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
            origin,
            capacity,
            fresh: 0,
            free: Vec::new(),
            waiting: Vec::new(),
            resident: HashMap::new(),
            owner: HashMap::new(),
            placed: BTreeMap::new(),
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
        let want = levels_for(b, at, pixel, floor);
        self.placed.retain(|e, _| want.iter().any(|w| w.0 == *e));
        let fresh: Vec<(i32, V3, [i64; 3])> = want.into_iter().filter(|&(e, lo, nb)| self.placed.get(&e).is_none_or(|p| p.lo != lo || p.nb != nb)).collect();
        let descents: Vec<(i32, V3, [i64; 3], Descent)> = fresh.into_par_iter().map(|(e, lo, nb)| (e, lo, nb, self.cache.descend(e, lo, nb))).collect();
        for (e, lo, nb, d) in descents {
            let mut p = Placed { h: 2f64.powi(e), lo, nb, g0: d.g0, map: d.map, todo: Vec::new(), tapes: d.tapes, dirty: true };
            for &bk in &d.read {
                let key = (e, [bk[0] + d.g0[0], bk[1] + d.g0[1], bk[2] + d.g0[2]]);
                let i = p.at(bk);
                p.map[i] = match self.resident.get(&key) {
                    Some(Res::Slot(s)) => *s,
                    Some(Res::Air) => AIR,
                    Some(Res::Solid) => SOLID,
                    None => {
                        p.todo.push(bk);
                        ABSENT
                    }
                };
            }
            self.stats.reused += d.read.len() - p.todo.len();
            // Air skips now, ABSENT counting as not air: they stay right as bricks come
            // (one baked to air only leaves them shorter than they could be), and are worked
            // out again once the level is whole.
            skips(&mut p.map, nb);
            let side = B as f64 * p.h;
            let mut keyed: Vec<(f64, [i64; 3])> = p.todo.iter().map(|&bk| ((p.first(bk) + V3::new(side, side, side) * 0.5 - at).len(), bk)).collect();
            keyed.sort_by(|a, c| c.0.total_cmp(&a.0));
            p.todo = keyed.into_iter().map(|(_, bk)| bk).collect();
            self.placed.insert(e, p);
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
                Some(gone.len()).inspect(|_| {
                    for k in &gone {
                        if let Some(Res::Slot(s)) = self.resident.remove(k) {
                            self.owner.remove(&s);
                            self.waiting.push((self.gen + 1, s));
                        }
                    }
                })
            }
        };
        if dropped.is_none() {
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
        // model's.
        self.placed.clear();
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
        let placed = &self.placed;
        let used = |key: &Key, s: u32| {
            placed.get(&key.0).is_some_and(|p| {
                let bk = [key.1[0] - p.g0[0], key.1[1] - p.g0[1], key.1[2] - p.g0[2]];
                (0..3).all(|i| bk[i] >= 0 && bk[i] < p.nb[i]) && p.map[p.at(bk)] == s
            })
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
        let tapes: Vec<Arc<Vec<Op>>> = bricks.iter().map(|b| p.tapes[b].clone()).collect();
        let origins: Vec<V3> = bricks.iter().map(|&b| p.first(b)).collect();
        let (gpu, cpu): (Vec<usize>, Vec<usize>) = (0..bricks.len()).partition(|&i| tapes[i].len() <= MAX_OPS);
        let mut done: Vec<(usize, Res)> = Vec::with_capacity(bricks.len());
        if !gpu.is_empty() {
            let o: Vec<V3> = gpu.iter().map(|&i| origins[i]).collect();
            let t: Vec<&[Op]> = gpu.iter().map(|&i| tapes[i].as_slice()).collect();
            let s: Vec<u32> = gpu.iter().map(|&i| slots[i]).collect();
            let tb = std::time::Instant::now();
            let placed = self.bake.bake_into(&self.atlas, &o, &t, &s, h, clamp, self.resolve)?;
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
                done.push((i, if f & NOT_AIR == 0 { Res::Air } else if f & NOT_SOLID == 0 { Res::Solid } else { Res::Slot(slots[i]) }));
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
                            Res::Slot(slots[i])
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
                    self.owner.insert(s, key);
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

    /// The levels as they stand (finest first), with the maps changed since the last.
    pub fn publish(&mut self) -> Publish {
        self.gen += 1;
        let mut maps = Vec::new();
        let mut levels = Vec::new();
        for (&e, p) in self.placed.iter_mut() {
            let offset = region(e);
            if p.dirty {
                maps.push((offset, p.map.clone()));
                p.dirty = false;
            }
            levels.push(LevelMeta { lo: p.lo, h: p.h, nb: [p.nb[0] as u32, p.nb[1] as u32, p.nb[2] as u32], offset });
        }
        Publish { gen: self.gen, levels, maps }
    }

    /// A kept brick's stored words, read back (for tests): None for a brick not kept, or
    /// kept as all air or all material.
    pub fn words(&self, key: (i32, [i64; 3])) -> Option<Vec<u32>> {
        let Some(Res::Slot(s)) = self.resident.get(&key) else { return None };
        let bytes = (WORDS * 4) as u64;
        let raw = crate::bake::read_range(&self.device, &self.queue, &self.atlas, *s as u64 * bytes, bytes).ok()?;
        Some(bytemuck::cast_slice::<u8, u32>(&raw).to_vec())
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
}
