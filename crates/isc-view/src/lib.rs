//! ImpliSCAD's viewer: the model's field cached in sparse bricks around the view and
//! ray-cast every frame, never meshed. Ported from ImplicitCAM's icam-sim part cache and
//! caster (5aa4c06); see cache.rs and caster.wgsl for what came from where.
//!
//! - `source`: where values come from (`FieldSource`; ImpliSCAD's `Model`).
//! - `cache`: bricks, box decisions, levels around the view.
//! - `gpu`: the caster's pipeline, frames and shots, and hit readback.
//! - `window`: the interactive window.
//! - `check`: the caster against the exact field.

pub mod cache;
pub mod bake;
pub mod store;
pub mod gpu;
pub mod source;
pub mod window;

use isc_field::geom::V3;
use isc_field::Solid;

use crate::cache::Cache;
use crate::gpu::{Camera, Renderer};
use crate::source::{FieldSource, Model, Read};

/// One frame drawn offscreen, with what drew it (for checking).
pub struct Shot {
    pub cache: std::sync::Arc<Cache<Model>>,
    pub renderer: Renderer,
    pub cam: Camera,
    /// RGB rows from the top.
    pub rgb: Vec<u8>,
    /// A report line.
    pub line: String,
}

/// One frame offscreen: the levels for the view baked, then drawn. Read on the GPU, the
/// levels come from a store on the renderer's device (`store::Store`), as the window's do.
pub fn shot(solid: Solid, cam: Option<Camera>, (w, h): (u32, u32), read: Read) -> Result<Shot, String> {
    if read == Read::Gpu {
        return shot_store(solid, cam, (w, h));
    }
    let (device, queue, adapter) = gpu::headless()?;
    let cache = Cache::new(Model::new(solid, read));
    let b = cache.bounds();
    if b.is_empty() {
        return Err("the model is empty".into());
    }
    let cam = cam.unwrap_or_else(|| Camera::fit(b));
    let floor = (b.size().len() * 1e-6).log2().floor() as i32;
    let t = std::time::Instant::now();
    let levels = cache.levels(cam.target, cam.pixel(h), floor);
    let bake = t.elapsed().as_secs_f64();
    let bricks: usize = levels.iter().map(|l| l.0.bricks_with_values()).sum();
    let nodes: usize = levels.iter().map(|l| l.1.nodes).sum();
    let read: usize = levels.iter().map(|l| l.1.bricks_read).sum();
    let ops: usize = levels.iter().map(|l| l.1.brick_ops).sum();
    let ops_max = levels.iter().map(|l| l.1.brick_ops_max).max().unwrap_or(0);
    let on_gpu: usize = levels.iter().map(|l| l.1.bricks_gpu).sum();
    let rechecked: usize = levels.iter().map(|l| l.1.rechecked).sum();
    let tapes = if ops > 0 {
        format!(
            " from tapes of {:.1} instructions a brick (at most {ops_max}; the whole model's {}; {on_gpu} of {read} bricks on the GPU, {rechecked} nodes read again in double precision)",
            ops as f64 / read.max(1) as f64,
            cache.src.tape().map_or(0, |t| t.ops.len())
        )
    } else {
        String::new()
    };
    let mut r = Renderer::new(device, queue, wgpu::TextureFormat::Rgba8Unorm);
    let refs: Vec<&cache::Level> = levels.iter().map(|l| &l.0).collect();
    let origin = levels.last().map_or(V3::ZERO, |l| l.0.lo);
    let dropped = r.upload(&refs, origin);
    r.set_view(&cam, w, h);
    let t = std::time::Instant::now();
    let rgb = r.shot(w, h)?;
    let draw = t.elapsed().as_secs_f64();
    let cells: Vec<String> = levels.iter().map(|l| format!("{}", l.0.h)).collect();
    let reads = cache.src.adapter.clone().unwrap_or_else(|| "the CPU".into());
    let line = format!(
        "{adapter}: {} levels (cells {} mm{}), {bricks} bricks with values, {nodes} nodes read on {reads}{tapes} in {bake:.2} s; a first frame of {w} x {h} with its setup and read back in {:.0} ms (`--bench` for frame time)",
        levels.len(),
        cells.join(", "),
        if dropped > 0 { format!("; the finest {dropped} left out for GPU memory") } else { String::new() },
        1e3 * draw
    );
    Ok(Shot { cache: std::sync::Arc::new(cache), renderer: r, cam, rgb, line })
}

fn shot_store(solid: Solid, cam: Option<Camera>, (w, h): (u32, u32)) -> Result<Shot, String> {
    let (device, queue, adapter) = gpu::headless()?;
    let mut r = Renderer::new(device.clone(), queue.clone(), wgpu::TextureFormat::Rgba8Unorm);
    let mut store = store::Store::new(solid, device, queue, adapter.clone(), store::Store::atlas_budget())?;
    let b = store.cache.bounds();
    if b.is_empty() {
        return Err("the model is empty".into());
    }
    let (shapes, tables) = store.shapes();
    r.attach(&store.map, &store.atlas, [shapes, tables, &store.tapes], store.origin);
    let cam = cam.unwrap_or_else(|| Camera::fit(b));
    let t = std::time::Instant::now();
    store.plan_view(&cam, w, h, store::lod());
    store.settle(|p| r.apply(p))?;
    let bake = t.elapsed().as_secs_f64();
    r.set_view(&cam, w, h);
    let t = std::time::Instant::now();
    let rgb = r.shot(w, h)?;
    let draw = t.elapsed().as_secs_f64();
    let s = store.stats;
    let cells: Vec<String> = store.cells().iter().map(|h| format!("{h}")).collect();
    let line = format!(
        "{adapter}: {} levels (cells {} mm), {} bricks with values, {} baked in place on the GPU ({} on the CPU, {} nodes read again in double precision) in {bake:.2} s{}; a first frame of {w} x {h} with its setup and read back in {:.0} ms (`--bench` for frame time)",
        cells.len(),
        cells.join(", "),
        s.held,
        s.baked,
        s.on_cpu,
        s.rechecked,
        if store.full() { "; the atlas is full, the finest levels short of bricks" } else { "" },
        1e3 * draw
    );
    Ok(Shot { cache: store.cache.clone(), renderer: r, cam, rgb, line })
}

/// Drives a view as the window does, headless (M2 step 4's measure): from the fitted view,
/// `steps` zooms by `factor` toward the model under the middle of the view, each planned and
/// baked a step at a time with a frame drawn between steps. One line per zoom: how long to
/// full detail here (steps and frames one after the other), bricks baked and found baked,
/// and what a frame in the window can wait on while the view sharpens: the longest frame
/// drawn meanwhile and the longest step's dispatch on the GPU. (The window's baker plans
/// and does a step's CPU work on its own thread while frames go on.)
pub fn drive(solid: Solid, (w, h): (u32, u32), steps: u32, factor: f64, turn: Option<(f64, f64)>) -> Result<Vec<String>, String> {
    let (device, queue, adapter) = gpu::headless()?;
    let mut r = Renderer::new(device.clone(), queue.clone(), wgpu::TextureFormat::Rgba8Unorm);
    let mut store = store::Store::new(solid, device, queue, adapter.clone(), store::Store::atlas_budget())?;
    let b = store.cache.bounds();
    if b.is_empty() {
        return Err("the model is empty".into());
    }
    let (shapes, tables) = store.shapes();
    r.attach(&store.map, &store.atlas, [shapes, tables, &store.tapes], store.origin);
    let mut cam = Camera::fit(b);
    if let Some((_, zoom)) = turn {
        cam.dist /= zoom;
    }
    let mut out = vec![match turn {
        Some((deg, zoom)) => format!("{adapter}, {w} x {h}, zoomed {zoom}x, turns of {deg} degrees about the center"),
        None => format!("{adapter}, {w} x {h}, zooms of {factor} toward the model under the middle of the view"),
    }];
    for step in 0..=steps {
        if let (true, Some((deg, _))) = (step > 0, turn) {
            cam.az += deg;
        } else if step > 0 {
            r.set_view(&cam, w, h);
            let p = r.hit_at(&cam, w, h, w as f64 / 2.0, h as f64 / 2.0)?.unwrap_or(cam.target);
            cam.target = p + (cam.target - p) * factor;
            cam.dist *= factor;
        }
        store.stats.longest_bake = 0.0;
        let before = store.stats;
        let t0 = std::time::Instant::now();
        store.plan_view(&cam, w, h, store::lod());
        let plan = t0.elapsed().as_secs_f64();
        let mut last = std::time::Instant::now();
        let mut longest = 0.0f64;
        let mut frame = 0.0f64;
        let mut frames = 0;
        loop {
            let n = store.step(store::STEP_BRICKS)?;
            let p = store.publish();
            r.apply(&p);
            store.applied.store(p.gen, std::sync::atomic::Ordering::Release);
            r.set_view(&cam, w, h);
            frame = frame.max(r.bench(w, h, 0)? / 1e3);
            frames += 1;
            longest = longest.max(last.elapsed().as_secs_f64());
            last = std::time::Instant::now();
            if store.done() || (n == 0 && store.full()) {
                break;
            }
        }
        let s = store.stats;
        out.push(format!(
            "step {step}: full detail in {:.2} s ({frames} frames), {} bricks baked ({} on the CPU), {} found baked; plan {:.0} ms; longest frame while sharpening {:.0} ms, longest step on the GPU {:.0} ms (a frame in the window waits at most about their sum; here, steps and frames in turn, {:.0} ms between frames); {} levels, finest {} mm",
            t0.elapsed().as_secs_f64(),
            s.baked - before.baked,
            s.on_cpu - before.on_cpu,
            s.reused - before.reused,
            plan * 1e3,
            frame * 1e3,
            s.longest_bake * 1e3,
            longest * 1e3,
            store.cells().len(),
            store.cells().first().copied().unwrap_or(0.0)
        ));
    }
    Ok(out)
}

/// The caster against the exact field, ray by ray: each pixel's cached hit against the
/// first point the exact field's ray meets (isc_render::trace). Reports how far apart they
/// lie along the ray, rays that pass through material the field has (`through`), and rays
/// that stop where the field has none (`phantom`).
pub struct Check {
    pub rays: usize,
    pub hits: usize,
    pub through: usize,
    pub phantom: usize,
    /// Along-ray distance between cached and exact hits: the largest and the 99th
    /// percentile, mm, and the finest level's cell for scale.
    pub worst: f64,
    pub p99: f64,
    pub cell: f64,
    /// Of the rays that passed material (or met it well past the exact hit), the deepest
    /// any went into it, mm: a convex edge the cache rounds is grazed a fraction of a cell
    /// deep; a hole in the drawing would be deeper.
    pub deepest: f64,
    /// The farthest into air any cached hit lies, mm (the field at the cached hit): a
    /// concave edge the cache rounds bulges into air a fraction of a cell.
    pub airborne: f64,
}

pub fn check<S: FieldSource>(cache: &Cache<S>, r: &Renderer, cam: &Camera, (w, h): (u32, u32), solid: &Solid, finest: f64) -> Result<Check, String> {
    use rayon::prelude::*;
    let hits = r.hits(w, h)?;
    let eye = cam.eye();
    let aspect = w as f64 / h as f64;
    let b = cache.bounds();
    let reach = (eye - b.center()).len() + b.size().len();
    let pixel_angle = 2.0 * (cam.fov.to_radians() / 2.0).tan() / h as f64;
    // How deep the ray goes into material from t0 on: the field sampled every eighth of the
    // finest cell until it has been outside for a whole cell.
    let depth = |dir: V3, t0: f64, t1: f64| {
        let step = finest / 8.0;
        let (mut t, mut deep, mut out) = (t0, 0.0f64, 0.0);
        while t < t1 && out < finest {
            let v = solid.sd(eye + dir * t);
            deep = deep.max(-v);
            out = if v > 0.0 { out + step } else { 0.0 };
            t += step;
        }
        deep
    };
    // Whether the ray's first stretch through material from t0 on is longer than half a pixel
    // there (thinner, a clip cannot be seen, and the caster may step over it); the reference hit
    // reads just outside, so the stretch is read from a step in.
    let seen = |dir: V3, t0: f64| {
        let need = 0.5 * pixel_angle * t0;
        let step = need / 8.0;
        let mut t = t0 + step;
        while t < t0 + need {
            if solid.sd(eye + dir * t) > 0.0 {
                return false;
            }
            t += step;
        }
        true
    };
    let results: Vec<(bool, Option<f64>, bool, bool, f64, f64)> = (0..(w * h) as usize)
        .into_par_iter()
        .map(|i| {
            let (px, py) = ((i as u32 % w) as f64 + 0.5, (i as u32 / w) as f64 + 0.5);
            let (x, y) = (2.0 * px / w as f64 - 1.0, 1.0 - 2.0 * py / h as f64);
            let dir = cam.ray(x, y, aspect);
            let exact = isc_render::trace(solid, eye, dir, 0.0, reach, pixel_angle * 0.01).0.map(|p| (p - eye).len());
            let c = hits[i];
            let cached = (c[3] >= 0.0).then(|| (V3::new(c[0] as f64, c[1] as f64, c[2] as f64) + r.origin - eye).len());
            let air = cached.map_or(0.0, |a| solid.sd(eye + dir * a).max(0.0));
            match (cached, exact) {
                (Some(a), Some(e)) => (true, Some(a - e), false, false, if a - e > finest { depth(dir, e, a) } else { 0.0 }, air),
                // The caster saw nothing where the field has material wider than half a
                // pixel: passed through it.
                (None, Some(e)) => (false, None, seen(dir, e), false, depth(dir, e, reach), 0.0),
                (Some(_), None) => (true, None, false, true, 0.0, air),
                (None, None) => (false, None, false, false, 0.0, 0.0),
            }
        })
        .collect();
    let mut gaps: Vec<f64> = results.iter().filter_map(|r| r.1.map(f64::abs)).collect();
    gaps.sort_by(f64::total_cmp);
    let p99 = gaps.get(gaps.len().saturating_sub(1) * 99 / 100).copied().unwrap_or(0.0);
    Ok(Check {
        rays: results.len(),
        hits: results.iter().filter(|r| r.0).count(),
        through: results.iter().filter(|r| r.2).count(),
        phantom: results.iter().filter(|r| r.3).count(),
        worst: gaps.last().copied().unwrap_or(0.0),
        p99,
        cell: finest,
        deepest: results.iter().map(|r| r.4).fold(0.0, f64::max),
        airborne: results.iter().map(|r| r.5).fold(0.0, f64::max),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-pixel pick lands on the model's surface, within a cell, and a pixel off the
    /// model meets nothing. Skips without a GPU.
    #[test]
    fn a_pixel_picks_the_surface() {
        let solid = isc_field::read(include_str!("../../../tests/fixtures/bracket.csg"), &Default::default()).unwrap().solid;
        let shot = match shot(solid.clone(), None, (300, 200), Read::Cpu) {
            Ok(s) => s,
            Err(e) if e.contains("GPU") => {
                eprintln!("skipped: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let cell = shot.cam.pixel(200) * 2.0;
        let p = shot.renderer.hit_at(&shot.cam, 300, 200, 150.0, 100.0).unwrap().expect("the middle pixel meets the bracket");
        assert!(solid.sd(p).abs() <= cell, "the pick at {p:?} reads {} off the surface (cell {cell})", solid.sd(p));
        let corner = shot.renderer.hit_at(&shot.cam, 300, 200, 1.0, 1.0).unwrap();
        assert!(corner.is_none(), "the corner pixel meets nothing, not {corner:?} (field {:?})", corner.map(|p| solid.sd(p)));
    }
}
