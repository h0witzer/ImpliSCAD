//! The model's generated kernel on the GPU, and its check against the CPU reference.
//!
//! The kernel is single precision: `check` reports how far it lands from the
//! double-precision field over points spread through and around the model, and how many
//! points it reads on the other side of the surface (sign errors), which must be zero
//! wherever the field is farther from zero than the rounding.

use isc_field::geom::V3;
use isc_field::Solid;

const POINTS_AT_ONCE: usize = 64 * 65535;

pub struct Kernel {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    /// The hulls' rows (binding 2), if the model has any.
    table: Option<wgpu::Buffer>,
    pub adapter: String,
}

/// The compute entry point wrapped around a model's `isc_field`.
const ENTRY: &str = r#"
@group(0) @binding(0) var<storage, read> isc_points: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> isc_values: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= arrayLength(&isc_values)) {
        return;
    }
    isc_values[i] = isc_field(isc_points[i].xyz);
}
"#;

impl Kernel {
    /// Compiles the model's kernel, or says why there is no GPU to run it on.
    pub fn new(s: &Solid) -> Result<Kernel, String> {
        let (code, rows) = isc_wgsl::generate_with_table(s);
        if !rows.is_empty() {
            return Err("this model has hull(), whose GPU search is not fit to run yet (it can keep a GPU busy long enough for the display driver to reset it); its field is exact on the CPU".into());
        }
        Kernel::compile(code, rows)
    }

    /// The kernel even for a model with hulls (`HULL_WGSL`'s search, which is slow and loose
    /// in single precision): for measuring it, in small batches.
    pub fn with_hulls(s: &Solid) -> Result<Kernel, String> {
        let (code, rows) = isc_wgsl::generate_with_table(s);
        Kernel::compile(code, rows)
    }

    fn compile(code: String, rows: Vec<[f32; 4]>) -> Result<Kernel, String> {
        let code = format!("{code}{ENTRY}");
        pollster::block_on(async {
            let mut found = None;
            for backends in [wgpu::Backends::VULKAN, wgpu::Backends::all()] {
                let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
                desc.backends = backends;
                let instance = wgpu::Instance::new(desc);
                if let Ok(a) = instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }).await {
                    found = Some(a);
                    break;
                }
            }
            let adapter = found.ok_or("no GPU adapter")?;
            let info = adapter.get_info();
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor { label: Some("isc-gpu"), required_features: wgpu::Features::empty(), required_limits: adapter.limits(), ..Default::default() })
                .await
                .map_err(|e| format!("no GPU device: {e}"))?;
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("isc_field"), source: wgpu::ShaderSource::Wgsl(code.into()) });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("isc_field"), layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
            if let Some(e) = scope.pop().await {
                return Err(format!("the field kernel: {e}"));
            }
            use wgpu::util::DeviceExt;
            let table = (!rows.is_empty()).then(|| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("hull rows"), contents: bytemuck::cast_slice(&rows), usage: wgpu::BufferUsages::STORAGE }));
            Ok(Kernel { device, queue, pipeline, table, adapter: format!("{} ({:?})", info.name, info.backend) })
        })
    }

    /// The field at each point, in single precision.
    pub fn values(&self, pts: &[V3]) -> Result<Vec<f32>, String> {
        use wgpu::util::DeviceExt;
        let mut out = Vec::with_capacity(pts.len());
        let layout = self.pipeline.get_bind_group_layout(0);
        for chunk in pts.chunks(POINTS_AT_ONCE) {
            let data: Vec<[f32; 4]> = chunk.iter().map(|p| [p.x as f32, p.y as f32, p.z as f32, 0.0]).collect();
            let dev = &self.device;
            let pbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("points"), contents: bytemuck::cast_slice(&data), usage: wgpu::BufferUsages::STORAGE });
            let size = (chunk.len() * 4) as u64;
            let obuf = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("values"), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
            let rbuf = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("read"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: pbuf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: obuf.as_entire_binding() }];
            if let Some(t) = &self.table {
                entries.push(wgpu::BindGroupEntry { binding: 2, resource: t.as_entire_binding() });
            }
            let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("isc_field"), layout: &layout, entries: &entries });
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("isc_field") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("isc_field"), timestamp_writes: None });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(chunk.len().div_ceil(64) as u32, 1, 1);
            }
            enc.copy_buffer_to_buffer(&obuf, 0, &rbuf, 0, size);
            self.queue.submit([enc.finish()]);
            rbuf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            dev.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(20)) }).map_err(|e| format!("GPU did not finish: {e}"))?;
            let data = rbuf.slice(..).get_mapped_range().map_err(|e| format!("GPU results: {e:?}"))?;
            out.extend_from_slice(bytemuck::cast_slice::<u8, f32>(&data));
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct Check {
    pub points: usize,
    /// Largest |gpu - cpu| over the points.
    pub max_error: f64,
    /// The model's size, for reading `max_error` against.
    pub scale: f64,
    /// Points where the two disagree in sign while the CPU value is farther from zero
    /// than single precision can resolve at that scale.
    pub sign_errors: usize,
    pub gpu_seconds: f64,
    pub cpu_seconds: f64,
}

/// Points through and around the model's box, the same for every run.
pub fn sample_points(s: &Solid, n: usize) -> Vec<V3> {
    let bb = s.bounds().grow(s.bounds().size().len() * 0.1);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n).map(|_| bb.min + V3::new(next() * bb.size().x, next() * bb.size().y, next() * bb.size().z)).collect()
}

pub fn check(s: &Solid, k: &Kernel, n: usize) -> Result<Check, String> {
    let pts = sample_points(s, n);
    let t = std::time::Instant::now();
    let gpu = k.values(&pts)?;
    let gpu_seconds = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let cpu: Vec<f64> = pts.iter().map(|&p| s.sd(p)).collect();
    let cpu_seconds = t.elapsed().as_secs_f64();
    let bb = s.bounds();
    let scale = bb.size().len().max(bb.min.abs().max(bb.max.abs()).len());
    let resolve = scale * 1e-5;
    let mut max_error = 0.0f64;
    let mut sign_errors = 0;
    for (g, c) in gpu.iter().zip(&cpu) {
        let g = *g as f64;
        max_error = max_error.max((g - c).abs());
        if c.abs() > resolve && (g < 0.0) != (*c < 0.0) {
            sign_errors += 1;
        }
    }
    Ok(Check { points: n, max_error, scale, sign_errors, gpu_seconds, cpu_seconds })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Skips without a GPU wgpu can open.
    #[test]
    fn kernel_matches_reference() {
        let src = "difference() {
            cube(size = [10, 8, 6], center = false);
            multmatrix([[0.6, -0.8, 0, 5], [0.8, 0.6, 0, 4], [0, 0, 1, -1], [0, 0, 0, 1]]) {
                cylinder($fn = 6, h = 8, r1 = 2, r2 = 2, center = false);
                cylinder(h = 8, r1 = 2, r2 = 1, center = false);
                sphere($fn = 5, r = 1.5);
            }
            rotate_extrude() { polygon(points = [[0, 0], [3, 0], [0, 4]]); }
            linear_extrude(height = 2) { difference() { circle(r = 3); square(size = [1, 1]); } }
        }";
        let s = isc_field::read(src, &isc_field::Options::default()).unwrap().solid;
        let k = match Kernel::new(&s) {
            Ok(k) => k,
            Err(e) if e.contains("no GPU") => {
                eprintln!("skipped: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let c = check(&s, &k, 100_000).unwrap();
        assert_eq!(c.sign_errors, 0);
        assert!(c.max_error < c.scale * 1e-5, "max error {} at scale {}", c.max_error, c.scale);
    }

    /// Twisted and scaled extrusions and partial revolves on the GPU against the CPU
    /// reference: points through the model, and points on and just off the surfaces (on a
    /// grid of each sweep's own box). Skips without a GPU.
    #[test]
    fn sweeps_match_reference() {
        let s = isc_field::sweep::specimen_solid();
        let k = match Kernel::new(&s) {
            Ok(k) => k,
            Err(e) if e.contains("no GPU") => {
                eprintln!("skipped: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let c = check(&s, &k, 400_000).unwrap();
        // Points near the surface: along lines through the model, stepped finely.
        let mut pts = Vec::new();
        let b = s.bounds();
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..400 {
            let a = b.min + V3::new(next() * b.size().x, next() * b.size().y, next() * b.size().z);
            let e = b.min + V3::new(next() * b.size().x, next() * b.size().y, next() * b.size().z);
            pts.extend((0..1000).map(|i| a + (e - a) * (i as f64 / 1000.0)));
        }
        let gpu = k.values(&pts).unwrap();
        let resolve = c.scale * 1e-5;
        let mut near_error = 0.0f64;
        for (p, g) in pts.iter().zip(&gpu) {
            let cpu = s.sd(*p);
            let g = *g as f64;
            near_error = near_error.max((g - cpu).abs());
            if cpu.abs() > resolve {
                assert_eq!(g < 0.0, cpu < 0.0, "the sign at {p:?}: GPU {g}, CPU {cpu}");
            }
        }
        eprintln!(
            "sweeps on {}: {} points through the model, worst |GPU - CPU| {:e} (scale {}), {} sign errors; {} points along lines, worst {:e}",
            k.adapter, c.points, c.max_error, c.scale, c.sign_errors, pts.len(), near_error
        );
        assert_eq!(c.sign_errors, 0);
        assert!(c.max_error < c.scale * 1e-5, "max error {} at scale {}", c.max_error, c.scale);
        assert!(near_error < c.scale * 1e-5, "along lines: max error {near_error} at scale {}", c.scale);
    }

    /// Hulls of every kind of piece on the GPU against the CPU reference: points through the
    /// model and along lines through it, in small timed batches. Ignored: the search as
    /// written spills on an integrated GPU (2.4 ms a point measured) and in single precision
    /// cannot close its bracket to 1e-5 of the size everywhere (inside points read 0), so it
    /// does not pass yet; batches stay small because a long dispatch resets the display
    /// driver.
    #[test]
    #[ignore = "the GPU hull search is a correctness port, not yet fast or tight enough"]
    fn hulls_match_reference() {
        let s = isc_field::hull::specimen_solid();
        let k = match Kernel::with_hulls(&s) {
            Ok(k) => k,
            Err(e) if e.contains("no GPU") => {
                eprintln!("skipped: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        // Small dispatches only: a 64-point probe first, then batches sized from its rate to
        // about 30 ms, stopping at once if one runs long (a display driver resets a GPU kept
        // busy for about two seconds).
        let b = s.bounds();
        let scale = 0.5 * b.size().len();
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let grow = b.size() * 0.1;
        let (lo, size) = (b.min - grow, b.size() + grow * 2.0);
        let mut pts: Vec<V3> = (0..4000).map(|_| lo + V3::new(next() * size.x, next() * size.y, next() * size.z)).collect();
        for _ in 0..40 {
            let a = lo + V3::new(next() * size.x, next() * size.y, next() * size.z);
            let e = lo + V3::new(next() * size.x, next() * size.y, next() * size.z);
            pts.extend((0..100).map(|i| a + (e - a) * (i as f64 / 100.0)));
        }
        // One point first: the driver may build the pipeline on its first dispatch.
        let t = std::time::Instant::now();
        k.values(&pts[..1]).unwrap();
        eprintln!("first dispatch (1 point): {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        let t = std::time::Instant::now();
        let mut gpu = k.values(&pts[..64]).unwrap();
        eprintln!("first 64-point probe: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        let t = std::time::Instant::now();
        k.values(&pts[..64]).unwrap();
        let probe = t.elapsed().as_secs_f64();
        let batch = ((0.03 / (probe / 64.0)) as usize).clamp(64, 4096);
        eprintln!("hulls on {}: 64 points in {:.1} ms; batches of {batch}", k.adapter, probe * 1e3);
        assert!(probe < 0.3, "the probe took {probe} s");
        let mut longest = probe;
        let t = std::time::Instant::now();
        for chunk in pts[64..].chunks(batch) {
            let t0 = std::time::Instant::now();
            gpu.extend(k.values(chunk).unwrap());
            longest = longest.max(t0.elapsed().as_secs_f64());
            assert!(longest < 0.3, "a batch of {} took {longest} s", chunk.len());
        }
        let gpu_seconds = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let cpu: Vec<f64> = pts.iter().map(|&p| s.sd(p)).collect();
        let cpu_seconds = t.elapsed().as_secs_f64();
        let resolve = scale * 1e-5;
        let (mut worst, mut signs, mut over) = (0.0f64, 0, 0);
        for ((p, g), c) in pts.iter().zip(&gpu).zip(&cpu) {
            let g = *g as f64;
            let e = (g - c).abs();
            worst = worst.max(e);
            over += (e > resolve) as usize;
            if c.abs() > resolve && (g < 0.0) != (*c < 0.0) {
                signs += 1;
                eprintln!("sign at {p:?}: GPU {g}, CPU {c}");
            }
        }
        eprintln!(
            "{} points: worst |GPU - CPU| {worst:e} (scale {scale}), {over} past 1e-5 of the scale, {signs} sign errors; GPU {:.3} s (longest batch {:.1} ms), CPU {:.3} s (one thread)",
            pts.len(),
            gpu_seconds,
            longest * 1e3,
            cpu_seconds
        );
        assert_eq!(signs, 0);
        assert!(worst < scale * 1e-5, "max error {worst} at scale {scale}");
    }

    /// Springs and helical sweeps on the GPU against the CPU reference: points through the
    /// model, points along lines through it, points on and near each spring's center curve
    /// and axis, and a 50-turn spring alone. Skips without a GPU.
    #[test]
    fn helices_match_reference() {
        let s = isc_field::helix::specimen_solid();
        let k = match Kernel::new(&s) {
            Ok(k) => k,
            Err(e) if e.contains("no GPU") => {
                eprintln!("skipped: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let c = check(&s, &k, 200_000).unwrap();
        let mut pts = Vec::new();
        let b = s.bounds();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..200 {
            let a = b.min + V3::new(next() * b.size().x, next() * b.size().y, next() * b.size().z);
            let e = b.min + V3::new(next() * b.size().x, next() * b.size().y, next() * b.size().z);
            pts.extend((0..1000).map(|i| a + (e - a) * (i as f64 / 1000.0)));
        }
        // The first spring (r 2, wire 0.3, pitch 1.5, 3.25 turns, at the origin): on, just
        // off and inside its wire, and on its axis.
        for i in 0..4000 {
            let t = 3.25 * std::f64::consts::TAU * i as f64 / 4000.0;
            let c = V3::new(2.0 * t.cos(), 2.0 * t.sin(), 1.5 * t / std::f64::consts::TAU);
            let out = V3::new(t.cos(), t.sin(), 0.0);
            for h in [0.0, 0.1, 0.299, 0.3, 0.301, 0.5] {
                pts.push(c + out * h);
            }
            pts.push(V3::new(0.0, 0.0, 6.0 * i as f64 / 4000.0 - 0.5));
        }
        let gpu = k.values(&pts).unwrap();
        let resolve = c.scale * 1e-5;
        let mut near_error = 0.0f64;
        for (p, g) in pts.iter().zip(&gpu) {
            let cpu = s.sd(*p);
            let g = *g as f64;
            near_error = near_error.max((g - cpu).abs());
            if cpu.abs() > resolve {
                assert_eq!(g < 0.0, cpu < 0.0, "the sign at {p:?}: GPU {g}, CPU {cpu}");
            }
        }
        eprintln!(
            "helices on {}: {} points through the model, worst |GPU - CPU| {:e} (scale {}), {} sign errors, GPU {:.3} s, CPU {:.3} s (one thread); {} points along lines and near the wire, worst {:e}",
            k.adapter, c.points, c.max_error, c.scale, c.sign_errors, c.gpu_seconds, c.cpu_seconds, pts.len(), near_error
        );
        assert_eq!(c.sign_errors, 0);
        assert!(c.max_error < c.scale * 1e-5, "max error {} at scale {}", c.max_error, c.scale);
        assert!(near_error < c.scale * 1e-5, "along lines: max error {near_error} at scale {}", c.scale);

        // A 50-turn spring alone.
        let s = isc_field::read("spring(r = 3, wire_r = 0.4, pitch = -1, turns = 50, start = 17);", &isc_field::Options::default()).unwrap().solid;
        let k = Kernel::new(&s).unwrap();
        let c = check(&s, &k, 200_000).unwrap();
        eprintln!("50-turn spring: worst |GPU - CPU| {:e} (scale {}), {} sign errors", c.max_error, c.scale, c.sign_errors);
        assert_eq!(c.sign_errors, 0);
        assert!(c.max_error < c.scale * 1e-5, "max error {} at scale {}", c.max_error, c.scale);
    }

    /// Outlines (segments, quadratic and cubic pieces, the nonzero rule) on the GPU against
    /// the CPU reference: points through the model, and points on and just off the curves.
    /// Skips without a GPU.
    #[test]
    fn outlines_match_reference() {
        use isc_field::geom::V2;
        let s = isc_field::outline::specimen_solid();
        let k = match Kernel::new(&s) {
            Ok(k) => k,
            Err(e) if e.contains("no GPU") => {
                eprintln!("skipped: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let c = check(&s, &k, 200_000).unwrap();
        // The flat outlines (not the turned one) at mid height, on and off their pieces.
        let mut pts = Vec::new();
        for (i, o) in isc_field::outline::specimen().iter().enumerate() {
            if i == 2 {
                continue;
            }
            for q in &o.pieces {
                for j in 0..=64 {
                    let t = j as f64 / 64.0;
                    let (a, b) = (q.at((t - 1e-3).max(0.0)), q.at((t + 1e-3).min(1.0)));
                    let n = V2::new(a.y - b.y, b.x - a.x);
                    let n = n * (1.0 / n.len());
                    for h in [0.0, 1e-4, -1e-4, 1e-2, -1e-2, 0.3, -0.3] {
                        let p = q.at(t) + n * h;
                        pts.push(V3::new(p.x, p.y, 2.0));
                    }
                }
            }
        }
        let gpu = k.values(&pts).unwrap();
        let resolve = c.scale * 1e-5;
        let mut near_error = 0.0f64;
        for (p, g) in pts.iter().zip(&gpu) {
            let cpu = s.sd(*p);
            let g = *g as f64;
            near_error = near_error.max((g - cpu).abs());
            if cpu.abs() > resolve {
                assert_eq!(g < 0.0, cpu < 0.0, "the sign at {p:?}: GPU {g}, CPU {cpu}");
            }
        }
        eprintln!(
            "outlines on {}: {} points through the model, worst |GPU - CPU| {:e} (scale {}), {} sign errors, GPU {:.3} s, CPU {:.3} s (one thread); {} points on and near the curves, worst {:e}",
            k.adapter,
            c.points,
            c.max_error,
            c.scale,
            c.sign_errors,
            c.gpu_seconds,
            c.cpu_seconds,
            pts.len(),
            near_error
        );
        assert_eq!(c.sign_errors, 0);
        assert!(c.max_error < c.scale * 1e-5, "max error {} at scale {}", c.max_error, c.scale);
        assert!(near_error < c.scale * 1e-5, "near the curves: max error {near_error} at scale {}", c.scale);
    }
}
