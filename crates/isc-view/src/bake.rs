//! Bricks read on the GPU from their own tapes (M2 steps 3 and 4, docs/ROADMAP.md): the
//! model's shapes uploaded once, each batch of bricks sent as a corner, a tape and a slot,
//! read by one fixed interpreter (`bake.wgsl`) and packed into the atlas in place. A word of
//! flags per brick comes back, and the list of nodes it leaves to the CPU (within single
//! precision of zero), whose values go back through `patch`.

use bytemuck::{Pod, Zeroable};
use isc_field::geom::V3;
use isc_field::solid::Shape2;
use isc_tape::{Kind, Lift, Op, Tape};

use crate::cache::WORDS;

/// The longest tape the interpreter takes (`REGS` in bake.wgsl).
pub const MAX_OPS: usize = 64;
/// Bricks in one dispatch, at most.
pub const BATCH: usize = 16384;
/// Flags: a node not stored as full air, one not as full material, one marked for the CPU.
pub const NOT_AIR: u32 = 1;
pub const NOT_SOLID: u32 = 2;
pub const RECHECKS: u32 = 4;
/// A node at or below zero (or left to the CPU).
pub const NOT_POSITIVE: u32 = 8;
/// A node the GPU leaves to the CPU.
pub const RECHECK: u16 = 0x8000;
/// What the kernel reads for an infinite constant.
const FAR: f32 = 1.0e30;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShapeG {
    m: [[f32; 4]; 3],
    a: [f32; 4],
    p0: [f32; 4],
    p1: [f32; 4],
    k: [u32; 4],
    d: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BrickG {
    o: [f32; 4],
    t: [u32; 4],
}

pub struct GpuBake {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    patcher: wgpu::ComputePipeline,
    patch_layout: wgpu::BindGroupLayout,
    shapes: wgpu::Buffer,
    tables: wgpu::Buffer,
    pub adapter: String,
}

/// Packed bricks: `WORDS` words and a flags word each.
pub struct Baked {
    pub words: Vec<u32>,
    pub flags: Vec<u32>,
}

/// Bricks baked into an atlas: a flags word each, and the nodes left to the CPU, as
/// (brick, node).
pub struct Placed {
    pub flags: Vec<u32>,
    pub rechecks: Vec<(u32, u32)>,
}

/// Writes words of an atlas in place, each (word, mask, bits, 1): word = word & !mask | bits.
const PATCH: &str = r#"
@group(0) @binding(0) var<storage, read_write> words: array<u32>;
@group(0) @binding(1) var<storage, read> patches: array<vec4<u32>>;

@compute @workgroup_size(64)
fn write_words(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + 65535u * 64u * id.y;
    if (i >= arrayLength(&patches)) {
        return;
    }
    let p = patches[i];
    if (p.w == 0u) {
        return;
    }
    words[p.x] = (words[p.x] & ~p.y) | p.z;
}
"#;

fn f(x: f64) -> f32 {
    if x.is_finite() {
        x as f32
    } else if x > 0.0 {
        FAR
    } else {
        -FAR
    }
}

/// The model's shapes as the kernel reads them, and their tables.
fn pack(tape: &Tape) -> (Vec<ShapeG>, Vec<[f32; 4]>) {
    let mut tables: Vec<[f32; 4]> = Vec::new();
    let shapes = tape
        .shapes
        .iter()
        .map(|s| {
            let m = &s.map;
            let mut g = ShapeG {
                m: [0, 1, 2].map(|r| [f(m.m[r][0]), f(m.m[r][1]), f(m.m[r][2]), f([m.t.x, m.t.y, m.t.z][r])]),
                a: [0.0; 4],
                p0: [1.0, 0.0, 0.0, 1.0],
                p1: [0.0, 1.0, 0.0, 0.0],
                k: [0; 4],
                d: [f(s.div), 0.0, 0.0, 0.0],
            };
            let mut table = |rows: Vec<[f32; 4]>, g: &mut ShapeG| {
                g.k[2] = tables.len() as u32;
                g.k[3] = rows.len() as u32;
                tables.extend(rows);
            };
            match &s.kind {
                Kind::Sphere { r } => g.a[0] = f(*r),
                Kind::Cuboid { half } => {
                    g.k[0] = 1;
                    g.a = [f(half.x), f(half.y), f(half.z), 0.0];
                }
                Kind::Frustum { h, r1, r2 } => {
                    g.k[0] = 2;
                    g.a = [f(*h), f(*r1), f(*r2), 0.0];
                }
                Kind::Polyhedron(mesh) => {
                    g.k[0] = 3;
                    let rows: Vec<[f32; 4]> = mesh.tris.iter().flat_map(|t| t.iter().map(|&i| mesh.points[i as usize]).map(|p| [f(p.x), f(p.y), f(p.z), 0.0])).collect();
                    table(rows, &mut g);
                    // Triangles, not rows.
                    g.k[3] /= 3;
                }
                Kind::Slab { h } => {
                    g.k[0] = 4;
                    g.a[0] = f(*h);
                }
                Kind::Plane { lift, map2, div2, shape } => {
                    g.k[1] = (*lift == Lift::Rz) as u32;
                    g.p0 = [f(map2.m[0][0]), f(map2.m[0][1]), f(map2.t.x), f(*div2)];
                    g.p1 = [f(map2.m[1][0]), f(map2.m[1][1]), f(map2.t.y), 0.0];
                    match &**shape {
                        Shape2::Circle { r } => {
                            g.k[0] = 5;
                            g.a[0] = f(*r);
                        }
                        Shape2::Rect { half } => {
                            g.k[0] = 6;
                            g.a = [f(half.x), f(half.y), 0.0, 0.0];
                        }
                        Shape2::Polygon(p) => {
                            g.k[0] = 7;
                            table(p.edges().map(|(a, b)| [f(a.x), f(a.y), f(b.x), f(b.y)]).collect(), &mut g);
                        }
                        Shape2::Edges(e) => {
                            g.k[0] = 7;
                            table(e.edges.iter().map(|e| [f(e[0].x), f(e[0].y), f(e[1].x), f(e[1].y)]).collect(), &mut g);
                        }
                        // The tape makes plane shapes of these four only.
                        _ => g.k[0] = 7,
                    }
                }
            }
            g
        })
        .collect();
    (shapes, tables)
}

fn op_words(op: &Op) -> [u32; 4] {
    match *op {
        Op::Const(c) => [0, 0, 0, f(c).to_bits()],
        Op::Shape(k) => [1, k, 0, 0],
        Op::Min(a, b) => [2, a, b, 0],
        Op::Max(a, b) => [3, a, b, 0],
        Op::Neg(a) => [4, a, 0, 0],
        Op::Extrude(a, b) => [5, a, b, 0],
    }
}

fn storage(dev: &wgpu::Device, label: &str, data: &[u8]) -> wgpu::Buffer {
    use wgpu::util::DeviceExt;
    let mut bytes = data.to_vec();
    if bytes.len() < 16 {
        bytes.resize(16, 0);
    }
    dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: &bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC })
}

fn entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

/// Reads a buffer's first `size` bytes back (one submit, waited for).
/// Reads `size` bytes of `src` from `offset` back (one submit, waited for).
pub fn read_range(dev: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer, offset: u64, size: u64) -> Result<Vec<u8>, String> {
    let back = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("read back"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("read back") });
    enc.copy_buffer_to_buffer(src, offset, &back, 0, size);
    queue.submit([enc.finish()]);
    back.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    dev.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(60)) }).map_err(|e| format!("GPU did not finish: {e}"))?;
    let data = back.slice(..).get_mapped_range().map_err(|e| format!("GPU results: {e:?}"))?.to_vec();
    Ok(data)
}

fn read_back(dev: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer, size: u64) -> Result<Vec<u8>, String> {
    let size = size.max(4).next_multiple_of(4);
    let back = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("read back"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("read back") });
    enc.copy_buffer_to_buffer(src, 0, &back, 0, size);
    queue.submit([enc.finish()]);
    back.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    dev.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(60)) }).map_err(|e| format!("GPU did not finish: {e}"))?;
    let data = back.slice(..).get_mapped_range().map_err(|e| format!("GPU results: {e:?}"))?.to_vec();
    Ok(data)
}

impl GpuBake {
    /// The interpreter on a GPU of its own, with the model's shapes uploaded.
    pub fn new(tape: &Tape) -> Result<GpuBake, String> {
        let (device, queue, adapter) = crate::gpu::headless()?;
        GpuBake::on(device, queue, adapter, tape)
    }

    /// The interpreter on this device (the renderer's, so bricks go straight into the atlas
    /// it draws from), with the model's shapes uploaded.
    pub fn on(device: wgpu::Device, queue: wgpu::Queue, adapter: String, tape: &Tape) -> Result<GpuBake, String> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("bake"), source: wgpu::ShaderSource::Wgsl(include_str!("bake.wgsl").into()) });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bake"),
            entries: &[entry(0, true), entry(1, true), entry(2, true), entry(3, true), entry(4, true), entry(5, false), entry(6, false), entry(7, false)],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("bake"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("bake"), layout: Some(&pl), module: &module, entry_point: Some("bake"), compilation_options: Default::default(), cache: None });
        let pmodule = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("patch"), source: wgpu::ShaderSource::Wgsl(PATCH.into()) });
        let patch_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("patch"), entries: &[entry(0, false), entry(1, true)] });
        let ppl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("patch"), bind_group_layouts: &[Some(&patch_layout)], immediate_size: 0 });
        let patcher = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("patch"), layout: Some(&ppl), module: &pmodule, entry_point: Some("write_words"), compilation_options: Default::default(), cache: None });
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(format!("the bake kernel: {e}"));
        }
        let (shapes, tables) = pack(tape);
        let shapes = storage(&device, "shapes", bytemuck::cast_slice(&shapes));
        let tables = storage(&device, "tables", bytemuck::cast_slice(&tables));
        Ok(GpuBake { device, queue, pipeline, layout, patcher, patch_layout, shapes, tables, adapter })
    }

    /// Bricks of cells of side h from these first nodes, each read from its tape (at most
    /// `MAX_OPS` instructions) into its slot of `atlas`: F over `clamp` in 16 bits,
    /// `RECHECK` within `resolve` of zero (those nodes listed). At most `BATCH` bricks.
    #[allow(clippy::too_many_arguments)]
    pub fn bake_into(&self, atlas: &wgpu::Buffer, origins: &[V3], tapes: &[&[Op]], slots: &[u32], h: f64, clamp: f64, resolve: f64) -> Result<Placed, String> {
        let dev = &self.device;
        let n = origins.len();
        assert!(n <= BATCH && tapes.len() == n && slots.len() == n);
        if n == 0 {
            return Ok(Placed { flags: Vec::new(), rechecks: Vec::new() });
        }
        let mut ops: Vec<[u32; 4]> = Vec::new();
        let bricks: Vec<BrickG> = origins
            .iter()
            .zip(tapes)
            .zip(slots)
            .map(|((o, t), &slot)| {
                let first = ops.len() as u32;
                ops.extend(t.iter().map(op_words));
                BrickG { o: [o.x as f32, o.y as f32, o.z as f32, h as f32], t: [first, t.len() as u32, slot, 0] }
            })
            .collect();
        let params: [u32; 4] = [(clamp as f32).to_bits(), (resolve as f32).to_bits(), n as u32, 0];
        let (ob, bb, pb) = (storage(dev, "ops", bytemuck::cast_slice(&ops)), storage(dev, "bricks", bytemuck::cast_slice(&bricks)), storage(dev, "params", bytemuck::cast_slice(&params)));
        let fb = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("flags"), size: (n * 4).max(16) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        // Room for every node, the count first.
        let rb = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("rechecks"), size: ((n * crate::cache::NODES + 1) * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        self.queue.write_buffer(&rb, 0, &[0u8; 4]);
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bake"),
            layout: &self.layout,
            entries: &[&self.shapes, &self.tables, &ob, &bb, &pb, atlas, &fb, &rb].iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect::<Vec<_>>(),
        });
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bake") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("bake"), timestamp_writes: None });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups((n as u32).min(65535), (n as u32).div_ceil(65535), 1);
        }
        self.queue.submit([enc.finish()]);
        let flags = bytemuck::cast_slice::<u8, u32>(&read_back(dev, &self.queue, &fb, (n * 4) as u64)?)[..n].to_vec();
        let count = bytemuck::cast_slice::<u8, u32>(&read_back(dev, &self.queue, &rb, 4)?)[0] as usize;
        let rechecks = if count == 0 {
            Vec::new()
        } else {
            let raw = read_back(dev, &self.queue, &rb, ((count + 1) * 4) as u64)?;
            bytemuck::cast_slice::<u8, u32>(&raw)[1..=count].iter().map(|&x| (x / 1024, x % 1024)).collect()
        };
        Ok(Placed { flags, rechecks })
    }

    /// Writes these words of `atlas` in place: (word, mask, bits) each.
    pub fn patch(&self, atlas: &wgpu::Buffer, patches: &[(u32, u32, u32)]) {
        if patches.is_empty() {
            return;
        }
        let rows: Vec<[u32; 4]> = patches.iter().map(|&(w, m, b)| [w, m, b, 1]).collect();
        let pb = storage(&self.device, "patches", bytemuck::cast_slice(&rows));
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("patch"),
            layout: &self.patch_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: atlas.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: pb.as_entire_binding() }],
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("patch") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("patch"), timestamp_writes: None });
            pass.set_pipeline(&self.patcher);
            pass.set_bind_group(0, &bind, &[]);
            let groups = (rows.len() as u32).div_ceil(64);
            pass.dispatch_workgroups(groups.min(65535), groups.div_ceil(65535), 1);
        }
        self.queue.submit([enc.finish()]);
    }

    /// Writes a whole brick's words into its slot of `atlas` (a brick read on the CPU).
    pub fn write(&self, atlas: &wgpu::Buffer, slot: u32, words: &[u32]) {
        self.queue.write_buffer(atlas, slot as u64 * (WORDS * 4) as u64, bytemuck::cast_slice(words));
    }

    /// Bricks of cells of side h from these first nodes, each read from its tape (at most
    /// `MAX_OPS` instructions): F over `clamp` in 16 bits, `RECHECK` within `resolve` of
    /// zero, read back (for the CPU's cache, `Cache::level`).
    pub fn bake(&self, origins: &[V3], tapes: &[&[Op]], h: f64, clamp: f64, resolve: f64) -> Result<Baked, String> {
        let mut out = Baked { words: Vec::with_capacity(origins.len() * WORDS), flags: Vec::with_capacity(origins.len()) };
        for (os, ts) in origins.chunks(BATCH).zip(tapes.chunks(BATCH)) {
            let size = (os.len() * WORDS * 4) as u64;
            let atlas = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("words"), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
            let slots: Vec<u32> = (0..os.len() as u32).collect();
            let placed = self.bake_into(&atlas, os, ts, &slots, h, clamp, resolve)?;
            out.words.extend_from_slice(bytemuck::cast_slice::<u8, u32>(&read_back(&self.device, &self.queue, &atlas, size)?));
            out.flags.extend(placed.flags);
        }
        Ok(out)
    }
}
