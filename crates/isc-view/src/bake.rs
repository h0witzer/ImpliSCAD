//! Bricks read on the GPU from their own tapes (M2 step 3a, docs/ROADMAP.md): the model's
//! shapes uploaded once, each batch of bricks sent as a corner and a tape, read by one fixed
//! interpreter (`bake.wgsl`), and packed there. Only the packed words and a word of flags per
//! brick come back. Writing into the drawing atlas in place comes with the bricks kept on the
//! GPU (step 3b, with step 4).

use bytemuck::{Pod, Zeroable};
use isc_field::geom::V3;
use isc_field::solid::Shape2;
use isc_tape::{Kind, Lift, Op, Tape};

use crate::cache::WORDS;

/// The longest tape the interpreter takes (`REGS` in bake.wgsl).
pub const MAX_OPS: usize = 64;
/// Bricks in one dispatch.
const BATCH: usize = 32768;
/// Flags: a node not stored as full air, one not as full material, one marked for the CPU.
pub const NOT_AIR: u32 = 1;
pub const NOT_SOLID: u32 = 2;
pub const RECHECKS: u32 = 4;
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
    shapes: wgpu::Buffer,
    tables: wgpu::Buffer,
    pub adapter: String,
}

/// Packed bricks: `WORDS` words and a flags word each.
pub struct Baked {
    pub words: Vec<u32>,
    pub flags: Vec<u32>,
}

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
    dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: &bytes, usage: wgpu::BufferUsages::STORAGE })
}

fn entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

impl GpuBake {
    /// The interpreter on a GPU of its own, with the model's shapes uploaded.
    pub fn new(tape: &Tape) -> Result<GpuBake, String> {
        let (device, queue, adapter) = crate::gpu::headless()?;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("bake"), source: wgpu::ShaderSource::Wgsl(include_str!("bake.wgsl").into()) });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bake"),
            entries: &[entry(0, true), entry(1, true), entry(2, true), entry(3, true), entry(4, true), entry(5, false), entry(6, false)],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("bake"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("bake"), layout: Some(&pl), module: &module, entry_point: Some("bake"), compilation_options: Default::default(), cache: None });
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(format!("the bake kernel: {e}"));
        }
        let (shapes, tables) = pack(tape);
        let shapes = storage(&device, "shapes", bytemuck::cast_slice(&shapes));
        let tables = storage(&device, "tables", bytemuck::cast_slice(&tables));
        Ok(GpuBake { device, queue, pipeline, layout, shapes, tables, adapter })
    }

    /// Bricks of cells of side h from these first nodes, each read from its tape (at most
    /// `MAX_OPS` instructions): F over `clamp` in 16 bits, `RECHECK` within `resolve` of
    /// zero.
    pub fn bake(&self, origins: &[V3], tapes: &[&[Op]], h: f64, clamp: f64, resolve: f64) -> Result<Baked, String> {
        let mut out = Baked { words: Vec::with_capacity(origins.len() * WORDS), flags: Vec::with_capacity(origins.len()) };
        let dev = &self.device;
        for (os, ts) in origins.chunks(BATCH).zip(tapes.chunks(BATCH)) {
            let mut ops: Vec<[u32; 4]> = Vec::new();
            let bricks: Vec<BrickG> = os
                .iter()
                .zip(ts)
                .map(|(o, t)| {
                    let first = ops.len() as u32;
                    ops.extend(t.iter().map(op_words));
                    BrickG { o: [o.x as f32, o.y as f32, o.z as f32, h as f32], t: [first, t.len() as u32, 0, 0] }
                })
                .collect();
            let params: [u32; 4] = [(clamp as f32).to_bits(), (resolve as f32).to_bits(), os.len() as u32, 0];
            let (ob, bb, pb) = (storage(dev, "ops", bytemuck::cast_slice(&ops)), storage(dev, "bricks", bytemuck::cast_slice(&bricks)), storage(dev, "params", bytemuck::cast_slice(&params)));
            let (wsize, fsize) = ((os.len() * WORDS * 4) as u64, (os.len() * 4).max(16) as u64);
            let make = |label: &str, size: u64, usage: wgpu::BufferUsages| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
            let (wb, fb) = (make("words", wsize, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC), make("flags", fsize, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC));
            let (wr, fr) = (make("words back", wsize, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST), make("flags back", fsize, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST));
            let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bake"),
                layout: &self.layout,
                entries: &[&self.shapes, &self.tables, &ob, &bb, &pb, &wb, &fb].iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect::<Vec<_>>(),
            });
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bake") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("bake"), timestamp_writes: None });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind, &[]);
                let n = os.len() as u32;
                pass.dispatch_workgroups(n.min(65535), n.div_ceil(65535), 1);
            }
            enc.copy_buffer_to_buffer(&wb, 0, &wr, 0, wsize);
            enc.copy_buffer_to_buffer(&fb, 0, &fr, 0, fsize);
            self.queue.submit([enc.finish()]);
            wr.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            fr.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            dev.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(60)) }).map_err(|e| format!("GPU did not finish: {e}"))?;
            out.words.extend_from_slice(bytemuck::cast_slice::<u8, u32>(&wr.slice(..).get_mapped_range().map_err(|e| format!("GPU results: {e:?}"))?));
            let flags = fr.slice(..).get_mapped_range().map_err(|e| format!("GPU results: {e:?}"))?;
            out.flags.extend_from_slice(&bytemuck::cast_slice::<u8, u32>(&flags)[..os.len()]);
        }
        Ok(out)
    }
}
