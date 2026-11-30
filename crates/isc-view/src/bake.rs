//! Bricks read on the GPU from their own tapes (M2 steps 3 and 4, docs/ROADMAP.md): the
//! model's shapes uploaded once, each batch of bricks sent as a corner, a tape and a slot,
//! read by one fixed interpreter (`bake.wgsl`) and packed into the atlas in place. A word of
//! flags per brick comes back, and the list of nodes it leaves to the CPU (within single
//! precision of zero), whose values go back through `patch`.

use bytemuck::{Pod, Zeroable};
use isc_field::geom::{Affine2, V2, V3};
use isc_field::solid::Shape2;
use isc_tape::{Kind, Lift, Op, Shape, Tape};

use crate::cache::WORDS;

/// The longest tape the interpreter takes, and the registers it may use (`REGS` in the
/// shaders; `pack_tape` gives them out).
pub const MAX_OPS: usize = 64;
pub const REGS: u32 = 16;
/// The shader shared by the bake and the caster: the shapes and the interpreter, with the
/// outline functions it calls (`isc_wgsl::OUTLINE_WGSL`).
pub fn field_wgsl() -> String {
    format!("{}\n{}\n{}", isc_wgsl::OUTLINE_WGSL, isc_wgsl::SWEEP_WGSL, include_str!("field.wgsl"))
}
/// Bricks in one dispatch, at most.
pub const BATCH: usize = 16384;
/// Flags: a node not stored as full air, one not as full material, one marked for the CPU.
pub const NOT_AIR: u32 = 1;
pub const NOT_SOLID: u32 = 2;
pub const RECHECKS: u32 = 4;
/// A node at or below zero (or left to the CPU).
pub const NOT_POSITIVE: u32 = 8;
/// Bits 16 to 21 of a brick's flags: how far its cached surface strays from the exact one,
/// in 64ths of a cell (at most 63).
pub const ERROR_SHIFT: u32 = 16;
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
    l0: [f32; 4],
    l1: [f32; 4],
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

/// A plane shape's 2D map, divisor and kind (circle 5, rectangle 6, edges 7, outline 8)
/// into its packed shape, its rows into the tables.
fn plane(g: &mut ShapeG, map2: &Affine2, div2: f64, shape: &Shape2, table: &mut dyn FnMut(Vec<[f32; 4]>, &mut ShapeG)) {
    g.p0 = [f(map2.m[0][0]), f(map2.m[0][1]), f(map2.t.x), f(div2)];
    g.p1 = [f(map2.m[1][0]), f(map2.m[1][1]), f(map2.t.y), 0.0];
    match shape {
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
            table(p.edges().map(|(a, b)| [f(a.x), f(a.y), f(b.x), f(b.y)]).collect(), g);
        }
        Shape2::Edges(e) => {
            g.k[0] = 7;
            table(e.edges.iter().map(|e| [f(e[0].x), f(e[0].y), f(e[1].x), f(e[1].y)]).collect(), g);
        }
        Shape2::Outline(o) => {
            // Segments, quadratics, cubics, arcs, then ellipses (`isc_wgsl::outline_rows`):
            // how many of the first four in a, of ellipses in d.y; d.z 1 for the even-odd rule.
            g.k[0] = 8;
            let (rows, [nl, nq, nc, na, ne]) = isc_wgsl::outline_rows(o);
            g.a = [nl as f32, nq as f32, nc as f32, na as f32];
            g.d[1] = ne as f32;
            g.d[2] = (o.fill == isc_field::solid::Fill::EvenOdd) as u32 as f32;
            table(rows.iter().map(|r| r.map(f)).collect(), g);
        }
        // The tape makes plane shapes of these five only.
        _ => g.k[0] = 7,
    }
}

/// A profile as one plane shape under its 2D maps (composed as isc_tape composes a plane
/// shape's maps), or None where it is built from booleans.
fn plane_leaf(s: &Shape2) -> Option<(&Shape2, Affine2, f64)> {
    let mut map2 = Affine2 { m: [[1.0, 0.0], [0.0, 1.0]], t: V2::new(0.0, 0.0) };
    let mut div2 = 1.0;
    let mut s = s;
    loop {
        match s {
            Shape2::Circle { .. } | Shape2::Rect { .. } | Shape2::Polygon(_) | Shape2::Edges(_) | Shape2::Outline(_) => return Some((s, map2, div2)),
            Shape2::Transform(t) => {
                // t.to_child after map2.
                let (o, a) = (&t.to_child, map2);
                let m = [[o.m[0][0] * a.m[0][0] + o.m[0][1] * a.m[1][0], o.m[0][0] * a.m[0][1] + o.m[0][1] * a.m[1][1]], [o.m[1][0] * a.m[0][0] + o.m[1][1] * a.m[1][0], o.m[1][0] * a.m[0][1] + o.m[1][1] * a.m[1][1]]];
                let tt = Affine2 { m: o.m, t: V2::new(0.0, 0.0) }.apply(a.t);
                map2 = Affine2 { m, t: V2::new(tt.x + o.t.x, tt.y + o.t.y) };
                div2 *= t.norm;
                s = &t.child;
            }
            _ => return None,
        }
    }
}

/// The model's shapes as the kernel reads them, and their tables; an error for a shape the
/// interpreter cannot read.
/// A shape kind the GPU never reads: a placeholder for a shape only the CPU evaluates.
const CPU_ONLY: u32 = 255;

/// Whether a shape is read on the CPU only (a hull, or a 2D hull in a plane).
fn cpu_only(s: &Shape) -> bool {
    match &s.kind {
        Kind::Hull(_) => true,
        Kind::Plane { shape, .. } => matches!(**shape, Shape2::Hull(_)),
        _ => false,
    }
}

/// Whether a brick's tape is baked on the GPU: it packs (`pack_tape`) and reads no shape the
/// GPU leaves to the CPU. Otherwise the brick is read on the CPU and the caster gets no tape
/// for it, so it is drawn from the cache alone.
/// Whether a brick's tape reads one of a hull's aspects (`Tape::hull_aspects`): proven only
/// to the tolerance its nodes are read to, so its nodes within that of zero go back to the
/// CPU, which reads the hull itself there (`Tape::eval_ops_within`), to keep the sign.
pub fn reads_aspects(tape: &Tape, ops: &[Op]) -> bool {
    ops.iter().any(|op| match *op {
        Op::Half(..) => true,
        Op::Shape(k) => tape.aspect_of.get(k as usize).is_some_and(|&h| h != u32::MAX),
        _ => false,
    })
}

pub fn on_gpu(tape: &Tape, ops: &[Op]) -> bool {
    pack_tape(ops).is_some() && !ops.iter().any(|op| matches!(*op, Op::Shape(k) if cpu_only(&tape.shapes[k as usize])))
}

fn pack(tape: &Tape) -> Result<(Vec<ShapeG>, Vec<[f32; 4]>), String> {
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
                l0: [0.0; 4],
                l1: [0.0; 4],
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
                Kind::RoundCone { h, r1, r2 } => {
                    g.k[0] = 11;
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
                Kind::Wedge { lo, hi, reflex } => {
                    g.k[0] = 9;
                    g.l0 = [f(lo.x), f(lo.y), f(hi.x), f(hi.y)];
                    g.a[0] = *reflex as u32 as f32;
                }
                Kind::Spring(sp) => {
                    g.k[0] = 10;
                    g.l0 = [f(sp.r), f(sp.wire), f(sp.p), f(sp.whole)];
                    g.l1 = [f(sp.rem), 0.0, 0.0, 0.0];
                }
                // A hull's search over directions is read on the CPU only (`on_gpu`): it
                // spills on an integrated GPU (2.4 ms a point measured, long enough per batch
                // to reset the display driver). No GPU tape reads this entry; a brick where
                // the hull is proven to read as one of its aspects reads that instead
                // (`isc_tape::Tape::hull_aspects`: a half-space, `Op::Half`, or a shape
                // packed here).
                Kind::Hull(_) => g.k[0] = CPU_ONLY,
                Kind::Plane { shape, .. } if matches!(**shape, Shape2::Hull(_)) => g.k[0] = CPU_ONLY,
                Kind::Helix(h) => {
                    // The profile as one plane shape under its 2D maps; lift 3.
                    let (leaf, map2, div2) = plane_leaf(&h.field).ok_or("the viewer reads helical sweeps whose profile is one polygon, circle, rectangle or outline (under 2D maps); this one is built from booleans (planned)")?;
                    g.k[1] = 3;
                    let m = &h.map;
                    g.l0 = [f(m.p), f(m.whole), f(m.rem), f(m.eps)];
                    g.l1 = [f(m.rho_min), f(m.rho_max), f(m.zlo), f(m.zhi)];
                    g.d[3] = f(m.grow);
                    plane(&mut g, &map2, div2, leaf, &mut table);
                }
                Kind::Plane { lift, map2, div2, shape } => {
                    g.k[1] = match lift {
                        Lift::Xy => 0,
                        Lift::Rz => 1,
                        Lift::Twist(m) => {
                            g.l0 = [f(m.h), f(m.turn), f(m.scale.x), f(m.scale.y)];
                            g.l1 = [f(m.lip), f(m.r0), f(m.r1), 0.0];
                            2
                        }
                    };
                    plane(&mut g, map2, *div2, shape, &mut table);
                }
            }
            Ok(g)
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok((shapes, tables))
}

/// A tape as the interpreter (field.wgsl) reads it: each instruction (code | register
/// written << 8, a, b, constant bits), operands given as registers. Registers are given out
/// in order and each value's freed after its last use (a value used nowhere else is the
/// root's, used at the end), so a register is reused as soon as it can be: a balanced tree
/// of mins and maxes of n shapes needs about log2 n. None where the tape is longer than
/// MAX_OPS or needs more than REGS registers (the CPU reads those bricks).
pub fn pack_tape(ops: &[Op]) -> Option<Vec<[u32; 4]>> {
    if ops.len() > MAX_OPS {
        return None;
    }
    let args = |op: &Op| -> [Option<u32>; 3] {
        match *op {
            Op::Min(a, b) | Op::Max(a, b) | Op::Extrude(a, b) => [Some(a), Some(b), None],
            Op::Sector(a, b, w) => [Some(a), Some(b), Some(w)],
            Op::Neg(a) => [Some(a), None, None],
            Op::Const(_) | Op::Shape(_) | Op::Half(..) => [None, None, None],
        }
    };
    let mut last = vec![usize::MAX; ops.len()];
    for (i, op) in ops.iter().enumerate() {
        for a in args(op).into_iter().flatten() {
            last[a as usize] = i;
        }
    }
    let (mut reg, mut free, mut next) = (vec![0u32; ops.len()], Vec::<u32>::new(), 0u32);
    let mut out = Vec::with_capacity(ops.len());
    for (i, op) in ops.iter().enumerate() {
        let a = args(op);
        let r = |x: Option<u32>| x.map_or(0, |x| reg[x as usize]);
        let (ra, rb, rw) = (r(a[0]), r(a[1]), r(a[2]));
        // Operands read here for the last time give their registers back first.
        for x in a.into_iter().flatten() {
            let x = x as usize;
            if last[x] == i && !free.contains(&reg[x]) {
                free.push(reg[x]);
            }
        }
        let dst = match free.pop() {
            Some(d) => d,
            None => {
                next += 1;
                next - 1
            }
        };
        if dst >= REGS {
            return None;
        }
        reg[i] = dst;
        out.push(match *op {
            Op::Const(v) => [dst << 8, 0, 0, f(v).to_bits()],
            Op::Shape(k) => [1 | (dst << 8), k, 0, 0],
            Op::Min(..) => [2 | (dst << 8), ra, rb, 0],
            Op::Max(..) => [3 | (dst << 8), ra, rb, 0],
            Op::Neg(_) => [4 | (dst << 8), ra, 0, 0],
            Op::Extrude(..) => [5 | (dst << 8), ra, rb, 0],
            // The wedge's side's register in the constant's word.
            Op::Sector(..) => [6 | (dst << 8), ra, rb, rw],
            // The normal's octahedral coordinates and the offset.
            Op::Half(_, h) => [7 | (dst << 8), h[0].to_bits(), h[1].to_bits(), h[2].to_bits()],
        });
    }
    Some(out)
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
        let code = format!("{}\n{}", field_wgsl(), include_str!("bake.wgsl"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("bake"), source: wgpu::ShaderSource::Wgsl(code.into()) });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bake"),
            entries: &[
                entry(0, true),
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                entry(2, false),
                entry(3, false),
                entry(4, true),
                entry(5, true),
                entry(6, true),
                entry(7, false),
                entry(8, false),
            ],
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
        let (shapes, tables) = pack(tape)?;
        let shapes = storage(&device, "shapes", bytemuck::cast_slice(&shapes));
        let tables = storage(&device, "tables", bytemuck::cast_slice(&tables));
        Ok(GpuBake { device, queue, pipeline, layout, patcher, patch_layout, shapes, tables, adapter })
    }

    /// Bricks of cells of side h from these first nodes, each read from its tape (at most
    /// `MAX_OPS` instructions) into its slot of `atlas`: F over `clamp` in 16 bits,
    /// `RECHECK` within `resolve` of zero (those nodes listed). At most `BATCH` bricks.
    #[allow(clippy::too_many_arguments)]
    /// With `keep`, each brick's tape is copied for the caster to that buffer at the offset
    /// given for it (u32::MAX: none), and its slot's header written (`store::Pool`).
    #[allow(clippy::too_many_arguments)]
    pub fn bake_into(&self, atlas: &wgpu::Buffer, keep: Option<(&wgpu::Buffer, &[u32])>, origins: &[V3], tapes: &[&[Op]], slots: &[u32], h: f64, clamp: f64, resolve: f64) -> Result<Placed, String> {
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
            .enumerate()
            .map(|(i, ((o, t), &slot))| {
                let first = ops.len() as u32;
                ops.extend(pack_tape(t).expect("a tape the GPU takes (`pack_tape`)"));
                let at = keep.map_or(u32::MAX, |(_, at)| at[i]);
                BrickG { o: [o.x as f32, o.y as f32, o.z as f32, h as f32], t: [first, t.len() as u32, slot, at] }
            })
            .collect();
        let params: [u32; 4] = [(clamp as f32).to_bits(), (resolve as f32).to_bits(), n as u32, keep.is_some() as u32];
        let pb = {
            use wgpu::util::DeviceExt;
            dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("params"), contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM })
        };
        let (ob, bb) = (storage(dev, "ops", bytemuck::cast_slice(&ops)), storage(dev, "bricks", bytemuck::cast_slice(&bricks)));
        let spare = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("no tapes"), size: 16, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
        let kept = keep.map_or(&spare, |k| k.0);
        let fb = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("flags"), size: (n * 4).max(16) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        // Room for every node, the count first.
        let rb = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("rechecks"), size: ((n * crate::cache::NODES + 1) * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        self.queue.write_buffer(&rb, 0, &[0u8; 4]);
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bake"),
            layout: &self.layout,
            entries: &[&bb, &pb, atlas, &fb, &self.shapes, &self.tables, &ob, &rb, kept].iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect::<Vec<_>>(),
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

    /// The model's shapes and their tables, as the kernels read them (bindings 4 and 5).
    pub fn shapes(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.shapes, &self.tables)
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
            let placed = self.bake_into(&atlas, None, os, ts, &slots, h, clamp, resolve)?;
            out.words.extend_from_slice(bytemuck::cast_slice::<u8, u32>(&read_back(&self.device, &self.queue, &atlas, size)?));
            out.flags.extend(placed.flags);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use isc_tape::{Scratch, Special};

    /// The packed program, run as the interpreter runs it (registers given out by
    /// `pack_tape`), gives the tape's value.
    fn run(t: &Tape, prog: &[[u32; 4]], p: V3) -> f64 {
        let mut reg = [0.0f64; REGS as usize];
        let mut last = 0;
        for w in prog {
            let (code, dst) = (w[0] & 0xff, (w[0] >> 8) as usize);
            let v = match code {
                0 => f32::from_bits(w[3]) as f64,
                1 => t.shapes[w[1] as usize].sd(p),
                2 => reg[w[1] as usize].min(reg[w[2] as usize]),
                3 => reg[w[1] as usize].max(reg[w[2] as usize]),
                4 => -reg[w[1] as usize],
                5 => isc_field::solid::extrude(reg[w[1] as usize], reg[w[2] as usize]),
                _ => {
                    if reg[w[3] as usize] <= 0.0 {
                        reg[w[1] as usize]
                    } else {
                        reg[w[2] as usize]
                    }
                }
            };
            reg[dst] = v;
            last = dst;
        }
        reg[last]
    }

    #[test]
    fn packed_tapes_read_as_the_tape() {
        let models = [include_str!("../../../tests/fixtures/bracket.csg"), include_str!("../../../tests/fixtures/holes-1000.csg")].map(|src| isc_field::read(src, &Default::default()).unwrap().solid);
        for s in models.into_iter().chain([isc_field::sweep::specimen_solid(), isc_field::helix::specimen_solid()]) {
            let t = Tape::new(&s);
            let b = s.bounds();
            let mut sc = Scratch::default();
            let mut regs = Vec::new();
            let mut packed = 0;
            // Tapes made for boxes of three sizes across the model, as the cache makes them.
            for (k, side) in [b.size().max_comp() / 8.0, b.size().max_comp() / 32.0, b.size().max_comp() / 128.0].into_iter().enumerate() {
                for i in 0..200 {
                    let f = |j: u64| ((i as u64 * 2654435761 + j * 40503 + k as u64 * 977) % 1000) as f64 / 1000.0;
                    let c = b.min + V3::new(f(1) * b.size().x, f(2) * b.size().y, f(3) * b.size().z);
                    let Special::Ops(ops) = t.specialize(&t.ops, c, side, side * 0.2, &mut sc) else { continue };
                    let Some(prog) = pack_tape(&ops) else { continue };
                    packed += 1;
                    for j in 0..8 {
                        let p = c + V3::new(f(10 + j) - 0.5, f(20 + j) - 0.5, f(30 + j) - 0.5) * side;
                        let (want, got) = (t.eval_ops(&ops, p, &mut regs), run(&t, &prog, p));
                        assert!(want == got || (want - got).abs() <= 1e-9 * want.abs().max(1.0), "at {p:?}: tape {want}, packed {got}");
                    }
                }
            }
            if let Some(prog) = pack_tape(&t.ops) {
                assert_eq!(run(&t, &prog, b.center()), t.eval(b.center()));
            }
            assert!(packed > 100, "only {packed} tapes packed");
        }
    }
}
