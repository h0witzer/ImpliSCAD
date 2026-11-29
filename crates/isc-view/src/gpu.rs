//! The caster on the GPU: its pipeline, the levels uploaded, frames drawn to a window or
//! offscreen, and the points rays meet read back for checking.

use bytemuck::{Pod, Zeroable};
use isc_field::geom::V3;

use crate::cache::{Level, MAX_LEVELS};

/// An orbiting camera: about `target`, `dist` away, at `az` degrees about +z from +x and
/// `el` above the xy plane, turned `roll` degrees about its line of sight, with a vertical
/// field of view of `fov` degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub target: V3,
    pub az: f64,
    pub el: f64,
    pub roll: f64,
    pub dist: f64,
    pub fov: f64,
}

impl Camera {
    /// A view of the whole box.
    pub fn fit(b: isc_field::Aabb) -> Camera {
        let fov: f64 = 30.0;
        Camera { target: b.center(), az: -60.0, el: 28.0, roll: 0.0, dist: Camera::fit_dist(b, fov), fov }
    }

    /// How far a camera with this field of view stands to see the whole box.
    pub fn fit_dist(b: isc_field::Aabb, fov: f64) -> f64 {
        let radius = (b.size().len() / 2.0).max(1e-6);
        radius / (fov.to_radians() / 2.0).sin() * 1.1
    }

    pub fn back(&self) -> V3 {
        let (az, el) = (self.az.to_radians(), self.el.to_radians());
        V3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin())
    }

    pub fn eye(&self) -> V3 {
        self.target + self.back() * self.dist
    }

    /// The unit vectors forward, right and up.
    pub fn frame(&self) -> (V3, V3, V3) {
        let fwd = -self.back();
        let mut right = fwd.cross(V3::new(0.0, 0.0, 1.0)).unit();
        if right.len().is_nan() || right.len() < 0.5 {
            // Straight down or up: x is right, as OpenSCAD's top and bottom views have it.
            right = V3::new(1.0, 0.0, 0.0);
        }
        let up = right.cross(fwd);
        let (s, c) = self.roll.to_radians().sin_cos();
        (fwd, right * c + up * s, up * c - right * s)
    }

    /// A pixel's width at the target, mm, for a view `h_px` pixels high.
    pub fn pixel(&self, h_px: u32) -> f64 {
        self.dist * 2.0 * (self.fov.to_radians() / 2.0).tan() / h_px.max(1) as f64
    }

    /// The ray through the pixel at ndc (x, y) for a view of aspect w / h.
    pub fn ray(&self, x: f64, y: f64, aspect: f64) -> V3 {
        let (fwd, right, up) = self.frame();
        let t = (self.fov.to_radians() / 2.0).tan();
        (fwd + right * (x * t * aspect) + up * (y * t)).unit()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewU {
    right: [f32; 4],
    up: [f32; 4],
    fwd: [f32; 4],
    eye: [f32; 4],
    light: [f32; 4],
    base: [f32; 4],
    flags: [u32; 4],
    /// The model frame's origin in world coordinates (xyz), and 1 in w where the caster has
    /// the bricks' tapes to trace on the exact field (`attach`).
    origin: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LevelU {
    lo: [f32; 4],
    dims: [u32; 4],
    at: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LevelsU {
    count: [u32; 4],
    level: [LevelU; MAX_LEVELS],
}

fn f4(v: V3, w: f64) -> [f32; 4] {
    [v.x as f32, v.y as f32, v.z as f32, w as f32]
}

/// A device and queue with no window, for shots and checks.
pub fn headless() -> Result<(wgpu::Device, wgpu::Queue, String), String> {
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
            .request_device(&wgpu::DeviceDescriptor { label: Some("isc-view"), required_features: wgpu::Features::empty(), required_limits: adapter.limits(), ..Default::default() })
            .await
            .map_err(|e| format!("no GPU device: {e}"))?;
        Ok((device, queue, format!("{} ({:?})", info.name, info.backend)))
    })
}

pub struct Renderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    pick: wgpu::RenderPipeline,
    view: wgpu::Buffer,
    levels: wgpu::Buffer,
    map: wgpu::Buffer,
    atlas: wgpu::Buffer,
    /// The model's shapes, their tables, and each slot's tape (a store's; empty before).
    field: [wgpu::Buffer; 3],
    exact: bool,
    bind: wgpu::BindGroup,
    /// The model's frame: coordinates on the GPU are from here.
    pub origin: V3,
    /// The most bytes the brick atlas may take on the GPU: `Store::atlas_budget`, or less where the
    /// device allows less (an integrated GPU shares memory with everything else).
    budget: u64,
    /// The caster's stage switches (`View.flags`), when set; else ISC_CASTER_FLAGS.
    pub flags: Option<u32>,
}

impl Renderer {
    /// Draws into targets of `format`.
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, format: wgpu::TextureFormat) -> Renderer {
        // A GPU error is reported, not a panic: an upload the device cannot take should cost
        // the frame, not the window.
        device.on_uncaptured_error(std::sync::Arc::new(|e: wgpu::Error| eprintln!("GPU error: {e}")));
        let lim = device.limits();
        let budget = lim.max_storage_buffer_binding_size.min(lim.max_buffer_size).min(crate::store::Store::atlas_budget());
        let slot = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let storage = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("caster"),
            entries: &[slot(0, wgpu::BufferBindingType::Uniform), slot(1, wgpu::BufferBindingType::Uniform), slot(2, storage), slot(3, storage), slot(4, storage), slot(5, storage), slot(6, storage)],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("caster"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let code = format!("{}\n{}", crate::bake::field_wgsl(), include_str!("caster.wgsl"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("caster"), source: wgpu::ShaderSource::Wgsl(code.into()) });
        let make = |format: wgpu::TextureFormat, entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("caster"),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = make(format, "fs");
        let pick = make(wgpu::TextureFormat::Rgba32Float, "fs_hit");
        let uniform = |label: &str, size: usize| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let view = uniform("view", std::mem::size_of::<ViewU>());
        let levels = uniform("levels", std::mem::size_of::<LevelsU>());
        let empty = |label: &str| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: 16, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let (map, atlas) = (empty("brick map"), empty("brick atlas"));
        // Until a store's are attached: big enough for one record each (a shape is 128 bytes).
        let sized = |label: &str| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: 256, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
        let field = [sized("shapes"), sized("tables"), sized("tapes")];
        let bind = Self::bind(&device, &layout, [&view, &levels, &map, &atlas, &field[0], &field[1], &field[2]]);
        queue.write_buffer(&levels, 0, bytemuck::bytes_of(&LevelsU::zeroed()));
        Renderer { device, queue, layout, pipeline, pick, view, levels, map, atlas, field, exact: false, bind, origin: V3::ZERO, budget, flags: None }
    }

    fn bind(dev: &wgpu::Device, layout: &wgpu::BindGroupLayout, b: [&wgpu::Buffer; 7]) -> wgpu::BindGroup {
        let entries: Vec<wgpu::BindGroupEntry> = b.iter().enumerate().map(|(i, buf)| wgpu::BindGroupEntry { binding: i as u32, resource: buf.as_entire_binding() }).collect();
        dev.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("caster"), layout, entries: &entries })
    }

    fn rebind(&mut self) {
        self.bind = Self::bind(&self.device, &self.layout, [&self.view, &self.levels, &self.map, &self.atlas, &self.field[0], &self.field[1], &self.field[2]]);
    }

    /// Draws from a store's buffers (`store::Store`) from now on: its map, its atlas, and
    /// the model's shapes and each slot's tape (to trace the exact field on), in the
    /// frame of `origin`. Nothing is drawn until the first `apply`.
    pub fn attach(&mut self, map: &wgpu::Buffer, atlas: &wgpu::Buffer, field: [&wgpu::Buffer; 3], origin: V3) {
        self.origin = origin;
        self.map = map.clone();
        self.atlas = atlas.clone();
        self.field = field.map(|b| b.clone());
        self.exact = true;
        self.rebind();
        self.queue.write_buffer(&self.levels, 0, bytemuck::bytes_of(&LevelsU::zeroed()));
    }

    /// The model's shapes changed (a reload kept the store): draws with these.
    pub fn reshape(&mut self, shapes: &wgpu::Buffer, tables: &wgpu::Buffer) {
        self.field[0] = shapes.clone();
        self.field[1] = tables.clone();
        self.rebind();
    }

    /// Writes a store's publish: the maps that changed, then the levels (finest first).
    pub fn apply(&mut self, p: &crate::store::Publish) {
        for (offset, m) in &p.maps {
            self.queue.write_buffer(&self.map, *offset as u64 * 4, bytemuck::cast_slice(m));
        }
        let mut u = LevelsU::zeroed();
        let n = p.levels.len().min(MAX_LEVELS);
        u.count = [n as u32, 0, 0, 0];
        for (i, lv) in p.levels.iter().take(n).enumerate() {
            u.level[i] = LevelU { lo: f4(lv.lo - self.origin, lv.h), dims: [lv.nb[0], lv.nb[1], lv.nb[2], lv.offset], at: [0; 4] };
        }
        self.queue.write_buffer(&self.levels, 0, bytemuck::bytes_of(&u));
    }

    /// Draws these levels (finest first), in the frame of `origin`, as many as fit the
    /// budget: counted from the coarsest, which covers the whole model, so a view that
    /// does not fit loses its finest detail, never its coverage. Returns how many levels
    /// were left out.
    pub fn upload(&mut self, levels: &[&Level], origin: V3) -> usize {
        self.origin = origin;
        let mut words = 0usize;
        let mut keep = 0;
        for lv in levels.iter().rev() {
            let more = lv.atlas.len() + lv.map.len();
            if keep > 0 && ((words + more) * 4) as u64 > self.budget {
                break;
            }
            words += more;
            keep += 1;
        }
        let dropped = levels.len() - keep;
        let levels = &levels[dropped..];
        let mut maps: Vec<u32> = Vec::new();
        let mut atlas: Vec<u32> = Vec::new();
        let mut u = LevelsU::zeroed();
        let n = levels.len().min(MAX_LEVELS);
        u.count = [n as u32, 0, 0, 0];
        for (i, lv) in levels.iter().take(n).enumerate() {
            u.level[i] = LevelU {
                lo: f4(lv.lo - origin, lv.h),
                dims: [lv.nb[0] as u32, lv.nb[1] as u32, lv.nb[2] as u32, maps.len() as u32],
                at: [(atlas.len() / crate::cache::WORDS) as u32, 0, 0, 0],
            };
            maps.extend_from_slice(&lv.map);
            atlas.extend_from_slice(&lv.atlas);
        }
        let make = |label: &str, data: &[u32], old: &wgpu::Buffer| {
            let bytes = (data.len().max(4) * 4) as u64;
            if bytes <= old.size() {
                return None;
            }
            // What is needed and a quarter more, so a slightly larger view does not take a
            // new buffer, within the budget.
            let size = (bytes + bytes / 4).min(self.budget.max(bytes)).next_multiple_of(16);
            Some(self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }))
        };
        let (m, a) = (make("brick map", &maps, &self.map), make("brick atlas", &atlas, &self.atlas));
        if m.is_some() || a.is_some() {
            if let Some(m) = m {
                self.map = m;
            }
            if let Some(a) = a {
                self.atlas = a;
            }
            self.rebind();
        }
        if !maps.is_empty() {
            self.queue.write_buffer(&self.map, 0, bytemuck::cast_slice(&maps));
        }
        if !atlas.is_empty() {
            self.queue.write_buffer(&self.atlas, 0, bytemuck::cast_slice(&atlas));
        }
        self.queue.write_buffer(&self.levels, 0, bytemuck::bytes_of(&u));
        dropped
    }

    /// Sets the camera for a view of w x h pixels.
    pub fn set_view(&self, cam: &Camera, w: u32, h: u32) {
        let (fwd, right, up) = cam.frame();
        let t = (cam.fov.to_radians() / 2.0).tan();
        let aspect = w.max(1) as f64 / h.max(1) as f64;
        let light = (cam.back() + right * -0.6 + up * 0.9).unit();
        let v = ViewU {
            right: f4(right * (t * aspect), 0.0),
            up: f4(up * t, 0.0),
            fwd: f4(fwd, 0.0),
            eye: f4(cam.eye() - self.origin, 0.0),
            // w: a pixel's width over distance.
            light: f4(light, 2.0 * t / h.max(1) as f64),
            base: [0.56, 0.64, 0.74, 1.0],
            flags: [self.flags.unwrap_or_else(|| std::env::var("ISC_CASTER_FLAGS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)), 0, 0, 0],
            origin: f4(self.origin, if self.exact { 1.0 } else { 0.0 }),
        };
        self.queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&v));
    }

    /// One pass of `pipeline` into `target`, cleared first: to black for pictures, and for
    /// hits (Rgba32Float) to t = -1, nothing met, so a pass that draws nothing reads as no hit.
    fn pass(&self, enc: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, pipeline: &wgpu::RenderPipeline) {
        let clear = if std::ptr::eq(pipeline, &self.pick) { wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: -1.0 } } else { wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 } };
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("caster"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Draws a frame into `target`.
    pub fn draw(&self, target: &wgpu::TextureView) {
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        self.pass(&mut enc, target, &self.pipeline);
        self.queue.submit([enc.finish()]);
    }

    fn offscreen(&self, w: u32, h: u32, format: wgpu::TextureFormat, texel: u32, pipeline: &wgpu::RenderPipeline) -> Result<Vec<u8>, String> {
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let tv = tex.create_view(&Default::default());
        let row = (w * texel).div_ceil(256) * 256;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("readback"), size: (row * h) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("offscreen") });
        self.pass(&mut enc, &tv, pipeline);
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit([enc.finish()]);
        let slice = buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(60)) }).map_err(|e| format!("GPU did not finish: {e}"))?;
        let data = slice.get_mapped_range().map_err(|e| format!("readback: {e:?}"))?;
        let mut out = Vec::with_capacity((w * h * texel) as usize);
        for y in 0..h {
            let o = (y * row) as usize;
            out.extend_from_slice(&data[o..o + (w * texel) as usize]);
        }
        Ok(out)
    }

    /// Milliseconds a frame takes on the GPU: n frames of w x h drawn into one target, each
    /// waited for, after one to warm up. For measuring; the caster's stages can be switched
    /// off one at a time with ISC_CASTER_FLAGS (caster.wgsl, `View.flags`).
    pub fn bench(&self, w: u32, h: u32, n: u32) -> Result<f64, String> {
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bench"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let tv = tex.create_view(&Default::default());
        let wait = || self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(60)) }).map(|_| ()).map_err(|e| format!("GPU did not finish: {e}"));
        let mut t = std::time::Instant::now();
        for i in 0..=n {
            if i == 1 {
                t = std::time::Instant::now();
            }
            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bench") });
            self.pass(&mut enc, &tv, &self.pipeline);
            self.queue.submit([enc.finish()]);
            wait()?;
        }
        Ok(t.elapsed().as_secs_f64() * 1e3 / n.max(1) as f64)
    }

    /// A frame offscreen, as RGB rows from the top. The renderer must have been made for
    /// `Rgba8Unorm`.
    pub fn shot(&self, w: u32, h: u32) -> Result<Vec<u8>, String> {
        let rgba = self.offscreen(w, h, wgpu::TextureFormat::Rgba8Unorm, 4, &self.pipeline)?;
        Ok(rgba.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect())
    }

    /// What each pixel's ray meets, as (point in the model's frame, t), t = -1 for nothing.
    /// The surface point the ray through pixel (x, y) (from the top left) of a w x h view
    /// meets in the cache, or None where it meets nothing: one pixel drawn and read back.
    pub fn hit_at(&self, cam: &Camera, w: u32, h: u32, x: f64, y: f64) -> Result<Option<V3>, String> {
        let aspect = w.max(1) as f64 / h.max(1) as f64;
        let d = cam.ray(2.0 * x / w.max(1) as f64 - 1.0, 1.0 - 2.0 * y / h.max(1) as f64, aspect);
        let (_, right, up) = cam.frame();
        // A view one pixel wide looking straight along that ray.
        let v = ViewU {
            right: f4(right * 1e-7, 0.0),
            up: f4(up * 1e-7, 0.0),
            fwd: f4(d, 0.0),
            eye: f4(cam.eye() - self.origin, 0.0),
            light: [0.0, 0.0, 1.0, (2.0 * (cam.fov.to_radians() / 2.0).tan() / h.max(1) as f64) as f32],
            base: [0.0; 4],
            flags: [0; 4],
            origin: f4(self.origin, if self.exact { 1.0 } else { 0.0 }),
        };
        self.queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&v));
        let raw = self.offscreen(1, 1, wgpu::TextureFormat::Rgba32Float, 16, &self.pick);
        self.set_view(cam, w, h);
        let px = bytemuck::pod_read_unaligned::<[f32; 4]>(&raw?[..16]);
        Ok((px[3] >= 0.0).then(|| V3::new(px[0] as f64, px[1] as f64, px[2] as f64) + self.origin))
    }

    pub fn hits(&self, w: u32, h: u32) -> Result<Vec<[f32; 4]>, String> {
        let raw = self.offscreen(w, h, wgpu::TextureFormat::Rgba32Float, 16, &self.pick)?;
        Ok(bytemuck::pod_collect_to_vec::<u8, [f32; 4]>(&raw))
    }
}
