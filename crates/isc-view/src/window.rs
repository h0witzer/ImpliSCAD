//! The window: an orbiting camera over the cached field, levels baked again in the
//! background as the view moves, and the model read again when its file changes.
//!
//! Left drag orbits, right or middle drag pans, the wheel zooms toward the target. F fits
//! the model, R reads the file again, Escape closes.

use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use isc_field::geom::V3;
use isc_field::Solid;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

use crate::cache::{Cache, Level};
use crate::gpu::{Camera, Renderer};
use crate::source::Model;

/// Reads the model: the caller's loader (a .csg or .scad file to a field tree).
pub type Loader = Arc<dyn Fn() -> Result<(Solid, Vec<String>), String> + Send + Sync>;

/// What the window asks the baker for.
enum Ask {
    View { cam: Camera, h_px: u32 },
    Reload,
}

/// What the baker sends back.
enum Back {
    /// The levels for the view asked (finest first), and a line for the title.
    Levels(Vec<Arc<Level>>, String),
    /// A new model: its box, for fitting the view.
    Model(isc_field::Aabb),
    Error(String),
}

/// The baker: owns the cache, takes the latest ask, bakes coarse to fine and sends each
/// stage, so the view fills in rather than waiting for the finest level.
fn baker(load: Loader, gpu: bool, asks: Receiver<Ask>, back: Sender<Back>, wake: EventLoopProxy<()>) {
    let send = |b: Back| {
        let _ = back.send(b);
        let _ = wake.send_event(());
    };
    let mut cache: Option<Cache<Model>> = None;
    let mut view: Option<(Camera, u32)> = None;
    loop {
        // Block for the first ask, then take every one already waiting.
        let Ok(first) = asks.recv() else { return };
        let mut reload = cache.is_none();
        for a in std::iter::once(first).chain(asks.try_iter()) {
            match a {
                Ask::View { cam, h_px } => view = Some((cam, h_px)),
                Ask::Reload => reload = true,
            }
        }
        if reload {
            match load() {
                Ok((solid, notes)) => {
                    for n in notes {
                        eprintln!("note: {n}");
                    }
                    let c = Cache::new(Model::new(solid, gpu));
                    send(Back::Model(c.bounds()));
                    cache = Some(c);
                }
                Err(e) => {
                    send(Back::Error(e));
                    if cache.is_none() {
                        continue;
                    }
                }
            }
        }
        let (Some(c), Some((cam, h_px))) = (&cache, view) else { continue };
        let b = c.bounds();
        if b.is_empty() {
            send(Back::Levels(Vec::new(), "empty model".into()));
            continue;
        }
        let floor = (b.size().len() * 1e-6).log2().floor() as i32;
        let plan = crate::cache::levels_for(b, cam.target, cam.pixel(h_px), floor);
        let t0 = Instant::now();
        let mut done: Vec<Arc<Level>> = Vec::new();
        let mut bricks = 0;
        // Coarsest first; stop early when a newer view is waiting.
        for &(e, lo, nb) in plan.iter().rev() {
            let (lv, rep) = c.level(e, lo, nb);
            bricks += lv.bricks_with_values();
            done.insert(0, Arc::new(lv));
            let title = format!("{} levels, {} bricks, {:.2} s{}", done.len(), bricks, t0.elapsed().as_secs_f64(), if done.len() < plan.len() { " (baking)" } else { "" });
            let _ = rep;
            send(Back::Levels(done.clone(), title));
        }
    }
}

struct Gfx {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    r: Renderer,
}

struct App {
    name: String,
    gfx: Option<Gfx>,
    cam: Option<Camera>,
    asks: Sender<Ask>,
    back: Receiver<Back>,
    /// The mouse: buttons held, and where it was.
    held: Option<MouseButton>,
    at: Option<(f64, f64)>,
    /// The file, watched for changes.
    file: std::path::PathBuf,
    stamp: Option<SystemTime>,
    next_look: Instant,
    status: String,
}

impl App {
    fn ask(&self) {
        if let (Some(cam), Some(g)) = (self.cam, &self.gfx) {
            let _ = self.asks.send(Ask::View { cam, h_px: g.config.height });
        }
    }

    fn redraw(&mut self) {
        let Some(g) = &self.gfx else { return };
        let Some(cam) = self.cam else { return };
        let frame = match g.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                g.surface.configure(&g.r.device, &g.config);
                g.window.request_redraw();
                return;
            }
            _ => return,
        };
        let view = frame.texture.create_view(&Default::default());
        g.r.set_view(&cam, g.config.width, g.config.height);
        g.r.draw(&view);
        g.r.queue.present(frame);
    }

    fn title(&self) {
        if let Some(g) = &self.gfx {
            g.window.set_title(&format!("{} - ImpliSCAD - {}", self.name, self.status));
        }
    }
}

impl ApplicationHandler<()> for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        let attrs = Window::default_attributes().with_title(format!("{} - ImpliSCAD", self.name)).with_inner_size(winit::dpi::LogicalSize::new(1280.0, 860.0));
        let window = match el.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                eprintln!("no window: {e}");
                el.exit();
                return;
            }
        };
        let made = (|| -> Result<Gfx, String> {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let surface = instance.create_surface(window.clone()).map_err(|e| format!("no surface for the window: {e}"))?;
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, force_fallback_adapter: false, compatible_surface: Some(&surface), ..Default::default() }))
                .map_err(|e| format!("no GPU adapter: {e}"))?;
            let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("isc-view"), required_features: wgpu::Features::empty(), required_limits: adapter.limits(), ..Default::default() }))
                .map_err(|e| format!("no GPU device: {e}"))?;
            let size = window.inner_size();
            let mut config = surface.get_default_config(&adapter, size.width.max(1), size.height.max(1)).ok_or("the window's surface does not suit this GPU")?;
            let caps = surface.get_capabilities(&adapter);
            if let Some(f) = caps.formats.iter().find(|f| !f.is_srgb()) {
                config.format = *f;
            }
            config.present_mode = wgpu::PresentMode::AutoVsync;
            surface.configure(&device, &config);
            let r = Renderer::new(device, queue, config.format);
            Ok(Gfx { window: window.clone(), surface, config, r })
        })();
        match made {
            Ok(g) => {
                self.gfx = Some(g);
                let _ = self.asks.send(Ask::Reload);
            }
            Err(e) => {
                eprintln!("{e}");
                el.exit();
            }
        }
    }

    fn user_event(&mut self, _el: &ActiveEventLoop, _: ()) {
        let mut dirty = false;
        while let Ok(b) = self.back.try_recv() {
            match b {
                Back::Model(bb) => {
                    if self.cam.is_none() && !bb.is_empty() {
                        self.cam = Some(Camera::fit(bb));
                    }
                    self.status = "baking".into();
                    self.ask();
                }
                Back::Levels(levels, status) => {
                    if let Some(g) = &mut self.gfx {
                        let refs: Vec<&Level> = levels.iter().map(|l| l.as_ref()).collect();
                        let origin = levels.last().map_or(V3::ZERO, |l| l.lo);
                        g.r.upload(&refs, origin);
                    }
                    self.status = status;
                    dirty = true;
                }
                Back::Error(e) => {
                    eprintln!("{e}");
                    self.status = format!("error: {}", e.lines().next().unwrap_or(""));
                }
            }
        }
        self.title();
        if dirty {
            if let Some(g) = &self.gfx {
                g.window.request_redraw();
            }
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        // Watch the file twice a second.
        if Instant::now() >= self.next_look {
            self.next_look = Instant::now() + Duration::from_millis(500);
            let stamp = std::fs::metadata(&self.file).and_then(|m| m.modified()).ok();
            if stamp != self.stamp {
                if self.stamp.is_some() {
                    let _ = self.asks.send(Ask::Reload);
                }
                self.stamp = stamp;
            }
        }
        el.set_control_flow(ControlFlow::WaitUntil(self.next_look));
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, ev: WindowEvent) {
        match ev {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(s) => {
                if let Some(g) = &mut self.gfx {
                    if s.width > 0 && s.height > 0 {
                        g.config.width = s.width;
                        g.config.height = s.height;
                        g.surface.configure(&g.r.device, &g.config);
                        g.window.request_redraw();
                    }
                }
                self.ask();
            }
            WindowEvent::RedrawRequested => self.redraw(),
            WindowEvent::MouseInput { state, button, .. } => {
                self.held = (state == ElementState::Pressed).then_some(button);
            }
            WindowEvent::CursorMoved { position, .. } => {
                let p = (position.x, position.y);
                if let (Some(button), Some(last), Some(cam), Some(g)) = (self.held, self.at, self.cam.as_mut(), &self.gfx) {
                    let (dx, dy) = (p.0 - last.0, p.1 - last.1);
                    match button {
                        MouseButton::Left => {
                            cam.az -= dx * 0.3;
                            cam.el = (cam.el + dy * 0.3).clamp(-89.0, 89.0);
                        }
                        _ => {
                            let (_, right, up) = cam.frame();
                            let px = cam.pixel(g.config.height);
                            cam.target = cam.target - right * (dx * px) + up * (dy * px);
                        }
                    }
                    g.window.request_redraw();
                    self.ask();
                }
                self.at = Some(p);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let steps = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64,
                    MouseScrollDelta::PixelDelta(p) => p.y / 60.0,
                };
                if let (Some(cam), Some(g)) = (self.cam.as_mut(), &self.gfx) {
                    cam.dist *= 0.85f64.powf(steps);
                    g.window.request_redraw();
                }
                self.ask();
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => match event.logical_key {
                Key::Named(NamedKey::Escape) => el.exit(),
                Key::Character(c) if c.eq_ignore_ascii_case("r") => {
                    let _ = self.asks.send(Ask::Reload);
                }
                Key::Character(c) if c.eq_ignore_ascii_case("f") => {
                    self.cam = None;
                    let _ = self.asks.send(Ask::Reload);
                }
                _ => {}
            },
            _ => {}
        }
    }
}

/// Opens the window on the model `load` reads from `file`; blocks until it is closed.
pub fn run(file: std::path::PathBuf, load: Loader, gpu: bool) -> Result<(), String> {
    let el = EventLoop::<()>::with_user_event().build().map_err(|e| format!("no event loop: {e}"))?;
    let (ask_tx, ask_rx) = channel();
    let (back_tx, back_rx) = channel();
    let wake = el.create_proxy();
    std::thread::spawn(move || baker(load, gpu, ask_rx, back_tx, wake));
    let name = file.file_name().map_or_else(|| "model".into(), |n| n.to_string_lossy().into_owned());
    let stamp = std::fs::metadata(&file).and_then(|m| m.modified()).ok();
    let mut app = App { name, gfx: None, cam: None, asks: ask_tx, back: back_rx, held: None, at: None, file, stamp, next_look: Instant::now(), status: "reading".into() };
    el.run_app(&mut app).map_err(|e| format!("the window failed: {e}"))
}
