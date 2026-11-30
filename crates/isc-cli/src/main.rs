//! `impliscad`: OpenSCAD models read as exact fields.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use isc_field::{Model, Options, V3};

const USAGE: &str = "\
impliscad: OpenSCAD models as exact fields

usage: impliscad <command> <model.csg|model.scad> [options]

commands:
  view                     a window on the model, drawn from its cached field; reloads on save
         [--shot <out.png>] one frame offscreen instead  [--size <w>x<h>] [--az <deg>] [--el <deg>] [--zoom <k>] [--target <x,y,z>]
         [--check]          with --shot: every ray against the exact field
         [--bench <n>]      with --shot: the GPU's time a frame over n frames (ISC_CASTER_FLAGS switches stages off)
         [--drive <n>]      headless: n zooms toward the model (each by --factor, 0.5), baked a step at a
                            time with frames between, as the window does; times to full detail and between frames;
                            with --turn <deg>, n turns about the center instead (at --zoom)
         [--cpu]            read the cache's bricks from their tapes on the CPU, not the GPU
         [--kernel]         read them point by point through the generated GPU kernel instead
                            (the path before M2, to compare against)
  info                     the tree: nodes, exactness, bounds, notes
  mesh   -o <out.stl>      a closed mesh read off the field  [--cell <mm>]
  render -o <out.png>      a picture ray-cast from the field  [--size <w>x<h>] [--az <deg>] [--el <deg>]
  field  -o <out.csg>      the lowered tree as a field file (OpenSCAD opens it too)
  wgsl  [-o <out.wgsl>]    the model's generated GPU kernel
  gpu-check                the GPU kernel against the CPU reference  [--points <n>]
  tape                     the model's tape: instructions, shapes, build time, and its values
                           against the tree's  [--points <n>]
  eval   <x> <y> <z>       the field at one point

options:
  --fn-polygon-max <n>     the largest explicit $fn read as a polygon (default 8; 0 reads every circle exactly)

A .scad file is evaluated by ImpliSCAD's own OpenSCAD language; ISC_EVAL=openscad runs it
through OpenSCAD instead (`openscad`, or the OPENSCAD environment variable) and reads the
.csg tree OpenSCAD writes.";

/// Flags that take no value.
const SWITCHES: &[&str] = &["check", "kernel", "cpu"];

struct Args {
    cmd: String,
    input: PathBuf,
    out: Option<PathBuf>,
    flags: Vec<(String, String)>,
    rest: Vec<String>,
}

fn parse_args() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let cmd = it.next().ok_or(USAGE)?;
    if cmd == "-h" || cmd == "--help" || cmd == "help" {
        return Err(USAGE.into());
    }
    let mut input = None;
    let mut out = None;
    let mut flags = Vec::new();
    let mut rest = Vec::new();
    while let Some(a) = it.next() {
        if a == "-o" {
            out = Some(PathBuf::from(it.next().ok_or("-o needs a path")?));
        } else if let Some(name) = a.strip_prefix("--").filter(|n| SWITCHES.contains(n)) {
            flags.push((name.to_string(), "true".to_string()));
        } else if let Some(name) = a.strip_prefix("--") {
            let v = it.next().ok_or(format!("--{name} needs a value"))?;
            flags.push((name.to_string(), v));
        } else if input.is_none() {
            input = Some(PathBuf::from(a));
        } else {
            rest.push(a);
        }
    }
    let input = input.ok_or(format!("{cmd}: which model?\n\n{USAGE}"))?;
    Ok(Args { cmd, input, out, flags, rest })
}

impl Args {
    fn flag<T: std::str::FromStr>(&self, name: &str) -> Result<Option<T>, String> {
        match self.flags.iter().rev().find(|f| f.0 == name) {
            None => Ok(None),
            Some((_, v)) => v.parse().map(Some).map_err(|_| format!("--{name} {v} is not valid")),
        }
    }

    fn out(&self) -> Result<&Path, String> {
        self.out.as_deref().ok_or(format!("{} needs -o <path>", self.cmd))
    }
}

/// The model's evaluated tree: a .csg file read directly; a .scad file evaluated by
/// ImpliSCAD's own OpenSCAD language (isc-scad), its echoes and warnings on stderr, or by
/// OpenSCAD itself where ISC_EVAL=openscad (`openscad`, or the OPENSCAD environment
/// variable).
fn model_calls(path: &Path) -> Result<Vec<isc_csg::Call>, String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext != "scad" {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        return isc_csg::parse(&text).map_err(|e| format!("{}: {e}", path.display()));
    }
    if std::env::var("ISC_EVAL").is_ok_and(|v| v == "openscad") {
        let exe = std::env::var("OPENSCAD").unwrap_or_else(|_| "openscad".into());
        let tmp = std::env::temp_dir().join(format!("impliscad-{}.csg", std::process::id()));
        let run = std::process::Command::new(&exe).arg("-o").arg(&tmp).arg(path).output().map_err(|e| format!("running {exe} to evaluate {}: {e}", path.display()))?;
        if !run.status.success() {
            return Err(format!("{exe} failed on {}:\n{}", path.display(), String::from_utf8_lossy(&run.stderr)));
        }
        let text = std::fs::read_to_string(&tmp).map_err(|e| format!("{}: {e}", tmp.display()));
        let _ = std::fs::remove_file(&tmp);
        return isc_csg::parse(&text?).map_err(|e| format!("{}: {e}", path.display()));
    }
    let src = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let out = isc_scad::evaluate(&src, path, &isc_scad::Loader::from_env(), &isc_scad::natives::OpenScad::default()).map_err(|e| format!("{}: {e}", path.display()))?;
    for line in out.echoes.iter().chain(&out.warnings).chain(&out.errors) {
        eprintln!("{line}");
    }
    Ok(out.nodes)
}

fn load(a: &Args) -> Result<Model, String> {
    let opts = Options { fn_polygon_max: a.flag("fn-polygon-max")?.unwrap_or(Options::default().fn_polygon_max) };
    let calls = model_calls(&a.input)?;
    isc_field::lower(&calls, &opts).map_err(|e| format!("{}: {e}", a.input.display()))
}

fn run() -> Result<(), String> {
    let a = parse_args()?;
    if a.cmd == "view" {
        return view(&a);
    }
    let m = load(&a)?;
    for n in &m.notes {
        eprintln!("note: {n}");
    }
    let s = &m.solid;
    match a.cmd.as_str() {
        "info" => {
            let b = s.bounds();
            println!("nodes:   {}", s.nodes());
            println!("field:   {}", if s.exact() { "exact signed distance" } else { "a bound on the distance (sign and surface exact)" });
            if b.is_empty() {
                println!("bounds:  empty");
            } else {
                println!("bounds:  [{:.6}, {:.6}, {:.6}] to [{:.6}, {:.6}, {:.6}]", b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z);
            }
        }
        "mesh" => {
            let b = s.bounds();
            let cell = a.flag("cell")?.unwrap_or_else(|| (b.size().len() / 256.0).max(1e-6));
            let (mesh, r) = isc_mesh::mesh(s, cell)?;
            let path = a.out()?;
            let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
            mesh.write_stl(&mut f, "ImpliSCAD: dual contouring of the exact field").map_err(|e| e.to_string())?;
            println!("cell {cell} mm: {} cells near the surface, {} crossed, {} triangles, {} open edges, volume {:.6} mm^3, {:.2} s", r.cells, r.crossed, r.triangles, mesh.open_edges(), mesh.volume(), r.seconds);
        }
        "render" => {
            let mut v = isc_render::View::default();
            if let Some(size) = a.flag::<String>("size")? {
                let (w, h) = size.split_once('x').ok_or("--size is <w>x<h>")?;
                v.width = w.parse().map_err(|_| "--size width")?;
                v.height = h.parse().map_err(|_| "--size height")?;
            }
            v.azimuth = a.flag("az")?.unwrap_or(v.azimuth);
            v.elevation = a.flag("el")?.unwrap_or(v.elevation);
            let t = std::time::Instant::now();
            let img = isc_render::render(s, &v);
            let path = a.out()?;
            std::fs::write(path, img.png()).map_err(|e| format!("{}: {e}", path.display()))?;
            println!("{} x {}: {} field steps, {:.2} s", img.width, img.height, img.steps, t.elapsed().as_secs_f64());
        }
        "field" => {
            let path = a.out()?;
            std::fs::write(path, isc_field::write::field_file(s, &a.input.display().to_string())?).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        "wgsl" => {
            let code = isc_wgsl::generate(s);
            match &a.out {
                Some(p) => std::fs::write(p, code).map_err(|e| format!("{}: {e}", p.display()))?,
                None => print!("{code}"),
            }
        }
        "gpu-check" => {
            let k = isc_gpu::Kernel::new(s)?;
            let n = a.flag("points")?.unwrap_or(1_000_000);
            let c = isc_gpu::check(s, &k, n)?;
            println!("{}: {} points, max |gpu - cpu| {:.3e} mm (model scale {:.3} mm), {} sign errors; gpu {:.3} s, cpu {:.3} s", k.adapter, c.points, c.max_error, c.scale, c.sign_errors, c.gpu_seconds, c.cpu_seconds);
            if c.sign_errors > 0 {
                return Err("the kernel disagrees with the reference in sign".into());
            }
        }
        "tape" => {
            let t0 = std::time::Instant::now();
            let tape = isc_tape::Tape::new(s);
            let build = t0.elapsed().as_secs_f64();
            let mut ops = [0usize; 7];
            for op in &tape.ops {
                ops[match op {
                    isc_tape::Op::Const(_) => 0,
                    // A model's tape has no half-spaces; a region's may (`Tape::hull_aspects`).
                    isc_tape::Op::Shape(_) | isc_tape::Op::Half(..) => 1,
                    isc_tape::Op::Min(..) => 2,
                    isc_tape::Op::Max(..) => 3,
                    isc_tape::Op::Neg(_) => 4,
                    isc_tape::Op::Extrude(..) => 5,
                    isc_tape::Op::Sector(..) => 6,
                }] += 1;
            }
            println!(
                "{} instructions ({} shapes, {} min, {} max, {} neg, {} extrude, {} sector, {} constants), built in {:.2} ms",
                tape.ops.len(),
                ops[1],
                ops[2],
                ops[3],
                ops[4],
                ops[5],
                ops[6],
                ops[0],
                build * 1e3
            );
            let n: usize = a.flag("points")?.unwrap_or(20_000);
            let pts = isc_gpu::sample_points(s, n);
            let t = std::time::Instant::now();
            let tree: Vec<f64> = pts.iter().map(|&p| s.sd(p)).collect();
            let t_tree = t.elapsed().as_secs_f64();
            let mut regs = Vec::with_capacity(tape.ops.len());
            let t = std::time::Instant::now();
            let flat: Vec<f64> = pts.iter().map(|&p| tape.eval_with(p, &mut regs)).collect();
            let t_tape = t.elapsed().as_secs_f64();
            let worst = tree.iter().zip(&flat).filter(|(a, b)| a.is_finite() || b.is_finite()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            let signs = tree.iter().zip(&flat).filter(|(a, b)| (**a < 0.0) != (**b < 0.0)).count();
            println!(
                "{n} points: tape {:.2} us a point, tree {:.2} us (one thread; the whole tape against the tree's box-tree skips); largest difference {worst:.3e} mm, {signs} signs differ",
                t_tape / n as f64 * 1e6,
                t_tree / n as f64 * 1e6
            );
        }
        "bench" => {
            let n: usize = a.flag("points")?.unwrap_or(200_000);
            let pts = isc_gpu::sample_points(s, n);
            let t = std::time::Instant::now();
            let mut inside = 0usize;
            for &p in &pts {
                inside += (s.sd(p) < 0.0) as usize;
            }
            let dt = t.elapsed().as_secs_f64();
            println!("{n} points through the box ({inside} inside): {:.3} us a point on one thread", dt / n as f64 * 1e6);
        }
        "eval" => {
            let x: Vec<f64> = a.rest.iter().map(|v| v.parse().map_err(|_| format!("{v} is not a number"))).collect::<Result<_, _>>()?;
            if x.len() != 3 {
                return Err("eval takes x y z".into());
            }
            println!("{}", s.sd(V3::new(x[0], x[1], x[2])));
        }
        other => return Err(format!("unknown command {other:?}\n\n{USAGE}")),
    }
    Ok(())
}

fn view(a: &Args) -> Result<(), String> {
    let read = if a.flags.iter().any(|f| f.0 == "kernel") {
        isc_view::source::Read::Kernel
    } else if a.flags.iter().any(|f| f.0 == "cpu") {
        isc_view::source::Read::Cpu
    } else {
        isc_view::source::Read::Gpu
    };
    let Some(shot) = a.flag::<String>("shot")?.or_else(|| a.flags.iter().any(|f| f.0 == "drive").then(String::new)) else {
        let opts = Options { fn_polygon_max: a.flag("fn-polygon-max")?.unwrap_or(Options::default().fn_polygon_max) };
        let input = a.input.clone();
        let loader: isc_view::window::Loader = std::sync::Arc::new(move || {
            let calls = model_calls(&input)?;
            let m = isc_field::lower(&calls, &opts).map_err(|e| format!("{}: {e}", input.display()))?;
            Ok((m.solid, m.notes))
        });
        return isc_view::window::run(a.input.clone(), loader, read);
    };
    let m = load(a)?;
    for n in &m.notes {
        eprintln!("note: {n}");
    }
    let (w, h) = match a.flag::<String>("size")? {
        Some(s) => {
            let (w, h) = s.split_once('x').ok_or("--size is <w>x<h>")?;
            (w.parse().map_err(|_| "--size width")?, h.parse().map_err(|_| "--size height")?)
        }
        None => (1200, 800),
    };
    let mut cam = isc_view::gpu::Camera::fit(m.solid.bounds());
    cam.az = a.flag("az")?.unwrap_or(cam.az);
    cam.el = a.flag("el")?.unwrap_or(cam.el);
    cam.dist /= a.flag::<f64>("zoom")?.unwrap_or(1.0);
    if let Some(t) = a.flag::<String>("target")? {
        let v: Vec<f64> = t.split(',').map(|x| x.trim().parse().map_err(|_| format!("--target {t}: x,y,z"))).collect::<Result<_, _>>()?;
        if v.len() != 3 {
            return Err("--target is x,y,z".into());
        }
        cam.target = V3::new(v[0], v[1], v[2]);
    }
    let check = a.flags.iter().any(|f| f.0 == "check");
    let solid = m.solid.clone();
    if let Some(n) = a.flag::<u32>("drive")? {
        let turn = a.flag::<f64>("turn")?.map(|deg| (deg, a.flag::<f64>("zoom").ok().flatten().unwrap_or(1.0)));
        for line in isc_view::drive(m.solid, (w, h), n, a.flag::<f64>("factor")?.unwrap_or(0.5), turn)? {
            println!("{line}");
        }
        return Ok(());
    }
    let isc_view::Shot { cache, renderer: r, cam, rgb, line } = isc_view::shot(m.solid, Some(cam), (w, h), read)?;
    println!("{line}");
    let img = isc_render::Image { width: w, height: h, rgb, steps: 0 };
    std::fs::write(&shot, img.png()).map_err(|e| format!("{shot}: {e}"))?;
    if let Some(n) = a.flag::<u32>("bench")? {
        // Five batches, the GPU's clocks warmed by the first: the least and the median (an
        // integrated GPU's clocks wander from run to run by more than many changes save).
        let mut runs: Vec<f64> = (0..6).map(|_| r.bench(w, h, n)).collect::<Result<_, _>>()?;
        runs.remove(0);
        runs.sort_by(f64::total_cmp);
        println!("bench: {:.1} ms a frame at least, {:.1} ms median, over 5 batches of {n} frames (ISC_CASTER_FLAGS={})", runs[0], runs[2], std::env::var("ISC_CASTER_FLAGS").unwrap_or_else(|_| "0".into()));
    }
    if let Some(list) = a.flag::<String>("bench-flags")? {
        // Each set of stage switches in turn, five rounds after one to warm up: the least a
        // frame took for each, so all meet the GPU's clocks alike.
        let sets: Vec<u32> = list.split(',').map(|x| x.trim().parse().map_err(|_| format!("--bench-flags {list}"))).collect::<Result<_, _>>()?;
        let mut r = r;
        let mut best = vec![f64::INFINITY; sets.len()];
        for round in 0..6 {
            for (i, &f) in sets.iter().enumerate() {
                r.flags = Some(f);
                r.set_view(&cam, w, h);
                let ms = r.bench(w, h, 10)?;
                if round > 0 {
                    best[i] = best[i].min(ms);
                }
            }
        }
        let parts: Vec<String> = sets.iter().zip(&best).map(|(f, b)| format!("[{f}] {b:.1}")).collect();
        println!("bench-flags (ms a frame, least of 5 rounds of 10): {}", parts.join(" "));
        return Ok(());
    }
    if check {
        let b = cache.bounds();
        let floor = (b.size().len() * 1e-6).log2().floor() as i32;
        let finest = isc_view::cache::levels_for(b, cam.target, cam.pixel(h), floor).first().map_or(0.0, |l| 2f64.powi(l.0));
        let t = std::time::Instant::now();
        let c = isc_view::check(&cache, &r, &cam, (w, h), &solid, finest)?;
        println!(
            "check: {} rays, {} hit; along the ray, cached against exact: worst {:.4} mm, p99 {:.4} mm (finest cell {} mm); {} rays passed material, {} stopped on nothing; the deepest any ray passed into material {:.4} mm ({:.2} cells), the farthest a cached hit lies in air {:.4} mm ({:.2} cells) ({:.1} s)",
            c.rays, c.hits, c.worst, c.p99, c.cell, c.through, c.phantom, c.deepest, c.deepest / c.cell.max(1e-300), c.airborne, c.airborne / c.cell.max(1e-300), t.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
