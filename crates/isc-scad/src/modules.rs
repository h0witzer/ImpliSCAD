//! OpenSCAD's builtin geometry modules: how each turns its arguments into a node, and how
//! that node prints in a `.csg` dump (its toString), made here as the `isc_csg::Call` that
//! reading the dump back would give, with numbers at full precision.
//!
//! Translated from OpenSCAD's src/core/primitives.cc, primitives.h, TransformNode.cc,
//! CsgOpNode.cc, ColorNode.cc, ColorUtil.cc, RenderNode.cc, CgalAdvNode.cc, OffsetNode.cc,
//! LinearExtrudeNode.cc, RotateExtrudeNode.cc, ProjectionNode.cc, ImportNode.cc,
//! SurfaceNode.cc, TextNode.cc, FreetypeRenderer.cc (Params), RoofNode.cc, GroupModule.cc,
//! CurveDiscretizer.cc (the constructors and printing), Parameters.cc (valid,
//! validate_number, validate_integral, lookupRadius), Value.cc (getDouble, getVec2,
//! getVec3 and the rest), module.cc (noChildren), BuiltinContext.cc (experimental modules),
//! src/io/fileutils.cc (lookup_file, fs_uncomplete, fs_timestamp) and
//! src/utils/degree_trig.cc (sin_degrees, cos_degrees, angle_axis_degrees).
//!
//! Portions translated from OpenSCAD (www.openscad.org),
//! Copyright (C) 2009-2011 Clifford Wolf <clifford@clifford.at> and
//!                         Marius Kintel <marius@kintel.net>.
//! Those portions are free software; you can redistribute them and/or modify them under the
//! terms of the GNU General Public License as published by the Free Software Foundation;
//! either version 2 of the License, or (at your option) any later version. ImpliSCAD as a
//! whole is distributed under the GNU Affero General Public License, version 3.

mod colors;
mod script;

use crate::params::{Args, Params};
use crate::value::Value;
use isc_csg::{Arg as CArg, Call, Value as CV};
use std::path::{Component, Path, PathBuf};

/// OpenSCAD::rangeCheck: off unless `--check-parameter-ranges` is given, as on the command
/// line by default. The warnings it guards are kept, behind it.
const RANGE_CHECK: bool = false;

/// What the modules need from outside their arguments.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// The file the call is written in: `import` and `surface` resolve relative file names
    /// against its directory, and one of import's warnings names it. None: a file in the
    /// current directory.
    pub file: Option<PathBuf>,
    /// The directory printed file names are made relative to (OpenSCAD's current
    /// directory; also taken for the document root in messages). None: the current
    /// directory.
    pub cwd: Option<PathBuf>,
    /// The experimental `roof` module (`--enable=roof`).
    pub roof: bool,
}

/// Whether the builtin geometry module `name` instantiates its children: None where `name`
/// is not one of these modules; Some(false) where OpenSCAD never evaluates its children
/// (the primitives, import, surface, text, and roof while it is disabled); Some(true)
/// otherwise.
pub fn takes_children(name: &str) -> Option<bool> {
    takes_children_with(name, &Options::default())
}

/// takes_children, with `roof` enabled or not as `opts` says.
pub fn takes_children_with(name: &str, opts: &Options) -> Option<bool> {
    match name {
        "cube" | "sphere" | "cylinder" | "polyhedron" | "square" | "circle" | "polygon" | "import" | "surface" | "text" => Some(false),
        "roof" => Some(opts.roof),
        "group" | "union" | "difference" | "intersection" | "translate" | "rotate" | "scale" | "mirror" | "multmatrix" | "color" | "render" | "hull" | "minkowski"
        | "fill" | "resize" | "offset" | "linear_extrude" | "rotate_extrude" | "projection" => Some(true),
        _ => None,
    }
}

/// The builtin geometry module `name` instantiated: None where `name` is not one of these
/// modules; Some(None) where it makes no node; Some(Some(call)) otherwise. `children` are
/// the already-evaluated child nodes (empty for a module that takes none), `has_children`
/// whether the call was written with children (for OpenSCAD's warning where the module
/// takes none), `line` the call's line, `warnings` collects warnings. Deprecation notices
/// are collected too, starting "DEPRECATED: ".
pub fn instantiate(
    name: &str,
    args: Args,
    specials: &dyn Fn(&str) -> Option<Value>,
    children: Vec<Call>,
    has_children: bool,
    line: usize,
    warnings: &mut Vec<String>,
) -> Option<Option<Call>> {
    instantiate_with(name, args, specials, children, has_children, line, &Options::default(), warnings)
}

/// instantiate, with the file's directory and the experimental features from `opts`.
#[allow(clippy::too_many_arguments)]
pub fn instantiate_with(
    name: &str,
    args: Args,
    specials: &dyn Fn(&str) -> Option<Value>,
    children: Vec<Call>,
    has_children: bool,
    line: usize,
    opts: &Options,
    warnings: &mut Vec<String>,
) -> Option<Option<Call>> {
    let takes = takes_children_with(name, opts)?;
    if name == "roof" && !opts.roof {
        // BuiltinContext::lookup_local_module, then the lookup's failure.
        warnings.push(format!("Experimental builtin module '{name}' is not enabled"));
        warnings.push(format!("Ignoring unknown module '{name}'"));
        return Some(None);
    }
    if !takes && has_children {
        warnings.push(format!("module {name}() does not support child modules"));
    }
    let mut m = Maker { args: Vec::new(), warnings: Vec::new() };
    let print_name = match name {
        "cube" => m.cube(args, specials),
        "sphere" => m.sphere(args, specials),
        "cylinder" => m.cylinder(args, specials),
        "polyhedron" => m.polyhedron(args, specials),
        "square" => m.square(args, specials),
        "circle" => m.circle(args, specials),
        "polygon" => m.polygon(args, specials),
        "translate" | "rotate" | "scale" | "mirror" | "multmatrix" => m.transform(name, args, specials),
        "group" | "union" | "difference" | "intersection" | "hull" | "fill" => m.no_params(name, args, specials),
        "color" => m.color(args, specials),
        "render" => m.render(args, specials),
        "minkowski" => m.minkowski(args, specials),
        "resize" => m.resize(args, specials),
        "offset" => m.offset(args, specials),
        "linear_extrude" => m.linear_extrude(args, specials),
        "rotate_extrude" => m.rotate_extrude(args, specials),
        "projection" => m.projection(args, specials),
        "import" => m.import(args, specials, opts),
        "surface" => m.surface(args, specials, opts),
        "text" => m.text(args, specials),
        "roof" => m.roof(args, specials),
        _ => unreachable!(),
    };
    warnings.append(&mut m.warnings);
    Some(Some(Call { name: print_name.to_string(), modifiers: Vec::new(), args: m.args, children: if takes { children } else { Vec::new() }, line }))
}

/// A value as the `.csg` reader holds it: ranges as [begin, step, end], functions and
/// objects (which no node prints) as their echo text.
pub fn to_csg(v: &Value) -> CV {
    match v {
        Value::Undef => CV::Undef,
        Value::Bool(b) => CV::Bool(*b),
        Value::Num(x) => CV::Num(*x),
        Value::Str(s) => CV::Str(s.to_string()),
        Value::Vector(v) => CV::Vec(v.iter().map(to_csg).collect()),
        Value::Range(r) => CV::Vec(vec![CV::Num(r.begin), CV::Num(r.step), CV::Num(r.end)]),
        Value::Function(_) | Value::Object(_) => CV::Str(v.to_echo()),
    }
}

// --- Value conversions (Value.cc), writing their outputs as OpenSCAD's do: in place, and
// partly where a later element fails.

fn get_double(v: &Value, out: &mut f64) -> bool {
    match v {
        Value::Num(x) => {
            *out = *x;
            true
        }
        _ => false,
    }
}

fn get_finite(v: &Value, out: &mut f64) -> bool {
    match v {
        Value::Num(x) if x.is_finite() => {
            *out = *x;
            true
        }
        _ => false,
    }
}

/// getPositiveInt: a finite number from 1 to u32::MAX, truncated.
fn get_positive_int(v: &Value, out: &mut u32) -> bool {
    match v {
        Value::Num(x) if x.is_finite() && *x >= 1.0 && *x <= u32::MAX as f64 => {
            *out = *x as u32;
            true
        }
        _ => false,
    }
}

/// getVec2: both written, or neither.
pub(crate) fn get_vec2(v: &Value, x: &mut f64, y: &mut f64, ignore_infinite: bool) -> bool {
    let Some(v) = v.as_vec() else { return false };
    if v.len() != 2 {
        return false;
    }
    let (mut rx, mut ry) = (0.0, 0.0);
    let ok = if ignore_infinite { get_finite(&v[0], &mut rx) && get_finite(&v[1], &mut ry) } else { get_double(&v[0], &mut rx) && get_double(&v[1], &mut ry) };
    if ok {
        *x = rx;
        *y = ry;
    }
    ok
}

/// getVec3 (three numbers): written in order until one fails.
fn get_vec3(v: &Value, x: &mut f64, y: &mut f64, z: &mut f64) -> bool {
    let Some(v) = v.as_vec() else { return false };
    v.len() == 3 && get_double(&v[0], x) && get_double(&v[1], y) && get_double(&v[2], z)
}

/// getVec3 with a default z: a vector of two is accepted whatever it holds.
fn get_vec3_or(v: &Value, x: &mut f64, y: &mut f64, z: &mut f64, default: f64) -> bool {
    let Some(w) = v.as_vec() else { return false };
    if w.len() == 2 {
        get_vec2(v, x, y, false);
        *z = default;
        return true;
    }
    get_vec3(v, x, y, z)
}

/// A C++ double-to-int conversion as MSVC on x86-64 makes it: truncated, and INT_MIN where
/// out of range or NaN.
fn c_int(x: f64) -> i32 {
    if x > -2147483649.0 && x < 2147483648.0 {
        x as i32
    } else {
        i32::MIN
    }
}

/// toEchoStringNoThrow.
fn echo(v: &Value) -> String {
    v.to_echo()
}

// --- Sines and cosines of degrees (degree_trig.cc).

const M_SQRT1_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
#[allow(clippy::excessive_precision)]
const M_SQRT3_4: f64 = 0.86602540378443859659;
#[allow(clippy::excessive_precision)]
const M_DEG2RAD: f64 = 0.017453292519943295769;
const TRIG_HUGE_VAL: f64 = (1u64 << 26) as f64 * 360.0 * (1u64 << 26) as f64;

fn reduce_degrees(x: f64) -> Option<f64> {
    if (0.0..360.0).contains(&x) {
        Some(x)
    } else if x < TRIG_HUGE_VAL && x > -TRIG_HUGE_VAL {
        Some(x - 360.0 * (x / 360.0).floor())
    } else {
        None
    }
}

/// sin of degrees, exact at multiples of 30 and 45.
pub fn sin_degrees(x: f64) -> f64 {
    let Some(mut x) = reduce_degrees(x) else { return f64::NAN };
    let oppose = x >= 180.0;
    if oppose {
        x -= 180.0;
    }
    if x > 90.0 {
        x = 180.0 - x;
    }
    let r = if x < 45.0 {
        if x == 30.0 {
            0.5
        } else {
            (x * M_DEG2RAD).sin()
        }
    } else if x == 45.0 {
        M_SQRT1_2
    } else if x == 60.0 {
        M_SQRT3_4
    } else {
        ((90.0 - x) * M_DEG2RAD).cos()
    };
    if oppose {
        -r
    } else {
        r
    }
}

/// cos of degrees, exact at multiples of 30 and 45.
pub fn cos_degrees(x: f64) -> f64 {
    let Some(mut x) = reduce_degrees(x) else { return f64::NAN };
    let mut oppose = x >= 180.0;
    if oppose {
        x -= 180.0;
    }
    if x > 90.0 {
        x = 180.0 - x;
        oppose = !oppose;
    }
    let r = if x > 45.0 {
        if x == 60.0 {
            0.5
        } else {
            ((90.0 - x) * M_DEG2RAD).sin()
        }
    } else if x == 45.0 {
        M_SQRT1_2
    } else if x == 30.0 {
        M_SQRT3_4
    } else {
        (x * M_DEG2RAD).cos()
    };
    if oppose {
        -r
    } else {
        r
    }
}

type M3 = [[f64; 3]; 3];
type M4 = [[f64; 4]; 4];

const IDENTITY: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// The rotation by `a` degrees about `v` (angle_axis_degrees); the identity where v is zero.
fn angle_axis_degrees(a: f64, v: [f64; 3]) -> M3 {
    let s = sin_degrees(a);
    let c = cos_degrees(a);
    let m = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if m > 0.0 {
        let k = (1.0 - c) / m;
        let cv = [v[0] * k, v[1] * k, v[2] * k];
        let n = m.sqrt();
        let us = [v[0] / n * s, v[1] / n * s, v[2] / n * s];
        [
            [cv[0] * v[0] + c, cv[1] * v[0] - us[2], cv[2] * v[0] + us[1]],
            [cv[0] * v[1] + us[2], cv[1] * v[1] + c, cv[2] * v[1] - us[0]],
            [cv[0] * v[2] - us[1], cv[1] * v[2] + us[0], cv[2] * v[2] + c],
        ]
    } else {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    }
}

/// The identity transform rotated by `m` (Eigen's Transform::rotate): the product
/// identity * m, so a NaN or infinity in a column of `m` spreads down that column as
/// 0 * NaN does.
fn linear(m: M3) -> M4 {
    let mut out = IDENTITY;
    for (i, row) in out.iter_mut().take(3).enumerate() {
        for (j, x) in row.iter_mut().take(3).enumerate() {
            let e = |k: usize| if i == k { 1.0 } else { 0.0 };
            *x = e(0) * m[0][j] + e(1) * m[1][j] + e(2) * m[2][j];
        }
    }
    out
}

// --- Files (fileutils.cc).

fn is_unc(p: &str) -> bool {
    cfg!(windows) && {
        let b = p.as_bytes();
        let sep = |c: u8| c == b'\\' || c == b'/';
        b.len() > 2 && sep(b[0]) && sep(b[1]) && !sep(b[2])
    }
}

/// lookup_file: an absolute path as given; a relative one joined to `parent`; "" where
/// either is empty.
pub(crate) fn lookup_file(path: &str, parent: &Path) -> String {
    if path.is_empty() {
        return String::new();
    }
    if Path::new(path).is_absolute() || is_unc(path) {
        return path.to_string();
    }
    if parent.as_os_str().is_empty() {
        return String::new();
    }
    let joined = parent.join(path);
    let abs = if joined.is_absolute() { joined } else { std::env::current_dir().map(|d| d.join(&joined)).unwrap_or(joined) };
    abs.to_string_lossy().into_owned()
}

/// A path made absolute, with "." and ".." resolved (weakly_canonical as the Windows build
/// of OpenSCAD makes it: the case of names is kept as written, as the oracle shows).
fn weakly_canonical(p: &Path) -> PathBuf {
    let abs = if p.is_absolute() { p.to_path_buf() } else { std::env::current_dir().map(|d| d.join(p)).unwrap_or_else(|_| p.to_path_buf()) };
    let mut out = PathBuf::new();
    for c in abs.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            c => out.push(c),
        }
    }
    out
}

/// fs_uncomplete: `p` relative to `base` (fs::relative), or `p` where there is no such
/// path; written with forward slashes (generic_string).
pub(crate) fn uncomplete(p: &str, base: &Path) -> String {
    if p.is_empty() {
        return String::new();
    }
    let (a, b) = (weakly_canonical(Path::new(p)), weakly_canonical(base));
    let (ca, cb): (Vec<Component>, Vec<Component>) = (a.components().collect(), b.components().collect());
    let root = |c: &[Component]| c.iter().take_while(|c| matches!(c, Component::Prefix(_) | Component::RootDir)).count();
    let (ra, rb) = (root(&ca), root(&cb));
    if ra != rb || ca[..ra] != cb[..rb] {
        return p.replace('\\', "/");
    }
    let common = ca.iter().zip(&cb).take_while(|(x, y)| x == y).count();
    let mut parts: Vec<String> = Vec::new();
    for _ in common..cb.len() {
        parts.push("..".into());
    }
    for c in &ca[common..] {
        parts.push(c.as_os_str().to_string_lossy().into_owned());
    }
    if parts.is_empty() {
        ".".to_string()
    } else {
        parts.join("/")
    }
}

/// fs_timestamp: the file's modification time in whole seconds since the epoch of the C++
/// library's file clock (2174 in libstdc++, which the Windows and Linux builds use: the
/// nightly prints Unix time less 6437664000), 0 where it is missing.
fn timestamp(p: &str) -> f64 {
    if p.is_empty() {
        return 0.0;
    }
    let Ok(t) = std::fs::metadata(p).and_then(|m| m.modified()) else { return 0.0 };
    let unix_ns: i128 = match t.duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_nanos() as i128,
        Err(e) => -(e.duration().as_nanos() as i128),
    };
    let offset: i128 = if cfg!(target_os = "macos") { 0 } else { -6_437_664_000 };
    // duration_cast to seconds truncates toward zero.
    ((unix_ns + offset * 1_000_000_000) / 1_000_000_000) as f64
}

fn cwd(opts: &Options) -> PathBuf {
    opts.cwd.clone().or_else(|| std::env::current_dir().ok()).unwrap_or_default()
}

/// The file's directory, for relative file names.
fn file_dir(opts: &Options) -> PathBuf {
    // A file named relative to the current directory has an empty parent: that directory.
    opts.file.as_ref().and_then(|f| f.parent()).filter(|d| !d.as_os_str().is_empty()).map(Path::to_path_buf).or_else(|| std::env::current_dir().ok()).unwrap_or_default()
}

// --- Node construction.

fn num(x: f64) -> CV {
    CV::Num(x)
}

fn nums(x: &[f64]) -> CV {
    CV::Vec(x.iter().map(|&x| CV::Num(x)).collect())
}

fn index_lists(x: &[Vec<usize>]) -> CV {
    CV::Vec(x.iter().map(|f| CV::Vec(f.iter().map(|&i| num(i as f64)).collect())).collect())
}

/// $fn, $fa and $fs as a node holds them (CurveDiscretizer).
struct Discretizer {
    fn_: f64,
    fa: f64,
    fs: f64,
}

const F_MINIMUM: f64 = 0.01;

impl Discretizer {
    /// CurveDiscretizer(parameters, loc): clamped, with warnings.
    fn warn(p: &mut Params) -> Discretizer {
        let mut fn_ = p.get("$fn").to_f64();
        let mut fs = p.get("$fs").to_f64();
        let mut fa = p.get("$fa").to_f64();
        if fn_ < 0.0 {
            p.warnings.push("$fn negative - setting to 0".into());
            fn_ = 0.0;
        }
        if fs < F_MINIMUM {
            p.warnings.push(format!("$fs too small - clamping to {F_MINIMUM:.6}"));
            fs = F_MINIMUM;
        }
        if fa < F_MINIMUM {
            p.warnings.push(format!("$fa too small - clamping to {F_MINIMUM:.6}"));
            fa = F_MINIMUM;
        }
        Discretizer { fn_, fa, fs }
    }

    /// CurveDiscretizer(parameters): clamped silently (std::max, so NaN becomes the bound).
    fn quiet(p: &Params) -> Discretizer {
        let max = |a: f64, b: f64| if a < b { b } else { a };
        Discretizer { fn_: max(p.get("$fn").to_f64(), 0.0), fa: max(p.get("$fa").to_f64(), F_MINIMUM), fs: max(p.get("$fs").to_f64(), F_MINIMUM) }
    }

    fn odd_fn(&self) -> bool {
        c_int(self.fn_) & 1 != 0
    }
}

struct Maker {
    args: Vec<CArg>,
    warnings: Vec<String>,
}

type Specials<'a> = &'a dyn Fn(&str) -> Option<Value>;

impl Maker {
    fn arg(&mut self, name: &str, v: CV) {
        self.args.push(CArg { name: Some(name.to_string()), value: v });
    }

    fn disc(&mut self, d: &Discretizer) {
        self.arg("$fn", num(d.fn_));
        self.arg("$fa", num(d.fa));
        self.arg("$fs", num(d.fs));
    }

    /// Takes the parameters' warnings.
    fn done(&mut self, p: Params) {
        self.warnings.extend(p.warnings);
    }

    // --- primitives.cc

    fn cube(&mut self, args: Args, sp: Specials) -> &'static str {
        let mut p = Params::parse(args, &["size", "center"], &[], sp);
        let (mut x, mut y, mut z) = (1.0, 1.0, 1.0);
        let size = p.get("size");
        if !size.is_undef() {
            let mut converted = false;
            converted |= get_double(&size, &mut x);
            converted |= get_double(&size, &mut y);
            converted |= get_double(&size, &mut z);
            converted |= get_vec3(&size, &mut x, &mut y, &mut z);
            if !converted {
                p.warnings.push(format!("Unable to convert cube(size={}, ...) parameter to a number or a vec3 of numbers", echo(&size)));
            } else if RANGE_CHECK && !(x > 0.0 && y > 0.0 && z > 0.0 && x.is_finite() && y.is_finite() && z.is_finite()) {
                p.warnings.push(format!("cube(size={}, ...)", echo(&size)));
            }
        }
        let center = matches!(p.get("center"), Value::Bool(true));
        self.arg("size", nums(&[x, y, z]));
        self.arg("center", CV::Bool(center));
        self.done(p);
        "cube"
    }

    fn sphere(&mut self, args: Args, sp: Specials) -> &'static str {
        let mut p = Params::parse(args, &["r"], &["d", "style"], sp);
        let d = Discretizer::warn(&mut p);
        let r = lookup_radius(&mut p, "sphere", "d", "r", true).map_or(1.0, |(r, _)| r);
        let style_v = p.get("style");
        valid(&mut p, "sphere", "style", &style_v, "string");
        let style = style_v.as_str().unwrap_or("orig");
        let style = if style == "orig" || style == "octa" {
            style.to_string()
        } else {
            p.warnings.push(format!("sphere(style=\"{style}\") is not \"orig\" or \"octa\", using \"orig\""));
            "orig".to_string()
        };
        self.disc(&d);
        self.arg("r", num(r));
        self.arg("style", CV::Str(style));
        self.done(p);
        "sphere"
    }

    fn cylinder(&mut self, args: Args, sp: Specials) -> &'static str {
        let mut p = Params::parse(args, &["h", "r1", "r2", "center"], &["r", "d", "d1", "d2"], sp);
        let d = Discretizer::warn(&mut p);
        let mut h = 1.0;
        let hv = p.get("h");
        if let Value::Num(x) = hv {
            h = x;
        }
        let r = lookup_radius(&mut p, "cylinder", "d", "r", true);
        let r1 = lookup_radius(&mut p, "cylinder", "d1", "r1", false);
        let r2 = lookup_radius(&mut p, "cylinder", "d2", "r2", false);
        if let (Some((_, rv)), Some((_, other))) = (r, r1.or(r2)) {
            p.warnings.push(format!("Cylinder arguments ambiguous: both \"{rv}\" and \"{other}\" specified"));
        }
        let (mut v1, mut v2) = (1.0, 1.0);
        if let Some((x, _)) = r {
            v1 = x;
            v2 = x;
        }
        if let Some((x, _)) = r1 {
            v1 = x;
        }
        if let Some((x, _)) = r2 {
            v2 = x;
        }
        if RANGE_CHECK {
            if h <= 0.0 || !h.is_finite() {
                p.warnings.push(format!("cylinder(h={}, ...)", echo(&hv)));
            }
            if r.is_none() && v1 == 0.0 && v2 == 0.0 {
                let n1 = r1.map_or("", |x| x.1);
                let n2 = r2.map_or("", |x| x.1);
                let (e1, e2) = (echo(&p.get(n1)), echo(&p.get(n2)));
                p.warnings.push(format!("cylinder({n1}={e1}, {n2}={e2}, ...): cannot both be zero"));
            }
        }
        let center = matches!(p.get("center"), Value::Bool(true));
        self.disc(&d);
        self.arg("h", num(h));
        self.arg("r1", num(v1));
        self.arg("r2", num(v2));
        self.arg("center", CV::Bool(center));
        self.done(p);
        "cylinder"
    }

    fn polyhedron(&mut self, args: Args, sp: Specials) -> &'static str {
        let mut p = Params::parse(args, &["points", "faces", "convexity"], &[], sp);
        let mut points: Vec<[f64; 3]> = Vec::new();
        let mut faces: Vec<Vec<usize>> = Vec::new();
        let mut convexity = 1;
        'parse: {
            let pv = p.get("points");
            let Some(pts) = pv.as_vec() else {
                p.warnings.push(format!("Unable to convert points = {} to a vector of coordinates", echo(&pv)));
                break 'parse;
            };
            for v in pts {
                let (mut x, mut y, mut z) = (0.0, 0.0, 0.0);
                if !get_vec3_or(v, &mut x, &mut y, &mut z, 0.0) || !x.is_finite() || !y.is_finite() || !z.is_finite() {
                    p.warnings.push(format!("Unable to convert points[{}] = {} to a vec3 of numbers", points.len(), echo(v)));
                    points.push([0.0; 3]);
                } else {
                    points.push([x, y, z]);
                }
            }
            let fv = p.get("faces");
            let Some(fs) = fv.as_vec() else {
                p.warnings.push(format!("Unable to convert faces = {} to a vector of vector of point indices", echo(&fv)));
                break 'parse;
            };
            for (fi, f) in fs.iter().enumerate() {
                match indices(&mut p.warnings, f, points.len(), "faces", fi) {
                    Some(face) if face.len() >= 3 => faces.push(face),
                    _ => {}
                }
            }
            convexity = c_int(p.get("convexity").to_f64()).max(1);
        }
        self.arg("points", CV::Vec(points.iter().map(|q| nums(q)).collect()));
        self.arg("faces", index_lists(&faces));
        self.arg("convexity", num(convexity as f64));
        self.done(p);
        "polyhedron"
    }

    fn square(&mut self, args: Args, sp: Specials) -> &'static str {
        let mut p = Params::parse(args, &["size", "center"], &[], sp);
        let (mut x, mut y) = (1.0, 1.0);
        let size = p.get("size");
        if !size.is_undef() {
            let mut converted = false;
            converted |= get_double(&size, &mut x);
            converted |= get_double(&size, &mut y);
            converted |= get_vec2(&size, &mut x, &mut y, false);
            if !converted {
                p.warnings.push(format!("Unable to convert square(size={}, ...) parameter to a number or a vec2 of numbers", echo(&size)));
            } else if RANGE_CHECK && !(x > 0.0 && y > 0.0 && x.is_finite() && y.is_finite()) {
                p.warnings.push(format!("square(size={}, ...)", echo(&size)));
            }
        }
        let center = matches!(p.get("center"), Value::Bool(true));
        self.arg("size", nums(&[x, y]));
        self.arg("center", CV::Bool(center));
        self.done(p);
        "square"
    }

    fn circle(&mut self, args: Args, sp: Specials) -> &'static str {
        let mut p = Params::parse(args, &["r"], &["d"], sp);
        let d = Discretizer::warn(&mut p);
        let r = lookup_radius(&mut p, "circle", "d", "r", true).map_or(1.0, |(r, _)| r);
        self.disc(&d);
        self.arg("r", num(r));
        self.done(p);
        "circle"
    }

    fn polygon(&mut self, args: Args, sp: Specials) -> &'static str {
        let mut p = Params::parse(args, &["points", "paths", "convexity"], &[], sp);
        let mut points: Vec<[f64; 2]> = Vec::new();
        let mut paths: Vec<Vec<usize>> = Vec::new();
        let mut convexity = 1;
        'parse: {
            let pv = p.get("points");
            let Some(pts) = pv.as_vec() else {
                p.warnings.push(format!("Unable to convert points = {} to a vector of coordinates", echo(&pv)));
                break 'parse;
            };
            for v in pts {
                let (mut x, mut y) = (0.0, 0.0);
                if !get_vec2(v, &mut x, &mut y, false) || !x.is_finite() || !y.is_finite() {
                    p.warnings.push(format!("Unable to convert points[{}] = {} to a vec2 of numbers", points.len(), echo(v)));
                    points.push([0.0; 2]);
                } else {
                    points.push([x, y]);
                }
            }
            let paths_v = p.get("paths");
            if let Some(ps) = paths_v.as_vec() {
                for (pi, path) in ps.iter().enumerate() {
                    if let Some(path) = indices(&mut p.warnings, path, points.len(), "paths", pi) {
                        paths.push(path);
                    }
                }
            } else if !paths_v.is_undef() {
                p.warnings.push(format!("Unable to convert paths = {} to a vector of vector of point indices", echo(&paths_v)));
                break 'parse;
            }
            convexity = c_int(p.get("convexity").to_f64()).max(1);
        }
        self.arg("points", CV::Vec(points.iter().map(|q| nums(q)).collect()));
        self.arg("paths", if paths.is_empty() { CV::Undef } else { index_lists(&paths) });
        self.arg("convexity", num(convexity as f64));
        self.done(p);
        "polygon"
    }

    // --- TransformNode.cc: all print as multmatrix.

    fn transform(&mut self, name: &str, args: Args, sp: Specials) -> &'static str {
        let required: &[&str] = match name {
            "rotate" => &["a", "v"],
            "multmatrix" => &["m"],
            _ => &["v"],
        };
        let mut p = Params::parse(args, required, &[], sp);
        let m = match name {
            "scale" => scale_matrix(&mut p),
            "rotate" => rotate_matrix(&mut p),
            "mirror" => mirror_matrix(&mut p),
            "translate" => translate_matrix(&mut p),
            _ => multmatrix_matrix(&p),
        };
        self.args.push(CArg { name: None, value: CV::Vec(m.iter().map(|r| nums(r)).collect()) });
        self.done(p);
        "multmatrix"
    }

    // --- CsgOpNode.cc, GroupModule.cc, CgalAdvNode.cc (hull, fill).

    fn no_params(&mut self, name: &str, args: Args, sp: Specials) -> &'static str {
        let p = Params::parse(args, &[], &[], sp);
        self.done(p);
        match name {
            "group" => "group",
            "union" => "union",
            "difference" => "difference",
            "intersection" => "intersection",
            "hull" => "hull",
            _ => "fill",
        }
    }

    // --- ColorNode.cc

    fn color(&mut self, args: Args, sp: Specials) -> &'static str {
        let mut p = Params::parse(args, &["c", "alpha"], &[], sp);
        let mut color = [-1.0f32; 4];
        match p.get("c") {
            Value::Vector(v) => {
                for (i, c) in color.iter_mut().enumerate() {
                    *c = if i < v.len() { v[i].to_f64() as f32 } else { 1.0 };
                    if *c > 1.0 || *c < 0.0 {
                        p.warnings.push(format!("color() expects numbers between 0.0 and 1.0. Value of {:.1} is out of range", *c));
                    }
                }
            }
            Value::Str(s) => match parse_color(&s) {
                Some(c) => color = c,
                None => p.warnings.push(format!("Unable to parse color \"{s}\"")),
            },
            _ => {}
        }
        if let Value::Num(a) = p.get("alpha") {
            color[3] = a as f32;
            if color[3] < 0.0 || color[3] > 1.0 {
                p.warnings.push(format!("color() expects alpha between 0.0 and 1.0. Value of {:.1} is out of range", color[3]));
            }
        }
        self.args.push(CArg { name: None, value: CV::Vec(color.iter().map(|&c| num(c as f64)).collect()) });
        self.done(p);
        "color"
    }

    // --- RenderNode.cc

    fn render(&mut self, args: Args, sp: Specials) -> &'static str {
        let p = Params::parse(args, &["convexity"], &[], sp);
        let mut convexity = 1;
        if let Value::Num(x) = p.get("convexity") {
            convexity = c_int(x);
        }
        self.arg("convexity", num(convexity as f64));
        self.done(p);
        "render"
    }

    // --- CgalAdvNode.cc

    fn minkowski(&mut self, args: Args, sp: Specials) -> &'static str {
        let p = Params::parse(args, &["convexity"], &[], sp);
        let convexity = c_int(p.get("convexity").to_f64()) as u32;
        self.arg("convexity", num(convexity as f64));
        self.done(p);
        "minkowski"
    }

    fn resize(&mut self, args: Args, sp: Specials) -> &'static str {
        let p = Params::parse(args, &["newsize", "auto", "convexity"], &[], sp);
        let convexity = c_int(p.get("convexity").to_f64()) as u32;
        let mut newsize = [0.0; 3];
        if let Value::Vector(v) = p.get("newsize") {
            for (n, x) in newsize.iter_mut().zip(v.iter()) {
                *n = x.to_f64();
            }
        }
        let mut auto = [false; 3];
        match p.get("auto") {
            Value::Vector(v) => {
                for (a, x) in auto.iter_mut().zip(v.iter()) {
                    *a = x.to_bool();
                }
            }
            Value::Bool(b) => auto = [b; 3],
            _ => {}
        }
        self.arg("newsize", nums(&newsize));
        // Eigen prints bools as 0 and 1.
        self.arg("auto", CV::Vec(auto.iter().map(|&b| num(if b { 1.0 } else { 0.0 })).collect()));
        self.arg("convexity", num(convexity as f64));
        self.done(p);
        "resize"
    }

    // --- OffsetNode.cc

    fn offset(&mut self, args: Args, sp: Specials) -> &'static str {
        let mut p = Params::parse(args, &["r"], &["delta", "chamfer"], sp);
        let d = Discretizer::quiet(&p);
        let mut delta = 1.0;
        let mut chamfer = false;
        let mut round = true;
        let (r, dv) = (p.get("r"), p.get("delta"));
        if let Value::Num(x) = r {
            if dv.num().is_some() {
                p.warnings.push("Ignoring \"delta\" argument as \"r\" is defined too.".into());
            }
            delta = x;
        } else if let Value::Num(x) = dv {
            delta = x;
            round = false;
            if matches!(p.get("chamfer"), Value::Bool(true)) {
                chamfer = true;
            }
        }
        if round {
            self.arg("r", num(delta));
        } else {
            self.arg("delta", num(delta));
            self.arg("chamfer", CV::Bool(chamfer));
        }
        self.disc(&d);
        self.done(p);
        "offset"
    }

    // --- LinearExtrudeNode.cc

    fn linear_extrude(&mut self, args: Args, sp: Specials) -> &'static str {
        const CALLER: &str = "linear_extrude";
        let mut p = Params::parse(args, &["height", "v", "scale", "center", "twist", "slices", "segments"], &["convexity", "h"], sp);
        let d = Discretizer::warn(&mut p);
        let mut hv = [0.0, 0.0, 1.0];
        let mut height = 100.0;
        let v = p.get("v");
        if !v.is_undef() {
            let [x, y, z] = &mut hv;
            if !get_vec3(&v, x, y, z) {
                p.warnings.push("v when specified should be a 3d vector".into());
            }
            height = 1.0;
        }
        let hval = p.get_any(&["height", "h"]);
        if !hval.is_undef() {
            if !get_finite(&hval, &mut height) {
                p.warnings.push("height when specified should be a number".into());
                height = 100.0;
            }
            let n2 = hv[0] * hv[0] + hv[1] * hv[1] + hv[2] * hv[2];
            if n2 > 0.0 {
                let n = n2.sqrt();
                hv = [hv[0] / n, hv[1] / n, hv[2] / n];
            }
        }
        hv = [hv[0] * height, hv[1] * height, hv[2] * height];

        let mut convexity = 1u32;
        get_positive_int(&p.get("convexity"), &mut convexity);

        let (mut sx, mut sy) = (1.0, 1.0);
        let sv = p.get("scale");
        let mut scale_ok = get_finite(&sv, &mut sx);
        scale_ok &= get_finite(&sv, &mut sy);
        scale_ok |= get_vec2(&sv, &mut sx, &mut sy, true);
        if !sv.is_undef() && (!scale_ok || !sx.is_finite() || !sy.is_finite()) {
            p.warnings.push(format!("linear_extrude(..., scale={}) could not be converted", echo(&sv)));
        }
        let center = matches!(p.get("center"), Value::Bool(true));
        if hv[2] <= 0.0 {
            hv[2] = 0.0;
        }
        if sx < 0.0 {
            sx = 0.0;
        }
        if sy < 0.0 {
            sy = 0.0;
        }
        let mut slices = 1u32;
        let mut segments = 0u32;
        let has_slices = validate_integral(&mut p, CALLER, "slices", &mut slices, 1);
        let has_segments = validate_integral(&mut p, CALLER, "segments", &mut segments, 0);
        let mut twist = 0.0;
        get_finite(&p.get("twist"), &mut twist);

        let height = (hv[0] * hv[0] + hv[1] * hv[1] + hv[2] * hv[2]).sqrt();
        self.arg("height", num(height));
        if height > 0.0 {
            let u = [hv[0] / height, hv[1] / height, hv[2] / height];
            if u[2] < 1.0 {
                self.arg("v", nums(&u));
            }
        }
        if center {
            self.arg("center", CV::Bool(true));
        }
        if twist != 0.0 {
            self.arg("twist", num(twist));
        }
        if has_slices {
            self.arg("slices", num(slices as f64));
        }
        if has_segments {
            self.arg("segments", num(segments as f64));
        }
        if sx != sy {
            self.arg("scale", nums(&[sx, sy]));
        } else if sx != 1.0 {
            self.arg("scale", num(sx));
        }
        if !(has_slices && has_segments) {
            self.disc(&d);
        }
        if convexity > 1 {
            self.arg("convexity", num(convexity as f64));
        }
        self.done(p);
        "linear_extrude"
    }

    // --- RotateExtrudeNode.cc

    fn rotate_extrude(&mut self, args: Args, sp: Specials) -> &'static str {
        let mut p = Params::parse(args, &["angle", "start"], &["convexity", "a"], sp);
        let d = Discretizer::warn(&mut p);
        let convexity = c_int(p.get("convexity").to_f64()).max(2);
        let mut angle = 0.0;
        let mut start;
        let has_angle = get_finite(&p.get_any(&["angle", "a"]), &mut angle);
        if has_angle {
            start = 0.0;
            if angle <= -360.0 || angle > 360.0 {
                angle = 360.0;
            }
        } else {
            angle = 360.0;
            start = 180.0;
        }
        let has_start = get_finite(&p.get("start"), &mut start);
        if !has_angle && !has_start && d.odd_fn() {
            p.warnings.push(
                "DEPRECATED: In future releases, rotational extrusion without \"angle\" will start at zero, the +X axis.  Set start=180 to explicitly start on the -X axis."
                    .into(),
            );
        }
        self.arg("angle", num(angle));
        self.arg("start", num(start));
        self.arg("convexity", num(convexity as f64));
        self.disc(&d);
        self.done(p);
        "rotate_extrude"
    }

    // --- ProjectionNode.cc

    fn projection(&mut self, args: Args, sp: Specials) -> &'static str {
        let p = Params::parse(args, &["cut"], &["convexity"], sp);
        let convexity = c_int(p.get("convexity").to_f64());
        let cut = matches!(p.get("cut"), Value::Bool(true));
        self.arg("cut", CV::Bool(cut));
        self.arg("convexity", num(convexity as f64));
        self.done(p);
        "projection"
    }

    // --- ImportNode.cc

    fn import(&mut self, args: Args, sp: Specials, opts: &Options) -> &'static str {
        let mut p = Params::parse(args, &["file", "layer", "convexity", "origin", "scale"], &["width", "height", "filename", "layername", "center", "dpi", "id"], sp);
        let dir = file_dir(opts);
        let v = p.get("file");
        let filename = if !v.is_undef() {
            lookup_file(&v.to_str(), &dir)
        } else {
            let fv = p.get("filename");
            if !fv.is_undef() {
                p.warnings.push("DEPRECATED: filename= is deprecated. Please use file=".into());
            }
            lookup_file(&if fv.is_undef() { String::new() } else { fv.to_str() }, &dir)
        };
        let ext = Path::new(&filename).extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        let svg = ext == "svg";
        let d = Discretizer::warn(&mut p);
        let mut layer = None;
        let lv = p.get("layer");
        if !lv.is_undef() {
            layer = Some(lv.to_str());
        } else {
            let ln = p.get("layername");
            if !ln.is_undef() {
                p.warnings.push("DEPRECATED: layername= is deprecated. Please use layer=".into());
                layer = Some(ln.to_str());
            }
        }
        let idv = p.get("id");
        let id = (!idv.is_undef()).then(|| idv.to_str());
        let mut convexity = c_int(p.get("convexity").to_f64());
        if convexity <= 0 {
            convexity = 1;
        }
        let origin = p.get("origin");
        let (mut ox, mut oy) = (0.0, 0.0);
        let mut origin_ok = get_vec2(&origin, &mut ox, &mut oy, false);
        origin_ok &= ox.is_finite() && oy.is_finite();
        if !origin.is_undef() && !origin_ok {
            p.warnings.push(format!("Unable to convert import(..., origin={}) parameter to vec2", echo(&origin)));
        }
        let center = matches!(p.get("center"), Value::Bool(true));
        let mut scale = p.get("scale").to_f64();
        if scale <= 0.0 {
            scale = 1.0;
        }
        let shown = uncomplete(&filename, &cwd(opts));
        let mut dpi = 72.0;
        if let Value::Num(val) = p.get("dpi") {
            if val < 0.001 {
                // OpenSCAD's message, with its arguments misplaced as they are there.
                let here = opts.file.as_ref().map_or_else(String::new, |f| uncomplete(&f.to_string_lossy(), &cwd(opts)));
                p.warnings.push(format!(
                    "Invalid dpi value giving, using default of {} dpi. Value must be positive and >= 0.001, file {here}, import() at line {here}",
                    echo(&origin)
                ));
            } else {
                dpi = val;
            }
        }
        self.arg("file", CV::Str(shown));
        if let Some(id) = id {
            self.arg("id", CV::Str(id));
        }
        if let Some(layer) = layer {
            self.arg("layer", CV::Str(layer));
        }
        self.arg("origin", nums(&[ox, oy]));
        if svg {
            self.arg("dpi", num(dpi));
        }
        self.arg("scale", num(scale));
        self.arg("center", CV::Bool(center));
        self.arg("convexity", num(convexity as f64));
        self.disc(&d);
        self.arg("timestamp", num(timestamp(&filename)));
        self.done(p);
        "import"
    }

    // --- SurfaceNode.cc

    fn surface(&mut self, args: Args, sp: Specials, opts: &Options) -> &'static str {
        let p = Params::parse(args, &["file", "center", "convexity"], &["invert"], sp);
        let fv = p.get("file");
        let filename = lookup_file(&if fv.is_undef() { String::new() } else { fv.to_str() }, &file_dir(opts));
        let center = matches!(p.get("center"), Value::Bool(true));
        let invert = matches!(p.get("invert"), Value::Bool(true));
        self.arg("file", CV::Str(uncomplete(&filename, &cwd(opts))));
        self.arg("center", CV::Bool(center));
        self.arg("invert", CV::Bool(invert));
        self.arg("timestamp", num(timestamp(&filename)));
        self.done(p);
        "surface"
    }

    // --- TextNode.cc, FreetypeRenderer::Params

    fn text(&mut self, args: Args, sp: Specials) -> &'static str {
        const CALLER: &str = "text";
        let mut p = Params::parse(args, &["text", "size", "font"], &["direction", "language", "script", "halign", "valign", "spacing", "em"], sp);
        let d = Discretizer::quiet(&p);
        for (name, ty) in [
            ("size", "number"),
            ("em", "number"),
            ("text", "string"),
            ("spacing", "number"),
            ("font", "string"),
            ("direction", "string"),
            ("language", "string"),
            ("script", "string"),
            ("halign", "string"),
            ("valign", "string"),
        ] {
            let v = p.get(name);
            valid(&mut p, CALLER, name, &v, ty);
        }
        let em = p.get("em");
        let size = if !em.is_undef() {
            if !p.get("size").is_undef() {
                p.warnings.push(format!("{CALLER}: \"size\" ignored when \"em\" is set"));
            }
            em.to_f64() * 72.0 / 100.0
        } else {
            p.num_or("size", 10.0)
        };
        let s = |p: &Params, name: &str, default: &str| p.get(name).as_str().unwrap_or(default).to_string();
        let text = s(&p, "text", "");
        let spacing = p.num_or("spacing", 1.0);
        let font = s(&p, "font", "");
        let direction = s(&p, "direction", "");
        let language = s(&p, "language", "en");
        let script = s(&p, "script", "");
        let halign = s(&p, "halign", "default");
        let valign = s(&p, "valign", "default");
        let (script, direction) = script::detect(&text, &script, &direction);
        self.arg("text", CV::Str(text));
        self.arg("size", num(size));
        self.arg("spacing", num(spacing));
        self.arg("font", CV::Str(font));
        self.arg("direction", CV::Str(direction));
        self.arg("language", CV::Str(language));
        if !script.is_empty() {
            self.arg("script", CV::Str(script));
        }
        self.arg("halign", CV::Str(halign));
        self.arg("valign", CV::Str(valign));
        self.disc(&d);
        self.done(p);
        "text"
    }

    // --- RoofNode.cc (experimental)

    fn roof(&mut self, args: Args, sp: Specials) -> &'static str {
        let mut p = Params::parse(args, &["method"], &["convexity"], sp);
        let d = Discretizer::warn(&mut p);
        let mv = p.get("method");
        let method = if mv.is_undef() {
            "voronoi".to_string()
        } else {
            let m = mv.to_str();
            if m == "voronoi" || m == "straight" {
                m
            } else {
                p.warnings.push(format!("Unknown roof method '{m}'. Using 'voronoi'."));
                "voronoi".to_string()
            }
        };
        let mut c = 0.0;
        get_finite(&p.get("convexity"), &mut c);
        let mut convexity = c_int(c);
        if convexity <= 0 {
            convexity = 1;
        }
        self.arg("method", CV::Str(method));
        self.disc(&d);
        self.arg("convexity", num(convexity as f64));
        self.done(p);
        "roof"
    }
}

/// A face's or path's point indices: None where it is not a vector; indices that are not
/// numbers or out of bounds are dropped, with warnings.
fn indices(warnings: &mut Vec<String>, v: &Value, n: usize, what: &str, at: usize) -> Option<Vec<usize>> {
    let Some(items) = v.as_vec() else {
        warnings.push(format!("Unable to convert {what}[{at}] = {} to a vector of numbers", echo(v)));
        return None;
    };
    let mut out = Vec::new();
    for (j, x) in items.iter().enumerate() {
        match x {
            Value::Num(f) => {
                // (size_t) of the number: truncated; negative and NaN become huge.
                let t = f.trunc();
                if t >= 0.0 && t < n as f64 {
                    out.push(t as usize);
                } else {
                    let shown = if t.is_finite() { format!("{}", t as i64 as u64) } else { u64::MAX.to_string() };
                    warnings.push(format!("Point index {shown} is out of bounds (from {what}[{at}][{j}])"));
                }
            }
            _ => warnings.push(format!("Unable to convert {what}[{at}][{j}] = {} to a number", echo(x))),
        }
    }
    Some(out)
}

/// Parameters::valid: a warning where `v` is defined and not of type `ty`.
fn valid(p: &mut Params, caller: &str, name: &str, v: &Value, ty: &str) -> bool {
    if v.is_undef() || v.type_name() == ty {
        return true;
    }
    p.warnings.push(format!("{caller}(..., {name}={}) Invalid type: expected {ty}, found {}", echo(v), v.type_name()));
    false
}

/// Parameters::validate_integral for unsigned int: a finite number, clamped to [lo, MAX]
/// and truncated.
fn validate_integral(p: &mut Params, caller: &str, name: &str, out: &mut u32, lo: u32) -> bool {
    let v = p.get(name);
    if v.is_undef() || !valid(p, caller, name, &v, "number") {
        return false;
    }
    let mut t = 0.0;
    if !get_finite(&v, &mut t) {
        p.warnings.push(format!("{caller}(..., {name}={}) argument cannot be infinite or nan", v.to_str()));
        return false;
    }
    *out = if t < lo as f64 {
        lo
    } else if t > u32::MAX as f64 {
        u32::MAX
    } else {
        t as u32
    };
    true
}

/// Parameters::lookupRadius: the radius from the diameter `d` (preferred) or the radius
/// `r`, with the name it came from; None where neither is a number.
fn lookup_radius(p: &mut Params, caller: &str, d: &'static str, r: &'static str, no_zero: bool) -> Option<(f64, &'static str)> {
    let (dv, rv) = (p.get(d), p.get(r));
    let (val, found) = match (dv.num(), rv.num()) {
        (Some(dd), rr) => {
            if rr.is_some() {
                p.warnings.push(format!("Ignoring radius argument \"{r}\" as diameter \"{d}\" is defined too."));
            }
            (dd / 2.0, d)
        }
        (None, Some(rr)) => (rr, r),
        (None, None) => return None,
    };
    if RANGE_CHECK {
        let shown = p.get(found).to_str();
        if !val.is_finite() {
            p.warnings.push(format!("{caller}(..., {found}={shown}) argument cannot be infinite or nan"));
        } else if no_zero && val <= 0.0 {
            p.warnings.push(format!("{caller}(..., {found}={shown}) argument must be greater than zero"));
        } else if val < 0.0 {
            p.warnings.push(format!("{caller}(..., {found}={shown}) argument cannot be negative"));
        }
    }
    Some((val, found))
}

fn scale_matrix(p: &mut Params) -> M4 {
    let v = p.get("v");
    let mut s = [1.0, 1.0, 1.0];
    let ok = {
        let [x, y, z] = &mut s;
        get_vec3_or(&v, x, y, z, 1.0)
    };
    if !ok {
        let mut n = 0.0;
        if get_double(&v, &mut n) {
            s = [n; 3];
        } else {
            p.warnings.push(format!("Unable to convert scale({}) parameter to a number or a vec3 or vec2 of numbers", echo(&v)));
        }
    }
    if RANGE_CHECK && s.iter().any(|x| *x == 0.0 || !x.is_finite()) {
        p.warnings.push(format!("scale({})", echo(&v)));
    }
    // Eigen's Transform::scale: the identity times diag(s), column by column, so an
    // infinite factor makes 0 * inf = NaN off the diagonal.
    let mut m = IDENTITY;
    for (i, row) in m.iter_mut().take(3).enumerate() {
        for (j, x) in row.iter_mut().take(3).enumerate() {
            *x = if i == j { s[j] } else { 0.0 * s[j] };
        }
    }
    m
}

fn rotate_matrix(p: &mut Params) -> M4 {
    let (va, vv) = (p.get("a"), p.get("v"));
    if let Some(vec_a) = va.as_vec() {
        let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
        let (mut cx, mut cy, mut cz) = (1.0, 1.0, 1.0);
        let mut a = 0.0;
        let mut ok = true;
        let n = vec_a.len();
        if n > 0 {
            // The switch's fall-through: more than three is an error, then reads three.
            if n > 3 {
                ok = false;
            }
            if n >= 3 {
                ok &= get_double(&vec_a[2], &mut a);
                ok &= a.is_finite();
                sz = sin_degrees(a);
                cz = cos_degrees(a);
            }
            if n >= 2 {
                ok &= get_double(&vec_a[1], &mut a);
                ok &= a.is_finite();
                sy = sin_degrees(a);
                cy = cos_degrees(a);
            }
            ok &= get_double(&vec_a[0], &mut a);
            ok &= a.is_finite();
            sx = sin_degrees(a);
            cx = cos_degrees(a);
        }
        let v_supplied = !vv.is_undef();
        if ok {
            if v_supplied {
                p.warnings.push(format!("When parameter a is supplied as vector, v is ignored rotate(a={}, v={})", echo(&va), echo(&vv)));
            }
        } else if v_supplied {
            p.warnings.push(format!("Problem converting rotate(a={}, v={}) parameter", echo(&va), echo(&vv)));
        } else {
            p.warnings.push(format!("Problem converting rotate(a={}) parameter", echo(&va)));
        }
        linear([
            [cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz],
            [cy * sz, cx * cz + sx * sy * sz, -cz * sx + cx * sy * sz],
            [-sy, cy * sx, cx * cy],
        ])
    } else {
        let mut a = 0.0;
        let mut a_ok = get_double(&va, &mut a);
        a_ok &= a.is_finite();
        let mut v = [0.0, 0.0, 1.0];
        let v_ok = {
            let [x, y, z] = &mut v;
            get_vec3_or(&vv, x, y, z, 0.0)
        };
        let m = angle_axis_degrees(if a_ok { a } else { 0.0 }, v);
        if !vv.is_undef() && !v_ok {
            if a_ok {
                p.warnings.push(format!("Problem converting rotate(..., v={}) parameter", echo(&vv)));
            } else {
                p.warnings.push(format!("Problem converting rotate(a={}, v={}) parameter", echo(&va), echo(&vv)));
            }
        } else if !a_ok {
            p.warnings.push(format!("Problem converting rotate(a={}) parameter", echo(&va)));
        }
        linear(m)
    }
}

fn mirror_matrix(p: &mut Params) -> M4 {
    let v = p.get("v");
    let (mut x, mut y, mut z) = (1.0, 0.0, 0.0);
    if !get_vec3_or(&v, &mut x, &mut y, &mut z, 0.0) {
        p.warnings.push(format!("Unable to convert mirror({}) parameter to a vec3 or vec2 of numbers", echo(&v)));
    }
    if x != 0.0 || y != 0.0 || z != 0.0 {
        let a = x * x + y * y + z * z;
        [
            [1.0 - 2.0 * x * x / a, -2.0 * y * x / a, -2.0 * z * x / a, 0.0],
            [-2.0 * x * y / a, 1.0 - 2.0 * y * y / a, -2.0 * z * y / a, 0.0],
            [-2.0 * x * z / a, -2.0 * y * z / a, 1.0 - 2.0 * z * z / a, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    } else {
        IDENTITY
    }
}

fn translate_matrix(p: &mut Params) -> M4 {
    let v = p.get("v");
    let mut t = [0.0; 3];
    let mut ok = {
        let [x, y, z] = &mut t;
        get_vec3_or(&v, x, y, z, 0.0)
    };
    ok &= t.iter().all(|x| x.is_finite());
    let mut m = IDENTITY;
    if ok {
        for (row, x) in m.iter_mut().zip(t) {
            row[3] = x;
        }
    } else {
        p.warnings.push(format!("Unable to convert translate({}) parameter to a vec3 or vec2 of numbers", echo(&v)));
    }
    m
}

fn multmatrix_matrix(p: &Params) -> M4 {
    let mut raw = IDENTITY;
    if let Value::Vector(rows) = p.get("m") {
        for (out, row) in raw.iter_mut().zip(rows.iter()) {
            for (o, x) in out.iter_mut().zip(row.as_vec().unwrap_or(&[])) {
                get_double(x, o);
            }
        }
        let w = raw[3][3];
        if w != 1.0 {
            for x in raw.iter_mut().flatten() {
                *x /= w;
            }
        }
    }
    raw
}

/// OpenSCAD::parse_color: a web color name (any case), an "xkcd:" color name, or a hex
/// color (#rgb, #rgba, #rrggbb, #rrggbbaa).
fn parse_color(s: &str) -> Option<[f32; 4]> {
    let lower = s.to_lowercase();
    let find = |table: &[(&str, [u8; 4])], name: &str| table.binary_search_by(|e| e.0.cmp(name)).ok().map(|i| table[i].1);
    let from_bytes = |c: [u8; 4]| c.map(|x| x as f32 / 255.0);
    if let Some(name) = lower.strip_prefix("xkcd:") {
        if let Some(c) = find(colors::XKCD, name) {
            return Some(from_bytes(c));
        }
    }
    if let Some(c) = find(colors::WEB, &lower) {
        return Some(from_bytes(c));
    }
    parse_hex_color(s)
}

fn parse_hex_color(hex: &str) -> Option<[f32; 4]> {
    let b = hex.as_bytes();
    let short = b.len() == 4 || b.len() == 5;
    let long = b.len() == 7 || b.len() == 9;
    if !short && !long {
        return None;
    }
    if b[0] != b'#' || !b[1..].iter().all(u8::is_ascii_hexdigit) {
        return None;
    }
    let stride = if short { 1 } else { 2 };
    let max = if short { 15.0f32 } else { 255.0f32 };
    let mut rgba = [0.0f32, 0.0, 0.0, 1.0];
    for (i, c) in rgba.iter_mut().enumerate().take((b.len() - 1) / stride) {
        let chunk = &hex[1 + i * stride..1 + (i + 1) * stride];
        *c = u32::from_str_radix(chunk, 16).ok()? as f32 / max;
    }
    Some(rgba)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_tables_are_sorted() {
        for t in [colors::WEB, colors::XKCD] {
            for w in t.windows(2) {
                assert!(w[0].0 < w[1].0, "{} {}", w[0].0, w[1].0);
            }
        }
    }

    #[test]
    fn colors_parse() {
        assert_eq!(parse_color("Red"), Some([1.0, 0.0, 0.0, 1.0]));
        assert_eq!(parse_color("#f008"), Some([1.0, 0.0, 0.0, 8.0 / 15.0]));
        assert_eq!(parse_color("#00ff0080"), Some([0.0, 1.0, 0.0, 128.0 / 255.0]));
        assert_eq!(parse_color("xkcd:Cloudy Blue"), Some([172.0 / 255.0, 194.0 / 255.0, 217.0 / 255.0, 1.0]));
        assert_eq!(parse_color("nonsense"), None);
    }

    #[test]
    fn exact_angles() {
        assert_eq!(sin_degrees(30.0), 0.5);
        assert_eq!(cos_degrees(60.0), 0.5);
        assert_eq!(sin_degrees(-90.0), -1.0);
        assert_eq!(cos_degrees(180.0), -1.0);
        assert_eq!(sin_degrees(360.0), 0.0);
    }
}
