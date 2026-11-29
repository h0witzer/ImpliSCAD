//! ImpliSCAD's field tree: OpenSCAD's evaluated CSG tree as exact signed distances.
//!
//! - `geom`: points, boxes and affine maps (f64).
//! - `solid`: the tree (`Solid`, `Shape2`) and its evaluation, the double-precision
//!   reference every other evaluator (the GPU kernel, the mesher) is checked against.
//! - `outline`: outlines (segments, Bezier curves, circular and elliptical arcs; the
//!   nonzero or even-odd rule: glyphs, DXF drawings) as exact signed distances.
//! - `sweep`: twisted and scaled extrusions (a bound) and partial revolves (exact).
//! - `helix`: springs (a round wire along a helix: exact) and helical sweeps of a profile
//!   (a bound), ImpliSCAD's own.
//! - `hull`: `hull()` as the exact distance of a convex set read by its support points.
//! - `lower`: from `isc_csg` calls to the tree.
//! - `import`: `import()`'s files (DXF as outlines, STL, OFF and OBJ as polyhedra).
//! - `write`: the tree back to canonical CSG text, the field file.

pub mod bounds;
pub mod geom;
pub mod helix;
pub mod hull;
pub mod import;
pub mod inside;
pub mod lower;
pub mod mesh3;
pub mod outline;
pub mod solid;
pub mod sweep;
pub mod text;
pub mod write;
pub mod zero;

pub use geom::{Aabb, Affine, V2, V3};
pub use lower::{lower, Model, Options};
pub use solid::{Shape2, Solid};

/// Reads .csg text all the way to a model.
pub fn read(src: &str, opts: &Options) -> Result<Model, String> {
    let calls = isc_csg::parse(src).map_err(|e| e.to_string())?;
    lower(&calls, opts).map_err(|e| e.to_string())
}
