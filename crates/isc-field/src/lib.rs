//! ImpliSCAD's field tree: OpenSCAD's evaluated CSG tree as exact signed distances.
//!
//! - `geom`: points, boxes and affine maps (f64).
//! - `solid`: the tree (`Solid`, `Shape2`) and its evaluation, the double-precision
//!   reference every other evaluator (the GPU kernel, the mesher) is checked against.
//! - `lower`: from `isc_csg` calls to the tree.
//! - `write`: the tree back to canonical CSG text, the field file.

pub mod bounds;
pub mod geom;
pub mod inside;
pub mod lower;
pub mod mesh3;
pub mod solid;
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
