//! Where the cache's values come from.
//!
//! The cache asks a `FieldSource` for the field at its boxes' centers (few, on the CPU) and
//! at its bricks' nodes (many, batched). ImplicitCAM's part cache reads its exact B-rep
//! evaluator through candidate lists; an ImpliSCAD model is read through its generated
//! kernel, with the double-precision reference behind it.

use isc_field::geom::{Aabb, V3};
use isc_field::Solid;
use rayon::prelude::*;

/// A field the cache can draw: 1-Lipschitz, never larger than the distance, negative inside.
pub trait FieldSource: Sync {
    /// A box holding the solid.
    fn bounds(&self) -> Aabb;
    /// The field at p, double precision.
    fn sd(&self, p: V3) -> f64;
    /// Whether p is material, exact zeros included (isc_field::zero).
    fn inside(&self, p: V3) -> bool;
    /// The field at many points: its sign right wherever it decides anything, its size to
    /// the source's precision. On the CPU unless the source has better.
    fn read(&self, pts: &[V3]) -> Vec<f64> {
        pts.par_iter().map(|&p| self.sd(p)).collect()
    }
    /// The field as a tape, when the source has one: the cache then carries a tape made
    /// for each box down its descent and reads each brick from its own (M2).
    fn tape(&self) -> Option<&isc_tape::Tape> {
        None
    }
    /// The GPU that reads bricks from their tapes, when the source has one, and below what
    /// value its reads are read again in double precision (M2 step 3).
    fn gpu_bake(&self) -> Option<(&crate::bake::GpuBake, f64)> {
        None
    }
}

/// How a model's bricks are read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Read {
    /// From their tapes on the GPU (M2), on the CPU where there is none.
    Gpu,
    /// From their tapes on the CPU.
    Cpu,
    /// Point by point through the generated kernel (the path before M2, to compare).
    Kernel,
}

/// An ImpliSCAD model: its field tree, and its generated kernel when there is a GPU.
pub struct Model {
    pub solid: Solid,
    tape: Option<isc_tape::Tape>,
    bake: Option<crate::bake::GpuBake>,
    kernel: Option<isc_gpu::Kernel>,
    /// Below this, a value the kernel reads is read again in double precision: the kernel
    /// is single precision in the model's coordinates, and its error against the reference
    /// (`impliscad gpu-check`) has measured about 5e-8 of the model's size.
    resolve: f64,
    pub adapter: Option<String>,
}

impl Model {
    /// The model, read through its tape (M2); with `kernel`, read point by point through its
    /// generated GPU kernel instead when a GPU is there (the path before M2, kept to compare
    /// against until M2 step 3 replaces it).
    pub fn new(solid: Solid, read: Read) -> Model {
        let b = solid.bounds();
        let scale = if b.is_empty() { 1.0 } else { b.size().len().max(b.min.abs().max(b.max.abs()).len()) };
        let kernel = if read == Read::Kernel { isc_gpu::Kernel::new(&solid).ok() } else { None };
        let tape = (kernel.is_none()).then(|| isc_tape::Tape::new(&solid));
        let bake = match (&tape, read) {
            (Some(t), Read::Gpu) => crate::bake::GpuBake::new(t).ok(),
            _ => None,
        };
        let adapter = kernel.as_ref().map(|k| k.adapter.clone()).or_else(|| bake.as_ref().map(|k| k.adapter.clone()));
        Model { solid, tape, bake, kernel, resolve: scale * 1e-6, adapter }
    }
}

impl Model {
    /// Below this, a value read in single precision is read again in double.
    pub fn resolve(&self) -> f64 {
        self.resolve
    }
}

impl FieldSource for Model {
    fn bounds(&self) -> Aabb {
        self.solid.bounds()
    }

    fn sd(&self, p: V3) -> f64 {
        self.solid.sd(p)
    }

    fn inside(&self, p: V3) -> bool {
        self.solid.inside(p)
    }

    fn tape(&self) -> Option<&isc_tape::Tape> {
        self.tape.as_ref()
    }

    fn gpu_bake(&self) -> Option<(&crate::bake::GpuBake, f64)> {
        self.bake.as_ref().map(|b| (b, self.resolve))
    }

    fn read(&self, pts: &[V3]) -> Vec<f64> {
        let Some(k) = &self.kernel else {
            return pts.par_iter().map(|&p| self.solid.sd(p)).collect();
        };
        match k.values(pts) {
            Ok(v) => v
                .par_iter()
                .zip(pts)
                .map(|(&g, &p)| {
                    let g = g as f64;
                    // Near the surface the sign matters, and the kernel's rounding could have
                    // it wrong: read those again in double precision.
                    if g.abs() <= self.resolve || !g.is_finite() {
                        self.solid.sd(p)
                    } else {
                        g
                    }
                })
                .collect(),
            Err(_) => pts.par_iter().map(|&p| self.solid.sd(p)).collect(),
        }
    }
}
