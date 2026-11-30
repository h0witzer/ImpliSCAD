//! Tapes made for a region (M2 step 2, docs/ROADMAP.md).
//!
//! **The window.** A cache stores each node's value clamped to [-w, w]. A region's tape may
//! therefore change any value beyond the window, as long as it stays beyond it on the same
//! side; inside the window it must give the full tape's value to the bit.
//!
//! **Bounds.** Every instruction is a field of the model's own kind, 1-Lipschitz, so its
//! value at the region's center, plus or minus the region's half diagonal, bounds it over
//! the region (Keeter's "gradients are the new intervals"); a min, max or negation also
//! takes the bounds its operands give, when tighter. One evaluation at the center bounds
//! every instruction at once.
//!
//! **Fates** (the forward pass; Pribadi's `is_t`, `is_f` and `link`):
//! - *above*: at or above w all through the region, so replaceable by +inf; *below*
//!   likewise. min, max and negation are monotone and `extrude` is monotone in each
//!   operand, so a replaced value moves the model's value only where it is beyond the
//!   window, on the same side.
//! - *same as j*: equal to instruction j inside the window. `min(a, b)` is a where a's
//!   bound lies wholly at or below b's (exactly a), and b where a is above (they differ only
//!   where both are at or above w); max likewise. `extrude(d, s)` is s where d is below:
//!   with d <= -w it is exactly s where s >= d, and where s < d both are below -w. A
//!   partial revolve's `sector(a, b, side)` is a where its side's bound lies at or below
//!   zero all through the region, b where above (it is monotone in a and b, and a side
//!   settled beyond the window keeps its sign).
//!
//! **The backward pass** keeps what the root still reads, in the original order (so the
//! last instruction is the root), operands renumbered. A region whose root settles is all
//! air or all material.

use isc_field::geom::V3;
use isc_field::solid::extrude;

use isc_field::solid::Shape2;

use crate::{Kind, Lift, Op, Tape};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Fate {
    Live,
    Above,
    Below,
    /// Equal to this (live) instruction inside the window.
    Same(u32),
}

/// What a region makes of a tape.
#[derive(Clone, Debug, PartialEq)]
pub enum Special {
    /// At or above the window all through the region.
    Above,
    /// At or below its negative.
    Below,
    /// The instructions the region needs.
    Ops(Vec<Op>),
}

/// Scratch reused across regions (one per thread).
#[derive(Default)]
pub struct Scratch {
    val: Vec<f64>,
    /// How far each value may be from the exact one (a hull read only as far as the
    /// region needs: `Shape::read_within`); infinite where only its side is known.
    err: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    fate: Vec<Fate>,
    need: Vec<bool>,
    at: Vec<u32>,
}

impl Tape {
    /// `ops` (this tape's, or one specialized from it) for the region of this center and
    /// half diagonal, where values beyond `window` may change on their own side.
    pub fn specialize(&self, ops: &[Op], center: V3, radius: f64, window: f64, s: &mut Scratch) -> Special {
        let n = ops.len();
        if n == 0 {
            return Special::Above;
        }
        s.val.clear();
        s.err.clear();
        s.lo.clear();
        s.hi.clear();
        s.fate.clear();
        // Rounding in the center's value and in node positions: a hair more radius.
        let r = radius * (1.0 + 1e-9) + 1e-12 * center.abs().max_comp().max(radius);
        let to = |f: &[Fate], x: u32| match f[x as usize] {
            Fate::Live => Fate::Same(x),
            other => other,
        };
        for op in ops {
            // Every operation above the shapes is 1-Lipschitz in each operand, so a value's
            // error is at most its operands' largest.
            let e = match *op {
                Op::Const(_) | Op::Shape(_) | Op::Half(..) => 0.0,
                Op::Min(a, b) | Op::Max(a, b) | Op::Extrude(a, b) => s.err[a as usize].max(s.err[b as usize]),
                Op::Neg(a) => s.err[a as usize],
                Op::Sector(a, b, w) => s.err[a as usize].max(s.err[b as usize]).max(s.err[w as usize]),
            };
            let (v, mut lo, mut hi, e) = match *op {
                Op::Const(c) => (c, c, c, 0.0),
                Op::Shape(k) => {
                    // A hull is read only as well as the region needs: to a thousandth of
                    // its radius, and only until it is beyond the radius and the window.
                    let (v, e) = self.shapes[k as usize].read_within(center, 1e-3 * r, r + window);
                    if e.is_infinite() {
                        if v > 0.0 {
                            (v, v - r, f64::INFINITY, e)
                        } else {
                            (v, f64::NEG_INFINITY, v + r, e)
                        }
                    } else {
                        (v, v - r - e, v + r + e, e)
                    }
                }
                Op::Half(_, h) => {
                    let v = crate::half(h, center);
                    (v, v - r, v + r, 0.0)
                }
                Op::Min(a, b) => {
                    let (a, b) = (a as usize, b as usize);
                    (s.val[a].min(s.val[b]), s.lo[a].min(s.lo[b]), s.hi[a].min(s.hi[b]), e)
                }
                Op::Max(a, b) => {
                    let (a, b) = (a as usize, b as usize);
                    (s.val[a].max(s.val[b]), s.lo[a].max(s.lo[b]), s.hi[a].max(s.hi[b]), e)
                }
                Op::Neg(a) => (-s.val[a as usize], -s.hi[a as usize], -s.lo[a as usize], e),
                Op::Extrude(d, w) => {
                    let (d, w) = (d as usize, w as usize);
                    // extrude(d, w) >= max(d, w).
                    (extrude(s.val[d], s.val[w]), s.lo[d].max(s.lo[w]), f64::INFINITY, e)
                }
                Op::Sector(a, b, w) => {
                    let (a, b, w) = (a as usize, b as usize, w as usize);
                    let v = if s.val[w] <= 0.0 { s.val[a] } else { s.val[b] };
                    // Wholly in the wedge it is a, wholly outside b, else either.
                    if s.hi[w] <= 0.0 {
                        (v, s.lo[a], s.hi[a], e)
                    } else if s.lo[w] > 0.0 {
                        (v, s.lo[b], s.hi[b], e)
                    } else {
                        (v, s.lo[a].min(s.lo[b]), s.hi[a].max(s.hi[b]), e)
                    }
                }
            };
            if v.is_finite() && !matches!(op, Op::Const(_)) {
                lo = lo.max(v - r - e);
                hi = hi.min(v + r + e);
            }
            let fate = if lo >= window {
                Fate::Above
            } else if hi <= -window {
                Fate::Below
            } else {
                match *op {
                    Op::Min(a, b) => {
                        let (fa, fb) = (s.fate[a as usize], s.fate[b as usize]);
                        if fa == Fate::Above {
                            to(&s.fate, b)
                        } else if fb == Fate::Above || s.hi[a as usize] <= s.lo[b as usize] {
                            to(&s.fate, a)
                        } else if s.hi[b as usize] <= s.lo[a as usize] {
                            to(&s.fate, b)
                        } else {
                            Fate::Live
                        }
                    }
                    Op::Max(a, b) => {
                        let (fa, fb) = (s.fate[a as usize], s.fate[b as usize]);
                        if fa == Fate::Below {
                            to(&s.fate, b)
                        } else if fb == Fate::Below || s.lo[a as usize] >= s.hi[b as usize] {
                            to(&s.fate, a)
                        } else if s.lo[b as usize] >= s.hi[a as usize] {
                            to(&s.fate, b)
                        } else {
                            Fate::Live
                        }
                    }
                    Op::Extrude(d, w) => {
                        if s.fate[d as usize] == Fate::Below {
                            to(&s.fate, w)
                        } else if s.fate[w as usize] == Fate::Below {
                            to(&s.fate, d)
                        } else {
                            Fate::Live
                        }
                    }
                    // The wedge's side settled to one sign all through the region: one
                    // branch, everywhere.
                    Op::Sector(a, b, w) => {
                        if s.hi[w as usize] <= 0.0 || s.fate[w as usize] == Fate::Below {
                            to(&s.fate, a)
                        } else if s.lo[w as usize] > 0.0 || s.fate[w as usize] == Fate::Above {
                            to(&s.fate, b)
                        } else {
                            Fate::Live
                        }
                    }
                    _ => Fate::Live,
                }
            };
            s.val.push(v);
            s.err.push(e);
            s.lo.push(lo);
            s.hi.push(hi);
            s.fate.push(fate);
        }
        let root = match s.fate[n - 1] {
            Fate::Above => return Special::Above,
            Fate::Below => return Special::Below,
            Fate::Live => n - 1,
            Fate::Same(j) => j as usize,
        };

        // Backward: what the root reads.
        s.need.clear();
        s.need.resize(n, false);
        s.need[root] = true;
        let rep = |f: &[Fate], x: u32| match f[x as usize] {
            Fate::Same(j) => j as usize,
            _ => x as usize,
        };
        for i in (0..=root).rev() {
            if !s.need[i] {
                continue;
            }
            match ops[i] {
                Op::Min(a, b) | Op::Max(a, b) | Op::Extrude(a, b) => {
                    let (a, b) = (rep(&s.fate, a), rep(&s.fate, b));
                    s.need[a] = true;
                    s.need[b] = true;
                }
                Op::Neg(a) => {
                    let a = rep(&s.fate, a);
                    s.need[a] = true;
                }
                Op::Sector(a, b, w) => {
                    for x in [a, b, w] {
                        let x = rep(&s.fate, x);
                        s.need[x] = true;
                    }
                }
                _ => {}
            }
        }
        // Forward: write them out, operands renumbered. An operand that settled (a live
        // instruction can still read one, e.g. a negation's) becomes a constant.
        s.at.clear();
        s.at.resize(n, u32::MAX);
        let mut out: Vec<Op> = Vec::new();
        for (i, op) in ops.iter().enumerate().take(root + 1) {
            if !s.need[i] {
                continue;
            }
            let arg = |x: u32, out: &mut Vec<Op>| -> u32 {
                match s.fate[x as usize] {
                    Fate::Above | Fate::Below => {
                        out.push(Op::Const(if s.fate[x as usize] == Fate::Above { f64::INFINITY } else { f64::NEG_INFINITY }));
                        (out.len() - 1) as u32
                    }
                    Fate::Same(j) => s.at[j as usize],
                    Fate::Live => s.at[x as usize],
                }
            };
            let op = match *op {
                Op::Min(a, b) => {
                    let (a, b) = (arg(a, &mut out), arg(b, &mut out));
                    Op::Min(a, b)
                }
                Op::Max(a, b) => {
                    let (a, b) = (arg(a, &mut out), arg(b, &mut out));
                    Op::Max(a, b)
                }
                Op::Extrude(a, b) => {
                    let (a, b) = (arg(a, &mut out), arg(b, &mut out));
                    Op::Extrude(a, b)
                }
                Op::Neg(a) => Op::Neg(arg(a, &mut out)),
                Op::Sector(a, b, w) => {
                    let (a, b, w) = (arg(a, &mut out), arg(b, &mut out), arg(w, &mut out));
                    Op::Sector(a, b, w)
                }
                other => other,
            };
            out.push(op);
            s.at[i] = (out.len() - 1) as u32;
        }
        Special::Ops(out)
    }

    /// Whether a point where `ops` read exactly zero (its values left in `regs` by
    /// `eval_ops`) is in the solid, when exactly one shape reads zero there and that shape is
    /// a primitive of nonzero size under an invertible map; None otherwise, for the full zero
    /// rule (`Solid::inside`).
    ///
    /// Why: every other shape reads nonzero there, so near p each min, max, negation and
    /// extrude above the zero shape either passes its value through (possibly negated) or
    /// takes a constant; the root reads zero, so none takes a constant, and near p the root
    /// is plus or minus the one shape's value. Such a shape has interior right beside its
    /// surface, so some direction from p leads into material: the zero rule puts p inside,
    /// as its own notes say ("the surface itself belongs to the solid"). Edges, faces placed
    /// together, flush cuts (two shapes at zero), polygons, meshes and revolves (whose
    /// interior may lie off the axis's side) go to the full rule. A partial revolve's choice
    /// passes one operand through near p where its wedge's side is not zero; where the side
    /// is zero, that shape reads zero too, and the point goes to the full rule.
    ///
    /// A hull's half-space (`Op::Half`) counts as such a shape: material lies on one side of
    /// its plane; so does a hull (or a Minkowski sum) with an interior, being convex.
    ///
    /// A union's box terms are not counted. A term is `max(operand, box)` and the box holds
    /// the operand. Where the operand reads zero too, every direction into the operand's
    /// material enters the box's and every direction out of the box leaves the operand, so
    /// the term's directions into and out of material (zero.rs) are the operand's own; where
    /// the operand reads above zero, the term is the operand near p (and it cannot read below
    /// zero on its box's surface). Either way the box changes nothing at p.
    pub fn lone_zero(&self, ops: &[Op], regs: &[f64]) -> Option<bool> {
        // The zero shape's number, or u32::MAX for a half-space.
        let mut zero = None;
        for (i, op) in ops.iter().enumerate() {
            let k = match *op {
                Op::Shape(k) if !self.shapes[k as usize].bounding => k,
                Op::Half(..) => u32::MAX,
                _ => continue,
            };
            if regs[i] == 0.0 {
                if zero.is_some() {
                    return None;
                }
                zero = Some(k);
            }
        }
        if zero? == u32::MAX {
            return Some(true);
        }
        let s = &self.shapes[zero? as usize];
        let solid = match &s.kind {
            Kind::Sphere { r } => *r > 0.0,
            Kind::Cuboid { half } => half.x > 0.0 && half.y > 0.0 && half.z > 0.0,
            Kind::Frustum { h, r1, r2 } => *h > 0.0 && r1.max(*r2) > 0.0,
            Kind::RoundCone { h, r1, r2 } => *h > 0.0 && r1.max(*r2) > 0.0,
            Kind::Slab { h } => *h > 0.0,
            Kind::Plane { lift: Lift::Xy, map2, shape, .. } => {
                map2.det() != 0.0
                    && match &**shape {
                        Shape2::Circle { r } => *r > 0.0,
                        Shape2::Rect { half } => half.x > 0.0 && half.y > 0.0,
                        Shape2::Hull(h) => h.convex.interior,
                        _ => false,
                    }
            }
            // A hull or Minkowski sum with an interior: convex, so material lies beside every
            // point of its surface.
            Kind::Hull(c) => c.interior,
            _ => false,
        };
        (solid && s.map.det() != 0.0 && s.div > 0.0).then_some(true)
    }

    /// The value at p of `ops` (this tape's, or one specialized from it).
    pub fn eval_ops(&self, ops: &[Op], p: V3, regs: &mut Vec<f64>) -> f64 {
        self.eval_ops_within(ops, p, regs, 0.0, f64::INFINITY)
    }

    /// The same for a reader that needs the value only to `tol` and within `band` of zero
    /// (`Shape::sd_within`). min, max, negation and extrusion are monotone and 1-Lipschitz
    /// in each operand, so the result is within `tol` of the exact one where that is within
    /// `band`, and beyond `band` on the same side where that is.
    ///
    /// A hull's aspect (`Tape::hull_aspects`) is read in its place, proven to within the
    /// same `tol`: so where the aspect reads more than `tol` from zero the hull reads on the
    /// same side, and within it the hull itself is read, whose sign is proven. The aspects
    /// never move the surface.
    pub fn eval_ops_within(&self, ops: &[Op], p: V3, regs: &mut Vec<f64>, tol: f64, band: f64) -> f64 {
        regs.clear();
        let hull = |k: u32, v: f64| if v.abs() <= tol { self.shapes[k as usize].sd_within(p, tol, band) } else { v };
        for op in ops {
            let v = match *op {
                Op::Const(c) => c,
                Op::Shape(k) => {
                    let v = self.shapes[k as usize].sd_within(p, tol, band);
                    match self.aspect_of.get(k as usize) {
                        Some(&h) if h != u32::MAX => hull(h, v),
                        _ => v,
                    }
                }
                Op::Half(k, h) => hull(k, crate::half(h, p)),
                Op::Min(a, b) => regs[a as usize].min(regs[b as usize]),
                Op::Max(a, b) => regs[a as usize].max(regs[b as usize]),
                Op::Neg(a) => -regs[a as usize],
                Op::Extrude(d, w) => extrude(regs[d as usize], regs[w as usize]),
                Op::Sector(a, b, w) => {
                    if regs[w as usize] <= 0.0 {
                        regs[a as usize]
                    } else {
                        regs[b as usize]
                    }
                }
            };
            regs.push(v);
        }
        regs.last().copied().unwrap_or(f64::INFINITY)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use isc_field::geom::Aabb;
    use rayon::prelude::*;

    fn rng(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed | 1;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// Regions of many sizes through the model's box, each specialized from its parent's
    /// tape (as the cache descends): inside every region the specialized tape gives the full
    /// tape's value clamped to the window, to the bit, and settled regions are wholly on
    /// their side. Returns (regions, settled, instructions read summed over live regions).
    fn holds(src: &str) -> (usize, usize, usize) {
        holds_with(&isc_field::read(src, &isc_field::Options::default()).unwrap().solid)
    }

    fn holds_with(s: &isc_field::Solid) -> (usize, usize, usize) {
        let t = Tape::new(s);
        let bb = s.bounds().grow(s.bounds().size().len() * 0.05);
        let side = bb.size().max_comp();
        let results: Vec<(usize, usize, usize)> = (0..64u64)
            .into_par_iter()
            .map(|seed| {
                let mut next = rng(0x9e37_79b9_7f4a_7c15 ^ (seed * 0x1234_5678_9abc));
                let mut sc = Scratch::default();
                let mut regs = Vec::new();
                let window = side * 10f64.powf(-1.0 - 2.0 * next());
                // A chain of nested regions, each half the last, about a random point.
                let p = bb.min + V3::new(next() * bb.size().x, next() * bb.size().y, next() * bb.size().z);
                let mut ops = t.ops.clone();
                let (mut regions, mut settled, mut read) = (0, 0, 0);
                let mut half = side;
                while half > window * 0.05 {
                    let c = p + V3::new((next() - 0.5) * half, (next() - 0.5) * half, (next() - 0.5) * half);
                    let region = Aabb::new(c - V3::new(half, half, half), c + V3::new(half, half, half));
                    let sp = t.specialize(&ops, c, half * 3f64.sqrt(), window, &mut sc);
                    regions += 1;
                    let mut next2 = rng(seed + regions as u64);
                    for _ in 0..400 {
                        let q = region.min + V3::new(next2() * 2.0 * half, next2() * 2.0 * half, next2() * 2.0 * half);
                        let full = t.eval(q).clamp(-window, window);
                        match &sp {
                            Special::Above => assert!(full >= window, "{q:?} settled above reads {full}"),
                            Special::Below => assert!(full <= -window, "{q:?} settled below reads {full}"),
                            Special::Ops(o) => {
                                let got = t.eval_ops(o, q, &mut regs).clamp(-window, window);
                                assert_eq!(full.to_bits(), got.to_bits(), "at {q:?} (region {half} about {c:?}, window {window}): full {full}, specialized {got}");
                            }
                        }
                    }
                    match sp {
                        Special::Ops(o) => {
                            read += o.len();
                            ops = o;
                        }
                        _ => {
                            settled += 1;
                            break;
                        }
                    }
                    half *= 0.5;
                }
                (regions, settled, read)
            })
            .collect();
        results.iter().fold((0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
    }

    #[test]
    fn every_node_kind() {
        let (regions, settled, _) = holds(
            "difference() {
                cube(size = [10, 8, 6], center = false);
                multmatrix([[0.6, -0.8, 0, 5], [0.8, 0.6, 0, 4], [0, 0, 1, -1], [0, 0, 0, 1]]) {
                    cylinder($fn = 6, h = 8, r1 = 2, r2 = 2, center = false);
                    cylinder(h = 8, r1 = 2, r2 = 1, center = false);
                    sphere($fn = 5, r = 1.5);
                    sphere(r = 1);
                    cube(size = 1);
                }
                intersection() { sphere(r = 3); cube(size = 4, center = true); }
                multmatrix([[2, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0.5, 0], [0, 0, 0, 1]]) sphere(r = 1);
                rotate_extrude() { polygon(points = [[0, 0], [3, 0], [0, 4]]); }
                linear_extrude(height = 2) { difference() { circle(r = 3); square(size = [1, 1]); union() { circle(r = 0.2); multmatrix([[1, 0, 0, 2], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) square(0.1); } } }
                polyhedron(points = [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]], faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]);
            }",
        );
        assert!(regions > 64 && settled > 0, "{regions} regions, {settled} settled");
    }

    /// Where the shortcut answers, it answers as the full zero rule does: on grids whose
    /// nodes lie on the models' faces (exact zeros), read from the whole tape.
    #[test]
    fn lone_zero_is_the_zero_rule() {
        let mut answered = 0;
        for f in ["bracket.csg", "holes-1000.csg"] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures").join(f);
            let s = isc_field::read(&std::fs::read_to_string(&path).unwrap(), &isc_field::Options::default()).unwrap().solid;
            let t = Tape::new(&s);
            let b = s.bounds();
            let h = 0.5;
            {
                let n = |x: f64| ((x / h).ceil() as i64) + 3;
                let (nx, ny, nz) = (n(b.size().x), n(b.size().y), n(b.size().z));
                let found: Vec<usize> = (0..nx * ny)
                    .into_par_iter()
                    .map_init(Vec::new, |regs, ij| {
                        let mut got = 0;
                        for k in 0..nz {
                            let p = b.min + V3::new(h * (ij % nx) as f64, h * (ij / nx) as f64, h * k as f64) - V3::new(h, h, h);
                            if t.eval_ops(&t.ops, p, regs) != 0.0 {
                                continue;
                            }
                            if let Some(inside) = t.lone_zero(&t.ops, regs) {
                                assert_eq!(inside, s.inside(p), "{f} at {p:?}");
                                got += 1;
                            }
                        }
                        got
                    })
                    .collect();
                answered += found.iter().sum::<usize>();
            }
        }
        assert!(answered > 1000, "only {answered} face nodes answered");
    }

    /// Springs and helical sweeps: their regions' tapes hold too, and some settle.
    #[test]
    fn helices() {
        let (regions, settled, _) = holds_with(&isc_field::helix::specimen_solid());
        assert!(regions > 64 && settled > 0, "{regions} regions, {settled} settled");
    }

    /// Twisted, scaled and partial sweeps: their regions' tapes hold too, and some settle.
    #[test]
    fn sweeps() {
        let (regions, settled, _) = holds_with(&isc_field::sweep::specimen_solid());
        assert!(regions > 64 && settled > 0, "{regions} regions, {settled} settled");
    }

    #[test]
    fn fixtures() {
        for f in ["bracket.csg", "holes-1000.csg"] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures").join(f);
            let (regions, settled, _) = holds(&std::fs::read_to_string(&path).unwrap());
            assert!(regions > 64 && settled > 0, "{f}: {regions} regions, {settled} settled");
        }
    }
}
