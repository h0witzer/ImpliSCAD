//! A mesh for export, read off the exact field: sparse dual contouring.
//!
//! The mesh is an export format, never the model. It is made at whatever cell size the
//! caller asks for, from the field alone:
//!
//! 1. **Cells near the surface**, by octree descent: a box whose center value exceeds its
//!    half diagonal holds no surface (the field is 1-Lipschitz), so only cells the surface
//!    can cross are visited.
//! 2. **One vertex per crossed cell**, placed by a quadric error function over the cell's
//!    edge crossings (found by bisection on the field, normals from its gradient). Where
//!    planes meet at an edge or corner the vertex lands on it, so a cube's edges come out
//!    sharp at any cell size; along a flat or curved surface the mass point decides.
//! 3. **One quad per crossed grid edge**, joining the vertices of the four cells around it.
//!    Every crossed edge gives exactly one quad and every vertex is shared by the quads of
//!    its cell's edges, so the mesh is closed by construction.

use std::collections::{HashMap, HashSet};
use std::io::Write;

use isc_field::geom::{Aabb, V3};
use isc_field::Solid;
use rayon::prelude::*;

#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub vertices: Vec<V3>,
    pub triangles: Vec<[u32; 3]>,
}

#[derive(Clone, Debug)]
pub struct Report {
    pub cell: f64,
    /// Cells the descent kept (the surface may cross them).
    pub cells: usize,
    /// Cells the surface does cross (one vertex each).
    pub crossed: usize,
    pub triangles: usize,
    pub seconds: f64,
}

type Ix = [i64; 3];

struct Grid<'a> {
    s: &'a Solid,
    lo: V3,
    h: f64,
}

impl Grid<'_> {
    fn at(&self, i: Ix) -> V3 {
        self.lo + V3::new(i[0] as f64, i[1] as f64, i[2] as f64) * self.h
    }
}

const CORNERS: [Ix; 8] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
/// A cell's 12 edges as pairs of corner numbers.
const EDGES: [(usize, usize); 12] = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)];

fn add(a: Ix, b: Ix) -> Ix {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Meshes the solid with cells of side `cell`.
pub fn mesh(s: &Solid, cell: f64) -> Result<(Mesh, Report), String> {
    let t0 = std::time::Instant::now();
    if !(cell > 0.0 && cell.is_finite()) {
        return Err(format!("cell size {cell} is not a positive number"));
    }
    let bb = s.bounds();
    if bb.is_empty() {
        return Ok((Mesh::default(), Report { cell, cells: 0, crossed: 0, triangles: 0, seconds: 0.0 }));
    }
    let size = bb.size();
    let dims = [size.x, size.y, size.z].map(|e| (e / cell).ceil() as i64 + 4);
    let cells_total: f64 = dims.iter().map(|&d| d as f64).product();
    if cells_total > 1e13 {
        return Err(format!("{} x {} x {} cells is more than the descent is built for; use a larger cell", dims[0], dims[1], dims[2]));
    }
    // The grid starts two cells below the box. Its nodes often land exactly on a model's
    // faces (an OpenSCAD model's sizes are round numbers); that is decided by the zero rule
    // and placed from the surface's own normals (`vertex`), so no offset is needed.
    let g = Grid { s, lo: bb.min - V3::new(2.0, 2.0, 2.0) * cell, h: cell };

    // 1. The descent, level by level, in parallel within each level.
    let mut side = 1i64;
    while side < *dims.iter().max().unwrap() {
        side *= 2;
    }
    let mut level: Vec<Ix> = vec![[0, 0, 0]];
    while side > 1 {
        let half = side / 2;
        level = level
            .par_iter()
            .flat_map_iter(|&b| CORNERS.iter().map(move |c| add(b, [c[0] * half, c[1] * half, c[2] * half])))
            .filter(|b| (0..3).all(|k| b[k] < dims[k]))
            .filter(|&b| {
                let c = g.at(b) + V3::new(1.0, 1.0, 1.0) * (half as f64 * cell / 2.0);
                g.s.sd(c).abs() <= half as f64 * cell * 3f64.sqrt() / 2.0
            })
            .collect();
        side = half;
    }
    let active = level;

    // Node values at the active cells' corners.
    let mut nodes: Vec<Ix> = active.iter().flat_map(|&c| CORNERS.iter().map(move |k| add(c, *k))).collect();
    nodes.par_sort_unstable();
    nodes.dedup();
    // Each node's side: the sign, and at an exact zero the zero rule (isc_field::zero), so
    // a face two parts share is not taken for surface.
    let sides: Vec<bool> = nodes.par_iter().map(|&n| g.s.inside(g.at(n))).collect();
    let mut side: HashMap<Ix, bool> = nodes.into_iter().zip(sides).collect();

    // 2. Vertices.
    let placed: Vec<(Ix, Option<V3>)> = active.par_iter().map(|&c| (c, vertex(&g, c, &|n| side.get(&n).copied().unwrap_or_else(|| g.s.inside(g.at(n)))))).collect();
    let mut index: HashMap<Ix, u32> = HashMap::new();
    let mut m = Mesh::default();
    for (c, v) in placed {
        if let Some(v) = v {
            index.insert(c, m.vertices.len() as u32);
            m.vertices.push(v);
        }
    }
    let crossed = m.vertices.len();

    // 3. Quads, one per crossed grid edge, found from every crossed cell's edges.
    let mut done: HashSet<(Ix, usize)> = HashSet::new();
    let crossed_cells: Vec<Ix> = index.keys().copied().collect();
    let node = |n: Ix, side: &mut HashMap<Ix, bool>| *side.entry(n).or_insert_with(|| g.s.inside(g.at(n)));
    for c in crossed_cells {
        for &(a, b) in &EDGES {
            let (n0, n1) = (add(c, CORNERS[a]), add(c, CORNERS[b]));
            let axis = (0..3).find(|&k| n0[k] != n1[k]).unwrap();
            if !done.insert((n0, axis)) {
                continue;
            }
            let (v0, v1) = (node(n0, &mut side), node(n1, &mut side));
            if v0 == v1 {
                continue;
            }
            let (ba, ca) = ((axis + 1) % 3, (axis + 2) % 3);
            let e = |k: usize| {
                let mut o = [0i64; 3];
                o[k] = -1;
                o
            };
            let (eb, ec) = (e(ba), e(ca));
            let ring = [n0, add(n0, eb), add(add(n0, eb), ec), add(n0, ec)];
            let mut q = [0u32; 4];
            for (k, &cell_ix) in ring.iter().enumerate() {
                q[k] = match index.get(&cell_ix) {
                    Some(&i) => i,
                    None => {
                        // A cell the descent dropped by rounding: place it now.
                        let v = vertex(&g, cell_ix, &|n| side.get(&n).copied().unwrap_or_else(|| g.s.inside(g.at(n)))).unwrap_or_else(|| g.at(cell_ix) + V3::new(0.5, 0.5, 0.5) * cell);
                        let i = m.vertices.len() as u32;
                        m.vertices.push(v);
                        index.insert(cell_ix, i);
                        i
                    }
                };
            }
            if !v0 {
                q.reverse();
            }
            // Split along the shorter diagonal.
            let (p0, p1, p2, p3) = (m.vertices[q[0] as usize], m.vertices[q[1] as usize], m.vertices[q[2] as usize], m.vertices[q[3] as usize]);
            if (p0 - p2).len() <= (p1 - p3).len() {
                m.triangles.push([q[0], q[1], q[2]]);
                m.triangles.push([q[0], q[2], q[3]]);
            } else {
                m.triangles.push([q[0], q[1], q[3]]);
                m.triangles.push([q[1], q[2], q[3]]);
            }
        }
    }
    let report = Report { cell, cells: active.len(), crossed, triangles: m.triangles.len(), seconds: t0.elapsed().as_secs_f64() };
    Ok((m, report))
}

/// The cell's vertex, or None when the surface does not cross its edges.
fn vertex(g: &Grid, c: Ix, side: &dyn Fn(Ix) -> bool) -> Option<V3> {
    let corner: [bool; 8] = std::array::from_fn(|k| side(add(c, CORNERS[k])));
    if corner.iter().all(|&v| v) || corner.iter().all(|&v| !v) {
        return None;
    }
    // Each crossing, and the planes through it the vertex should meet.
    let mut pts = Vec::new();
    let mut planes: Vec<(V3, V3)> = Vec::new();
    for &(a, b) in &EDGES {
        if corner[a] == corner[b] {
            continue;
        }
        let (pa0, pb0) = (g.at(add(c, CORNERS[a])), g.at(add(c, CORNERS[b])));
        let (pin, pout) = if corner[a] { (pa0, pb0) } else { (pb0, pa0) };
        // An inside node exactly on the surface is the crossing itself.
        let p = if g.s.sd(pin) == 0.0 {
            pin
        } else {
            let (mut lo, mut hi) = (pin, pout);
            let mut on = None;
            for _ in 0..40 {
                let mid = (lo + hi) * 0.5;
                let (v, inside) = g.s.side(mid);
                if inside {
                    if v == 0.0 {
                        on = Some(mid);
                        break;
                    }
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            on.unwrap_or((lo + hi) * 0.5)
        };
        pts.push(p);
        // Exactly on the surface, the surface's own normals: every face's at an edge or a
        // corner, where a difference across it would blend them. Elsewhere, the gradient.
        let exact = g.s.surface_normals(p);
        if exact.is_empty() {
            planes.push((p, g.s.normal(p, g.h * 1e-4)));
        } else {
            for n in exact {
                planes.push((p, n));
            }
        }
    }
    let mass = pts.iter().fold(V3::ZERO, |a, &p| a + p) * (1.0 / pts.len() as f64);
    // Minimize sum (n . (x - p))^2 + lambda |x - x_k|^2, re-centered on the last answer
    // a few times: planes that meet are met exactly, while directions no plane fixes stay
    // at the mass point.
    let lambda = 0.02 * pts.len() as f64;
    let mut x = mass;
    for _ in 0..8 {
        let mut a = [[0.0; 3]; 3];
        let mut b = [0.0; 3];
        for (p, n) in &planes {
            let nv = [n.x, n.y, n.z];
            let d = n.dot(*p);
            for i in 0..3 {
                for j in 0..3 {
                    a[i][j] += nv[i] * nv[j];
                }
                b[i] += nv[i] * d;
            }
        }
        for i in 0..3 {
            a[i][i] += lambda;
            b[i] += lambda * x.get(i);
        }
        x = solve3(a, b);
    }
    let lo = g.at(c);
    let hi = lo + V3::new(g.h, g.h, g.h);
    Some(x.max(lo).min(hi))
}

fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> V3 {
    let det = |m: [[f64; 3]; 3]| m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let d = det(a);
    let col = |k: usize| {
        let mut m = a;
        for i in 0..3 {
            m[i][k] = b[i];
        }
        det(m) / d
    };
    V3::new(col(0), col(1), col(2))
}

impl Mesh {
    /// The enclosed volume (divergence theorem).
    pub fn volume(&self) -> f64 {
        self.triangles.iter().map(|t| {
            let [a, b, c] = t.map(|i| self.vertices[i as usize]);
            a.dot(b.cross(c)) / 6.0
        }).sum()
    }

    /// Directed edges with no opposite: zero for a closed, consistently oriented mesh.
    pub fn open_edges(&self) -> usize {
        let mut count: HashMap<(u32, u32), i64> = HashMap::new();
        for t in &self.triangles {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *count.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
            }
        }
        count.values().map(|v| v.unsigned_abs() as usize).sum()
    }

    pub fn bounds(&self) -> Aabb {
        self.vertices.iter().fold(Aabb::EMPTY, |b, &p| b.add_point(p))
    }

    /// Binary STL.
    pub fn write_stl(&self, out: &mut impl Write, header: &str) -> std::io::Result<()> {
        let mut h = [0u8; 80];
        for (d, s) in h.iter_mut().zip(header.bytes()) {
            *d = s;
        }
        out.write_all(&h)?;
        out.write_all(&(self.triangles.len() as u32).to_le_bytes())?;
        for t in &self.triangles {
            let [a, b, c] = t.map(|i| self.vertices[i as usize]);
            let n = (b - a).cross(c - a).unit();
            for v in [n, a, b, c] {
                for x in [v.x, v.y, v.z] {
                    out.write_all(&(x as f32).to_le_bytes())?;
                }
            }
            out.write_all(&[0, 0])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use isc_field::Options;

    fn solid(src: &str) -> Solid {
        isc_field::read(src, &Options::default()).unwrap().solid
    }

    #[test]
    fn cube_is_sharp_and_closed() {
        // A grid that does not line up with the faces.
        let s = solid("multmatrix([[1, 0, 0, 0.137], [0, 1, 0, -0.29], [0, 0, 1, 0.051], [0, 0, 0, 1]]) cube(size = [10, 7, 3]);");
        let (m, r) = mesh(&s, 0.7).unwrap();
        assert_eq!(m.open_edges(), 0);
        let v = m.volume();
        assert!((v - 210.0).abs() < 1e-6, "volume {v}");
        let b = m.bounds();
        assert!((b.min - V3::new(0.137, -0.29, 0.051)).len() < 1e-7, "{b:?}");
        assert!(r.crossed > 0);
    }

    #[test]
    fn sphere_volume() {
        let s = solid("sphere(r = 10);");
        let (m, _) = mesh(&s, 0.5).unwrap();
        assert_eq!(m.open_edges(), 0);
        let exact = 4.0 / 3.0 * std::f64::consts::PI * 1000.0;
        assert!((m.volume() - exact).abs() / exact < 2e-3, "{} vs {exact}", m.volume());
    }

    /// Faces two parts share must not come out as surface. The grid starts a whole number
    /// of cells from these faces, so its nodes land exactly on them and the zero rule
    /// decides them.
    #[test]
    fn shared_faces_leave_no_sheets() {
        let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
        // Two blocks face to face at x = 10: one 20 x 10 x 10 block.
        let touching = solid("union() { cube(size = 10); multmatrix([[1, 0, 0, 10], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) cube(size = 10); }");
        // A step: a low block (top at 5) beside a tall one, with a square hole through the
        // low block cut flush with its top and bottom.
        let flush = solid("difference() { union() { cube(size = [10, 10, 5]); multmatrix([[1, 0, 0, 10], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) cube(size = [5, 10, 10]); } multmatrix([[1, 0, 0, 3], [0, 1, 0, 3], [0, 0, 1, 0], [0, 0, 0, 1]]) cube(size = [4, 4, 5]); }");
        // Two blocks face to face, intersected: nothing.
        let meeting = solid("intersection() { cube(size = 10); multmatrix([[1, 0, 0, 10], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) cube(size = 10); }");
        assert!(touching.inside(V3::new(10.0, 5.0, 5.0)) && !flush.inside(V3::new(5.0, 5.0, 5.0)));
        for cell in [0.5, 0.25] {
            let (m, _) = mesh(&touching, cell).unwrap();
            assert_eq!(m.open_edges(), 0);
            assert!((m.volume() - 2000.0).abs() < 1e-9, "touching at {cell}: {}", m.volume());
            let sheet = m.triangles.iter().filter(|t| t.iter().all(|&i| {
                let v = m.vertices[i as usize];
                near(v.x, 10.0) && v.y > 0.5 && v.y < 9.5 && v.z > 0.5 && v.z < 9.5
            })).count();
            assert_eq!(sheet, 0, "touching at {cell}: a sheet of {sheet} triangles at the shared face");

            let (m, _) = mesh(&flush, cell).unwrap();
            assert_eq!(m.open_edges(), 0);
            let volume = 10.0 * 10.0 * 5.0 + 5.0 * 10.0 * 10.0 - 16.0 * 5.0;
            assert!((m.volume() - volume).abs() < 1e-9, "flush at {cell}: {} vs {volume}", m.volume());
            let skin = m.triangles.iter().filter(|t| t.iter().all(|&i| {
                let v = m.vertices[i as usize];
                (near(v.z, 5.0) || near(v.z, 0.0)) && (v.x - 5.0).abs() < 1.5 && (v.y - 5.0).abs() < 1.5
            })).count();
            assert_eq!(skin, 0, "flush at {cell}: a skin of {skin} triangles over the hole");

            let (m, _) = mesh(&meeting, cell).unwrap();
            assert_eq!(m.triangles.len(), 0, "meeting at {cell}: {} triangles", m.triangles.len());
        }
    }

    /// With the grid's nodes on every face, edge and corner of a box, every vertex lies on
    /// its surface and the corners come out exactly.
    #[test]
    fn grid_on_the_faces_is_exact() {
        let s = solid("cube(size = [10, 7, 3]);");
        for cell in [0.5, 0.25, 1.0] {
            let (m, _) = mesh(&s, cell).unwrap();
            assert_eq!(m.open_edges(), 0);
            let worst = m.vertices.iter().map(|&v| s.sd(v).abs()).fold(0.0, f64::max);
            assert!(worst <= 1e-12, "at {cell}: a vertex {worst} off the surface");
            let b = m.bounds();
            // The corners to rounding in the vertex solve (one unit in the last place).
            assert!((b.min - V3::ZERO).len() <= 1e-12 && (b.max - V3::new(10.0, 7.0, 3.0)).len() <= 1e-12, "at {cell}: {b:?}");
            assert!((m.volume() - 210.0).abs() < 1e-9, "at {cell}: {}", m.volume());
        }
    }

    #[test]
    fn plate_with_holes() {
        let mut src = String::from("difference() { cube(size = [40, 30, 4]);\n");
        for i in 0..8 {
            for j in 0..6 {
                src += &format!("multmatrix([[1, 0, 0, {}], [0, 1, 0, {}], [0, 0, 1, -1], [0, 0, 0, 1]]) cylinder(h = 6, r = 1.5);\n", 2.5 + 5.0 * i as f64, 2.5 + 5.0 * j as f64);
            }
        }
        src += "}";
        let s = solid(&src);
        let (m, _) = mesh(&s, 0.25).unwrap();
        assert_eq!(m.open_edges(), 0);
        let exact = 40.0 * 30.0 * 4.0 - 48.0 * std::f64::consts::PI * 1.5 * 1.5 * 4.0;
        assert!((m.volume() - exact).abs() / exact < 2e-3, "{} vs {exact}", m.volume());
    }
}
