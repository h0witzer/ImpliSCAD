//! A picture of the field, ray-cast on the CPU from the exact values: no mesh, no cache.
//!
//! Each ray steps by the field's value, which is safe because the field is 1-Lipschitz
//! and never larger than the distance, and stops within a fraction of a pixel's footprint
//! of the surface. Normals come from the field's gradient there. It is the reference
//! picture; the interactive viewer (ImplicitCAM's brick cache and ray caster, ported) is
//! the next step.

use isc_field::geom::V3;
use isc_field::Solid;
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct View {
    pub width: u32,
    pub height: u32,
    /// Degrees about +z, measured from +x.
    pub azimuth: f64,
    /// Degrees above the xy plane.
    pub elevation: f64,
    /// Vertical field of view, degrees.
    pub fov: f64,
}

impl Default for View {
    fn default() -> View {
        View { width: 1200, height: 900, azimuth: -60.0, elevation: 28.0, fov: 30.0 }
    }
}

pub struct Image {
    pub width: u32,
    pub height: u32,
    /// RGB, row by row from the top.
    pub rgb: Vec<u8>,
    pub steps: u64,
}

/// The first point along the ray where it enters material, and the field steps taken.
///
/// The ray steps by the field's value, never less than a quarter of a pixel's footprint,
/// until it is inside (`Solid::inside`), then bisects back to the surface. It stops where
/// it enters material, not where the field comes near zero: a skin a flush cut leaves
/// reads zero without being material, and the ray passes through it.
pub fn trace(s: &Solid, eye: V3, dir: V3, t0: f64, t1: f64, pixel: f64) -> (Option<V3>, u64) {
    let mut steps = 0u64;
    let mut t = t0;
    let mut before = t0;
    while t < t1 {
        steps += 1;
        let p = eye + dir * t;
        let d = s.sd(p);
        if d < 0.0 || (d == 0.0 && s.inside(p)) {
            // Back to the surface, to a hundredth of the pixel's footprint there.
            let (mut lo, mut hi) = (before, t);
            let settle = t.max(1e-9) * pixel * 0.01;
            while hi - lo > settle {
                steps += 1;
                let mid = 0.5 * (lo + hi);
                if s.inside(eye + dir * mid) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            return (Some(eye + dir * hi), steps);
        }
        before = t;
        t += d.max(t.max(1e-9) * pixel * 0.25);
    }
    (None, steps)
}

pub fn render(s: &Solid, view: &View) -> Image {
    let bb = s.bounds();
    let (w, h) = (view.width, view.height);
    if bb.is_empty() {
        return Image { width: w, height: h, rgb: vec![240; (w * h * 3) as usize], steps: 0 };
    }
    let center = bb.center();
    let radius = (bb.size().len() / 2.0).max(1e-9);
    let (az, el) = (view.azimuth.to_radians(), view.elevation.to_radians());
    let back = V3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin());
    let half_fov = (view.fov.to_radians() / 2.0).tan();
    let dist = radius / (view.fov.to_radians() / 2.0).sin() * 1.05;
    let eye = center + back * dist;
    let fwd = -back;
    let right = fwd.cross(V3::new(0.0, 0.0, 1.0)).unit();
    let right = if right.len() == 0.0 { V3::new(1.0, 0.0, 0.0) } else { right };
    let up = right.cross(fwd);
    let pixel = 2.0 * half_fov / h as f64;
    let light = (back + right * -0.6 + up * 0.9).unit();

    let rows: Vec<(Vec<u8>, u64)> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut row = Vec::with_capacity(w as usize * 3);
            let mut steps = 0u64;
            for x in 0..w {
                let sx = (x as f64 + 0.5 - w as f64 / 2.0) * pixel;
                let sy = (h as f64 / 2.0 - y as f64 - 0.5) * pixel;
                let dir = (fwd + right * sx + up * sy).unit();
                let (hit, n) = trace(s, eye, dir, (dist - radius).max(0.0), dist + radius, pixel);
                steps += n;
                let t = hit.map_or(0.0, |p| (p - eye).len());
                let c = match hit {
                    Some(p) => {
                        let n = s.normal(p, (t * pixel * 0.5).max(1e-9));
                        let diffuse = n.dot(light).max(0.0);
                        let rim = (1.0 - n.dot(-dir).max(0.0)).powi(3);
                        let half = (light - dir).unit();
                        let spec = n.dot(half).max(0.0).powi(48);
                        let base = V3::new(0.56, 0.64, 0.74);
                        let col = base * (0.22 + 0.72 * diffuse) + V3::new(1.0, 1.0, 1.0) * (0.25 * spec + 0.08 * rim);
                        [col.x, col.y, col.z]
                    }
                    None => {
                        let g = 0.93 - 0.08 * (y as f64 / h as f64);
                        [g, g, g + 0.01]
                    }
                };
                row.extend(c.map(|v| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8));
            }
            (row, steps)
        })
        .collect();
    let steps = rows.iter().map(|r| r.1).sum();
    Image { width: w, height: h, rgb: rows.into_iter().flat_map(|r| r.0).collect(), steps }
}

impl Image {
    /// The image as a PNG (stored, uncompressed deflate blocks: no dependency).
    pub fn png(&self) -> Vec<u8> {
        let mut raw = Vec::with_capacity((self.width as usize * 3 + 1) * self.height as usize);
        for row in self.rgb.chunks(self.width as usize * 3) {
            raw.push(0);
            raw.extend_from_slice(row);
        }
        let mut z = vec![0x78, 0x01];
        for (i, block) in raw.chunks(65535).enumerate() {
            let last = (i + 1) * 65535 >= raw.len();
            z.push(last as u8);
            let n = block.len() as u16;
            z.extend_from_slice(&n.to_le_bytes());
            z.extend_from_slice(&(!n).to_le_bytes());
            z.extend_from_slice(block);
        }
        if raw.is_empty() {
            z.extend_from_slice(&[1, 0, 0, 0xff, 0xff]);
        }
        z.extend_from_slice(&adler32(&raw).to_be_bytes());
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&self.width.to_be_bytes());
        ihdr.extend_from_slice(&self.height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        chunk(&mut out, b"IHDR", &ihdr);
        chunk(&mut out, b"IDAT", &z);
        chunk(&mut out, b"IEND", &[]);
        out
    }
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xffff_ffffu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_of_iend() {
        assert_eq!(crc32(b"IEND"), 0xae42_6082);
    }

    #[test]
    fn rays_pass_through_skins() {
        // A plate with a square hole cut flush with both faces: a ray down the hole's
        // middle meets nothing; one beside it meets the plate's top.
        let s = isc_field::read("difference() { cube(size = [10, 10, 2]); multmatrix([[1, 0, 0, 3], [0, 1, 0, 3], [0, 0, 1, 0], [0, 0, 0, 1]]) cube(size = [4, 4, 2]); }", &Default::default()).unwrap().solid;
        let down = V3::new(0.0, 0.0, -1.0);
        let (hit, _) = trace(&s, V3::new(5.0, 5.0, 10.0), down, 0.0, 20.0, 1e-3);
        assert!(hit.is_none(), "{hit:?}");
        let (hit, _) = trace(&s, V3::new(1.0, 1.0, 10.0), down, 0.0, 20.0, 1e-3);
        assert!((hit.unwrap().z - 2.0).abs() < 1e-9, "{hit:?}");
    }

    #[test]
    fn sphere_fills_the_middle() {
        let s = Solid::Sphere { r: 1.0 };
        let img = render(&s, &View { width: 64, height: 48, ..View::default() });
        let mid = ((24 * 64 + 32) * 3) as usize;
        let corner = 0;
        assert_ne!(img.rgb[mid..mid + 3], img.rgb[corner..corner + 3]);
        assert_eq!(&img.png()[1..4], b"PNG");
    }
}
