//! 2.5D surface reconstruction, OBJ/STL mesh I/O, and Cloud-to-Mesh (C2M) distance.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use crate::cloud::CloudData;
use crate::error::{Error, Result};
use crate::job::Progress;

/// Scalar field name written by Cloud-to-Mesh distance.
pub const FIELD_C2M: &str = "C2M";

/// Indexed triangle mesh in `f64` world coordinates.
#[derive(Clone, Debug, Default)]
pub struct TriangleMesh {
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

impl TriangleMesh {
    pub fn is_empty(&self) -> bool {
        self.triangles.is_empty()
    }
}

/// Reconstructs a 2.5D triangulated surface on the XY plane by averaging Z
/// inside each `cell_size` grid cell and connecting neighbouring cells.
pub fn reconstruct_25d_mesh(
    data: &CloudData,
    cell_size: f64,
    progress: &Progress,
) -> Result<TriangleMesh> {
    let n = data.len();
    if n < 3 {
        return Err(Error::invalid("need at least 3 points for 2.5D meshing"));
    }
    let bounds = data.bounds();
    let cell = if cell_size > 0.0 && cell_size.is_finite() {
        cell_size
    } else {
        (bounds.size()[0].hypot(bounds.size()[1]) / 64.0).max(1e-3)
    };

    progress.set_total(n as u64);
    progress.set_stage("binning 2.5D grid");

    let mut accum: HashMap<(i64, i64), ([f64; 3], usize)> = HashMap::new();
    for i in 0..n {
        if i.is_multiple_of(8192) {
            progress.check()?;
            progress.set_done(i as u64);
        }
        let p = data.point(i);
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let key = ((p[0] / cell).floor() as i64, (p[1] / cell).floor() as i64);
        accum
            .entry(key)
            .and_modify(|(sum, cnt)| {
                sum[0] += p[0];
                sum[1] += p[1];
                sum[2] += p[2];
                *cnt += 1;
            })
            .or_insert((p, 1));
    }

    progress.set_stage("triangulating cells");
    let mut vertices = Vec::with_capacity(accum.len());
    let mut vmap: HashMap<(i64, i64), u32> = HashMap::with_capacity(accum.len());
    for (key, (sum, cnt)) in &accum {
        let inv = 1.0 / *cnt as f64;
        let idx = vertices.len() as u32;
        vertices.push([sum[0] * inv, sum[1] * inv, sum[2] * inv]);
        vmap.insert(*key, idx);
    }

    let mut triangles = Vec::new();
    for &(ix, iy) in vmap.keys() {
        let v00 = vmap.get(&(ix, iy)).copied();
        let v10 = vmap.get(&(ix + 1, iy)).copied();
        let v01 = vmap.get(&(ix, iy + 1)).copied();
        let v11 = vmap.get(&(ix + 1, iy + 1)).copied();
        match (v00, v10, v01, v11) {
            (Some(a), Some(b), Some(c), Some(d)) => {
                triangles.push([a, b, d]);
                triangles.push([a, d, c]);
            }
            (Some(a), Some(b), Some(c), None) => triangles.push([a, b, c]),
            (Some(a), Some(b), None, Some(d)) => triangles.push([a, b, d]),
            (Some(a), None, Some(c), Some(d)) => triangles.push([a, d, c]),
            (None, Some(b), Some(c), Some(d)) => triangles.push([b, d, c]),
            _ => {}
        }
    }
    progress.set_done(n as u64);

    if triangles.is_empty() {
        return Err(Error::invalid(
            "no triangles produced; try a larger cell size",
        ));
    }
    Ok(TriangleMesh {
        vertices,
        triangles,
    })
}

/// Loads an OBJ or STL (ASCII or binary) mesh from disk.
pub fn load_mesh(path: &Path) -> Result<TriangleMesh> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "obj" => load_obj(path),
        "stl" => load_stl(path),
        _ => Err(Error::invalid(format!(
            "unsupported mesh format '.{ext}'; expected .obj or .stl"
        ))),
    }
}

/// Loads a Wavefront OBJ file (positions and triangle/fan faces).
pub fn load_obj(path: &Path) -> Result<TriangleMesh> {
    let file = std::fs::File::open(path)?;
    let reader = BufReader::new(file);
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        match parts.next() {
            Some("v") => {
                let x: f64 = parts
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| Error::invalid("invalid OBJ vertex"))?;
                let y: f64 = parts
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| Error::invalid("invalid OBJ vertex"))?;
                let z: f64 = parts
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| Error::invalid("invalid OBJ vertex"))?;
                vertices.push([x, y, z]);
            }
            Some("f") => {
                let mut face = Vec::new();
                for tok in parts {
                    let v_str = tok.split('/').next().unwrap_or("");
                    let raw: isize = v_str
                        .parse()
                        .map_err(|_| Error::invalid("invalid OBJ face index"))?;
                    let idx = if raw > 0 {
                        (raw - 1) as usize
                    } else {
                        vertices.len().saturating_add_signed(raw)
                    };
                    if idx >= vertices.len() {
                        return Err(Error::invalid("OBJ face index out of range"));
                    }
                    face.push(idx as u32);
                }
                for w in 1..face.len().saturating_sub(1) {
                    triangles.push([face[0], face[w], face[w + 1]]);
                }
            }
            _ => {}
        }
    }
    Ok(TriangleMesh {
        vertices,
        triangles,
    })
}

/// Loads a binary or ASCII STL mesh.
pub fn load_stl(path: &Path) -> Result<TriangleMesh> {
    let bytes = std::fs::read(path)?;
    if bytes.len() >= 84 {
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if 84 + count * 50 == bytes.len() {
            let mut vertices = Vec::with_capacity(count * 3);
            let mut triangles = Vec::with_capacity(count);
            for i in 0..count {
                let base = 84 + i * 50 + 12;
                let mut tri = [0u32; 3];
                for (k, slot) in tri.iter_mut().enumerate() {
                    let off = base + k * 12;
                    let x = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as f64;
                    let y = f32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as f64;
                    let z = f32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()) as f64;
                    *slot = vertices.len() as u32;
                    vertices.push([x, y, z]);
                }
                triangles.push(tri);
            }
            return Ok(TriangleMesh {
                vertices,
                triangles,
            });
        }
    }
    let mut reader = BufReader::new(bytes.as_slice());
    let mut text = String::new();
    reader.read_to_string(&mut text)?;
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut current = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("vertex") {
            let coords: Vec<f64> = rest
                .split_whitespace()
                .filter_map(|s| s.parse().ok())
                .collect();
            if coords.len() == 3 {
                current.push(vertices.len() as u32);
                vertices.push([coords[0], coords[1], coords[2]]);
                if current.len() == 3 {
                    triangles.push([current[0], current[1], current[2]]);
                    current.clear();
                }
            }
        }
    }
    Ok(TriangleMesh {
        vertices,
        triangles,
    })
}

/// Writes a [`TriangleMesh`] as Wavefront OBJ.
pub fn save_obj(path: &Path, mesh: &TriangleMesh) -> Result<()> {
    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(out, "# Gnista 2.5D mesh")?;
    for v in &mesh.vertices {
        writeln!(out, "v {:.6} {:.6} {:.6}", v[0], v[1], v[2])?;
    }
    for t in &mesh.triangles {
        writeln!(out, "f {} {} {}", t[0] + 1, t[1] + 1, t[2] + 1)?;
    }
    out.flush()?;
    Ok(())
}

/// Computes per-point Cloud-to-Mesh (C2M) distances using a triangle spatial hash.
pub fn c2m_distance(
    data: &CloudData,
    mesh: &TriangleMesh,
    signed: bool,
    progress: &Progress,
) -> Result<Vec<f32>> {
    if data.is_empty() || mesh.is_empty() {
        return Err(Error::invalid("cloud and mesh must both be non-empty"));
    }

    // Estimate cell size from average triangle edge length.
    let mut edge_sum = 0.0;
    let sample_tris = mesh.triangles.len().min(2048);
    for t in &mesh.triangles[..sample_tris] {
        let a = mesh.vertices[t[0] as usize];
        let b = mesh.vertices[t[1] as usize];
        edge_sum += ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
    }
    let cell = ((edge_sum / sample_tris as f64) * 2.0).max(1e-2);

    let mut tri_grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for (ti, t) in mesh.triangles.iter().enumerate() {
        let a = mesh.vertices[t[0] as usize];
        let b = mesh.vertices[t[1] as usize];
        let c = mesh.vertices[t[2] as usize];
        let min = [
            a[0].min(b[0]).min(c[0]),
            a[1].min(b[1]).min(c[1]),
            a[2].min(b[2]).min(c[2]),
        ];
        let max = [
            a[0].max(b[0]).max(c[0]),
            a[1].max(b[1]).max(c[1]),
            a[2].max(b[2]).max(c[2]),
        ];
        let lo = cell3(min, cell);
        let hi = cell3(max, cell);
        for ix in lo.0..=hi.0 {
            for iy in lo.1..=hi.1 {
                for iz in lo.2..=hi.2 {
                    tri_grid.entry((ix, iy, iz)).or_default().push(ti);
                }
            }
        }
    }

    let n = data.len();
    progress.set_total(n as u64);
    progress.set_stage("cloud-to-mesh distance");
    let mut out = vec![0.0f32; n];

    for (i, slot) in out.iter_mut().enumerate() {
        if i.is_multiple_of(2048) {
            progress.check()?;
            progress.set_done(i as u64);
        }
        let p = data.point(i);
        let c0 = cell3(p, cell);
        let mut best_d2 = f64::INFINITY;
        let mut best_sign = 1.0f64;

        for ring in 0..=2i64 {
            for dx in -ring..=ring {
                for dy in -ring..=ring {
                    for dz in -ring..=ring {
                        if dx.abs().max(dy.abs()).max(dz.abs()) != ring {
                            continue;
                        }
                        if let Some(tris) = tri_grid.get(&(c0.0 + dx, c0.1 + dy, c0.2 + dz)) {
                            for &ti in tris {
                                let t = mesh.triangles[ti];
                                let a = mesh.vertices[t[0] as usize];
                                let b = mesh.vertices[t[1] as usize];
                                let c = mesh.vertices[t[2] as usize];
                                let (d2, sgn) = point_triangle_dist2(p, a, b, c);
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    best_sign = sgn;
                                }
                            }
                        }
                    }
                }
            }
            if best_d2 < ((ring as f64 + 0.5) * cell).powi(2) {
                break;
            }
        }

        if !best_d2.is_finite() {
            for t in &mesh.triangles {
                let a = mesh.vertices[t[0] as usize];
                let b = mesh.vertices[t[1] as usize];
                let c = mesh.vertices[t[2] as usize];
                let (d2, sgn) = point_triangle_dist2(p, a, b, c);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_sign = sgn;
                }
            }
        }

        let d = best_d2.sqrt();
        *slot = (if signed { d * best_sign } else { d }) as f32;
    }
    progress.set_done(n as u64);
    Ok(out)
}

fn cell3(p: [f64; 3], cell: f64) -> (i64, i64, i64) {
    (
        (p[0] / cell).floor() as i64,
        (p[1] / cell).floor() as i64,
        (p[2] / cell).floor() as i64,
    )
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Closest point on triangle `(a, b, c)` to `p`, returning `(dist^2, sign)`.
fn point_triangle_dist2(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> (f64, f64) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    let closest = if d1 <= 0.0 && d2 <= 0.0 {
        a
    } else {
        let bp = sub(p, b);
        let d3 = dot(ab, bp);
        let d4 = dot(ac, bp);
        if d3 >= 0.0 && d4 <= d3 {
            b
        } else {
            let vc = d1 * d4 - d3 * d2;
            if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
                let v = d1 / (d1 - d3);
                [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]]
            } else {
                let cp = sub(p, c);
                let d5 = dot(ab, cp);
                let d6 = dot(ac, cp);
                if d6 >= 0.0 && d5 <= d6 {
                    c
                } else {
                    let vb = d5 * d2 - d1 * d6;
                    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
                        let w = d2 / (d2 - d6);
                        [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]]
                    } else {
                        let va = d3 * d6 - d5 * d4;
                        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
                            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                            let bc = sub(c, b);
                            [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]]
                        } else {
                            let denom = 1.0 / (va + vb + vc);
                            let v = vb * denom;
                            let w = vc * denom;
                            [
                                a[0] + ab[0] * v + ac[0] * w,
                                a[1] + ab[1] * v + ac[1] * w,
                                a[2] + ab[2] * v + ac[2] * w,
                            ]
                        }
                    }
                }
            }
        }
    };
    let diff = sub(p, closest);
    let d2 = dot(diff, diff);
    let n = cross(ab, ac);
    let sgn = if dot(diff, n) >= 0.0 { 1.0 } else { -1.0 };
    (d2, sgn)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reconstruct_and_c2m_distance_on_planar_cloud() {
        let mut data = CloudData::new();
        for ix in 0..6 {
            for iy in 0..6 {
                data.push_point([ix as f64, iy as f64, 0.0]);
            }
        }
        let mesh = reconstruct_25d_mesh(&data, 1.0, &Progress::new(1)).expect("mesh");
        assert!(!mesh.is_empty());

        let mut query = CloudData::new();
        query.push_point([2.5, 2.5, 2.0]);
        query.push_point([2.5, 2.5, -1.5]);
        let dists = c2m_distance(&query, &mesh, true, &Progress::new(1)).expect("c2m");
        assert!((dists[0] - 2.0).abs() < 1e-4);
        assert!((dists[1] + 1.5).abs() < 1e-4);
    }
}
