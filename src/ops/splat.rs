//! 3D Gaussian Splatting operations:
//! - Convert point clouds / spatial / IR scans to `.splat` (`cloud_to_splat`)
//! - Extract triangle meshes from `.splat` (`splat_to_mesh`)
//! - Video-to-3DGS keyframe extraction & external trainer bridge (`video_to_splat`)

use std::path::Path;
use std::process::Command;

use crate::cloud::{CloudData, ColorMap};
use crate::error::{Error, Result};
use crate::formats::splat::GaussianSplat;
use crate::job::Progress;
use crate::ops::grid::SpatialGrid;
use crate::ops::mesh::{TriangleMesh, reconstruct_25d_mesh};

/// Converts a point cloud (LiDAR, spatial, or IR scan) into a [`GaussianSplat`].
///
/// Local splat scale is derived from the cloud's typical point spacing; if PCA
/// normals are present, each splat is flattened along its normal and oriented
/// with the corresponding quaternion.
pub fn cloud_to_splat(data: &CloudData, progress: &Progress) -> Result<GaussianSplat> {
    let n = data.len();
    if n == 0 {
        return Err(Error::invalid("cannot convert an empty cloud to .splat"));
    }

    let bounds = data.bounds();
    let diag = bounds.diagonal().max(1e-3);
    let cell = (diag / 120.0).max(1e-4);
    let grid = SpatialGrid::new(data, cell);
    let z_span = (bounds.max[2] - bounds.min[2]).max(1e-6);

    progress.set_total(n as u64);
    progress.set_stage("building Gaussian splats");

    let mut positions = Vec::with_capacity(n);
    let mut scales = Vec::with_capacity(n);
    let mut rgba = Vec::with_capacity(n);
    let mut rotations = Vec::with_capacity(n);

    for i in 0..n {
        if i.is_multiple_of(2048) {
            progress.check()?;
            progress.set_done(i as u64);
        }
        let p = data.point(i);
        positions.push([p[0] as f32, p[1] as f32, p[2] as f32]);

        // Estimate local tangent spacing from nearest neighbour if available.
        let nn = grid.knn_distances(p, 2, i as u32);
        let spacing = nn
            .first()
            .map(|d2| d2.sqrt() as f32)
            .filter(|d| d.is_finite() && *d > 1e-5)
            .unwrap_or((diag / 250.0) as f32);

        if let Some(norms) = &data.normals
            && let Some(&nrm) = norms.get(i)
        {
            let len = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt();
            if len > 1e-5 && len.is_finite() {
                let n_unit = [nrm[0] / len, nrm[1] / len, nrm[2] / len];
                scales.push([spacing * 0.85, spacing * 0.85, spacing * 0.18]);
                rotations.push(quantize_quat(quat_from_z_to_normal(n_unit)));
            } else {
                scales.push([spacing * 0.65; 3]);
                rotations.push([255, 128, 128, 128]);
            }
        } else {
            scales.push([spacing * 0.65; 3]);
            rotations.push([255, 128, 128, 128]);
        }

        let rgb = if let Some(cols) = &data.rgb
            && let Some(&c) = cols.get(i)
        {
            c
        } else if let Some(int) = &data.intensity
            && let Some(&v) = int.get(i)
        {
            let t = (v / 65535.0).clamp(0.0, 1.0);
            ColorMap::Inferno.sample(t)
        } else {
            let t = ((p[2] - bounds.min[2]) / z_span) as f32;
            ColorMap::Viridis.sample(t)
        };
        rgba.push([rgb[0], rgb[1], rgb[2], 255]);
    }
    progress.set_done(n as u64);

    Ok(GaussianSplat {
        positions,
        scales,
        rgba,
        rotations,
    })
}

/// Removes low-opacity floater splats and overly large background ellipsoids.
pub fn prune_splats(splat: &GaussianSplat, min_opacity: f32, max_scale: f32) -> GaussianSplat {
    let op_min = (min_opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
    let sc_max = if max_scale > 0.0 && max_scale.is_finite() {
        max_scale
    } else {
        f32::INFINITY
    };
    let mut out = GaussianSplat::default();
    for i in 0..splat.len() {
        let s = splat.scales[i];
        let max_s = s[0].max(s[1]).max(s[2]);
        if splat.rgba[i][3] >= op_min && max_s <= sc_max && max_s.is_finite() {
            out.positions.push(splat.positions[i]);
            out.scales.push(s);
            out.rgba.push(splat.rgba[i]);
            out.rotations.push(splat.rotations[i]);
        }
    }
    out
}

/// Extracts a watertight volumetric 3D boundary mesh over the occupied splat
/// voxel grid (supports full 3D objects and rooms, not just 2.5D terrain).
pub fn splat_to_volumetric_mesh(
    splat: &GaussianSplat,
    min_opacity: f32,
    voxel_size: f64,
    progress: &Progress,
) -> Result<TriangleMesh> {
    use std::collections::{HashMap, HashSet};

    if splat.is_empty() {
        return Err(Error::invalid("splat is empty"));
    }
    let op_min = (min_opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
    let mut min_p = [f64::INFINITY; 3];
    let mut max_p = [f64::NEG_INFINITY; 3];
    let mut valid_count = 0usize;
    for i in 0..splat.len() {
        if splat.rgba[i][3] >= op_min {
            let p = splat.positions[i];
            for k in 0..3 {
                min_p[k] = min_p[k].min(p[k] as f64);
                max_p[k] = max_p[k].max(p[k] as f64);
            }
            valid_count += 1;
        }
    }
    if valid_count == 0 {
        return Err(Error::invalid("no splats survived the opacity threshold"));
    }
    let diag = ((max_p[0] - min_p[0]).powi(2)
        + (max_p[1] - min_p[1]).powi(2)
        + (max_p[2] - min_p[2]).powi(2))
    .sqrt()
    .max(1e-3);
    let vs = if voxel_size > 0.0 && voxel_size.is_finite() {
        voxel_size
    } else {
        (diag / 48.0).max(1e-3)
    };

    progress.set_total(splat.len() as u64);
    progress.set_stage("voxelizing splats");
    let mut occupied: HashSet<(i64, i64, i64)> = HashSet::new();
    for i in 0..splat.len() {
        if i.is_multiple_of(4096) {
            progress.check()?;
        }
        if splat.rgba[i][3] < op_min {
            continue;
        }
        let p = splat.positions[i];
        let key = (
            ((p[0] as f64) / vs).floor() as i64,
            ((p[1] as f64) / vs).floor() as i64,
            ((p[2] as f64) / vs).floor() as i64,
        );
        occupied.insert(key);
    }

    progress.set_stage("extracting boundary mesh");
    let mut vertices: Vec<[f64; 3]> = Vec::new();
    let mut vmap: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let mut get_v = |corner: (i64, i64, i64)| -> u32 {
        *vmap.entry(corner).or_insert_with(|| {
            let idx = vertices.len() as u32;
            vertices.push([
                corner.0 as f64 * vs,
                corner.1 as f64 * vs,
                corner.2 as f64 * vs,
            ]);
            idx
        })
    };

    type VoxelCoord = (i64, i64, i64);
    type FaceDef = (VoxelCoord, [VoxelCoord; 4]);
    let faces: [FaceDef; 6] = [
        ((1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
        ((-1, 0, 0), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
        ((0, 1, 0), [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]),
        ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
        ((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
        ((0, 0, -1), [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]),
    ];

    let mut triangles = Vec::new();
    for &(vx, vy, vz) in &occupied {
        for (dir, corners) in &faces {
            let nb = (vx + dir.0, vy + dir.1, vz + dir.2);
            if !occupied.contains(&nb) {
                let a = get_v((vx + corners[0].0, vy + corners[0].1, vz + corners[0].2));
                let b = get_v((vx + corners[1].0, vy + corners[1].1, vz + corners[1].2));
                let c = get_v((vx + corners[2].0, vy + corners[2].1, vz + corners[2].2));
                let d = get_v((vx + corners[3].0, vy + corners[3].1, vz + corners[3].2));
                triangles.push([a, b, c]);
                triangles.push([a, c, d]);
            }
        }
    }
    progress.set_done(splat.len() as u64);

    if triangles.is_empty() {
        return Err(Error::invalid("volumetric extraction produced no faces"));
    }
    Ok(TriangleMesh {
        vertices,
        triangles,
    })
}

/// Filters out low-opacity floater splats and reconstructs a 2.5D triangle mesh.
pub fn splat_to_mesh(
    splat: &GaussianSplat,
    min_opacity: f32,
    cell_size: f64,
    progress: &Progress,
) -> Result<TriangleMesh> {
    if splat.is_empty() {
        return Err(Error::invalid("splat is empty"));
    }
    let threshold = (min_opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
    let mut data = CloudData::new();
    for i in 0..splat.len() {
        if splat.rgba[i][3] >= threshold {
            let p = splat.positions[i];
            data.push_point([p[0] as f64, p[1] as f64, p[2] as f64]);
        }
    }
    if data.len() < 3 {
        return Err(Error::invalid(
            "fewer than 3 splats survived the opacity filter",
        ));
    }
    reconstruct_25d_mesh(&data, cell_size, progress)
}

/// Extracts keyframes from `video` with `ffmpeg` and invokes an external 3DGS
/// trainer (`brush`) if installed on `PATH`.
pub fn video_to_splat(video: &Path, out_splat: &Path, progress: &Progress) -> Result<String> {
    if !video.exists() {
        return Err(Error::invalid(format!(
            "video file not found: {}",
            video.display()
        )));
    }
    let work_dir = crate::scratch::scratch_root().join("video_3dgs");
    let frames_dir = work_dir.join("images");
    std::fs::create_dir_all(&frames_dir)?;

    progress.set_stage("extracting video frames (ffmpeg)");
    let pattern = frames_dir.join("frame_%04d.png");
    let ffmpeg = Command::new("ffmpeg")
        .args(["-y", "-i"])
        .arg(video)
        .args(["-vf", "fps=2", "-q:v", "2"])
        .arg(&pattern)
        .output();

    let output = match ffmpeg {
        Ok(out) => out,
        Err(e) => {
            return Err(Error::invalid(format!(
                "ffmpeg not found on PATH ({e}). Install ffmpeg to extract frames from video."
            )));
        }
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(Error::invalid(format!("ffmpeg failed: {stderr}")));
    }

    let frame_count = std::fs::read_dir(&frames_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.path()
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.eq_ignore_ascii_case("png"))
        })
        .count();

    progress.set_stage("checking 3DGS trainer (brush)");
    if let Ok(brush_out) = Command::new("brush")
        .arg(&work_dir)
        .arg("--export-path")
        .arg(out_splat)
        .output()
        && brush_out.status.success()
        && out_splat.exists()
    {
        return Ok(format!(
            "extracted {frame_count} frames and trained 3DGS -> {}",
            out_splat.display()
        ));
    }

    Err(Error::invalid(format!(
        "extracted {frame_count} keyframes to {}, but no 3DGS trainer (`brush`) was found on PATH. Run `colmap`/`brush` on {} to produce {}",
        frames_dir.display(),
        work_dir.display(),
        out_splat.display()
    )))
}

fn quat_from_z_to_normal(n: [f32; 3]) -> [f32; 4] {
    let dot = n[2];
    if dot > 0.9999 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    if dot < -0.9999 {
        return [0.0, 1.0, 0.0, 0.0];
    }
    let w = 1.0 + dot;
    let x = -n[1];
    let y = n[0];
    let z = 0.0;
    let len = (w * w + x * x + y * y + z * z).sqrt().max(1e-6);
    [w / len, x / len, y / len, z / len]
}

fn quantize_quat(q: [f32; 4]) -> [u8; 4] {
    let map = |v: f32| ((v * 128.0 + 128.0).round().clamp(0.0, 255.0)) as u8;
    [map(q[0]), map(q[1]), map(q[2]), map(q[3])]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_to_splat_and_back_to_mesh() {
        let mut data = CloudData::new();
        for ix in 0..6 {
            for iy in 0..6 {
                data.push_point([ix as f64, iy as f64, 0.0]);
            }
        }
        let splat = cloud_to_splat(&data, &Progress::new(1)).expect("to_splat");
        assert_eq!(splat.len(), 36);
        let mesh = splat_to_mesh(&splat, 0.2, 1.0, &Progress::new(1)).expect("to_mesh");
        assert!(!mesh.is_empty());
    }
}
