//! M3C2-style normal-oriented signed change detection between two point clouds.
//!
//! For each core point in the reference cloud, a local surface normal is
//! oriented consistently, then points within a cylinder of radius `proj_radius`
//! and half-length `max_depth` are projected onto the normal axis in both the
//! reference and comparison clouds. The signed distance is the difference of
//! their mean projections, paired with a local roughness uncertainty metric.

use crate::cloud::CloudData;
use crate::error::{Error, Result};
use crate::job::Progress;

use super::grid::SpatialGrid;
use super::normals::{NormalOptions, estimate_normals};

/// Scalar field name for signed M3C2 distance.
pub const FIELD_DIST: &str = "M3C2_dist";

/// Scalar field name for local M3C2 uncertainty (combined spread).
pub const FIELD_UNCERTAINTY: &str = "M3C2_uncertainty";

/// Parameters for M3C2 signed change detection.
#[derive(Clone, Copy, Debug)]
pub struct M3c2Options {
    /// Neighbourhood radius for normal estimation (if normals are missing).
    pub normal_radius: f64,
    /// Cylinder projection radius around each core point.
    pub proj_radius: f64,
    /// Maximum half-length of the projection cylinder along +/- normal.
    pub max_depth: f64,
}

impl Default for M3c2Options {
    fn default() -> Self {
        Self {
            normal_radius: 0.0,
            proj_radius: 0.0,
            max_depth: 0.0,
        }
    }
}

/// Output of M3C2 change detection on the reference cloud.
pub struct M3c2Result {
    /// Signed distance along the local normal (`NaN` where no comparison points fell in the cylinder).
    pub distances: Vec<f32>,
    /// Local combined standard deviation / uncertainty (`NaN` where undefined).
    pub uncertainty: Vec<f32>,
    /// Number of reference points with a valid M3C2 measurement.
    pub valid_count: usize,
    /// Effective projection radius used.
    pub proj_radius_used: f64,
}

impl M3c2Result {
    /// Finite distance values (`0.0` where undefined) for [`crate::cloud::ScalarField`].
    pub fn finite_distances(&self) -> Vec<f32> {
        self.distances
            .iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect()
    }

    /// Finite uncertainty values (`0.0` where undefined) for [`crate::cloud::ScalarField`].
    pub fn finite_uncertainty(&self) -> Vec<f32> {
        self.uncertainty
            .iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect()
    }
}

/// Computes M3C2 signed distances from `reference` to `comparison`.
pub fn m3c2_distance(
    reference: &CloudData,
    comparison: &CloudData,
    opts: &M3c2Options,
    progress: &Progress,
) -> Result<M3c2Result> {
    let n = reference.len();
    if n == 0 || comparison.is_empty() {
        return Err(Error::invalid("both clouds must be non-empty"));
    }

    let diag = reference.bounds().diagonal().max(1e-3);
    let normal_radius = if opts.normal_radius > 0.0 {
        opts.normal_radius
    } else {
        (diag / 40.0).max(1e-3)
    };
    let proj_radius = if opts.proj_radius > 0.0 {
        opts.proj_radius
    } else {
        (diag / 60.0).max(1e-3)
    };
    let max_depth = if opts.max_depth > 0.0 {
        opts.max_depth
    } else {
        (diag / 5.0).max(proj_radius * 2.0)
    };

    progress.set_total(n as u64);
    progress.set_stage("normals");
    let (normals, valid_normals) = match &reference.normals {
        Some(norms) if norms.len() == n => {
            let mut out = Vec::with_capacity(n);
            let mut v = vec![0u8; n];
            for (i, nrm) in norms.iter().enumerate() {
                let len = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt();
                if len > 1e-6 && len.is_finite() {
                    out.push([nrm[0] / len, nrm[1] / len, nrm[2] / len]);
                    v[i] = 1;
                } else {
                    out.push([0.0, 0.0, 1.0]);
                }
            }
            (out, v)
        }
        _ => {
            let est = estimate_normals(
                reference,
                &NormalOptions {
                    k: 16,
                    radius: normal_radius,
                    orient_towards: Some([
                        reference.bounds().center()[0],
                        reference.bounds().center()[1],
                        reference.bounds().max[2] + diag,
                    ]),
                },
                progress,
            )?;
            (est.normals, est.valid)
        }
    };

    progress.set_stage("indexing clouds");
    let ref_grid = SpatialGrid::new(reference, proj_radius);
    let cmp_grid = SpatialGrid::new(comparison, proj_radius);

    progress.set_stage("M3C2 cylinder projection");
    let search_r = (proj_radius * proj_radius + max_depth * max_depth).sqrt();
    let r2_cyl = proj_radius * proj_radius;

    let mut distances = vec![f32::NAN; n];
    let mut uncertainty = vec![f32::NAN; n];
    let mut valid_count = 0usize;

    for i in 0..n {
        if i.is_multiple_of(1024) {
            progress.check()?;
            progress.set_done(i as u64);
        }
        if valid_normals[i] == 0 {
            continue;
        }
        let p = reference.point(i);
        let nrm = normals[i];
        let n_f64 = [nrm[0] as f64, nrm[1] as f64, nrm[2] as f64];

        let (m1, s1, c1) =
            cylinder_stats(reference, &ref_grid, p, n_f64, search_r, r2_cyl, max_depth);
        let (m2, s2, c2) =
            cylinder_stats(comparison, &cmp_grid, p, n_f64, search_r, r2_cyl, max_depth);

        if c1 >= 1 && c2 >= 1 {
            distances[i] = (m2 - m1) as f32;
            let unc = ((s1 * s1) / c1 as f64 + (s2 * s2) / c2 as f64).sqrt();
            uncertainty[i] = unc as f32;
            valid_count += 1;
        }
    }
    progress.set_done(n as u64);

    Ok(M3c2Result {
        distances,
        uncertainty,
        valid_count,
        proj_radius_used: proj_radius,
    })
}

fn cylinder_stats(
    data: &CloudData,
    grid: &SpatialGrid,
    origin: [f64; 3],
    normal: [f64; 3],
    search_r: f64,
    r2_cyl: f64,
    max_depth: f64,
) -> (f64, f64, usize) {
    let candidates = grid.within(origin, search_r, None);
    let mut projs = Vec::new();
    for idx in candidates {
        let q = data.point(idx as usize);
        let d = [q[0] - origin[0], q[1] - origin[1], q[2] - origin[2]];
        let along = d[0] * normal[0] + d[1] * normal[1] + d[2] * normal[2];
        if along.abs() > max_depth {
            continue;
        }
        let perp_x = d[0] - along * normal[0];
        let perp_y = d[1] - along * normal[1];
        let perp_z = d[2] - along * normal[2];
        let d2_perp = perp_x * perp_x + perp_y * perp_y + perp_z * perp_z;
        if d2_perp <= r2_cyl {
            projs.push(along);
        }
    }
    if projs.is_empty() {
        return (0.0, 0.0, 0);
    }
    let count = projs.len();
    let mean = projs.iter().sum::<f64>() / count as f64;
    let var = if count > 1 {
        projs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (count - 1) as f64
    } else {
        0.0
    };
    (mean, var.sqrt(), count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_signed_vertical_shift_between_planes() {
        let mut r = CloudData::new();
        let mut c = CloudData::new();
        for ix in 0..8 {
            for iy in 0..8 {
                let x = ix as f64 * 0.5;
                let y = iy as f64 * 0.5;
                r.push_point([x, y, 0.0]);
                c.push_point([x, y, 1.25]);
            }
        }
        r.normals = Some(vec![[0.0, 0.0, 1.0]; r.len()]);

        let opts = M3c2Options {
            normal_radius: 1.0,
            proj_radius: 0.6,
            max_depth: 3.0,
        };
        let res = m3c2_distance(&r, &c, &opts, &Progress::new(1)).expect("m3c2");
        assert_eq!(res.valid_count, 64);
        for d in &res.distances {
            assert!((*d - 1.25).abs() < 1e-3, "expected 1.25, got {d}");
        }
    }
}
