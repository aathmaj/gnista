//! Per-point normals from a local PCA covariance and RANSAC plane detection.

use glam::Vec3;
use nalgebra::{Matrix3, SymmetricEigen, Vector3};
use rayon::prelude::*;

use crate::cloud::CloudData;
use crate::error::{Error, Result};
use crate::job::Progress;

use super::grid::SpatialGrid;

/// Parameters of the PCA normal estimator.
#[derive(Clone, Copy, Debug)]
pub struct NormalOptions {
    pub k: usize,
    /// Radius used to gather the neighbourhood, in world units.
    pub radius: f64,
    /// Flip normals so they point towards `[x, y, z]` (e.g. the scanner).
    pub orient_towards: Option<[f64; 3]>,
}

impl Default for NormalOptions {
    fn default() -> Self {
        Self {
            k: 16,
            radius: 1.0,
            orient_towards: None,
        }
    }
}

/// Result of a normal estimation pass.
pub struct Normals {
    pub normals: Vec<[f32; 3]>,
    /// 1 when the neighbourhood allowed a plane fit.
    pub valid: Vec<u8>,
    /// Local roughness (distance to the fitted plane) for the colour ramp.
    pub roughness: Vec<f32>,
}

/// Estimates normals with a k-nearest-neighbour PCA, falling back to the
/// neighbourhood centroid direction when the covariance is degenerate.
pub fn estimate_normals(
    data: &CloudData,
    opts: &NormalOptions,
    progress: &Progress,
) -> Result<Normals> {
    if data.is_empty() {
        return Err(Error::invalid("the cloud has no points"));
    }
    let grid = SpatialGrid::new(data, opts.radius.max(1e-6));
    let n = data.len();
    progress.set_total(n as u64);
    let mut out = Normals {
        normals: vec![[0.0, 0.0, 1.0]; n],
        valid: vec![0u8; n],
        roughness: vec![0.0f32; n],
    };
    let chunk = 4096;
    let mut done = 0usize;
    while done < n {
        progress.check()?;
        let end = (done + chunk).min(n);
        let slice = (done..end)
            .into_par_iter()
            .map(|i| {
                let p = data.point(i);
                let mut nb = grid.within(p, opts.radius, Some(i as u32));
                if nb.len() > opts.k {
                    nb.sort_unstable_by(|a, b| {
                        let pa = data.point(*a as usize);
                        let pb = data.point(*b as usize);
                        let da = (pa[0] - p[0]).powi(2)
                            + (pa[1] - p[1]).powi(2)
                            + (pa[2] - p[2]).powi(2);
                        let db = (pb[0] - p[0]).powi(2)
                            + (pb[1] - p[1]).powi(2)
                            + (pb[2] - p[2]).powi(2);
                        da.total_cmp(&db)
                    });
                    nb.truncate(opts.k);
                }
                fit_plane(data, p, &nb, opts.orient_towards)
            })
            .collect::<Vec<_>>();
        for (offset, (normal, ok, rough)) in slice.into_iter().enumerate() {
            let i = done + offset;
            if ok {
                out.normals[i] = normal;
                out.valid[i] = 1;
                out.roughness[i] = rough;
            }
        }
        done = end;
        progress.set_done(done as u64);
    }
    Ok(out)
}

/// Fits a plane to `p` and its neighbours; returns (normal, valid, roughness).
fn fit_plane(
    data: &CloudData,
    p: [f64; 3],
    neighbours: &[u32],
    orient: Option<[f64; 3]>,
) -> ([f32; 3], bool, f32) {
    if neighbours.len() < 3 {
        return ([0.0, 0.0, 1.0], false, 0.0);
    }
    let mut mean = Vector3::<f64>::zeros();
    for &j in neighbours {
        let q = data.point(j as usize);
        mean += Vector3::new(q[0], q[1], q[2]);
    }
    mean /= neighbours.len() as f64;
    let mut cov = Matrix3::<f64>::zeros();
    for &j in neighbours {
        let q = data.point(j as usize);
        let d = Vector3::new(q[0], q[1], q[2]) - mean;
        cov += d * d.transpose();
    }
    cov /= neighbours.len() as f64;
    let eig = SymmetricEigen::new(cov);
    let mut min_i = 0;
    for i in 1..3 {
        if eig.eigenvalues[i] < eig.eigenvalues[min_i] {
            min_i = i;
        }
    }
    let nrm = eig.eigenvectors.column(min_i).into_owned();
    let mut v = Vec3::new(nrm[0] as f32, nrm[1] as f32, nrm[2] as f32).normalize_or_zero();
    let roughness = eig.eigenvalues[min_i].max(0.0).sqrt() as f32;
    if v == Vec3::ZERO {
        return ([0.0, 0.0, 1.0], false, roughness);
    }
    if let Some(o) = orient {
        let to_eye = Vec3::new(
            (o[0] - p[0]) as f32,
            (o[1] - p[1]) as f32,
            (o[2] - p[2]) as f32,
        );
        if v.dot(to_eye) < 0.0 {
            v = -v;
        }
    }
    ([v.x, v.y, v.z], true, roughness)
}

/// Propagates a consistent orientation from `seed` across a neighbourhood graph,
/// flipping normals whose dot product with an oriented neighbour is negative.
pub fn propagate_orientation(data: &CloudData, normals: &mut [[f32; 3]], seed: u32, radius: f64) {
    if seed as usize >= data.len() {
        return;
    }
    let grid = SpatialGrid::new(data, radius.max(1e-6));
    let mut visited = vec![false; data.len()];
    let mut stack = vec![seed];
    visited[seed as usize] = true;
    let mut budget = data.len().min(200_000);
    while let Some(i) = stack.pop() {
        if budget == 0 {
            break;
        }
        budget -= 1;
        let ni = Vec3::from(normals[i as usize]);
        for j in grid.within(data.point(i as usize), radius, Some(i)) {
            if visited[j as usize] {
                continue;
            }
            visited[j as usize] = true;
            if ni.dot(Vec3::from(normals[j as usize])) < 0.0 {
                let v = -Vec3::from(normals[j as usize]);
                normals[j as usize] = [v.x, v.y, v.z];
            }
            stack.push(j);
        }
    }
}

/// A detected plane: normal, offset, a point on it and the inlier statistics.
#[derive(Clone, Copy, Debug)]
pub struct Plane {
    /// Unit normal `(a, b, c)` of `ax + by + cz + d = 0`.
    pub normal: [f64; 3],
    pub d: f64,
    pub point: [f64; 3],
    pub inliers: usize,
    pub rms: f64,
}

impl Plane {
    pub fn distance(&self, p: [f64; 3]) -> f64 {
        (self.normal[0] * p[0] + self.normal[1] * p[1] + self.normal[2] * p[2] + self.d).abs()
    }
}

/// RANSAC plane fit: iteratively extracts dominant planes until the inlier
/// fraction drops below `min_ratio`. Returns each plane with its inlier indices.
pub fn ransac_planes(
    data: &CloudData,
    threshold: f64,
    iterations: usize,
    min_ratio: f64,
    max_planes: usize,
    seed: u64,
    progress: &Progress,
) -> Result<Vec<(Plane, Vec<u32>)>> {
    if data.len() < 3 {
        return Err(Error::invalid(
            "RANSAC plane detection needs at least 3 points",
        ));
    }
    if !threshold.is_finite() || threshold <= 0.0 {
        return Err(Error::invalid(
            "the plane distance threshold must be positive",
        ));
    }
    let n = data.len();
    let mut remaining: Vec<u32> = (0..n as u32).collect();
    let mut out: Vec<(Plane, Vec<u32>)> = Vec::new();
    let mut state = seed | 1;
    for _ in 0..max_planes {
        progress.check()?;
        if remaining.len() < 3 || (remaining.len() as f64) < min_ratio * n as f64 {
            break;
        }
        let mut best: Option<Vec<u32>> = None;
        for _ in 0..iterations {
            state = next(state);
            let a = remaining[(state % remaining.len() as u64) as usize];
            state = next(state);
            let b = remaining[(state % remaining.len() as u64) as usize];
            state = next(state);
            let c = remaining[(state % remaining.len() as u64) as usize];
            if a == b || b == c || a == c {
                continue;
            }
            let Some(plane) = plane_from_points(
                data.point(a as usize),
                data.point(b as usize),
                data.point(c as usize),
            ) else {
                continue;
            };
            let inliers: Vec<u32> = remaining
                .par_iter()
                .filter(|i| plane.distance(data.point(**i as usize)) <= threshold)
                .copied()
                .collect();
            if best.as_ref().is_none_or(|b| inliers.len() > b.len()) {
                best = Some(inliers);
            }
        }
        let inliers = match best {
            Some(v) if !v.is_empty() => v,
            _ => break,
        };
        let plane = refit_plane(data, &inliers);
        let keep: std::collections::HashSet<u32> = inliers.iter().copied().collect();
        remaining.retain(|i| !keep.contains(i));
        out.push((plane, inliers));
    }
    if out.is_empty() {
        return Err(Error::invalid(
            "no plane found, increase the distance threshold",
        ));
    }
    Ok(out)
}

fn next(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn plane_from_points(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<Plane> {
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let n = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if !len.is_finite() || len < 1e-12 {
        return None;
    }
    let normal = [n[0] / len, n[1] / len, n[2] / len];
    let d = -(normal[0] * a[0] + normal[1] * a[1] + normal[2] * a[2]);
    Some(Plane {
        normal,
        d,
        point: a,
        inliers: 0,
        rms: 0.0,
    })
}

/// Least-squares refit of a plane over its inliers.
pub fn refit_plane(data: &CloudData, inliers: &[u32]) -> Plane {
    let mut mean = Vector3::<f64>::zeros();
    for &i in inliers {
        let p = data.point(i as usize);
        mean += Vector3::new(p[0], p[1], p[2]);
    }
    mean /= inliers.len().max(1) as f64;
    let mut cov = Matrix3::<f64>::zeros();
    for &i in inliers {
        let p = data.point(i as usize);
        let d = Vector3::new(p[0], p[1], p[2]) - mean;
        cov += d * d.transpose();
    }
    let eig = SymmetricEigen::new(cov);
    let mut min_i = 0;
    for i in 1..3 {
        if eig.eigenvalues[i] < eig.eigenvalues[min_i] {
            min_i = i;
        }
    }
    let nrm = eig.eigenvectors.column(min_i).into_owned();
    let normal = [nrm[0], nrm[1], nrm[2]];
    let d = -(normal[0] * mean.x + normal[1] * mean.y + normal[2] * mean.z);
    let rms = (inliers
        .iter()
        .map(|&i| {
            let p = data.point(i as usize);
            let dist = normal[0] * p[0] + normal[1] * p[1] + normal[2] * p[2] + d;
            dist * dist
        })
        .sum::<f64>()
        / inliers.len().max(1) as f64)
        .sqrt();
    Plane {
        normal,
        d,
        point: [mean.x, mean.y, mean.z],
        inliers: inliers.len(),
        rms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noisy_plane(n: usize, noise: f64) -> CloudData {
        let mut d = CloudData::new();
        let mut s = 42u64;
        for _ in 0..n {
            s = next(s);
            let a = (s >> 11) as f64 / (1u64 << 53) as f64;
            s = next(s);
            let b = (s >> 11) as f64 / (1u64 << 53) as f64;
            s = next(s);
            let c = (s >> 11) as f64 / (1u64 << 53) as f64;
            d.push_point([a * 20.0, b * 20.0, 2.0 + (c - 0.5) * noise]);
        }
        d
    }

    #[test]
    fn recovers_synthetic_ground_plane() {
        let d = noisy_plane(3000, 0.05);
        let planes = ransac_planes(&d, 0.1, 200, 0.2, 1, 7, &Progress::new(1)).unwrap();
        let (plane, inliers) = &planes[0];
        assert!(inliers.len() > 2500, "inliers {}", inliers.len());
        assert!(
            (plane.normal[2].abs() - 1.0).abs() < 1e-3,
            "normal {:?}",
            plane.normal
        );
        assert!((plane.d.abs() - 2.0).abs() < 0.05);
    }

    #[test]
    fn normals_of_a_plane_point_up() {
        let d = noisy_plane(400, 0.001);
        let opts = NormalOptions {
            k: 12,
            radius: 5.0,
            orient_towards: None,
        };
        let n = estimate_normals(&d, &opts, &Progress::new(1)).unwrap();
        let valid = n.valid.iter().filter(|v| **v == 1).count();
        assert!(valid > 300, "valid {valid}");
        for (v, ok) in n.normals.iter().zip(&n.valid) {
            if *ok == 1 {
                assert!(v[2].abs() > 0.9, "normal {:?}", v);
            }
        }
    }

    #[test]
    fn orientation_propagation_flips_neighbours() {
        let d = noisy_plane(100, 0.001);
        let mut normals: Vec<[f32; 3]> = (0..d.len())
            .map(|i| {
                if i % 2 == 0 {
                    [0.0, 0.0, 1.0]
                } else {
                    [0.0, 0.0, -1.0]
                }
            })
            .collect();
        propagate_orientation(&d, &mut normals, 0, 10.0);
        let up = normals.iter().filter(|n| n[2] > 0.0).count();
        assert_eq!(up, d.len());
    }

    #[test]
    fn degenerate_input_is_an_error() {
        let mut d = CloudData::new();
        d.push_point([0.0, 0.0, 0.0]);
        assert!(ransac_planes(&d, 0.1, 10, 0.1, 3, 1, &Progress::new(1)).is_err());
        assert!(
            estimate_normals(
                &CloudData::new(),
                &NormalOptions::default(),
                &Progress::new(1)
            )
            .is_err()
        );
    }
}
