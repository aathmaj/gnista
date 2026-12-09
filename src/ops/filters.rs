//! Point-set filters: subsampling, outlier removal and KEEP/REMOVE selection.
//!
//! Every filter returns the indices to keep so callers can assemble the new
//! [`CloudData`] with [`CloudData::gather`], and so the same code path can be
//! reused for "filter in place" and "cut out into a new cloud".

use std::collections::HashSet;

use rayon::prelude::*;

use crate::cloud::CloudData;
use crate::error::{Error, Result};
use crate::job::Progress;

use super::grid::SpatialGrid;

/// Subsamples a cloud by keeping one point per occupied box.
#[derive(Clone, Copy, Debug)]
pub struct SpatialSubsample {
    /// Edge length of the sampling box in world units.
    pub cell: f64,
}

/// Subsamples a cloud by walking fixed voxel indices in Morton-ish order.
#[derive(Clone, Copy, Debug)]
pub struct VoxelSubsample {
    pub cell: f64,
}
/// Subsamples a cloud by keeping a uniformly random fraction of the points.
#[derive(Clone, Copy, Debug)]
pub struct RandomSubsample {
    /// Fraction in `(0, 1]`.
    pub keep: f64,
    pub seed: u64,
}

/// Statistical Outlier Removal (SOR): removes points whose mean k-NN distance
/// is `std_ratio` standard deviations above the cloud average.
#[derive(Clone, Copy, Debug)]
pub struct SorFilter {
    pub k: usize,
    pub std_ratio: f64,
}

/// Radius Outlier Removal (ROR): removes points with fewer than `min_neighbors`
/// neighbours inside `radius`.
#[derive(Clone, Copy, Debug)]
pub struct RadiusOutlierFilter {
    pub radius: f64,
    pub min_neighbors: usize,
}

fn ok_len(n: usize) -> Result<()> {
    if n == 0 {
        Err(Error::invalid("the cloud has no points"))
    } else {
        Ok(())
    }
}

/// Keeps the first point of every occupied box (stable, spreads over the cloud).
pub fn spatial_subsample(data: &CloudData, cell: f64, progress: &Progress) -> Result<Vec<u32>> {
    ok_len(data.len())?;
    if !cell.is_finite() || cell <= 0.0 {
        return Err(Error::invalid("the sampling cell size must be positive"));
    }
    let mut seen: HashSet<(i64, i64, i64)> = HashSet::new();
    let mut keep: Vec<u32> = Vec::new();
    for i in 0..data.len() {
        if i % 65_536 == 0 {
            progress.check()?;
            progress.set_done(i as u64);
        }
        let p = data.point(i);
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let key = (
            (p[0] / cell).floor() as i64,
            (p[1] / cell).floor() as i64,
            (p[2] / cell).floor() as i64,
        );
        if seen.insert(key) {
            keep.push(i as u32);
        }
    }
    progress.set_done(data.len() as u64);
    Ok(keep)
}

/// Keeps exactly one point per voxel, choosing the one closest to the voxel centre.
pub fn voxel_subsample(data: &CloudData, cell: f64, progress: &Progress) -> Result<Vec<u32>> {
    ok_len(data.len())?;
    if !cell.is_finite() || cell <= 0.0 {
        return Err(Error::invalid("the voxel size must be positive"));
    }
    use std::collections::HashMap;
    let mut best: HashMap<(i64, i64, i64), (f64, u32)> = HashMap::new();
    for i in 0..data.len() {
        if i % 65_536 == 0 {
            progress.check()?;
            progress.set_done(i as u64);
        }
        let p = data.point(i);
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let key = (
            (p[0] / cell).floor() as i64,
            (p[1] / cell).floor() as i64,
            (p[2] / cell).floor() as i64,
        );
        let centre = [
            (key.0 as f64 + 0.5) * cell,
            (key.1 as f64 + 0.5) * cell,
            (key.2 as f64 + 0.5) * cell,
        ];
        let d =
            (p[0] - centre[0]).powi(2) + (p[1] - centre[1]).powi(2) + (p[2] - centre[2]).powi(2);
        match best.get(&key) {
            Some((bd, _)) if *bd <= d => {}
            _ => {
                best.insert(key, (d, i as u32));
            }
        }
    }
    progress.set_done(data.len() as u64);
    let mut keep: Vec<u32> = best.into_values().map(|(_, i)| i).collect();
    keep.sort_unstable();
    Ok(keep)
}

/// Deterministic SplitMix64-based random subsampling.
pub fn random_subsample(
    data: &CloudData,
    keep_fraction: f64,
    seed: u64,
    progress: &Progress,
) -> Result<Vec<u32>> {
    ok_len(data.len())?;
    if !(keep_fraction > 0.0 && keep_fraction <= 1.0) {
        return Err(Error::invalid("the kept fraction must be in (0, 1]"));
    }
    let threshold = (keep_fraction * u64::MAX as f64) as u64;
    let keep: Vec<u32> = (0..data.len() as u32)
        .into_par_iter()
        .filter(|i| splitmix64(seed ^ (*i as u64).wrapping_mul(0x9E3779B97F4A7C15)) <= threshold)
        .collect();
    progress.set_done(data.len() as u64);
    progress.check()?;
    if keep.is_empty() {
        return Err(Error::invalid(
            "the fraction kept too few points, nothing to display",
        ));
    }
    Ok(keep)
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// Mean distance to the `k` nearest neighbours for every point.
pub fn mean_knn_distances(
    data: &CloudData,
    k: usize,
    cell: f64,
    progress: &Progress,
) -> Result<Vec<f64>> {
    ok_len(data.len())?;
    if !cell.is_finite() || cell <= 0.0 {
        return Err(Error::invalid("the grid cell size must be positive"));
    }
    let k = k.max(1);
    // The same grid is reused for every point; the kNN query adapts its own
    // search radius, so one cell size covers dense surfaces and outliers.
    let grid = SpatialGrid::new(data, cell);
    progress.set_total(data.len() as u64);
    progress.set_done(0);
    let chunk = 16_384usize;
    let mut dist: Vec<f64> = Vec::with_capacity(data.len());
    for begin in (0..data.len()).step_by(chunk) {
        progress.check()?;
        let last = (begin + chunk).min(data.len());
        let part: Vec<f64> = (begin..last)
            .into_par_iter()
            .map(|i| {
                let d = grid.knn_distances(data.point(i), k, i as u32);
                if d.is_empty() {
                    0.0
                } else {
                    d.iter().sum::<f64>() / d.len() as f64
                }
            })
            .collect();
        dist.extend(part);
        progress.set_done(last as u64);
    }
    Ok(dist)
}

/// Suggest a grid cell for `k` neighbours: `edge * (k / n)^(1/3)`.
pub fn suggest_cell(bounds_size: [f64; 3], n: usize, k: usize) -> f64 {
    let volume = bounds_size[0].max(1e-6) * bounds_size[1].max(1e-6) * bounds_size[2].max(1e-6);
    let target = (k.max(1) as f64 / n.max(1) as f64) * volume;
    target.cbrt().max(1e-6)
}

/// Statistical Outlier Removal. Returns the indices to keep.
pub fn sor_filter(
    data: &CloudData,
    k: usize,
    std_ratio: f64,
    cell: f64,
    progress: &Progress,
) -> Result<Vec<u32>> {
    ok_len(data.len())?;
    let k = k.clamp(1, 128);
    let dist = mean_knn_distances(data, k, cell, progress)?;
    if dist.is_empty() {
        return Err(Error::invalid("no distances could be computed"));
    }
    let mean = dist.iter().sum::<f64>() / dist.len() as f64;
    let var = dist.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / dist.len() as f64;
    // Median + MAD based threshold: robust to the outliers we are about to remove,
    // unlike the mean which they inflate by orders of magnitude.
    let mut sorted = dist.clone();
    sorted.sort_unstable_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    let mut dev: Vec<f64> = dist.iter().map(|d| (d - median).abs()).collect();
    dev.sort_unstable_by(f64::total_cmp);
    // When at least half the neighbourhoods share exactly one distance (a
    // regular grid, for instance) the MAD collapses to zero and the robust
    // threshold would reject everything but the median; fall back to the
    // classic mean + n*sigma rule in that case.
    let mad = dev[dev.len() / 2];
    let robust = median + std_ratio * 1.4826 * mad;
    let classic = mean + std_ratio * var.sqrt();
    let threshold = if mad > 1e-12 && robust.is_finite() && robust > 0.0 {
        robust
    } else {
        classic
    };
    let keep: Vec<u32> = (0..data.len() as u32)
        .filter(|i| {
            let d = dist[*i as usize];
            // Points without any neighbour inside the adaptive search radius are
            // treated as isolated and always dropped.
            d.is_finite() && d > 0.0 && d <= threshold
        })
        .collect();
    progress.check()?;
    if keep.is_empty() {
        return Err(Error::invalid(
            "SOR removed every point, loosen the threshold",
        ));
    }
    Ok(keep)
}

/// Radius Outlier Removal. Returns the indices to keep.
pub fn radius_outlier_filter(
    data: &CloudData,
    radius: f64,
    min_neighbors: usize,
    progress: &Progress,
) -> Result<Vec<u32>> {
    ok_len(data.len())?;
    if !radius.is_finite() || radius <= 0.0 {
        return Err(Error::invalid("the search radius must be positive"));
    }
    let cell = radius.max(1e-6);
    let grid = SpatialGrid::new(data, cell);
    let keep: Vec<u32> = (0..data.len() as u32)
        .into_par_iter()
        .filter(|i| grid.count_within(*i, radius) >= min_neighbors)
        .collect();
    progress.set_done(data.len() as u64);
    progress.check()?;
    if keep.is_empty() {
        return Err(Error::invalid("radius outlier removal removed every point"));
    }
    Ok(keep)
}

/// Keeps points whose scalar field value lies inside `[min, max]`.
pub fn filter_by_scalar(values: &[f32], min: f32, max: f32, n: usize) -> Vec<u32> {
    if values.len() < n {
        return (0..n as u32).collect();
    }
    (0..n)
        .filter(|i| {
            let v = values[*i];
            v.is_finite() && v >= min && v <= max
        })
        .map(|i| i as u32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_cloud(n: usize) -> CloudData {
        let mut d = CloudData::new();
        let mut seed = 12345u64;
        for _ in 0..n {
            seed = splitmix64(seed);
            let f = |s: u64| (s >> 11) as f64 / (1u64 << 53) as f64;
            d.push_point([f(seed) * 100.0, f(seed >> 8) * 100.0, f(seed >> 16) * 100.0]);
        }
        d
    }

    #[test]
    fn spatial_subsample_keeps_one_per_cell() {
        let d = random_cloud(5000);
        let keep = spatial_subsample(&d, 10.0, &Progress::new(1)).unwrap();
        assert!(!keep.is_empty());
        assert!(keep.len() < d.len());
        let mut seen = std::collections::HashSet::new();
        for i in &keep {
            let p = d.point(*i as usize);
            let key = (
                (p[0] / 10.0).floor() as i64,
                (p[1] / 10.0).floor() as i64,
                (p[2] / 10.0).floor() as i64,
            );
            assert!(seen.insert(key), "duplicate cell kept");
        }
    }

    #[test]
    fn invalid_cell_is_an_error() {
        let d = random_cloud(10);
        assert!(spatial_subsample(&d, 0.0, &Progress::new(1)).is_err());
        assert!(spatial_subsample(&d, f64::NAN, &Progress::new(1)).is_err());
    }

    #[test]
    fn random_subsample_is_reproducible() {
        let d = random_cloud(2000);
        let a = random_subsample(&d, 0.25, 7, &Progress::new(1)).unwrap();
        let b = random_subsample(&d, 0.25, 7, &Progress::new(1)).unwrap();
        assert_eq!(a, b);
        assert!((a.len() as f64 - 500.0).abs() < 120.0, "kept {}", a.len());
    }

    #[test]
    fn sor_removes_isolated_points() {
        let mut d = CloudData::new();
        for x in 0..10 {
            for y in 0..10 {
                for z in 0..2 {
                    d.push_point([x as f64 * 0.05, y as f64 * 0.05, z as f64 * 0.05]);
                }
            }
        }
        let outlier = d.len() as u32;
        d.push_point([5000.0, 5000.0, 5000.0]);
        let keep = sor_filter(&d, 8, 1.0, 0.1, &Progress::new(1)).unwrap();
        assert!(
            !keep.contains(&outlier),
            "outlier survived SOR (kept {} of {})",
            keep.len(),
            d.len()
        );
        assert!(keep.len() > 180, "kept {}", keep.len());
    }

    #[test]
    fn radius_outlier_removes_isolated_points() {
        let mut d = CloudData::new();
        for i in 0..100 {
            d.push_point([(i % 10) as f64 * 0.1, (i / 10) as f64 * 0.1, 0.0]);
        }
        d.push_point([1000.0, 1000.0, 1000.0]);
        let keep = radius_outlier_filter(&d, 0.35, 2, &Progress::new(1)).unwrap();
        assert!(!keep.contains(&100));
    }

    #[test]
    fn scalar_range_filter() {
        let values = vec![0.0, 0.5, 1.0, f32::NAN, 2.0];
        let keep = filter_by_scalar(&values, 0.0, 1.0, 5);
        assert_eq!(keep, vec![0, 1, 2]);
    }
}
