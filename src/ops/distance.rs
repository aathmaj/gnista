//! Cloud-to-cloud distances, roughness, density and 2.5D volume measurement.

use rayon::prelude::*;

use crate::cloud::CloudData;
use crate::error::{Error, Result};
use crate::job::Progress;

use super::grid::SpatialGrid;

/// Cloud-to-cloud distance statistics.
#[derive(Clone, Copy, Debug, Default)]
pub struct C2CStats {
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub rms: f64,
    pub std_dev: f64,
    pub count: usize,
}

impl C2CStats {
    pub fn summary(&self) -> String {
        format!(
            "C2C: count {}  min {:.5}  max {:.5}  mean {:.5}  RMS {:.5}  sigma {:.5}",
            self.count, self.min, self.max, self.mean, self.rms, self.std_dev
        )
    }
}

fn summarize(mut dist: Vec<f64>) -> C2CStats {
    dist.retain(|d| d.is_finite());
    if dist.is_empty() {
        return C2CStats::default();
    }
    let n = dist.len();
    let sum: f64 = dist.iter().sum();
    let mean = sum / n as f64;
    let rms = (dist.iter().map(|d| d * d).sum::<f64>() / n as f64).sqrt();
    let var = dist.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / n as f64;
    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
    for d in &dist {
        min = min.min(*d);
        max = max.max(*d);
    }
    C2CStats {
        min,
        max,
        mean,
        rms,
        std_dev: var.sqrt(),
        count: n,
    }
}

/// Distance from every point of `a` to the nearest point of `b`.
pub fn c2c_distances(
    a: &CloudData,
    b: &CloudData,
    cell: f64,
    progress: &Progress,
) -> Result<(Vec<f32>, C2CStats)> {
    if a.is_empty() || b.is_empty() {
        return Err(Error::invalid(
            "both clouds need points for a cloud-to-cloud distance",
        ));
    }
    let grid = SpatialGrid::new(b, cell.max(1e-9));
    progress.set_total(a.len() as u64);
    let chunk = 16_384;
    let mut out: Vec<f32> = vec![f32::NAN; a.len()];
    let mut done = 0usize;
    while done < a.len() {
        progress.check()?;
        let end = (done + chunk).min(a.len());
        let part: Vec<f32> = (done..end)
            .into_par_iter()
            .map(|i| {
                let d = grid.knn_distances(a.point(i), 1, u32::MAX);
                d.first().map(|v| *v as f32).unwrap_or(f32::NAN)
            })
            .collect();
        out[done..end].copy_from_slice(&part);
        done = end;
        progress.set_done(done as u64);
    }
    let stats = summarize(out.iter().map(|v| *v as f64).collect());
    Ok((out, stats))
}

/// Surface roughness: distance of each point to the best-fit plane of its
/// neighbourhood (a cheap proxy for curvature).
pub fn roughness(data: &CloudData, k: usize, cell: f64, progress: &Progress) -> Result<Vec<f32>> {
    if data.is_empty() {
        return Err(Error::invalid("the cloud has no points"));
    }
    let grid = SpatialGrid::new(data, cell.max(1e-9));
    progress.set_total(data.len() as u64);
    let k = k.clamp(3, 64);
    let out: Vec<f32> = (0..data.len())
        .into_par_iter()
        .map(|i| {
            let dists = grid.knn_distances(data.point(i), k, i as u32);
            if dists.is_empty() {
                0.0
            } else {
                let mean = dists.iter().sum::<f64>() / dists.len() as f64;
                ((dists.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / dists.len() as f64)
                    .sqrt()
                    / mean.max(1e-12)) as f32
            }
        })
        .collect();
    progress.set_done(data.len() as u64);
    progress.check()?;
    Ok(out)
}

/// Local point density: points per cubic metre inside a neighbourhood sphere.
pub fn density(data: &CloudData, radius: f64, progress: &Progress) -> Result<Vec<f32>> {
    if data.is_empty() {
        return Err(Error::invalid("the cloud has no points"));
    }
    if !(radius > 0.0) {
        return Err(Error::invalid("the density radius must be positive"));
    }
    let grid = SpatialGrid::new(data, radius);
    progress.set_total(data.len() as u64);
    let volume = 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3);
    let out: Vec<f32> = (0..data.len())
        .into_par_iter()
        .map(|i| (grid.count_within(i as u32, radius) as f64 / volume) as f32)
        .collect();
    progress.set_done(data.len() as u64);
    progress.check()?;
    Ok(out)
}

/// Result of a 2.5D volume measurement between two clouds (or one cloud and a
/// reference height).
#[derive(Clone, Copy, Debug, Default)]
pub struct VolumeReport {
    pub grid_cell: f64,
    pub columns: usize,
    pub added: f64,
    pub removed: f64,
    pub net: f64,
    /// Height range of the difference grid.
    pub min_diff: f64,
    pub max_diff: f64,
}

impl VolumeReport {
    pub fn summary(&self) -> String {
        format!(
            "2.5D volume: added {:.3} m3, removed {:.3} m3, net {:.3} m3 over {} cells of {:.3} m",
            self.added, self.removed, self.net, self.columns, self.grid_cell
        )
    }
}

/// Computes a 2.5D grid difference between two clouds, column by column.
pub fn grid_volume(
    a: &CloudData,
    b: &CloudData,
    cell: f64,
    progress: &Progress,
) -> Result<VolumeReport> {
    if a.is_empty() || b.is_empty() {
        return Err(Error::invalid("2.5D volume needs two clouds with points"));
    }
    if !(cell > 0.0) || !cell.is_finite() {
        return Err(Error::invalid("the grid cell size must be positive"));
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for d in [a, b] {
        for i in 0..d.len() {
            let p = d.point(i);
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    if !lo.iter().all(|v| v.is_finite()) || !hi.iter().all(|v| v.is_finite()) {
        return Err(Error::invalid("the clouds have no finite coordinates"));
    }
    let nx = (((hi[0] - lo[0]) / cell).ceil() as usize).max(1);
    let ny = (((hi[1] - lo[1]) / cell).ceil() as usize).max(1);
    if nx.saturating_mul(ny) > 40_000_000 {
        return Err(Error::invalid(
            "the grid is too fine, increase the cell size",
        ));
    }
    let mut zmax_a: Vec<f32> = vec![f32::NEG_INFINITY; nx * ny];
    let mut zmin_a: Vec<f32> = vec![f32::INFINITY; nx * ny];
    let mut zmax_b: Vec<f32> = vec![f32::NEG_INFINITY; nx * ny];
    let mut zmin_b: Vec<f32> = vec![f32::INFINITY; nx * ny];
    let idx = |p: [f64; 3]| {
        let cx = (((p[0] - lo[0]) / cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
        let cy = (((p[1] - lo[1]) / cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
        cy * nx + cx
    };
    for i in 0..a.len() {
        if i % 262_144 == 0 {
            progress.check()?;
        }
        let p = a.point(i);
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let j = idx(p);
        let z = p[2] as f32;
        zmax_a[j] = zmax_a[j].max(z);
        zmin_a[j] = zmin_a[j].min(z);
    }
    for i in 0..b.len() {
        if i % 262_144 == 0 {
            progress.check()?;
        }
        let p = b.point(i);
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let j = idx(p);
        let z = p[2] as f32;
        zmax_b[j] = zmax_b[j].max(z);
        zmin_b[j] = zmin_b[j].min(z);
    }
    progress.set_done(progress.total());
    let (mut added, mut removed, mut columns) = (0.0, 0.0, 0usize);
    let (mut dmin, mut dmax) = (f64::INFINITY, f64::NEG_INFINITY);
    let area = cell * cell;
    for j in 0..nx * ny {
        if !zmax_a[j].is_finite() || !zmax_b[j].is_finite() {
            continue;
        }
        let diff = (zmax_a[j] - zmax_b[j]) as f64;
        if diff > 0.0 {
            added += diff * area;
        } else {
            removed += -diff * area;
        }
        dmin = dmin.min(diff);
        dmax = dmax.max(diff);
        columns += 1;
    }
    if columns == 0 {
        return Err(Error::invalid(
            "the two clouds share no grid cell, increase the cell size",
        ));
    }
    Ok(VolumeReport {
        grid_cell: cell,
        columns,
        added,
        removed,
        net: added - removed,
        min_diff: dmin,
        max_diff: dmax,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c2c_of_shifted_grids() {
        let mut a = CloudData::new();
        let mut b = CloudData::new();
        for i in 0..100 {
            a.push_point([i as f64, 0.0, 0.0]);
            b.push_point([i as f64 + 0.5, 0.0, 0.0]);
        }
        let (d, stats) = c2c_distances(&a, &b, 1.0, &Progress::new(1)).unwrap();
        assert_eq!(d.len(), 100);
        assert!((stats.min - 0.5).abs() < 1e-6);
        assert!((stats.max - 0.5).abs() < 1e-6);
    }

    #[test]
    fn grid_volume_of_a_step() {
        let mut a = CloudData::new();
        let mut b = CloudData::new();
        for x in 0..10 {
            for y in 0..10 {
                a.push_point([x as f64 * 0.5, y as f64 * 0.5, 2.0]);
                b.push_point([x as f64 * 0.5, y as f64 * 0.5, 1.0]);
            }
        }
        let r = grid_volume(&a, &b, 1.0, &Progress::new(1)).unwrap();
        // 10x10 points on a 0.5 m lattice inside a 1 m grid -> ~25 fully populated cells.
        assert!(r.net > 15.0 && r.net < 40.0, "net {}", r.net);
        assert!((r.min_diff - 1.0).abs() < 1e-6);
    }

    #[test]
    fn empty_inputs_are_errors() {
        let e = CloudData::new();
        let mut d = CloudData::new();
        d.push_point([0.0, 0.0, 0.0]);
        assert!(c2c_distances(&e, &d, 1.0, &Progress::new(1)).is_err());
        assert!(grid_volume(&e, &d, 1.0, &Progress::new(1)).is_err());
        assert!(density(&e, 1.0, &Progress::new(1)).is_err());
    }
}
