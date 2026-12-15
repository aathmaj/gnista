//! Progressive morphological ground filter (PMF-style) for LiDAR point clouds.
//!
//! Builds a 2D minimum-elevation grid on XY, applies multi-scale morphological
//! opening to suppress buildings and vegetation without eroding terrain ridges,
//! and classifies points within an elevation + slope tolerance as ASPRS Ground
//! (`2`) vs. Unclassified (`1`).

use std::collections::HashMap;

use crate::cloud::CloudData;
use crate::error::{Error, Result};
use crate::job::Progress;

/// Name of the scalar field written by the ground filter (`1.0` = ground, `0.0` = non-ground).
pub const FIELD_NAME: &str = "Ground";

/// ASPRS classification code for Ground.
pub const CLASS_GROUND: u8 = 2;

/// ASPRS classification code for Unclassified.
pub const CLASS_UNCLASSIFIED: u8 = 1;

/// Parameters for ground classification.
#[derive(Clone, Copy, Debug)]
pub struct GroundFilterOptions {
    /// Grid cell size in world units; `<= 0.0` auto-estimates from cloud bounds.
    pub grid_size: f64,
    /// Maximum vertical distance above the estimated ground surface to accept.
    pub max_height_diff: f64,
    /// Slope tolerance multiplier applied per horizontal distance from cell centre.
    pub slope_threshold: f64,
}

impl Default for GroundFilterOptions {
    fn default() -> Self {
        Self {
            grid_size: 0.0,
            max_height_diff: 0.45,
            slope_threshold: 0.35,
        }
    }
}

/// Outcome of the ground filter pass.
pub struct GroundFilterResult {
    /// `true` for points classified as ground.
    pub is_ground: Vec<bool>,
    /// Number of ground points.
    pub ground_count: usize,
    /// Number of non-ground points.
    pub non_ground_count: usize,
    /// Effective grid cell size used.
    pub grid_size_used: f64,
}

impl GroundFilterResult {
    /// Binary mask encoded as `f32` (`1.0` = ground, `0.0` = non-ground).
    pub fn ground_values(&self) -> Vec<f32> {
        self.is_ground
            .iter()
            .map(|&g| if g { 1.0 } else { 0.0 })
            .collect()
    }

    /// Indices of ground points in ascending order.
    pub fn ground_indices(&self) -> Vec<u32> {
        self.is_ground
            .iter()
            .enumerate()
            .filter(|(_, g)| **g)
            .map(|(i, _)| i as u32)
            .collect()
    }

    /// Indices of non-ground points in ascending order.
    pub fn non_ground_indices(&self) -> Vec<u32> {
        self.is_ground
            .iter()
            .enumerate()
            .filter(|(_, g)| !**g)
            .map(|(i, _)| i as u32)
            .collect()
    }
}

/// Classifies ground vs. non-ground points in `data`.
pub fn classify_ground(
    data: &CloudData,
    opts: &GroundFilterOptions,
    progress: &Progress,
) -> Result<GroundFilterResult> {
    let n = data.len();
    if n == 0 {
        return Err(Error::invalid("the cloud has no points"));
    }
    if !opts.grid_size.is_finite() || opts.grid_size < 0.0 {
        return Err(Error::invalid("grid_size must be non-negative"));
    }
    if !opts.max_height_diff.is_finite() || opts.max_height_diff <= 0.0 {
        return Err(Error::invalid("max_height_diff must be positive"));
    }
    if !opts.slope_threshold.is_finite() || opts.slope_threshold < 0.0 {
        return Err(Error::invalid("slope_threshold must be non-negative"));
    }

    let bounds = data.bounds();
    let grid_size = if opts.grid_size > 0.0 {
        opts.grid_size
    } else {
        let span_xy = (bounds.size()[0].hypot(bounds.size()[1])).max(1e-3);
        (span_xy / 60.0).clamp(0.25, 5.0)
    };

    progress.set_total(n as u64);
    progress.set_stage("building elevation grid");

    let mut min_z: HashMap<(i64, i64), f64> = HashMap::new();
    for i in 0..n {
        if i.is_multiple_of(8192) {
            progress.check()?;
        }
        let p = data.point(i);
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let key = cell_xy(p[0], p[1], grid_size);
        min_z
            .entry(key)
            .and_modify(|z| *z = z.min(p[2]))
            .or_insert(p[2]);
    }

    if min_z.is_empty() {
        return Err(Error::invalid("no finite points found"));
    }

    progress.set_stage("morphological opening");
    // Multi-scale morphological opening (window radii 1, 2, 4 cells) removes
    // elevated structures while retaining terrain slopes.
    let mut surface = min_z.clone();
    for radius in [1i64, 2, 4] {
        progress.check()?;
        let dh_limit = opts.max_height_diff + opts.slope_threshold * (radius as f64 * grid_size);
        let opened = morph_open(&surface, radius);
        for (&cell, z) in &mut surface {
            if let Some(&oz) = opened.get(&cell)
                && (*z - oz) > dh_limit
            {
                *z = oz;
            }
        }
    }

    progress.set_stage("classifying points");
    let mut is_ground = vec![false; n];
    let mut ground_count = 0usize;
    for (i, flag) in is_ground.iter_mut().enumerate() {
        if i.is_multiple_of(4096) {
            progress.check()?;
            progress.set_done(i as u64);
        }
        let p = data.point(i);
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let key = cell_xy(p[0], p[1], grid_size);
        let Some(&ground_z) = surface.get(&key) else {
            continue;
        };
        let cx = (key.0 as f64 + 0.5) * grid_size;
        let cy = (key.1 as f64 + 0.5) * grid_size;
        let horiz = (p[0] - cx).hypot(p[1] - cy);
        let tol = opts.max_height_diff + opts.slope_threshold * horiz;
        if (p[2] - ground_z) <= tol {
            *flag = true;
            ground_count += 1;
        }
    }
    progress.set_done(n as u64);

    Ok(GroundFilterResult {
        is_ground,
        ground_count,
        non_ground_count: n - ground_count,
        grid_size_used: grid_size,
    })
}

fn cell_xy(x: f64, y: f64, size: f64) -> (i64, i64) {
    ((x / size).floor() as i64, (y / size).floor() as i64)
}

fn morph_open(grid: &HashMap<(i64, i64), f64>, radius: i64) -> HashMap<(i64, i64), f64> {
    let mut eroded = HashMap::with_capacity(grid.len());
    for &(cx, cy) in grid.keys() {
        let mut min_v = f64::INFINITY;
        for dx in -radius..=radius {
            for dy in -radius..=radius {
                if let Some(&v) = grid.get(&(cx + dx, cy + dy)) {
                    min_v = min_v.min(v);
                }
            }
        }
        if min_v.is_finite() {
            eroded.insert((cx, cy), min_v);
        }
    }

    let mut dilated = HashMap::with_capacity(grid.len());
    for &(cx, cy) in grid.keys() {
        let mut max_v = f64::NEG_INFINITY;
        for dx in -radius..=radius {
            for dy in -radius..=radius {
                if let Some(&v) = eroded.get(&(cx + dx, cy + dy)) {
                    max_v = max_v.max(v);
                }
            }
        }
        if max_v.is_finite() {
            dilated.insert((cx, cy), max_v);
        }
    }
    dilated
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_ground_plane_from_elevated_canopy() {
        let mut data = CloudData::new();
        // 10x10 ground grid at z = 0..0.1
        for ix in 0..10 {
            for iy in 0..10 {
                data.push_point([ix as f64, iy as f64, 0.05]);
            }
        }
        // Elevated roof/canopy at z = 5.0
        for ix in 3..7 {
            for iy in 3..7 {
                data.push_point([ix as f64, iy as f64, 5.0]);
            }
        }

        let opts = GroundFilterOptions {
            grid_size: 1.5,
            max_height_diff: 0.4,
            slope_threshold: 0.25,
        };
        let res = classify_ground(&data, &opts, &Progress::new(1)).expect("ground");
        assert_eq!(res.ground_count, 100);
        assert_eq!(res.non_ground_count, 16);
        assert!(res.is_ground[..100].iter().all(|&g| g));
        assert!(res.is_ground[100..].iter().all(|&g| !g));
    }

    #[test]
    fn rejects_invalid_options() {
        let p = Progress::new(1);
        assert!(classify_ground(&CloudData::new(), &GroundFilterOptions::default(), &p).is_err());
    }
}
