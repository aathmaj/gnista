//! Euclidean connected-components clustering over a uniform spatial grid.
//!
//! Points within `radius` of each other are grouped into connected components;
//! components smaller than `min_cluster_size` are left as [`UNASSIGNED`].

use crate::cloud::CloudData;
use crate::error::{Error, Result};
use crate::job::Progress;

use super::grid::SpatialGrid;

/// Label of points that belong to no accepted cluster.
pub const UNASSIGNED: u32 = u32::MAX;

/// Name of the scalar field written by connected-components clustering.
pub const FIELD_NAME: &str = "Cluster";

/// Parameters for Euclidean connected-components clustering.
#[derive(Clone, Copy, Debug)]
pub struct ClusterOptions {
    /// Neighbourhood radius in world units; `<= 0.0` auto-estimates from bounds.
    pub radius: f64,
    /// Minimum number of points required to keep a cluster.
    pub min_cluster_size: usize,
}

impl Default for ClusterOptions {
    fn default() -> Self {
        Self {
            radius: 0.0,
            min_cluster_size: 30,
        }
    }
}

/// Result of connected-components clustering.
pub struct ClusterResult {
    /// One label per point (`0..cluster_count`), or [`UNASSIGNED`].
    pub labels: Vec<u32>,
    /// Number of accepted clusters.
    pub cluster_count: usize,
    /// Point count per accepted cluster, indexed by label.
    pub sizes: Vec<usize>,
    /// Effective search radius used (useful when auto-estimated).
    pub radius_used: f64,
}

impl ClusterResult {
    /// Labels encoded as finite `f32` values (`-1.0` for unassigned points).
    pub fn cluster_values(&self) -> Vec<f32> {
        self.labels
            .iter()
            .map(|&l| if l == UNASSIGNED { -1.0 } else { l as f32 })
            .collect()
    }

    /// Indices of all points belonging to `label` in ascending order.
    pub fn cluster_indices(&self, label: u32) -> Vec<u32> {
        self.labels
            .iter()
            .enumerate()
            .filter(|(_, l)| **l == label)
            .map(|(i, _)| i as u32)
            .collect()
    }

    /// Every accepted cluster as `(label, indices)`, largest first.
    pub fn clusters(&self) -> Vec<(u32, Vec<u32>)> {
        let mut out: Vec<(u32, Vec<u32>)> = (0..self.cluster_count as u32)
            .map(|l| (l, self.cluster_indices(l)))
            .collect();
        out.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(&b.0)));
        out
    }
}

/// Clusters `data` into spatially connected components.
pub fn euclidean_cluster(
    data: &CloudData,
    opts: &ClusterOptions,
    progress: &Progress,
) -> Result<ClusterResult> {
    let n = data.len();
    if n == 0 {
        return Err(Error::invalid("the cloud has no points"));
    }
    if !opts.radius.is_finite() || opts.radius < 0.0 {
        return Err(Error::invalid("cluster radius must be non-negative"));
    }
    if opts.min_cluster_size == 0 {
        return Err(Error::invalid("min_cluster_size must be at least 1"));
    }

    let radius = if opts.radius > 0.0 {
        opts.radius
    } else {
        let diag = data.bounds().diagonal();
        (diag / 120.0).max(1e-3)
    };

    progress.set_total(n as u64);
    progress.set_stage("building spatial grid");
    let grid = SpatialGrid::new(data, radius);

    progress.set_stage("clustering components");
    let mut visited = vec![false; n];
    let mut labels = vec![UNASSIGNED; n];
    let mut sizes = Vec::new();
    let mut next_label = 0u32;
    let mut queue = Vec::new();
    let mut component = Vec::new();
    let mut processed = 0u64;

    for seed in 0..n {
        if visited[seed] {
            continue;
        }
        visited[seed] = true;
        processed += 1;
        if processed.is_multiple_of(1024) {
            progress.check()?;
            progress.set_done(processed);
        }

        let p0 = data.point(seed);
        if !p0.iter().all(|v| v.is_finite()) {
            continue;
        }

        queue.clear();
        component.clear();
        queue.push(seed as u32);
        component.push(seed as u32);

        let mut head = 0usize;
        while head < queue.len() {
            if head.is_multiple_of(512) {
                progress.check()?;
            }
            let curr = queue[head];
            head += 1;
            let p = data.point(curr as usize);
            for nb in grid.within(p, radius, Some(curr)) {
                let idx = nb as usize;
                if !visited[idx] {
                    visited[idx] = true;
                    processed += 1;
                    queue.push(nb);
                    component.push(nb);
                }
            }
        }

        if component.len() >= opts.min_cluster_size {
            for &idx in &component {
                labels[idx as usize] = next_label;
            }
            sizes.push(component.len());
            next_label += 1;
        }
    }

    progress.set_done(n as u64);
    Ok(ClusterResult {
        labels,
        cluster_count: next_label as usize,
        sizes,
        radius_used: radius,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_blobs() -> CloudData {
        let mut d = CloudData::new();
        for ix in 0..4 {
            for iy in 0..4 {
                d.push_point([ix as f64 * 0.2, iy as f64 * 0.2, 0.0]);
            }
        }
        for ix in 0..4 {
            for iy in 0..4 {
                d.push_point([10.0 + ix as f64 * 0.2, iy as f64 * 0.2, 0.0]);
            }
        }
        // Two isolated outlier points
        d.push_point([50.0, 50.0, 0.0]);
        d.push_point([50.1, 50.0, 0.0]);
        d
    }

    #[test]
    fn separates_disconnected_blobs_and_drops_noise() {
        let data = two_blobs();
        let opts = ClusterOptions {
            radius: 0.35,
            min_cluster_size: 5,
        };
        let res = euclidean_cluster(&data, &opts, &Progress::new(1)).expect("cluster");
        assert_eq!(res.cluster_count, 2);
        assert_eq!(res.sizes, vec![16, 16]);
        assert_eq!(res.labels[32], UNASSIGNED);
        assert_eq!(res.labels[33], UNASSIGNED);
    }

    #[test]
    fn rejects_invalid_inputs() {
        let p = Progress::new(1);
        assert!(euclidean_cluster(&CloudData::new(), &ClusterOptions::default(), &p).is_err());
        let mut d = CloudData::new();
        d.push_point([0.0, 0.0, 0.0]);
        assert!(
            euclidean_cluster(
                &d,
                &ClusterOptions {
                    radius: -1.0,
                    min_cluster_size: 1
                },
                &p
            )
            .is_err()
        );
    }
}
