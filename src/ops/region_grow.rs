//! Region growing segmentation over PCA normals.
//!
//! Seeds are the points with the smoothest neighbourhood (lowest surface
//! variation); a cluster grows from a seed to every neighbour whose normal
//! deviates less than `angle_threshold_deg` and whose surface variation stays
//! below `curvature_threshold`, so two surfaces that meet at a crease are
//! never merged, even when they touch.
//!
//! The pass is UI-free: it takes a [`CloudData`] and returns one label per
//! point. Callers turn the labels into a `"Region"` scalar field, into child
//! clouds, or both.

use crate::cloud::CloudData;
use crate::error::{Error, Result};
use crate::job::Progress;

use super::grid::SpatialGrid;
use super::normals::{NormalOptions, estimate_normals};

/// Label of the points that belong to no accepted cluster.
pub const UNASSIGNED: u32 = u32::MAX;

/// Name of the scalar field the labels are written to.
pub const FIELD_NAME: &str = "Region";

/// Parameter set of the region-growing pass.
#[derive(Clone, Copy, Debug)]
pub struct RegionGrowOptions {
    /// Maximum normal deviation between neighbours, in degrees.
    pub angle_threshold_deg: f32,
    /// Maximum surface variation `λmin / (λ0 + λ1 + λ2)` of the local PCA;
    /// rougher points neither seed a cluster nor join one.
    pub curvature_threshold: f32,
    /// Clusters with fewer points are reported as [`UNASSIGNED`].
    pub min_cluster_size: usize,
    /// Neighbours inspected per point while growing.
    pub k_neighbors: usize,
}

impl Default for RegionGrowOptions {
    fn default() -> Self {
        Self {
            angle_threshold_deg: 15.0,
            curvature_threshold: 0.05,
            min_cluster_size: 50,
            k_neighbors: 20,
        }
    }
}

/// Outcome of one segmentation pass.
pub struct RegionGrowResult {
    /// One label per point, [`UNASSIGNED`] where no cluster was accepted.
    /// Accepted clusters are numbered `0..cluster_count` in seed order.
    pub labels: Vec<u32>,
    /// Number of clusters that survived `min_cluster_size`.
    pub cluster_count: usize,
    /// Points per cluster, indexed by label.
    pub sizes: Vec<usize>,
    /// `true` when the cloud had no usable normals and they were estimated.
    pub estimated_normals: bool,
}

impl RegionGrowResult {
    /// The labels as finite values for [`crate::cloud::ScalarField`]:
    /// cluster ids as they are, `-1` for unassigned points.
    pub fn region_values(&self) -> Vec<f32> {
        self.labels
            .iter()
            .map(|&l| if l == UNASSIGNED { -1.0 } else { l as f32 })
            .collect()
    }

    /// Point indices of one cluster, in ascending order.
    pub fn cluster_indices(&self, label: u32) -> Vec<u32> {
        self.labels
            .iter()
            .enumerate()
            .filter(|(_, l)| **l == label)
            .map(|(i, _)| i as u32)
            .collect()
    }

    /// Every cluster as `(label, indices)`, largest first (ties by label).
    pub fn clusters(&self) -> Vec<(u32, Vec<u32>)> {
        let mut out: Vec<(u32, Vec<u32>)> = (0..self.cluster_count as u32)
            .map(|l| (l, self.cluster_indices(l)))
            .collect();
        out.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(&b.0)));
        out
    }
}

/// Segments `data` with region growing; see [`RegionGrowOptions`].
pub fn region_grow(
    data: &CloudData,
    opts: &RegionGrowOptions,
    progress: &Progress,
) -> Result<RegionGrowResult> {
    let n = data.len();
    if n == 0 {
        return Err(Error::invalid("the cloud has no points"));
    }
    if opts.k_neighbors == 0 {
        return Err(Error::invalid("k_neighbors must be at least 1"));
    }
    if !(opts.angle_threshold_deg.is_finite() && opts.angle_threshold_deg > 0.0) {
        return Err(Error::invalid("the angle threshold must be positive"));
    }
    if opts.angle_threshold_deg > 90.0 {
        return Err(Error::invalid(
            "the angle threshold cannot exceed 90 degrees",
        ));
    }
    if !(opts.curvature_threshold.is_finite() && opts.curvature_threshold >= 0.0) {
        return Err(Error::invalid("the curvature threshold cannot be negative"));
    }

    progress.set_total(n as u64);
    progress.set_stage("estimating spacing");
    let spacing = typical_spacing(data, opts.k_neighbors);
    let radius = spacing * (1.0 + (opts.k_neighbors as f64 / std::f64::consts::PI).sqrt());
    let grid = SpatialGrid::new(data, radius);

    progress.set_stage("PCA normals");
    let (normals, valid, estimated_normals) = match stored_normals(data) {
        Some((normals, valid)) => (normals.to_vec(), valid.to_vec(), false),
        None => {
            let opts = NormalOptions {
                k: opts.k_neighbors,
                radius,
                orient_towards: None,
            };
            let estimated = estimate_normals(data, &opts, progress)?;
            (estimated.normals, estimated.valid, true)
        }
    };

    progress.set_stage("surface variation");
    let curvature = surface_variation(data, &grid, &normals, &valid, radius, progress)?;

    progress.set_stage("region growing");
    let cos_threshold = opts.angle_threshold_deg.to_radians().cos();
    let mut labels = vec![UNASSIGNED; n];
    let mut next_label = 0u32;
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_unstable_by(|&a, &b| {
        curvature[a as usize]
            .total_cmp(&curvature[b as usize])
            .then(a.cmp(&b))
    });

    let mut stack: Vec<u32> = Vec::new();
    for (step, &seed) in order.iter().enumerate() {
        if step % 1024 == 0 {
            progress.check()?;
            progress.set_done(step as u64);
        }
        if labels[seed as usize] != UNASSIGNED
            || valid[seed as usize] == 0
            || curvature[seed as usize] > opts.curvature_threshold
        {
            continue;
        }
        labels[seed as usize] = next_label;
        stack.push(seed);
        let mut popped = 0usize;
        while let Some(i) = stack.pop() {
            popped += 1;
            if popped.is_multiple_of(4096) {
                progress.check()?;
            }
            let ni = normals[i as usize];
            let neighbours = grid.knn_with_index(data.point(i as usize), opts.k_neighbors, i);
            for (_, j) in neighbours {
                let j = j as usize;
                if labels[j] != UNASSIGNED || valid[j] == 0 {
                    continue;
                }
                // Stored normals are not always consistently oriented, so the
                // angle test is sign agnostic.
                let nj = normals[j];
                let dot = ni[0] * nj[0] + ni[1] * nj[1] + ni[2] * nj[2];
                if dot.abs() >= cos_threshold && curvature[j] <= opts.curvature_threshold {
                    labels[j] = next_label;
                    stack.push(j as u32);
                }
            }
        }
        next_label += 1;
    }
    progress.set_done(n as u64);

    let (labels, cluster_count, sizes) = keep_large_clusters(labels, next_label, opts);
    Ok(RegionGrowResult {
        labels,
        cluster_count,
        sizes,
        estimated_normals,
    })
}

/// Renumbers the clusters that reach `min_cluster_size` and drops the rest.
fn keep_large_clusters(
    mut labels: Vec<u32>,
    raw_count: u32,
    opts: &RegionGrowOptions,
) -> (Vec<u32>, usize, Vec<usize>) {
    let mut sizes = vec![0usize; raw_count as usize];
    for &label in &labels {
        if label != UNASSIGNED {
            sizes[label as usize] += 1;
        }
    }
    let mut remap = vec![UNASSIGNED; raw_count as usize];
    let mut kept = 0u32;
    for (old, &size) in sizes.iter().enumerate() {
        if size >= opts.min_cluster_size {
            remap[old] = kept;
            kept += 1;
        }
    }
    let mut dense = vec![0usize; kept as usize];
    for label in &mut labels {
        if *label == UNASSIGNED {
            continue;
        }
        let new = remap[*label as usize];
        *label = new;
        if new != UNASSIGNED {
            dense[new as usize] += 1;
        }
    }
    (labels, kept as usize, dense)
}

/// Reuses the normals of the cloud when enough of them are valid.
fn stored_normals(data: &CloudData) -> Option<(&[[f32; 3]], &[u8])> {
    let normals = data.normals.as_deref()?;
    if normals.len() != data.len() {
        return None;
    }
    match data.normals_valid.as_deref() {
        Some(valid) if valid.len() == data.len() => {
            let valid_count = valid.iter().filter(|v| **v != 0).count();
            (valid_count * 2 >= data.len()).then_some((normals, valid))
        }
        // Without a validity mask every stored normal is trusted.
        _ => Some((normals, &[][..])),
    }
}

/// Surface variation `λmin / (λ0 + λ1 + λ2)` of each point's neighbourhood,
/// computed from the offsets projected onto the point normal (across the
/// surface) and onto its tangent plane, so no eigendecomposition is needed.
/// Invalid or too-sparse neighbourhoods get `INFINITY`.
fn surface_variation(
    data: &CloudData,
    grid: &SpatialGrid,
    normals: &[[f32; 3]],
    valid: &[u8],
    radius: f64,
    progress: &Progress,
) -> Result<Vec<f32>> {
    let n = data.len();
    let mut curvature = vec![f32::INFINITY; n];
    for i in 0..n {
        if i % 4096 == 0 {
            progress.check()?;
        }
        let is_valid = valid.is_empty() || valid[i] != 0;
        if !is_valid {
            continue;
        }
        let p = data.point(i);
        let normal = normals[i];
        let neighbours = grid.within(p, radius, Some(i as u32));
        if neighbours.len() < 3 {
            continue;
        }
        // λmin and λ0 + λ1 of the neighbourhood covariance without a full
        // eigendecomposition: project the offsets onto the normal and onto
        // the tangent plane, then use the classic λmin / (λ0 + λ1 + λ2).
        let (t1, t2) = tangent_basis(normal);
        let mut across = 0.0f64;
        let mut along = 0.0f64;
        for &j in &neighbours {
            let q = data.point(j as usize);
            let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
            let dn = d[0] * normal[0] as f64 + d[1] * normal[1] as f64 + d[2] * normal[2] as f64;
            let d1 = d[0] * t1[0] + d[1] * t1[1] + d[2] * t1[2];
            let d2 = d[0] * t2[0] + d[1] * t2[1] + d[2] * t2[2];
            across += dn * dn;
            along += d1 * d1 + d2 * d2;
        }
        let total = across + along;
        if total > 0.0 {
            curvature[i] = (across / total) as f32;
        } else {
            curvature[i] = 0.0;
        }
    }
    Ok(curvature)
}

/// Two unit vectors spanning the plane orthogonal to `normal`.
fn tangent_basis(normal: [f32; 3]) -> ([f64; 3], [f64; 3]) {
    let n = [normal[0] as f64, normal[1] as f64, normal[2] as f64];
    let helper = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t1 = normalize(cross(n, helper));
    let t2 = normalize(cross(n, t1));
    (t1, t2)
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-12 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [1.0, 0.0, 0.0]
    }
}

/// Median distance to the `k`-th neighbour over an evenly spaced sample of
/// points; robust against a few isolated fliers.
fn typical_spacing(data: &CloudData, k: usize) -> f64 {
    let n = data.len();
    let size = data.bounds().size();
    let diag = (size[0] * size[0] + size[1] * size[1] + size[2] * size[2]).sqrt();
    let diag = if diag.is_finite() && diag > 0.0 {
        diag
    } else {
        1.0
    };
    // A coarse grid keeps the probe cheap and its reach (eight cells) large
    // enough for aerial as well as indoor scans.
    let grid = SpatialGrid::new(data, diag / 64.0);
    let samples = n.min(1024);
    let step = (n / samples).max(1);
    let mut distances = Vec::with_capacity(samples);
    let mut i = 0;
    while i < n && distances.len() < samples {
        if let Some((d, _)) = grid
            .knn_with_index(data.point(i), k.clamp(1, 16), i as u32)
            .pop()
            && d.is_finite()
            && d > 0.0
        {
            distances.push(d);
        }
        i += step;
    }
    let fallback = diag / 200.0;
    if distances.is_empty() {
        return fallback;
    }
    distances.sort_by(f64::total_cmp);
    let median = distances[distances.len() / 2];
    median.max(diag / 2000.0).min(diag / 8.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lattice(n: usize, map: impl Fn(f64, f64) -> [f64; 3]) -> CloudData {
        let mut data = CloudData::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                let u = -10.0 + 20.0 * i as f64 / (n - 1) as f64;
                let v = -10.0 + 20.0 * j as f64 / (n - 1) as f64;
                data.push_point(map(u, v));
            }
        }
        data.ensure_aligned();
        data
    }

    #[test]
    fn two_crossing_surfaces_grow_into_separate_clusters() {
        let mut floor = lattice(40, |x, y| [500_000.0 + x, 4_100_000.0 + y, 120.0]);
        let wall = lattice(40, |x, z| [500_000.0 + x, 4_100_000.0, 110.0 + z]);
        floor.append(&wall);
        let progress = Progress::new(1);
        let result = region_grow(&floor, &RegionGrowOptions::default(), &progress).expect("grow");
        assert!(result.cluster_count >= 2, "clusters: {:?}", result.sizes);
        let floor = result.labels[0];
        let wall = result.labels[1600];
        assert_ne!(floor, UNASSIGNED);
        assert_ne!(wall, UNASSIGNED);
        assert_ne!(floor, wall, "the crease must split the two surfaces");
        let assigned: usize = result.sizes.iter().sum();
        assert!(
            assigned * 10 >= 1600 * 9,
            "assigned {assigned} of 1600, clusters: {:?}",
            result.sizes
        );
        assert!(result.estimated_normals);
    }

    #[test]
    fn small_clusters_are_left_unassigned() {
        let mut data = lattice(40, |x, y| [x, y, 0.0]);
        let patch = lattice(5, |x, y| [100.0 + 0.1 * x, y, 0.0]);
        data.append(&patch);
        let opts = RegionGrowOptions {
            min_cluster_size: 50,
            ..Default::default()
        };
        let result = region_grow(&data, &opts, &Progress::new(1)).expect("grow");
        assert_eq!(result.cluster_count, 1);
        assert!(
            result.labels[1600..].iter().all(|l| *l == UNASSIGNED),
            "the small patch must stay unassigned"
        );
        assert_eq!(result.region_values()[1600], -1.0);
    }

    #[test]
    fn stored_normals_are_reused() {
        let mut data = lattice(24, |x, y| [x, y, 0.0]);
        data.normals = Some(vec![[0.0, 0.0, 1.0]; data.len()]);
        data.normals_valid = Some(vec![1; data.len()]);
        let result = region_grow(&data, &RegionGrowOptions::default(), &Progress::new(1)).unwrap();
        assert!(!result.estimated_normals);
        assert_eq!(result.cluster_count, 1, "clusters: {:?}", result.sizes);
        assert_eq!(result.sizes[0], data.len(), "clusters: {:?}", result.sizes);
    }

    #[test]
    fn degenerate_parameters_are_rejected() {
        let data = lattice(8, |x, y| [x, y, 0.0]);
        let progress = Progress::new(1);
        assert!(region_grow(&CloudData::new(), &RegionGrowOptions::default(), &progress).is_err());
        for opts in [
            RegionGrowOptions {
                k_neighbors: 0,
                ..Default::default()
            },
            RegionGrowOptions {
                angle_threshold_deg: 0.0,
                ..Default::default()
            },
            RegionGrowOptions {
                angle_threshold_deg: 120.0,
                ..Default::default()
            },
            RegionGrowOptions {
                curvature_threshold: -1.0,
                ..Default::default()
            },
        ] {
            assert!(region_grow(&data, &opts, &progress).is_err(), "{opts:?}");
        }
    }
}
