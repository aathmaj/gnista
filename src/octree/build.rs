//! Parallel octree construction over a generic point accessor.
//!
//! The builder works in two phases so it never materializes more than one
//! level of child index arrays at a time:
//!
//! 1. Classify every point into (node, child slot) for the current level.
//! 2. Either emit a leaf chunk for a node (if it fits the budget) or push its
//!    points down to the next level.

use rayon::prelude::*;

use super::node::FlatNode;
use crate::cloud::Aabb;

/// Everything a caller must provide to index a point source.
pub trait PointAccess: Sync {
    fn len(&self) -> usize;
    fn point(&self, i: u32) -> [f64; 3];
}

impl PointAccess for crate::cloud::CloudData {
    fn len(&self) -> usize {
        self.x.len()
    }
    fn point(&self, i: u32) -> [f64; 3] {
        [self.x[i as usize], self.y[i as usize], self.z[i as usize]]
    }
}

/// Progress callback: `(fraction, message)`.
pub type ProgressFn<'a> = &'a dyn Fn(f32, &'static str) -> bool;

/// Result of a build: nodes in breadth-first order plus the leaf chunks.
pub struct OctreeBuild {
    pub nodes: Vec<FlatNode>,
    /// Points per leaf chunk, in chunk id order.
    pub chunks: Vec<Vec<u32>>,
    pub bounds: Aabb,
    pub max_level: u8,
}

/// Builds an octree, splitting nodes until each leaf holds `max_points`.
///
/// Returns `None` if the caller aborted through the progress callback.
pub fn build(
    source: &dyn PointAccess,
    bounds: Aabb,
    max_points: usize,
    progress: Option<ProgressFn<'_>>,
) -> Option<OctreeBuild> {
    let n = source.len();
    let max_points = max_points.max(1);
    let root_box = bounds.cube();
    let mut nodes: Vec<FlatNode> = Vec::new();
    let mut chunks: Vec<Vec<u32>> = Vec::new();
    if n == 0 {
        nodes.push(FlatNode {
            first_child: u32::MAX,
            child_count: 0,
            is_leaf: 1,
            lod: 0,
            chunk: 0,
            level: 0,
            lod_subdiv: 0,
            point_count: 0,
            min: root_box.min,
            max: root_box.max,
        });
        chunks.push(Vec::new());
        return Some(OctreeBuild {
            nodes,
            chunks,
            bounds,
            max_level: 0,
        });
    }

    // Level arrays: node indices per level (all point to entries in `nodes`).
    // We process breadth first, so a parent's children are contiguous.
    nodes.push(FlatNode {
        first_child: u32::MAX,
        child_count: 0,
        is_leaf: 0,
        lod: 0,
        chunk: u32::MAX,
        level: 0,
        lod_subdiv: 0,
        point_count: n as u32,
        min: root_box.min,
        max: root_box.max,
    });

    // Point payload of the node being split (only for internal nodes).
    let mut work: Vec<(u32, Vec<u32>)> = vec![(0, (0..n as u32).collect())];
    // Guard against pathological inputs forcing an unbounded descent.
    const MAX_LEVEL: u8 = 30;
    let mut max_level = 0u8;
    let mut chunk_count = 0u32;

    while !work.is_empty() {
        if let Some(p) = progress {
            let done = work.iter().map(|(_, v)| v.len()).sum::<usize>();
            if !p(1.0 - (done as f32 / n as f32), "Building octree") {
                return None;
            }
        }
        // Split decisions are made per node from its own point count.
        let leaf_flags: Vec<bool> = work
            .par_iter()
            .map(|(id, idx)| {
                idx.len() <= max_points || nodes[*id as usize].level >= MAX_LEVEL || idx.len() <= 1
            })
            .collect();

        // 1. Emit leaves.
        for ((node_id, idx), is_leaf) in work.iter().zip(&leaf_flags) {
            if *is_leaf {
                let node = &mut nodes[*node_id as usize];
                node.is_leaf = 1;
                node.chunk = chunk_count;
                chunks.push(idx.clone());
                chunk_count += 1;
                max_level = max_level.max(node.level);
            }
        }

        // 2. Push the remaining points down one level.
        let to_split: Vec<&(u32, Vec<u32>)> = work
            .iter()
            .zip(&leaf_flags)
            .filter(|(_, leaf)| !**leaf)
            .map(|(w, _)| w)
            .collect();
        if to_split.is_empty() {
            break;
        }

        let mut children_boxes: Vec<[([f64; 3], [f64; 3]); 8]> = Vec::with_capacity(to_split.len());
        for (node_id, _) in &to_split {
            let node = &nodes[*node_id as usize];
            children_boxes.push(subdivide(&node.min, &node.max));
        }

        let classified: Vec<[Vec<u32>; 8]> = to_split
            .par_iter()
            .enumerate()
            .map(|(k, (_, idx))| {
                let boxes = &children_boxes[k];
                let mut buckets: [Vec<u32>; 8] = Default::default();
                let cap = idx.len() / 8 + 1;
                for b in buckets.iter_mut() {
                    b.reserve(cap);
                }
                for &pi in idx {
                    let p = source.point(pi);
                    buckets[child_slot(&p, boxes)].push(pi);
                }
                buckets
            })
            .collect();

        let mut next_work: Vec<(u32, Vec<u32>)> = Vec::with_capacity(to_split.len() * 8);
        for ((node_id, _), buckets) in to_split.iter().zip(classified) {
            let parent_i = *node_id as usize;
            let level = nodes[parent_i].level.saturating_add(1);
            max_level = max_level.max(level);
            // Reserve all 8 child slots up-front so they stay contiguous.
            let own_boxes = subdivide(&nodes[parent_i].min, &nodes[parent_i].max);
            let first_child = nodes.len() as u32;
            nodes[parent_i].child_count = 8;
            nodes[parent_i].first_child = first_child;
            for (k, bucket) in buckets.into_iter().enumerate() {
                let (mn, mx) = own_boxes[k];
                nodes.push(FlatNode {
                    first_child: u32::MAX,
                    child_count: 0,
                    is_leaf: 0,
                    lod: 0,
                    chunk: u32::MAX,
                    level,
                    lod_subdiv: 0,
                    point_count: bucket.len() as u32,
                    min: mn,
                    max: mx,
                });
                if !bucket.is_empty() {
                    next_work.push((nodes.len() as u32 - 1, bucket));
                }
            }
        }
        work = next_work;
    }

    Some(OctreeBuild {
        nodes,
        chunks,
        bounds,
        max_level,
    })
}

/// Splits a cube into its 8 octants ordered as `(x, y, z)` bits.
pub fn subdivide(min: &[f64; 3], max: &[f64; 3]) -> [([f64; 3], [f64; 3]); 8] {
    let c = [
        min[0] + (max[0] - min[0]) * 0.5,
        min[1] + (max[1] - min[1]) * 0.5,
        min[2] + (max[2] - min[2]) * 0.5,
    ];
    let mut out = [([0.0; 3], [0.0; 3]); 8];
    for k in 0..8 {
        let (bx, by, bz) = (k & 1, (k >> 1) & 1, (k >> 2) & 1);
        let mn = [
            if bx == 1 { c[0] } else { min[0] },
            if by == 1 { c[1] } else { min[1] },
            if bz == 1 { c[2] } else { min[2] },
        ];
        let mx = [
            if bx == 1 { max[0] } else { c[0] },
            if by == 1 { max[1] } else { c[1] },
            if bz == 1 { max[2] } else { c[2] },
        ];
        out[k] = (mn, mx);
    }
    out
}

/// Determines the child slot for a point. Points exactly on the split planes
/// go to the upper octant, and points outside the box are clamped to the
/// nearest octant so a rogue coordinate can never break the traversal.
#[inline]
pub fn child_slot(p: &[f64; 3], boxes: &[([f64; 3], [f64; 3]); 8]) -> usize {
    let center = [
        boxes[0].0[0] * 0.5 + boxes[7].1[0] * 0.5,
        boxes[0].0[1] * 0.5 + boxes[7].1[1] * 0.5,
        boxes[0].0[2] * 0.5 + boxes[7].1[2] * 0.5,
    ];
    let bx = if p[0] >= center[0] { 1 } else { 0 };
    let by = if p[1] >= center[1] { 1 } else { 0 };
    let bz = if p[2] >= center[2] { 1 } else { 0 };
    bx + (by << 1) + (bz << 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::CloudData;

    fn cloud(n: usize) -> CloudData {
        let mut d = CloudData::new();
        let mut seed = 12345u64;
        for _ in 0..n {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let f = |s: u64| ((s >> 33) as f64 / (1u64 << 31) as f64) * 10.0;
            d.push_point([f(seed), f(seed >> 11), f(seed >> 23)]);
        }
        d
    }

    #[test]
    fn every_point_lands_in_exactly_one_leaf() {
        let d = cloud(5000);
        let b = build(&d, d.bounds(), 32, None).unwrap();
        let mut seen = vec![0u32; d.len()];
        let mut total = 0;
        for chunk in &b.chunks {
            for &i in chunk {
                seen[i as usize] += 1;
                total += 1;
                let p = d.point(i as usize);
                let leaf = b.nodes.iter().find(|n| {
                    n.is_leaf == 1 && n.chunk != u32::MAX && b.chunks[n.chunk as usize].contains(&i)
                });
                assert!(leaf.is_some());
                assert!(leaf.unwrap().contains(&p));
            }
        }
        assert_eq!(total, d.len());
        assert!(seen.iter().all(|c| *c == 1));
    }

    #[test]
    fn leaves_respect_budget() {
        let d = cloud(4000);
        let b = build(&d, d.bounds(), 100, None).unwrap();
        for (i, n) in b.nodes.iter().enumerate() {
            if n.is_leaf == 1 {
                let chunk = &b.chunks[n.chunk as usize];
                assert!(chunk.len() <= 100, "node {i} has {} points", chunk.len());
            }
        }
        assert!(b.max_level > 1);
    }

    #[test]
    fn empty_cloud_builds_single_leaf() {
        let d = CloudData::new();
        let b = build(&d, Aabb::from_min_max([0.0; 3], [1.0; 3]), 32, None).unwrap();
        assert_eq!(b.nodes.len(), 1);
        assert_eq!(b.nodes[0].point_count, 0);
    }

    #[test]
    fn outlier_point_does_not_escape_cube() {
        let mut d = cloud(100);
        // A point exactly on the max corner must be classified into octant 7.
        let boxes = subdivide(&[0.0; 3], &[10.0; 3]);
        assert_eq!(child_slot(&[10.0, 10.0, 10.0], &boxes), 7);
        assert_eq!(child_slot(&[-5.0, 0.0, 0.0], &boxes), 0);
        d.push_point([10.0, 10.0, 10.0]);
        let b = build(&d, d.bounds(), 8, None).unwrap();
        let total: usize = b.chunks.iter().map(|c| c.len()).sum();
        assert_eq!(total, d.len());
    }
}
