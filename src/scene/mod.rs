//! A cloud as the streaming layer sees it: the points currently resident in
//! memory and the octree that describes the rest.

use crate::cloud::{Aabb, Cloud, CloudData, ScalarField};
use crate::octree::DEFAULT_VOXEL_POINTS;
use crate::octree::build::{OctreeBuild, build};
use crate::octree::node::FlatNode;

/// Deepest octree level scanned for a coarse preview while a full scan is
/// still arriving (0 = root only, 3 = the 8^3 = 512 top nodes).
pub const PREVIEW_MAX_LEVEL: u8 = 3;

/// A spatial index entry: the octree plus the points it indexes.
#[derive(Clone, Debug)]
pub struct SpatialIndex {
    pub nodes: Vec<FlatNode>,
    pub points: usize,
    pub max_level: u8,
}

impl SpatialIndex {
    pub fn leaves(&self) -> usize {
        self.nodes.iter().filter(|n| n.is_leaf == 1).count()
    }

    pub fn memory_bytes(&self) -> usize {
        self.nodes.len() * std::mem::size_of::<FlatNode>()
    }
}

/// A resident cloud and its index.
#[derive(Clone, Debug)]
pub struct SceneCloud {
    pub cloud: Cloud,
    pub index: SpatialIndex,
    /// `true` while only a coarse preview of the source is held in memory.
    pub preview: bool,
}

impl SceneCloud {
    pub fn new(cloud: Cloud) -> Self {
        Self::with_voxel_points(cloud, DEFAULT_VOXEL_POINTS)
    }

    pub fn with_voxel_points(cloud: Cloud, voxel_points: usize) -> Self {
        let index = index_cloud(&cloud, voxel_points);
        Self {
            cloud,
            index,
            preview: false,
        }
    }

    /// Builds a coarse index over the first points of a still-arriving scan.
    pub fn preview(cloud: Cloud) -> Self {
        let build = build(&cloud.data, cloud.bounds, cloud.data.len().max(1), None);
        let index = match build {
            Some(b) => SpatialIndex {
                nodes: b.nodes,
                points: cloud.data.len(),
                max_level: b.max_level,
            },
            None => SpatialIndex {
                nodes: Vec::new(),
                points: cloud.data.len(),
                max_level: 0,
            },
        };
        Self {
            cloud,
            index,
            preview: true,
        }
    }

    pub fn id(&self) -> u64 {
        self.cloud.id
    }

    pub fn name(&self) -> &str {
        &self.cloud.meta.name
    }

    pub fn len(&self) -> usize {
        self.cloud.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cloud.is_empty()
    }

    pub fn bounds(&self) -> &Aabb {
        &self.cloud.bounds
    }

    pub fn data(&self) -> &CloudData {
        &self.cloud.data
    }

    pub fn data_mut(&mut self) -> &mut CloudData {
        &mut self.cloud.data
    }

    pub fn scalar_fields(&self) -> &[ScalarField] {
        &self.cloud.scalar_fields
    }

    /// Re-indexes after the geometry changed.
    pub fn rebuild(&mut self, voxel_points: usize) {
        self.index = index_cloud(&self.cloud, voxel_points);
        self.preview = false;
    }

    /// Replaces the resident data (filtering, editing) and re-indexes.
    pub fn replace_data(&mut self, data: CloudData, voxel_points: usize) {
        self.cloud.data = data;
        self.cloud.touch();
        self.rebuild(voxel_points);
    }

    /// Leaves only the coarse levels of the octree resident, which keeps a
    /// 100M point scan navigable on a machine that cannot hold it all.
    pub fn drop_fine_levels(&mut self, keep_level: u8) {
        let mut keep = Vec::with_capacity(self.index.nodes.len());
        for node in &self.index.nodes {
            if node.is_leaf == 1 && node.level > keep_level {
                continue;
            }
            keep.push(*node);
        }
        self.index.nodes = keep;
    }

    /// Points held in the coarse preview levels, used by the status bar.
    pub fn preview_points(&self) -> usize {
        self.index
            .nodes
            .iter()
            .filter(|n| n.is_leaf == 1 && n.level <= PREVIEW_MAX_LEVEL)
            .map(|n| n.point_count as usize)
            .sum()
    }
}

/// Builds the octree of a cloud; an empty cloud gets an empty index.
pub fn index_cloud(cloud: &Cloud, voxel_points: usize) -> SpatialIndex {
    let points = cloud.data.len();
    let built: Option<OctreeBuild> = if points == 0 {
        None
    } else {
        build(&cloud.data, cloud.bounds, voxel_points.max(1), None)
    };
    match built {
        Some(b) => SpatialIndex {
            nodes: b.nodes,
            points,
            max_level: b.max_level,
        },
        None => SpatialIndex {
            nodes: Vec::new(),
            points,
            max_level: 0,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scatter(n: usize) -> CloudData {
        let mut d = CloudData::with_capacity(n);
        for i in 0..n {
            let t = i as f64 * 0.37;
            d.push_point([t.sin() * 10.0, t.cos() * 10.0, (i % 17) as f64 * 0.2]);
        }
        d
    }

    #[test]
    fn index_covers_every_point() {
        let cloud = Cloud::new_in_memory(1, "test", scatter(5_000));
        let scene = SceneCloud::with_voxel_points(cloud, 500);
        let total: usize = scene
            .index
            .nodes
            .iter()
            .filter(|n| n.is_leaf == 1)
            .map(|n| n.point_count as usize)
            .sum();
        assert_eq!(total, 5_000);
        assert!(scene.index.leaves() > 1);
    }

    #[test]
    fn empty_cloud_indexes_to_nothing() {
        let cloud = Cloud::new_in_memory(2, "empty", CloudData::new());
        let index = index_cloud(&cloud, 100);
        assert!(index.nodes.is_empty());
    }

    #[test]
    fn dropping_fine_levels_keeps_coarse_leaves() {
        let cloud = Cloud::new_in_memory(3, "preview", scatter(4_000));
        let mut scene = SceneCloud::with_voxel_points(cloud, 200);
        scene.drop_fine_levels(2);
        assert!(
            scene
                .index
                .nodes
                .iter()
                .filter(|n| n.is_leaf == 1)
                .all(|n| n.level <= 2)
        );
        assert!(scene.preview_points() > 0);
    }
}
