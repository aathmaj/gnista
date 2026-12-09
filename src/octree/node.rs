//! Node and chunk identifiers shared by the octree builder, storage and renderer.

/// Index of a node inside the flat node array.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

/// Index of a leaf chunk on disk / in the LRU cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChunkId(pub u32);

/// A node of the octree, as stored in the flat `nodes.bin` file.
#[derive(Clone, Copy, Debug)]
pub struct FlatNode {
    /// First child index, or `u32::MAX` for leaves.
    pub first_child: u32,
    /// Number of children (0 or 8).
    pub child_count: u8,
    /// 0 = internal, 1 = leaf for the GPU shader.
    pub is_leaf: u8,
    /// Chunk holding the points (`u32::MAX` for internal nodes).
    pub chunk: u32,
    /// Octree level (0 = root).
    pub level: u8,
    /// Level of detail (0 = finest chunk, >0 = coarse preview chunk).
    pub lod: u8,
    /// Number of extra splits between this node's LOD and the chunk's LOD.
    pub lod_subdiv: u8,
    /// Points contained in the subtree (including children).
    pub point_count: u32,
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl FlatNode {
    pub fn size(&self) -> [f64; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    pub fn center(&self) -> [f64; 3] {
        [
            self.min[0] + (self.max[0] - self.min[0]) * 0.5,
            self.min[1] + (self.max[1] - self.min[1]) * 0.5,
            self.min[2] + (self.max[2] - self.min[2]) * 0.5,
        ]
    }

    /// Expected nearest-neighbour spacing of this node's points.
    pub fn spacing(&self) -> f64 {
        if self.point_count == 0 {
            return 1.0;
        }
        let s = self.size();
        let v = s[0].max(1e-6) * s[1].max(1e-6) * s[2].max(1e-6);
        (v / self.point_count as f64).cbrt().max(1e-9)
    }

    pub fn contains(&self, p: &[f64; 3]) -> bool {
        p[0] >= self.min[0]
            && p[0] <= self.max[0]
            && p[1] >= self.min[1]
            && p[1] <= self.max[1]
            && p[2] >= self.min[2]
            && p[2] <= self.max[2]
    }

    pub fn intersects(&self, bmin: &[f64; 3], bmax: &[f64; 3]) -> bool {
        self.min[0] <= bmax[0]
            && self.max[0] >= bmin[0]
            && self.min[1] <= bmax[1]
            && self.max[1] >= bmin[1]
            && self.min[2] <= bmax[2]
            && self.max[2] >= bmin[2]
    }
}

impl FlatNode {
    /// A single leaf holding `points` points, used for clouds small enough to
    /// draw in one chunk and by the unit tests.
    pub fn single_leaf(points: u32) -> Self {
        Self {
            first_child: u32::MAX,
            child_count: 0,
            is_leaf: 1,
            chunk: 0,
            level: 0,
            lod: 0,
            lod_subdiv: 0,
            point_count: points,
            min: [0.0; 3],
            max: [0.0; 3],
        }
    }

    /// A leaf with the given bounds.
    pub fn leaf(points: u32, chunk: u32, min: [f64; 3], max: [f64; 3]) -> Self {
        Self {
            first_child: u32::MAX,
            child_count: 0,
            is_leaf: 1,
            chunk,
            level: 0,
            lod: 0,
            lod_subdiv: 0,
            point_count: points,
            min,
            max,
        }
    }
}

/// Binary layout constants for the on-disk octree.
pub const NODE_RECORD_BYTES: usize = 4 + 1 + 1 + 1 + 4 + 1 + 1 + 4 + 8 * 6;

impl FlatNode {
    pub fn write_le(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.first_child.to_le_bytes());
        out.push(self.child_count);
        out.push(self.is_leaf);
        out.push(self.lod);
        out.extend_from_slice(&self.chunk.to_le_bytes());
        out.push(self.level);
        out.push(self.lod_subdiv);
        out.extend_from_slice(&self.point_count.to_le_bytes());
        for v in self.min.iter().chain(self.max.iter()) {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    pub fn read_le(buf: &[u8]) -> Option<Self> {
        if buf.len() < NODE_RECORD_BYTES {
            return None;
        }
        let u32_at = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        let f64_at = |o: usize| {
            f64::from_le_bytes([
                buf[o],
                buf[o + 1],
                buf[o + 2],
                buf[o + 3],
                buf[o + 4],
                buf[o + 5],
                buf[o + 6],
                buf[o + 7],
            ])
        };
        Some(Self {
            first_child: u32_at(0),
            child_count: buf[4],
            is_leaf: buf[5],
            lod: buf[6],
            chunk: u32_at(7),
            level: buf[11],
            lod_subdiv: buf[12],
            point_count: u32_at(13),
            min: [f64_at(17), f64_at(25), f64_at(33)],
            max: [f64_at(41), f64_at(49), f64_at(57)],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_roundtrip() {
        let n = FlatNode {
            first_child: 7,
            child_count: 8,
            is_leaf: 0,
            lod: 0,
            chunk: u32::MAX,
            level: 3,
            lod_subdiv: 0,
            point_count: 12345,
            min: [1.5, -2.25, 3.0],
            max: [4.5, 5.25, 6.0],
        };
        let mut buf = Vec::new();
        n.write_le(&mut buf);
        assert_eq!(buf.len(), NODE_RECORD_BYTES);
        let back = FlatNode::read_le(&buf).unwrap();
        assert_eq!(back.first_child, n.first_child);
        assert_eq!(back.point_count, n.point_count);
        assert_eq!(back.min, n.min);
        assert_eq!(back.max, n.max);
        assert_eq!(back.chunk, n.chunk);
    }
}
