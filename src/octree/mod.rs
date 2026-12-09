//! Out-of-core octree: index construction, query and disk storage.

pub mod build;
pub mod node;
pub mod query;
pub mod storage;

pub use node::{ChunkId, FlatNode, NodeId};

/// Default target number of points per leaf chunk.
pub const DEFAULT_VOXEL_POINTS: usize = 20_000;
