//! On-disk octree serialization (nodes, chunks and a small manifest).
//!
//! Layout (all little endian, all paths under a single index directory):
//!
//! ```text
//! index/
//!   manifest.json     metadata: bounds, counts, source path
//!   nodes.bin         flat node array (breadth first)
//!   chunks.bin        chunk point payloads (f32 xyz + u8 rgba), 16B/point
//! ```
//!
//! Points are stored as `f64` offsets from the index root corner so they are
//! at most a few thousand units, and the *chunk* stores `f32` relative to the
//! owning node corner (RTE). That keeps a 100M point cloud at 1.6 GB on disk
//! with plenty of precision.

use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use super::build::PointAccess;
use super::node::{FlatNode, NODE_RECORD_BYTES};
use crate::cloud::Aabb;

/// Version tag written into the manifest.
pub const INDEX_VERSION: u32 = 1;

/// Chunk payload record: relative xyz (f32) + packed rgba.
pub const CHUNK_POINT_BYTES: usize = 16;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub version: u32,
    pub bounds: Aabb,
    pub total_points: u64,
    pub node_count: u32,
    pub chunk_count: u32,
    pub max_level: u8,
    /// Points per leaf chunk target (informational).
    pub voxel_points: u32,
    /// Set once every chunk file has been written.
    pub complete: bool,
    pub source: Option<String>,
}

/// A chunk payload ready for upload as an interleaved GPU buffer.
#[derive(Clone, Debug, Default)]
pub struct ChunkPayload {
    /// `[x, y, z, r, g, b, a]` per point, relative to the node origin.
    pub data: Vec<f32>,
    pub count: u32,
}

impl ChunkPayload {
    pub fn bytes(&self) -> usize {
        self.data.len() * 4
    }
}

/// Writes an index directory. Returns the manifest on success.
pub fn write_index<F>(
    dir: &Path,
    source: &dyn PointAccess,
    build_nodes: &[FlatNode],
    build_chunks: &[Vec<u32>],
    bounds: Aabb,
    max_level: u8,
    voxel_points: u32,
    color_of: F,
) -> Result<Manifest>
where
    F: Fn(u32) -> [u8; 4],
{
    fs::create_dir_all(dir).with_context(|| format!("creating index dir {}", dir.display()))?;

    // 1. Nodes.
    let mut node_bytes = Vec::with_capacity(build_nodes.len() * NODE_RECORD_BYTES);
    for n in build_nodes {
        n.write_le(&mut node_bytes);
    }
    let nodes_path = dir.join("nodes.bin");
    fs::write(&nodes_path, &node_bytes)
        .with_context(|| format!("writing {}", nodes_path.display()))?;

    // 2. Chunks: offsets first so a reader can seek directly, then payloads.
    let chunk_count = build_chunks.len();
    let mut offsets: Vec<u64> = Vec::with_capacity(chunk_count + 1);
    let mut acc = ((chunk_count + 1) * 8) as u64;
    for c in build_chunks {
        offsets.push(acc);
        acc += c.len() as u64 * CHUNK_POINT_BYTES as u64;
    }
    offsets.push(acc);

    let chunks_path = dir.join("chunks.bin");
    let file = fs::File::create(&chunks_path)
        .with_context(|| format!("creating {}", chunks_path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    for o in &offsets {
        w.write_all(&o.to_le_bytes())?;
    }
    // Node origins let each chunk store points relative to its own corner.
    let mut origins: Vec<[f64; 3]> = Vec::with_capacity(chunk_count);
    for n in build_nodes {
        if n.is_leaf == 1 && n.chunk != u32::MAX {
            if (n.chunk as usize) >= origins.len() {
                origins.resize(n.chunk as usize + 1, [0.0; 3]);
            }
            origins[n.chunk as usize] = n.min;
        }
    }
    let mut buf = Vec::with_capacity(1 << 20);
    for (ci, chunk) in build_chunks.iter().enumerate() {
        let origin = origins.get(ci).copied().unwrap_or([0.0; 3]);
        buf.clear();
        for &pi in chunk {
            let p = source.point(pi);
            let c = color_of(pi);
            buf.extend_from_slice(&((p[0] - origin[0]) as f32).to_le_bytes());
            buf.extend_from_slice(&((p[1] - origin[1]) as f32).to_le_bytes());
            buf.extend_from_slice(&((p[2] - origin[2]) as f32).to_le_bytes());
            buf.extend_from_slice(&c);
        }
        w.write_all(&buf)?;
    }
    w.flush()?;
    drop(w);

    let manifest = Manifest {
        version: INDEX_VERSION,
        bounds,
        total_points: source.len() as u64,
        node_count: build_nodes.len() as u32,
        chunk_count: chunk_count as u32,
        max_level,
        voxel_points,
        complete: true,
        source: None,
    };
    write_manifest(dir, &manifest)?;
    Ok(manifest)
}

pub fn write_manifest(dir: &Path, manifest: &Manifest) -> Result<()> {
    let path = dir.join("manifest.json");
    let json = serde_json::to_vec_pretty(manifest)?;
    fs::write(&path, json).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

pub fn read_manifest(dir: &Path) -> Result<Manifest> {
    let path = dir.join("manifest.json");
    let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let m: Manifest =
        serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))?;
    if m.version != INDEX_VERSION {
        anyhow::bail!(
            "unsupported octree index version {} (expected {})",
            m.version,
            INDEX_VERSION
        );
    }
    Ok(m)
}

pub fn read_nodes(dir: &Path) -> Result<Vec<FlatNode>> {
    let path = dir.join("nodes.bin");
    let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let count = bytes.len() / NODE_RECORD_BYTES;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let s = i * NODE_RECORD_BYTES;
        match FlatNode::read_le(&bytes[s..s + NODE_RECORD_BYTES]) {
            Some(n) => out.push(n),
            None => anyhow::bail!("truncated node record at index {i}"),
        }
    }
    Ok(out)
}

/// Random access to the chunk payloads of an index directory.
pub struct ChunkStore {
    dir: PathBuf,
    offsets: Vec<u64>,
}

impl ChunkStore {
    pub fn open(dir: &Path) -> Result<Self> {
        let path = dir.join("chunks.bin");
        let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        // Header holds (chunk_count + 1) u64 offsets; the count is derived from
        // the first offset.
        let first = read_u64(&bytes, 0).unwrap_or(0) as usize;
        if first < 8 || !first.is_multiple_of(8) || first > bytes.len() {
            anyhow::bail!("corrupt chunk index in {}", path.display());
        }
        let count = first / 8;
        let mut offsets = Vec::with_capacity(count);
        for i in 0..count {
            match read_u64(&bytes, i * 8) {
                Some(o) => offsets.push(o),
                None => anyhow::bail!("truncated chunk offset {i}"),
            }
        }
        // The integrity of the last offset is verified lazily on read.
        Ok(Self {
            dir: dir.to_path_buf(),
            offsets,
        })
    }

    pub fn chunk_count(&self) -> u32 {
        self.offsets.len().saturating_sub(1) as u32
    }

    /// Reads a chunk and converts it into interleaved `f32` data relative to
    /// `origin`. Returns `(payload, count)`.
    pub fn read_chunk(&self, id: u32, origin: [f64; 3]) -> Result<ChunkPayload> {
        let i = id as usize;
        if i + 1 >= self.offsets.len() {
            anyhow::bail!("chunk {id} out of range ({} chunks)", self.chunk_count());
        }
        let (start, end) = (self.offsets[i], self.offsets[i + 1]);
        if end < start {
            anyhow::bail!("corrupt chunk offsets for chunk {id}");
        }
        let len = (end - start) as usize;
        anyhow::ensure!(
            len.is_multiple_of(CHUNK_POINT_BYTES),
            "chunk {id} has a ragged size"
        );
        let path = self.dir.join("chunks.bin");
        let file =
            std::fs::File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let mut reader = std::io::BufReader::new(file);
        use std::io::{Read, Seek, SeekFrom};
        reader.seek(SeekFrom::Start(start))?;
        let mut raw = vec![0u8; len];
        reader.read_exact(&mut raw)?;

        let n = len / CHUNK_POINT_BYTES;
        let mut data = Vec::with_capacity(n * 7);
        for k in 0..n {
            let o = k * CHUNK_POINT_BYTES;
            let f = |j: usize| {
                f32::from_le_bytes([raw[o + j], raw[o + j + 1], raw[o + j + 2], raw[o + j + 3]])
            };
            data.extend_from_slice(&[
                f(0) + origin[0] as f32,
                f(4) + origin[1] as f32,
                f(8) + origin[2] as f32,
                raw[o + 12] as f32 / 255.0,
                raw[o + 13] as f32 / 255.0,
                raw[o + 14] as f32 / 255.0,
                raw[o + 15] as f32 / 255.0,
            ]);
        }
        Ok(ChunkPayload {
            data,
            count: n as u32,
        })
    }
}

fn read_u64(buf: &[u8], o: usize) -> Option<u64> {
    let s = buf.get(o..o + 8)?;
    Some(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

/// Spills a cloud into chunk files without an index, used when the user asks
/// to keep an imported cloud on disk.
pub fn chunk_file_name(dir: &Path, id: u32) -> PathBuf {
    dir.join(format!("chunk_{id:06}.bin"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::CloudData;
    use crate::octree::build::build;

    #[test]
    fn write_and_read_back_index() {
        let mut d = CloudData::new();
        for i in 0..2000 {
            d.push_point([i as f64 * 0.1, (i % 17) as f64, (i % 7) as f64]);
        }
        let b = build(&d, d.bounds(), 64, None).unwrap();
        let dir = crate::scratch::temp_dir("octree").path().to_path_buf();
        let m = write_index(
            &dir,
            &d,
            &b.nodes,
            &b.chunks,
            b.bounds,
            b.max_level,
            64,
            |i| {
                let c = i as u8;
                [c, 128, 255, 255]
            },
        )
        .unwrap();
        assert_eq!(m.total_points, 2000);
        assert!(m.complete);
        let nodes = read_nodes(&dir).unwrap();
        assert_eq!(nodes.len(), b.nodes.len());
        let store = ChunkStore::open(&dir).unwrap();
        assert_eq!(store.chunk_count(), b.chunks.len() as u32);
        // First chunk round-trips relative to its node origin.
        let origin = b
            .nodes
            .iter()
            .find(|n| n.chunk == 0)
            .map(|n| n.min)
            .unwrap();
        let p = store.read_chunk(0, origin).unwrap();
        assert_eq!(p.count as usize, b.chunks[0].len());
        assert_eq!(p.data.len(), p.count as usize * 7);
        let first = b.chunks[0][0] as usize;
        let expect = d.point(first);
        assert!((p.data[0] as f64 + origin[0] - expect[0]).abs() < 1e-3);
    }

    #[test]
    fn corrupt_chunk_table_is_an_error_not_a_panic() {
        let dir = crate::scratch::temp_dir("octree_bad").path().to_path_buf();
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("chunks.bin"), [1, 2, 3]).unwrap();
        assert!(ChunkStore::open(&dir).is_err());
        assert!(read_manifest(&dir).is_err());
    }
}
