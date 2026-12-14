//! A point cloud as held by the database tree.

use serde::{Deserialize, Serialize};

use super::{ScalarField, bounds::Aabb, classification::ClassTable, data::CloudData};

/// Where a cloud's points come from.
#[derive(Clone, Debug)]
pub enum CloudSource {
    /// Everything lives in RAM (imported or generated clouds).
    InMemory,
    /// An out-of-core octree index built on disk.
    OutOfCore {
        index_path: std::path::PathBuf,
        total_points: u64,
    },
    /// Native COPC point streaming straight from the (optionally remote) file.
    Copc { path: std::path::PathBuf },
    /// A lazily-loaded row cache used before the index finished (preview mode).
    Preview,
}

/// Per-cloud display metadata that the renderer needs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CloudMeta {
    pub name: String,
    /// Maximum point spacing used for screen-space-error octree traversal.
    pub point_spacing: f64,
    /// Uniform display colour used when the cloud has no RGB attribute.
    pub fallback_rgb: [u8; 3],
    /// True when the source format stored real RGB values.
    pub has_color: bool,
    pub source_path: Option<std::path::PathBuf>,
    /// Display opacity in `0.0..=1.0`; `1.0` is fully opaque. Purely a display
    /// property — the stored points are never changed by it.
    #[serde(default = "default_opacity")]
    pub opacity: f32,
}

/// Serde fallback for projects saved before per-cloud opacity existed.
pub fn default_opacity() -> f32 {
    1.0
}

/// A point cloud (or cloud segment) in the database tree.
#[derive(Clone, Debug)]
pub struct Cloud {
    pub id: u64,
    pub meta: CloudMeta,
    pub bounds: Aabb,
    pub data: CloudData,
    /// Scalar fields computed by processing operations.
    pub scalar_fields: Vec<ScalarField>,
    /// Classification palette snapshot for this cloud.
    pub class_table: ClassTable,
    /// Per-point selection mask from the last lasso operation (true = selected).
    /// Heavy cloud cells never touch this.
    pub selection: Option<Vec<bool>>,
    /// Bumped whenever geometry or attributes change, used to invalidate caches.
    pub revision: u64,
    /// Whether the cloud is stored out-of-core (its full data is on disk).
    pub out_of_core: bool,
}

impl Cloud {
    pub fn new_in_memory(id: u64, name: impl Into<String>, data: CloudData) -> Self {
        let bounds = data.bounds();
        let has_color = data.has_color();
        let mut class_table = ClassTable::default();
        if let Some(cls) = &data.classification {
            for &code in cls {
                class_table.ensure(code);
            }
        }
        let spacing = estimate_spacing(&data, &bounds);
        Self {
            id,
            meta: CloudMeta {
                name: name.into(),
                point_spacing: spacing,
                fallback_rgb: [230, 230, 240],
                has_color,
                source_path: None,
                opacity: default_opacity(),
            },
            bounds,
            data,
            scalar_fields: Vec::new(),
            class_table,
            selection: None,
            revision: 0,
            out_of_core: false,
        }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn touch(&mut self) {
        self.revision += 1;
        self.selection = None;
        self.bounds = self.data.bounds();
    }

    pub fn selected_count(&self) -> usize {
        self.selection
            .as_ref()
            .map_or(0, |s| s.iter().filter(|v| **v).count())
    }

    /// Approximation of the average nearest-neighbour spacing from density:
    /// `spacing ≈ cube_root(volume / n)`. Robust for the SSE traversal.
    pub fn memory_bytes(&self) -> usize {
        self.data.memory_bytes()
            + self
                .scalar_fields
                .iter()
                .map(|f| f.memory_bytes())
                .sum::<usize>()
            + self.selection.as_ref().map_or(0, |s| s.len())
    }
}

fn estimate_spacing(data: &CloudData, bounds: &Aabb) -> f64 {
    let n = data.len() as f64;
    if n < 2.0 {
        return 1.0;
    }
    let s = bounds.size();
    let volume = s[0].max(1e-3) * s[1].max(1e-3) * s[2].max(1e-3);
    (volume / n).cbrt().max(1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spacing_of_scattered_grid() {
        let mut d = CloudData::new();
        for x in 0..10 {
            for y in 0..10 {
                d.push_point([x as f64, y as f64, 0.0]);
            }
        }
        let c = Cloud::new_in_memory(1, "grid", d);
        assert!(
            c.meta.point_spacing < 1.5 && c.meta.point_spacing > 0.0,
            "spacing {}",
            c.meta.point_spacing
        );
    }
}
