//! Cross-section slice extraction.
//!
//! Two related operations live here, both UI-free and cancellable:
//!
//! * [`extract_slice`] keeps every point inside one axis-aligned box — the same
//!   box the 6-plane clip editor shows, so "Extract slice" copies exactly the
//!   slab the user is looking at.
//! * [`multi_slice`] sweeps that box along one axis in `step` increments with a
//!   constant `thickness`, producing the numbered slabs of a tomography run.
//!
//! Both return point indices into the source cloud; building child clouds is
//! left to the caller so the GUI and the CLI can name them independently.

use serde::{Deserialize, Serialize};

use crate::cloud::CloudData;
use crate::error::{Error, Result};
use crate::job::Progress;

/// Upper bound on the slabs one batch may produce; a smaller step is almost
/// always a typo and would otherwise fill the scene tree with thousands of
/// clouds.
pub const MAX_SLICES: usize = 1024;

/// Axis a multi-slice batch steps along.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SliceAxis {
    X,
    Y,
    Z,
}

impl SliceAxis {
    pub const ALL: [SliceAxis; 3] = [SliceAxis::X, SliceAxis::Y, SliceAxis::Z];

    pub fn index(self) -> usize {
        match self {
            SliceAxis::X => 0,
            SliceAxis::Y => 1,
            SliceAxis::Z => 2,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            SliceAxis::X => "X",
            SliceAxis::Y => "Y",
            SliceAxis::Z => "Z",
        }
    }

    /// Accepts `x`, `Y` and `z` (case-insensitive).
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "x" => Some(SliceAxis::X),
            "y" => Some(SliceAxis::Y),
            "z" => Some(SliceAxis::Z),
            _ => None,
        }
    }
}

/// Axis-aligned extraction box in cloud-local coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SliceBox {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl SliceBox {
    pub fn new(min: [f64; 3], max: [f64; 3]) -> Self {
        Self {
            min: [min[0].min(max[0]), min[1].min(max[1]), min[2].min(max[2])],
            max: [min[0].max(max[0]), min[1].max(max[1]), min[2].max(max[2])],
        }
    }

    /// Copies the box of a clip volume, so the extraction matches what the
    /// viewport shows.
    pub fn from_clip(clip: &crate::render::ClipBox, bounds: &crate::cloud::Aabb) -> Option<Self> {
        let boxed = clip.effective()?;
        let min = [0, 1, 2].map(|i| boxed.min[i].max(bounds.min[i]));
        let max = [0, 1, 2].map(|i| boxed.max[i].min(bounds.max[i]));
        Some(Self::new(min, max))
    }

    pub fn contains(&self, p: &[f64; 3]) -> bool {
        (0..3).all(|i| p[i] >= self.min[i] && p[i] <= self.max[i])
    }

    pub fn size(&self) -> [f64; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }
}

/// Which extraction a panel asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SliceMode {
    /// Copy the points inside the 6-plane clip box.
    Clip,
    /// Sweep the whole cloud along [`SliceAxis`].
    Sweep,
}

/// Parameters of a multi-slice sweep, edited in the properties panel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SliceSweep {
    pub axis: SliceAxis,
    /// Distance between slab starts, in world units.
    pub step: f64,
    /// Slab thickness, in world units.
    pub thickness: f64,
}

impl Default for SliceSweep {
    fn default() -> Self {
        Self {
            axis: SliceAxis::Z,
            step: 1.0,
            thickness: 1.0,
        }
    }
}

/// One extracted slab: the band along the slicing axis and the points in it.#[derive(Debug, Clone, PartialEq)]
pub struct Slab {
    /// Position of the slab's lower bound along the slicing axis.
    pub min: f64,
    /// Position of the slab's upper bound along the slicing axis.
    pub max: f64,
    /// Indices into the source cloud, ascending.
    pub indices: Vec<u32>,
}

impl Slab {
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

/// Keeps every point inside `slice`.
pub fn extract_slice(data: &CloudData, slice: &SliceBox, progress: &Progress) -> Result<Vec<u32>> {
    progress.set_total(data.len() as u64);
    let mut keep = Vec::new();
    for i in 0..data.len() {
        if i % 4096 == 0 {
            progress.check()?;
        }
        let p = [data.x[i], data.y[i], data.z[i]];
        if slice.contains(&p) {
            keep.push(i as u32);
        }
        progress.advance(1);
    }
    Ok(keep)
}

/// Sweeps `thickness`-wide slabs along `axis` in `step` increments, starting at
/// the cloud's lower bound. Slabs that contain no points are dropped so a sparse
/// scan does not produce empty clouds; `step < thickness` yields overlapping
/// slabs, `step > thickness` leaves gaps.
pub fn multi_slice(
    data: &CloudData,
    axis: SliceAxis,
    step: f64,
    thickness: f64,
    progress: &Progress,
) -> Result<Vec<Slab>> {
    if !step.is_finite() || step <= 0.0 {
        return Err(Error::Other(format!(
            "slice step must be positive, got {step}"
        )));
    }
    if !thickness.is_finite() || thickness <= 0.0 {
        return Err(Error::Other(format!(
            "slice thickness must be positive, got {thickness}"
        )));
    }
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let bounds = data.bounds();
    let a = axis.index();
    let lo = bounds.min[a];
    let hi = bounds.max[a];
    let span = (hi - lo).max(0.0);
    let count = (span / step).ceil() as usize + 1;
    if count > MAX_SLICES {
        return Err(Error::Other(format!(
            "step {step} would create {count} slices (limit {MAX_SLICES}); use a larger step"
        )));
    }

    progress.set_total(data.len() as u64);
    let mut slabs = Vec::with_capacity(count);
    let mut start = lo;
    while start <= hi {
        let end = start + thickness;
        let upper_inclusive = end >= hi;
        let mut indices = Vec::new();
        for i in 0..data.len() {
            if i % 4096 == 0 {
                progress.check()?;
            }
            let v = match a {
                0 => data.x[i],
                1 => data.y[i],
                _ => data.z[i],
            };
            let inside = v >= start && if upper_inclusive { v <= end } else { v < end };
            if inside {
                indices.push(i as u32);
            }
        }
        progress.advance(data.len() as u64);
        if !indices.is_empty() {
            slabs.push(Slab {
                min: start,
                max: end,
                indices,
            });
        }
        if upper_inclusive {
            break;
        }
        start += step;
    }
    Ok(slabs)
}

/// Builds one child cloud from a set of slab indices, stripping scalar fields
/// (they were computed for the parent's neighbourhoods and no longer apply).
pub fn slice_cloud(parent: &crate::cloud::Cloud, slab: &Slab, name: String) -> crate::cloud::Cloud {
    cloud_from_indices(parent, name, &slab.indices)
}

/// Builds one child cloud from point indices of `parent`.
pub fn cloud_from_indices(
    parent: &crate::cloud::Cloud,
    name: String,
    indices: &[u32],
) -> crate::cloud::Cloud {
    let mut child = parent.clone();
    child.data = parent.data.gather(indices);
    child.bounds = child.data.bounds();
    child.scalar_fields.clear();
    child.meta.name = name;
    child.touch();
    child
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> CloudData {
        let mut data = CloudData::new();
        for x in 0..10 {
            for y in 0..10 {
                data.push_point([x as f64, y as f64, 0.0]);
            }
        }
        data
    }

    #[test]
    fn extract_slice_keeps_only_the_box() {
        let data = grid();
        let slice = SliceBox::new([2.0, 2.0, -1.0], [4.0, 4.0, 1.0]);
        let keep = extract_slice(&data, &slice, &Progress::new(1)).expect("slice");
        assert_eq!(keep.len(), 9);
        for &i in &keep {
            let p = data.point(i as usize);
            assert!(slice.contains(&p), "{p:?} escaped the box");
        }
    }

    #[test]
    fn multi_slice_covers_every_point_once() {
        let data = grid();
        let slabs = multi_slice(&data, SliceAxis::X, 3.0, 3.0, &Progress::new(1)).expect("slices");
        let mut seen = 0;
        for slab in &slabs {
            assert!(!slab.is_empty());
            seen += slab.indices.len();
        }
        assert_eq!(seen, data.len());
    }

    #[test]
    fn multi_slice_rejects_degenerate_parameters() {
        let data = grid();
        let p = Progress::new(1);
        assert!(multi_slice(&data, SliceAxis::Z, 0.0, 1.0, &p).is_err());
        assert!(multi_slice(&data, SliceAxis::Z, 1.0, 0.0, &p).is_err());
        // A microscopic step would need millions of slabs on the 10-unit span.
        assert!(multi_slice(&data, SliceAxis::X, 1e-9, 1.0, &p).is_err());
    }

    #[test]
    fn axis_parsing_round_trips() {
        for axis in SliceAxis::ALL {
            assert_eq!(SliceAxis::parse(axis.name()), Some(axis));
        }
        assert_eq!(SliceAxis::parse("q"), None);
    }
}
