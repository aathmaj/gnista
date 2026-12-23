//! Scene state shared by the renderer and the panels: clipping box, EDL
//! settings, point size and the aggregate view statistics shown in the status
//! bar.

use serde::{Deserialize, Serialize};

use crate::cloud::Aabb;

/// Axis-aligned clipping box used to peel a scan apart plane by plane.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClipBox {
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub enabled: bool,
    /// Per-axis switches so a single plane can be enabled on its own.
    pub use_min: [bool; 3],
    pub use_max: [bool; 3],
}

impl Default for ClipBox {
    fn default() -> Self {
        Self {
            min: [-1.0; 3],
            max: [1.0; 3],
            enabled: false,
            use_min: [true; 3],
            use_max: [true; 3],
        }
    }
}

impl ClipBox {
    /// Re-fits the box around a cloud, keeping it disabled.
    pub fn fit(&mut self, bounds: &Aabb) {
        self.min = bounds.min;
        self.max = bounds.max;
        // A zero-size axis would clip everything away; pad it.
        for i in 0..3 {
            if !(self.max[i] > self.min[i]) {
                self.max[i] = self.min[i] + 1e-3;
            }
        }
    }

    pub fn clear(&mut self) {
        self.use_min = [true; 3];
        self.use_max = [true; 3];
    }

    /// The effective world-space box, or `None` when clipping is off.
    pub fn effective(&self) -> Option<Aabb> {
        if !self.enabled {
            return None;
        }
        let mut min = [f64::NEG_INFINITY; 3];
        let mut max = [f64::INFINITY; 3];
        for i in 0..3 {
            if self.use_min[i] {
                min[i] = self.min[i];
            }
            if self.use_max[i] {
                max[i] = self.max[i];
            }
        }
        if (0..3).all(|i| min[i] > max[i]) {
            return None;
        }
        Some(Aabb { min, max })
    }

    /// `true` when the point survives the clip box.
    pub fn keeps(&self, p: &[f64; 3]) -> bool {
        match self.effective() {
            None => true,
            Some(b) => b.contains(p),
        }
    }
}

/// Settings for the two-pass Eye-Dome Lighting shader.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct EdlSettings {
    pub enabled: bool,
    /// Neighbourhood radius in pixels.
    pub strength: f32,
    /// Depth difference weighted by this factor.
    pub radius: f32,
}

impl Default for EdlSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            strength: 0.6,
            radius: 2.5,
        }
    }
}

/// Decorative gradient behind the clouds (see `ui::sky`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SkySettings {
    pub enabled: bool,
    /// Index into `ui::sky::PRESETS`.
    pub preset: u8,
}

impl Default for SkySettings {
    fn default() -> Self {
        Self {
            enabled: true,
            preset: 0,
        }
    }
}

/// Everything the 3D viewport needs to draw one frame.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ViewSettings {
    /// Point splat size in pixels.
    pub point_size: f32,
    /// Multiplies the octree screen-space error.
    pub sse_bias: f32,
    /// Hard cap on points drawn per cloud.
    pub point_budget: u64,
    pub show_bounds: bool,
    pub show_gizmo: bool,
    pub clip: ClipBox,
    pub edl: EdlSettings,
    pub sky: SkySettings,
    /// Optional Lambertian normal-lit shading when PCA normals are present.
    #[serde(default)]
    pub normal_lighting: bool,
}

impl Default for ViewSettings {
    fn default() -> Self {
        Self {
            point_size: 2.0,
            sse_bias: 1.0,
            point_budget: 50_000_000,
            show_bounds: true,
            show_gizmo: true,
            clip: ClipBox::default(),
            edl: EdlSettings::default(),
            sky: SkySettings::default(),
            normal_lighting: false,
        }
    }
}

/// VRAM budget bounds in bytes (5M .. 100M points worth of 16-byte splats).
pub const VRAM_BUDGET_MIN: u64 = 5_000_000 * 16;
pub const VRAM_BUDGET_MAX: u64 = 100_000_000 * 16;
pub const VRAM_BUDGET_DEFAULT: u64 = 24_000_000 * 16;

impl ViewSettings {
    pub fn clamp_budget(&mut self) {
        self.point_budget = self.point_budget.clamp(1_000, 1_000_000_000);
        self.point_size = self.point_size.clamp(1.0, 24.0);
        self.sse_bias = self.sse_bias.clamp(0.1, 8.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_box_keeps_only_inside() {
        let mut c = ClipBox::default();
        c.fit(&Aabb {
            min: [0.0, 0.0, 0.0],
            max: [10.0, 10.0, 10.0],
        });
        assert!(c.keeps(&[5.0, 5.0, 5.0]));
        c.enabled = true;
        c.min = [2.0, 2.0, 2.0];
        assert!(!c.keeps(&[1.0, 5.0, 5.0]));
        c.use_min = [false; 3];
        assert!(c.keeps(&[1.0, 5.0, 5.0]));
    }

    #[test]
    fn budget_is_clamped() {
        let mut v = ViewSettings::default();
        v.point_budget = 5;
        v.clamp_budget();
        assert!(v.point_budget >= 1_000);
    }
}
