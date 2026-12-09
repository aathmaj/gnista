//! Rendering: camera, projections, culling, the wgpu point renderer and the
//! viewer settings shared with the UI.

pub mod camera;
pub mod culling;
pub mod picking;
pub mod projection;
pub mod renderer;
pub mod scene;

pub use camera::{Camera, NavigationMode};
pub use projection::Projection;
pub use renderer::{ChunkCache, FramePlan, PointRenderer, UploadedCloud, plan_frame};
pub use scene::{ClipBox, EdlSettings, ViewSettings};

/// `true` when the clip box (if active) keeps the point at `p`.
pub fn point_clip(view: &ViewSettings, p: &[f64; 3]) -> bool {
    view.clip.keeps(p)
}
