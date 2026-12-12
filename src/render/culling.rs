//! Frustum culling and screen-space-error octree node traversal.
//!
//! Nodes are flat `f64` bounding boxes; the GPU does not need to know about
//! them. Everything here runs on the CPU in `f64` so the screen-space error
//! stays stable for UTM-scale coordinates.

use glam::{Mat4, Vec3, Vec4};

/// Six frustum planes in the form `(a, b, c, d)`, positive half-space inside.
#[derive(Clone, Copy, Debug)]
pub struct Frustum {
    planes: [Vec4; 6],
}

impl Frustum {
    /// Extracts planes from a combined view-projection matrix.
    pub fn from_view_proj(m: Mat4) -> Self {
        // `glam` stores columns, so the rows of the clip-space transform are
        // built by picking one component out of each column vector. The
        // classic Gribb-Hartmann extraction only holds when `w_clip == +z_view`
        // (OpenGL); the wgpu depth range `[0, 1]` used by
        // `projection::perspective` has `w_clip == -z_view`, so the near plane is
        // the sum of the two rows, not the difference. Getting this backwards
        // culls the whole scene away from the camera.
        let r0 = Vec4::new(m.x_axis.x, m.y_axis.x, m.z_axis.x, m.w_axis.x);
        let r1 = Vec4::new(m.x_axis.y, m.y_axis.y, m.z_axis.y, m.w_axis.y);
        let r2 = Vec4::new(m.x_axis.z, m.y_axis.z, m.z_axis.z, m.w_axis.z);
        let r3 = Vec4::new(m.x_axis.w, m.y_axis.w, m.z_axis.w, m.w_axis.w);
        #[allow(clippy::needless_range_loop)]
        let p = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 + r2, r3 - r2];
        Self {
            planes: p.map(normalize_plane),
        }
    }
    /// `true` when the box is entirely outside at least one plane.
    pub fn box_outside(&self, min: Vec3, max: Vec3) -> bool {
        for plane in &self.planes {
            // The positive vertex is the corner that is furthest inside.
            let px = if plane.x >= 0.0 { max.x } else { min.x };
            let py = if plane.y >= 0.0 { max.y } else { min.y };
            let pz = if plane.z >= 0.0 { max.z } else { min.z };
            let d = plane.x * px + plane.y * py + plane.z * pz + plane.w;
            if d < 0.0 {
                return true;
            }
        }
        false
    }

    /// Conservative sphere-vs-frustum test.
    pub fn sphere_outside(&self, center: Vec3, radius: f32) -> bool {
        for plane in &self.planes {
            let d = plane.x * center.x + plane.y * center.y + plane.z * center.z + plane.w;
            if d < -radius {
                return true;
            }
        }
        false
    }
}

fn normalize_plane(p: Vec4) -> Vec4 {
    let n = (p.x * p.x + p.y * p.y + p.z * p.z).sqrt();
    if n > 0.0 { p / n } else { p }
}

/// An octree node in the flat index used for traversal.
#[derive(Clone, Copy, Debug)]
pub struct FlatNode {
    /// Index of the first child; `u32::MAX` for leaves.
    pub first_child: u32,
    pub child_count: u8,
    pub point_count: u32,
    pub min: [f64; 3],
    pub max: [f64; 3],
}

/// A node selected for drawing.
#[derive(Clone, Copy, Debug)]
pub struct DrawNode {
    pub index: u32,
    pub point_count: u32,
}

/// Screen-space-error driven traversal result.
#[derive(Clone, Debug, Default)]
pub struct TraversalResult {
    pub nodes: Vec<DrawNode>,
    pub points: u64,
    /// Points that would be visible at full resolution.
    pub nodes_visited: u32,
}

impl TraversalResult {
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.points = 0;
        self.nodes_visited = 0;
    }
}

/// Traversal options shared with the renderer settings.
#[derive(Clone, Copy, Debug)]
pub struct TraversalOptions {
    /// Screen height in physical pixels.
    pub screen_height: f32,
    /// Vertical field of view (or ortho height) in radians.
    pub fov_y_rad: f32,
    /// Maximum allowed screen-space error in pixels before a node is split.
    pub max_sse: f32,
    /// Highest octree level that may be drawn (0 = finest available).
    pub max_level: u8,
    /// Overall draw budget in points.
    pub point_budget: u64,
}

impl Default for TraversalOptions {
    fn default() -> Self {
        Self {
            screen_height: 1080.0,
            fov_y_rad: 0.785,
            max_sse: 3.0,
            max_level: 32,
            point_budget: 2_000_000,
        }
    }
}

/// Estimates the screen-space error in pixels for a node.
///
/// `spacing` is the node size divided by the cube root of the point count,
/// i.e. the expected point spacing at the node's resolution.
pub fn estimate_sse(
    node_min: [f64; 3],
    node_max: [f64; 3],
    spacing: f64,
    eye: [f64; 3],
    opts: &TraversalOptions,
) -> f32 {
    let c = [
        (node_min[0] + node_max[0]) * 0.5,
        (node_min[1] + node_max[1]) * 0.5,
        (node_min[2] + node_max[2]) * 0.5,
    ];
    let d = [c[0] - eye[0], c[1] - eye[1], c[2] - eye[2]];
    let half = [
        (node_max[0] - node_min[0]) * 0.5,
        (node_max[1] - node_min[1]) * 0.5,
        (node_max[2] - node_min[2]) * 0.5,
    ];
    let r = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt();
    let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() - r;
    let dist = dist.max(1e-6);
    let pixel_scale = opts.screen_height as f64 / (2.0 * (opts.fov_y_rad * 0.5).tan()) as f64;
    ((spacing / dist) * pixel_scale) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frustum_rejects_offset_box() {
        let proj = crate::render::projection::perspective(45f32.to_radians(), 1.6667, 0.1, 100.0);
        let view = crate::render::projection::view(Vec3::new(0.0, 0.0, -1.0), Vec3::Z, Vec3::Y);
        let f = Frustum::from_view_proj(proj * view);
        assert!(!f.box_outside(Vec3::new(-0.1, -0.1, 0.0), Vec3::new(0.1, 0.1, 0.2)));
        assert!(f.box_outside(Vec3::new(100.0, 0.0, 0.0), Vec3::new(101.0, 1.0, 1.0)));
        // This matrix looks from z = 0 towards +Z, so the sampled scene box is
        // inside the frustum and a box behind the camera is not.
        assert!(!f.box_outside(Vec3::new(-0.1, -0.1, 0.5), Vec3::new(0.1, 0.1, 0.8)));
        assert!(f.box_outside(Vec3::new(-1.0, -1.0, -50.0), Vec3::new(1.0, 1.0, -50.0)));
    }

    #[test]
    fn sse_grows_when_closer() {
        let opts = TraversalOptions::default();
        let near = estimate_sse([-1.0; 3], [1.0; 3], 0.01, [0.0, 0.0, -5.0], &opts);
        let far = estimate_sse([-1.0; 3], [1.0; 3], 0.01, [0.0, 0.0, -500.0], &opts);
        assert!(near > far);
    }
}
#[cfg(test)]
mod depth_tests {
    use super::*;
    use crate::render::projection::{perspective, view};

    #[test]
    fn near_plane_matches_the_wgpu_depth_range() {
        let proj = perspective(60f32.to_radians(), 1.6, 0.5, 100.0);
        // Looks down +Z from the origin.
        let f = Frustum::from_view_proj(proj * view(Vec3::ZERO, Vec3::Z, Vec3::Y));
        assert!(!f.sphere_outside(Vec3::new(0.0, 0.0, 1.0), 0.01));
        // In front of the camera but closer than the near plane.
        assert!(f.sphere_outside(Vec3::new(0.0, 0.0, 0.1), 0.01));
        // Behind the camera must be rejected: with an inverted near plane this
        // is exactly the case that silently survives.
        assert!(f.sphere_outside(Vec3::new(0.0, 0.0, -1.0), 0.01));
        // Beyond the far plane.
        assert!(f.sphere_outside(Vec3::new(0.0, 0.0, 101.0), 0.01));
        // Far off to the side.
        assert!(f.sphere_outside(Vec3::new(50.0, 0.0, 1.0), 0.01));
    }
}
