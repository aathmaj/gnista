//! Screen-space point picking against the CPU copy of the cloud points.

use super::{
    camera::Camera,
    projection::{NEAR, project_point},
};

/// Result of a picking query.
#[derive(Clone, Copy, Debug)]
pub struct PickHit {
    pub cloud_id: u64,
    pub point_index: u32,
    /// Distance from the camera eye in world units.
    pub distance: f64,
}

/// Finds the closest point to a pixel within `radius_px`.
///
/// Returns the hit point index. The caller maps it back to the cloud.
pub fn pick_nearest(
    camera: &Camera,
    viewport: [f32; 2],
    cursor: [f32; 3],
    radius_px: f32,
    points: &dyn PickableCloud,
) -> Option<(u32, f64)> {
    let eye = camera.eye();
    let mut best: Option<(u32, f32, f64)> = None;
    let mut check = |i: u32, p: [f64; 3]| {
        let Some((sx, sy, dist)) = project_point(camera, viewport, p) else {
            return;
        };
        if dist <= NEAR as f64 {
            return;
        }
        let dx = sx - cursor[0];
        let dy = sy - cursor[1];
        let d2 = dx * dx + dy * dy;
        if d2 > radius_px * radius_px {
            return;
        }
        let hit_rank = d2;
        if best.is_none_or(|(_, bd2, _)| hit_rank < bd2) {
            let wd = ((p[0] - eye[0]).powi(2) + (p[1] - eye[1]).powi(2) + (p[2] - eye[2]).powi(2))
                .sqrt();
            best = Some((i, hit_rank, wd));
        }
    };
    points.for_each_point_in_box(camera, viewport, cursor, radius_px.max(1.0), &mut check);
    best.map(|(i, _, d)| (i, d))
}

/// Abstraction over point sources so picking can work on in-memory clouds and on
/// row caches without materializing every point.
pub trait PickableCloud {
    fn len(&self) -> usize;
    fn point(&self, i: u32) -> [f64; 3];

    fn for_each_point_in_box(
        &self,
        _camera: &Camera,
        _viewport: [f32; 2],
        _cursor: [f32; 3],
        _pad_px: f32,
        f: &mut dyn FnMut(u32, [f64; 3]),
    ) {
        for i in 0..self.len() as u32 {
            f(i, self.point(i));
        }
    }
}
