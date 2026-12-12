//! SSR octree traversal and spatial queries over a built index.

use super::node::FlatNode;
use crate::cloud::Aabb;
use crate::render::camera::Camera;
use crate::render::culling::Frustum;

/// Octree view settings (screen-space-error based LOD).
#[derive(Clone, Copy, Debug)]
pub struct PointCloudView {
    /// Screen-space error in pixels above which a node splits.
    pub point_size: f32,
    /// Multiplies the node error to bias towards fewer or more points.
    pub sse_bias: f32,
    /// Hard cap on drawn points per cloud.
    pub point_budget: u64,
    /// Hook for the clipping box (world-space).
    pub clip: Option<Aabb>,
}

impl Default for PointCloudView {
    fn default() -> Self {
        Self {
            point_size: 3.0,
            sse_bias: 1.0,
            point_budget: 30_000_000,
            clip: None,
        }
    }
}

/// Selected leaf chunks for the current view.
#[derive(Clone, Debug, Default)]
pub struct VisibleChunks {
    /// Chunk ids plus the number of points each holds.
    pub chunks: Vec<(u32, u32)>,
    pub point_count: u64,
    pub nodes_visited: u32,
}

/// Maximum angle under which a chord of length `spacing` is seen from `dist`.
fn angular_error(spacing: f64, dist: f64) -> f64 {
    if dist <= spacing {
        return 1.0;
    }
    2.0 * (spacing * 0.5 / dist).atan()
}

/// Traverses the octree and collects visible leaf chunks.
pub fn traverse(
    nodes: &[FlatNode],
    camera: &Camera,
    frustum: &Frustum,
    viewport_h: f32,
    view: &PointCloudView,
    out: &mut VisibleChunks,
) {
    out.chunks.clear();
    out.point_count = 0;
    out.nodes_visited = 0;
    if nodes.is_empty() || viewport_h <= 0.0 {
        return;
    }
    let eye = camera.eye();
    let eye32 = glam::Vec3::new(eye[0] as f32, eye[1] as f32, eye[2] as f32);
    let max_angle = view.point_size as f64 * view.sse_bias as f64 / viewport_h as f64;
    let mut stack: Vec<u32> = vec![0];
    while let Some(i) = stack.pop() {
        let Some(node) = nodes.get(i as usize) else {
            continue;
        };
        out.nodes_visited += 1;
        if let Some(clip) = &view.clip
            && !node.intersects(&clip.min, &clip.max)
        {
            continue;
        }
        let inside = !frustum.box_outside(
            glam::Vec3::new(node.min[0] as f32, node.min[1] as f32, node.min[2] as f32),
            glam::Vec3::new(node.max[0] as f32, node.max[1] as f32, node.max[2] as f32),
        );
        if !inside {
            continue;
        }
        let c = node.center();
        let d = [c[0] - eye[0], c[1] - eye[1], c[2] - eye[2]];
        let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let half = node.size();
        let radius = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt() * 0.5;
        let _ = eye32;
        let err = angular_error(node.spacing(), (dist - radius).max(1e-9));
        if node.is_leaf == 1 {
            if out.point_count + node.point_count as u64 <= view.point_budget {
                out.chunks.push((node.chunk, node.point_count));
                out.point_count += node.point_count as u64;
            }
            continue;
        }
        if node.lod != 0 && err <= max_angle {
            // Coarse enough: stop here (non-leaf nodes without a chunk mean we
            // always descend, so this branch only triggers for LOD nodes).
            continue;
        }
        for k in 0..node.child_count as u32 {
            let ci = node.first_child.saturating_add(k);
            if (ci as usize) < nodes.len() {
                stack.push(ci);
            }
        }
    }
}

/// Collects every point index whose position falls inside `box_`.
pub fn query_box(
    nodes: &[FlatNode],
    chunks: &[Vec<u32>],
    points: &dyn Fn(u32) -> [f64; 3],
    box_: &Aabb,
) -> Vec<u32> {
    let mut out = Vec::new();
    let mut stack: Vec<u32> = vec![0];
    while let Some(i) = stack.pop() {
        let Some(node) = nodes.get(i as usize) else {
            continue;
        };
        if !node.intersects(&box_.min, &box_.max) {
            continue;
        }
        if node.is_leaf == 1 {
            if let Some(chunk) = chunks.get(node.chunk as usize) {
                for &pi in chunk {
                    if box_.contains(&points(pi)) {
                        out.push(pi);
                    }
                }
            }
            continue;
        }
        for k in 0..node.child_count as u32 {
            stack.push(node.first_child.saturating_add(k));
        }
    }
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::CloudData;
    use crate::octree::build::build;

    fn scene() -> (CloudData, Vec<FlatNode>, Vec<Vec<u32>>) {
        let mut d = CloudData::new();
        for x in 0..20 {
            for y in 0..20 {
                d.push_point([x as f64, y as f64, 0.0]);
            }
        }
        let b = build(&d, d.bounds(), 16, None).unwrap();
        (d, b.nodes, b.chunks)
    }

    #[test]
    fn box_query_matches_bruteforce() {
        let (d, nodes, chunks) = scene();
        let q = Aabb::from_min_max([3.0, 4.0, -1.0], [10.0, 11.0, 1.0]);
        let got = query_box(&nodes, &chunks, &|i| d.point(i as usize), &q);
        let mut want: Vec<u32> = (0..d.len() as u32)
            .filter(|i| q.contains(&d.point(*i as usize)))
            .collect();
        want.sort_unstable();
        assert_eq!(got, want);
        assert!(!got.is_empty());
    }

    #[test]
    fn empty_box_yields_nothing() {
        let (_, nodes, chunks) = scene();
        let q = Aabb::from_min_max([100.0; 3], [101.0; 3]);
        assert!(query_box(&nodes, &chunks, &|_| [0.0; 3], &q).is_empty());
    }
}
#[cfg(test)]
mod traversal_tests {
    use super::*;
    use crate::cloud::CloudData;
    use crate::octree::build::build;
    use crate::render::camera::Camera;
    use crate::render::culling::Frustum;
    use crate::render::projection;

    #[test]
    fn traversal_descends_to_leaf_chunks() {
        let mut d = CloudData::new();
        for x in 0..20 {
            for y in 0..20 {
                d.push_point([x as f64, y as f64, 0.0]);
            }
        }
        let b = build(&d, d.bounds(), 16, None).unwrap();
        let mut camera = Camera::default();
        camera.frame_box(d.bounds().min, d.bounds().max);
        let eye = camera.eye();
        let fwd = camera.forward();
        let up = camera.up();
        let to_v3 = |v: [f64; 3]| glam::Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32);
        let proj = projection::perspective(camera.fov_y_rad as f32, 1.6, projection::NEAR, 1000.0);
        let view_m = projection::view(to_v3(eye), to_v3(fwd), to_v3(up));
        let frustum = Frustum::from_view_proj(proj * view_m);
        let view = PointCloudView {
            point_size: 1.0,
            ..PointCloudView::default()
        };
        let mut out = VisibleChunks::default();
        traverse(&b.nodes, &camera, &frustum, 720.0, &view, &mut out);
        assert!(!out.chunks.is_empty(), "framed cloud must draw something");
        assert_eq!(out.point_count, d.len() as u64);
        assert!(out.nodes_visited > out.chunks.len() as u32);
        let drawn: u64 = out.chunks.iter().map(|(_, n)| *n as u64).sum();
        assert_eq!(drawn, out.point_count);
    }

    #[test]
    fn point_budget_caps_the_drawn_points() {
        let mut d = CloudData::new();
        for x in 0..20 {
            for y in 0..20 {
                d.push_point([x as f64, y as f64, 0.0]);
            }
        }
        let b = build(&d, d.bounds(), 16, None).unwrap();
        let mut camera = Camera::default();
        camera.frame_box(d.bounds().min, d.bounds().max);
        let to_v3 = |v: [f64; 3]| glam::Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32);
        let proj = projection::perspective(camera.fov_y_rad as f32, 1.6, projection::NEAR, 1000.0);
        let view_m = projection::view(
            to_v3(camera.eye()),
            to_v3(camera.forward()),
            to_v3(camera.up()),
        );
        let frustum = Frustum::from_view_proj(proj * view_m);
        let view = PointCloudView {
            point_size: 1.0,
            point_budget: 50,
            ..PointCloudView::default()
        };
        let mut out = VisibleChunks::default();
        traverse(&b.nodes, &camera, &frustum, 720.0, &view, &mut out);
        assert!(
            out.point_count <= 50,
            "budget overshot: {}",
            out.point_count
        );
    }
}
