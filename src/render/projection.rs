//! Projection matrices expressed in `f32` after the `f64` RTE subtraction.

use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Projection {
    Perspective,
    Orthographic,
}

/// Near plane distance in world units. Points closer than this are clipped
/// (`f32` is safe because it is a *relative* offset from the eye).
pub const NEAR: f32 = 0.02;

/// Builds a right-handed perspective matrix with reversed-Z disabled and a
/// depth range of `[0, 1]` (wgpu convention).
pub fn perspective(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let aspect = if aspect.is_finite() && aspect > 0.0 {
        aspect
    } else {
        1.0
    };
    let f = 1.0 / (fov_y_rad * 0.5).tan();
    let nf = 1.0 / (near - far);
    Mat4::from_cols(
        Vec4::new(f / aspect, 0.0, 0.0, 0.0),
        Vec4::new(0.0, f, 0.0, 0.0),
        Vec4::new(0.0, 0.0, far * nf, -1.0),
        Vec4::new(0.0, 0.0, far * near * nf, 0.0),
    )
}

/// Builds an orthographic matrix from a world-space view height.
pub fn orthographic(view_height: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let aspect = if aspect.is_finite() && aspect > 0.0 {
        aspect
    } else {
        1.0
    };
    let h = if view_height.is_finite() && view_height > 0.0 {
        view_height
    } else {
        1.0
    };
    let w = h * aspect;
    Mat4::from_cols(
        Vec4::new(2.0 / w, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 / h, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0 / (near - far), 0.0),
        Vec4::new(0.0, 0.0, near / (near - far), 1.0),
    )
}

/// Builds the view matrix for a camera eye/direction pair.
///
/// The right axis is `up × forward`, matching [`Camera::right`] and therefore
/// [`project_point`], so the GPU image and the CPU picking agree pixel for
/// pixel.
pub fn view(eye: Vec3, forward: Vec3, up: Vec3) -> Mat4 {
    let f = forward.normalize_or_zero();
    let u = up.normalize_or_zero();
    let r = u.cross(f);
    Mat4::from_cols(
        Vec4::new(r.x, u.x, -f.x, 0.0),
        Vec4::new(r.y, u.y, -f.y, 0.0),
        Vec4::new(r.z, u.z, -f.z, 0.0),
        Vec4::new(-r.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

/// Projects a world point to screen pixels and returns its view distance.
///
/// The camera pose is `f64`; the returned pixel coordinates are `f32`, which is
/// plenty for a 4K viewport.
pub fn project_point(
    camera: &super::camera::Camera,
    viewport: [f32; 2],
    p: [f64; 3],
) -> Option<(f32, f32, f64)> {
    let eye = camera.eye();
    let f = camera.forward();
    let r = camera.right();
    let u = camera.up();
    let d = [p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]];
    let z = d[0] * f[0] + d[1] * f[1] + d[2] * f[2];
    if z <= NEAR as f64 {
        return None;
    }
    let x = d[0] * r[0] + d[1] * r[1] + d[2] * r[2];
    let y = d[0] * u[0] + d[1] * u[1] + d[2] * u[2];
    let aspect = viewport[0] / viewport[1].max(1.0);
    let (nx, ny) = match camera.projection {
        Projection::Perspective => {
            let t = (camera.fov_y_rad * 0.5).tan() as f32;
            ((x / z) as f32 / (t * aspect), (y / z) as f32 / t)
        }
        Projection::Orthographic => {
            let h = (camera.ortho_height * 0.5) as f32;
            (x as f32 / (h * aspect), y as f32 / h)
        }
    };
    let px = (nx * 0.5 + 0.5) * viewport[0];
    let py = (0.5 - ny * 0.5) * viewport[1];
    Some((px, py, z))
}

/// Unprojects a screen pixel into a world-space ray `(origin, direction)`.
pub fn screen_ray(
    camera: &super::camera::Camera,
    viewport: [f32; 2],
    cursor: [f32; 2],
) -> ([f64; 3], [f64; 3]) {
    let eye = camera.eye();
    let f = camera.forward();
    let r = camera.right();
    let u = camera.up();
    let aspect = (viewport[0] / viewport[1].max(1.0)) as f64;
    let nx = (cursor[0] as f64 / viewport[0].max(1.0) as f64) * 2.0 - 1.0;
    let ny = 1.0 - (cursor[1] as f64 / viewport[1].max(1.0) as f64) * 2.0;
    let tan_half = (camera.fov_y_rad * 0.5).tan();
    let (sx, sy) = match camera.projection {
        Projection::Perspective => (nx * tan_half * aspect, ny * tan_half),
        Projection::Orthographic => {
            let h = camera.ortho_height * 0.5;
            (nx * h * aspect, ny * h)
        }
    };
    // Normalised direction: the pixel offset is measured on the plane one unit
    // ahead of the eye (perspective) or perpendicular to the view (ortho), which
    // makes `screen_ray` the exact inverse of `project_point` up to the f32
    // pixel rounding, and keeps ray parameters world-scaled.
    let dir = [
        f[0] + r[0] * sx + u[0] * sy,
        f[1] + r[1] * sx + u[1] * sy,
        f[2] + r[2] * sx + u[2] * sy,
    ];
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if len > 1e-12 {
        (eye, [dir[0] / len, dir[1] / len, dir[2] / len])
    } else {
        (eye, f)
    }
}

/// Distance along a ray-plane intersection with the world Z = 0 plane, used by
/// the ground-plane measurement tools.
pub fn ray_plane_z(origin: [f64; 3], dir: [f64; 3], plane_z: f64) -> Option<[f64; 3]> {
    if dir[2].abs() < 1e-9 {
        return None;
    }
    let t = (plane_z - origin[2]) / dir[2];
    if t < 0.0 {
        return None;
    }
    Some([origin[0] + dir[0] * t, origin[1] + dir[1] * t, plane_z])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perspective_projects_near_and_far() {
        let m = perspective(45f32.to_radians(), 1.5, 0.1, 1000.0);
        let p = m * Vec4::new(0.0, 0.0, -0.1, 1.0);
        let ndc_z = p.z / p.w;
        assert!(ndc_z.abs() < 1e-4);
        let p = m * Vec4::new(0.0, 0.0, -1000.0, 1.0);
        let ndc_z = p.z / p.w;
        assert!((ndc_z - 1.0).abs() < 1e-3);
    }

    #[test]
    fn ortho_maps_height_to_unit() {
        let m = orthographic(10.0, 1.0, -1000.0, 1000.0);
        let p = m * Vec4::new(0.0, 5.0, 0.0, 1.0);
        assert!((p.y / p.w - 1.0).abs() < 1e-4);
    }

    #[test]
    fn project_center_is_viewport_center() {
        let mut c = crate::render::camera::Camera::default();
        c.look_at([0.0, 0.0, 5.0], [0.0, 0.0, 0.0]);
        let (x, y, d) = project_point(&c, [800.0, 600.0], [0.0, 0.0, 0.0]).unwrap();
        assert!((x - 400.0).abs() < 0.5 && (y - 300.0).abs() < 0.5);
        assert!((d - 5.0).abs() < 1e-6);
    }

    #[test]
    fn project_behind_camera_is_none() {
        let c = crate::render::camera::Camera::default();
        assert!(
            project_point(
                &c,
                [800.0, 600.0],
                [c.eye()[0], c.eye()[1], c.eye()[2] - 100.0]
            )
            .is_none()
        );
    }

    #[test]
    fn screen_ray_hits_projected_point() {
        let mut c = crate::render::camera::Camera::default();
        c.look_at([2.0, 3.0, 4.0], [0.0, 0.0, 0.0]);
        let p = [0.5, -0.25, 0.125];
        let (x, y, _) = project_point(&c, [640.0, 480.0], p).unwrap();
        let (o, d) = screen_ray(&c, [640.0, 480.0], [x, y]);
        // The ray through the projected pixel must pass close to p.
        let v = [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
        let t = v[0] * d[0] + v[1] * d[1] + v[2] * d[2];
        let closest = [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
        let err = ((closest[0] - p[0]).powi(2)
            + (closest[1] - p[1]).powi(2)
            + (closest[2] - p[2]).powi(2))
        .sqrt();
        // `project_point` reports pixels as `f32`, so the re-unprojected ray picks
        // up a sub-pixel tangential offset (a few centimetres at camera scale).
        let depth = (p[0] - o[0]) * d[0] + (p[1] - o[1]) * d[1] + (p[2] - o[2]) * d[2];
        assert!(
            err < 1e-2 + 1e-3 * depth.abs(),
            "err {err} o={o:?} d={d:?} px=({x},{y})"
        );
    }
}
