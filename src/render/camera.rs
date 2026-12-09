//! Viewer state and input mapping for the 3D viewport.
//!
//! Camera state is `f64`; only the near plane and screen space are `f32`.

use std::f64::consts::PI;

use super::projection::Projection;

/// How the mouse drags mapped onto the viewport move the camera.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavigationMode {
    Orbit,
    Pan,
    FirstPerson,
}

/// Pose of the viewport camera in world space.
#[derive(Clone, Debug)]
pub struct Camera {
    /// Pivot / orbit target in `f64` world coordinates.
    pub pivot: [f64; 3],
    /// Distance from pivot to eye.
    pub distance: f64,
    /// Camera yaw (radians, 0 = looking towards -Y) and pitch.
    pub yaw: f64,
    pub pitch: f64,
    /// World units per screen height at the pivot plane (orthographic).
    pub ortho_height: f64,
    pub projection: Projection,
    pub mode: NavigationMode,
    pub fov_y_rad: f64,
    /// Camera yaw/pitch delta applied by the WASD/fly navigation.
    pub fly_speed: f64,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            pivot: [0.0; 3],
            distance: 10.0,
            yaw: 0.6,
            pitch: 0.5,
            ortho_height: 10.0,
            projection: Projection::Perspective,
            mode: NavigationMode::Orbit,
            fov_y_rad: 45.0 * PI / 180.0,
            fly_speed: 10.0,
        }
    }
}

impl Camera {
    /// Camera forward direction (unit vector) in world space.
    pub fn forward(&self) -> [f64; 3] {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        [cy * cp, sy * cp, sp]
    }

    /// Camera up vector in world space.
    pub fn up(&self) -> [f64; 3] {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        [-cy * sp, -sy * sp, cp]
    }

    /// Camera right vector in world space.
    pub fn right(&self) -> [f64; 3] {
        let (sy, cy) = self.yaw.sin_cos();
        [-sy, cy, 0.0]
    }

    /// Eye position = pivot - forward * distance.
    pub fn eye(&self) -> [f64; 3] {
        let f = self.forward();
        [
            self.pivot[0] - f[0] * self.distance,
            self.pivot[1] - f[1] * self.distance,
            self.pivot[2] - f[2] * self.distance,
        ]
    }

    /// Derives the yaw/pitch/distance that reproduces a look-at pose.
    pub fn look_at(&mut self, eye: [f64; 3], pivot: [f64; 3]) {
        self.pivot = pivot;
        let d = [pivot[0] - eye[0], pivot[1] - eye[1], pivot[2] - eye[2]];
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        self.distance = len.max(1e-9);
        let f = [
            d[0] / len.max(1e-9),
            d[1] / len.max(1e-9),
            d[2] / len.max(1e-9),
        ];
        self.pitch = f[2].clamp(-1.0, 1.0).asin();
        self.yaw = f[1].atan2(f[0]);
    }

    /// Frames a bounding box: centers the pivot and picks a comfortable distance.
    pub fn frame_box(&mut self, min: [f64; 3], max: [f64; 3]) {
        let c = [
            (min[0] + max[0]) * 0.5,
            (min[1] + max[1]) * 0.5,
            (min[2] + max[2]) * 0.5,
        ];
        let size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
        let radius = (size[0] * size[0] + size[1] * size[1] + size[2] * size[2]).sqrt() * 0.5;
        let radius = radius.max(dict_min_radius());
        self.pivot = c;
        self.distance = radius * 2.2;
        self.ortho_height = radius * 2.2;
    }

    /// Moves the pivot by a world-space delta, keeping the eye fixed.
    /// `1.0` for perspective and `ortho_height / distance` for orthographic,
    /// i.e. how many world units one camera-distance unit covers on screen.
    pub fn world_per_unit(&self) -> f64 {
        match self.projection {
            Projection::Perspective => (self.fov_y_rad * 0.5).tan() * 2.0,
            Projection::Orthographic => (self.ortho_height / self.distance.max(1e-9)).max(1e-9),
        }
    }

    pub fn pan(&mut self, dx: f64, dy: f64) {
        let r = self.right();
        let u = self.up();
        self.pivot[0] += r[0] * dx + u[0] * dy;
        self.pivot[1] += r[1] * dx + u[1] * dy;
        self.pivot[2] += r[2] * dx + u[2] * dy;
    }

    /// Orbits around the pivot.
    pub fn orbit(&mut self, d_yaw: f64, d_pitch: f64) {
        self.yaw += d_yaw;
        self.pitch = (self.pitch + d_pitch).clamp(-PI * 0.5 + 0.01, PI * 0.5 - 0.01);
    }

    /// Zooms multiplicatively (values > 1 move away).
    pub fn zoom(&mut self, factor: f64) {
        let f = factor.clamp(0.02, 50.0);
        self.distance = (self.distance * f).clamp(1e-4, 1e12);
        self.ortho_height = (self.ortho_height * f).clamp(1e-4, 1e12);
    }

    /// Translates pivot and eye together (fly mode).
    pub fn fly(&mut self, fwd: f64, strafe: f64, lift: f64) {
        let f = self.forward();
        let r = self.right();
        for i in 0..3 {
            self.pivot[i] += f[i] * fwd + r[i] * strafe + [0.0, 0.0, 1.0][i] * lift;
        }
    }

    /// Sets the standard view (1 = top, 2 = front, 3 = right, 4 = bottom, 5 = back, 6 = left).
    pub fn set_standard_view(&mut self, n: u8) {
        let (yaw, pitch) = match n {
            1 => (0.0, PI * 0.5 - 0.001),  // top
            2 => (PI * 0.5, 0.0),          // front (looking +Y)
            3 => (0.0, 0.0),               // right (looking +X)
            4 => (0.0, -PI * 0.5 + 0.001), // bottom
            5 => (-PI * 0.5, 0.0),         // back (looking -Y)
            6 => (PI, 0.0),                // left (looking -X)
            _ => return,
        };
        self.yaw = yaw;
        self.pitch = pitch;
    }

    /// Orientation gizmo: view direction vector.
    pub fn view_dir(&self) -> [f64; 3] {
        self.forward()
    }
}

fn dict_min_radius() -> f64 {
    1e-3
}

/// Camera with a project matrices helper so it can be unit-tested.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn look_at_roundtrip() {
        let mut c = Camera::default();
        c.look_at([1.0, 2.0, 3.0], [0.0, 0.0, 0.0]);
        let e = c.eye();
        assert!(
            (e[0] - 1.0).abs() < 1e-9 && (e[1] - 2.0).abs() < 1e-9 && (e[2] - 3.0).abs() < 1e-9
        );
        let f = c.forward();
        assert!((f[0] + 1.0 / 14f64.sqrt()).abs() < 1e-6);
    }

    #[test]
    fn frame_box_keeps_points_inside() {
        let mut c = Camera::default();
        c.frame_box(
            [500_000.0, 4_000_000.0, 10.0],
            [500_020.0, 4_000_010.0, 16.0],
        );
        assert!((c.pivot[0] - 500_010.0).abs() < 1e-6);
        assert!(c.distance > 5.0);
    }

    #[test]
    fn pitch_is_clamped() {
        let mut c = Camera::default();
        c.orbit(0.0, 10.0);
        assert!(c.pitch < PI * 0.5);
    }

    #[test]
    fn standard_views_are_distinct() {
        let mut c = Camera::default();
        let mut dirs = Vec::new();
        for n in 1..=6 {
            c.set_standard_view(n);
            dirs.push(c.view_dir());
        }
        assert_eq!(dirs.len(), 6);
        for i in 0..6 {
            for j in (i + 1)..6 {
                let d = (dirs[i][0] - dirs[j][0]).abs()
                    + (dirs[i][1] - dirs[j][1]).abs()
                    + (dirs[i][2] - dirs[j][2]).abs();
                assert!(d > 0.5, "views {i} and {j} too close");
            }
        }
    }
}
