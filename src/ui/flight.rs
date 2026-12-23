//! Skeleton-based camera flight lines and station keyframes.
//!
//! Users can capture camera stations as keyframes, play a smooth Catmull-Rom
//! flythrough in the viewport, or export the flight path as numbered PNGs.

use egui::{RichText, Ui};

use crate::project::Project;
use crate::render::Camera;

/// A single camera station along a flight line.
#[derive(Clone, Debug)]
pub struct CameraKeyframe {
    pub name: String,
    pub pivot: [f64; 3],
    pub distance: f64,
    pub yaw: f64,
    pub pitch: f64,
    pub ortho_height: f64,
}

impl CameraKeyframe {
    pub fn from_camera(name: impl Into<String>, cam: &Camera) -> Self {
        Self {
            name: name.into(),
            pivot: cam.pivot,
            distance: cam.distance,
            yaw: cam.yaw,
            pitch: cam.pitch,
            ortho_height: cam.ortho_height,
        }
    }

    pub fn apply_to(&self, cam: &mut Camera) {
        cam.pivot = self.pivot;
        cam.distance = self.distance;
        cam.yaw = self.yaw;
        cam.pitch = self.pitch;
        cam.ortho_height = self.ortho_height;
    }
}

/// Editable list of camera keyframes with smooth playback.
#[derive(Clone, Debug)]
pub struct FlightPath {
    pub show: bool,
    pub keyframes: Vec<CameraKeyframe>,
    pub duration_secs: f32,
    pub playing: bool,
    pub looping: bool,
    pub time: f32,
    pub export_requested: bool,
    pub export_gif_requested: bool,
}

impl Default for FlightPath {
    fn default() -> Self {
        Self {
            show: false,
            keyframes: Vec::new(),
            duration_secs: 6.0,
            playing: false,
            looping: true,
            time: 0.0,
            export_requested: false,
            export_gif_requested: false,
        }
    }
}

impl FlightPath {
    /// Captures the current camera as the next station keyframe.
    pub fn add_keyframe(&mut self, cam: &Camera) {
        let idx = self.keyframes.len() + 1;
        self.keyframes
            .push(CameraKeyframe::from_camera(format!("Station {idx}"), cam));
    }

    /// Evaluates the interpolated camera at normalized `u` in `[0, 1]`.
    pub fn sample_camera(&self, u: f32, template: &Camera) -> Option<Camera> {
        let count = self.keyframes.len();
        if count == 0 {
            return None;
        }
        let mut cam = template.clone();
        if count == 1 {
            self.keyframes[0].apply_to(&mut cam);
            return Some(cam);
        }
        let u = u.clamp(0.0, 1.0);
        let scaled = u * (count - 1) as f32;
        let seg = (scaled.floor() as usize).min(count - 2);
        let t = (scaled - seg as f32) as f64;

        let p0 = &self.keyframes[seg.saturating_sub(1)];
        let p1 = &self.keyframes[seg];
        let p2 = &self.keyframes[seg + 1];
        let p3 = &self.keyframes[(seg + 2).min(count - 1)];

        cam.pivot = [
            catmull_rom(p0.pivot[0], p1.pivot[0], p2.pivot[0], p3.pivot[0], t),
            catmull_rom(p0.pivot[1], p1.pivot[1], p2.pivot[1], p3.pivot[1], t),
            catmull_rom(p0.pivot[2], p1.pivot[2], p2.pivot[2], p3.pivot[2], t),
        ];
        cam.distance = catmull_rom(p0.distance, p1.distance, p2.distance, p3.distance, t).max(1e-4);
        cam.ortho_height = catmull_rom(
            p0.ortho_height,
            p1.ortho_height,
            p2.ortho_height,
            p3.ortho_height,
            t,
        )
        .max(1e-4);
        cam.pitch = lerp_smooth(p1.pitch, p2.pitch, t);
        cam.yaw = lerp_angle(p1.yaw, p2.yaw, smoothstep(t));
        Some(cam)
    }

    /// Advances playback by `dt` seconds and updates `project.camera`.
    pub fn tick(&mut self, project: &mut Project, dt: f32) {
        if !self.playing || self.keyframes.len() < 2 {
            return;
        }
        let dur = self.duration_secs.max(0.5);
        self.time += dt.max(0.0);
        if self.time >= dur {
            if self.looping {
                self.time %= dur;
            } else {
                self.time = dur;
                self.playing = false;
            }
        }
        if let Some(cam) = self.sample_camera(self.time / dur, &project.camera) {
            project.camera = cam;
        }
    }

    /// Draws the flight-line keyframe bar.
    pub fn ui(&mut self, ui: &mut Ui, project: &mut Project) {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Flight line").strong().small());
            if ui
                .button("+ Keyframe")
                .on_hover_text("Add current camera pose as a station keyframe")
                .clicked()
            {
                self.add_keyframe(&project.camera);
            }
            if self.keyframes.len() >= 2 {
                let play = if self.playing { "⏸ Pause" } else { "▶ Fly" };
                if ui.button(play).clicked() {
                    self.playing = !self.playing;
                }
                if ui.button("⏹ Reset").clicked() {
                    self.playing = false;
                    self.time = 0.0;
                    if let Some(cam) = self.sample_camera(0.0, &project.camera) {
                        project.camera = cam;
                    }
                }
                ui.checkbox(&mut self.looping, "Loop");
                ui.add(
                    egui::Slider::new(&mut self.duration_secs, 1.0..=60.0)
                        .text("s")
                        .fixed_decimals(0),
                );
                if ui
                    .button("Export PNGs…")
                    .on_hover_text("Render 24 FPS frames along this flight path to PNGs")
                    .clicked()
                {
                    self.export_requested = true;
                }
                if ui
                    .button("Export GIF…")
                    .on_hover_text("Render this flight path as an animated GIF")
                    .clicked()
                {
                    self.export_gif_requested = true;
                }
            } else {
                ui.label(
                    RichText::new("Add 2+ keyframes to play or export a flythrough")
                        .small()
                        .weak(),
                );
            }
            if !self.keyframes.is_empty() && ui.small_button("Clear").clicked() {
                self.keyframes.clear();
                self.playing = false;
                self.time = 0.0;
            }
            ui.separator();
            let mut jump = None;
            let mut remove = None;
            for (i, kf) in self.keyframes.iter().enumerate() {
                ui.horizontal(|ui| {
                    if ui.small_button(&kf.name).clicked() {
                        jump = Some(i);
                    }
                    if ui.small_button("×").on_hover_text("Remove").clicked() {
                        remove = Some(i);
                    }
                });
            }
            if let Some(i) = jump {
                self.keyframes[i].apply_to(&mut project.camera);
            }
            if let Some(i) = remove {
                self.keyframes.remove(i);
            }
        });
    }
}

fn smoothstep(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp_smooth(a: f64, b: f64, t: f64) -> f64 {
    let s = smoothstep(t);
    a + (b - a) * s
}

fn lerp_angle(a: f64, b: f64, t: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    let mut diff = (b - a).rem_euclid(tau);
    if diff > std::f64::consts::PI {
        diff -= tau;
    }
    a + diff * t
}

fn catmull_rom(p0: f64, p1: f64, p2: f64, p3: f64, t: f64) -> f64 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolates_between_two_keyframes() {
        let mut path = FlightPath::default();
        let mut cam = Camera::default();
        cam.pivot = [0.0, 0.0, 0.0];
        cam.distance = 10.0;
        path.add_keyframe(&cam);

        cam.pivot = [10.0, 0.0, 0.0];
        cam.distance = 20.0;
        path.add_keyframe(&cam);

        let mid = path.sample_camera(0.5, &cam).expect("mid");
        assert!((mid.pivot[0] - 5.0).abs() < 1e-6);
        assert!((mid.distance - 15.0).abs() < 1e-6);
    }
}
