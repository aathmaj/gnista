//! Gradient backdrop for the 3D view.
//!
//! Purely decorative: it is painted by egui *behind* the point callback, so
//! the GPU pass still clears to the viewport background and blends the splats
//! over it. Gradients are cheap to draw and make the depth of a scene legible
//! even when a scan has few points.

use egui::{Color32, Rect, Ui};

use crate::render::scene::ViewSettings;

/// Presets offered in the View menu.
pub const PRESETS: [(&str, u8); 5] = [
    ("Studio grey", SkyPreset::Studio as u8),
    ("Deep blue", SkyPreset::DeepBlue as u8),
    ("Sunset", SkyPreset::Sunset as u8),
    ("Forest", SkyPreset::Forest as u8),
    ("White paper", SkyPreset::Paper as u8),
];

/// Identifier of a backdrop, stored in [`ViewSettings`] as a `u8` so the
/// settings stay `serde`-friendly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkyPreset {
    Studio = 0,
    DeepBlue = 1,
    Sunset = 2,
    Forest = 3,
    Paper = 4,
}

impl SkyPreset {
    pub fn from_u8(v: u8) -> SkyPreset {
        match v {
            1 => SkyPreset::DeepBlue,
            2 => SkyPreset::Sunset,
            3 => SkyPreset::Forest,
            4 => SkyPreset::Paper,
            _ => SkyPreset::Studio,
        }
    }

    /// `(top, bottom)` colours of the vertical gradient.
    pub fn gradient(self) -> (Color32, Color32) {
        match self {
            SkyPreset::Studio => (Color32::from_rgb(38, 41, 48), Color32::from_rgb(18, 19, 22)),
            SkyPreset::DeepBlue => (Color32::from_rgb(16, 32, 60), Color32::from_rgb(6, 9, 16)),
            SkyPreset::Sunset => (Color32::from_rgb(72, 42, 48), Color32::from_rgb(20, 16, 24)),
            SkyPreset::Forest => (Color32::from_rgb(26, 44, 38), Color32::from_rgb(10, 14, 13)),
            SkyPreset::Paper => (
                Color32::from_rgb(236, 238, 242),
                Color32::from_rgb(196, 200, 208),
            ),
        }
    }
}

/// Human-readable name of a preset index, for combo boxes.
pub fn name(preset: u8) -> &'static str {
    let resolved = SkyPreset::from_u8(preset);
    PRESETS
        .iter()
        .find(|(_, value)| *value == resolved as u8)
        .map(|(name, _)| *name)
        .unwrap_or("Studio grey")
}

/// Paints the backdrop of the 3D view into `rect`.
///
/// The vertices are emitted in one mesh so a 1080p viewport costs a single
/// draw call; when the background is disabled nothing is painted and the GPU
/// clear colour shows through.
pub fn show(ui: &Ui, rect: Rect, view: &ViewSettings) {
    if !view.sky.enabled || rect.width() < 1.0 || rect.height() < 1.0 {
        return;
    }
    let (top, bottom) = SkyPreset::from_u8(view.sky.preset).gradient();
    let mut mesh = egui::epaint::Mesh::default();
    let base = mesh.vertices.len() as u32;
    mesh.colored_vertex(rect.left_top(), top);
    mesh.colored_vertex(rect.right_top(), top);
    mesh.colored_vertex(rect.right_bottom(), bottom);
    mesh.colored_vertex(rect.left_bottom(), bottom);
    mesh.add_triangle(base, base + 1, base + 2);
    mesh.add_triangle(base, base + 2, base + 3);
    ui.painter().add(egui::Shape::mesh(mesh));
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_preset_round_trips_through_its_name() {
        for (label, value) in PRESETS {
            assert_eq!(name(value), label);
            assert_eq!(SkyPreset::from_u8(value) as u8, value);
        }
    }

    #[test]
    fn unknown_indices_fall_back_to_studio_grey() {
        assert_eq!(name(200), PRESETS[0].0);
        assert_eq!(SkyPreset::from_u8(200), SkyPreset::Studio);
    }
}
