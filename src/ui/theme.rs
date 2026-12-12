//! Dark, contrast-forward theme so 3D point colours are judged against a
//! neutral background instead of egui's default.

use egui::{Color32, CornerRadius, Stroke, Visuals};

/// Near-black background used behind the 3D viewport.
pub const VIEWPORT_BG: Color32 = Color32::from_rgb(18, 19, 22);
/// Accent used for selections, sliders and progress bars.
pub const ACCENT: Color32 = Color32::from_rgb(96, 165, 250);

/// Background of data panels (plots, tables) inside a dock tab.
pub const PANEL_BG: Color32 = Color32::from_rgb(24, 26, 30);

/// Plot grid lines and separators.
pub const GRID: Color32 = Color32::from_rgb(48, 52, 58);

/// Primary text on panels.
pub const TEXT: Color32 = Color32::from_rgb(226, 232, 240);

/// Secondary text, axis labels, hints.
pub const MUTED: Color32 = Color32::from_rgb(138, 148, 162);
/// Warning colour for cancellable jobs.
pub const WARNING: Color32 = Color32::from_rgb(245, 176, 65);
/// Error colour for failed jobs and modal notices.
pub const DANGER: Color32 = Color32::from_rgb(239, 98, 98);
/// Success colour for completed operations.
pub const SUCCESS: Color32 = Color32::from_rgb(110, 200, 130);

/// Applies the PointForge look to a context.
pub fn apply(ctx: &egui::Context) {
    let mut visuals = Visuals::dark();
    visuals.override_text_color = Some(Color32::from_rgb(214, 218, 224));
    visuals.panel_fill = Color32::from_rgb(28, 30, 34);
    visuals.window_fill = Color32::from_rgb(32, 34, 39);
    visuals.extreme_bg_color = VIEWPORT_BG;
    visuals.faint_bg_color = Color32::from_rgb(36, 38, 44);
    visuals.window_stroke = Stroke::new(1.0, Color32::from_rgb(56, 60, 68));
    visuals.selection.bg_fill = ACCENT.gamma_multiply(0.55);
    visuals.selection.stroke = Stroke::new(1.0, ACCENT);
    visuals.slider_trailing_fill = true;
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(4);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(4);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(4);
    visuals.widgets.active.corner_radius = CornerRadius::same(4);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(44, 47, 54);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(58, 62, 70);
    visuals.widgets.active.bg_fill = ACCENT.gamma_multiply(0.7);
    ctx.all_styles_mut(|style| {
        style.visuals = visuals.clone();
        style.spacing.item_spacing = egui::vec2(6.0, 6.0);
        style.spacing.button_padding = egui::vec2(8.0, 3.0);
        style.spacing.interact_size.y = 20.0;
    });
}
