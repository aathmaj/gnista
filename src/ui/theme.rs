//! Dark, contrast-forward workstation theme so 3D point colours are judged
//! against a neutral obsidian background with crisp hierarchy and subtle cards.

use egui::{Color32, CornerRadius, Frame, Margin, RichText, Stroke, Ui, Visuals};

/// Near-black background used behind the 3D viewport.
pub const VIEWPORT_BG: Color32 = Color32::from_rgb(16, 18, 22);
/// Electric-blue accent used for active tools, selections, sliders and progress bars.
pub const ACCENT: Color32 = Color32::from_rgb(88, 166, 255);

/// Background of data panels (plots, tables) inside a dock tab.
pub const PANEL_BG: Color32 = Color32::from_rgb(22, 25, 31);

/// Elevated card surface inside sidebars and inspectors.
pub const CARD_BG: Color32 = Color32::from_rgb(29, 33, 41);

/// Subtle hairline border for cards, toolbars and pills.
pub const BORDER: Color32 = Color32::from_rgb(48, 55, 68);

/// Plot grid lines and separators.
pub const GRID: Color32 = Color32::from_rgb(46, 51, 60);

/// Primary text on panels.
pub const TEXT: Color32 = Color32::from_rgb(230, 236, 244);

/// Secondary text, axis labels, hints.
pub const MUTED: Color32 = Color32::from_rgb(138, 149, 165);
/// Warning colour for cancellable jobs.
pub const WARNING: Color32 = Color32::from_rgb(245, 176, 65);
/// Error colour for failed jobs and modal notices.
pub const DANGER: Color32 = Color32::from_rgb(244, 96, 96);
/// Success colour for completed operations.
pub const SUCCESS: Color32 = Color32::from_rgb(76, 198, 128);

/// Applies the Gnista workstation look to an egui context.
pub fn apply(ctx: &egui::Context) {
    let mut visuals = Visuals::dark();
    visuals.override_text_color = Some(TEXT);
    visuals.panel_fill = PANEL_BG;
    visuals.window_fill = Color32::from_rgb(26, 30, 37);
    visuals.extreme_bg_color = VIEWPORT_BG;
    visuals.faint_bg_color = CARD_BG;
    visuals.window_stroke = Stroke::new(1.0, BORDER);
    visuals.window_corner_radius = CornerRadius::same(8);
    visuals.selection.bg_fill = ACCENT.gamma_multiply(0.32);
    visuals.selection.stroke = Stroke::new(1.0, ACCENT);
    visuals.slider_trailing_fill = true;

    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(5);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(5);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(38, 43, 52);
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(34, 39, 48);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(52, 59, 72));
    visuals.widgets.hovered.corner_radius = CornerRadius::same(5);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(50, 57, 69);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT.gamma_multiply(0.75));
    visuals.widgets.active.corner_radius = CornerRadius::same(5);
    visuals.widgets.active.bg_fill = ACCENT.gamma_multiply(0.55);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT);

    ctx.all_styles_mut(|style| {
        style.visuals = visuals.clone();
        style.spacing.item_spacing = egui::vec2(7.0, 6.0);
        style.spacing.button_padding = egui::vec2(9.0, 4.0);
        style.spacing.interact_size.y = 22.0;
        style.spacing.window_margin = Margin::same(10);
    });
}

/// Renders a subtle card container used to group inspector sections.
pub fn card(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui)) {
    Frame::NONE
        .fill(CARD_BG)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, add_contents);
}

/// Renders a crisp section title inside a card or panel.
pub fn section_title(ui: &mut Ui, title: &str) {
    ui.label(RichText::new(title).strong().size(12.5).color(TEXT));
}
