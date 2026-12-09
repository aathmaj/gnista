//! Operation log and measurement list.

use egui::{Color32, RichText, Ui};

use crate::project::{LogLevel, Project};

/// Scrolling console of every completed (or failed) operation.
pub fn console(ui: &mut Ui, project: &mut Project) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Operations").strong());
        if ui.small_button("Clear").clicked() {
            project.log.clear();
        }
        if ui.small_button("Copy").clicked() {
            let text: String = project
                .log
                .iter()
                .map(|e| format!("[{:.1}] {}\n", e.seconds, e.text))
                .collect();
            ui.ctx().copy_text(text);
        }
    });
    ui.separator();
    let row_height = ui.text_style_height(&egui::TextStyle::Monospace);
    let rows = project.log.len();
    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .stick_to_bottom(true)
        .show_rows(ui, row_height, rows, |ui, range| {
            for i in range {
                if let Some(entry) = project.log.get(i) {
                    let colour = match entry.level {
                        LogLevel::Info => Color32::from_gray(200),
                        LogLevel::Success => crate::ui::theme::SUCCESS,
                        LogLevel::Warning => crate::ui::theme::WARNING,
                        LogLevel::Error => crate::ui::theme::DANGER,
                    };
                    ui.label(RichText::new(&entry.text).monospace().small().color(colour));
                }
            }
        });
}

/// Measurement list with one-click clearing.
pub fn measurements(ui: &mut Ui, project: &mut Project) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Measurements").strong());
        if ui.small_button("Clear all").clicked() {
            project.measurements.clear();
        }
        if ui.small_button("Close polyline").clicked() {
            let closed = project
                .measurements
                .polylines
                .last()
                .map(|p| p.closed_length())
                .unwrap_or(0.0);
            project.log_info(format!("Closed polyline length {closed:.4} m"));
        }
    });
    ui.separator();
    if project.measurements.is_empty() && project.measurements.pending.is_empty() {
        ui.label(
            RichText::new("Use the Measure tools in the toolbar, then click in the viewport.")
                .weak()
                .small(),
        );
        return;
    }
    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            for seg in &project.measurements.segments {
                ui.label(RichText::new(seg.summary()).monospace().small());
            }
            for angle in &project.measurements.angles {
                ui.label(RichText::new(angle.summary()).monospace().small());
            }
            for line in &project.measurements.polylines {
                ui.label(RichText::new(line.summary()).monospace().small());
            }
            if !project.measurements.pending.is_empty() {
                ui.label(
                    RichText::new(format!(
                        "{} point(s) pending",
                        project.measurements.pending.len()
                    ))
                    .small()
                    .weak(),
                );
            }
        });
}
