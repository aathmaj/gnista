//! Bottom status bar: point counts, FPS, VRAM, cursor coordinates and the
//! cancellable progress bars of running jobs.

use egui::{RichText, Ui};

use crate::job::JobState;
use crate::project::Project;
use crate::ui::db_tree::human_points;

/// Draws the status bar; returns the job id the user asked to cancel.
pub fn show(
    ui: &mut Ui,
    project: &mut Project,
    fps: f32,
    points_drawn: u64,
    vram_bytes: u64,
) -> Option<u64> {
    let mut cancel = None;
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!(
                "{} pts",
                human_points(project.total_points() as usize)
            ))
            .small(),
        );
        ui.separator();
        ui.label(
            RichText::new(format!("{points_drawn} drawn"))
                .small()
                .weak(),
        );
        ui.separator();
        ui.label(RichText::new(format!("{fps:.0} FPS")).small());
        ui.separator();
        let budget = project.vram_budget.max(1);
        let frac = (vram_bytes as f32 / budget as f32).clamp(0.0, 1.0);
        let colour = if frac > 0.9 {
            crate::ui::theme::DANGER
        } else if frac > 0.7 {
            crate::ui::theme::WARNING
        } else {
            crate::ui::theme::SUCCESS
        };
        ui.label(
            RichText::new(format!(
                "VRAM {:.0}/{:.0} MB",
                to_mb(vram_bytes),
                to_mb(budget)
            ))
            .small()
            .color(colour),
        );
        ui.separator();
        match project.cursor {
            Some(p) => ui.label(
                RichText::new(format!("X {:.3}  Y {:.3}  Z {:.3}", p[0], p[1], p[2]))
                    .monospace()
                    .small(),
            ),
            None => ui.label(RichText::new("X --  Y --  Z --").monospace().small().weak()),
        };
        ui.separator();
        ui.label(RichText::new(&project.last_status).small().weak());

        let jobs: Vec<_> = project.running_jobs();
        if jobs.is_empty() {
            return;
        }
        ui.separator();
        for (id, title, progress, state) in jobs {
            let fraction = progress.fraction();
            let bar = egui::ProgressBar::new(fraction)
                .desired_width(120.0)
                .text(RichText::new(format!("{} {:.0}%", title, fraction * 100.0)).small());
            ui.add(bar);
            let stage = progress.stage();
            if !stage.is_empty() {
                ui.label(RichText::new(stage).small().weak());
            }
            let running = matches!(state, JobState::Running);
            if running
                && ui
                    .small_button("✕")
                    .on_hover_text("Cancel this job")
                    .clicked()
            {
                cancel = Some(id);
            }
        }
    });
    cancel
}

fn to_mb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}
