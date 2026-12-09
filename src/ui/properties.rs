//! Properties and scalar-field inspector.

use egui::{RichText, Ui};

use crate::cloud::{ColorMap, RenderColorSpec, ScalarAttribute};
use crate::project::Project;

/// Right-hand inspector for the primary cloud.
pub fn show(ui: &mut Ui, project: &mut Project) {
    let Some(id) = project.primary_cloud() else {
        ui.label(RichText::new("Select a cloud to inspect it.").weak());
        return;
    };
    let Some(cloud) = project.tree.cloud(id).cloned() else {
        ui.label(RichText::new("Cloud no longer available.").weak());
        return;
    };
    let spec = project.color_spec(id).unwrap_or(RenderColorSpec::Rgb);

    ui.heading(RichText::new(&cloud.meta.name).size(16.0));
    ui.separator();

    egui::Grid::new(("props", id))
        .num_columns(2)
        .spacing([12.0, 4.0])
        .show(ui, |ui| {
            row(ui, "Points", &crate::ui::db_tree::human_points(cloud.len()));
            row(
                ui,
                "Source",
                &cloud
                    .meta
                    .source_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "in memory".to_string()),
            );
            row(ui, "Bounds min", &fmt3(cloud.bounds.min));
            row(ui, "Bounds max", &fmt3(cloud.bounds.max));
            row(ui, "Size", &fmt3(cloud.bounds.size()));
            row(ui, "Selected", &cloud.selected_count().to_string());
            row(ui, "Memory", &mb(cloud.memory_bytes()));
            row(ui, "Revision", &cloud.revision.to_string());
            if cloud.out_of_core {
                row(ui, "Streaming", "coarse levels resident");
            }
        });

    ui.separator();
    ui.label(RichText::new("Colour").strong());
    colour_editor(ui, project, id, &spec);

    ui.separator();
    ui.label(RichText::new("Cross-section").strong());
    clip_editor(ui, project, &cloud);

    ui.separator();
    ui.label(RichText::new("Attributes").strong());
    let attributes = crate::cloud::available_attributes(&cloud);
    for attr in attributes {
        let stats = crate::cloud::stats_for(&cloud, &attr);
        let bar = stat_line(&stats);
        let response = ui.selectable_label(
            matches!(&spec, RenderColorSpec::Scalar { attribute, .. } if *attribute == attr),
            format!("{}  —  {bar}", attr.label()),
        );
        if response.clicked() {
            let new_spec = RenderColorSpec::Scalar {
                attribute: attr.clone(),
                map: match &spec {
                    RenderColorSpec::Scalar { map, .. } => *map,
                    _ => ColorMap::Viridis,
                },
                min: stats.p2,
                max: stats.p98,
                clamp: true,
            };
            if let Some(slot) = project.tree.spec_mut(id) {
                *slot = new_spec;
            }
        }
    }

    ui.separator();
    ui.label(RichText::new("Scalar fields").strong());
    if cloud.scalar_fields.is_empty() {
        ui.label(RichText::new("none computed").weak().small());
    }
    for (index, field) in cloud.scalar_fields.iter().enumerate() {
        ui.label(
            RichText::new(format!(
                "{index}: {}  [{:.4} .. {:.4}]",
                field.name, field.min, field.max
            ))
            .small(),
        );
    }

    ui.separator();
    ui.label(RichText::new("Classes").strong());
    let table = &cloud.class_table;
    for code in 0..=255u8 {
        let count = cloud
            .data
            .classification
            .as_ref()
            .map(|c| c.iter().filter(|v| **v == code).count())
            .unwrap_or(0);
        if count == 0 {
            continue;
        }
        let label = table
            .get(code)
            .map(|c| c.name.clone())
            .unwrap_or_else(|| format!("Class {code}"));
        let color = table.color(code);
        ui.horizontal(|ui| {
            let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
            ui.painter().rect_filled(
                rect,
                2.0,
                egui::Color32::from_rgb(color[0], color[1], color[2]),
            );
            ui.label(RichText::new(format!("{label} · {code}")).small());
            ui.label(RichText::new(format!("{count}")).small().weak());
        });
    }
}

/// Six-plane clipping box: one min/max pair per axis, each with its own
/// on/off switch so a single plane can peel a scan open.
fn clip_editor(ui: &mut Ui, project: &mut Project, cloud: &crate::cloud::Cloud) {
    let bounds = cloud.bounds;
    ui.horizontal(|ui| {
        ui.checkbox(&mut project.view.clip.enabled, "Enable");
        if ui.button("Fit to cloud").clicked() {
            project.view.clip.fit(&bounds);
            project.set_dirty(true);
        }
        if ui.button("Reset faces").clicked() {
            project.view.clip.clear();
            project.set_dirty(true);
        }
    });
    if !project.view.clip.enabled {
        return;
    }
    let size = bounds.size();
    let pan = [0, 1, 2].map(|i| (size[i] * 0.05).max(1e-3));
    let clip = &mut project.view.clip;
    for (axis, name) in ["X", "Y", "Z"].iter().enumerate() {
        let lo = bounds.min[axis] - pan[axis];
        let hi = bounds.max[axis] + pan[axis];
        ui.horizontal(|ui| {
            ui.checkbox(
                &mut clip.use_min[axis],
                RichText::new(format!("{name} min")).small(),
            );
            ui.add(egui::Slider::new(&mut clip.min[axis], lo..=hi).show_value(true));
        });
        ui.horizontal(|ui| {
            ui.checkbox(
                &mut clip.use_max[axis],
                RichText::new(format!("{name} max")).small(),
            );
            ui.add(egui::Slider::new(&mut clip.max[axis], lo..=hi).show_value(true));
        });
        if clip.max[axis] < clip.min[axis] {
            std::mem::swap(&mut clip.min[axis], &mut clip.max[axis]);
        }
    }
}

fn colour_editor(ui: &mut Ui, project: &mut Project, id: u64, spec: &RenderColorSpec) {
    let mut next = spec.clone();
    let mut changed = false;
    match spec {
        RenderColorSpec::Scalar {
            attribute,
            map,
            min,
            max,
            clamp,
        } => {
            ui.horizontal(|ui| {
                ui.label(RichText::new(attribute.label()).small());
                egui::ComboBox::from_id_salt(("ramp", id))
                    .width(96.0)
                    .selected_text(map.name())
                    .show_ui(ui, |ui| {
                        for candidate in ColorMap::ALL {
                            if ui
                                .selectable_label(*map == candidate, candidate.name())
                                .clicked()
                            {
                                next = RenderColorSpec::Scalar {
                                    attribute: attribute.clone(),
                                    map: candidate,
                                    min: *min,
                                    max: *max,
                                    clamp: *clamp,
                                };
                                changed = true;
                            }
                        }
                    });
            });
            let stats: Option<crate::cloud::ScalarStats> = project.scalar_stats(id, attribute);
            let (lo, hi) = stats.as_ref().map(|s| (s.min, s.max)).unwrap_or((0.0, 1.0));
            let mut a = *min;
            let mut b = *max;
            ui.horizontal(|ui| {
                ui.label(RichText::new("min").small());
                if ui
                    .add(
                        egui::DragValue::new(&mut a).speed((hi - lo).abs().max(1e-3) as f64 * 0.01),
                    )
                    .changed()
                {
                    next = RenderColorSpec::Scalar {
                        attribute: attribute.clone(),
                        map: *map,
                        min: a,
                        max: *max,
                        clamp: *clamp,
                    };
                    changed = true;
                }
                ui.label(RichText::new("max").small());
                if ui
                    .add(
                        egui::DragValue::new(&mut b).speed((hi - lo).abs().max(1e-3) as f64 * 0.01),
                    )
                    .changed()
                {
                    next = RenderColorSpec::Scalar {
                        attribute: attribute.clone(),
                        map: *map,
                        min: *min,
                        max: b,
                        clamp: *clamp,
                    };
                    changed = true;
                }
            });
            if let Some(stats) = stats.as_ref() {
                histogram(ui, stats, a, b, *map);
            }
        }
        RenderColorSpec::Uniform(rgb) => {
            let mut c = *rgb;
            if ui.color_edit_button_srgb(&mut c).changed() {
                next = RenderColorSpec::Uniform(c);
                changed = true;
            }
        }
        RenderColorSpec::Classification { hide_invisible } => {
            let mut hide = *hide_invisible;
            if ui.checkbox(&mut hide, "Hide invisible classes").changed() {
                next = RenderColorSpec::Classification {
                    hide_invisible: hide,
                };
                changed = true;
            }
        }
        RenderColorSpec::Rgb => {
            ui.label(
                RichText::new("Rendering the cloud's own RGB.")
                    .small()
                    .weak(),
            );
        }
    }
    if changed && let Some(slot) = project.tree.spec_mut(id) {
        *slot = next;
    }
}

fn histogram(ui: &mut Ui, stats: &crate::cloud::ScalarStats, min: f32, max: f32, map: ColorMap) {
    let (rect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width().min(240.0), 46.0),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 2.0, egui::Color32::from_rgb(22, 24, 28));
    let peak = stats.bins.iter().copied().max().unwrap_or(1).max(1) as f32;
    let span = (stats.max - stats.min).max(1e-9);
    let n = stats.bins.len();
    for (i, count) in stats.bins.iter().enumerate() {
        let t = i as f32 / (n - 1).max(1) as f32;
        let v = stats.min + t * span;
        if v < min || v > max {
            continue;
        }
        let c = map.sample(t);
        let h = (*count as f32 / peak) * rect.height();
        let x = rect.left() + t * rect.width();
        painter.rect_filled(
            egui::Rect::from_min_max(
                egui::pos2(x, rect.bottom() - h),
                egui::pos2(x + rect.width() / n as f32 + 0.5, rect.bottom()),
            ),
            0.0,
            egui::Color32::from_rgb(c[0], c[1], c[2]),
        );
    }
}

fn row(ui: &mut Ui, label: &str, value: &str) {
    ui.label(RichText::new(label).weak().small());
    ui.label(RichText::new(value).monospace().small());
    ui.end_row();
}

fn stat_line(stats: &crate::cloud::ScalarStats) -> String {
    format!(
        "{:.3} .. {:.3}  (p50 {:.3})",
        stats.min, stats.max, stats.p50
    )
}

fn fmt3(v: [f64; 3]) -> String {
    format!("{:.3}, {:.3}, {:.3}", v[0], v[1], v[2])
}

fn mb(bytes: usize) -> String {
    format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
}

/// Attribute list helper used by the toolbar menus.
pub fn attribute_label(attr: &ScalarAttribute) -> String {
    attr.label()
}
