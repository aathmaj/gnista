//! Properties and scalar-field inspector.

use egui::{RichText, Ui};

use crate::cloud::{ColorMap, RenderColorSpec, ScalarAttribute};
use crate::ops::slice::SliceMode;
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

    ui.heading(RichText::new(&cloud.meta.name).size(16.0).strong());
    ui.add_space(4.0);

    crate::ui::theme::card(ui, |ui| {
        crate::ui::theme::section_title(ui, "Summary");
        ui.add_space(2.0);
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
    });

    ui.add_space(4.0);
    crate::ui::theme::card(ui, |ui| {
        crate::ui::theme::section_title(ui, "Colour & Display");
        ui.add_space(2.0);
        colour_editor(ui, project, id, &spec);
        ui.add_space(4.0);
        let mut opacity = cloud.meta.opacity;
        if ui
            .add(egui::Slider::new(&mut opacity, 0.0..=1.0).text("Opacity"))
            .on_hover_text("Below 1.0 the cloud is blended over the scene")
            .changed()
        {
            project.set_opacity(id, opacity);
        }
    });

    ui.add_space(4.0);
    crate::ui::theme::card(ui, |ui| {
        crate::ui::theme::section_title(ui, "Cross-section");
        ui.add_space(2.0);
        clip_editor(ui, project, &cloud);
    });

    ui.add_space(4.0);
    crate::ui::theme::card(ui, |ui| {
        crate::ui::theme::section_title(ui, "Attributes");
        ui.add_space(2.0);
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
    });

    ui.add_space(4.0);
    crate::ui::theme::card(ui, |ui| {
        crate::ui::theme::section_title(ui, "Scalar fields");
        ui.add_space(2.0);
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
    });

    ui.add_space(4.0);
    crate::ui::theme::card(ui, |ui| {
        ui.horizontal(|ui| {
            crate::ui::theme::section_title(ui, "Classes");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Hide all").clicked() {
                    if let Some(c) = project.tree.cloud_mut(id) {
                        for entry in &mut c.class_table.classes {
                            entry.visible = false;
                        }
                    }
                    if let Some(slot) = project.tree.spec_mut(id) {
                        *slot = RenderColorSpec::Classification {
                            hide_invisible: true,
                        };
                    }
                    project.touch_cloud(id);
                }
                if ui.small_button("Show all").clicked() {
                    if let Some(c) = project.tree.cloud_mut(id) {
                        for entry in &mut c.class_table.classes {
                            entry.visible = true;
                        }
                    }
                    project.touch_cloud(id);
                }
            });
        });
        ui.add_space(2.0);
        let mut toggled: Option<(u8, bool)> = None;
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
            let mut vis = table.is_visible(code);
            ui.horizontal(|ui| {
                if ui.checkbox(&mut vis, "").changed() {
                    toggled = Some((code, vis));
                }
                let (rect, _) =
                    ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter().rect_filled(
                    rect,
                    2.0,
                    egui::Color32::from_rgb(color[0], color[1], color[2]),
                );
                ui.label(RichText::new(format!("{label} · {code}")).small());
                ui.label(RichText::new(format!("{count}")).small().weak());
            });
        }
        if let Some((code, vis)) = toggled {
            if let Some(c) = project.tree.cloud_mut(id) {
                c.class_table.ensure(code);
                if let Some(entry) = c.class_table.classes.iter_mut().find(|e| e.code == code) {
                    entry.visible = vis;
                }
            }
            if !matches!(
                project.color_spec(id),
                Some(RenderColorSpec::Classification {
                    hide_invisible: true
                })
            ) && let Some(slot) = project.tree.spec_mut(id)
            {
                *slot = RenderColorSpec::Classification {
                    hide_invisible: true,
                };
            }
            project.touch_cloud(id);
        }
    });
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
    ui.separator();
    ui.label(RichText::new("Extract slice").strong());
    if ui
        .button("Extract clipped slab")
        .on_hover_text("Copy the points inside the clip box into a new cloud")
        .clicked()
    {
        project.slice_request = Some((cloud.id, SliceMode::Clip));
    }
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("slice-axis")
            .selected_text(project.slice.axis.name())
            .show_ui(ui, |ui| {
                for axis in crate::ops::slice::SliceAxis::ALL {
                    ui.selectable_value(&mut project.slice.axis, axis, axis.name());
                }
            });
        let step = (size[project.slice.axis.index()] * 0.1).max(1e-3);
        ui.add(
            egui::DragValue::new(&mut project.slice.step)
                .speed(step * 0.01)
                .range(1e-6..=size[project.slice.axis.index()].max(1e-6))
                .prefix("step "),
        );
        ui.add(
            egui::DragValue::new(&mut project.slice.thickness)
                .speed(step * 0.01)
                .range(1e-6..=size[project.slice.axis.index()].max(1e-6))
                .prefix("thick "),
        );
    });
    if ui
        .button(format!("Slice all along {}", project.slice.axis.name()))
        .on_hover_text("Sweep the whole cloud and add one cloud per slab")
        .clicked()
    {
        project.slice_request = Some((cloud.id, SliceMode::Sweep));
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
            // Live colour-ramp gradient preview bar.
            let (bar_rect, _) =
                ui.allocate_exact_size(egui::vec2(ui.available_width(), 8.0), egui::Sense::hover());
            let steps = 32;
            let sw = bar_rect.width() / steps as f32;
            for i in 0..steps {
                let c = map.sample(i as f32 / (steps - 1) as f32);
                let seg = egui::Rect::from_min_size(
                    egui::Pos2::new(bar_rect.left() + i as f32 * sw, bar_rect.top()),
                    egui::vec2(sw + 0.5, bar_rect.height()),
                );
                ui.painter()
                    .rect_filled(seg, 0.0, egui::Color32::from_rgb(c[0], c[1], c[2]));
            }
            if *map == ColorMap::Custom {
                let mut stops = crate::cloud::custom_stops();
                let mut ramp_changed = false;
                ui.horizontal_wrapped(|ui| {
                    for (idx, stop) in stops.iter_mut().enumerate() {
                        if ui
                            .color_edit_button_srgb(stop)
                            .on_hover_text(format!("Custom stop #{}", idx + 1))
                            .changed()
                        {
                            ramp_changed = true;
                        }
                    }
                    if stops.len() < 8
                        && ui
                            .small_button("+")
                            .on_hover_text("Add colour stop")
                            .clicked()
                    {
                        stops.push(*stops.last().unwrap_or(&[255, 255, 255]));
                        ramp_changed = true;
                    }
                    if stops.len() > 2
                        && ui
                            .small_button("-")
                            .on_hover_text("Remove last stop")
                            .clicked()
                    {
                        stops.pop();
                        ramp_changed = true;
                    }
                    if ui
                        .small_button("Reset")
                        .on_hover_text("Reset custom ramp to default")
                        .clicked()
                    {
                        crate::cloud::reset_custom_stops();
                        project.touch_cloud(id);
                    }
                });
                if ramp_changed {
                    crate::cloud::set_custom_stops(stops);
                    project.touch_cloud(id);
                }
            }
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
            if let Some(stats) = stats.as_ref()
                && let Some((a, b)) = histogram(ui, stats, a, b, *map)
            {
                next = RenderColorSpec::Scalar {
                    attribute: attribute.clone(),
                    map: *map,
                    min: a,
                    max: b,
                    clamp: *clamp,
                };
                changed = true;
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

/// Coloured histogram with two draggable range handles.
///
/// Returns the new `(min, max)` while either handle is dragged, so the caller
/// can push it into the colour spec.
fn histogram(
    ui: &mut Ui,
    stats: &crate::cloud::ScalarStats,
    min: f32,
    max: f32,
    map: ColorMap,
) -> Option<(f32, f32)> {
    let (rect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width().min(240.0), 58.0),
        egui::Sense::hover(),
    );
    let plot = egui::Rect::from_min_max(
        rect.left_top(),
        egui::pos2(rect.right(), rect.bottom() - 12.0),
    );
    let span = (stats.max - stats.min).max(1e-9);
    let t_of = |v: f32| ((v - stats.min) / span).clamp(0.0, 1.0);
    let x_of = |v: f32| plot.left() + t_of(v) * plot.width();
    let value_of = |x: f32| stats.min + ((x - plot.left()) / plot.width()).clamp(0.0, 1.0) * span;
    let painter = ui.painter_at(rect);
    painter.rect_filled(plot, 2.0, egui::Color32::from_rgb(22, 24, 28));
    let peak = stats.bins.iter().copied().max().unwrap_or(1).max(1) as f32;
    let n = stats.bins.len();
    for (i, count) in stats.bins.iter().enumerate() {
        let t = i as f32 / (n - 1).max(1) as f32;
        painter.rect_filled(
            egui::Rect::from_min_max(
                egui::pos2(
                    plot.left() + t * plot.width(),
                    plot.bottom() - (*count as f32 / peak) * plot.height(),
                ),
                egui::pos2(
                    plot.left() + (i as f32 + 1.0) / n as f32 * plot.width() + 0.5,
                    plot.bottom(),
                ),
            ),
            0.0,
            {
                let c = map.sample(t);
                egui::Color32::from_rgb(c[0], c[1], c[2])
            },
        );
    }
    // Shade the values that the ramp currently ignores.
    let shade = egui::Color32::from_black_alpha(140);
    let (x_min, x_max) = (x_of(min), x_of(max));
    painter.rect_filled(
        egui::Rect::from_min_max(plot.left_top(), egui::pos2(x_min, plot.bottom())),
        0.0,
        shade,
    );
    painter.rect_filled(
        egui::Rect::from_min_max(egui::pos2(x_max, plot.top()), plot.right_bottom()),
        0.0,
        shade,
    );
    let stroke = egui::Stroke::new(2.0, crate::ui::theme::ACCENT);
    for x in [x_min, x_max] {
        painter.line_segment(
            [egui::pos2(x, plot.top()), egui::pos2(x, plot.bottom())],
            stroke,
        );
        painter.circle_filled(
            egui::pos2(x, plot.top() + 4.0),
            3.0,
            crate::ui::theme::ACCENT,
        );
    }
    painter.text(
        plot.left_bottom() + egui::vec2(1.0, 3.0),
        egui::Align2::LEFT_TOP,
        format!("{:.3}", stats.min),
        egui::FontId::monospace(9.0),
        crate::ui::theme::MUTED,
    );
    painter.text(
        plot.right_bottom() + egui::vec2(-1.0, 3.0),
        egui::Align2::RIGHT_TOP,
        format!("{:.3}", stats.max),
        egui::FontId::monospace(9.0),
        crate::ui::theme::MUTED,
    );

    let handle = |ui: &mut Ui, x: f32, id: &'static str| {
        let hit = egui::Rect::from_center_size(
            egui::pos2(x, plot.center().y),
            egui::vec2(12.0, plot.height()),
        );
        ui.interact(hit, ui.scope_id().with(id), egui::Sense::drag())
    };
    let min_response = handle(ui, x_min, "hist-min");
    let max_response = handle(ui, x_max, "hist-max");
    let epsilon = span * 0.001;
    if let Some(pos) = min_response.interact_pointer_pos()
        && min_response.dragged()
    {
        let value = value_of(pos.x).min(max - epsilon).max(stats.min);
        return Some((value, max));
    }
    if let Some(pos) = max_response.interact_pointer_pos()
        && max_response.dragged()
    {
        let value = value_of(pos.x).max(min + epsilon).min(stats.max);
        return Some((min, value));
    }
    None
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
