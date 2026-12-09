//! Scene hierarchy panel: folders, clouds, per-cloud visibility, colour source
//! and the multi-cloud selection.

use egui::{Color32, RichText, Sense, Ui};

use crate::cloud::{ColoringData, DbItem, RenderColorSpec, ScalarAttribute};
use crate::project::{LogLevel, Project};

/// Renders the tree; returns the cloud the user clicked this frame.
pub fn show(ui: &mut Ui, project: &mut Project) -> Option<u64> {
    let mut clicked = None;
    egui::ScrollArea::both()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if project.tree.roots.is_empty() {
                ui.label(RichText::new("No cloud loaded.").weak());
                ui.label(
                    RichText::new("Use File > Import or drop a file here.")
                        .weak()
                        .small(),
                );
                return;
            }
            // Items are cloned so the row rendering can borrow the project
            // mutably (toggling visibility, deleting, recolouring).
            let roots = project.tree.roots.clone();
            for (index, item) in roots.iter().enumerate() {
                item_row(ui, project, item, index, &mut clicked);
            }
        });
    clicked
}

fn item_row(
    ui: &mut Ui,
    project: &mut Project,
    item: &DbItem,
    path: usize,
    clicked: &mut Option<u64>,
) {
    match item {
        DbItem::Folder { name, children } => {
            let key = format!("folder/{path}/{name}");
            let open = *project.tree.expanded.get(&key).unwrap_or(&true);
            let head = egui::CollapsingHeader::new(RichText::new(format!("📁 {name}")).strong())
                .id_salt(&key)
                .default_open(true)
                .open(Some(open))
                .show(ui, |ui| {
                    // Children are borrowed from the cloned parent.
                    for (index, child) in children.iter().enumerate() {
                        item_row(ui, project, child, path * 31 + index + 1, clicked);
                    }
                });
            project.tree.expanded.insert(key, head.openness > 0.5);
        }
        DbItem::Cloud { cloud, color_spec } => cloud_row(
            ui,
            project,
            cloud.id,
            &cloud.meta.name,
            cloud.len(),
            color_spec,
            clicked,
        ),
    }
}

fn cloud_row(
    ui: &mut Ui,
    project: &mut Project,
    id: u64,
    name: &str,
    points: usize,
    spec: &RenderColorSpec,
    clicked: &mut Option<u64>,
) {
    let selected = project.tree.is_selected(id);
    ui.horizontal(|ui| {
        // Visibility eye.
        let mut visible = project.tree.is_visible(id);
        let eye = if visible { "👁" } else { "–" };
        if ui.add(egui::Button::new(eye).frame(false)).clicked() {
            visible = !visible;
            project.tree.set_visible(id, visible);
        }

        // Swatch showing the colour source.
        let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), Sense::hover());
        ui.painter()
            .rect_filled(rect, 2.0, swatch_color(project, id, spec));

        let label = format!("{name}  ·  {}", human_points(points));
        let response = ui.selectable_label(
            selected,
            RichText::new(label).color(if visible {
                Color32::from_gray(220)
            } else {
                Color32::from_gray(130)
            }),
        );
        if response.clicked() {
            let additive = ui.input(|i| i.modifiers.command || i.modifiers.shift);
            if additive {
                project.tree.toggle_selection(id);
            } else {
                project.tree.select_only(id);
            }
            *clicked = Some(id);
        }
        response.context_menu(|ui| {
            if ui.button("Frame (F)").clicked() {
                project.tree.select_only(id);
                project.zoom_to_selection();
                ui.close();
            }
            if ui.button("Delete").clicked() {
                crate::ui::actions::delete_cloud(project, id);
                ui.close();
            }
        });

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            colour_menu(ui, project, id, spec);
        });
    });
}

/// Combo that switches the colour source of a cloud.
pub fn colour_menu(ui: &mut Ui, project: &mut Project, id: u64, spec: &RenderColorSpec) {
    let label = spec_label(spec);
    egui::ComboBox::from_id_salt(("color", id))
        .selected_text(RichText::new(label).small())
        .width(110.0)
        .show_ui(ui, |ui| {
            let attributes = project
                .scene(id)
                .map(|s| crate::cloud::available_attributes(&s.cloud))
                .unwrap_or_default();
            let mut chosen: Option<RenderColorSpec> = None;
            if ui
                .selectable_label(matches!(spec, RenderColorSpec::Rgb), "RGB")
                .clicked()
            {
                chosen = Some(RenderColorSpec::Rgb);
            }
            if ui
                .selectable_label(matches!(spec, RenderColorSpec::Uniform(_)), "Uniform")
                .clicked()
            {
                chosen = Some(RenderColorSpec::Uniform([200, 200, 200]));
            }
            if ui
                .selectable_label(
                    matches!(spec, RenderColorSpec::Classification { .. }),
                    "Classification",
                )
                .clicked()
            {
                chosen = Some(RenderColorSpec::Classification {
                    hide_invisible: true,
                });
            }
            for attr in attributes {
                let active =
                    matches!(spec, RenderColorSpec::Scalar { attribute, .. } if *attribute == attr);
                if ui
                    .selectable_label(active, format!("By {}", attr.label()))
                    .clicked()
                {
                    let (min, max) = scalar_range(project, id, &attr);
                    chosen = Some(RenderColorSpec::Scalar {
                        attribute: attr,
                        map: crate::cloud::ColorMap::Viridis,
                        min,
                        max,
                        clamp: true,
                    });
                }
            }
            if let Some(spec) = chosen {
                let label = spec_label(&spec);
                if let Some(slot) = project.tree.spec_mut(id) {
                    *slot = spec;
                }
                project.log(LogLevel::Info, format!("Cloud #{id}: colour by {label}"));
            }
        });
}

fn scalar_range(project: &Project, id: u64, attr: &ScalarAttribute) -> (f32, f32) {
    let stats = project.scalar_stats(id, attr);
    match stats {
        Some(s) => (s.p2, s.p98),
        None => (0.0, 1.0),
    }
}

/// Short human readable name of a colour source.
pub fn spec_label(spec: &RenderColorSpec) -> String {
    match spec {
        RenderColorSpec::Rgb => "RGB".to_string(),
        RenderColorSpec::Uniform(_) => "Uniform".to_string(),
        RenderColorSpec::Scalar { attribute, map, .. } => {
            format!("{} / {}", attribute.label(), map.name())
        }
        RenderColorSpec::Classification { .. } => "Classification".to_string(),
    }
}

fn swatch_color(_project: &Project, id: u64, spec: &RenderColorSpec) -> Color32 {
    match spec {
        RenderColorSpec::Rgb => Color32::from_rgb(150, 200, 255),
        RenderColorSpec::Uniform(c) => Color32::from_rgb(c[0], c[1], c[2]),
        RenderColorSpec::Scalar { map, .. } => {
            let _ = id;
            let c = map.sample(0.6);
            Color32::from_rgb(c[0], c[1], c[2])
        }
        RenderColorSpec::Classification { .. } => Color32::from_rgb(220, 170, 90),
    }
}

/// Compact point count, e.g. `12.4 M`.
pub fn human_points(n: usize) -> String {
    let f = n as f64;
    if f >= 1e9 {
        format!("{:.2} G pts", f / 1e9)
    } else if f >= 1e6 {
        format!("{:.2} M pts", f / 1e6)
    } else if f >= 1e3 {
        format!("{:.1} k pts", f / 1e3)
    } else {
        format!("{n} pts")
    }
}

/// Placeholder so the module compiles before the renderer feeds real colours.
pub fn _unused(_: &ColoringData) {}
