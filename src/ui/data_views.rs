//! Data views drawn inside their own dock tab: the cross-section profile and
//! the histogram of the colourised scalar field.
//!
//! Both are small workload-agnostic 2D plots painted with the egui painter, so
//! they need no GPU resources and stay responsive while background jobs run.

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, Ui};

use crate::project::Project;
use crate::ui::theme;

/// Draws a framed plot area and returns (inner rect, local mapping helper).
fn plot_frame(ui: &mut Ui, rect: Rect, title: &str) -> Rect {
    let painter = ui.painter_at(rect);
    let frame = Rect::from_min_max(rect.min, rect.max);
    painter.rect_filled(frame, 0.0, theme::PANEL_BG);
    painter.text(
        frame.left_top() + egui::vec2(10.0, 8.0),
        Align2::LEFT_TOP,
        title,
        FontId::proportional(13.0),
        theme::TEXT,
    );
    let inner = frame.shrink2(egui::vec2(16.0, 34.0));
    painter.rect_stroke(
        inner,
        0.0,
        Stroke::new(1.0, theme::GRID),
        egui::StrokeKind::Inside,
    );
    inner
}

fn map_point(inner: Rect, u: f64, v: f64) -> Pos2 {
    Pos2::new(
        inner.left() + (u.clamp(0.0, 1.0) as f32) * inner.width(),
        inner.bottom() - (v.clamp(0.0, 1.0) as f32) * inner.height(),
    )
}

/// Cross-section profile of the visibly clipped slab.
///
/// Every visible point inside the clip volume is projected on the vertical
/// plane spanned by the camera's right vector: the plot shows height above
/// (or below) the selection as a function of the horizontal position, which is
/// the classic way to read a dam break, a terrain cut or a facade.
pub fn profile(ui: &mut Ui, project: &mut Project, rect: Rect) {
    let _ = ui.allocate_rect(rect, Sense::hover());
    let inner = plot_frame(ui, rect, "Profile  ·  height vs. horizontal position");
    let visible: Vec<u64> = project
        .tree
        .ids()
        .into_iter()
        .filter(|id| project.tree.is_visible(*id))
        .collect();
    if visible.is_empty() {
        hint(ui, inner, "Load a cloud to see its profile");
        return;
    }
    let centre = project.camera.pivot;
    let right = project.camera.right();
    let up = project.camera.up();
    // Gather (u, v) in the plane through the camera pivot.
    let mut samples: Vec<(f64, f64)> = Vec::new();
    for id in &visible {
        let Some(scene) = project.scene(*id) else {
            continue;
        };
        let data = &scene.cloud.data;
        let stride = (data.len() / 60_000).max(1);
        for i in (0..data.len()).step_by(stride) {
            let p = [data.x[i], data.y[i], data.z[i]];
            if !crate::render::point_clip(&project.view, &p) {
                continue;
            }
            let d = [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]];
            let u = d[0] * right[0] + d[1] * right[1] + d[2] * right[2];
            let v = d[0] * up[0] + d[1] * up[1] + d[2] * up[2];
            samples.push((u, v));
        }
    }
    if samples.len() < 2 {
        hint(ui, inner, "Clip box excludes every point");
        return;
    }
    let u_min = samples.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
    let u_max = samples
        .iter()
        .map(|s| s.0)
        .fold(f64::NEG_INFINITY, f64::max);
    let v_min = samples.iter().map(|s| s.1).fold(f64::INFINITY, f64::min);
    let v_max = samples
        .iter()
        .map(|s| s.1)
        .fold(f64::NEG_INFINITY, f64::max);
    let (su, sv) = ((u_max - u_min).max(1e-9), (v_max - v_min).max(1e-9));
    let to_uv = |u: f64, v: f64| ((u - u_min) / su, (v - v_min) / sv);
    let painter = ui.painter_at(inner);
    // Grid.
    for step in 1..5 {
        let t = step as f64 / 5.0;
        let x = inner.left() + t as f32 * inner.width();
        let y = inner.bottom() - t as f32 * inner.height();
        painter.line_segment(
            [Pos2::new(x, inner.top()), Pos2::new(x, inner.bottom())],
            Stroke::new(1.0, theme::GRID),
        );
        painter.line_segment(
            [Pos2::new(inner.left(), y), Pos2::new(inner.right(), y)],
            Stroke::new(1.0, theme::GRID),
        );
    }
    // Points, coloured by the active colourisation when it is scalar.

    for id in &visible {
        let Some(scene) = project.scene(*id) else {
            continue;
        };
        let spec = project.color_spec(*id).unwrap_or_default();
        let coloring: crate::cloud::ColoringData = crate::cloud::evaluate(&scene.cloud, &spec);
        let colors: Vec<[u8; 4]> =
            crate::ui::viewport::colors_for(&scene.cloud, &coloring, &spec, scene.cloud.data.len());
        let data = &scene.cloud.data;
        let stride = (data.len() / 60_000).max(1);
        for i in (0..data.len()).step_by(stride) {
            let p = [data.x[i], data.y[i], data.z[i]];
            if !crate::render::point_clip(&project.view, &p) {
                continue;
            }
            let d = [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]];
            let u = d[0] * right[0] + d[1] * right[1] + d[2] * right[2];
            let v = d[0] * up[0] + d[1] * up[1] + d[2] * up[2];
            let (lu, lv) = to_uv(u, v);
            let color = colors.get(i).copied().unwrap_or([150, 150, 150, 255]);
            let color = Color32::from_rgb(color[0], color[1], color[2]);
            painter.rect_filled(
                Rect::from_center_size(map_point(inner, lu, lv), egui::vec2(2.0, 2.0)),
                1.0,
                color.gamma_multiply(0.75),
            );
        }
    }
    // Axes labels.
    let font = FontId::monospace(10.0);
    painter.text(
        inner.left_bottom() + egui::vec2(2.0, 2.0),
        Align2::LEFT_TOP,
        format!("{u_min:.2} … {u_max:.2}",),
        font.clone(),
        theme::MUTED,
    );
    painter.text(
        inner.left_top() + egui::vec2(2.0, -14.0),
        Align2::LEFT_BOTTOM,
        format!("{v_max:.2}"),
        font.clone(),
        theme::MUTED,
    );
    painter.text(
        inner.left_bottom() + egui::vec2(2.0, -14.0),
        Align2::LEFT_BOTTOM,
        format!("{v_min:.2}"),
        font,
        theme::MUTED,
    );
    let btn_area = Rect::from_min_size(
        Pos2::new(rect.right() - 165.0, rect.top() + 5.0),
        egui::vec2(158.0, 22.0),
    );
    ui.scope_builder(egui::UiBuilder::new().max_rect(btn_area), |ui| {
        ui.horizontal(|ui| {
            if ui.small_button("Export CSV").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("CSV", &["csv"])
                    .set_file_name("profile.csv")
                    .save_file()
            {
                match crate::ops::raster::export_profile_csv(&samples, &path) {
                    Ok(()) => {
                        project.log_success(format!("Exported profile to {}", path.display()))
                    }
                    Err(e) => project.report("Profile CSV export failed", &e),
                }
            }
            if ui.small_button("Export DXF").clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("DXF", &["dxf"])
                    .set_file_name("profile.dxf")
                    .save_file()
            {
                match crate::ops::raster::export_profile_dxf(&samples, &path) {
                    Ok(()) => {
                        project.log_success(format!("Exported profile to {}", path.display()))
                    }
                    Err(e) => project.report("Profile DXF export failed", &e),
                }
            }
        });
    });
}

/// Histogram of the colourised scalar field, in the same units as the ramp.
pub fn histogram(ui: &mut Ui, project: &mut Project, rect: Rect) {
    let _ = ui.allocate_rect(rect, Sense::hover());
    let inner = plot_frame(ui, rect, "Histogram of the scalar field");
    let Some(id) = project.primary_cloud() else {
        hint(ui, inner, "Load a cloud to see its histogram");
        return;
    };
    let Some(scene) = project.scene(id) else {
        return;
    };
    let point_count = scene.cloud.data.len();
    let spec = project.color_spec(id).unwrap_or_default();
    let attribute = match &spec {
        crate::cloud::RenderColorSpec::Scalar { attribute, .. } => attribute.clone(),
        _ => {
            hint(ui, inner, "Pick a scalar field to colour by");
            return;
        }
    };
    let Some(stats) = crate::cloud::scalar_values(&scene.cloud, &attribute) else {
        hint(ui, inner, "No values for this field");
        return;
    };
    let (values, _, _) = stats;
    let stats = crate::cloud::histogram(&values);
    let (min, max) = (stats.min, stats.max);
    let counts = &stats.bins;
    let peak = counts.iter().copied().max().unwrap_or(1).max(1) as f64;
    let painter = ui.painter_at(inner);
    let swatch = |map: crate::cloud::ColorMap, t: f32| {
        let [r, g, b] = map.sample(t);
        Color32::from_rgb(r, g, b)
    };
    let map = match &spec {
        crate::cloud::RenderColorSpec::Scalar { map, .. } => *map,
        _ => crate::cloud::ColorMap::ALL[0],
    };
    let n = counts.len() as f32;
    for (i, count) in counts.iter().enumerate() {
        let t0 = i as f32 / n;
        let t1 = (i as f32 + 0.8) / n;
        let x0 = inner.left() + t0 * inner.width();
        let x1 = inner.left() + t1 * inner.width();
        let h = (*count as f64 / peak) as f32 * inner.height();
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(x0, inner.bottom() - h),
                Pos2::new(x1, inner.bottom()),
            ),
            0.0,
            swatch(map, t0 + 0.5 / n),
        );
    }
    let font = FontId::monospace(10.0);
    painter.text(
        inner.left_bottom() + egui::vec2(2.0, 2.0),
        Align2::LEFT_TOP,
        format!("{min:.3}"),
        font.clone(),
        theme::MUTED,
    );
    painter.text(
        inner.right_bottom() + egui::vec2(-2.0, 2.0),
        Align2::RIGHT_TOP,
        format!("{max:.3}"),
        font.clone(),
        theme::MUTED,
    );
    painter.text(
        inner.right_top() + egui::vec2(-2.0, -14.0),
        Align2::RIGHT_BOTTOM,
        format!("{attribute:?}  ·  {point_count} points"),
        font,
        theme::MUTED,
    );

    // The spec's range is the filter: dragging a handle re-colours the cloud
    // and hides the values outside the ramp.
    let (cur_min, cur_max) = match &spec {
        crate::cloud::RenderColorSpec::Scalar { min, max, .. } => (*min, *max),
        _ => (stats.min, stats.max),
    };
    let span = (stats.max - stats.min).max(1e-9);
    let t_of = |v: f32| ((v - stats.min) / span).clamp(0.0, 1.0);
    let x_of = |v: f32| inner.left() + t_of(v) * inner.width();
    let value_of = |x: f32| stats.min + ((x - inner.left()) / inner.width()).clamp(0.0, 1.0) * span;
    let (x_min, x_max) = (x_of(cur_min), x_of(cur_max));
    let shade = Color32::from_black_alpha(140);
    painter.rect_filled(
        Rect::from_min_max(inner.left_top(), Pos2::new(x_min, inner.bottom())),
        0.0,
        shade,
    );
    painter.rect_filled(
        Rect::from_min_max(Pos2::new(x_max, inner.top()), inner.right_bottom()),
        0.0,
        shade,
    );
    let handle_stroke = egui::Stroke::new(2.0, theme::ACCENT);
    for x in [x_min, x_max] {
        painter.line_segment(
            [Pos2::new(x, inner.top()), Pos2::new(x, inner.bottom())],
            handle_stroke,
        );
        painter.circle_filled(Pos2::new(x, inner.top() + 4.0), 3.0, theme::ACCENT);
    }
    let min_hit = Rect::from_center_size(
        Pos2::new(x_min, inner.center().y),
        egui::vec2(12.0, inner.height()),
    );
    let max_hit = Rect::from_center_size(
        Pos2::new(x_max, inner.center().y),
        egui::vec2(12.0, inner.height()),
    );
    let min_response = ui.interact(min_hit, ui.scope_id().with(("hist-min", id)), Sense::drag());
    let max_response = ui.interact(max_hit, ui.scope_id().with(("hist-max", id)), Sense::drag());
    let epsilon = span * 0.001;
    let new_range = if min_response.dragged() {
        min_response.interact_pointer_pos().map(|pos| {
            (
                value_of(pos.x).min(cur_max - epsilon).max(stats.min),
                cur_max,
            )
        })
    } else if max_response.dragged() {
        max_response.interact_pointer_pos().map(|pos| {
            (
                cur_min,
                value_of(pos.x).max(cur_min + epsilon).min(stats.max),
            )
        })
    } else {
        None
    };
    if let Some((min, max)) = new_range
        && let Some(crate::cloud::RenderColorSpec::Scalar {
            min: spec_min,
            max: spec_max,
            ..
        }) = project.tree.spec_mut(id)
    {
        *spec_min = min;
        *spec_max = max;
    }
}

fn hint(ui: &mut Ui, inner: Rect, text: &str) {
    ui.painter_at(inner).text(
        inner.center(),
        Align2::CENTER_CENTER,
        text,
        FontId::proportional(13.0),
        theme::MUTED,
    );
}
