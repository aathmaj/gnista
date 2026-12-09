//! The application shell: window, dock layout, menu bar, toolbar, shortcuts,
//! modal dialogs and the glue between panels and the [`Project`] model.

use std::sync::Arc;
use std::time::Instant;

use egui::{RichText, Ui};
use egui_dock::{DockArea, DockState, NodeIndex, Style as DockStyle, TabViewer};

use crate::cloud::{Cloud, DbTree, RenderColorSpec};
use crate::job::{JobOutcome, Progress};
use crate::project::{LogLevel, MeasureTool, Project};
use crate::render::{Camera, NavigationMode, Projection};
use crate::ui::viewport::{SelectMode, Viewport};

/// Tabs of the docked workstation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tab {
    SceneTree,
    Viewport,
    Properties,
    Console,
    Measurements,
}

impl Tab {
    fn title(&self) -> &'static str {
        match self {
            Tab::SceneTree => "Scene",
            Tab::Viewport => "3D View",
            Tab::Properties => "Properties",
            Tab::Console => "Console",
            Tab::Measurements => "Measurements",
        }
    }

    /// Tabs that may not be undocked into their own window.
    fn pinned(&self) -> bool {
        matches!(self, Tab::Viewport)
    }
}

/// File dialog currently open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pending {
    None,
    Import,
    Export,
}

/// The eframe application.
pub struct PointForgeApp {
    pub project: Project,
    dock: DockState<Tab>,
    viewport: Viewport,
    pending: Pending,
    export_name: String,
    last_frame: Instant,
    fps: f32,
    /// Directory the next file dialog opens in.
    last_dir: Option<std::path::PathBuf>,
}

impl Default for PointForgeApp {
    fn default() -> Self {
        Self::new()
    }
}

impl PointForgeApp {
    pub fn new() -> Self {
        let mut dock = DockState::new(vec![Tab::Viewport]);
        let surface = dock.main_surface_mut();
        let [left, _] = surface.split_left(NodeIndex::root(), 0.22, vec![Tab::SceneTree]);
        let [_, bottom] = surface.split_below(left, 0.65, vec![Tab::Console]);
        let [_, right] = surface.split_right(NodeIndex::root(), 0.78, vec![Tab::Properties]);
        surface.split_below(right, 0.6, vec![Tab::Measurements]);
        let _ = bottom;
        Self {
            project: Project::new(),
            dock,
            viewport: Viewport::default(),
            pending: Pending::None,
            export_name: "cloud.laz".to_string(),
            last_frame: Instant::now(),
            fps: 0.0,
            last_dir: None,
        }
    }

    /// Starts the app with a project, used by `main` after the CLI parsed.
    pub fn with_project(project: Project) -> Self {
        let mut app = Self::new();
        app.project = project;
        app
    }

    /// Opens a file (called by `main` for files passed on the command line).
    pub fn open_path(&mut self, path: std::path::PathBuf) {
        self.project.import(path);
    }

    // -----------------------------------------------------------------
    // Frame
    // -----------------------------------------------------------------

    fn frame(&mut self, ui: &mut Ui, render_state: Option<&egui_wgpu::RenderState>) {
        let ctx = ui.ctx().clone();
        let ctx = &ctx;
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().max(1e-4);
        self.last_frame = now;
        self.fps = if self.fps <= 0.0 {
            1.0 / dt
        } else {
            self.fps * 0.9 + (1.0 / dt) * 0.1
        };

        self.project.poll_jobs();
        self.shortcuts(ctx);

        let mut stats = self.viewport.stats.lock().map(|s| *s).unwrap_or_default();
        let vram_budget = self.project.vram_budget;
        let _ = vram_budget;
        if stats.vram_bytes > 0 {
            // The renderer reports the real chunk residency.
        } else {
            stats = crate::ui::viewport::FrameStats::default();
        }
        let points_drawn = stats.points_drawn;
        let vram_bytes = stats.vram_bytes;

        self.menu_bar(ui);
        self.toolbar(ui);

        let fps = self.fps;
        egui::Panel::bottom("status").show(ui, |ui| {
            let cancel =
                crate::ui::status_bar::show(ui, &mut self.project, fps, points_drawn, vram_bytes);
            if let Some(id) = cancel {
                self.project.tasks.cancel(id);
            }
        });

        let mut pane = Pane {
            project: &mut self.project,
            viewport: &mut self.viewport,
            render_state,
        };
        let style = DockStyle::from_egui(&ctx.style_of(egui::Theme::Dark));
        DockArea::new(&mut self.dock)
            .style(style)
            .show_leaf_close_all_buttons(false)
            .show_add_buttons(false)
            .show_inside(ui, &mut pane);

        self.notices(ctx);
        self.file_dialogs(ctx);
        self.mouse_over_viewport(ctx);

        if self.project.tasks.is_busy() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }

    fn mouse_over_viewport(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| i.pointer.any_down() || i.pointer.hover_pos().is_some()) {
            ctx.request_repaint();
        }
    }

    // -----------------------------------------------------------------
    // Menus and toolbar
    // -----------------------------------------------------------------

    fn menu_bar(&mut self, ui: &mut Ui) {
        egui::Panel::top("menu").show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui.button("Import…").clicked() {
                        self.pending = Pending::Import;
                        ui.close();
                    }
                    let has_clouds = !self.project.tree.ids().is_empty();
                    if ui
                        .add_enabled(has_clouds, egui::Button::new("Export…"))
                        .clicked()
                    {
                        self.pending = Pending::Export;
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Quit").clicked() {
                        ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                });
                ui.menu_button("Edit", |ui| {
                    let undo = self.project.history.undo_label();
                    let redo = self.project.history.redo_label();
                    if ui
                        .add_enabled(
                            undo.is_some(),
                            egui::Button::new(format!(
                                "Undo{}",
                                undo.as_deref().map(|l| format!(" {l}")).unwrap_or_default()
                            )),
                        )
                        .clicked()
                    {
                        self.project.undo();
                        ui.close();
                    }
                    if ui
                        .add_enabled(
                            redo.is_some(),
                            egui::Button::new(format!(
                                "Redo{}",
                                redo.as_deref().map(|l| format!(" {l}")).unwrap_or_default()
                            )),
                        )
                        .clicked()
                    {
                        self.project.redo();
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Invert selection").clicked() {
                        crate::ui::actions::invert_selection(&mut self.project);
                        ui.close();
                    }
                    if ui.button("Clear selection").clicked() {
                        crate::ui::actions::clear_selection(&mut self.project);
                        ui.close();
                    }
                });
                ui.menu_button("View", |ui| {
                    let view = &mut self.project.view;
                    ui.checkbox(&mut view.edl.enabled, "Eye-Dome Lighting");
                    ui.add(egui::Slider::new(&mut view.point_size, 1.0..=10.0).text("Point size"));
                    ui.add(egui::Slider::new(&mut view.sse_bias, 0.1..=4.0).text("LOD bias"));
                    let mut ortho = self.project.camera.projection == Projection::Orthographic;
                    if ui.checkbox(&mut ortho, "Orthographic").changed() {
                        self.project.camera.projection = if ortho {
                            Projection::Orthographic
                        } else {
                            Projection::Perspective
                        };
                    }
                    let mut fly = self.project.camera.mode == NavigationMode::FirstPerson;
                    if ui.checkbox(&mut fly, "Fly mode (WASD)").changed() {
                        self.project.camera.mode = if fly {
                            NavigationMode::FirstPerson
                        } else {
                            NavigationMode::Orbit
                        };
                    }
                });
                ui.menu_button("Tools", |ui| {
                    for (label, tool) in [
                        ("Pick point", Some(MeasureTool::Point)),
                        ("Distance (2 points)", Some(MeasureTool::Segment)),
                        ("Polyline", Some(MeasureTool::Polyline)),
                        ("Angle (3 points)", Some(MeasureTool::Angle)),
                        ("2.5D volume", Some(MeasureTool::Volume)),
                        ("None", None),
                    ] {
                        let active = self.viewport.measure_tool == tool;
                        if ui.selectable_label(active, label).clicked() {
                            self.viewport.measure_tool = tool;
                            ui.close();
                        }
                    }
                });
                ui.menu_button("Help", |ui| {
                    ui.label(
                        RichText::new(format!("{} {}", crate::APP_NAME, crate::APP_VERSION))
                            .strong(),
                    );
                    ui.label(
                        RichText::new("Orbit: left drag · Pan: middle / Alt+drag · Zoom: wheel")
                            .small(),
                    );
                    ui.label(
                        RichText::new(
                            "Select: Shift+drag · Space: lasso/box · F: frame · 1-6: views",
                        )
                        .small(),
                    );
                    ui.label(RichText::new("Fly: WASD + Q/E (View ▸ Fly mode)").small());
                    ui.label(RichText::new("Undo Ctrl+Z · Redo Ctrl+Y · Cancel Esc").small());
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new("PointForge").strong().small());
                });
            });
        });
    }

    fn toolbar(&mut self, ui: &mut Ui) {
        egui::Panel::top("toolbar").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui.button("📂 Import").clicked() {
                    self.pending = Pending::Import;
                }
                if ui.button("💾 Export").clicked() {
                    self.pending = Pending::Export;
                }
                ui.separator();
                if ui
                    .add_enabled(self.project.history.can_undo(), egui::Button::new("↶"))
                    .clicked()
                {
                    self.project.undo();
                }
                if ui
                    .add_enabled(self.project.history.can_redo(), egui::Button::new("↷"))
                    .clicked()
                {
                    self.project.redo();
                }
                ui.separator();
                if ui.button("Frame (F)").clicked() {
                    self.project.zoom_to_selection();
                }
                let ortho = self.project.camera.projection == Projection::Orthographic;
                if ui.selectable_label(ortho, "Ortho").clicked() {
                    self.project.camera.projection = if ortho {
                        Projection::Perspective
                    } else {
                        Projection::Orthographic
                    };
                }
                for (i, name) in ["Top", "Front", "Right", "Bottom", "Back", "Left"]
                    .iter()
                    .enumerate()
                {
                    if ui
                        .small_button(*name)
                        .on_hover_text(format!("Standard view {} ({})", i + 1, name))
                        .clicked()
                    {
                        self.project.camera.set_standard_view(i as u8);
                    }
                }
                ui.separator();
                ui.label(RichText::new("Select:").small());
                let lasso = self.viewport.select_mode == SelectMode::Lasso;
                if ui.selectable_label(lasso, "Lasso").clicked() {
                    self.viewport.select_mode = SelectMode::Lasso;
                }
                if ui.selectable_label(!lasso, "Box").clicked() {
                    self.viewport.select_mode = SelectMode::Box;
                }
                ui.separator();
                ui.add(egui::Slider::new(&mut self.project.view.point_size, 1.0..=10.0).text("pt"));
                ui.checkbox(&mut self.project.view.edl.enabled, "EDL");
                ui.separator();
                ui.menu_button("Process", |ui| self.process_menu(ui));
            });
        });
    }

    fn process_menu(&mut self, ui: &mut Ui) {
        let Some(id) = self.project.primary_cloud() else {
            ui.label(RichText::new("Select a cloud first").weak());
            return;
        };
        let bounds = self.project.tree.cloud(id).map(|c| c.bounds);
        let size = bounds.map(|b| b.size()).unwrap_or([1.0; 3]);
        let diag = (size[0] * size[0] + size[1] * size[1] + size[2] * size[2])
            .sqrt()
            .max(1e-6);

        ui.menu_button("Subsample", |ui| {
            if ui.button("Spatial (keep one per cell)").clicked() {
                let cell = diag / 500.0;
                self.spawn_filter("Spatial subsample", id, FilterKind::Spatial(cell));
                ui.close();
            }
            if ui.button("Voxel (average per cell)").clicked() {
                let cell = diag / 500.0;
                self.spawn_filter("Voxel subsample", id, FilterKind::Voxel(cell));
                ui.close();
            }
            if ui.button("Random (10%)").clicked() {
                self.spawn_filter("Random subsample", id, FilterKind::Random(0.1));
                ui.close();
            }
        });
        ui.menu_button("Filter", |ui| {
            if ui.button("Statistical outlier removal").clicked() {
                let cell = diag / 500.0;
                self.spawn_filter("SOR filter", id, FilterKind::Sor(cell));
                ui.close();
            }
            if ui.button("Radius outlier removal").clicked() {
                let cell = diag / 500.0;
                self.spawn_filter("Radius filter", id, FilterKind::Radius(cell));
                ui.close();
            }
            if ui.button("Delete selection").clicked() {
                let n = crate::ui::actions::delete_selection(&mut self.project, id);
                if n > 0 {
                    self.project.set_dirty(true);
                }
                ui.close();
            }
        });
        ui.menu_button("Normals", |ui| {
            if ui.button("Estimate normals (PCA)").clicked() {
                self.spawn_normals(id);
                ui.close();
            }
        });
        ui.menu_button("Distance", |ui| {
            let others: Vec<(u64, String)> = self
                .project
                .tree
                .iter_clouds()
                .into_iter()
                .filter(|c| c.id != id)
                .map(|c| (c.id, c.meta.name.clone()))
                .collect();
            if others.is_empty() {
                ui.label(RichText::new("Need a second cloud").weak());
            }
            for (other, name) in others {
                if ui.button(format!("C2C against {name}")).clicked() {
                    self.spawn_c2c(id, other);
                    ui.close();
                }
                if ui.button(format!("ICP align to {name}")).clicked() {
                    self.spawn_icp(id, other);
                    ui.close();
                }
            }
        });
        ui.menu_button("Roughness / density", |ui| {
            if ui.button("Roughness").clicked() {
                let cell = diag / 400.0;
                self.spawn_scalar("Roughness", id, ScalarKind::Roughness(cell));
                ui.close();
            }
            if ui.button("Density").clicked() {
                let radius = diag / 300.0;
                self.spawn_scalar("Density", id, ScalarKind::Density(radius));
                ui.close();
            }
        });
    }

    // -----------------------------------------------------------------
    // Background jobs
    // -----------------------------------------------------------------

    /// Runs a subsampling / outlier filter and replaces the cloud in place.
    pub fn spawn_filter(&mut self, title: &str, id: u64, kind: FilterKind) {
        let Some(cloud) = self.project.tree.cloud(id).cloned() else {
            return;
        };
        let title = title.to_string();
        let job_title = title.clone();
        self.project.tasks.spawn(title, move |progress| {
            progress.set_total(cloud.len() as u64);
            progress.set_stage("filtering");
            let keep = match kind {
                FilterKind::Spatial(cell) => {
                    crate::ops::filters::spatial_subsample(&cloud.data, cell, progress)?
                }
                FilterKind::Voxel(cell) => {
                    crate::ops::filters::voxel_subsample(&cloud.data, cell, progress)?
                }
                FilterKind::Random(f) => {
                    crate::ops::filters::random_subsample(&cloud.data, f, 42, progress)?
                }
                FilterKind::Sor(cell) => {
                    crate::ops::filters::sor_filter(&cloud.data, 16, 1.5, cell, progress)?
                }
                FilterKind::Radius(cell) => {
                    crate::ops::filters::radius_outlier_filter(&cloud.data, cell, 3, progress)?
                }
            };
            progress.check()?;
            let data = cloud.data.select(keep);
            let mut out = cloud.clone();
            out.data = data;
            out.bounds = out.data.bounds();
            out.meta.name = format!("{} [{job_title}]", cloud.meta.name);
            out.touch();
            Ok(JobOutcome::Cloud(Box::new(out)))
        });
        let _ = &self.project;
    }

    fn spawn_normals(&mut self, id: u64) {
        let Some(cloud) = self.project.tree.cloud(id).cloned() else {
            return;
        };
        self.project
            .tasks
            .spawn("Estimate normals", move |progress| {
                let diag = diag_of(&cloud);
                let centre = cloud.bounds.center();
                let opts = crate::ops::normals::NormalOptions {
                    k: 16,
                    radius: diag / 400.0,
                    orient_towards: Some(centre),
                };
                progress.set_stage("PCA neighbourhoods");
                let normals = crate::ops::normals::estimate_normals(&cloud.data, &opts, progress)?;
                let mut out = cloud.clone();
                out.data.normals = Some(normals.normals.clone());
                out.data.normals_valid = Some(normals.valid.clone());
                out.data.ensure_aligned();
                out.touch();
                Ok(JobOutcome::Cloud(Box::new(out)))
            });
    }

    fn spawn_c2c(&mut self, a: u64, b: u64) {
        let (Some(ca), Some(cb)) = (
            self.project.tree.cloud(a).cloned(),
            self.project.tree.cloud(b).cloned(),
        ) else {
            return;
        };
        self.project
            .tasks
            .spawn("Cloud-to-cloud distance", move |progress| {
                let cell = diag_of(&ca) / 400.0;
                progress.set_stage("nearest neighbours");
                let (values, stats) =
                    crate::ops::distance::c2c_distances(&ca.data, &cb.data, cell, progress)?;
                let mut out = ca.clone();
                out.scalar_fields
                    .push(crate::cloud::ScalarField::from_values(
                        "C2C distance",
                        values,
                    ));
                Ok(JobOutcome::Report(format!(
                    "C2C {} vs {}: {}",
                    ca.meta.name,
                    cb.meta.name,
                    stats.summary()
                )))
            });
    }

    fn spawn_icp(&mut self, moving: u64, reference: u64) {
        let (Some(a), Some(b)) = (
            self.project.tree.cloud(moving).cloned(),
            self.project.tree.cloud(reference).cloned(),
        ) else {
            return;
        };
        self.project.tasks.spawn("ICP alignment", move |progress| {
            progress.set_stage("iterating");
            let report = crate::ops::registration::icp(
                &a.data,
                &b.data,
                40,
                1e-6,
                crate::ops::registration::Transform::default(),
                progress,
                50_000,
                true,
            )?;
            Ok(JobOutcome::Report(format!(
                "ICP {} -> {}: {}",
                a.meta.name,
                b.meta.name,
                report.summary()
            )))
        });
    }

    fn spawn_scalar(&mut self, title: &str, id: u64, kind: ScalarKind) {
        let Some(cloud) = self.project.tree.cloud(id).cloned() else {
            return;
        };
        let job_title = title.to_string();
        self.project
            .tasks
            .spawn(title.to_string(), move |progress| {
                let values = match kind {
                    ScalarKind::Roughness(cell) => {
                        crate::ops::distance::roughness(&cloud.data, 12, cell, progress)?
                    }
                    ScalarKind::Density(r) => {
                        crate::ops::distance::density(&cloud.data, r, progress)?
                    }
                };
                let mut out = cloud.clone();
                out.scalar_fields
                    .push(crate::cloud::ScalarField::from_values(job_title, values));
                out.touch();
                Ok(JobOutcome::Cloud(Box::new(out)))
            });
    }

    // -----------------------------------------------------------------
    // Dialogs
    // -----------------------------------------------------------------

    fn notices(&mut self, ctx: &egui::Context) {
        if self.project.notices.is_empty() {
            return;
        }
        let mut dismiss = None;
        for (index, notice) in self.project.notices.iter().enumerate() {
            egui::Window::new(RichText::new(&notice.title).strong())
                .id(egui::Id::unique(("notice", index)))
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(&notice.body);
                    if ui.button("OK").clicked() {
                        dismiss = Some(index);
                    }
                });
        }
        if let Some(index) = dismiss {
            self.project.dismiss_notice(index);
        }
    }

    fn file_dialogs(&mut self, ctx: &egui::Context) {
        match self.pending {
            Pending::None => {}
            Pending::Import => {
                self.pending = Pending::None;
                let start = self
                    .last_dir
                    .clone()
                    .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
                let picked = rfd::FileDialog::new()
                    .set_directory(&start)
                    .add_filter(
                        "Point clouds",
                        &["las", "laz", "e57", "ply", "csv", "xyz", "txt"],
                    )
                    .add_filter("All files", &["*"])
                    .pick_files();
                if let Some(paths) = picked {
                    if let Some(first) = paths.first() {
                        self.last_dir = first.parent().map(|p| p.to_path_buf());
                    }
                    for path in paths {
                        self.project.import(path);
                    }
                }
                ctx.request_repaint();
            }
            Pending::Export => {
                let start = self
                    .last_dir
                    .clone()
                    .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
                let picked = rfd::FileDialog::new()
                    .set_directory(&start)
                    .set_file_name(&self.export_name)
                    .add_filter("LAZ", &["laz"])
                    .add_filter("LAS", &["las"])
                    .add_filter("COPC", &["copc.laz"])
                    .add_filter("E57", &["e57"])
                    .add_filter("PLY", &["ply"])
                    .add_filter("CSV", &["csv"])
                    .save_file();
                self.pending = Pending::None;
                if let Some(path) = picked {
                    self.last_dir = path.parent().map(|p| p.to_path_buf());
                    let ids = {
                        let selected = self.project.tree.selected_ids();
                        if selected.is_empty() {
                            self.project.tree.ids()
                        } else {
                            selected
                        }
                    };
                    self.project.export(&ids, path);
                }
                ctx.request_repaint();
            }
        }
    }

    // -----------------------------------------------------------------
    // Keyboard
    // -----------------------------------------------------------------

    fn shortcuts(&mut self, ctx: &egui::Context) {
        let events = ctx.input(|i| i.events.clone());
        let pressed = |key: egui::Key| {
            events
                .iter()
                .any(|e| matches!(e, egui::Event::Key { key: k, pressed: true, .. } if *k == key))
        };
        let undo = ctx.input(|i| i.modifiers.command) && pressed(egui::Key::Z);
        let redo = ctx.input(|i| i.modifiers.command)
            && (pressed(egui::Key::Y)
                || (ctx.input(|i| i.modifiers.shift) && pressed(egui::Key::Z)));
        if undo {
            self.project.undo();
        }
        if redo {
            self.project.redo();
        }
        let digits = [
            egui::Key::Num1,
            egui::Key::Num2,
            egui::Key::Num3,
            egui::Key::Num4,
            egui::Key::Num5,
            egui::Key::Num6,
        ];
        if ctx.input(|i| i.modifiers.is_none()) {
            if self.project.camera.mode == NavigationMode::FirstPerson {
                self.fly_camera(ctx);
            }
            if pressed(egui::Key::F) {
                self.project.zoom_to_selection();
            }
            for (index, key) in digits.iter().enumerate() {
                if pressed(*key) {
                    self.project.camera.set_standard_view(index as u8);
                }
            }
            if pressed(egui::Key::Space) {
                self.viewport.select_mode = match self.viewport.select_mode {
                    SelectMode::Lasso => SelectMode::Box,
                    SelectMode::Box => SelectMode::Lasso,
                };
            }
        }
        if pressed(egui::Key::Escape) {
            self.viewport.drag.clear();
            self.viewport.drag_start = None;
            self.viewport.measure_tool = None;
            self.project.measurements.pending.clear();
            if ctx.input(|i| i.modifiers.command) {
                self.project.cancel_jobs();
            }
        }
    }

    /// WASD / QE translation for the first-person camera.
    fn fly_camera(&mut self, ctx: &egui::Context) {
        let keyboard = |key| ctx.input(|i| i.key_down(key));
        let (fwd, strafe, lift) = (
            keyboard(egui::Key::W) as i8 - keyboard(egui::Key::S) as i8,
            keyboard(egui::Key::D) as i8 - keyboard(egui::Key::A) as i8,
            keyboard(egui::Key::E) as i8 - keyboard(egui::Key::Q) as i8,
        );
        if fwd == 0 && strafe == 0 && lift == 0 {
            return;
        }
        let camera = &mut self.project.camera;
        // Half the orbit distance per second: fast enough for scans, slow
        // enough to stay controllable at both room and city scale.
        let dt = ctx.input(|i| i.stable_dt).min(0.1) as f64;
        let step = (camera.distance * 0.5).clamp(1e-3, 1e9) * dt;
        camera.fly(fwd as f64 * step, strafe as f64 * step, lift as f64 * step);
        ctx.request_repaint();
    }
}

/// Filter operations offered by the Process menu.
#[derive(Clone, Copy, Debug)]
pub enum FilterKind {
    Spatial(f64),
    Voxel(f64),
    Random(f64),
    Sor(f64),
    Radius(f64),
}

/// Scalar field jobs offered by the Process menu.
#[derive(Clone, Copy, Debug)]
pub enum ScalarKind {
    Roughness(f64),
    Density(f64),
}

fn diag_of(cloud: &Cloud) -> f64 {
    let s = cloud.bounds.size();
    (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt().max(1e-6)
}

struct Pane<'a> {
    project: &'a mut Project,
    viewport: &'a mut Viewport,
    render_state: Option<&'a egui_wgpu::RenderState>,
}

impl TabViewer for Pane<'_> {
    type Tab = Tab;

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        tab.title().into()
    }

    fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
        egui::Id::unique(("pf-tab", *tab))
    }

    fn ui(&mut self, ui: &mut Ui, tab: &mut Self::Tab) {
        match tab {
            Tab::SceneTree => {
                let clicked = crate::ui::db_tree::show(ui, self.project);
                if clicked.is_some() {
                    self.project.last_status = "Cloud selected".to_string();
                }
            }
            Tab::Viewport => {
                self.viewport.ui(ui, self.project, self.render_state);
            }
            Tab::Properties => crate::ui::properties::show(ui, self.project),
            Tab::Console => crate::ui::console::console(ui, self.project),
            Tab::Measurements => crate::ui::console::measurements(ui, self.project),
        }
    }

    fn allowed_in_windows(&self, tab: &mut Self::Tab) -> bool {
        !tab.pinned()
    }
}

impl eframe::App for PointForgeApp {
    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        let render_state = frame.wgpu_render_state().cloned();
        self.frame(ui, render_state.as_ref());
    }
}

/// Placeholder for unused imports kept for the next slice.
pub fn _unused(
    _: &DbTree,
    _: &Progress,
    _: JobOutcome,
    _: Arc<()>,
    _: Camera,
    _: RenderColorSpec,
    _: LogLevel,
) {
}
