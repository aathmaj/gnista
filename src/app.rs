//! The application shell: window, dock layout, menu bar, toolbar, shortcuts,
//! modal dialogs and the glue between panels and the [`Project`] model.

use std::sync::Arc;
use std::time::Instant;

use egui::{RichText, Ui};

use crate::cloud::{Cloud, ColorMap, DbTree, RenderColorSpec, ScalarAttribute};
use crate::job::{JobOutcome, Progress};
use crate::ops::cluster::{self, ClusterOptions};
use crate::ops::ground::{self, GroundFilterOptions};
use crate::ops::m3c2::{self, M3c2Options};
use crate::ops::region_grow::{self, RegionGrowOptions};
use crate::project::{LogLevel, MeasureTool, Project};
use crate::recent::RecentFiles;
use crate::render::{Camera, NavigationMode, Projection};
use crate::ui::sequence::Sequence;
use crate::ui::viewport::{SelectMode, Viewport};

/// Title-cases a sample name for the menus (`two-scans` -> `Two scans`).
fn pretty(name: &str) -> String {
    let spaced = name.replace('-', " ");
    let mut out = String::with_capacity(spaced.len());
    let mut first = true;
    for word in spaced.split(' ') {
        if !first {
            out.push(' ');
        }
        first = false;
        let mut chars = word.chars();
        if let Some(c) = chars.next() {
            out.extend(c.to_uppercase());
            out.push_str(chars.as_str());
        }
    }
    out
}

/// Simple singular / plural helper for log lines.
fn plural(count: u64, one: &str, many: &str) -> String {
    if count == 1 {
        format!("{count} {one}")
    } else {
        format!("{count} {many}")
    }
}

/// File dialog currently open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pending {
    None,
    Import,
    Export,
}

/// Every row of the Help ▸ Keyboard shortcuts window.
const SHORTCUTS: &[(&str, &str)] = &[
    ("Left drag", "Orbit camera"),
    ("Middle drag / Alt + left drag", "Pan"),
    ("Wheel", "Zoom at the cursor"),
    ("W A S D", "Fly (Fly mode)"),
    ("Q / E", "Down / up (Fly mode)"),
    ("F", "Frame the selection or the whole scene"),
    ("1 – 6", "Top / Front / Right / Bottom / Back / Left"),
    ("Space", "Toggle lasso / box selection"),
    ("Shift + drag", "Select points"),
    ("Esc", "Cancel the current gesture or tool"),
    ("Ctrl + Esc", "Cancel all running jobs"),
    ("Ctrl + Z", "Undo"),
    ("Ctrl + Y / Ctrl + Shift + Z", "Redo"),
    ("F1", "Show or hide this list"),
];

/// The eframe application.
pub struct GnistaApp {
    pub project: Project,
    viewport: Viewport,
    pending: Pending,
    export_name: String,
    last_frame: Instant,
    fps: f32,
    /// Directory the next file dialog opens in.
    last_dir: Option<std::path::PathBuf>,
    recent: RecentFiles,
    show_shortcuts: bool,
    /// Rotates the camera around the pivot while enabled.
    turntable: bool,
    /// Turntable speed in degrees per second.
    turntable_speed: f32,
    /// Three in-memory camera slots, saved from the View menu.
    camera_presets: [Option<Camera>; 3],
    /// Region-growing parameters edited in the Process menu.
    region: RegionGrowOptions,
    /// Connected-components clustering parameters edited in the Process menu.
    cluster: ClusterOptions,
    /// Ground filter parameters edited in the Process menu.
    ground: GroundFilterOptions,
    /// Cloud and field name to auto-colour once its background job finishes.
    pending_field: Option<(u64, &'static str)>,
    /// Frame-by-frame playback of sibling clouds.
    sequence: Sequence,
    /// Skeleton-based camera flight line / station keyframes.
    flight: crate::ui::flight::FlightPath,
    /// Last layout that was written to disk, so a drag saves only once.
    saved_layout: Option<String>,
}

impl Default for GnistaApp {
    fn default() -> Self {
        Self::new()
    }
}

impl GnistaApp {
    pub fn new() -> Self {
        let mut viewport = Viewport::default();
        if let Some(dock) = crate::ui::workspace::load() {
            viewport.dock = crate::ui::viewport::DockHost::new(dock);
        }
        let saved_layout = crate::ui::workspace::encode(&viewport.dock.dock);
        Self {
            project: Project::new(),
            viewport,
            pending: Pending::None,
            export_name: "cloud.laz".to_string(),
            last_frame: Instant::now(),
            fps: 0.0,
            last_dir: None,
            recent: RecentFiles::load(),
            show_shortcuts: false,
            turntable: false,
            turntable_speed: 18.0,
            camera_presets: std::array::from_fn(|_| None),
            region: RegionGrowOptions::default(),
            cluster: ClusterOptions::default(),
            ground: GroundFilterOptions::default(),
            pending_field: None,
            sequence: Sequence::default(),
            flight: crate::ui::flight::FlightPath::default(),
            saved_layout,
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
        self.last_dir = path.parent().map(|p| p.to_path_buf());
        self.recent.record(&path);
        self.project.import(path);
    }

    /// Loads a synthetic demo scene (`--demo` on the command line).
    pub fn load_demo(&mut self, kind: crate::examples::SampleKind) {
        crate::ui::samples::load(&mut self.project, kind);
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
        self.show_pending_field();
        self.shortcuts(ctx);
        self.drag_and_drop(ctx);
        self.sequence.tick(&mut self.project, dt);
        if self.sequence.export_requested {
            self.sequence.export_requested = false;
            self.export_sequence_frames();
        }
        if self.sequence.export_gif_requested {
            self.sequence.export_gif_requested = false;
            self.export_sequence_gif();
        }
        self.flight.tick(&mut self.project, dt);
        if self.flight.export_requested {
            self.flight.export_requested = false;
            self.export_flight_frames();
        }
        if self.flight.export_gif_requested {
            self.flight.export_gif_requested = false;
            self.export_flight_gif();
        }
        if self.sequence.playing || self.flight.playing {
            ctx.request_repaint();
        }
        if let Some((id, mode)) = self.project.slice_request.take() {
            self.spawn_slice(id, mode);
        }
        if self.turntable {
            let step = (self.turntable_speed.to_radians() as f64) * dt as f64;
            self.project.camera.yaw =
                (self.project.camera.yaw + step).rem_euclid(std::f64::consts::TAU);
            ctx.request_repaint();
        }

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
        if self.sequence.show || self.sequence.is_active() {
            egui::Panel::bottom("sequence").show(ui, |ui| {
                self.sequence.ui(ui, &mut self.project);
            });
        }
        if self.flight.show || self.flight.playing {
            egui::Panel::bottom("flight").show(ui, |ui| {
                self.flight.ui(ui, &mut self.project);
            });
        }
        self.save_layout_if_changed(ctx);

        self.viewport.ui(
            ui,
            &mut self.project,
            render_state,
            &mut crate::ui::viewport::no_extra_panes,
        );

        self.notices(ctx);
        self.shortcut_help(ctx);
        self.file_dialogs(ctx);
        self.mouse_over_viewport(ctx);

        if self.project.tasks.is_busy() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }

    /// Renders the current view to a PNG next to the last used directory.
    ///
    /// The capture re-renders the scene offscreen instead of copying the
    /// swap-chain, so it works at any window state and never disturbs the
    /// on-screen renderer's cache.
    fn capture_viewport(&mut self) {
        let rect = self.viewport.dock.view_rect;
        let size = crate::ui::capture::clamp_size(rect.width(), rect.height());
        let dir = self.last_dir.clone();
        let path = crate::ui::capture::default_path(dir.as_deref());
        match crate::ui::capture::save_viewport_png(&self.project, size, &path) {
            Ok(count) => {
                self.project.log_success(format!(
                    "Saved {} to {}",
                    plural(count, "cloud", "clouds"),
                    path.display()
                ));
                self.recent.record(&path);
                self.last_dir = path.parent().map(|p| p.to_path_buf());
            }
            Err(err) => self.project.report("Screenshot failed", &err),
        }
    }

    fn mouse_over_viewport(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| i.pointer.any_down() || i.pointer.hover_pos().is_some()) {
            ctx.request_repaint();
        }
    }

    /// Writes the layout whenever a drag or a pane toggle changed it.
    ///
    /// Serialising is only attempted after a pointer release, so dragging
    /// panes around costs one comparison per drag instead of one per frame.
    fn save_layout_if_changed(&mut self, ctx: &egui::Context) {
        if !ctx.input(|i| i.pointer.any_released()) {
            return;
        }
        let Some(text) = crate::ui::workspace::encode(&self.viewport.dock.dock) else {
            return;
        };
        if self.saved_layout.as_deref() == Some(text.as_str()) {
            return;
        }
        crate::ui::workspace::save(&self.viewport.dock.dock);
        self.saved_layout = Some(text);
    }

    /// Forgets the saved layout and rebuilds the built-in one.
    fn reset_layout(&mut self) {
        crate::ui::workspace::clear();
        let host = crate::ui::viewport::DockHost::default();
        self.saved_layout = crate::ui::workspace::encode(&host.dock);
        self.viewport.dock = host;
        self.project.log_info("Workspace layout reset");
    }

    /// Imports files dropped onto the window and paints the drop hint while
    /// the OS reports a drag hovering the viewport.
    fn drag_and_drop(&mut self, ctx: &egui::Context) {
        let (dropped, hovered) =
            ctx.input(|i| (i.raw.dropped_files.clone(), i.raw.hovered_files.clone()));
        for file in dropped {
            let path = file.path().to_path_buf();
            self.open_path(path);
        }
        if hovered.is_empty() {
            return;
        }
        let count = hovered.len();
        let screen = ctx.content_rect();
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::unique("gnista-drop-hint"),
        ));
        painter.rect_filled(
            screen.shrink(10.0),
            8.0,
            egui::Color32::from_black_alpha(170),
        );
        painter.rect_stroke(
            screen.shrink(10.0),
            8.0,
            egui::Stroke::new(2.0, crate::ui::theme::ACCENT),
            egui::StrokeKind::Inside,
        );
        painter.text(
            screen.center(),
            egui::Align2::CENTER_CENTER,
            format!("Drop {} to import", plural(count as u64, "file", "files")),
            egui::FontId::proportional(24.0),
            egui::Color32::WHITE,
        );
        ctx.request_repaint();
    }

    /// Help ▸ Keyboard shortcuts, also toggled by F1.
    fn shortcut_help(&mut self, ctx: &egui::Context) {
        if !self.show_shortcuts {
            return;
        }
        let mut open = self.show_shortcuts;
        egui::Window::new("Keyboard shortcuts")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(460.0)
            .show(ctx, |ui| {
                ui.label(
                    RichText::new("Navigation, selection, measurement and editing")
                        .small()
                        .weak(),
                );
                ui.add_space(4.0);
                egui::Grid::new("gnista-shortcuts")
                    .num_columns(2)
                    .striped(true)
                    .spacing([20.0, 4.0])
                    .show(ui, |ui| {
                        for (keys, action) in SHORTCUTS {
                            ui.label(RichText::new(*keys).monospace());
                            ui.label(*action);
                            ui.end_row();
                        }
                    });
            });
        self.show_shortcuts = open;
    }

    /// File ▸ Open recent.
    fn recent_menu(&mut self, ui: &mut Ui) {
        let paths = self.recent.paths().to_vec();
        if paths.is_empty() {
            ui.label(RichText::new("No recent files").weak());
            return;
        }
        for path in paths {
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string());
            let response = ui
                .button(RichText::new(name).small())
                .on_hover_text(path.display().to_string());
            if response.clicked() {
                self.open_path(path);
                ui.close();
            }
        }
        ui.separator();
        if ui.button("Clear recent files").clicked() {
            self.recent.clear();
            ui.close();
        }
    }

    /// View ▸ display, projection, camera presets and turntable.
    fn view_menu(&mut self, ui: &mut Ui) {
        {
            let view = &mut self.project.view;
            ui.checkbox(&mut view.edl.enabled, "Eye-Dome Lighting");
            let active = crate::render::edl::detect(&view.edl);
            egui::ComboBox::from_id_salt("edl-preset")
                .selected_text(format!("EDL preset: {active}"))
                .show_ui(ui, |ui| {
                    for preset in crate::render::edl::PRESETS {
                        let selected = preset.name == active;
                        if ui.selectable_label(selected, preset.name).clicked() {
                            crate::render::edl::apply_preset(&preset, &mut view.edl);
                        }
                    }
                    ui.separator();
                    ui.label(RichText::new(crate::render::edl::CUSTOM).weak());
                });
            ui.add(egui::Slider::new(&mut view.point_size, 1.0..=10.0).text("Point size"));
            ui.add(egui::Slider::new(&mut view.sse_bias, 0.1..=4.0).text("LOD bias"));
            ui.add(egui::Slider::new(&mut view.edl.strength, 0.0..=2.0).text("EDL strength"));
            ui.add(egui::Slider::new(&mut view.edl.radius, 0.5..=8.0).text("EDL radius"));
            ui.separator();
            ui.checkbox(&mut view.sky.enabled, "Gradient background");
            let mut preset = view.sky.preset;
            egui::ComboBox::from_id_salt("sky-preset")
                .selected_text(crate::ui::sky::name(preset))
                .show_ui(ui, |ui| {
                    for (name, value) in crate::ui::sky::PRESETS {
                        ui.selectable_value(&mut preset, value, name);
                    }
                });
            view.sky.preset = preset;
            ui.checkbox(&mut view.show_gizmo, "Orientation gizmo and scale bar");
        }
        ui.add(egui::Slider::new(&mut self.turntable_speed, 2.0..=120.0).text("Turntable °/s"));
        if ui.checkbox(&mut self.turntable, "Turntable").changed() && self.turntable {
            ui.ctx().request_repaint();
        }
        ui.menu_button("Camera presets", |ui| {
            for slot in 0..3 {
                ui.horizontal(|ui| {
                    if ui.button(format!("Save slot {}", slot + 1)).clicked() {
                        self.camera_presets[slot] = Some(self.project.camera.clone());
                        ui.close();
                    }
                    let saved = self.camera_presets[slot].is_some();
                    if ui
                        .add_enabled(saved, egui::Button::new(format!("Recall {}", slot + 1)))
                        .clicked()
                        && let Some(camera) = &self.camera_presets[slot]
                    {
                        self.project.camera = camera.clone();
                        ui.close();
                    }
                });
            }
        });
        ui.separator();
        let mut budget = (self.project.vram_budget / (1_000_000 * 16)).clamp(5, 100);
        if ui
            .add(egui::Slider::new(&mut budget, 5..=100).text("VRAM budget (M pts)"))
            .changed()
        {
            // `set_vram_budget` also syncs the per-frame point budget;
            // re-read the settings afterwards.
            self.project.set_vram_budget(budget * 1_000_000 * 16);
        }
        ui.separator();
        ui.checkbox(&mut self.sequence.show, "Sequence bar");
        ui.checkbox(&mut self.flight.show, "Flight line");
        ui.checkbox(
            &mut self.project.split_compare.enabled,
            "Split-screen compare",
        );
        ui.menu_button("Workspace panes", |ui| {
            let mut dock = self.viewport.dock.dock.clone();
            let mut changed = false;
            for tab in crate::ui::viewport::Tab::ALL {
                let mut open = dock.find_tab(&tab).is_some();
                let label = tab.title();
                let response = ui.add_enabled(
                    tab != crate::ui::viewport::Tab::View,
                    egui::Checkbox::new(&mut open, label),
                );
                if response.changed() {
                    crate::ui::workspace::set_pane(&mut dock, tab, open);
                    changed = true;
                }
            }
            if changed {
                self.viewport.dock.dock = dock;
            }
        });
        if ui
            .button("Reset workspace layout")
            .on_hover_text("Forget the saved panes and rebuild the default dock")
            .clicked()
        {
            self.reset_layout();
            ui.close();
        }
        ui.separator();
        let mut ortho = self.project.camera.projection == Projection::Orthographic;
        if ui.checkbox(&mut ortho, "Orthographic projection").changed() {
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
                    ui.menu_button("Open recent", |ui| self.recent_menu(ui));
                    let has_clouds = !self.project.tree.ids().is_empty();
                    if ui
                        .add_enabled(has_clouds, egui::Button::new("Export…"))
                        .clicked()
                    {
                        self.pending = Pending::Export;
                        ui.close();
                    }
                    ui.separator();
                    ui.menu_button("Load demo scene", |ui| {
                        for kind in crate::examples::SampleKind::ALL {
                            if ui.button(pretty(kind.name())).clicked() {
                                crate::ui::samples::load(&mut self.project, kind);
                                ui.close();
                            }
                        }
                    });
                    if ui
                        .button("Screenshot…")
                        .on_hover_text("Render the current view to a PNG")
                        .clicked()
                    {
                        self.capture_viewport();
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
                ui.menu_button("View", |ui| self.view_menu(ui));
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
                    ui.separator();
                    if ui.button("Keyboard shortcuts… (F1)").clicked() {
                        self.show_shortcuts = true;
                        ui.close();
                    }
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
                    ui.label(RichText::new("Gnista").strong().small());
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
                let orbit = self.project.camera.mode == NavigationMode::Orbit;
                if ui.selectable_label(orbit, "Orbit").clicked() {
                    self.project.camera.mode = NavigationMode::Orbit;
                }
                if ui.selectable_label(!orbit, "Fly").clicked() {
                    self.project.camera.mode = NavigationMode::FirstPerson;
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
                ui.label(RichText::new("Measure:").small());
                for (tool, label) in [
                    (MeasureTool::Segment, "Dist"),
                    (MeasureTool::Angle, "Angle"),
                    (MeasureTool::Volume, "Vol"),
                ] {
                    let active = self.viewport.measure_tool == Some(tool);
                    if ui.selectable_label(active, label).clicked() {
                        self.viewport.measure_tool = if active { None } else { Some(tool) };
                    }
                }
                ui.separator();
                ui.add(egui::Slider::new(&mut self.project.view.point_size, 1.0..=10.0).text("pt"));
                ui.checkbox(&mut self.project.view.edl.enabled, "EDL");
                ui.checkbox(&mut self.project.view.normal_lighting, "Lit")
                    .on_hover_text("Lambertian normal-lit shading (requires PCA normals)");
                ui.checkbox(&mut self.project.split_compare.enabled, "Split");
                ui.separator();
                ui.menu_button("Process", |ui| self.process_menu(ui));
                if let Some(id) = self.project.primary_cloud() {
                    if ui
                        .small_button("Ground")
                        .on_hover_text("Classify ground vs. non-ground (ASPRS class 2)")
                        .clicked()
                    {
                        self.spawn_ground_filter(id, self.ground, false);
                    }
                    if ui
                        .small_button("Cluster")
                        .on_hover_text("Connected-components Euclidean clustering")
                        .clicked()
                    {
                        self.spawn_cluster(id, self.cluster, false);
                    }
                }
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
                if ui.button(format!("M3C2 against {name}")).clicked() {
                    self.spawn_m3c2(id, other);
                    ui.close();
                }
                if ui.button(format!("C2M (2.5D) against {name}")).clicked() {
                    self.spawn_c2m_cloud(id, other);
                    ui.close();
                }
                if ui.button(format!("ICP align to {name}")).clicked() {
                    self.spawn_icp(id, other);
                    ui.close();
                }
            }
            ui.separator();
            if ui.button("C2M against OBJ/STL mesh…").clicked() {
                if let Some(mesh_path) = rfd::FileDialog::new()
                    .add_filter("Mesh", &["obj", "stl"])
                    .pick_file()
                {
                    self.spawn_c2m_file(id, mesh_path);
                }
                ui.close();
            }
        });
        ui.menu_button("Gaussian Splat", |ui| {
            if ui.button("Convert Cloud -> .splat…").clicked() {
                if let Some(cloud) = self.project.tree.cloud(id).cloned()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("3D Gaussian Splat", &["splat"])
                        .set_file_name("model.splat")
                        .save_file()
                {
                    let progress = Progress::new(1);
                    match crate::ops::splat::cloud_to_splat(&cloud.data, &progress).and_then(|s| {
                        crate::formats::splat::write_splat(&path, &s).map(|()| s.len())
                    }) {
                        Ok(n) => self.project.log_success(format!(
                            "Exported {n} Gaussian splats to {}",
                            path.display()
                        )),
                        Err(e) => self.project.report("Splat export failed", &e),
                    }
                }
                ui.close();
            }
            if ui.button("Convert .splat -> Mesh (.obj)…").clicked() {
                if let Some(splat_path) = rfd::FileDialog::new()
                    .add_filter("3D Gaussian Splat", &["splat"])
                    .pick_file()
                    && let Some(obj_path) = rfd::FileDialog::new()
                        .add_filter("Wavefront OBJ", &["obj"])
                        .set_file_name("splat_mesh.obj")
                        .save_file()
                {
                    let progress = Progress::new(1);
                    match crate::formats::splat::read_splat(&splat_path)
                        .and_then(|s| crate::ops::splat::splat_to_mesh(&s, 0.2, 0.0, &progress))
                        .and_then(|m| {
                            crate::ops::mesh::save_obj(&obj_path, &m).map(|()| m.triangles.len())
                        }) {
                        Ok(tris) => self.project.log_success(format!(
                            "Converted .splat -> {tris} triangles ({})",
                            obj_path.display()
                        )),
                        Err(e) => self.project.report("Splat-to-mesh failed", &e),
                    }
                }
                ui.close();
            }
            if ui.button("Fuse RGB-D / IR Frame…").clicked() {
                if let Some(color_path) = rfd::FileDialog::new()
                    .add_filter("Image", &["png", "jpg", "jpeg"])
                    .pick_file()
                    && let Some(depth_path) = rfd::FileDialog::new()
                        .add_filter("Depth PNG", &["png"])
                        .pick_file()
                {
                    self.project.tasks.spawn("Fuse RGB-D/IR", move |_| {
                        let data = crate::ops::rgbd::fuse_rgbd_pair(
                            &color_path,
                            &depth_path,
                            None,
                            2,
                            15.0,
                        )?;
                        let cloud = crate::cloud::Cloud::new_in_memory(0, "RGB-D / IR scan", data);
                        Ok(JobOutcome::Cloud(Box::new(cloud)))
                    });
                }
                ui.close();
            }
            if ui
                .button("Convert .splat -> Volumetric 3D Mesh (.obj)…")
                .clicked()
            {
                if let Some(splat_path) = rfd::FileDialog::new()
                    .add_filter("3D Gaussian Splat", &["splat", "ply"])
                    .pick_file()
                    && let Some(obj_path) = rfd::FileDialog::new()
                        .add_filter("Wavefront OBJ", &["obj"])
                        .set_file_name("splat_3d.obj")
                        .save_file()
                {
                    let progress = Progress::new(1);
                    let res = if crate::formats::splat_ply::is_3dgs_ply(&splat_path) {
                        crate::formats::splat_ply::read_inria_ply(&splat_path)
                    } else {
                        crate::formats::splat::read_splat(&splat_path)
                    };
                    match res
                        .and_then(|s| {
                            crate::ops::splat::splat_to_volumetric_mesh(&s, 0.2, 0.0, &progress)
                        })
                        .and_then(|m| {
                            crate::ops::mesh::save_obj(&obj_path, &m).map(|()| m.triangles.len())
                        }) {
                        Ok(tris) => self.project.log_success(format!(
                            "Extracted watertight 3D mesh ({tris} triangles) -> {}",
                            obj_path.display()
                        )),
                        Err(e) => self.project.report("Volumetric mesh failed", &e),
                    }
                }
                ui.close();
            }
            if ui.button("From Video (ffmpeg / brush)…").clicked() {
                if let Some(video_path) = rfd::FileDialog::new()
                    .add_filter("Video", &["mp4", "mov", "mkv", "avi"])
                    .pick_file()
                    && let Some(out_splat) = rfd::FileDialog::new()
                        .add_filter("3D Gaussian Splat", &["splat"])
                        .set_file_name("video_scene.splat")
                        .save_file()
                {
                    self.project.tasks.spawn("Video -> 3DGS", move |progress| {
                        let msg =
                            crate::ops::splat::video_to_splat(&video_path, &out_splat, progress)?;
                        let cloud = crate::formats::splat::read_cloud(&out_splat, msg)?;
                        Ok(JobOutcome::Cloud(Box::new(cloud)))
                    });
                }
                ui.close();
            }
        });
        ui.menu_button("Mesh / Raster", |ui| {
            if ui.button("Preview 2.5D Mesh in Viewport").clicked() {
                if let Some(cloud) = self.project.tree.cloud(id) {
                    let progress = Progress::new(1);
                    match crate::ops::mesh::reconstruct_25d_mesh(&cloud.data, 0.0, &progress) {
                        Ok(mesh) => {
                            let tris = mesh.triangles.len();
                            self.project.meshes.push((
                                format!("{} [2.5D mesh]", cloud.meta.name),
                                mesh,
                                true,
                            ));
                            self.project
                                .log_success(format!("Added 2.5D mesh overlay ({tris} triangles)"));
                        }
                        Err(e) => self.project.report("2.5D mesh failed", &e),
                    }
                }
                ui.close();
            }
            if ui.button("Load OBJ/STL Mesh Overlay…").clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Mesh", &["obj", "stl"])
                    .pick_file()
                {
                    match crate::ops::mesh::load_mesh(&path) {
                        Ok(mesh) => {
                            let tris = mesh.triangles.len();
                            let name = path
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("mesh")
                                .to_string();
                            self.project.meshes.push((name, mesh, true));
                            self.project
                                .log_success(format!("Loaded mesh overlay ({tris} triangles)"));
                        }
                        Err(e) => self.project.report("Mesh load failed", &e),
                    }
                }
                ui.close();
            }
            if !self.project.meshes.is_empty() && ui.button("Clear Mesh Overlays").clicked() {
                self.project.meshes.clear();
                ui.close();
            }
            ui.separator();
            if ui.button("Reconstruct 2.5D Mesh (OBJ)…").clicked() {
                if let Some(cloud) = self.project.tree.cloud(id)
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("Wavefront OBJ", &["obj"])
                        .set_file_name("surface.obj")
                        .save_file()
                {
                    let progress = Progress::new(1);
                    match crate::ops::mesh::reconstruct_25d_mesh(&cloud.data, 0.0, &progress)
                        .and_then(|m| {
                            crate::ops::mesh::save_obj(&path, &m).map(|()| m.triangles.len())
                        }) {
                        Ok(tris) => self.project.log_success(format!(
                            "Exported 2.5D mesh ({tris} triangles) to {}",
                            path.display()
                        )),
                        Err(e) => self.project.report("2.5D mesh export failed", &e),
                    }
                }
                ui.close();
            }
            if ui.button("Export DEM Heightmap (PNG)…").clicked() {
                self.export_dem_dialog(id, false);
                ui.close();
            }
            if ui.button("Export Hillshade (PNG)…").clicked() {
                self.export_dem_dialog(id, true);
                ui.close();
            }
            if ui.button("Export Contours (DXF)…").clicked() {
                if let Some(cloud) = self.project.tree.cloud(id)
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("DXF", &["dxf"])
                        .set_file_name("contours.dxf")
                        .save_file()
                {
                    match crate::ops::raster::build_dem(&cloud.data, 0.0).and_then(|dem| {
                        let interval = ((dem.max_z - dem.min_z) / 15.0).max(0.25);
                        let segs = crate::ops::raster::extract_contours(&dem, interval)?;
                        crate::ops::raster::export_contours_dxf(&segs, &path).map(|()| segs.len())
                    }) {
                        Ok(n) => self.project.log_success(format!(
                            "Exported {n} contour segments to {}",
                            path.display()
                        )),
                        Err(e) => self.project.report("Contour export failed", &e),
                    }
                }
                ui.close();
            }
        });
        ui.menu_button("Region growing", |ui| {
            ui.add(
                egui::Slider::new(&mut self.region.angle_threshold_deg, 1.0..=90.0).text("Angle °"),
            );
            ui.add(
                egui::Slider::new(&mut self.region.curvature_threshold, 0.0..=0.5)
                    .text("Curvature"),
            );
            ui.add(
                egui::Slider::new(&mut self.region.min_cluster_size, 1..=5_000).text("Min points"),
            );
            ui.add(egui::Slider::new(&mut self.region.k_neighbors, 4..=64).text("Neighbours"));
            ui.separator();
            if ui.button("Segment (Region attribute)").clicked() {
                let opts = self.region;
                self.spawn_region_grow(id, opts, false);
                ui.close();
            }
            if ui.button("Segment and split into clouds").clicked() {
                let opts = self.region;
                self.spawn_region_grow(id, opts, true);
                ui.close();
            }
        });
        ui.menu_button("Connected components", |ui| {
            ui.add(
                egui::Slider::new(&mut self.cluster.radius, 0.0..=10.0).text("Radius (0 = auto)"),
            );
            ui.add(
                egui::Slider::new(&mut self.cluster.min_cluster_size, 1..=5_000).text("Min points"),
            );
            ui.separator();
            if ui.button("Cluster (Cluster attribute)").clicked() {
                let opts = self.cluster;
                self.spawn_cluster(id, opts, false);
                ui.close();
            }
            if ui.button("Cluster and split into clouds").clicked() {
                let opts = self.cluster;
                self.spawn_cluster(id, opts, true);
                ui.close();
            }
        });
        ui.menu_button("Ground filter", |ui| {
            ui.add(
                egui::Slider::new(&mut self.ground.grid_size, 0.0..=10.0)
                    .text("Grid size (0 = auto)"),
            );
            ui.add(
                egui::Slider::new(&mut self.ground.max_height_diff, 0.05..=2.0)
                    .text("Height tol (m)"),
            );
            ui.add(
                egui::Slider::new(&mut self.ground.slope_threshold, 0.0..=1.5).text("Slope tol"),
            );
            ui.separator();
            if ui.button("Classify ground (ASPRS class 2)").clicked() {
                let opts = self.ground;
                self.spawn_ground_filter(id, opts, false);
                ui.close();
            }
            if ui.button("Split ground / non-ground").clicked() {
                let opts = self.ground;
                self.spawn_ground_filter(id, opts, true);
                ui.close();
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

    /// Segments a cloud with region growing in the background.
    ///
    /// Without `split` the labels land in a `Region` scalar field of the same
    /// cloud (an undoable in-place edit); with `split` every cluster becomes a
    /// child cloud in the database tree.
    fn spawn_region_grow(&mut self, id: u64, opts: RegionGrowOptions, split: bool) {
        let Some(cloud) = self.project.tree.cloud(id).cloned() else {
            return;
        };
        let title = if split {
            "Region growing (split)"
        } else {
            "Region growing"
        };
        self.project.tasks.spawn(title, move |progress| {
            progress.set_stage("segmenting");
            let result = region_grow::region_grow(&cloud.data, &opts, progress)?;
            progress.check()?;
            if result.cluster_count == 0 {
                return Err(crate::error::Error::invalid(
                    "no cluster reached the minimum point count",
                ));
            }
            if split {
                let mut out = Vec::with_capacity(result.cluster_count);
                for (label, indices) in result.clusters() {
                    let mut child = cloud.clone();
                    child.data = cloud.data.gather(&indices);
                    child.bounds = child.data.bounds();
                    child.scalar_fields.clear();
                    child.meta.name = format!("{} [region {label}]", cloud.meta.name);
                    child.touch();
                    out.push(child);
                }
                return Ok(JobOutcome::Clouds(out));
            }
            let mut out = cloud.clone();
            out.scalar_fields
                .retain(|field| field.name != region_grow::FIELD_NAME);
            out.scalar_fields
                .push(crate::cloud::ScalarField::from_values(
                    region_grow::FIELD_NAME,
                    result.region_values(),
                ));
            out.touch();
            Ok(JobOutcome::Replaced(Box::new(out)))
        });
        if !split {
            self.pending_field = Some((id, region_grow::FIELD_NAME));
        }
    }

    /// Clusters a cloud into Euclidean connected components in the background.
    fn spawn_cluster(&mut self, id: u64, opts: ClusterOptions, split: bool) {
        let Some(cloud) = self.project.tree.cloud(id).cloned() else {
            return;
        };
        let title = if split {
            "Connected components (split)"
        } else {
            "Connected components"
        };
        self.project.tasks.spawn(title, move |progress| {
            let result = cluster::euclidean_cluster(&cloud.data, &opts, progress)?;
            progress.check()?;
            if result.cluster_count == 0 {
                return Err(crate::error::Error::invalid(
                    "no cluster reached the minimum point count",
                ));
            }
            if split {
                let mut out = Vec::with_capacity(result.cluster_count);
                for (label, indices) in result.clusters() {
                    let mut child = cloud.clone();
                    child.data = cloud.data.gather(&indices);
                    child.bounds = child.data.bounds();
                    child.scalar_fields.clear();
                    child.meta.name = format!("{} [cluster {label}]", cloud.meta.name);
                    child.touch();
                    out.push(child);
                }
                return Ok(JobOutcome::Clouds(out));
            }
            let mut out = cloud.clone();
            out.scalar_fields
                .retain(|field| field.name != cluster::FIELD_NAME);
            out.scalar_fields
                .push(crate::cloud::ScalarField::from_values(
                    cluster::FIELD_NAME,
                    result.cluster_values(),
                ));
            out.touch();
            Ok(JobOutcome::Replaced(Box::new(out)))
        });
        if !split {
            self.pending_field = Some((id, cluster::FIELD_NAME));
        }
    }

    /// Classifies or splits ground vs. non-ground points in the background.
    fn spawn_ground_filter(&mut self, id: u64, opts: GroundFilterOptions, split: bool) {
        let Some(cloud) = self.project.tree.cloud(id).cloned() else {
            return;
        };
        let title = if split {
            "Ground filter (split)"
        } else {
            "Ground filter"
        };
        self.project.tasks.spawn(title, move |progress| {
            let result = ground::classify_ground(&cloud.data, &opts, progress)?;
            progress.check()?;
            if split {
                let mut out = Vec::new();
                let g_idx = result.ground_indices();
                if !g_idx.is_empty() {
                    let mut g = cloud.clone();
                    g.data = cloud.data.gather(&g_idx);
                    g.bounds = g.data.bounds();
                    g.meta.name = format!("{} [ground]", cloud.meta.name);
                    g.touch();
                    out.push(g);
                }
                let ng_idx = result.non_ground_indices();
                if !ng_idx.is_empty() {
                    let mut ng = cloud.clone();
                    ng.data = cloud.data.gather(&ng_idx);
                    ng.bounds = ng.data.bounds();
                    ng.meta.name = format!("{} [non-ground]", cloud.meta.name);
                    ng.touch();
                    out.push(ng);
                }
                return Ok(JobOutcome::Clouds(out));
            }
            let mut out = cloud.clone();
            out.data.classification = Some(
                result
                    .is_ground
                    .iter()
                    .map(|&g| {
                        if g {
                            ground::CLASS_GROUND
                        } else {
                            ground::CLASS_UNCLASSIFIED
                        }
                    })
                    .collect(),
            );
            out.scalar_fields
                .retain(|field| field.name != ground::FIELD_NAME);
            out.scalar_fields
                .push(crate::cloud::ScalarField::from_values(
                    ground::FIELD_NAME,
                    result.ground_values(),
                ));
            out.touch();
            Ok(JobOutcome::Replaced(Box::new(out)))
        });
        if !split {
            self.pending_field = Some((id, ground::FIELD_NAME));
        }
    }

    /// Turns a slice request from the properties panel into a background job.
    ///
    /// `SliceMode::Clip` copies the clipped slab into one new cloud;
    /// `SliceMode::Sweep` adds one cloud per slab along the chosen axis.
    fn spawn_slice(&mut self, id: u64, mode: crate::ops::slice::SliceMode) {
        let Some(cloud) = self.project.tree.cloud(id).cloned() else {
            return;
        };
        let sweep = self.project.slice;
        let slice_box = match mode {
            crate::ops::slice::SliceMode::Clip => {
                match crate::ops::slice::SliceBox::from_clip(&self.project.view.clip, &cloud.bounds)
                {
                    Some(slice) => Some(slice),
                    None => {
                        self.project
                            .log_warning("Enable the clip box first: there is no slab to extract");
                        return;
                    }
                }
            }
            crate::ops::slice::SliceMode::Sweep => None,
        };
        let title = match mode {
            crate::ops::slice::SliceMode::Clip => "Extract slice",
            crate::ops::slice::SliceMode::Sweep => "Slice sweep",
        };
        self.project.tasks.spawn(title, move |progress| {
            progress.set_stage("slicing");
            match slice_box {
                Some(slice) => {
                    let indices = crate::ops::slice::extract_slice(&cloud.data, &slice, progress)?;
                    if indices.is_empty() {
                        return Err(crate::error::Error::invalid("the clip box holds no points"));
                    }
                    let name = format!("{} [slice]", cloud.meta.name);
                    Ok(JobOutcome::Cloud(Box::new(
                        crate::ops::slice::cloud_from_indices(&cloud, name, &indices),
                    )))
                }
                None => {
                    let slabs = crate::ops::slice::multi_slice(
                        &cloud.data,
                        sweep.axis,
                        sweep.step,
                        sweep.thickness,
                        progress,
                    )?;
                    if slabs.is_empty() {
                        return Err(crate::error::Error::invalid(
                            "the sweep produced no non-empty slab",
                        ));
                    }
                    progress.set_total(slabs.len() as u64);
                    let mut out = Vec::with_capacity(slabs.len());
                    for (i, slab) in slabs.iter().enumerate() {
                        progress.check()?;
                        out.push(crate::ops::slice::slice_cloud(
                            &cloud,
                            slab,
                            format!("{} [slice {i:03}]", cloud.meta.name),
                        ));
                        progress.advance(1);
                    }
                    Ok(JobOutcome::Clouds(out))
                }
            }
        });
    }

    /// Colours a cloud by the scalar field its background job just produced.
    fn show_pending_field(&mut self) {
        let Some((id, field_name)) = self.pending_field else {
            return;
        };
        let Some(cloud) = self.project.tree.cloud(id) else {
            self.pending_field = None;
            return;
        };
        let Some(index) = cloud
            .scalar_fields
            .iter()
            .position(|field| field.name == field_name)
        else {
            return;
        };
        let field = &cloud.scalar_fields[index];
        let spec = RenderColorSpec::Scalar {
            attribute: ScalarAttribute::Field(index),
            map: ColorMap::Viridis,
            // Unassigned points are stored as -1 and must not stretch the ramp.
            min: field.min.max(0.0),
            max: field.max,
            clamp: true,
        };
        if let Some(slot) = self.project.tree.spec_mut(id) {
            *slot = spec;
        }
        self.pending_field = None;
    }

    /// Exports each frame of the current sequence to numbered PNGs in a chosen folder.
    fn export_sequence_frames(&mut self) {
        let mut dialog = rfd::FileDialog::new();
        if let Some(dir) = &self.last_dir {
            dialog = dialog.set_directory(dir);
        }
        let Some(folder) = dialog.pick_folder() else {
            return;
        };
        self.last_dir = Some(folder.clone());
        if !self.sequence.is_active() {
            self.sequence.start(&mut self.project);
        }
        let count = self.sequence.frames().len();
        if count < 2 {
            return;
        }
        let rect = self.viewport.dock.view_rect;
        let size = crate::ui::capture::clamp_size(rect.width(), rect.height());
        let was_playing = self.sequence.playing;
        self.sequence.playing = false;
        let mut saved = 0usize;
        for idx in 0..count {
            if idx > 0 {
                self.sequence.step(&mut self.project, 1);
            }
            let out_path = folder.join(format!("frame_{idx:04}.png"));
            match crate::ui::capture::save_viewport_png(&self.project, size, &out_path) {
                Ok(_) => saved += 1,
                Err(err) => {
                    self.project.report("Sequence export failed", &err);
                    break;
                }
            }
        }
        self.sequence.playing = was_playing;
        self.project.log_success(format!(
            "Exported {saved}/{count} sequence frames to {}",
            folder.display()
        ));
    }

    fn export_flight_frames(&mut self) {
        if self.flight.keyframes.len() < 2 {
            return;
        }
        let mut dialog = rfd::FileDialog::new();
        if let Some(dir) = &self.last_dir {
            dialog = dialog.set_directory(dir);
        }
        let Some(folder) = dialog.pick_folder() else {
            return;
        };
        self.last_dir = Some(folder.clone());
        let rect = self.viewport.dock.view_rect;
        let size = crate::ui::capture::clamp_size(rect.width(), rect.height());
        let total_frames = ((self.flight.duration_secs * 24.0).round() as usize).clamp(2, 1440);
        let saved_cam = self.project.camera.clone();
        let mut saved = 0usize;
        for idx in 0..total_frames {
            let u = idx as f32 / (total_frames - 1) as f32;
            if let Some(cam) = self.flight.sample_camera(u, &saved_cam) {
                self.project.camera = cam;
            }
            let out_path = folder.join(format!("flight_{idx:04}.png"));
            match crate::ui::capture::save_viewport_png(&self.project, size, &out_path) {
                Ok(_) => saved += 1,
                Err(err) => {
                    self.project.report("Flight export failed", &err);
                    break;
                }
            }
        }
        self.project.camera = saved_cam;
        self.project.log_success(format!(
            "Exported {saved}/{total_frames} flight frames to {}",
            folder.display()
        ));
    }

    fn export_sequence_gif(&mut self) {
        let mut dialog = rfd::FileDialog::new()
            .add_filter("GIF", &["gif"])
            .set_file_name("sequence.gif");
        if let Some(dir) = &self.last_dir {
            dialog = dialog.set_directory(dir);
        }
        let Some(path) = dialog.save_file() else {
            return;
        };
        if !self.sequence.is_active() {
            self.sequence.start(&mut self.project);
        }
        let count = self.sequence.frames().len();
        if count < 2 {
            return;
        }
        let rect = self.viewport.dock.view_rect;
        let size = crate::ui::capture::clamp_size(rect.width(), rect.height());
        let was_playing = self.sequence.playing;
        self.sequence.playing = false;
        let mut frames = Vec::with_capacity(count);
        for idx in 0..count {
            if idx > 0 {
                self.sequence.step(&mut self.project, 1);
            }
            match crate::ui::capture::render_viewport_rgba(&self.project, size) {
                Ok((w, h, rgba, _)) => frames.push((w, h, rgba)),
                Err(err) => {
                    self.project.report("Sequence GIF failed", &err);
                    self.sequence.playing = was_playing;
                    return;
                }
            }
        }
        self.sequence.playing = was_playing;
        match crate::ui::capture::save_gif(&frames, self.sequence.fps, &path) {
            Ok(()) => self.project.log_success(format!(
                "Exported {} frames to {}",
                frames.len(),
                path.display()
            )),
            Err(err) => self.project.report("Sequence GIF failed", &err),
        }
    }

    fn export_flight_gif(&mut self) {
        if self.flight.keyframes.len() < 2 {
            return;
        }
        let mut dialog = rfd::FileDialog::new()
            .add_filter("GIF", &["gif"])
            .set_file_name("flight.gif");
        if let Some(dir) = &self.last_dir {
            dialog = dialog.set_directory(dir);
        }
        let Some(path) = dialog.save_file() else {
            return;
        };
        let rect = self.viewport.dock.view_rect;
        let size = crate::ui::capture::clamp_size(rect.width(), rect.height());
        let fps = 15.0;
        let total_frames = ((self.flight.duration_secs * fps).round() as usize).clamp(2, 300);
        let saved_cam = self.project.camera.clone();
        let mut frames = Vec::with_capacity(total_frames);
        for idx in 0..total_frames {
            let u = idx as f32 / (total_frames - 1) as f32;
            if let Some(cam) = self.flight.sample_camera(u, &saved_cam) {
                self.project.camera = cam;
            }
            match crate::ui::capture::render_viewport_rgba(&self.project, size) {
                Ok((w, h, rgba, _)) => frames.push((w, h, rgba)),
                Err(err) => {
                    self.project.camera = saved_cam;
                    self.project.report("Flight GIF failed", &err);
                    return;
                }
            }
        }
        self.project.camera = saved_cam;
        match crate::ui::capture::save_gif(&frames, fps, &path) {
            Ok(()) => self.project.log_success(format!(
                "Exported {} frames to {}",
                frames.len(),
                path.display()
            )),
            Err(err) => self.project.report("Flight GIF failed", &err),
        }
    }

    fn export_dem_dialog(&mut self, id: u64, hillshade: bool) {
        let Some(cloud) = self.project.tree.cloud(id) else {
            return;
        };
        let default_name = if hillshade {
            "hillshade.png"
        } else {
            "dem.png"
        };
        let Some(path) = rfd::FileDialog::new()
            .add_filter("PNG", &["png"])
            .set_file_name(default_name)
            .save_file()
        else {
            return;
        };
        match crate::ops::raster::build_dem(&cloud.data, 0.0)
            .and_then(|dem| crate::ops::raster::export_dem_png(&dem, &path, hillshade))
        {
            Ok(()) => self
                .project
                .log_success(format!("Exported raster to {}", path.display())),
            Err(e) => self.project.report("Raster export failed", &e),
        }
    }

    fn spawn_m3c2(&mut self, a: u64, b: u64) {
        let (Some(ref_cloud), Some(cmp_cloud)) = (
            self.project.tree.cloud(a).cloned(),
            self.project.tree.cloud(b).cloned(),
        ) else {
            return;
        };
        self.project.tasks.spawn("M3C2 change", move |progress| {
            let res = m3c2::m3c2_distance(
                &ref_cloud.data,
                &cmp_cloud.data,
                &M3c2Options::default(),
                progress,
            )?;
            let mut out = ref_cloud.clone();
            out.scalar_fields
                .retain(|f| f.name != m3c2::FIELD_DIST && f.name != m3c2::FIELD_UNCERTAINTY);
            out.scalar_fields
                .push(crate::cloud::ScalarField::from_values(
                    m3c2::FIELD_DIST,
                    res.finite_distances(),
                ));
            out.scalar_fields
                .push(crate::cloud::ScalarField::from_values(
                    m3c2::FIELD_UNCERTAINTY,
                    res.finite_uncertainty(),
                ));
            out.touch();
            Ok(JobOutcome::Replaced(Box::new(out)))
        });
        self.pending_field = Some((a, m3c2::FIELD_DIST));
    }

    fn spawn_c2m_cloud(&mut self, a: u64, b: u64) {
        let (Some(cloud), Some(ref_cloud)) = (
            self.project.tree.cloud(a).cloned(),
            self.project.tree.cloud(b).cloned(),
        ) else {
            return;
        };
        self.project.tasks.spawn("C2M distance", move |progress| {
            let mesh = crate::ops::mesh::reconstruct_25d_mesh(&ref_cloud.data, 0.0, progress)?;
            let dists = crate::ops::mesh::c2m_distance(&cloud.data, &mesh, true, progress)?;
            let mut out = cloud.clone();
            out.scalar_fields
                .retain(|f| f.name != crate::ops::mesh::FIELD_C2M);
            out.scalar_fields
                .push(crate::cloud::ScalarField::from_values(
                    crate::ops::mesh::FIELD_C2M,
                    dists,
                ));
            out.touch();
            Ok(JobOutcome::Replaced(Box::new(out)))
        });
        self.pending_field = Some((a, crate::ops::mesh::FIELD_C2M));
    }

    fn spawn_c2m_file(&mut self, a: u64, mesh_path: std::path::PathBuf) {
        let Some(cloud) = self.project.tree.cloud(a).cloned() else {
            return;
        };
        self.project.tasks.spawn("C2M distance", move |progress| {
            let mesh = crate::ops::mesh::load_mesh(&mesh_path)?;
            let dists = crate::ops::mesh::c2m_distance(&cloud.data, &mesh, true, progress)?;
            let mut out = cloud.clone();
            out.scalar_fields
                .retain(|f| f.name != crate::ops::mesh::FIELD_C2M);
            out.scalar_fields
                .push(crate::cloud::ScalarField::from_values(
                    crate::ops::mesh::FIELD_C2M,
                    dists,
                ));
            out.touch();
            Ok(JobOutcome::Replaced(Box::new(out)))
        });
        self.pending_field = Some((a, crate::ops::mesh::FIELD_C2M));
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
                        self.open_path(path);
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
                    self.recent.record(&path);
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
            if pressed(egui::Key::F1) {
                self.show_shortcuts = !self.show_shortcuts;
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
            self.show_shortcuts = false;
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

impl eframe::App for GnistaApp {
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
