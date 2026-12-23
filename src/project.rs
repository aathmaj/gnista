//! The open project: database tree, undo history, background jobs, console log
//! and measurements.
//!
//! Panels only *describe* what the user asked for; every state change goes
//! through this file so the same operations are reachable from the menus, the
//! keyboard shortcuts and the CLI, and so each one is undoable or cancellable
//! in exactly one place.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::cloud::{Cloud, CloudData, DbItem, DbTree, RenderColorSpec, ScalarStats};
use crate::error::Error;
use crate::formats::{ImportOptions, PointFormat};
use crate::job::{JobId, JobOutcome, JobState, TaskManager};
use crate::octree::DEFAULT_VOXEL_POINTS;
use crate::ops::history::{AddCloud, History};
use crate::ops::measure::{Angle, Polyline, Segment};
use crate::ops::slice::{SliceMode, SliceSweep};
use crate::render::Camera;
use crate::render::scene::{VRAM_BUDGET_DEFAULT, VRAM_BUDGET_MAX, VRAM_BUDGET_MIN, ViewSettings};
use crate::scene::SceneCloud;

/// Severity of a console entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogLevel {
    Info,
    Success,
    Warning,
    Error,
}

/// One line of the operation log.
#[derive(Clone, Debug)]
pub struct ConsoleEntry {
    pub level: LogLevel,
    pub text: String,
    pub seconds: f64,
}

/// Modal error notification; shown as an `egui::Window` with an OK button.
#[derive(Clone, Debug)]
pub struct Notice {
    pub title: String,
    pub body: String,
}

/// Maximum number of console lines kept in memory.
pub const CONSOLE_CAPACITY: usize = 2_000;

/// Side-by-side dual-viewport comparison state (synchronized cameras).
#[derive(Clone, Copy, Debug)]
pub struct SplitCompare {
    pub enabled: bool,
    pub left_id: Option<u64>,
    pub right_id: Option<u64>,
    /// Horizontal split position in `0.08..=0.92`.
    pub divider: f32,
}

impl Default for SplitCompare {
    fn default() -> Self {
        Self {
            enabled: false,
            left_id: None,
            right_id: None,
            divider: 0.5,
        }
    }
}

/// Attributes of a picked or hovered point in the 3D viewport.
#[derive(Clone, Debug)]
pub struct PickedPoint {
    pub cloud_id: u64,
    pub cloud_name: String,
    pub index: usize,
    pub pos: [f64; 3],
    pub rgb: Option<[u8; 3]>,
    pub intensity: Option<f32>,
    pub classification: Option<(u8, String)>,
    pub scalar: Option<(String, f32)>,
}

/// Everything a panel can read or change.
pub struct Project {
    pub tree: DbTree,
    pub history: History,
    pub tasks: TaskManager,
    /// Resident clouds with their spatial index, keyed at insertion.
    pub scenes: Vec<SceneCloud>,
    pub log: VecDeque<ConsoleEntry>,
    pub notices: Vec<Notice>,
    /// Measurement tools: segments, polylines and angles.
    pub measurements: Measurements,
    pub camera: Camera,
    pub view: ViewSettings,
    /// VRAM budget for the chunk cache, in bytes.
    pub vram_budget: u64,
    /// Cursor position under the mouse in the viewport, in `f64` world units.
    pub cursor: Option<[f64; 3]>,
    /// Detailed attributes of the point currently under the cursor.
    pub picked_point: Option<PickedPoint>,
    /// Last command run, used for status-bar hints and repeat actions.
    pub last_status: String,
    /// Points per octree leaf chunk for new imports.
    pub voxel_points: usize,
    /// Options used by the ASCII import dialog.
    pub import_options: ImportOptions,
    /// Random seed source for subsampling.
    pub seed: u64,
    /// Multi-slice settings edited in the properties panel.
    pub slice: SliceSweep,
    /// Slice extraction a panel asked for; the app drains it into a job.
    pub slice_request: Option<(u64, SliceMode)>,
    /// Dual-viewport side-by-side comparison mode.
    pub split_compare: SplitCompare,
    /// 3D triangle mesh overlays (`(name, mesh, visible)`).
    pub meshes: Vec<(String, crate::ops::mesh::TriangleMesh, bool)>,
    dirty: bool,
}

impl Default for Project {
    fn default() -> Self {
        Self::new()
    }
}

impl Project {
    pub fn new() -> Self {
        let mut project = Self {
            tree: DbTree::default(),
            history: History::new(64),
            tasks: TaskManager::new(),
            scenes: Vec::new(),
            log: VecDeque::new(),
            notices: Vec::new(),
            measurements: Measurements::default(),
            camera: Camera::default(),
            view: ViewSettings::default(),
            vram_budget: VRAM_BUDGET_DEFAULT,
            cursor: None,
            picked_point: None,
            last_status: "Ready".to_string(),
            voxel_points: DEFAULT_VOXEL_POINTS,
            import_options: ImportOptions::default(),
            seed: 0x5eed,
            slice: SliceSweep::default(),
            slice_request: None,
            split_compare: SplitCompare::default(),
            meshes: Vec::new(),
            dirty: false,
        };
        project.view.point_budget = 50_000_000;
        project.log_info(format!("{} {} ready", crate::APP_NAME, crate::APP_VERSION));
        project
    }

    // -----------------------------------------------------------------
    // Console log
    // -----------------------------------------------------------------

    pub fn log(&mut self, level: LogLevel, text: impl Into<String>) {
        if self.log.len() >= CONSOLE_CAPACITY {
            self.log.pop_front();
        }
        self.log.push_back(ConsoleEntry {
            level,
            text: text.into(),
            seconds: now_seconds(),
        });
    }

    pub fn log_info(&mut self, text: impl Into<String>) {
        self.log(LogLevel::Info, text);
    }

    pub fn log_success(&mut self, text: impl Into<String>) {
        self.log(LogLevel::Success, text);
    }

    pub fn log_warning(&mut self, text: impl Into<String>) {
        self.log(LogLevel::Warning, text);
    }

    /// Logs the error and raises a modal notice.
    pub fn report(&mut self, title: impl Into<String>, err: &Error) {
        let title = title.into();
        let text = err.to_string();
        self.log(LogLevel::Error, format!("{title}: {text}"));
        self.notices.push(Notice { title, body: text });
    }

    pub fn notify(&mut self, title: impl Into<String>, body: impl Into<String>) {
        self.notices.push(Notice {
            title: title.into(),
            body: body.into(),
        });
    }

    pub fn dismiss_notice(&mut self, index: usize) {
        if index < self.notices.len() {
            self.notices.remove(index);
        }
    }

    // -----------------------------------------------------------------
    // Clouds
    // -----------------------------------------------------------------

    pub fn scene(&self, id: u64) -> Option<&SceneCloud> {
        self.scenes.iter().find(|s| s.cloud.id == id)
    }

    pub fn scene_mut(&mut self, id: u64) -> Option<&mut SceneCloud> {
        self.scenes.iter_mut().find(|s| s.cloud.id == id)
    }

    /// Selected cloud id when exactly one cloud is selected.
    pub fn active_cloud(&self) -> Option<u64> {
        let ids = self.tree.selected_ids();
        if ids.len() == 1 { Some(ids[0]) } else { None }
    }

    /// The cloud the properties panel and the edit tools act on: the single
    /// selection, or the first selected cloud of a multi-selection.
    pub fn primary_cloud(&self) -> Option<u64> {
        self.tree.selected_ids().into_iter().next()
    }

    pub fn color_spec(&self, id: u64) -> Option<RenderColorSpec> {
        self.tree
            .roots
            .iter()
            .find_map(|item| spec_of(item, id))
            .cloned()
    }

    /// Changes the GPU cache size, clamped to what the renderer can hold.
    ///
    /// The viewport rebuilds its renderer when the budget changes, so the new
    /// value takes effect on the next frame without dropping the clouds.
    pub fn set_vram_budget(&mut self, bytes: u64) {
        let clamped = bytes.clamp(VRAM_BUDGET_MIN, VRAM_BUDGET_MAX);
        if clamped == self.vram_budget {
            return;
        }
        self.vram_budget = clamped;
        self.view.point_budget = (clamped / 16).max(1_000);
        self.log_info(format!(
            "VRAM budget set to {} M points",
            clamped / (1_000_000 * 16)
        ));
    }

    /// Changes the display opacity of a cloud (`0.0..=1.0`).
    ///
    /// Purely visual: the geometry revision is left alone, so neither the
    /// octree nor the GPU vertex buffers are rebuilt — only the blend pass the
    /// cloud lands in changes.
    pub fn set_opacity(&mut self, id: u64, opacity: f32) {
        let value = opacity.clamp(0.0, 1.0);
        let mut changed = false;
        if let Some(cloud) = self.tree.cloud_mut(id)
            && cloud.meta.opacity != value
        {
            cloud.meta.opacity = value;
            changed = true;
        }
        if let Some(scene) = self.scene_mut(id) {
            scene.cloud.meta.opacity = value;
        }
        if changed {
            self.dirty = true;
        }
    }

    /// Removes a cloud from the tree and from the resident set.
    pub fn drop_cloud(&mut self, id: u64) {
        self.scenes.retain(|s| s.cloud.id != id);
        let _ = self.tree.remove_cloud(id);
        self.dirty = true;
    }

    /// Inserts a cloud into the tree, indexes it and selects it.
    pub fn insert_cloud(&mut self, cloud: Cloud, voxel_points: usize) -> u64 {
        let id = cloud.id;
        let spec = RenderColorSpec::Rgb;
        self.tree.push_cloud(cloud.clone(), spec);
        self.scenes.retain(|s| s.cloud.id != id);
        self.scenes
            .push(SceneCloud::with_voxel_points(cloud, voxel_points));
        self.tree.select_only(id);
        self.dirty = true;
        id
    }

    /// Re-indexes a cloud after its geometry changed.
    pub fn touch_cloud(&mut self, id: u64) {
        let voxel = self.voxel_points;
        if let Some(scene) = self.scene_mut(id) {
            scene.rebuild(voxel);
        }
        self.dirty = true;
    }

    /// Total points across every cloud in the tree.
    pub fn total_points(&self) -> u64 {
        self.tree.total_points()
    }

    /// Points drawn by the last frame, fed by the viewport.
    pub fn visible_points(&self) -> u64 {
        self.tree
            .iter_clouds()
            .into_iter()
            .filter(|c| self.tree.is_visible(c.id))
            .map(|c| c.len() as u64)
            .sum()
    }

    // -----------------------------------------------------------------
    // Undo / redo
    // -----------------------------------------------------------------

    pub fn undo(&mut self) {
        if let Some(label) = self.history.undo(&mut self.tree) {
            self.log_info(format!("Undo: {label}"));
            self.sync_scenes();
        }
    }

    pub fn redo(&mut self) {
        if let Some(label) = self.history.redo(&mut self.tree) {
            self.log_info(format!("Redo: {label}"));
            self.sync_scenes();
        }
    }

    /// Drops the resident scenes of clouds that no longer exist and re-indexes
    /// the ones whose revision moved (undo of an edit).
    pub fn sync_scenes(&mut self) {
        let live = self.tree.iter_clouds();
        let mut ids: Vec<u64> = Vec::with_capacity(live.len());
        let mut revisions: Vec<(u64, u64)> = Vec::with_capacity(live.len());
        for c in &live {
            ids.push(c.id);
            revisions.push((c.id, c.revision));
        }
        self.scenes.retain(|s| ids.contains(&s.cloud.id));
        for c in live {
            match self.scenes.iter_mut().find(|s| s.cloud.id == c.id) {
                Some(s) => {
                    if s.cloud.revision != c.revision {
                        s.cloud = c.clone();
                        let voxel = self.voxel_points;
                        s.rebuild(voxel);
                    }
                }
                None => {
                    let voxel = self.voxel_points;
                    self.scenes
                        .push(SceneCloud::with_voxel_points(c.clone(), voxel));
                }
            }
        }
        let _ = revisions;
    }

    // -----------------------------------------------------------------
    // Jobs
    // -----------------------------------------------------------------

    /// Collects finished background jobs and applies their results.
    pub fn poll_jobs(&mut self) {
        let results = self.tasks.poll();
        for (id, result) in results {
            let title = self
                .tasks
                .jobs()
                .iter()
                .find(|j| j.id == id)
                .map(|j| j.title.clone())
                .unwrap_or_default();
            match result {
                Ok(JobOutcome::Cloud(cloud)) => {
                    let name = cloud.meta.name.clone();
                    let n = cloud.len();
                    let id = self.next_cloud_id();
                    let mut cloud = *cloud;
                    cloud.id = id;
                    let voxel = self.voxel_points;
                    self.insert_cloud(cloud, voxel);
                    let inserted = self.tree.cloud(id).cloned().unwrap_or_else(|| {
                        Cloud::new_in_memory(id, name.clone(), CloudData::new())
                    });
                    let spec = self.color_spec(id).unwrap_or(RenderColorSpec::Rgb);
                    self.history.push(Box::new(AddCloud::new(inserted, spec)));
                    self.dirty = true;
                    self.log_success(format!("{title}: added {name} ({n} points)"));
                }
                Ok(JobOutcome::Clouds(clouds)) => {
                    let added = clouds.len();
                    let labels: Vec<String> = clouds.iter().map(|c| c.meta.name.clone()).collect();
                    for cloud in clouds {
                        let id = self.next_cloud_id();
                        let mut cloud = cloud;
                        cloud.id = id;
                        let voxel = self.voxel_points;
                        self.insert_cloud(cloud, voxel);
                    }
                    self.log_success(format!("{title}: {added} clouds {labels:?}"));
                }
                Ok(JobOutcome::Replaced(cloud)) => {
                    let id = cloud.id;
                    let after = *cloud;
                    if let Some(slot) = self.tree.cloud_mut(id) {
                        let before = slot.clone();
                        *slot = after.clone();
                        self.history
                            .push(Box::new(crate::ops::history::ReplaceCloudData {
                                before,
                                after,
                            }));
                    }
                    self.touch_cloud(id);
                    self.log_success(format!("{title}: cloud #{id} updated"));
                }
                Ok(JobOutcome::Selection { cloud, mask }) => {
                    if let Some(slot) = self.tree.cloud_mut(cloud) {
                        slot.selection = Some(mask);
                    }
                    self.log_success(format!("{title}: selection updated"));
                }
                Ok(JobOutcome::Report(text)) => self.log_success(text),
                Ok(JobOutcome::None) => self.log_success(format!("{title}: done")),
                Err(Error::Cancelled) => self.log_warning(format!("{title}: cancelled")),
                Err(e) => self.report(title, &e),
            }
        }
        self.tasks.prune(std::time::Duration::from_secs(20));
    }

    /// Cancels every running job.
    pub fn cancel_jobs(&mut self) {
        self.tasks.cancel_all();
    }

    pub fn running_jobs(&self) -> Vec<(JobId, String, Arc<crate::job::Progress>, JobState)> {
        self.tasks
            .running()
            .map(|j| (j.id, j.title.clone(), Arc::clone(&j.progress), j.state))
            .collect()
    }

    pub fn next_cloud_id(&mut self) -> u64 {
        self.tree.next_cloud_id()
    }

    // -----------------------------------------------------------------
    // Import / export
    // -----------------------------------------------------------------

    /// Starts importing a file on a worker thread.
    pub fn import(&mut self, path: PathBuf) {
        let Some(format) = PointFormat::from_path(&path) else {
            let err = Error::UnsupportedFormat {
                path: path.clone(),
                detail: "unknown extension; supported: las, laz, copc.laz, e57, ply, csv, xyz, txt"
                    .to_string(),
            };
            self.report("Import", &err);
            return;
        };
        let name = file_stem(&path);
        let options = self.import_options.clone();
        let title = format!("Import {}", name);
        self.log_info(format!("Importing {} ({})", path.display(), format.name()));
        self.tasks.spawn(title, move |progress| {
            progress.set_stage("reading file");
            crate::io::import_file(&path, &name, &options, progress)
        });
    }

    /// Exports the given clouds to `path`, choosing the writer by extension.
    pub fn export(&mut self, ids: &[u64], path: PathBuf) {
        let mut clouds: Vec<Cloud> = Vec::new();
        for id in ids {
            match self.scene(*id) {
                Some(s) => clouds.push(s.cloud.clone()),
                None => continue,
            }
        }
        if clouds.is_empty() {
            self.log_warning("Nothing selected to export");
            return;
        }
        let title = format!(
            "Export {}",
            path.file_name().and_then(|f| f.to_str()).unwrap_or("file")
        );
        self.tasks.spawn(title, move |progress| {
            crate::io::export_clouds(&path, &clouds, progress)?;
            Ok(JobOutcome::None)
        });
    }

    // -----------------------------------------------------------------
    // Scalar inspection
    // -----------------------------------------------------------------

    /// Statistics of an attribute of a cloud, used by the inspector and the
    /// ramp editor.
    pub fn scalar_stats(
        &self,
        id: u64,
        attribute: &crate::cloud::ScalarAttribute,
    ) -> Option<ScalarStats> {
        let scene = self.scene(id)?;
        Some(crate::cloud::stats_for(&scene.cloud, attribute))
    }

    // -----------------------------------------------------------------
    // Camera helpers
    // -----------------------------------------------------------------

    /// Frames the selected clouds (or everything when nothing is selected).
    pub fn zoom_to_selection(&mut self) {
        let ids = {
            let sel = self.tree.selected_ids();
            if sel.is_empty() { self.tree.ids() } else { sel }
        };
        let mut acc: Option<crate::cloud::Aabb> = None;
        for id in ids {
            if let Some(s) = self.scene(id) {
                match &mut acc {
                    Some(b) => b.extend_box(s.bounds()),
                    None => acc = Some(*s.bounds()),
                }
            }
        }
        match acc {
            Some(b) => {
                self.camera.frame_box(b.min, b.max);
                self.view.clip.fit(&b);
                self.last_status = format!("Framed {} clouds", self.scenes.len());
            }
            None => self.log_warning("No cloud loaded to frame"),
        }
    }

    pub fn set_dirty(&mut self, dirty: bool) {
        self.dirty = dirty;
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }
}

/// The active measurement tools.
#[derive(Clone, Debug, Default)]
pub struct Measurements {
    pub segments: Vec<Segment>,
    pub polylines: Vec<Polyline>,
    pub angles: Vec<Angle>,
    /// Two picks waiting for the third one (angle tool).
    pub pending: Vec<[f64; 3]>,
}

impl Measurements {
    pub fn clear(&mut self) {
        self.segments.clear();
        self.polylines.clear();
        self.angles.clear();
        self.pending.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.segments.is_empty() && self.polylines.is_empty() && self.angles.is_empty()
    }

    /// Points used by the current tool; the third click closes an angle.
    pub fn push_pick(&mut self, p: [f64; 3], tool: MeasureTool) {
        match tool {
            MeasureTool::Segment => self.pending.push(p),
            MeasureTool::Angle => self.pending.push(p),
            _ => return,
        }
        if self.pending.len() >= 2 && tool == MeasureTool::Segment {
            let (a, b) = (self.pending[0], self.pending[1]);
            self.segments.push(Segment::new(a, b));
            self.pending.clear();
        } else if self.pending.len() >= 3 && tool == MeasureTool::Angle {
            self.angles.push(Angle::new(
                self.pending[0],
                self.pending[1],
                self.pending[2],
            ));
            self.pending.clear();
        }
    }
}

/// Measurement tools selectable in the toolbar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeasureTool {
    Point,
    Segment,
    Polyline,
    Angle,
    Volume,
}

impl MeasureTool {
    pub fn label(&self) -> &'static str {
        match self {
            MeasureTool::Point => "Pick point",
            MeasureTool::Segment => "Distance (2 points)",
            MeasureTool::Polyline => "Polyline",
            MeasureTool::Angle => "Angle (3 points)",
            MeasureTool::Volume => "2.5D volume",
        }
    }
}

fn now_seconds() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn spec_of(item: &DbItem, id: u64) -> Option<&RenderColorSpec> {
    match item {
        DbItem::Folder { children, .. } => children.iter().find_map(|c| spec_of(c, id)),
        DbItem::Cloud { cloud, color_spec } => (cloud.id == id).then_some(color_spec),
    }
}

fn file_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("cloud")
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::history::{Command, RemoveCloud};

    fn sample(project: &mut Project, name: &str) -> u64 {
        let id = project.next_cloud_id();
        let mut d = CloudData::new();
        d.push_point([1.0, 2.0, 3.0]);
        project.insert_cloud(Cloud::new_in_memory(id, name, d), 100)
    }

    #[test]
    fn inserted_cloud_is_selected_and_indexed() {
        let mut p = Project::new();
        let id = sample(&mut p, "a");
        assert_eq!(p.primary_cloud(), Some(id));
        assert_eq!(p.scene(id).map(|s| s.len()), Some(1));
        assert_eq!(p.total_points(), 1);
    }

    #[test]
    fn undo_restores_deleted_cloud() {
        let mut p = Project::new();
        let id = sample(&mut p, "a");
        let mut cmd = RemoveCloud::new(id);
        cmd.redo(&mut p.tree);
        p.scenes.retain(|s| s.cloud.id != id);
        assert!(p.scene(id).is_none());
        p.history.push(Box::new(cmd));
        p.undo();
        assert!(p.tree.cloud(id).is_some());
        // The resident scene is rebuilt from the tree on the next sync.
        p.sync_scenes();
        assert!(p.scene(id).is_some());
    }

    #[test]
    fn console_is_bounded() {
        let mut p = Project::new();
        for i in 0..(CONSOLE_CAPACITY + 50) {
            p.log_info(format!("line {i}"));
        }
        assert_eq!(p.log.len(), CONSOLE_CAPACITY);
    }

    #[test]
    fn unsupported_extension_reports_notice() {
        let mut p = Project::new();
        p.import(PathBuf::from("scan.obj"));
        assert_eq!(p.notices.len(), 1);
    }
}
