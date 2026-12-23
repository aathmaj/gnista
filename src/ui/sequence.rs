//! Frame-by-frame playback of sibling clouds.
//!
//! A sequence is just a list of clouds played as an animation: the current
//! frame stays visible while the other frames are hidden. Visibility is a view
//! setting, so toggling playback never touches the undo history — stopping
//! restores exactly the checkboxes the clouds had before.

use egui::{RichText, Ui};

use crate::cloud::{DbItem, DbTree};
use crate::project::Project;

/// Slowest and fastest playback rate.
pub const MIN_FPS: f32 = 1.0;
/// Fastest playback rate.
pub const MAX_FPS: f32 = 30.0;

#[derive(Clone, Debug)]
pub struct Sequence {
    /// Whether the sequence bar is shown, toggled from the View menu.
    pub show: bool,
    pub fps: f32,
    pub looping: bool,
    pub playing: bool,
    /// Frames captured when playback started, in tree order.
    frames: Vec<u64>,
    /// Index of the visible frame.
    index: usize,
    /// Visibility of each frame before playback started.
    restore: Vec<(u64, bool)>,
    /// Seconds accumulated since the last frame step.
    clock: f32,
    /// Set when the user clicks "Export PNGs"; drained by the app shell.
    pub export_requested: bool,
    /// Set when the user clicks "Export GIF"; drained by the app shell.
    pub export_gif_requested: bool,
}

impl Default for Sequence {
    fn default() -> Self {
        Self {
            show: true,
            fps: 8.0,
            looping: true,
            playing: false,
            frames: Vec::new(),
            index: 0,
            restore: Vec::new(),
            clock: 0.0,
            export_requested: false,
            export_gif_requested: false,
        }
    }
}

impl Sequence {
    /// True while a sequence owns the visibility of its clouds.
    pub fn is_active(&self) -> bool {
        !self.frames.is_empty()
    }

    pub fn frames(&self) -> &[u64] {
        &self.frames
    }

    pub fn current(&self) -> Option<u64> {
        self.frames.get(self.index).copied()
    }

    /// Starts playback over the clouds [`candidates`] picks.
    pub fn start(&mut self, project: &mut Project) {
        let frames = candidates(&project.tree);
        if frames.len() < 2 {
            project.log_warning("Sequence needs at least two visible sibling clouds");
            return;
        }
        self.stop(project);
        self.restore = frames
            .iter()
            .map(|id| (*id, project.tree.is_visible(*id)))
            .collect();
        self.frames = frames;
        self.index = 0;
        self.clock = 0.0;
        self.playing = true;
        self.apply(project);
        project.log_info(format!(
            "Sequence: {} frames at {} fps",
            self.frames.len(),
            self.fps.round()
        ));
    }

    /// Leaves playback and restores the visibility the frames had before.
    pub fn stop(&mut self, project: &mut Project) {
        for (id, visible) in std::mem::take(&mut self.restore) {
            project.tree.set_visible(id, visible);
        }
        self.frames.clear();
        self.index = 0;
        self.clock = 0.0;
        self.playing = false;
    }

    /// Shows the current frame and hides the rest.
    fn apply(&mut self, project: &mut Project) {
        let tree = &project.tree;
        self.frames.retain(|id| tree.cloud(*id).is_some());
        if self.index >= self.frames.len() {
            self.index = self.frames.len().saturating_sub(1);
        }
        let current = self.current();
        for id in self.frames.clone() {
            project.tree.set_visible(id, current == Some(id));
        }
        if let Some(id) = current {
            project.tree.select_only(id);
        }
    }

    /// Steps `delta` frames, wrapping when looping and clamping when not.
    pub fn step(&mut self, project: &mut Project, delta: isize) {
        if self.frames.len() < 2 {
            return;
        }
        let len = self.frames.len() as isize;
        let next = self.index as isize + delta;
        self.index = if self.looping {
            next.rem_euclid(len) as usize
        } else {
            next.clamp(0, len - 1) as usize
        };
        self.clock = 0.0;
        self.apply(project);
    }

    /// Advances playback by `dt` seconds.
    pub fn tick(&mut self, project: &mut Project, dt: f32) {
        if !self.playing || self.frames.len() < 2 {
            return;
        }
        let frame_time = 1.0 / self.fps.clamp(MIN_FPS, MAX_FPS);
        self.clock += dt.max(0.0);
        while self.clock >= frame_time {
            self.clock -= frame_time;
            if self.index + 1 >= self.frames.len() {
                if !self.looping {
                    self.playing = false;
                    self.clock = 0.0;
                    break;
                }
                self.index = 0;
            } else {
                self.index += 1;
            }
            self.apply(project);
        }
    }

    /// The sequence bar: transport controls, loop, rate and the frame label.
    pub fn ui(&mut self, ui: &mut Ui, project: &mut Project) {
        let available = candidates(&project.tree);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Sequence").strong());
            if self.is_active() {
                if ui.button("⏮").on_hover_text("Previous frame").clicked() {
                    self.step(project, -1);
                }
                let play = if self.playing { "⏸" } else { "▶" };
                if ui.button(play).on_hover_text("Play / pause").clicked() {
                    self.playing = !self.playing;
                    ui.ctx().request_repaint();
                }
                if ui.button("⏭").on_hover_text("Next frame").clicked() {
                    self.step(project, 1);
                }
                if ui
                    .button("⏹")
                    .on_hover_text("Stop and restore the frame visibility")
                    .clicked()
                {
                    self.stop(project);
                }
                ui.separator();
            } else if available.len() >= 2 {
                if ui
                    .button("▶")
                    .on_hover_text("Play the sibling clouds of the selection as frames")
                    .clicked()
                {
                    self.start(project);
                }
                ui.label(
                    RichText::new(format!("{} frames", available.len()))
                        .weak()
                        .small(),
                );
                ui.separator();
            } else {
                ui.label(
                    RichText::new("Select two or more sibling clouds to play them as frames")
                        .weak()
                        .small(),
                );
                ui.separator();
            }
            ui.checkbox(&mut self.looping, "Loop");
            ui.add(
                egui::Slider::new(&mut self.fps, MIN_FPS..=MAX_FPS)
                    .text("FPS")
                    .fixed_decimals(0),
            );
            if self.is_active() {
                let name = self
                    .current()
                    .and_then(|id| project.tree.cloud(id))
                    .map(|cloud| cloud.meta.name.clone())
                    .unwrap_or_default();
                ui.separator();
                ui.label(
                    RichText::new(format!(
                        "{} / {}  {name}",
                        self.index + 1,
                        self.frames.len()
                    ))
                    .monospace(),
                );
                if self.playing {
                    ui.ctx()
                        .request_repaint_after(std::time::Duration::from_secs_f32(
                            1.0 / self.fps.clamp(MIN_FPS, MAX_FPS),
                        ));
                }
            }
            if self.is_active() || available.len() >= 2 {
                ui.separator();
                if ui
                    .button("Export PNGs…")
                    .on_hover_text("Render each frame of the sequence to numbered PNG files")
                    .clicked()
                {
                    self.export_requested = true;
                }
                if ui
                    .button("Export GIF…")
                    .on_hover_text("Render the sequence as an animated GIF")
                    .clicked()
                {
                    self.export_gif_requested = true;
                }
            }
        });
    }
}

/// Clouds the next playback would use: the selection when it has two or more
/// visible clouds, otherwise the siblings of the selected cloud's folder, and
/// as a last resort every visible cloud in tree order.
pub fn candidates(tree: &DbTree) -> Vec<u64> {
    let selected = tree.selected_ids();
    if selected.len() >= 2 {
        let visible: Vec<u64> = selected
            .iter()
            .copied()
            .filter(|id| tree.is_visible(*id))
            .collect();
        if visible.len() >= 2 {
            return visible;
        }
    }
    let anchor = tree.ids().first().copied();
    let anchor = selected
        .first()
        .copied()
        .filter(|id| tree.cloud(*id).is_some())
        .or(anchor);
    if let Some(id) = anchor {
        let visible: Vec<u64> = siblings(tree, id)
            .into_iter()
            .filter(|id| tree.is_visible(*id))
            .collect();
        if visible.len() >= 2 {
            return visible;
        }
    }
    tree.ids()
        .into_iter()
        .filter(|id| tree.is_visible(*id))
        .collect()
}

/// Ids of the clouds that share `id`'s parent, or the root-level clouds when
/// `id` sits at the top of the tree.
fn siblings(tree: &DbTree, id: u64) -> Vec<u64> {
    fn cloud_children(children: &[DbItem]) -> Vec<u64> {
        children
            .iter()
            .filter_map(|child| match child {
                DbItem::Cloud { cloud, .. } => Some(cloud.id),
                DbItem::Folder { .. } => None,
            })
            .collect()
    }

    fn find(item: &DbItem, id: u64) -> Option<Vec<u64>> {
        match item {
            DbItem::Folder { children, .. } => {
                let direct = children
                    .iter()
                    .any(|c| matches!(c, DbItem::Cloud { cloud, .. } if cloud.id == id));
                if direct {
                    return Some(cloud_children(children));
                }
                children.iter().find_map(|c| find(c, id))
            }
            DbItem::Cloud { .. } => None,
        }
    }

    if let Some(found) = tree.roots.iter().find_map(|root| find(root, id)) {
        return found;
    }
    tree.roots
        .iter()
        .filter_map(|root| match root {
            DbItem::Cloud { cloud, .. } => Some(cloud.id),
            DbItem::Folder { .. } => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::{Cloud, CloudData, RenderColorSpec};

    fn project_with_folder(count: u64) -> (Project, Vec<u64>) {
        let mut project = Project::new();
        let mut children = Vec::new();
        let mut ids = Vec::new();
        for i in 0..count {
            let id = project.tree.next_cloud_id();
            let mut data = CloudData::default();
            data.push_point([i as f64, 0.0, 0.0]);
            let cloud = Cloud::new_in_memory(id, format!("frame-{i}"), data);
            ids.push(id);
            children.push(DbItem::Cloud {
                cloud,
                color_spec: RenderColorSpec::Rgb,
            });
        }
        project.tree.add_root(DbItem::Folder {
            name: "scan".into(),
            children,
        });
        (project, ids)
    }

    #[test]
    fn playback_shows_one_frame_without_touching_history() {
        let (mut project, ids) = project_with_folder(3);
        assert_eq!(candidates(&project.tree), ids);
        let mut sequence = Sequence::default();
        sequence.start(&mut project);
        assert!(sequence.is_active());
        assert_eq!(project.history.undo_label(), None);

        let visible: Vec<u64> = ids
            .iter()
            .copied()
            .filter(|id| project.tree.is_visible(*id))
            .collect();
        assert_eq!(visible, vec![ids[0]]);
        assert_eq!(project.tree.selected_ids(), vec![ids[0]]);

        sequence.step(&mut project, 1);
        assert_eq!(sequence.current(), Some(ids[1]));
        assert!(project.tree.is_visible(ids[1]));
        assert!(!project.tree.is_visible(ids[0]));

        sequence.stop(&mut project);
        assert!(!sequence.is_active());
        assert!(ids.iter().all(|id| project.tree.is_visible(*id)));
        assert_eq!(project.history.undo_label(), None);
    }

    #[test]
    fn looping_wraps_and_plain_playback_stops() {
        let (mut project, ids) = project_with_folder(2);
        let mut sequence = Sequence::default();
        sequence.start(&mut project);
        sequence.looping = false;
        sequence.step(&mut project, 1);
        assert_eq!(sequence.current(), Some(ids[1]));
        sequence.step(&mut project, 1);
        assert_eq!(sequence.current(), Some(ids[1]));

        sequence.looping = true;
        sequence.step(&mut project, 1);
        assert_eq!(sequence.current(), Some(ids[0]));
    }

    #[test]
    fn playback_advances_at_the_requested_rate() {
        let (mut project, ids) = project_with_folder(3);
        let mut sequence = Sequence::default();
        sequence.start(&mut project);
        sequence.fps = 2.0;
        sequence.tick(&mut project, 0.4);
        assert_eq!(sequence.current(), Some(ids[0]));
        sequence.tick(&mut project, 0.2);
        assert_eq!(sequence.current(), Some(ids[1]));
        // Not looping: playback stops on the last frame instead of wrapping.
        sequence.looping = false;
        sequence.tick(&mut project, 5.0);
        assert_eq!(sequence.current(), Some(ids[2]));
        assert!(!sequence.playing);
    }

    #[test]
    fn a_single_cloud_cannot_start_a_sequence() {
        let (mut project, _) = project_with_folder(1);
        let mut sequence = Sequence::default();
        sequence.start(&mut project);
        assert!(!sequence.is_active());
    }

    #[test]
    fn selection_wins_over_the_folder() {
        let (mut project, ids) = project_with_folder(3);
        project.tree.select_only(ids[0]);
        project.tree.toggle_selection(ids[2]);
        assert_eq!(candidates(&project.tree), vec![ids[0], ids[2]]);
    }
}
