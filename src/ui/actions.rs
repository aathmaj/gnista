//! Viewport actions shared by menus, the toolbar, the tree context menu and
//! the keyboard shortcuts.

use crate::cloud::{Cloud, RenderColorSpec};
use crate::ops::history::{AddCloud, Command, RemoveCloud};
use crate::project::{LogLevel, Project};

/// Deletes a cloud (undoable).
pub fn delete_cloud(project: &mut Project, id: u64) {
    let mut cmd = RemoveCloud::new(id);
    cmd.redo(&mut project.tree);
    project.scenes.retain(|s| s.cloud.id != id);
    project.history.push(Box::new(cmd));
    project.log(LogLevel::Info, format!("Deleted cloud #{id}"));
    project.set_dirty(true);
}

/// Deletes the points currently selected inside a cloud (undoable).
pub fn delete_selection(project: &mut Project, id: u64) -> usize {
    let Some(cloud) = project.tree.cloud(id).cloned() else {
        return 0;
    };
    let Some(mask) = cloud.selection.clone() else {
        project.log(LogLevel::Warning, "No selection to delete");
        return 0;
    };
    let indices = crate::ops::selection::mask_to_indices(&mask);
    if indices.is_empty() {
        return 0;
    }
    let mut after = cloud.clone();
    crate::ops::selection::delete_points(&mut after, &indices);
    after.meta.name = format!("{} (cut {})", cloud.meta.name, indices.len());
    after.touch();
    let cmd = crate::ops::history::ReplaceCloudData {
        before: cloud,
        after,
    };
    let mut boxed: Box<dyn Command + Send> = Box::new(cmd);
    boxed.redo(&mut project.tree);
    project.history.push(boxed);
    project.sync_scenes();
    project.log(
        LogLevel::Info,
        format!("Removed {} points from cloud #{id}", indices.len()),
    );
    indices.len()
}

/// Sets the selection mask of a cloud from a list of point indices.
pub fn set_selection(project: &mut Project, id: u64, indices: &[u32]) {
    let n = project
        .scene(id)
        .map(|s| s.len())
        .or_else(|| project.tree.cloud(id).map(|c| c.len()))
        .unwrap_or(0);
    let mut mask = crate::ops::selection::indices_to_mask(indices, n);
    let current = project.tree.cloud(id).and_then(|c| c.selection.clone());
    if let Some(mut old) = current
        && old.len() == mask.len()
    {
        for (o, new) in old.iter_mut().zip(mask.iter()) {
            *o |= *new;
        }
        mask = old;
    }
    if let Some(cloud) = project.tree.cloud_mut(id) {
        cloud.selection = Some(mask);
    }
}

/// Inverts the selection of every selected cloud.
pub fn invert_selection(project: &mut Project) {
    for id in project.tree.selected_ids() {
        if let Some(cloud) = project.tree.cloud_mut(id) {
            let n = cloud.data.len();
            let next = match &cloud.selection {
                Some(mask) if mask.len() == n => mask.iter().map(|v| !v).collect(),
                _ => vec![true; n],
            };
            cloud.selection = Some(next);
        }
    }
    project.log(LogLevel::Info, "Inverted selection");
}

/// Clears the selection of every cloud.
pub fn clear_selection(project: &mut Project) {
    for cloud in project.tree.iter_clouds_mut() {
        cloud.0.selection = None;
    }
}

/// Assigns an ASPRS class code to the selected points.
pub fn assign_class(project: &mut Project, id: u64, code: u8) {
    let mut done = false;
    let applied =
        crate::ops::history::push_edit(&mut project.history, &mut project.tree, id, |cloud| {
            let Some(mask) = cloud.selection.clone() else {
                return false;
            };
            let indices = crate::ops::selection::mask_to_indices(&mask);
            if indices.is_empty() {
                return false;
            }
            crate::ops::selection::assign_class(cloud, &indices, code);
            done = true;
            true
        });
    if applied && done {
        project.log(
            LogLevel::Info,
            format!("Class {code} assigned in cloud #{id}"),
        );
        project.touch_cloud(id);
    }
    project.sync_scenes();
}

/// Appends a freshly computed cloud to the tree as one undoable step.
pub fn add_cloud(project: &mut Project, cloud: Cloud, spec: RenderColorSpec) -> u64 {
    let id = project.next_cloud_id();
    let mut cloud = cloud;
    cloud.id = id;
    cloud.touch();
    let mut cmd = AddCloud::new(cloud.clone(), spec.clone());
    cmd.redo(&mut project.tree);
    let voxel = project.voxel_points;
    project.scenes.retain(|s| s.cloud.id != id);
    project
        .scenes
        .push(crate::scene::SceneCloud::with_voxel_points(cloud, voxel));
    project.tree.select_only(id);
    project.history.push(Box::new(cmd));
    id
}
