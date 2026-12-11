//! Loading the bundled demo datasets.
//!
//! The generators live in [`crate::examples`] and are shared with the CLI and
//! the tests, so "Load demo scene" here is exactly the data `--demo` writes.

use crate::examples::SampleKind;
use crate::project::Project;

/// Inserts every cloud of `kind` and frames the camera on the result.
///
/// The first cloud keeps the selection, so the properties panel immediately
/// shows real scalars; the camera frames the union of the bounds so a two-scan
/// demo does not land on one of the scans only.
pub fn load(project: &mut Project, kind: SampleKind) {
    let seed = 0x5eed_0000 ^ (project.seed as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let clouds = kind.build(seed);
    if clouds.is_empty() {
        project.notify(
            "Nothing to load",
            format!("The {} sample is empty.", kind.name()),
        );
        return;
    }
    let mut bounds: Option<crate::cloud::Aabb> = None;
    for cloud in clouds {
        let voxel = project.voxel_points;
        project.insert_cloud(cloud, voxel);
    }
    for scene in &project.scenes {
        if !project.tree.is_visible(scene.cloud.id) {
            continue;
        }
        match &mut bounds {
            Some(b) => b.extend_box(&scene.cloud.bounds),
            None => bounds = Some(scene.cloud.bounds.clone()),
        }
    }
    if let Some(bounds) = bounds {
        if !bounds.is_empty() {
            project.camera.frame_box(bounds.min, bounds.max);
        }
    }
    let points: u64 = project
        .tree
        .iter_clouds()
        .iter()
        .map(|c| c.len() as u64)
        .sum();
    project.log_info(format!(
        "Loaded the {} demo: {} cloud(s), {} points",
        kind.name(),
        project.scenes.len(),
        points
    ));
}