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
    let seed = 0x5eed_0000 ^ (project.seed).wrapping_mul(0x9e37_79b9_7f4a_7c15);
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
            None => bounds = Some(scene.cloud.bounds),
        }
    }
    if let Some(bounds) = bounds
        && !bounds.is_empty()
    {
        project.camera.frame_box(bounds.min, bounds.max);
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
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_points_and_frames_the_camera() {
        let mut project = Project::new();
        let before = project.camera.distance;
        load(&mut project, SampleKind::Ascii);
        assert_eq!(project.scenes.len(), 1);
        assert!(!project.scenes[0].cloud.is_empty());
        assert!(project.tree.is_visible(project.scenes[0].cloud.id));
        assert!(project.camera.distance > 0.0);
        assert!((project.camera.distance - before).abs() > f64::EPSILON || before == 0.0);
    }

    #[test]
    fn two_scans_keeps_both_clouds() {
        let mut project = Project::new();
        load(&mut project, SampleKind::TwoScans);
        assert_eq!(project.scenes.len(), SampleKind::TwoScans.cloud_count());
        assert_eq!(project.scenes.len(), 2);
        assert_ne!(
            project.scenes[0].cloud.id, project.scenes[1].cloud.id,
            "each cloud needs its own id"
        );
        let total: u64 = project.scenes.iter().map(|s| s.cloud.len() as u64).sum();
        assert!(total > 0);
    }
}
