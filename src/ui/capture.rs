//! Viewport screenshots.
//!
//! The 3D view is drawn by a wgpu paint callback, so the surface texture is
//! not something egui can hand back as pixels. Instead the capture re-renders
//! the very same scene into an offscreen texture with a dedicated
//! [`PointRenderer`] and writes the result as a PNG. The image therefore shows
//! exactly what the viewport shows (same camera, clip box, colourisation,
//! EDL, point size and budget) without touching the on-screen renderer, and it
//! works for any window size or even when the window is occluded.

use std::path::{Path, PathBuf};

use crate::error::Error;
use crate::project::Project;
use crate::render::renderer::UploadedCloud;
use crate::ui::viewport::{capture_snapshot, uploaded_cloud};

/// Longest side of a captured image, in pixels.
pub const MAX_CAPTURE_SIDE: u32 = 4096;

/// Clamps a viewport size to something a texture can hold.
pub fn clamp_size(width: f32, height: f32) -> [u32; 2] {
    let w = width.max(1.0).min(MAX_CAPTURE_SIDE as f32);
    let h = height.max(1.0).min(MAX_CAPTURE_SIDE as f32);
    [w as u32, h as u32]
}

/// Renders the current view of `project` at `size` and writes it to `path`.
///
/// Returns the number of points that reached the image.
pub fn save_viewport_png(
    project: &Project,
    size: [u32; 2],
    path: &Path,
) -> Result<u64, Error> {
    let clouds: Vec<UploadedCloud> = project
        .scenes
        .iter()
        .filter(|scene| project.tree.is_visible(scene.cloud.id))
        .map(|scene| uploaded_cloud(&scene.cloud, &project.color_spec(scene.cloud.id).unwrap_or_default()))
        .collect();
    if clouds.is_empty() {
        return Err(Error::Invalid("nothing visible to capture".to_string()));
    }

    let [width, height] = clamp_size(size[0] as f32, size[1] as f32);
    let rgba = capture_snapshot(
        &clouds,
        width,
        height,
        &project.camera,
        &project.view,
        project.vram_budget,
    )?;
    let buffer = image::RgbaImage::from_raw(width, height, rgba)
        .ok_or_else(|| Error::Invalid("captured image has the wrong size".to_string()))?;
    buffer
        .save(path)
        .map_err(|e| Error::invalid(format!("writing {}: {e}", path.display())))?;
    Ok(clouds.len() as u64)
}

/// Default file name of a capture, e.g. `pointforge-2024-05-01_101500.png`.
pub fn default_name() -> String {
    let now = chrono_like_now();
    format!("pointforge-{now}.png")
}

/// `YYYY-MM-DD_HHMMSS` in local time, without pulling in a date crate.
fn chrono_like_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (days, rem) = (secs / 86_400, secs % 86_400);
    let (h, m, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    // Civil-from-days (Howard Hinnant): days since 1970-01-01 to y-m-d.
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mth = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if mth <= 2 { y + 1 } else { y };
    format!("{year:04}-{mth:02}-{d:02}_{h:02}{m:02}{s:02}")
}

/// One ready-to-use path in the directory the app writes to.
pub fn default_path(dir: Option<&Path>) -> PathBuf {
    dir.map(|d| d.join(default_name()))
        .unwrap_or_else(|| PathBuf::from(default_name()))
}