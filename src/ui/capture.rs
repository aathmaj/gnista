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
use crate::ui::viewport::{BACKGROUND, capture_snapshot, uploaded_cloud};

/// Longest side of a captured image, in pixels.
pub const MAX_CAPTURE_SIDE: u32 = 4096;

/// Clamps a viewport size to something a texture can hold.
pub fn clamp_size(width: f32, height: f32) -> [u32; 2] {
    let w = width.max(1.0).min(MAX_CAPTURE_SIDE as f32);
    let h = height.max(1.0).min(MAX_CAPTURE_SIDE as f32);
    [w as u32, h as u32]
}

/// Renders the current view of `project` at `size` and returns `(width, height, rgba_bytes, cloud_count)`.
pub fn render_viewport_rgba(
    project: &Project,
    size: [u32; 2],
) -> Result<(u32, u32, Vec<u8>, u64), Error> {
    let clouds: Vec<UploadedCloud> = project
        .scenes
        .iter()
        .filter(|scene| project.tree.is_visible(scene.cloud.id))
        .map(|scene| {
            uploaded_cloud(
                &scene.cloud,
                &project.color_spec(scene.cloud.id).unwrap_or_default(),
            )
        })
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
        BACKGROUND,
        project.vram_budget,
    )?;
    Ok((width, height, rgba, clouds.len() as u64))
}

/// Renders the current view of `project` at `size` and writes it to `path`.
///
/// Returns the number of points that reached the image.
pub fn save_viewport_png(project: &Project, size: [u32; 2], path: &Path) -> Result<u64, Error> {
    let (width, height, rgba, count) = render_viewport_rgba(project, size)?;
    let buffer = image::RgbaImage::from_raw(width, height, rgba)
        .ok_or_else(|| Error::Invalid("captured image has the wrong size".to_string()))?;
    buffer
        .save(path)
        .map_err(|e| Error::invalid(format!("writing {}: {e}", path.display())))?;
    Ok(count)
}

/// Encodes RGBA frames as an animated GIF at `fps` frames per second.
pub fn save_gif(frames: &[(u32, u32, Vec<u8>)], fps: f32, path: &Path) -> Result<(), Error> {
    if frames.is_empty() {
        return Err(Error::Invalid("no frames to encode".to_string()));
    }
    let file = std::fs::File::create(path)?;
    let mut encoder = image::codecs::gif::GifEncoder::new_with_speed(file, 10);
    encoder
        .set_repeat(image::codecs::gif::Repeat::Infinite)
        .map_err(|e| Error::invalid(format!("GIF repeat: {e}")))?;
    let delay_ms = (1000.0 / fps.clamp(1.0, 60.0)).round() as u32;
    let delay = image::Delay::from_numer_denom_ms(delay_ms, 1);
    for (w, h, rgba) in frames {
        let img = image::RgbaImage::from_raw(*w, *h, rgba.clone())
            .ok_or_else(|| Error::Invalid("GIF frame size mismatch".to_string()))?;
        let frame = image::Frame::from_parts(img, 0, 0, delay);
        encoder
            .encode_frame(frame)
            .map_err(|e| Error::invalid(format!("GIF encode: {e}")))?;
    }
    Ok(())
}

/// Default file name of a capture, e.g. `gnista-2024-05-01_101500.png`.
pub fn default_name() -> String {
    let now = chrono_like_now();
    format!("gnista-{now}.png")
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
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_name_is_a_stamped_png() {
        let name = default_name();
        assert!(name.starts_with("gnista-"), "{name}");
        assert!(name.ends_with(".png"), "{name}");
        let stamp = name
            .strip_prefix("gnista-")
            .and_then(|s| s.strip_suffix(".png"))
            .expect("name has the documented shape");
        // `YYYY-MM-DD_HHMMSS`
        assert_eq!(stamp.len(), 17, "{stamp}");
        assert_eq!(stamp.as_bytes()[4], b'-');
        assert_eq!(stamp.as_bytes()[7], b'-');
        assert_eq!(stamp.as_bytes()[10], b'_');
        assert!(stamp.chars().filter(|c| c.is_ascii_digit()).count() >= 14);
    }

    #[test]
    fn default_path_joins_or_falls_back() {
        let dir = Path::new("captures");
        let path = default_path(Some(dir));
        assert_eq!(path.parent(), Some(dir));
        assert_eq!(path.file_name().unwrap().to_string_lossy(), default_name());
        // Without a directory the name is relative to the working directory.
        assert_eq!(default_path(None).parent(), Some(Path::new("")));
    }

    #[test]
    fn clamp_size_keeps_a_one_pixel_minimum_and_the_cap() {
        assert_eq!(clamp_size(0.0, -12.0), [1, 1]);
        assert_eq!(clamp_size(640.5, 480.9), [640, 480]);
        assert_eq!(
            clamp_size(100_000.0, MAX_CAPTURE_SIDE as f32 + 1.0),
            [MAX_CAPTURE_SIDE, MAX_CAPTURE_SIDE]
        );
    }
}
