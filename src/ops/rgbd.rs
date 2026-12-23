//! Native RGB-D and infrared/thermal depth-frame back-projection (using `image`).
//!
//! Back-projects synchronized colour (or single-channel IR/thermal) images and
//! 8-bit / 16-bit depth maps into 3D point clouds ready for `.splat` conversion.

use std::path::Path;

use crate::cloud::{CloudData, ColorMap};
use crate::error::{Error, Result};

/// Pinhole camera intrinsics for depth back-projection.
#[derive(Clone, Copy, Debug)]
pub struct CameraIntrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    /// Divisor converting raw 16-bit depth values to metres (e.g. `1000.0` for mm).
    pub depth_scale: f64,
}

impl CameraIntrinsics {
    /// Estimates default pinhole intrinsics assuming a 60-degree horizontal FOV.
    pub fn from_image_size(width: u32, height: u32) -> Self {
        let w = width.max(1) as f64;
        let h = height.max(1) as f64;
        let fx = w / (2.0 * (30.0_f64.to_radians()).tan());
        Self {
            fx,
            fy: fx,
            cx: w * 0.5,
            cy: h * 0.5,
            depth_scale: 1000.0,
        }
    }
}

/// Back-projects a colour/IR image and matching depth map into a [`CloudData`].
///
/// Single-channel infrared/thermal images are automatically mapped through
/// [`ColorMap::Inferno`] for clear contrast.
pub fn fuse_rgbd_pair(
    color_path: &Path,
    depth_path: &Path,
    intrinsics: Option<CameraIntrinsics>,
    stride: usize,
    max_depth: f64,
) -> Result<CloudData> {
    let color_img = image::open(color_path)
        .map_err(|e| Error::invalid(format!("reading {}: {e}", color_path.display())))?;
    let depth_img = image::open(depth_path)
        .map_err(|e| Error::invalid(format!("reading {}: {e}", depth_path.display())))?;

    let is_gray_ir = matches!(
        color_img,
        image::DynamicImage::ImageLuma8(_) | image::DynamicImage::ImageLuma16(_)
    );
    let rgb = color_img.to_rgb8();
    let (w, h) = (depth_img.width(), depth_img.height());
    let (cw, ch) = (rgb.width(), rgb.height());
    if w == 0 || h == 0 || cw == 0 || ch == 0 {
        return Err(Error::invalid("input image is empty"));
    }

    let intr = intrinsics.unwrap_or_else(|| CameraIntrinsics::from_image_size(w, h));
    let step = stride.max(1);
    let max_d = if max_depth > 0.0 && max_depth.is_finite() {
        max_depth
    } else {
        15.0
    };

    let depth16 = depth_img.as_luma16();
    let depth8 = depth_img.as_luma8();

    let mut data = CloudData::new();
    let mut colors = Vec::new();
    let mut intensities = Vec::new();

    for v in (0..h).step_by(step) {
        for u in (0..w).step_by(step) {
            let z = if let Some(d16) = depth16 {
                let raw = d16.get_pixel(u, v)[0] as f64;
                if raw <= 0.0 {
                    continue;
                }
                raw / intr.depth_scale.max(1e-6)
            } else if let Some(d8) = depth8 {
                let raw = d8.get_pixel(u, v)[0] as f64;
                if raw <= 0.0 {
                    continue;
                }
                (raw / 255.0) * max_d
            } else {
                let luma = depth_img.to_luma16().get_pixel(u, v)[0] as f64;
                if luma <= 0.0 {
                    continue;
                }
                luma / intr.depth_scale.max(1e-6)
            };

            if z <= 0.01 || z > max_d {
                continue;
            }
            let x = (u as f64 - intr.cx) * z / intr.fx.max(1e-6);
            let y = (v as f64 - intr.cy) * z / intr.fy.max(1e-6);
            // Flip image Y so +Z points up/forward naturally in Gnista's viewer.
            data.push_point([x, z, -y]);

            let cu = ((u as f64 / w as f64) * cw as f64).min((cw - 1) as f64) as u32;
            let cv = ((v as f64 / h as f64) * ch as f64).min((ch - 1) as f64) as u32;
            let px = rgb.get_pixel(cu, cv);
            if is_gray_ir {
                let t = px[0] as f32 / 255.0;
                colors.push(ColorMap::Inferno.sample(t));
                intensities.push(t * 65535.0);
            } else {
                colors.push([px[0], px[1], px[2]]);
                let luma = (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32)
                    / 255.0
                    * 65535.0;
                intensities.push(luma);
            }
        }
    }

    if data.is_empty() {
        return Err(Error::invalid("no valid depth pixels found in range"));
    }
    data.rgb = Some(colors);
    data.intensity = Some(intensities);
    data.ensure_aligned();
    Ok(data)
}
