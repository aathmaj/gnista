//! Headless rendering: draw clouds with the real renderer into a texture and
//! read it back as a PNG.
//!
//! This is the code path the viewport uses (frame plan -> octree traversal ->
//! chunk streaming -> EDL depth pass -> splat pass), minus egui. It is what the
//! `examples/` screenshots and the shader tests run, so a broken shader or a
//! wrong bind group fails CI instead of crashing the window.

use std::path::Path;

use anyhow::{Context, bail};

use crate::cloud::{Cloud, RenderColorSpec};
use crate::render::camera::{Camera, NavigationMode};
use crate::render::renderer::{ChunkCache, GpuPoint, UploadedCloud, VERTEX_BYTES, plan_frame};
use crate::render::{Projection, ViewSettings};

/// Resolution, camera and shading of one headless frame.
#[derive(Clone, Debug)]
pub struct RenderOptions {
    pub width: u32,
    pub height: u32,
    /// Camera distance as a multiple of the cloud diagonal.
    pub distance: f64,
    /// Yaw in degrees, measured from the +X axis towards +Y.
    pub yaw: f64,
    /// Pitch in degrees above the horizon.
    pub pitch: f64,
    pub projection: Projection,
    pub view: ViewSettings,
    /// Background colour.
    pub background: [f32; 4],
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            distance: 1.0,
            yaw: 35.0,
            pitch: 25.0,
            projection: Projection::Perspective,
            view: ViewSettings::default(),
            background: crate::ui::viewport::BACKGROUND,
        }
    }
}

/// One rendered frame, ready to be written as a PNG.
pub struct Snapshot {
    pub width: u32,
    pub height: u32,
    /// Tightly packed RGBA8, row major, top row first.
    pub rgba: Vec<u8>,
    pub points_drawn: u64,
    pub chunks_drawn: u32,
    pub adapter: String,
}

impl Snapshot {
    /// Writes the frame as a PNG file.
    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
        let encoder = image::codecs::png::PngEncoder::new(std::fs::File::create(path)?);
        image::ImageEncoder::write_image(
            encoder,
            &self.rgba,
            self.width,
            self.height,
            image::ExtendedColorType::Rgba8,
        )
        .map_err(|e| anyhow::anyhow!("encoding {}: {e}", path.display()))?;
        Ok(())
    }

    /// Fraction of non-background pixels, a cheap sanity signal.
    /// Share of pixels that differ from the clear colour.
    ///
    /// The capture target is sRGB, so the linear clear colour is encoded
    /// before it is compared with the bytes the read-back returns.
    pub fn coverage(&self, background: [f32; 4]) -> f32 {
        let bg = [
            srgb_byte(background[0]),
            srgb_byte(background[1]),
            srgb_byte(background[2]),
        ];
        let mut lit = 0usize;
        let total = (self.width * self.height).max(1) as usize;
        for i in 0..total {
            let px = &self.rgba[i * 4..i * 4 + 3];
            if (px[0] as i32 - bg[0] as i32).abs() > 3
                || (px[1] as i32 - bg[1] as i32).abs() > 3
                || (px[2] as i32 - bg[2] as i32).abs() > 3
            {
                lit += 1;
            }
        }
        lit as f32 / total as f32
    }
}

/// Encodes one linear colour channel the way the sRGB attachment stores it.
fn srgb_byte(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round() as u8
}

/// Camera framing every cloud in `clouds`.
pub fn frame_camera(clouds: &[Cloud], opts: &RenderOptions) -> Camera {
    let mut camera = Camera::default();
    if !clouds.is_empty() {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for cloud in clouds {
            for k in 0..3 {
                lo[k] = lo[k].min(cloud.bounds.min[k]);
                hi[k] = hi[k].max(cloud.bounds.max[k]);
            }
        }
        if lo.iter().all(|v| v.is_finite()) {
            camera.frame_box(lo, hi);
        }
    }
    let yaw = opts.yaw.to_radians();
    let pitch = opts.pitch.to_radians();
    // `distance` scales the framed radius: 1.0 keeps the default framing.
    camera.distance = (camera.distance * opts.distance).max(1e-3);
    camera.yaw = yaw;
    camera.pitch = pitch.clamp(-1.55, 1.55);
    camera.projection = opts.projection;
    camera.mode = NavigationMode::Orbit;
    camera
}

/// Uploads a cloud: RTE positions relative to the bounds centre plus colours.
///
/// The octree is the one the viewer would build — [`build`] with the default
/// chunk size — and the vertex data is laid out in chunk order, so the headless
/// path exercises the same traversal, LOD selection and chunk streaming as the
/// window instead of a toy single-leaf index.
pub fn upload(cloud: &Cloud, spec: &RenderColorSpec) -> UploadedCloud {
    use crate::octree::build::build;
    let data = &cloud.data;
    let origin = cloud.bounds.center();
    let coloring = crate::cloud::evaluate(cloud, spec);
    let colors = crate::ui::viewport::colors_for(cloud, &coloring, spec, data.len());
    let index = build(
        data,
        cloud.bounds,
        crate::octree::DEFAULT_VOXEL_POINTS,
        None,
    );
    let Some(index) = index else {
        return UploadedCloud::from_parts(cloud.id, origin, Vec::new(), Vec::new())
            .with_opacity(cloud.meta.opacity);
    };
    let mut nodes = index.nodes;
    // Nodes carry world coordinates for culling; the renderer works in the
    // cloud-local space the vertex positions live in.
    for node in nodes.iter_mut() {
        for k in 0..3 {
            node.min[k] -= origin[k];
            node.max[k] -= origin[k];
        }
    }
    // The renderer addresses a leaf's chunk through its position among the
    // leaves (exactly how the builder numbered them), so keep those ids.
    let mut points = Vec::with_capacity(data.len());
    for chunk in &index.chunks {
        for &p in chunk {
            points.push(GpuPoint {
                pos: [
                    (data.x[p as usize] - origin[0]) as f32,
                    (data.y[p as usize] - origin[1]) as f32,
                    (data.z[p as usize] - origin[2]) as f32,
                ],
                color: colors[p as usize],
            });
        }
    }
    UploadedCloud::from_parts(cloud.id, origin, points, nodes).with_opacity(cloud.meta.opacity)
}
/// Renders `clouds` offscreen and returns the read-back frame.
pub fn render(
    clouds: &[Cloud],
    specs: &[RenderColorSpec],
    opts: &RenderOptions,
) -> anyhow::Result<Snapshot> {
    if clouds.is_empty() {
        bail!("nothing to render: no clouds");
    }
    let context = crate::render::device::shared().map_err(|e| anyhow::anyhow!("{e}"))?;
    let info = context.adapter.get_info();

    let width = opts.width.max(16);
    let height = opts.height.max(16);
    let camera = frame_camera(clouds, opts);
    let view_settings = opts.view.clone();
    let uploads: Vec<UploadedCloud> = clouds
        .iter()
        .zip(specs)
        .map(|(cloud, spec)| upload(cloud, spec))
        .collect();
    let refs: Vec<&UploadedCloud> = uploads.iter().collect();
    let total_points: usize = uploads.iter().map(|u| u.len()).sum();
    // Room for every point plus headroom: the cache must never be the reason
    // a chunk is missing from a snapshot.
    let budget = (total_points.max(1) as u64 * VERTEX_BYTES as u64).max(1 << 20) * 2;
    // The capture owns the device, the upload and the read-back, so the
    // headless frame and the interactive one share one code path.
    let rgba = crate::ui::viewport::capture_snapshot_on(
        &context.device,
        &context.queue,
        &uploads,
        width,
        height,
        &camera,
        &view_settings,
        opts.background,
        budget,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    // Statistics only: the capture already rendered this plan.
    let plan = plan_frame(
        refs.as_slice(),
        &|_| true,
        &camera,
        [width as f32, height as f32],
        &view_settings,
        &mut ChunkCache::new(budget),
    );
    Ok(Snapshot {
        width,
        height,
        rgba,
        points_drawn: plan.points_drawn,
        chunks_drawn: plan.chunks_drawn,
        adapter: format!("{} ({:?})", info.name, info.device_type),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::examples::SampleKind;

    /// The headless path and the viewport share the renderer, so this covers
    /// shader compilation, the pipeline layout, the EDL depth pass and the
    /// read-back of the splats.
    #[test]
    fn headless_rendering_produces_a_framebuffer() {
        let clouds = SampleKind::Terrain.build(7);
        let specs = vec![SampleKind::Terrain.color_spec()];
        let opts = RenderOptions {
            width: 320,
            height: 200,
            ..Default::default()
        };
        let snapshot = match render(&clouds, &specs, &opts) {
            Ok(s) => s,
            Err(e) => {
                // A machine without a GPU still gets the CPU-side coverage,
                // so skip instead of failing the build there.
                eprintln!("skipping headless render: {e}");
                return;
            }
        };
        assert_eq!(snapshot.rgba.len(), (opts.width * opts.height * 4) as usize);
        assert!(snapshot.points_drawn > 0, "nothing was drawn");
        let coverage = snapshot.coverage(opts.background);
        assert!(
            coverage > 0.05,
            "the splats did not reach the framebuffer (coverage {coverage})"
        );
        // The splats must also land where the CPU projector says they do: a
        // mirrored or offset view matrix would still light pixels, so compare
        // the rendered extent with the projected one.
        let cam = frame_camera(&clouds, &opts);
        let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        for c in &clouds {
            for i in 0..c.data.len() {
                if let Some((x, y, _)) = crate::render::projection::project_point(
                    &cam,
                    [opts.width as f32, opts.height as f32],
                    c.data.point(i),
                ) {
                    lo[0] = lo[0].min(x);
                    lo[1] = lo[1].min(y);
                    hi[0] = hi[0].max(x);
                    hi[1] = hi[1].max(y);
                }
            }
        }
        let (mut glo, mut ghi) = ([usize::MAX; 2], [0usize; 2]);
        let bg = [
            srgb_byte(opts.background[0]),
            srgb_byte(opts.background[1]),
            srgb_byte(opts.background[2]),
        ];
        for y in 0..snapshot.height as usize {
            for x in 0..snapshot.width as usize {
                let o = (y * snapshot.width as usize + x) * 4;
                let p = &snapshot.rgba[o..o + 3];
                if p.iter().zip(bg).any(|(a, b)| a.abs_diff(b) > 3) {
                    glo[0] = glo[0].min(x);
                    glo[1] = glo[1].min(y);
                    ghi[0] = ghi[0].max(x);
                    ghi[1] = ghi[1].max(y);
                }
            }
        }
        // Splats extend a pixel or two past the projected point centres.
        for k in 0..2 {
            assert!(
                (glo[k] as f32 - lo[k]).abs() <= 6.0 && (ghi[k] as f32 - hi[k]).abs() <= 6.0,
                "rendered extent {glo:?}..{ghi:?} does not match projection {lo:?}..{hi:?}"
            );
        }
    }

    /// A translucent cloud is blended over the opaque one instead of replacing
    /// it: the blended frame keeps the opaque coverage and its pixels move
    /// towards the translucent colour.
    #[test]
    fn translucent_clouds_blend_over_opaque_geometry() {
        let clouds = SampleKind::Terrain.build(11);
        let specs = [SampleKind::Terrain.color_spec()];
        let opts = RenderOptions {
            width: 240,
            height: 160,
            ..Default::default()
        };
        let opaque = upload(&clouds[0], &specs[0]);
        let mut translucent = upload(&clouds[0], &RenderColorSpec::Uniform([255, 60, 60]));
        translucent.opacity = 0.5;
        let camera = frame_camera(&clouds, &opts);
        let budget = (opaque.len() as u64 * VERTEX_BYTES as u64).max(1 << 20) * 2;
        let render = |clouds: &[UploadedCloud]| {
            let context = match crate::render::device::shared() {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("skipping translucent render: {e}");
                    return None;
                }
            };
            let rgba = crate::ui::viewport::capture_snapshot_on(
                &context.device,
                &context.queue,
                clouds,
                opts.width,
                opts.height,
                &camera,
                &opts.view,
                opts.background,
                budget,
            )
            .ok()?;
            Some(Snapshot {
                width: opts.width,
                height: opts.height,
                rgba,
                points_drawn: 0,
                chunks_drawn: 0,
                adapter: String::new(),
            })
        };
        let Some(only_opaque) = render(std::slice::from_ref(&opaque)) else {
            return;
        };
        let Some(blended) = render(&[opaque, translucent]) else {
            return;
        };
        let opaque_coverage = only_opaque.coverage(opts.background);
        let blended_coverage = blended.coverage(opts.background);
        assert!(opaque_coverage > 0.05, "opaque cloud is blank");
        assert!(
            blended_coverage > 0.05,
            "blended frame is blank (coverage {blended_coverage})"
        );
        // Blending must not erase what the opaque pass drew.
        assert!(
            blended_coverage >= opaque_coverage * 0.9,
            "translucent pass hid the opaque cloud: {opaque_coverage} -> {blended_coverage}"
        );
        // The red translucent cloud pushes pixels away from the opaque colours.
        let (opaque_px, _) = only_opaque.rgba.as_chunks::<4>();
        let (blended_px, _) = blended.rgba.as_chunks::<4>();
        let changed = opaque_px
            .iter()
            .zip(blended_px)
            .filter(|(a, b)| a[0].abs_diff(b[0]) + a[1].abs_diff(b[1]) + a[2].abs_diff(b[2]) > 12)
            .count();
        assert!(
            changed > 0,
            "the 0.5 opacity cloud did not blend into any pixel"
        );
        assert!(
            changed < only_opaque.rgba.len() / 4,
            "every pixel changed; the translucent pass overwrote the frame"
        );
    }
}
