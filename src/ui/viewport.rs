//! The 3D viewport: an `egui_wgpu` paint callback that draws the point chunks
//! straight into egui's render pass, plus the small overlays (picking, lasso,
//! box selection and measurements drawn by egui on top).
//!
//! Per frame:
//!
//! 1. [`Viewport::ui`] gathers the visible clouds into a [`ViewSnapshot`]
//!    (RTE positions plus one RGBA per point) and stores it in egui temp
//!    storage, because the callback must be `Send + Sync + 'static` while the
//!    cloud data lives on the UI thread.
//! 2. `Callback::prepare` builds the [`PointRenderer`] on first use, plans the
//!    frame against the camera, streams in missing chunks and rewrites the
//!    indirect draw arguments.
//! 3. `Callback::paint` records one `draw_indirect` per cloud into egui's pass.

use std::sync::{Arc, Mutex};

use egui::epaint::Shape;
use egui::{Color32, Pos2, Rect, Response, Sense, Stroke, Ui};
use egui_dock::{DockArea, DockState, NodeIndex, Style as DockStyle, TabViewer};
use egui_wgpu::{CallbackResources, CallbackTrait, RenderState, ScreenDescriptor};
use epaint::PaintCallbackInfo;
use serde::{Deserialize, Serialize};

use crate::cloud::{Cloud, ColorMap, ColoringData, RenderColorSpec};
use crate::octree::node::FlatNode;
use crate::project::{MeasureTool, Project};
use crate::render::renderer::{FramePlan, GpuPoint, UploadedCloud, VERTEX_BYTES, plan_frame};
use crate::render::{PointRenderer, ViewSettings, point_clip};

/// A cloud converted to GPU-ready colours.
///
/// Colour evaluation is the expensive part of a frame (one pass over every
/// point), so it is cached and only redone when the cloud revision or the
/// colour spec changes.
#[derive(Clone, Debug)]
pub struct PackedCloud {
    pub revision: u64,
    pub spec: RenderColorSpec,
    pub origin: [f64; 3],
    pub positions: Arc<Vec<[f32; 3]>>,
    pub colors: Arc<Vec<[u8; 4]>>,
    pub normal_lighting: bool,
}

impl PackedCloud {
    pub fn matches(&self, cloud: &Cloud, spec: &RenderColorSpec) -> bool {
        self.revision == cloud.revision
            && &self.spec == spec
            && self.positions.len() == cloud.data.len()
    }

    pub fn matches_lit(
        &self,
        cloud: &Cloud,
        spec: &RenderColorSpec,
        normal_lighting: bool,
    ) -> bool {
        self.matches(cloud, spec) && self.normal_lighting == normal_lighting
    }

    pub fn to_snapshot(&self, id: u64, opacity: f32) -> CloudSnapshot {
        CloudSnapshot {
            id,
            origin: self.origin,
            positions: Arc::clone(&self.positions),
            colors: Arc::clone(&self.colors),
            opacity,
        }
    }
}

/// One cloud ready to be drawn, in `f64` world coordinates.
#[derive(Clone, Debug)]
pub struct CloudSnapshot {
    pub id: u64,
    pub origin: [f64; 3],
    /// Vertex positions relative to `origin` (`f32` keeps the sub-millimetre
    /// precision a `f32` world coordinate would lose at UTM scale).
    pub positions: Arc<Vec<[f32; 3]>>,
    pub colors: Arc<Vec<[u8; 4]>>,
    /// Display opacity in `0.0..=1.0`, forwarded to the renderer.
    pub opacity: f32,
}

/// Everything the render thread needs for one frame.
#[derive(Clone, Debug)]
pub struct ViewSnapshot {
    pub clouds: Vec<CloudSnapshot>,
    pub camera: crate::render::Camera,
    pub view: ViewSettings,
    pub viewport: [f32; 2],
    /// Expected surface format; the renderer is rebuilt if it ever differs.
    pub target_format: wgpu::TextureFormat,
}

/// Frame statistics reported back to the status bar.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    pub points_drawn: u64,
    pub chunks_drawn: u32,
    pub nodes_visited: u32,
    pub vram_bytes: u64,
    pub uploaded_chunks: usize,
}

/// The renderer, owned by egui's callback resources so it survives frames.
///
/// wgpu render passes are `'static`, so `paint` needs a `&'static PointRenderer`.
/// The renderer therefore lives in a `Box` that is created once and never
/// freed, which makes its address valid for the whole process lifetime.
pub struct RendererSlot {
    pub renderer: Box<Option<Box<PointRenderer>>>,
    /// Uploads of the frame being painted (`prepare` fills them, `paint` reads).
    pub uploads: Vec<UploadedCloud>,
}

impl Default for RendererSlot {
    fn default() -> Self {
        Self {
            renderer: Box::new(None),
            uploads: Vec::new(),
        }
    }
}

impl RendererSlot {
    /// The renderer, created on first use.
    pub fn get_or_create(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        budget: u64,
    ) -> &mut PointRenderer {
        if self.renderer.is_none() {
            let renderer = PointRenderer::build(device, queue.clone(), format, budget);
            *self.renderer = Some(Box::new(renderer));
        }
        // SAFETY: the `Box<PointRenderer>` is heap allocated once and only ever
        // replaced on the render thread, which no render pass can outlive,
        // because passes are recorded and executed within one frame.
        match self.renderer.as_deref_mut() {
            Some(r) => r,
            None => unreachable!("renderer was just created"),
        }
    }

    /// `'static` view of the renderer for the paint pass.
    fn renderer_static(&self) -> Option<&'static PointRenderer> {
        match self.renderer.as_deref() {
            // SAFETY: the box is heap allocated once and only freed when the
            // app shuts down, which is after every pass has been executed.
            Some(r) => Some(unsafe { &*(r as *const PointRenderer) }),
            None => None,
        }
    }

    /// `'static` view of this frame's uploads for the paint pass.
    fn uploads_static(&self) -> &'static [&'static UploadedCloud] {
        // The slice is rebuilt every frame and handed to wgpu only for the
        // duration of the recorded pass, so leaking the box is the simplest
        // sound way to satisfy `'static`.
        let refs: Vec<&'static UploadedCloud> = self
            .uploads
            .iter()
            .map(|c| {
                // SAFETY: `self.uploads` is replaced by `prepare` only at the
                // start of a frame, long after the previous frame's passes ran.
                unsafe { &*(c as *const UploadedCloud) }
            })
            .collect();
        Box::leak(refs.into_boxed_slice())
    }
}

/// The frame plan produced by `prepare` and consumed by `paint`, which runs
/// later in the same frame (all `prepare` calls happen before any `paint`).
pub struct PlanSlot {
    pub plan: Mutex<Option<(u64, FramePlan)>>,
}

impl Default for PlanSlot {
    fn default() -> Self {
        Self {
            plan: Mutex::new(None),
        }
    }
}

/// Builds the colourised, RTE-relative vertex buffer a cloud renders from.
pub fn uploaded_cloud(cloud: &Cloud, spec: &RenderColorSpec) -> UploadedCloud {
    let packed = pack_cloud(cloud.id, cloud, spec);
    let n = packed.positions.len().min(packed.colors.len());
    let mut data = Vec::with_capacity(n);
    for i in 0..n {
        data.push(GpuPoint {
            pos: packed.positions[i],
            color: packed.colors[i],
        });
    }
    UploadedCloud::from_parts(cloud.id, packed.origin, data, Vec::new())
        .with_opacity(cloud.meta.opacity)
}

/// Wraps a snapshot in the concrete upload type the renderer works with.
fn uploaded_snapshot(cloud: &CloudSnapshot) -> UploadedCloud {
    let n = cloud.positions.len().min(cloud.colors.len());
    let mut data = Vec::with_capacity(n);
    for i in 0..n {
        data.push(GpuPoint {
            pos: cloud.positions[i],
            color: cloud.colors[i],
        });
    }
    UploadedCloud::from_parts(cloud.id, cloud.origin, data, Vec::new()).with_opacity(cloud.opacity)
}

/// Secondary renderer slot used by the right pane in dual-viewport split comparison.
#[derive(Default)]
pub struct SecondaryRendererSlot(pub RendererSlot);

/// Paint callback handed to egui.
pub struct ViewportCallback {
    snapshot: Arc<ViewSnapshot>,
    stats: Arc<Mutex<FrameStats>>,
    plan: Arc<PlanSlot>,
    secondary: bool,
}

impl CallbackTrait for ViewportCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let slot = if self.secondary {
            resources
                .get_mut::<SecondaryRendererSlot>()
                .map(|s| &mut s.0)
        } else {
            resources.get_mut::<RendererSlot>()
        };
        let Some(slot) = slot else {
            return Vec::new();
        };
        let snapshot = Arc::clone(&self.snapshot);
        let uploaded: Vec<UploadedCloud> = snapshot.clouds.iter().map(uploaded_snapshot).collect();
        let refs: Vec<&UploadedCloud> = uploaded.iter().collect();
        let budget = snapshot.view.point_budget.max(1_000) * VERTEX_BYTES as u64;
        // A fresh point budget may require a new renderer (the cache cannot grow
        // past the budget it was created with).
        if let Some(current) = slot.renderer.as_ref()
            && current.budget() != budget
        {
            *slot.renderer = None;
        }
        let renderer = slot.get_or_create(device, queue, snapshot.target_format, budget);
        renderer.set_budget(budget);
        // Plan against a copy of the LRU so the real cache keeps its access
        // ordering until the chunks are actually streamed in below.
        let mut probe = renderer.cache_mut().clone();
        let mut plan = plan_frame(
            &refs,
            &|_| true,
            &snapshot.camera,
            snapshot.viewport,
            &snapshot.view,
            &mut probe,
        );
        let mut uploaded_now = 0;
        for cloud in refs.iter().copied() {
            uploaded_now += renderer.ensure_resident(cloud, &plan);
        }
        // Re-plan against the real cache so the indirect arguments match what
        // actually ended up resident this frame.
        plan = plan_frame(
            &refs,
            &|_| true,
            &snapshot.camera,
            snapshot.viewport,
            &snapshot.view,
            renderer.cache_mut(),
        );
        let vram_bytes = renderer.vram_bytes();
        // Hand the uploads to `paint`, which runs after every `prepare`.
        slot.uploads = uploaded;
        let stats = FrameStats {
            points_drawn: plan.points_drawn,
            chunks_drawn: plan.chunks_drawn,
            nodes_visited: plan.nodes_visited,
            vram_bytes,
            uploaded_chunks: uploaded_now,
        };
        if let Ok(mut slot) = self.stats.lock() {
            *slot = stats;
        }
        if let Ok(mut guard) = self.plan.plan.lock() {
            *guard = Some((callback_id(&snapshot), plan));
        }
        Vec::new()
    }

    fn paint(
        &self,
        info: PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &CallbackResources,
    ) {
        let slot = if self.secondary {
            resources.get::<SecondaryRendererSlot>().map(|s| &s.0)
        } else {
            resources.get::<RendererSlot>()
        };
        let Some(slot) = slot else {
            return;
        };
        let Ok(plan_guard) = self.plan.plan.lock() else {
            return;
        };
        let Some((owner, plan)) = plan_guard.as_ref() else {
            return;
        };
        // Only draw with the plan `prepare` computed for this very callback; an
        // older plan would carry indirect arguments of a stale frame.
        if *owner != callback_id(&self.snapshot) {
            return;
        }
        // wgpu render passes are `'static`, so the renderer and the uploads
        // handed to it must be too. `render_into` shortens them to the pass
        // lifetime itself; only the pass is `'static`.
        let Some(renderer) = slot.renderer_static() else {
            return;
        };
        let clouds = slot.uploads_static();
        let pixels = info.viewport_in_pixels();
        let size = [
            pixels.width_px.max(1) as u32,
            pixels.height_px.max(1) as u32,
        ];
        renderer.render_into(
            pass,
            size,
            plan,
            &self.snapshot.camera,
            &self.snapshot.view,
            clouds,
        );
    }
}

/// Identity of the snapshot shared between `prepare` and `paint`.
///
/// `prepare` and `paint` of the same callback hold the same `Arc`, so the plan
/// stored by the former is picked up by the latter and stale plans (from an
/// earlier frame whose callback never painted) are ignored.
fn callback_id(snapshot: &Arc<ViewSnapshot>) -> u64 {
    Arc::as_ptr(snapshot) as usize as u64
}

/// Point cloud to GPU colouring, one RGBA per point.
pub fn colors_for(
    cloud: &Cloud,
    coloring: &ColoringData,
    spec: &RenderColorSpec,
    n: usize,
) -> Vec<[u8; 4]> {
    let mut out = vec![[200u8, 200, 200, 255]; n];
    match spec {
        RenderColorSpec::Classification { .. } => {
            for i in 0..n {
                let code = cloud
                    .data
                    .classification
                    .as_ref()
                    .and_then(|c| c.get(i).copied())
                    .unwrap_or(0);
                out[i] = coloring
                    .class_lut
                    .get(code as usize)
                    .copied()
                    .unwrap_or([200, 200, 200, 255]);
            }
        }
        RenderColorSpec::Scalar { map, .. } => {
            for i in 0..n {
                let t = coloring.ramp.get(i).copied().unwrap_or(-1.0);
                out[i] = ramp_color(*map, t);
            }
        }
        _ => {
            for i in 0..n {
                let packed = coloring.colors.get(i).copied().unwrap_or(0x00C8C8C8);
                out[i] = [
                    (packed & 0xff) as u8,
                    ((packed >> 8) & 0xff) as u8,
                    ((packed >> 16) & 0xff) as u8,
                    255,
                ];
            }
        }
    }
    out
}

fn ramp_color(map: ColorMap, t: f32) -> [u8; 4] {
    if !t.is_finite() {
        return [128, 128, 128, 255];
    }
    if (0.0..=1.0).contains(&t) {
        let c = map.sample(t);
        [c[0], c[1], c[2], 255]
    } else {
        // Outside the ramp: dim grey, matching the shader's treatment.
        let c = map.sample(t.clamp(0.0, 1.0));
        [c[0] / 3 + 90, c[1] / 3 + 90, c[2] / 3 + 90, 255]
    }
}

/// Converts a cloud to RTE relative positions plus RGBA colours.
pub fn pack_cloud(_id: u64, cloud: &Cloud, spec: &RenderColorSpec) -> PackedCloud {
    pack_cloud_lit(_id, cloud, spec, false)
}

/// Converts a cloud to RTE relative positions plus RGBA colours, optionally
/// modulated by Lambertian normal lighting when PCA normals are present.
pub fn pack_cloud_lit(
    _id: u64,
    cloud: &Cloud,
    spec: &RenderColorSpec,
    normal_lighting: bool,
) -> PackedCloud {
    let data = &cloud.data;
    let origin = cloud.bounds.center();
    let n = data.len();
    let mut positions = Vec::with_capacity(n);
    for i in 0..n {
        positions.push([
            (data.x[i] - origin[0]) as f32,
            (data.y[i] - origin[1]) as f32,
            (data.z[i] - origin[2]) as f32,
        ]);
    }
    let coloring = crate::cloud::evaluate(cloud, spec);
    let mut raw_colors = colors_for(cloud, &coloring, spec, n);
    if normal_lighting && let Some(normals) = &data.normals {
        // Directional sun from upper-front-left.
        let sun = [-0.408_f32, -0.510, 0.757];
        for (c, nrm) in raw_colors.iter_mut().zip(normals.iter()) {
            let ndotl = (nrm[0] * sun[0] + nrm[1] * sun[1] + nrm[2] * sun[2]).max(0.0);
            let shade = (0.32 + 0.68 * ndotl).clamp(0.0, 1.0);
            c[0] = ((c[0] as f32) * shade).round() as u8;
            c[1] = ((c[1] as f32) * shade).round() as u8;
            c[2] = ((c[2] as f32) * shade).round() as u8;
        }
    }
    PackedCloud {
        revision: cloud.revision,
        spec: spec.clone(),
        origin,
        positions: Arc::new(positions),
        colors: Arc::new(raw_colors),
        normal_lighting,
    }
}

/// Gathers the visible clouds into a snapshot for the render thread.
pub fn snapshot(
    project: &Project,
    cache: &mut Vec<(u64, PackedCloud)>,
    viewport: [f32; 2],
    target_format: wgpu::TextureFormat,
) -> ViewSnapshot {
    snapshot_filtered(project, cache, viewport, target_format, None)
}

/// Gathers visible clouds (or a single `only_cloud` for split comparison) into a snapshot.
pub fn snapshot_filtered(
    project: &Project,
    cache: &mut Vec<(u64, PackedCloud)>,
    viewport: [f32; 2],
    target_format: wgpu::TextureFormat,
    only_cloud: Option<u64>,
) -> ViewSnapshot {
    let mut clouds = Vec::new();
    let mut live: Vec<u64> = Vec::with_capacity(project.scenes.len());
    for scene in &project.scenes {
        let id = scene.cloud.id;
        live.push(id);
        if let Some(target_id) = only_cloud {
            if id != target_id {
                continue;
            }
        } else if !project.tree.is_visible(id) {
            continue;
        }
        let spec = project.color_spec(id).unwrap_or(RenderColorSpec::Rgb);
        // Repack only when the geometry revision or the colour spec changed.
        let hit = cache.iter().position(|(cid, p)| {
            *cid == id && p.matches_lit(&scene.cloud, &spec, project.view.normal_lighting)
        });
        let packed = match hit {
            Some(i) => {
                let packed = cache[i].1.clone();
                // Refresh the LRU position of the entry.
                let entry = cache.remove(i);
                cache.push(entry);
                packed
            }
            None => {
                let packed = pack_cloud_lit(id, &scene.cloud, &spec, project.view.normal_lighting);
                cache.retain(|(cid, _)| *cid != id);
                cache.push((id, packed.clone()));
                packed
            }
        };
        clouds.push(packed.to_snapshot(id, scene.cloud.meta.opacity));
    }
    cache.retain(|(id, _)| live.contains(id));
    ViewSnapshot {
        clouds,
        camera: project.camera.clone(),
        view: project.view.clone(),
        viewport,
        target_format,
    }
}

pub const BACKGROUND: [f32; 4] = [0.07, 0.075, 0.086, 1.0];

/// Renders `clouds` offscreen and returns tightly packed RGBA8 rows.
///
/// This is the screenshot path: it builds a throwaway [`PointRenderer`] (so the
/// cache, budget and pipelines of the on-screen renderer are untouched), runs
/// the exact same plan/prepare/render sequence as the viewport and reads the
/// texture back.
pub fn capture_snapshot(
    clouds: &[UploadedCloud],
    width: u32,
    height: u32,
    camera: &crate::render::Camera,
    view: &ViewSettings,
    background: [f32; 4],
    vram_budget: u64,
) -> Result<Vec<u8>, crate::error::Error> {
    let context = crate::render::device::shared()?;
    capture_snapshot_on(
        &context.device,
        &context.queue,
        clouds,
        width,
        height,
        camera,
        view,
        background,
        vram_budget,
    )
}

/// Like [`capture_snapshot`], but reuses an existing device and queue.
///
/// Callers that already own a GPU context (the CLI exporter, tests, future
/// tools) should prefer this so the process creates only one adapter.
pub fn capture_snapshot_on(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    clouds: &[UploadedCloud],
    width: u32,
    height: u32,
    camera: &crate::render::Camera,
    view: &ViewSettings,
    background: [f32; 4],
    vram_budget: u64,
) -> Result<Vec<u8>, crate::error::Error> {
    let (width, height) = (width.max(1), height.max(1));
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gnista-capture-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view_tex = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let mut renderer = PointRenderer::build(device, queue.clone(), format, vram_budget);
    let refs: Vec<&UploadedCloud> = clouds.iter().collect();
    let budget = view.point_budget.max(1_000) * VERTEX_BYTES as u64;
    renderer.set_budget(budget);
    let mut probe = renderer.cache_mut().clone();
    let mut plan = plan_frame(
        &refs,
        &|_| true,
        camera,
        [width as f32, height as f32],
        view,
        &mut probe,
    );
    for cloud in refs.iter().copied() {
        renderer.ensure_resident(cloud, &plan);
    }
    plan = plan_frame(
        &refs,
        &|_| true,
        camera,
        [width as f32, height as f32],
        view,
        renderer.cache_mut(),
    );
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("gnista-capture"),
    });
    renderer.prepare_frame(&mut encoder, [width, height], &plan, camera, view, &refs);
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("gnista-capture-colour"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view_tex,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: background[0] as f64,
                        g: background[1] as f64,
                        b: background[2] as f64,
                        a: background[3] as f64,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        renderer.render_into_with_depth(&mut pass, [width, height], &plan, camera, view, &refs);
    }
    let (unpadded_row, padded_row) = readback_rows(width);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gnista-capture-readback"),
        size: (padded_row * height as usize) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row as u32),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| crate::error::Error::invalid(format!("waiting for the GPU: {e}")))?;
    rx.recv()
        .map_err(|_| crate::error::Error::invalid("the read-back was dropped"))?
        .map_err(|e| crate::error::Error::invalid(format!("cannot map the read-back: {e}")))?;
    let mut rgba = Vec::with_capacity(unpadded_row * height as usize);
    {
        let mapped = readback
            .slice(..)
            .get_mapped_range()
            .map_err(|e| crate::error::Error::invalid(format!("read-back view: {e}")))?;
        unpack_rows(&mapped, unpadded_row, padded_row, height, &mut rgba);
    }
    readback.unmap();
    Ok(rgba)
}

/// Byte widths of one image row before and after the 256-byte copy alignment.
fn readback_rows(width: u32) -> (usize, usize) {
    let unpadded = width as usize * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
    (unpadded, unpadded.div_ceil(align) * align)
}

/// Copies the valid pixels out of a row-padded texture read-back.
fn unpack_rows(mapped: &[u8], unpadded: usize, padded: usize, height: u32, out: &mut Vec<u8>) {
    if padded == unpadded {
        out.extend_from_slice(&mapped[..unpadded * height as usize]);
        return;
    }
    for row in 0..height as usize {
        let start = row * padded;
        out.extend_from_slice(&mapped[start..start + unpadded]);
    }
}

/// How the drag gesture in the viewport selects points.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SelectMode {
    #[default]
    Lasso,
    Box,
}

/// Every dockable pane of the workstation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Tab {
    /// The 3D view: the central pane of the workstation.
    View,
    /// The scene hierarchy.
    SceneTree,
    /// Camera & point budget, rarer settings.
    Properties,
    /// Operation log.
    Console,
    /// Measurements and volumes.
    Measurements,
    /// Cross-section profile of the clipped slab.
    Profile,
    /// Histogram of the colourised scalar field.
    Histogram,
}

impl Tab {
    /// Every pane, in menu order.
    pub const ALL: [Tab; 7] = [
        Tab::View,
        Tab::SceneTree,
        Tab::Properties,
        Tab::Console,
        Tab::Measurements,
        Tab::Profile,
        Tab::Histogram,
    ];

    pub fn title(&self) -> &'static str {
        match self {
            Tab::View => "3D View",
            Tab::SceneTree => "Scene",
            Tab::Properties => "Properties",
            Tab::Console => "Console",
            Tab::Measurements => "Measurements",
            Tab::Profile => "Profile",
            Tab::Histogram => "Histogram",
        }
    }
}

/// The docked layout of the workstation.
///
/// The 3D view lives *inside* this dock area as [`Tab::View`]: the tab body
/// hands its rectangle back to [`Viewport::view_inside`], so panes stay
/// draggable and resizable while the view keeps the whole remaining area.
pub struct DockHost {
    pub dock: DockState<Tab>,
    /// Area the dock occupies this frame (leaves and separators).
    pub frame_rect: Rect,
    /// Largest rectangle no leaf overlaps: where the 3D view is drawn.
    pub view_rect: Rect,
}

impl Default for DockHost {
    fn default() -> Self {
        // View first, then carve the side panels out of the root; the order
        // keeps the 3D view as a normal dock tab so it stays resizable and
        // draggable like every other pane.
        let mut dock = DockState::new(vec![Tab::View]);
        let surface = dock.main_surface_mut();
        let [view, left] = surface.split_left(NodeIndex::root(), 0.78, vec![Tab::SceneTree]);
        let [view, right] =
            surface.split_right(view, 0.76, vec![Tab::Properties, Tab::Measurements]);
        let [view, _bottom] = surface.split_below(view, 0.76, vec![Tab::Console]);
        let [_properties, data] =
            surface.split_below(right, 0.55, vec![Tab::Profile, Tab::Histogram]);
        let _ = (view, left, data);
        Self {
            dock,
            frame_rect: Rect::ZERO,
            view_rect: Rect::ZERO,
        }
    }
}

impl DockHost {
    /// Wraps a layout, used by tests and the preset menu.
    pub fn new(dock: DockState<Tab>) -> Self {
        Self {
            dock,
            frame_rect: Rect::ZERO,
            view_rect: Rect::ZERO,
        }
    }
}

/// Persistent viewport interaction state.
#[derive(Default)]
pub struct Viewport {
    pub stats: Arc<Mutex<FrameStats>>,
    pub select_mode: SelectMode,
    pub measure_tool: Option<MeasureTool>,
    /// Screen-space polygon while the user drags a lasso.
    pub drag: Vec<Pos2>,
    /// Screen-space rectangle while the user drags a box.
    pub drag_start: Option<Pos2>,
    /// Cached GPU colours per cloud, invalidated by revision or spec changes.
    pub cache: Vec<(u64, PackedCloud)>,
    /// Shared with the paint callback so `paint` reuses `prepare`'s plan.
    pub plan_slot: Arc<PlanSlot>,
    /// Docked layout of every pane.
    pub dock: DockHost,
}

impl Viewport {
    pub fn stats(&self) -> FrameStats {
        self.stats.lock().map(|s| *s).unwrap_or_default()
    }

    /// Draws the docked workbench and the 3D view inside it, and handles
    /// navigation, picking and selection.
    ///
    /// `panes` renders the content of every dock tab; it receives this
    /// viewport so a tab can read or change the camera and selection.
    pub fn ui(
        &mut self,
        ui: &mut Ui,
        project: &mut Project,
        render_state: Option<&RenderState>,
        panes: &mut (dyn FnMut(&mut Ui, Tab, &mut Project) + Sync),
    ) -> Response {
        // The dock fills the remaining space; its view rectangle is known
        // only after the leaves of this frame are laid out, so the 3D view
        // draws itself from the tab bodies through `reentry`.
        self.dock.frame_rect = ui.available_rect_before_wrap();
        let mut view_rect = self.dock.view_rect;
        {
            let viewport_ptr: *mut Viewport = self;
            let dock_host: &mut DockHost = &mut self.dock;
            let mut reentry = |ui: &mut Ui, tab: Tab, rect: Rect, project: &mut Project| {
                // SAFETY: the closure is only called from the tab bodies
                // inside `DockArea::show_inside` below, while this frame
                // still owns the viewport exclusively.
                let viewport: &mut Viewport = unsafe { &mut *viewport_ptr };
                match tab {
                    Tab::View => viewport.view_inside(ui, rect, project, render_state),
                    Tab::Profile => crate::ui::data_views::profile(ui, project, rect),
                    Tab::Histogram => crate::ui::data_views::histogram(ui, project, rect),
                    _ => {}
                }
            };
            let mut pane = Pane {
                project,
                panes,
                view_rect,
                reentry: &mut reentry,
            };
            let style = DockStyle::from_egui(ui.style().as_ref());
            DockArea::new(&mut dock_host.dock)
                .style(style)
                .show_close_buttons(false)
                .show_leaf_close_all_buttons(false)
                .show_leaf_collapse_buttons(false)
                .show_add_buttons(false)
                .show_inside(ui, &mut pane);
            view_rect = pane.view_rect;
            let _ = dock_host;
        }
        self.dock.view_rect = view_rect;
        ui.response()
    }

    /// Draws the clouds into `rect` (the view area of the dock) and runs the
    /// navigation, picking and overlay passes for it.
    pub fn view_inside(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        project: &mut Project,
        render_state: Option<&RenderState>,
    ) {
        if rect.width() < 2.0 || rect.height() < 2.0 {
            return;
        }
        let response = ui.interact(
            rect,
            egui::Id::unique("gnista-view"),
            Sense::click_and_drag(),
        );
        ui.painter()
            .rect_filled(rect, 0.0, crate::ui::theme::VIEWPORT_BG);
        // A gradient is painted *behind* the paint callback, so the GPU pass
        // still clears to the viewport colour and blends the splats over it.
        crate::ui::sky::show(ui, rect, &project.view);
        self.navigate(ui, &response, rect, project);
        self.pick_and_select(ui, &response, rect, project);
        self.draw_overlays(ui, rect, project);
        self.push_callback(ui, rect, project, render_state);
    }

    fn navigate(&mut self, ui: &mut Ui, response: &Response, rect: Rect, project: &mut Project) {
        if !ui.rect_contains_pointer(rect) && !response.dragged() {
            project.cursor = None;
            project.picked_point = None;
            return;
        }
        if project.split_compare.enabled {
            let div_x =
                rect.left() + rect.width() * project.split_compare.divider.clamp(0.08, 0.92);
            let handle_rect =
                Rect::from_center_size(Pos2::new(div_x, rect.center().y), egui::vec2(26.0, 56.0));
            let div_resp = ui.interact(
                handle_rect,
                egui::Id::unique("gnista-split-divider"),
                Sense::drag(),
            );
            if div_resp.dragged() {
                if let Some(pos) = ui.input(|i| i.pointer.hover_pos()) {
                    project.split_compare.divider =
                        ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.08, 0.92);
                }
                return;
            }
        }
        let drag = ui.input(|i| i.pointer.delta());
        let modifiers = ui.input(|i| i.modifiers);
        if modifiers.shift {
            // Shift is reserved for the selection gesture.
            return;
        }
        if response.dragged_by(egui::PointerButton::Middle)
            || (response.dragged_by(egui::PointerButton::Primary) && modifiers.alt)
        {
            let scale = project.camera.distance.max(1e-6) * 0.0015;
            project
                .camera
                .pan(-drag.x as f64 * scale, drag.y as f64 * scale);
        } else if response.dragged_by(egui::PointerButton::Secondary)
            || (response.dragged_by(egui::PointerButton::Primary) && self.measure_tool.is_none())
        {
            project
                .camera
                .orbit(-drag.x as f64 * 0.008, -drag.y as f64 * 0.008);
        }
        // The interaction rect is the view area, so hover covers only it.
        let hovering = ui.rect_contains_pointer(rect);
        if hovering {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                project.camera.zoom((-scroll as f64 * 0.002).exp());
            }
        }
    }

    fn pick_and_select(
        &mut self,
        ui: &mut Ui,
        response: &Response,
        rect: Rect,
        project: &mut Project,
    ) {
        let Some(pointer) = response.hover_pos() else {
            return;
        };
        let local = [pointer.x - rect.left(), pointer.y - rect.top()];
        let viewport = [rect.width().max(1.0), rect.height().max(1.0)];
        if let Some(hit) = pick_point_detail(project, viewport, local) {
            project.cursor = Some(hit.pos);
            project.picked_point = Some(hit);
        } else {
            project.picked_point = None;
        }
        if self.measure_tool.is_some()
            && response.clicked()
            && let Some(p) = project.cursor
        {
            self.push_measure(project, p);
        }
        // Shift + primary drag is the selection gesture (lasso or box); plain
        // primary drag orbits, so selection never fights navigation.
        let selecting =
            ui.input(|i| i.modifiers.shift) && response.dragged_by(egui::PointerButton::Primary);
        if selecting {
            if self.drag.is_empty() {
                let start = ui.input(|i| i.pointer.press_origin()).unwrap_or(pointer);
                self.drag_start = Some(start);
            }
            self.drag.push(Pos2::new(local[0], local[1]));
            ui.ctx().request_repaint();
        }
        if response.drag_stopped() && !self.drag.is_empty() {
            let polygon: Vec<[f32; 2]> = match (self.select_mode, self.drag_start) {
                (SelectMode::Box, Some(start)) => {
                    let to_local = |p: Pos2| [p.x - rect.left(), p.y - rect.top()];
                    let a = to_local(start);
                    let b = to_local(*self.drag.last().unwrap_or(&start));
                    vec![[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]]
                }
                _ => self.drag.iter().map(|p| [p.x, p.y]).collect(),
            };
            self.drag.clear();
            self.drag_start = None;
            apply_selection(project, viewport, &polygon, self.select_mode);
        }
    }

    fn push_measure(&mut self, project: &mut Project, p: [f64; 3]) {
        let Some(tool) = self.measure_tool else {
            return;
        };
        match tool {
            MeasureTool::Polyline => {
                if let Some(line) = project.measurements.polylines.last_mut() {
                    line.push(p);
                } else {
                    let mut line = crate::ops::measure::Polyline::default();
                    line.push(p);
                    project.measurements.polylines.push(line);
                }
            }
            other => project.measurements.push_pick(p, other),
        }
        project.last_status = format!("Picked ({:.3}, {:.3}, {:.3})", p[0], p[1], p[2]);
    }

    fn draw_overlays(&self, ui: &mut Ui, rect: Rect, project: &Project) {
        let painter = ui.painter_at(rect);
        let viewport = [rect.width().max(1.0), rect.height().max(1.0)];
        let to_screen = |p: [f64; 3]| -> Option<Pos2> {
            crate::render::projection::project_point(&project.camera, viewport, p)
                .map(|(x, y, _)| rect.left_top() + egui::vec2(x, y))
        };
        let stroke = Stroke::new(1.2, crate::ui::theme::ACCENT);
        for seg in &project.measurements.segments {
            if let (Some(a), Some(b)) = (to_screen(seg.from), to_screen(seg.to)) {
                painter.line_segment([a, b], stroke);
                painter.circle_filled(a, 2.5, Color32::WHITE);
                painter.circle_filled(b, 2.5, Color32::WHITE);
                painter.text(
                    (a + b.to_vec2()) / 2.0,
                    egui::Align2::CENTER_BOTTOM,
                    format!("{:.3}", seg.length),
                    egui::FontId::monospace(11.0),
                    Color32::WHITE,
                );
            }
        }
        for line in &project.measurements.polylines {
            for seg in line.segments() {
                if let (Some(a), Some(b)) = (to_screen(seg.from), to_screen(seg.to)) {
                    painter.line_segment([a, b], Stroke::new(1.2, crate::ui::theme::WARNING));
                }
            }
        }
        for angle in &project.measurements.angles {
            if let (Some(a), Some(v), Some(b)) = (
                to_screen(angle.a),
                to_screen(angle.vertex),
                to_screen(angle.b),
            ) {
                painter.line_segment([v, a], Stroke::new(1.2, crate::ui::theme::SUCCESS));
                painter.line_segment([v, b], Stroke::new(1.2, crate::ui::theme::SUCCESS));
                painter.text(
                    v,
                    egui::Align2::CENTER_TOP,
                    format!("{:.2} deg", angle.degrees),
                    egui::FontId::monospace(11.0),
                    Color32::WHITE,
                );
            }
        }
        for p in &project.measurements.pending {
            if let Some(s) = to_screen(*p) {
                painter.circle_stroke(s, 4.0, Stroke::new(1.0, Color32::WHITE));
            }
        }
        if self.drag.len() > 1 {
            painter.add(Shape::line(
                self.drag.clone(),
                Stroke::new(1.5, crate::ui::theme::ACCENT),
            ));
        }
        if let Some(cursor) = project.cursor
            && let Some(s) = to_screen(cursor)
        {
            painter.circle_stroke(s, 5.0, Stroke::new(1.0, Color32::WHITE));
        }
        if project.view.show_gizmo {
            draw_axis_gizmo(&painter, rect, &project.camera);
            draw_scale_bar(&painter, rect, &project.camera);
            draw_north_arrow(&painter, rect, &project.camera);
        }
        draw_mesh_overlays(&painter, rect, project);
        self.draw_hud(&painter, rect, project);
    }

    fn draw_hud(&self, painter: &egui::Painter, rect: Rect, project: &Project) {
        let pad = 10.0;
        let bg = Color32::from_rgba_unmultiplied(18, 21, 26, 205);
        let border = Stroke::new(1.0, Color32::from_rgb(48, 55, 68));
        let font = egui::FontId::proportional(11.5);
        let mono = egui::FontId::monospace(11.0);

        // Top-left status pill: navigation / tool / projection / EDL.
        let tool_label: String = if let Some(m) = self.measure_tool {
            match m {
                MeasureTool::Point => "Measure: Point",
                MeasureTool::Segment => "Measure: Distance",
                MeasureTool::Polyline => "Measure: Polyline",
                MeasureTool::Angle => "Measure: Angle",
                MeasureTool::Volume => "Measure: 2.5D Volume",
            }
            .to_string()
        } else {
            let nav = match project.camera.mode {
                crate::render::NavigationMode::Orbit => "Orbit",
                crate::render::NavigationMode::Pan => "Pan",
                crate::render::NavigationMode::FirstPerson => "Fly",
            };
            match self.select_mode {
                SelectMode::Box => format!("{nav} · Shift+Box"),
                SelectMode::Lasso => format!("{nav} · Shift+Lasso"),
            }
        };
        let proj_label = match project.camera.projection {
            crate::render::Projection::Perspective => "Persp",
            crate::render::Projection::Orthographic => "Ortho",
        };
        let edl_label = if project.view.edl.enabled {
            "EDL"
        } else {
            "Flat"
        };
        let pill_text = format!("{tool_label}  |  {proj_label}  |  {edl_label}");
        let galley = painter.layout_no_wrap(pill_text, font.clone(), crate::ui::theme::TEXT);
        let pill_rect = Rect::from_min_size(
            Pos2::new(rect.left() + pad, rect.top() + pad),
            galley.size() + egui::vec2(16.0, 10.0),
        );
        painter.rect(pill_rect, 6.0, bg, border, egui::StrokeKind::Inside);
        painter.galley(
            pill_rect.min + egui::vec2(8.0, 5.0),
            galley,
            crate::ui::theme::TEXT,
        );

        // Bottom-left scalar colorbar legend when primary cloud uses a scalar ramp.
        let mut bottom_offset = rect.bottom() - pad;
        if let Some(id) = project.primary_cloud()
            && project.tree.is_visible(id)
            && let Some(RenderColorSpec::Scalar {
                attribute,
                map,
                min,
                max,
                ..
            }) = project.color_spec(id)
        {
            let title = if let crate::cloud::ScalarAttribute::Field(idx) = attribute {
                project
                    .tree
                    .cloud(id)
                    .and_then(|c| c.scalar_fields.get(idx))
                    .map(|f| f.name.clone())
                    .unwrap_or_else(|| attribute.label())
            } else {
                attribute.label()
            };
            let card_w = 210.0;
            let card_h = 46.0;
            let card_rect = Rect::from_min_size(
                Pos2::new(rect.left() + pad, bottom_offset - card_h),
                egui::vec2(card_w, card_h),
            );
            painter.rect(card_rect, 6.0, bg, border, egui::StrokeKind::Inside);
            painter.text(
                card_rect.min + egui::vec2(8.0, 6.0),
                egui::Align2::LEFT_TOP,
                format!("{title} ({})", map.name()),
                font.clone(),
                crate::ui::theme::TEXT,
            );
            let bar_rect = Rect::from_min_size(
                card_rect.min + egui::vec2(8.0, 22.0),
                egui::vec2(card_w - 16.0, 8.0),
            );
            let steps = 32;
            let step_w = bar_rect.width() / steps as f32;
            for i in 0..steps {
                let t = i as f32 / (steps - 1) as f32;
                let rgb = map.sample(t);
                let seg = Rect::from_min_size(
                    Pos2::new(bar_rect.left() + i as f32 * step_w, bar_rect.top()),
                    egui::vec2(step_w + 0.5, bar_rect.height()),
                );
                painter.rect_filled(seg, 0.0, Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
            }
            painter.text(
                Pos2::new(bar_rect.left(), bar_rect.bottom() + 2.0),
                egui::Align2::LEFT_TOP,
                format!("{min:.3}"),
                mono.clone(),
                crate::ui::theme::MUTED,
            );
            painter.text(
                Pos2::new(bar_rect.right(), bar_rect.bottom() + 2.0),
                egui::Align2::RIGHT_TOP,
                format!("{max:.3}"),
                mono.clone(),
                crate::ui::theme::MUTED,
            );
            bottom_offset = card_rect.top() - 6.0;
        }

        // Picked-point attribute inspector card above the legend.
        if let Some(hit) = &project.picked_point {
            let mut lines = vec![
                format!("{}  #{}", hit.cloud_name, hit.index),
                format!(
                    "XYZ  {:.3}, {:.3}, {:.3}",
                    hit.pos[0], hit.pos[1], hit.pos[2]
                ),
            ];
            if let Some(rgb) = hit.rgb {
                lines.push(format!("RGB  {}, {}, {}", rgb[0], rgb[1], rgb[2]));
            }
            if let Some(intensity) = hit.intensity {
                lines.push(format!("Int  {intensity:.2}"));
            }
            if let Some((code, name)) = &hit.classification {
                lines.push(format!("Cls  {name} ({code})"));
            }
            if let Some((name, val)) = &hit.scalar {
                lines.push(format!("{name}  {val:.4}"));
            }
            let text = lines.join("\n");
            let galley = painter.layout_no_wrap(text, mono, crate::ui::theme::TEXT);
            let card_size = galley.size() + egui::vec2(16.0, 12.0);
            let card_rect = Rect::from_min_size(
                Pos2::new(rect.left() + pad, bottom_offset - card_size.y),
                card_size,
            );
            painter.rect(card_rect, 6.0, bg, border, egui::StrokeKind::Inside);
            painter.galley(
                card_rect.min + egui::vec2(8.0, 6.0),
                galley,
                crate::ui::theme::TEXT,
            );
        }
    }

    fn push_callback(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        project: &Project,
        render_state: Option<&RenderState>,
    ) {
        let Some(render_state) = render_state else {
            return;
        };
        // Register the per-renderer state once; egui hands it back to the
        // callback every frame.
        {
            let mut renderer = render_state.renderer.write();
            if renderer.callback_resources.get::<RendererSlot>().is_none() {
                renderer.callback_resources.insert(RendererSlot::default());
            }
            if renderer
                .callback_resources
                .get::<SecondaryRendererSlot>()
                .is_none()
            {
                renderer
                    .callback_resources
                    .insert(SecondaryRendererSlot::default());
            }
            if renderer.callback_resources.get::<PlanSlot>().is_none() {
                renderer.callback_resources.insert(PlanSlot::default());
            }
        }
        if project.split_compare.enabled {
            let ids = project.tree.ids();
            let left_id = project
                .split_compare
                .left_id
                .or_else(|| ids.first().copied());
            let right_id = project
                .split_compare
                .right_id
                .or_else(|| ids.get(1).copied())
                .or(left_id);
            let mid_x =
                rect.left() + rect.width() * project.split_compare.divider.clamp(0.08, 0.92);
            let left_rect = Rect::from_min_max(rect.min, Pos2::new(mid_x - 1.0, rect.bottom()));
            let right_rect = Rect::from_min_max(Pos2::new(mid_x + 1.0, rect.top()), rect.max);

            let left_snap = Arc::new(snapshot_filtered(
                project,
                &mut self.cache,
                [left_rect.width().max(1.0), left_rect.height().max(1.0)],
                render_state.target_format,
                left_id,
            ));
            let right_snap = Arc::new(snapshot_filtered(
                project,
                &mut self.cache,
                [right_rect.width().max(1.0), right_rect.height().max(1.0)],
                render_state.target_format,
                right_id,
            ));
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                left_rect,
                ViewportCallback {
                    snapshot: left_snap,
                    stats: Arc::clone(&self.stats),
                    plan: Arc::clone(&self.plan_slot),
                    secondary: false,
                },
            ));
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                right_rect,
                ViewportCallback {
                    snapshot: right_snap,
                    stats: Arc::clone(&self.stats),
                    plan: Arc::new(PlanSlot::default()),
                    secondary: true,
                },
            ));
            ui.painter().line_segment(
                [
                    Pos2::new(mid_x, rect.top()),
                    Pos2::new(mid_x, rect.bottom()),
                ],
                Stroke::new(2.0, crate::ui::theme::ACCENT),
            );
            let handle_rect =
                Rect::from_center_size(Pos2::new(mid_x, rect.center().y), egui::vec2(18.0, 42.0));
            ui.painter().rect(
                handle_rect,
                9.0,
                Color32::from_rgb(24, 28, 36),
                Stroke::new(1.5, crate::ui::theme::ACCENT),
                egui::StrokeKind::Inside,
            );
            ui.painter().text(
                handle_rect.center(),
                egui::Align2::CENTER_CENTER,
                "⋮",
                egui::FontId::proportional(14.0),
                crate::ui::theme::TEXT,
            );
            return;
        }
        let viewport = [rect.width().max(1.0), rect.height().max(1.0)];
        let snapshot = Arc::new(snapshot(
            project,
            &mut self.cache,
            viewport,
            render_state.target_format,
        ));
        let callback = ViewportCallback {
            snapshot,
            stats: Arc::clone(&self.stats),
            plan: Arc::clone(&self.plan_slot),
            secondary: false,
        };
        ui.painter()
            .add(egui_wgpu::Callback::new_paint_callback(rect, callback));
    }
}

/// Projects visible 3D triangle meshes as wireframe overlays in the viewport.
fn draw_mesh_overlays(painter: &egui::Painter, rect: Rect, project: &Project) {
    if project.meshes.is_empty() {
        return;
    }
    let viewport = [rect.width().max(1.0), rect.height().max(1.0)];
    let stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(88, 166, 255, 130));
    let proj = |p: [f64; 3]| -> Option<Pos2> {
        crate::render::projection::project_point(&project.camera, viewport, p)
            .map(|(x, y, _)| Pos2::new(rect.left() + x, rect.top() + y))
    };
    for (_name, mesh, visible) in &project.meshes {
        if !*visible || mesh.triangles.is_empty() {
            continue;
        }
        let stride = (mesh.triangles.len() / 20_000).max(1);
        for tri in mesh.triangles.iter().step_by(stride) {
            let (Some(a), Some(b), Some(c)) = (
                proj(mesh.vertices[tri[0] as usize]),
                proj(mesh.vertices[tri[1] as usize]),
                proj(mesh.vertices[tri[2] as usize]),
            ) else {
                continue;
            };
            painter.line_segment([a, b], stroke);
            painter.line_segment([b, c], stroke);
            painter.line_segment([c, a], stroke);
        }
    }
}

/// Nearest point under the cursor across all visible clouds.
pub fn pick_point(project: &Project, viewport: [f32; 2], cursor: [f32; 2]) -> Option<[f64; 3]> {
    pick_point_detail(project, viewport, cursor).map(|hit| hit.pos)
}

/// Nearest point under the cursor together with its cloud and attributes.
pub fn pick_point_detail(
    project: &Project,
    viewport: [f32; 2],
    cursor: [f32; 2],
) -> Option<crate::project::PickedPoint> {
    let mut best: Option<(f64, u64, usize, [f64; 3])> = None;
    for scene in &project.scenes {
        if !project.tree.is_visible(scene.cloud.id) {
            continue;
        }
        // Only points near the cursor are tested: the screen-space distance
        // is computed on a strided subsample first, then refined.
        let data = &scene.cloud.data;
        let stride = (data.len() / 20_000).max(1);
        let mut candidate = None;
        let mut best_d = f32::INFINITY;
        for i in (0..data.len()).step_by(stride) {
            let p = [data.x[i], data.y[i], data.z[i]];
            if !point_clip(&project.view, &p) {
                continue;
            }
            if let Some((px, py, _)) =
                crate::render::projection::project_point(&project.camera, viewport, p)
            {
                let d = (px - cursor[0]).powi(2) + (py - cursor[1]).powi(2);
                if d < best_d {
                    best_d = d;
                    candidate = Some((i, p));
                }
            }
        }
        let Some((centre, _)) = candidate else {
            continue;
        };
        let lo = centre.saturating_sub(stride);
        let hi = (centre + stride + 1).min(data.len());
        for i in lo..hi {
            let p = [data.x[i], data.y[i], data.z[i]];
            if !point_clip(&project.view, &p) {
                continue;
            }
            if let Some((px, py, depth)) =
                crate::render::projection::project_point(&project.camera, viewport, p)
            {
                let d = (px - cursor[0]).powi(2) + (py - cursor[1]).powi(2);
                if best
                    .as_ref()
                    .map(|(bd, _, _, _)| d < *bd as f32)
                    .unwrap_or(true)
                {
                    let _ = depth;
                    best = Some((d as f64, scene.cloud.id, i, p));
                }
            }
        }
    }
    let (_, cloud_id, index, pos) = best?;
    let cloud = project.tree.cloud(cloud_id)?;
    let rgb = cloud.data.rgb.as_ref().and_then(|v| v.get(index).copied());
    let intensity = cloud
        .data
        .intensity
        .as_ref()
        .and_then(|v| v.get(index).copied());
    let classification = cloud
        .data
        .classification
        .as_ref()
        .and_then(|v| v.get(index).copied())
        .map(|code| {
            let name = cloud
                .class_table
                .get(code)
                .map(|c| c.name.clone())
                .unwrap_or_else(|| format!("Class {code}"));
            (code, name)
        });
    let scalar = match project.color_spec(cloud_id) {
        Some(RenderColorSpec::Scalar {
            attribute: crate::cloud::ScalarAttribute::Field(fi),
            ..
        }) => cloud
            .scalar_fields
            .get(fi)
            .and_then(|f| f.values.get(index).map(|v| (f.name.clone(), *v))),
        _ => None,
    };
    Some(crate::project::PickedPoint {
        cloud_id,
        cloud_name: cloud.meta.name.clone(),
        index,
        pos,
        rgb,
        intensity,
        classification,
        scalar,
    })
}

/// Selects every point whose screen projection falls inside `polygon`.
pub fn apply_selection(
    project: &mut Project,
    viewport: [f32; 2],
    polygon: &[[f32; 2]],
    mode: SelectMode,
) {
    if polygon.len() < 3 {
        return;
    }
    let ids = project.tree.selected_ids();
    let ids = if ids.is_empty() {
        project.tree.ids()
    } else {
        ids
    };
    let mut total = 0;
    for id in ids {
        let Some(scene) = project.scene(id) else {
            continue;
        };
        let data = &scene.cloud.data;
        let mut mask = vec![false; data.len()];
        for i in 0..data.len() {
            let p = [data.x[i], data.y[i], data.z[i]];
            if !point_clip(&project.view, &p) {
                continue;
            }
            if let Some((px, py, _)) =
                crate::render::projection::project_point(&project.camera, viewport, p)
            {
                mask[i] = match mode {
                    SelectMode::Lasso => point_in_polygon([px, py], polygon),
                    SelectMode::Box => {
                        let min_x = polygon.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
                        let max_x = polygon
                            .iter()
                            .map(|p| p[0])
                            .fold(f32::NEG_INFINITY, f32::max);
                        let min_y = polygon.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
                        let max_y = polygon
                            .iter()
                            .map(|p| p[1])
                            .fold(f32::NEG_INFINITY, f32::max);
                        px >= min_x && px <= max_x && py >= min_y && py <= max_y
                    }
                };
            }
        }
        total += mask.iter().filter(|v| **v).count();
        if let Some(cloud) = project.tree.cloud_mut(id) {
            cloud.selection = Some(mask);
        }
    }
    project.last_status = format!("{total} points selected");
}

/// Rounds `value` to the nearest 1/2/5 × 10ⁿ step, the usual scale-bar
/// progression.
fn nice_length(value: f64) -> f64 {
    if !value.is_finite() || value <= 0.0 {
        return 1.0;
    }
    let exponent = value.log10().floor();
    let base = 10f64.powf(exponent);
    let fraction = value / base;
    let step = if fraction < 1.5 {
        1.0
    } else if fraction < 3.5 {
        2.0
    } else if fraction < 7.5 {
        5.0
    } else {
        10.0
    };
    step * base
}

fn trim_number(value: f64) -> String {
    let text = format!("{value:.3}");
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Human label for a world length, assuming metres like every point-cloud
/// tool that does not carry units.
fn format_length(value: f64) -> String {
    if value >= 1000.0 {
        format!("{} km", trim_number(value / 1000.0))
    } else if value >= 1.0 || value == 0.0 {
        format!("{} m", trim_number(value))
    } else {
        format!("{} cm", trim_number(value * 100.0))
    }
}

/// Scale bar in the lower-left corner: a round world length whose pixel
/// length is chosen from the camera's world-units-per-screen-height.
fn draw_scale_bar(painter: &egui::Painter, rect: Rect, camera: &crate::render::Camera) {
    if rect.width() < 90.0 || rect.height() < 60.0 {
        return;
    }
    let world_height = match camera.projection {
        crate::render::Projection::Perspective => {
            camera.distance.max(1e-9) * camera.world_per_unit()
        }
        crate::render::Projection::Orthographic => camera.ortho_height.max(1e-9),
    };
    let world_per_pixel = world_height / rect.height() as f64;
    let target = (rect.width() as f64 * 0.28).clamp(50.0, 140.0);
    let world = nice_length(world_per_pixel * target);
    let length = (world / world_per_pixel) as f32;
    if !length.is_finite() || length <= 1.0 {
        return;
    }
    let y = rect.bottom() - 18.0;
    let x0 = rect.left() + 16.0;
    let x1 = x0 + length.min(rect.width() - 40.0);
    let stroke = Stroke::new(1.5, Color32::WHITE);
    painter.line_segment([egui::pos2(x0, y), egui::pos2(x1, y)], stroke);
    painter.line_segment([egui::pos2(x0, y - 5.0), egui::pos2(x0, y + 5.0)], stroke);
    painter.line_segment([egui::pos2(x1, y - 5.0), egui::pos2(x1, y + 5.0)], stroke);
    painter.text(
        egui::pos2((x0 + x1) / 2.0, y - 7.0),
        egui::Align2::CENTER_BOTTOM,
        format_length(world),
        egui::FontId::monospace(11.0),
        Color32::WHITE,
    );
}

/// Small "N" arrow pointing towards world +Y, drawn beside the axis gizmo.
fn draw_north_arrow(painter: &egui::Painter, rect: Rect, camera: &crate::render::Camera) {
    if rect.width() < 90.0 || rect.height() < 90.0 {
        return;
    }
    let base = egui::pos2(rect.left() + 26.0, rect.top() + 40.0);
    let (r, u) = (camera.right(), camera.up());
    let (sx, sy) = (r[1] as f32, -u[1] as f32);
    let len = (sx * sx + sy * sy).sqrt();
    let color = Color32::from_rgb(120, 210, 110);
    if len < 0.08 {
        // Looking straight up or down: draw a ring so north stays visible.
        painter.circle_stroke(base, 9.0, Stroke::new(1.5, color));
        painter.text(
            base,
            egui::Align2::CENTER_CENTER,
            "N",
            egui::FontId::proportional(10.0),
            color,
        );
        return;
    }
    let dir = egui::vec2(sx / len, sy / len);
    let tip = base + dir * 22.0;
    let side = egui::vec2(-dir.y, dir.x);
    painter.line_segment([base, tip], Stroke::new(1.8, color));
    painter.add(Shape::convex_polygon(
        vec![
            tip,
            tip - dir * 8.0 + side * 4.0,
            tip - dir * 8.0 - side * 4.0,
        ],
        color,
        Stroke::NONE,
    ));
    painter.text(
        base - dir * 10.0,
        egui::Align2::CENTER_CENTER,
        "N",
        egui::FontId::proportional(10.0),
        color,
    );
}

/// Orientation gizmo: three coloured axis arrows showing where world X/Y/Z
/// point on screen. Axes pointing away from the viewer are drawn first.
fn draw_axis_gizmo(painter: &egui::Painter, rect: Rect, camera: &crate::render::Camera) {
    let origin = egui::pos2(rect.right() - 52.0, rect.top() + 52.0);
    let (r, u, f) = (camera.right(), camera.up(), camera.forward());
    let mut axes = [
        ([1.0f64, 0.0, 0.0], Color32::from_rgb(235, 92, 92), "X"),
        ([0.0f64, 1.0, 0.0], Color32::from_rgb(120, 210, 110), "Y"),
        ([0.0f64, 0.0, 1.0], Color32::from_rgb(110, 160, 240), "Z"),
    ];
    axes.sort_by(|a, b| {
        let da = a.0[0] * f[0] + a.0[1] * f[1] + a.0[2] * f[2];
        let db = b.0[0] * f[0] + b.0[1] * f[1] + b.0[2] * f[2];
        da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
    });
    for (dir, color, label) in axes {
        let sx = (dir[0] * r[0] + dir[1] * r[1] + dir[2] * r[2]) as f32;
        let sy = (dir[0] * u[0] + dir[1] * u[1] + dir[2] * u[2]) as f32;
        let tip = origin + egui::vec2(sx, -sy) * 30.0;
        painter.line_segment([origin, tip], Stroke::new(2.0, color));
        painter.circle_filled(tip, 7.0, color);
        painter.text(
            tip,
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::proportional(10.0),
            Color32::BLACK,
        );
    }
}

/// Even-odd rule point-in-polygon test, used by the lasso.
pub fn point_in_polygon(p: [f32; 2], polygon: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let n = polygon.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (polygon[i][0], polygon[i][1]);
        let (xj, yj) = (polygon[j][0], polygon[j][1]);
        if (yi > p[1]) != (yj > p[1]) {
            let t = (p[1] - yi) / (yj - yi);
            if p[0] < xi + t * (xj - xi) {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Keeps the flat-node type reachable for tests that build single-leaf clouds.
pub fn single_leaf(points: u32) -> FlatNode {
    FlatNode::single_leaf(points)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lasso_contains_centre() {
        let square = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        assert!(point_in_polygon([5.0, 5.0], &square));
        assert!(!point_in_polygon([15.0, 5.0], &square));
        assert!(!point_in_polygon([-1.0, -1.0], &square));
    }

    #[test]
    fn convex_concave_polygon() {
        // A U shape: the notch between the arms is outside.
        let u = [
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 6.0],
            [4.0, 6.0],
            [4.0, 0.0],
            [6.0, 0.0],
            [6.0, 8.0],
            [0.0, 8.0],
        ];
        assert!(point_in_polygon([1.0, 4.0], &u));
        assert!(point_in_polygon([5.0, 4.0], &u));
        assert!(!point_in_polygon([3.0, 4.0], &u));
    }
}

/// Tab content hook for applications that add widgets below the built-in
/// panels (the CLI and tests pass this).
pub fn no_extra_panes(_: &mut Ui, _: Tab, _: &mut Project) {}

/// Content of the dock tabs.
///
/// The tab viewer only borrows the *dock*, never the viewport: the view draws
/// itself from the tab body of [`Tab::View`] through the `reentry` closure,
/// which can hand out the whole `Viewport` again.
struct Pane<'a> {
    project: &'a mut Project,
    panes: &'a mut (dyn FnMut(&mut Ui, Tab, &mut Project) + Sync),
    /// Solved view rectangle of this frame.
    view_rect: Rect,
    /// Draws one view into `rect` (the 3D clouds or a 2D data view).
    reentry: &'a mut dyn FnMut(&mut Ui, Tab, Rect, &mut Project),
}

/// Largest rectangle of `area` that no dock leaf overlaps.
///
/// Called from the tab bodies, which run after the dock laid its leaves out,
/// so the rects are those of the frame being drawn.
pub fn solve_view_rect(area: Rect, dock: &DockState<Tab>) -> Rect {
    let mut leaves: Vec<Rect> = Vec::new();
    for node in dock.main_surface().iter() {
        if node.is_leaf()
            && node.tabs_count() > 0
            && let Some(rect) = node.rect()
        {
            leaves.push(rect);
        }
    }
    if area.width() <= 1.0 || area.height() <= 1.0 {
        return Rect::ZERO;
    }
    // Candidate cuts along every leaf edge plus the area border.
    let mut xs = vec![area.left(), area.right()];
    let mut ys = vec![area.top(), area.bottom()];
    for leaf in &leaves {
        xs.push(leaf.left());
        xs.push(leaf.right());
        ys.push(leaf.top());
        ys.push(leaf.bottom());
    }
    xs.sort_unstable_by(f32::total_cmp);
    ys.sort_unstable_by(f32::total_cmp);
    let mut best = Rect::ZERO;
    let mut best_area = 0.0f32;
    for (i, x0) in xs.iter().enumerate() {
        for x1 in &xs[i + 1..] {
            if x1 - x0 <= 1.0 {
                continue;
            }
            for (j, y0) in ys.iter().enumerate() {
                for y1 in &ys[j + 1..] {
                    let (w, h) = (x1 - x0, y1 - y0);
                    if w * h <= best_area {
                        continue;
                    }
                    let candidate = Rect::from_min_max(Pos2::new(*x0, *y0), Pos2::new(*x1, *y1));
                    if leaves.iter().any(|leaf| leaf.intersects(candidate)) {
                        continue;
                    }
                    best = candidate;
                    best_area = w * h;
                }
            }
        }
    }
    best
}

impl TabViewer for Pane<'_> {
    type Tab = Tab;

    fn title(&mut self, tab: &mut Tab) -> egui::WidgetText {
        tab.title().into()
    }

    fn id(&mut self, tab: &mut Tab) -> egui::Id {
        egui::Id::unique(("gnista-tab", *tab))
    }

    fn ui(&mut self, ui: &mut Ui, tab: &mut Tab) {
        let rect = ui.available_rect_before_wrap();
        // The 3D view owns its tab body: reserve the rectangle, then let the
        // viewport draw and interact with it. Every other tab is a normal
        // egui panel; the 2D data views draw themselves into the same rect.
        if *tab == Tab::View {
            ui.allocate_rect(rect, Sense::hover());
            self.view_rect = rect;
            (self.reentry)(ui, *tab, rect, self.project);
            return;
        }
        match tab {
            Tab::View => unreachable!("handled above"),
            Tab::SceneTree => {
                if crate::ui::db_tree::show(ui, self.project).is_some() {
                    self.project.last_status = "Cloud selected".to_string();
                }
            }
            Tab::Properties => crate::ui::properties::show(ui, self.project),
            Tab::Console => crate::ui::console::console(ui, self.project),
            Tab::Measurements => crate::ui::console::measurements(ui, self.project),
            Tab::Profile | Tab::Histogram => {}
        }
        (self.panes)(ui, *tab, self.project);
        match tab {
            Tab::Profile | Tab::Histogram => {
                (self.reentry)(ui, *tab, rect, self.project);
            }
            _ => {}
        }
    }
}
#[cfg(test)]
mod overlay_tests {
    use super::*;

    #[test]
    fn scale_bar_rounds_to_one_two_five() {
        assert_eq!(nice_length(0.37), 0.5);
        assert_eq!(nice_length(1.4), 1.0);
        assert_eq!(nice_length(2.6), 2.0);
        assert_eq!(nice_length(6.1), 5.0);
        assert_eq!(nice_length(9.0), 10.0);
        assert_eq!(nice_length(0.0), 1.0);
        assert!(nice_length(f64::NAN).is_finite());
    }

    #[test]
    fn scale_bar_labels_use_readable_units() {
        assert_eq!(format_length(2.5), "2.5 m");
        assert_eq!(format_length(1000.0), "1 km");
        assert_eq!(format_length(0.25), "25 cm");
        assert_eq!(format_length(0.0), "0 m");
    }

    #[test]
    fn every_tab_has_a_title() {
        for tab in [
            Tab::View,
            Tab::SceneTree,
            Tab::Properties,
            Tab::Console,
            Tab::Measurements,
            Tab::Profile,
            Tab::Histogram,
        ] {
            assert!(!tab.title().is_empty());
        }
    }

    #[test]
    fn default_layout_contains_the_view_and_every_pane() {
        let host = DockHost::default();
        let mut tabs: Vec<Tab> = Vec::new();
        for node in host.dock.main_surface().iter() {
            for tab in node.iter_tabs() {
                tabs.push(*tab);
            }
        }
        for expected in [
            Tab::View,
            Tab::SceneTree,
            Tab::Properties,
            Tab::Console,
            Tab::Measurements,
            Tab::Profile,
            Tab::Histogram,
        ] {
            assert!(tabs.contains(&expected), "missing {expected:?}");
        }
        assert_eq!(
            tabs.iter().filter(|tab| **tab == Tab::View).count(),
            1,
            "the 3D view must be unique"
        );
    }
}

#[cfg(test)]
mod readback_tests {
    use super::*;

    #[test]
    fn rows_are_padded_to_the_copy_alignment() {
        assert_eq!(readback_rows(320), (1280, 1280));
        let (unpadded, padded) = readback_rows(401);
        assert_eq!(unpadded, 1604);
        assert_eq!(padded % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize, 0);
        assert!(padded >= unpadded);
    }

    #[test]
    fn unpacking_drops_the_row_padding() {
        let (unpadded, padded) = readback_rows(3); // 12 -> 256 bytes per row
        assert_ne!(unpadded, padded);
        let height = 4u32;
        let mut mapped = vec![0u8; padded * height as usize];
        for row in 0..height as usize {
            for byte in 0..unpadded {
                mapped[row * padded + byte] = (row * 10 + byte) as u8;
            }
            // Garbage in the padding must never leak into the image.
            for byte in unpadded..padded {
                mapped[row * padded + byte] = 0xFF;
            }
        }
        let mut out = Vec::new();
        unpack_rows(&mapped, unpadded, padded, height, &mut out);
        assert_eq!(out.len(), unpadded * height as usize);
        for row in 0..height as usize {
            assert_eq!(
                &out[row * unpadded..(row + 1) * unpadded],
                &mapped[row * padded..row * padded + unpadded]
            );
        }
    }
}
