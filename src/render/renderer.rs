//! GPU renderer for the out-of-core point octree.
//!
//! Every visible chunk is drawn as an instanced quad with one draw call: the
//! octree is traversed on the CPU each frame (screen-space error LOD plus
//! frustum culling), the visible chunk payloads are streamed into VRAM through
//! an LRU cache bounded by the user budget, and the resident chunks of a cloud
//! are stitched into one vertex buffer with `copy_buffer_to_buffer`.
//!
//! Eye-Dome Lighting runs in two passes: a depth-only pass fills a depth
//! target, the shaded pass samples it around each fragment to darken the
//! creases between neighbouring points.

use std::collections::HashMap;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use super::camera::Camera;
use super::culling::Frustum;
use super::projection::{self, Projection};
use super::scene::ViewSettings;
use crate::cloud::Aabb;
use crate::octree::node::FlatNode;
use crate::octree::query::{self, PointCloudView, VisibleChunks};

/// Vertex layout: `f32x3` position relative to the cloud origin plus `u8x4`
/// colour, 16 bytes per point.
pub const VERTEX_BYTES: usize = 16;

/// Depth format of the EDL first pass.
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Clouds at or above this opacity stay in the depth-writing opaque pass.
pub const OPAQUE_CUTOFF: f32 = 0.999;

/// One point as uploaded to the GPU.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuPoint {
    pub pos: [f32; 3],
    pub color: [u8; 4],
}

/// Per-cloud uniform block.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CloudUniforms {
    /// Cloud origin, split so the RTE subtraction stays exact in `f32`.
    pub origin_hi: [f32; 4],
    pub origin_lo: [f32; 4],
    /// `x = point size (px)`, `y = opacity`, `z = translucent flag`,
    /// `w` reserved.
    pub params: [f32; 4],
}

/// One entry of the per-frame draw list: which cloud, in which uniform slot,
/// and whether it belongs to the opaque pass.
#[derive(Clone, Copy, Debug)]
pub struct CloudDraw {
    pub id: u64,
    /// Dynamic offset into the cloud uniform buffer.
    pub offset: u32,
    pub opaque: bool,
}

/// Per-frame uniform block shared by both EDL passes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct FrameUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub eye_hi: [f32; 4],
    pub eye_lo: [f32; 4],
    /// `x, y = viewport size`, `z = EDL strength`, `w = EDL radius`.
    pub viewport: [f32; 4],
    /// `x = EDL enabled`, `y = point size in pixels`, `z/w` reserved.
    pub flags: [f32; 4],
}

/// A cloud's geometry in system RAM, uploaded on demand.
pub struct UploadedCloud {
    pub id: u64,
    /// World-space origin the vertex positions are relative to.
    pub origin: [f64; 3],
    pub data: Vec<GpuPoint>,
    pub nodes: Vec<FlatNode>,
    /// Display opacity in `0.0..=1.0`. `1.0` keeps the cloud in the opaque
    /// pass, anything less moves it to the alpha-blended pass.
    pub opacity: f32,
}

impl UploadedCloud {
    pub fn from_parts(
        id: u64,
        origin: [f64; 3],
        data: Vec<GpuPoint>,
        nodes: Vec<FlatNode>,
    ) -> Self {
        Self {
            id,
            origin,
            data,
            nodes,
            opacity: 1.0,
        }
    }

    /// Same cloud, drawn with `opacity` (`0.0..=1.0`, clamped).
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        self
    }

    /// `true` when the cloud takes part in the translucent pass.
    pub fn is_translucent(&self) -> bool {
        self.opacity < OPAQUE_CUTOFF
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Points of the chunk a leaf node owns.
    ///
    /// Leaf nodes of an imported octree carry their own local chunk ids, while
    /// a freshly built index numbers its leaves in the order the builder
    /// flushed them. Both layouts hold exactly one chunk per leaf and the
    /// leaves are numbered in the same order they were flushed, so a leaf's
    /// chunk is its position among the leaves — not its node index.
    pub fn chunk_points(&self, chunk: u32) -> Option<&[GpuPoint]> {
        let mut offset = 0usize;
        let mut seen = 0u32;
        for node in &self.nodes {
            if node.is_leaf != 1 {
                continue;
            }
            let count = node.point_count as usize;
            if seen == chunk {
                let end = (offset + count).min(self.data.len());
                return Some(&self.data[offset.min(end)..end]);
            }
            seen += 1;
            offset += count;
        }
        None
    }
}

/// GPU buffers for one chunk of points.
#[derive(Clone)]
struct CachedChunk {
    buffer: wgpu::Buffer,
    vertices: u32,
    bytes: u64,
    last_used: u64,
}

/// LRU VRAM cache of chunk buffers, bounded by the user budget.
#[derive(Clone)]
pub struct ChunkCache {
    chunks: HashMap<(u64, u32), CachedChunk>,
    bytes: u64,
    budget: u64,
    tick: u64,
    hits: u64,
    misses: u64,
}

impl ChunkCache {
    pub fn new(budget: u64) -> Self {
        Self {
            chunks: HashMap::new(),
            bytes: 0,
            budget,
            tick: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn budget(&self) -> u64 {
        self.budget
    }

    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// `(hits, misses)` since the cache was created.
    pub fn stats(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }

    pub fn set_budget(&mut self, budget: u64) {
        self.budget = budget;
        self.enforce_budget();
    }

    pub fn clear(&mut self) {
        self.chunks.clear();
        self.bytes = 0;
    }

    pub fn contains(&self, key: (u64, u32)) -> bool {
        self.chunks.contains_key(&key)
    }

    /// The GPU buffer holding a chunk, if it is resident.
    pub fn chunk(&self, id: u64, chunk: u32) -> Option<&wgpu::Buffer> {
        self.chunks.get(&(id, chunk)).map(|c| &c.buffer)
    }

    /// Evicts least recently used chunks until the cache fits the budget.
    pub fn enforce_budget(&mut self) {
        while self.bytes > self.budget && !self.chunks.is_empty() {
            let victim = self
                .chunks
                .iter()
                .min_by_key(|(_, c)| c.last_used)
                .map(|(k, _)| *k);
            match victim {
                Some(k) => {
                    if let Some(c) = self.chunks.remove(&k) {
                        self.bytes = self.bytes.saturating_sub(c.bytes);
                    }
                }
                None => break,
            }
        }
    }

    fn touch(&mut self, key: (u64, u32)) -> Option<u64> {
        self.tick += 1;
        let tick = self.tick;
        match self.chunks.get_mut(&key) {
            Some(c) => {
                c.last_used = tick;
                self.hits += 1;
                Some(c.vertices as u64)
            }
            None => None,
        }
    }

    fn insert(&mut self, key: (u64, u32), chunk: CachedChunk) {
        self.tick += 1;
        let mut chunk = chunk;
        chunk.last_used = self.tick;
        if let Some(old) = self.chunks.insert(key, chunk) {
            self.bytes = self.bytes.saturating_sub(old.bytes);
        }
        self.misses += 1;
        self.bytes += self.chunks.get(&key).map_or(0, |c| c.bytes);
        self.enforce_budget();
    }
}
/// One draw command, one per resident chunk.
#[derive(Clone, Copy, Debug, Default)]
pub struct DrawCommand {
    /// Index of the chunk's node in the octree node array.
    pub chunk: u32,
    /// Point count of this chunk.
    pub count: u32,
    /// Offset of the chunk inside the cloud's aggregated vertex buffer.
    pub first: u32,
    pub bytes: u64,
    pub cloud: u64,
}

/// Result of a CPU-side frame preparation pass.
#[derive(Clone, Debug, Default)]
pub struct FramePlan {
    pub commands: Vec<DrawCommand>,
    pub points_drawn: u64,
    pub chunks_drawn: u32,
    pub nodes_visited: u32,
}

/// Prepares the draw list of one frame: octree traversal, frustum culling,
/// screen-space error LOD and LRU lookups. Pure CPU code, so it is unit-tested
/// without a GPU.
pub fn plan_frame(
    clouds: &[&UploadedCloud],
    visible: &dyn Fn(u64) -> bool,
    camera: &Camera,
    viewport: [f32; 2],
    view: &ViewSettings,
    cache: &mut ChunkCache,
) -> FramePlan {
    let mut plan = FramePlan::default();
    if viewport[0] <= 0.0 || viewport[1] <= 0.0 {
        return plan;
    }
    let aspect = viewport[0] / viewport[1].max(1.0);
    let near = projection::NEAR;
    let far = (camera.distance.max(1.0) * 1000.0) as f32;
    let proj = match camera.projection {
        Projection::Perspective => {
            projection::perspective(camera.fov_y_rad as f32, aspect, near, far)
        }
        Projection::Orthographic => {
            projection::orthographic(camera.ortho_height as f32, aspect, near, far)
        }
    };
    let eye = camera.eye();
    let fwd = camera.forward();
    let up = camera.up();
    let clip = view.clip.effective();
    // A cloud cannot draw more points than the VRAM budget can hold, so the
    // per-frame point budget is clamped to the cache capacity. Without this a
    // 100M point scan would thrash the LRU cache every frame.
    let cached = cache.budget() / VERTEX_BYTES as u64;
    let mut budget = view.point_budget.min(cached).max(1_000);
    for cloud in clouds {
        if !visible(cloud.id) || cloud.nodes.is_empty() || budget == 0 {
            continue;
        }
        let origin = cloud.origin;
        // Camera and clip box are moved into cloud-local space, which is where
        // the `f32` RTE vertex data lives.
        let mut local_camera = camera.clone();
        local_camera.pivot = [
            camera.pivot[0] - origin[0],
            camera.pivot[1] - origin[1],
            camera.pivot[2] - origin[2],
        ];
        let rel_eye = glam::Vec3::new(
            (eye[0] - origin[0]) as f32,
            (eye[1] - origin[1]) as f32,
            (eye[2] - origin[2]) as f32,
        );
        let view_m = projection::view(
            rel_eye,
            glam::Vec3::new(fwd[0] as f32, fwd[1] as f32, fwd[2] as f32),
            glam::Vec3::new(up[0] as f32, up[1] as f32, up[2] as f32),
        );
        let frustum = Frustum::from_view_proj(proj * view_m);
        let local_view = PointCloudView {
            point_size: view.point_size,
            sse_bias: view.sse_bias,
            point_budget: budget,
            clip: clip.map(|b| Aabb {
                min: [
                    b.min[0] - origin[0],
                    b.min[1] - origin[1],
                    b.min[2] - origin[2],
                ],
                max: [
                    b.max[0] - origin[0],
                    b.max[1] - origin[1],
                    b.max[2] - origin[2],
                ],
            }),
        };
        let mut visible_chunks = VisibleChunks::default();

        query::traverse(
            &cloud.nodes,
            &local_camera,
            &frustum,
            viewport[1],
            &local_view,
            &mut visible_chunks,
        );
        plan.nodes_visited += visible_chunks.nodes_visited;
        let mut first = 0u32;
        for (chunk, count) in &visible_chunks.chunks {
            // Mark the chunk as freshly used; a miss only means the renderer
            // still has to stream it in before the draw, which happens below
            // in `PointRenderer::ensure_resident`.
            cache.touch((cloud.id, *chunk));
            plan.commands.push(DrawCommand {
                chunk: *chunk,
                count: *count,
                first,
                bytes: *count as u64 * VERTEX_BYTES as u64,
                cloud: cloud.id,
            });
            first += *count;
            plan.points_drawn += *count as u64;
            plan.chunks_drawn += 1;
        }
        budget = budget.saturating_sub(plan.points_drawn);
    }
    plan
}
/** WGSL shader shared by the EDL depth and colour passes. */
pub const SHADER: &str = include_str!("points.wgsl");
pub const OIT_SHADER: &str = include_str!("oit.wgsl");

struct CloudBinding {
    buffer: wgpu::Buffer,
    vertices: u32,
    stamp: u64,
}

/// The wgpu point renderer: pipeline, uniform buffers, chunk cache and the
/// depth target used by the EDL shading pass.
pub struct PointRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Splat pipeline for the surface pass (one colour target, no depth).
    pipeline: wgpu::RenderPipeline,
    /// Splat pipeline for the depth-only EDL pre-pass: no colour target and a
    /// depth attachment, which wgpu treats as a *different* pass shape.
    depth_pipeline: wgpu::RenderPipeline,
    /// Weighted Blended OIT accumulation pipeline for translucent clouds.
    oit_accum_pipeline: wgpu::RenderPipeline,
    /// Fullscreen Weighted Blended OIT composite pipeline.
    oit_composite_pipeline: wgpu::RenderPipeline,
    oit_layout: wgpu::BindGroupLayout,
    oit_bind_group: wgpu::BindGroup,
    oit_accum_view: wgpu::TextureView,
    oit_reveal_view: wgpu::TextureView,
    oit_size: [u32; 2],
    frame_uniforms: wgpu::Buffer,
    frame_bind_group: wgpu::BindGroup,
    /// Cloud uniforms as an array of fixed-size slots, addressed per draw with
    /// a dynamic offset. A single slot would let the last `write_buffer` of the
    /// frame win for every cloud, because uniform writes are staged before the
    /// command buffer runs.
    cloud_uniforms: wgpu::Buffer,
    cloud_bind_group: wgpu::BindGroup,
    cloud_slots: usize,
    cloud_slot_size: u64,
    cloud_layout: wgpu::BindGroupLayout,
    /// Draw list of the frame being drawn, opaque first, then translucent back
    /// to front.
    draws: Vec<CloudDraw>,
    depth_layout: wgpu::BindGroupLayout,
    depth_bind_group: wgpu::BindGroup,
    /// EDL depth target, sampled by the shaded pass.
    depth_view: wgpu::TextureView,
    /// Depth-only target of the pre-pass. It has to be a *separate* texture:
    /// wgpu forbids using one texture as a sampled resource and as a depth
    /// write target inside the same submission.
    depth_write_view: wgpu::TextureView,
    depth_size: [u32; 2],
    bindings: HashMap<u64, CloudBinding>,

    cache: ChunkCache,
    budget: u64,
    /// Commands in the last prepared frame (0 when nothing was drawn).
    plan_cache: usize,
}

impl PointRenderer {
    /// Allocates the renderer in an `Arc` so a `'static` reference can be
    /// handed to wgpu render passes (which are always `'static`).
    pub fn new(
        device: &wgpu::Device,
        queue: wgpu::Queue,
        target_format: wgpu::TextureFormat,
        budget: u64,
    ) -> Arc<PointRenderer> {
        Arc::new(Self::build(device, queue, target_format, budget))
    }

    pub fn build(
        device: &wgpu::Device,
        queue: wgpu::Queue,
        target_format: wgpu::TextureFormat,
        budget: u64,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gnista-points"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let uniform = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let frame_uniforms = uniform("gnista-frame", std::mem::size_of::<FrameUniforms>() as u64);
        let cloud_slot_size = cloud_slot_size(device);
        // Start with room for a handful of clouds; `prepare_frame` grows the
        // array when a scene needs more slots.
        let cloud_slots = 8usize;
        let cloud_uniforms = uniform("gnista-cloud", cloud_slot_size * cloud_slots as u64);
        let frame_layout = uniform_layout(
            device,
            "gnista-frame-layout",
            wgpu::ShaderStages::VERTEX_FRAGMENT,
            false,
        );
        let cloud_layout = uniform_layout(
            device,
            "gnista-cloud-layout",
            // The fragment reads `params.y/z` for opacity and the manual
            // translucent depth test.
            wgpu::ShaderStages::VERTEX_FRAGMENT,
            true,
        );
        let depth_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gnista-depth-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });
        let frame_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gnista-frame-bind"),
            layout: &frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_uniforms.as_entire_binding(),
            }],
        });
        let cloud_bind_group =
            create_cloud_bind_group(device, &cloud_layout, &cloud_uniforms, cloud_slot_size);
        let (depth_view, depth_bind_group) = create_depth_target(device, &depth_layout, [1, 1]);
        let (depth_write_view, _) = create_depth_target(device, &depth_layout, [1, 1]);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gnista-points-layout"),
            bind_group_layouts: &[
                Some(&frame_layout),
                Some(&cloud_layout),
                Some(&depth_layout),
            ],
            immediate_size: 0,
        });
        let describe = |label: &str,
                        targets: &[Option<wgpu::ColorTargetState>],
                        depth_stencil: Option<wgpu::DepthStencilState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: VERTEX_BYTES as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &[
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x3,
                                offset: 0,
                                shader_location: 0,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Unorm8x4,
                                offset: 12,
                                shader_location: 1,
                            },
                        ],
                    })],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets,
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = describe(
            "gnista-points",
            &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            None,
        );
        // The EDL pre-pass writes depth only. It has to be a separate pipeline
        // object: wgpu compares a pass' attachment formats with the pipeline,
        // and `prepare_frame` opens a pass without any attachment at all.
        let depth_pipeline = describe(
            "gnista-points-depth",
            &[],
            Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
        );
        let oit_accum_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gnista-oit-accum"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: VERTEX_BYTES as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Unorm8x4,
                            offset: 12,
                            shader_location: 1,
                        },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_oit_accum"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R8Unorm,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::Zero,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::Zero,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let oit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gnista-oit-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let oit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gnista-oit-wgsl"),
            source: wgpu::ShaderSource::Wgsl(OIT_SHADER.into()),
        });
        let oit_comp_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gnista-oit-comp-layout"),
            bind_group_layouts: &[Some(&oit_layout)],
            immediate_size: 0,
        });
        let oit_composite_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("gnista-oit-composite"),
                layout: Some(&oit_comp_layout),
                vertex: wgpu::VertexState {
                    module: &oit_shader,
                    entry_point: Some("vs_oit"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &oit_shader,
                    entry_point: Some("fs_oit"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });
        let (oit_accum_view, oit_reveal_view, oit_bind_group) =
            create_oit_targets(device, &oit_layout, [1, 1]);
        Self {
            device: device.clone(),
            queue,
            pipeline,
            depth_pipeline,
            oit_accum_pipeline,
            oit_composite_pipeline,
            oit_layout,
            oit_bind_group,
            oit_accum_view,
            oit_reveal_view,
            oit_size: [1, 1],
            frame_uniforms,
            frame_bind_group,
            cloud_uniforms,
            cloud_bind_group,
            cloud_slots,
            cloud_slot_size,
            cloud_layout,
            draws: Vec::new(),
            depth_layout,
            depth_bind_group,
            depth_view,
            depth_write_view,
            depth_size: [1, 1],
            plan_cache: 0,
            bindings: HashMap::new(),

            cache: ChunkCache::new(budget),
            budget,
        }
    }
    /// Mutable access to the VRAM cache, used to re-plan a frame against the
    /// chunks that are actually resident.
    pub fn cache_mut(&self) -> &'static mut ChunkCache {
        // SAFETY: `PointRenderer::new` keeps the renderer in a `Box` that is
        // never moved or freed while the app runs, and the owner serialises
        // access, so the pointer is valid and unique for the process lifetime.
        unsafe { &mut *(std::ptr::addr_of!(self.cache) as *mut ChunkCache) }
    }

    pub fn cache(&self) -> &ChunkCache {
        &self.cache
    }

    /// Bytes currently resident in VRAM for the point chunks.
    pub fn vram_bytes(&self) -> u64 {
        self.cache.bytes()
    }

    pub fn budget(&self) -> u64 {
        self.budget
    }

    pub fn set_budget(&mut self, budget: u64) {
        self.budget = budget;
        self.cache.set_budget(budget);
    }

    /// Drops every GPU buffer (new cloud set, device lost, ...).
    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.bindings.clear();
    }

    /// Streams in the chunks a frame plan needs that are not resident yet.
    ///
    /// Returns the number of freshly uploaded chunks. Chunks are uploaded one
    /// octree node at a time, so a scan far larger than VRAM stays navigable:
    /// the LRU cache evicts whatever the current view no longer needs.
    pub fn ensure_resident(&mut self, cloud: &UploadedCloud, plan: &FramePlan) -> usize {
        if cloud.data.is_empty() {
            return 0;
        }
        // Chunk ids are leaf ordinals, so offsets accumulate over leaves only.
        // Internal nodes also carry subtree point counts and must not advance
        // the file offset.
        let mut offsets: HashMap<u32, usize> = HashMap::new();
        let mut start = 0usize;
        let mut chunk = 0u32;
        for node in &cloud.nodes {
            if node.is_leaf != 1 {
                continue;
            }
            offsets.insert(chunk, start);
            start += node.point_count as usize;
            chunk += 1;
        }
        let mut uploaded = 0;
        for cmd in plan.commands.iter().filter(|c| c.cloud == cloud.id) {
            let key = (cloud.id, cmd.chunk);
            if self.cache.contains(key) {
                continue;
            }
            let Some(offset) = offsets.get(&cmd.chunk).copied() else {
                continue;
            };
            let end = (offset + cmd.count as usize).min(cloud.data.len());
            if end <= offset {
                continue;
            }
            let slice = &cloud.data[offset..end];
            let buffer = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gnista-chunk"),
                    contents: bytemuck::cast_slice(slice),
                    // `COPY_SRC` lets `bind_cloud` aggregate chunks on the GPU;
                    // without it every multi-chunk cloud trips a validation error.
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_SRC,
                });
            let bytes = slice.len() as u64 * VERTEX_BYTES as u64;
            self.cache.insert(
                key,
                CachedChunk {
                    buffer,
                    vertices: slice.len() as u32,
                    bytes,
                    last_used: 0,
                },
            );
            uploaded += 1;
        }
        self.cache.enforce_budget();
        uploaded
    }

    /// Aggregates the resident chunks of a cloud into one vertex buffer.
    ///
    /// The copies stay on the GPU (`copy_buffer_to_buffer`), so a cloud spread
    /// over hundreds of chunks still costs one vertex buffer and one draw.
    fn bind_cloud(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        cloud: &UploadedCloud,
        plan: &FramePlan,
    ) {
        let total: u64 = plan
            .commands
            .iter()
            .filter(|c| c.cloud == cloud.id)
            .map(|c| c.count as u64)
            .sum();
        if total == 0 {
            return;
        }
        // Fingerprint the exact chunk list so an LOD change that happens to
        // keep the same point total still refreshes the aggregate buffer.
        let mut stamp = 0u64;
        for cmd in plan.commands.iter().filter(|c| c.cloud == cloud.id) {
            stamp = stamp.rotate_left(9) ^ ((cmd.chunk as u64) << 32) ^ cmd.count as u64;
        }
        let existing = self
            .bindings
            .get(&cloud.id)
            .map(|b| (b.stamp, b.buffer.clone()));
        if existing.as_ref().map(|(s, _)| *s) == Some(stamp) {
            return;
        }
        let needed = total * VERTEX_BYTES as u64;
        let buffer = match &existing {
            Some((_, buffer)) if buffer.size() >= needed => buffer.clone(),
            _ => self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gnista-cloud-vertices"),
                size: needed,
                usage: wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
        };
        // Chunks are packed back to back in plan order. A chunk that is not
        // resident falls back to the CPU copy the index holds, and the cursor
        // still advances so every chunk lands at its planned instance offset.
        let mut cursor = 0u64;
        for cmd in plan.commands.iter().filter(|c| c.cloud == cloud.id) {
            let len = cmd.count as u64 * VERTEX_BYTES as u64;
            match self.cache.chunk(cloud.id, cmd.chunk) {
                Some(src) if cursor + len <= buffer.size() => {
                    encoder.copy_buffer_to_buffer(src, 0, &buffer, cursor, len);
                }
                _ => {
                    if let Some(points) = cloud.chunk_points(cmd.chunk) {
                        let take = (len as usize / VERTEX_BYTES).min(points.len());
                        if take > 0 && cursor + (take as u64) * VERTEX_BYTES as u64 <= buffer.size()
                        {
                            self.queue.write_buffer(
                                &buffer,
                                cursor,
                                bytemuck::cast_slice(&points[..take]),
                            );
                        }
                    }
                }
            }
            cursor += len;
        }
        self.bindings.insert(
            cloud.id,
            CloudBinding {
                buffer,
                vertices: total as u32,
                stamp,
            },
        );
    }
    /// Resizes the depth target of the EDL first pass when the viewport grows.
    fn ensure_depth(&mut self, size: [u32; 2]) {
        let want = [size[0].max(1), size[1].max(1)];
        if want == self.depth_size {
            return;
        }
        let (view, bind_group) = create_depth_target(&self.device, &self.depth_layout, want);
        let (write_view, _) = create_depth_target(&self.device, &self.depth_layout, want);
        self.depth_view = view;
        self.depth_write_view = write_view;
        self.depth_bind_group = bind_group;
        self.depth_size = want;
    }

    /// Uploads the frame uniforms, indirect arguments and per-cloud vertex
    /// buffers. Everything here needs `&mut self`; the draw calls afterwards
    /// only need `&self` so they can run inside a borrowed render pass.
    pub fn prepare_frame(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        size: [u32; 2],
        plan: &FramePlan,
        camera: &Camera,
        view: &ViewSettings,
        clouds: &[&UploadedCloud],
    ) {
        if size[0] == 0 || size[1] == 0 {
            return;
        }
        for cloud in clouds {
            self.bind_cloud(encoder, cloud, plan);
        }
        if plan.commands.is_empty() {
            return;
        }
        let aspect = size[0] as f32 / size[1].max(1) as f32;
        let near = projection::NEAR;
        let far = (camera.distance.max(1.0) * 1000.0) as f32;
        let proj = match camera.projection {
            Projection::Perspective => {
                projection::perspective(camera.fov_y_rad as f32, aspect, near, far)
            }
            Projection::Orthographic => {
                projection::orthographic(camera.ortho_height as f32, aspect, near, far)
            }
        };
        let eye = camera.eye();
        let fwd = camera.forward();
        let up = camera.up();
        // Rotation-only view: each cloud subtracts its own eye offset in the
        // shader (`p.pos - eye_local`), so no world-scale coordinate ever
        // reaches the `f32` pipeline. At UTM scales the combined view-projection
        // otherwise loses several metres to cancellation.
        let view_m = projection::view(
            glam::Vec3::ZERO,
            glam::Vec3::new(fwd[0] as f32, fwd[1] as f32, fwd[2] as f32),
            glam::Vec3::new(up[0] as f32, up[1] as f32, up[2] as f32),
        );
        let vp = proj * view_m;
        let frame = FrameUniforms {
            view_proj: vp.to_cols_array_2d(),
            eye_hi: [eye[0] as f32, eye[1] as f32, eye[2] as f32, 1.0],
            eye_lo: [0.0; 4],
            viewport: [
                size[0] as f32,
                size[1] as f32,
                view.edl.strength,
                view.edl.radius,
            ],
            flags: [
                if view.edl.enabled { 1.0 } else { 0.0 },
                view.point_size,
                0.0,
                0.0,
            ],
        };
        self.queue
            .write_buffer(&self.frame_uniforms, 0, bytemuck::bytes_of(&frame));
        // Per-cloud uniforms go into their own slot: a single shared block would
        // let the last write of the frame win for every draw.
        self.build_draws(clouds, eye);
        self.plan_cache = plan.commands.len();
        // The pre-pass is needed for EDL shading and, even with EDL off, for
        // the depth translucent clouds test against.
        let has_translucent = self.draws.iter().any(|d| !d.opaque);
        let depth_needed = view.edl.enabled || has_translucent;
        if depth_needed && !self.draws.is_empty() {
            // The shaded pass samples the depth texture, so it must exist
            // before the pass is recorded; creating it here also means a
            // resize is handled outside the paint callback.
            self.ensure_depth(size);
            PointRenderer::record_depth_pass(self, encoder);
        }
        if has_translucent {
            self.ensure_oit(size);
            PointRenderer::record_oit_pass(self, encoder);
        }
    }

    /// Fills the per-frame draw list and uploads one uniform slot per cloud.
    ///
    /// Order is deterministic: opaque clouds first (sorted by id), then the
    /// translucent ones back to front so alpha blending composites in the
    /// expected order.
    fn build_draws(&mut self, clouds: &[&UploadedCloud], eye: [f64; 3]) {
        struct Entry {
            id: u64,
            origin: [f64; 3],
            opacity: f32,
            distance: f32,
            opaque: bool,
        }
        self.draws.clear();
        let mut opaque: Vec<Entry> = Vec::new();
        let mut translucent: Vec<Entry> = Vec::new();
        for cloud in clouds {
            if cloud.data.is_empty() || !self.bindings.contains_key(&cloud.id) {
                continue;
            }
            let d = [
                eye[0] - cloud.origin[0],
                eye[1] - cloud.origin[1],
                eye[2] - cloud.origin[2],
            ];
            let entry = Entry {
                id: cloud.id,
                origin: cloud.origin,
                opacity: cloud.opacity.clamp(0.0, 1.0),
                distance: (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() as f32,
                opaque: !cloud.is_translucent(),
            };
            if entry.opaque {
                opaque.push(entry);
            } else {
                translucent.push(entry);
            }
        }
        opaque.sort_by_key(|e| e.id);
        translucent.sort_by(|a, b| {
            b.distance
                .total_cmp(&a.distance)
                .then_with(|| a.id.cmp(&b.id))
        });
        let entries: Vec<Entry> = opaque.into_iter().chain(translucent).collect();
        if entries.is_empty() {
            return;
        }
        self.ensure_cloud_slots(entries.len());
        for (slot, entry) in entries.iter().enumerate() {
            let rel = [
                eye[0] - entry.origin[0],
                eye[1] - entry.origin[1],
                eye[2] - entry.origin[2],
            ];
            let uniforms = CloudUniforms {
                origin_hi: [rel[0] as f32, rel[1] as f32, rel[2] as f32, 1.0],
                origin_lo: [
                    (rel[0] - rel[0] as f32 as f64) as f32,
                    (rel[1] - rel[1] as f32 as f64) as f32,
                    (rel[2] - rel[2] as f32 as f64) as f32,
                    0.0,
                ],
                params: [
                    1.0,
                    entry.opacity,
                    if entry.opaque { 0.0 } else { 1.0 },
                    0.0,
                ],
            };
            let offset = slot as u64 * self.cloud_slot_size;
            self.queue
                .write_buffer(&self.cloud_uniforms, offset, bytemuck::bytes_of(&uniforms));
            self.draws.push(CloudDraw {
                id: entry.id,
                offset: offset as u32,
                opaque: entry.opaque,
            });
        }
    }

    /// Grows the cloud uniform array when a scene holds more drawable clouds
    /// than it currently has slots.
    fn ensure_cloud_slots(&mut self, count: usize) {
        if count <= self.cloud_slots {
            return;
        }
        let slots = count.next_power_of_two().min(4096);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gnista-cloud"),
            size: self.cloud_slot_size * slots as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.cloud_bind_group = create_cloud_bind_group(
            &self.device,
            &self.cloud_layout,
            &buffer,
            self.cloud_slot_size,
        );
        self.cloud_uniforms = buffer;
        self.cloud_slots = slots;
    }

    fn ensure_oit(&mut self, size: [u32; 2]) {
        let want = [size[0].max(1), size[1].max(1)];
        if want == self.oit_size {
            return;
        }
        let (accum, reveal, bind) = create_oit_targets(&self.device, &self.oit_layout, want);
        self.oit_accum_view = accum;
        self.oit_reveal_view = reveal;
        self.oit_bind_group = bind;
        self.oit_size = want;
    }

    fn record_oit_pass(renderer: &PointRenderer, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("gnista-oit-accum-pass"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: &renderer.oit_accum_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &renderer.oit_reveal_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 1.0,
                            g: 1.0,
                            b: 1.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_viewport(
            0.0,
            0.0,
            renderer.oit_size[0] as f32,
            renderer.oit_size[1] as f32,
            0.0,
            1.0,
        );
        pass.set_pipeline(&renderer.oit_accum_pipeline);
        pass.set_bind_group(0, &renderer.frame_bind_group, &[]);
        pass.set_bind_group(2, &renderer.depth_bind_group, &[]);
        for draw in &renderer.draws {
            if draw.opaque {
                continue;
            }
            let Some(binding) = renderer.bindings.get(&draw.id) else {
                continue;
            };
            pass.set_bind_group(1, &renderer.cloud_bind_group, &[draw.offset]);
            pass.set_vertex_buffer(0, binding.buffer.slice(..));
            pass.draw(0..6, 0..binding.vertices);
        }
    }

    /// EDL depth pre-pass: renders every opaque splat into an offscreen depth
    /// target that the shaded pass samples for the eye-dome lighting neighbours
    /// and that translucent clouds depth-test against. Translucent geometry is
    /// deliberately left out: it must never occlude anything.
    fn record_depth_pass(renderer: &PointRenderer, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("gnista-edl-depth"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &renderer.depth_write_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_viewport(
            0.0,
            0.0,
            renderer.depth_size[0] as f32,
            renderer.depth_size[1] as f32,
            0.0,
            1.0,
        );
        renderer.record_draws(&mut pass, true);
    }

    /// Records the shaded point pass into a render pass the caller opened.
    ///
    /// The depth pre-pass is expected to be recorded before by
    /// [`PointRenderer::prepare_frame`]. Splats therefore need a `set_viewport`
    /// of their own, which this call issues for the rect it is given.
    ///
    /// `egui_wgpu` hands `paint` a pass over the shared surface, so the depth
    /// pre-pass lives in its own encoder while the splats are drawn into the
    /// pass egui opened (default depth attachment, if any).
    pub fn render_into<'p>(
        &'p self,
        pass: &mut wgpu::RenderPass<'p>,
        size: [u32; 2],
        plan: &FramePlan,
        camera: &Camera,
        view: &ViewSettings,
        clouds: &[&'p UploadedCloud],
    ) {
        if size[0] == 0 || size[1] == 0 || plan.commands.is_empty() {
            return;
        }
        let _ = camera;
        if view.edl.enabled {
            // The caller already recorded the depth pre-pass in `prepare`;
            // nothing to do here beyond drawing the shaded splats.
        }
        let commands: Vec<&DrawCommand> =
            plan.commands.iter().filter(|cmd| cmd.count > 0).collect();
        if commands.is_empty() {
            return;
        }
        pass.set_viewport(0.0, 0.0, size[0] as f32, size[1] as f32, 0.0, 1.0);
        let _ = clouds;
        self.record_draws(pass, false);
    }

    /// Like [`PointRenderer::render_into`], but into a pass the caller opened.
    ///
    /// `prepare_frame` already recorded the EDL depth pre-pass, so this only
    /// draws the shaded splats. It exists for passes egui does not own:
    /// screenshots and regression tests render the same plan into an offscreen
    /// target the same way the viewport does.
    pub fn render_into_with_depth<'p>(
        &'p self,
        pass: &mut wgpu::RenderPass<'p>,
        size: [u32; 2],
        plan: &FramePlan,
        camera: &Camera,
        view: &ViewSettings,
        clouds: &[&'p UploadedCloud],
    ) {
        self.render_into(pass, size, plan, camera, view, clouds);
    }

    /// The EDL depth target, which also serves as the depth attachment of a
    /// caller-owned pass (see [`PointRenderer::render_into_with_depth`]).
    pub fn depth_view(&self) -> &wgpu::TextureView {
        &self.depth_view
    }

    /// Resolution of the EDL depth target, which the pre-pass draws at.
    pub fn depth_size(&self) -> [u32; 2] {
        self.depth_size
    }

    /// Records one instanced draw per cloud into any pass that owns references
    /// with a `'static` lifetime (both the offscreen passes and egui's pass).
    ///
    /// The draw order comes from [`PointRenderer::build_draws`]: opaque clouds
    /// first, then translucent ones back to front. `depth_only` keeps just the
    /// opaque group, which is what the depth pre-pass needs.
    fn record_draws<'p>(&'p self, pass: &mut wgpu::RenderPass<'p>, depth_only: bool) {
        if self.draws.is_empty() {
            return;
        }
        pass.set_pipeline(if depth_only {
            &self.depth_pipeline
        } else {
            &self.pipeline
        });
        pass.set_bind_group(0, &self.frame_bind_group, &[]);
        pass.set_bind_group(2, &self.depth_bind_group, &[]);
        for draw in &self.draws {
            if !draw.opaque {
                continue;
            }
            let Some(binding) = self.bindings.get(&draw.id) else {
                continue;
            };
            pass.set_bind_group(1, &self.cloud_bind_group, &[draw.offset]);
            pass.set_vertex_buffer(0, binding.buffer.slice(..));
            // The aggregate buffer holds exactly the chunks this frame's plan
            // selected, in order, so one instanced draw covers the cloud. The
            // shader expands each instance into its splat quad.
            pass.draw(0..6, 0..binding.vertices);
        }
        if !depth_only && self.draws.iter().any(|d| !d.opaque) {
            pass.set_pipeline(&self.oit_composite_pipeline);
            pass.set_bind_group(0, &self.oit_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

fn create_oit_targets(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    size: [u32; 2],
) -> (wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup) {
    let extent = wgpu::Extent3d {
        width: size[0].max(1),
        height: size[1].max(1),
        depth_or_array_layers: 1,
    };
    let accum_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gnista-oit-accum"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let reveal_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gnista-oit-reveal"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let accum_view = accum_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let reveal_view = reveal_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gnista-oit-bind"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&accum_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&reveal_view),
            },
        ],
    });
    (accum_view, reveal_view, bind_group)
}

fn create_depth_target(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    size: [u32; 2],
) -> (wgpu::TextureView, wgpu::BindGroup) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gnista-depth"),
        size: wgpu::Extent3d {
            width: size[0].max(1),
            height: size[1].max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gnista-depth-bind"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });
    (view, bind_group)
}

fn uniform_layout(
    device: &wgpu::Device,
    label: &str,
    visibility: wgpu::ShaderStages,
    dynamic: bool,
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: None,
            },
            count: None,
        }],
    })
}

/// Size of one cloud uniform slot, rounded up to the device's dynamic-offset
/// alignment so every slot can be addressed with `set_bind_group`.
fn cloud_slot_size(device: &wgpu::Device) -> u64 {
    let align = device.limits().min_uniform_buffer_offset_alignment as u64;
    let size = std::mem::size_of::<CloudUniforms>() as u64;
    let align = align.max(1);
    size.div_ceil(align) * align
}

fn create_cloud_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
    slot_size: u64,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gnista-cloud-bind"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: std::num::NonZeroU64::new(slot_size),
            }),
        }],
    })
}
