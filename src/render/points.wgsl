// Point splats with Eye-Dome Lighting.
//
// Every point is drawn as an instanced quad shaded into an antialiased disc.
// The first EDL pass only writes @depth@; the second one composites the splats
// and shades them from the depth gradient of the 8 neighbours sampled around
// the fragment (the classic CloudCompare EDL formulation).

struct Frame {
    view_proj: mat4x4<f32>,
    eye_hi: vec4<f32>,
    eye_lo: vec4<f32>,
    viewport: vec4<f32>,
    flags: vec4<f32>,
};

struct Cloud {
    origin_hi: vec4<f32>,
    origin_lo: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var<uniform> cloud: Cloud;

// Group 2 is the depth target of the single-pass EDL: the texture is
// re-read through `textureLoad`, so no sampler is needed here.
@group(2) @binding(0) var depth_tex: texture_depth_2d;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) colour: vec4<f32>,
    @location(1) uv: vec2<f32>,
    /// NDC depth of the splat centre, used by the hand-written depth test of
    /// the translucent pass (the shared pass has no depth attachment).
    @location(2) depth: f32,
};

// Instanced attributes: one point per instance.
struct Point {
    @location(0) pos: vec3<f32>,
    @location(1) colour: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, p: Point) -> VertexOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let corner = corners[vi];
    // Relative-to-eye: `view_proj` is rotation-only and the eye offset is local
    // to this cloud's origin (high/low f32 split), so the subtraction that
    // matters happens before any world-scale coordinate is multiplied.
    let eye_local = cloud.origin_hi.xyz + cloud.origin_lo.xyz;
    let clip = frame.view_proj * vec4<f32>(p.pos - eye_local, 1.0);
    if (clip.w <= 0.0001) {
        var hidden: VertexOut;
        hidden.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        hidden.colour = vec4<f32>(0.0);
        hidden.uv = corner;
        hidden.depth = 2.0;
        return hidden;
    }
    let ndc = clip.xyz / clip.w;
    let size_px = max(frame.flags.y, 1.0);
    let grow = size_px * 2.0 / max(frame.viewport.xy, vec2<f32>(1.0));
    var out: VertexOut;
    out.position = vec4<f32>(ndc.xy + corner * grow * 0.5, ndc.z, 1.0);
    out.colour = p.colour;
    out.uv = corner;
    out.depth = ndc.z;
    return out;
};

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    // Antialiased circular splat: fade the outer rim smoothly.
    let d = length(in.uv);
    let aa = 1.0 - smoothstep(0.6, 1.0, d);
    if (aa <= 0.02) {
        discard;
    }
    var factor = 1.0;
    if (frame.flags.x > 0.5) {
        let radius = max(frame.viewport.w, 0.5);
        // In the fragment stage the vertex `position` builtin holds the
        // framebuffer coordinate; WGSL has no `gl_FragCoord`.
        let here = depth_of(floor(in.position.xy));
        var sum = 0.0;
        var k = 0;
        loop {
            if (k >= 8) { break; }
            let a = f32(k) * 0.78539816;
            let o = vec2<f32>(cos(a), sin(a)) * radius;
            let there = depth_of(floor(in.position.xy + o));
            sum = sum + clamp(((here - there) * 100.0) / max(here, 1e-5), -1.0, 1.0);
            k = k + 1;
        }
        factor = clamp(exp(-sum * frame.viewport.z), 0.25, 1.0);
    }
    let rgb = in.colour.rgb * factor;
    var alpha = aa;
    // Translucent clouds: the shared egui pass has no depth attachment, so the
    // opacity is applied here and splats hidden behind opaque geometry are
    // rejected against the depth target of the opaque pre-pass.
    if (cloud.params.z > 0.5) {
        let opaque_depth = depth_of(floor(in.position.xy));
        if (in.depth > opaque_depth + 0.00001) {
            discard;
        }
        alpha = alpha * clamp(cloud.params.y, 0.0, 1.0);
    }
    return vec4<f32>(rgb, alpha);
};

// Depth of a texel of the first-pass depth target (normalised 0..1).
fn depth_of(px: vec2<f32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(depth_tex));
    if (dims.x <= 0 || dims.y <= 0) {
        return 0.5;
    }
    let p = clamp(vec2<i32>(px), vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
    return textureLoad(depth_tex, p, 0);
};

struct OitOut {
    @location(0) accum: vec4<f32>,
    @location(1) reveal: f32,
};

@fragment
fn fs_oit_accum(in: VertexOut) -> OitOut {
    let d = length(in.uv);
    let aa = 1.0 - smoothstep(0.6, 1.0, d);
    if (aa <= 0.02) {
        discard;
    }
    let opaque_depth = depth_of(floor(in.position.xy));
    if (in.depth > opaque_depth + 0.00001) {
        discard;
    }
    let alpha = aa * clamp(cloud.params.y, 0.0, 1.0);
    let z = clamp(in.depth, 0.0, 1.0);
    let w = alpha * max(1e-2, 3000.0 * pow(1.0 - z, 3.0));
    var out: OitOut;
    out.accum = vec4<f32>(in.colour.rgb * w, w);
    out.reveal = alpha;
    return out;
};
