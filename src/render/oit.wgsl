// Fullscreen Weighted Blended OIT composite pass.

@group(0) @binding(0) var oit_accum: texture_2d<f32>;
@group(0) @binding(1) var oit_reveal: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_oit(@builtin(vertex_index) vi: u32) -> VsOut {
    var pts = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(pts[vi], 0.0, 1.0);
    return out;
}

@fragment
fn fs_oit(in: VsOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(floor(in.pos.xy));
    let accum = textureLoad(oit_accum, px, 0);
    let reveal = textureLoad(oit_reveal, px, 0).r;
    if (reveal >= 0.9999) {
        discard;
    }
    let avg = accum.rgb / max(accum.a, 1e-5);
    return vec4<f32>(avg, clamp(1.0 - reveal, 0.0, 1.0));
}
