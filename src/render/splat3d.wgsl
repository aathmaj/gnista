// Elliptical 3D Gaussian Splatting (3DGS) covariance-projection shader.
//
// Projects each anisotropic 3D Gaussian (mean, scale, rotation quaternion)
// through the view Jacobian into a 2D screen-space covariance ellipse and
// evaluates the Gaussian falloff per fragment.

struct SplatFrame {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    viewport: vec4<f32>, // x = width, y = height, z = focal_x, w = focal_y
};

@group(0) @binding(0) var<uniform> frame: SplatFrame;

struct SplatIn {
    @location(0) pos: vec3<f32>,
    @location(1) scale: vec3<f32>,
    @location(2) rgba: vec4<f32>,
    @location(3) rot: vec4<f32>, // normalized (w, x, y, z)
};

struct SplatOut {
    @builtin(position) position: vec4<f32>,
    @location(0) colour: vec4<f32>,
    @location(1) conic: vec3<f32>,  // upper triangle of Sigma_2D^-1 (a, b, c)
    @location(2) offset: vec2<f32>, // pixel offset from ellipse centre
};

fn quat_to_mat3(q_in: vec4<f32>) -> mat3x3<f32> {
    let q = normalize(q_in);
    let r = q.x;
    let x = q.y;
    let y = q.z;
    let z = q.w;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + r * z), 2.0 * (x * z - r * y)),
        vec3<f32>(2.0 * (x * y - r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + r * x)),
        vec3<f32>(2.0 * (x * z + r * y), 2.0 * (y * z - r * x), 1.0 - 2.0 * (x * x + y * y)),
    );
}

@vertex
fn vs_splat(@builtin(vertex_index) vi: u32, s: SplatIn) -> SplatOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let corner = corners[vi];
    let cam_pos = (frame.view * vec4<f32>(s.pos, 1.0)).xyz;
    let clip = frame.proj * vec4<f32>(cam_pos, 1.0);
    if (clip.w <= 0.001 || cam_pos.z >= -0.05) {
        var hidden: SplatOut;
        hidden.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        hidden.colour = vec4<f32>(0.0);
        hidden.conic = vec3<f32>(1.0, 0.0, 1.0);
        hidden.offset = vec2<f32>(0.0);
        return hidden;
    }

    // 3D covariance Sigma = R * S * S^T * R^T
    let rot_m = quat_to_mat3(s.rot);
    let sm = mat3x3<f32>(
        vec3<f32>(s.scale.x, 0.0, 0.0),
        vec3<f32>(0.0, s.scale.y, 0.0),
        vec3<f32>(0.0, 0.0, s.scale.z),
    );
    let m = rot_m * sm;
    let sigma = m * transpose(m);

    // Pinhole projection Jacobian J in view space.
    let inv_z = 1.0 / max(abs(cam_pos.z), 0.05);
    let fx = max(frame.viewport.z, 1.0);
    let fy = max(frame.viewport.w, 1.0);
    let j = mat3x3<f32>(
        vec3<f32>(fx * inv_z, 0.0, 0.0),
        vec3<f32>(0.0, fy * inv_z, 0.0),
        vec3<f32>(-fx * cam_pos.x * inv_z * inv_z, -fy * cam_pos.y * inv_z * inv_z, 0.0),
    );
    let w_mat = mat3x3<f32>(
        frame.view[0].xyz,
        frame.view[1].xyz,
        frame.view[2].xyz,
    );
    let t = j * w_mat;
    let cov = t * sigma * transpose(t);

    // Add 0.3 px^2 low-pass filter so sub-pixel splats never vanish.
    let a = cov[0][0] + 0.3;
    let b = cov[0][1];
    let c = cov[1][1] + 0.3;
    let det = a * c - b * b;
    if (det <= 1e-6) {
        var hidden: SplatOut;
        hidden.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        hidden.colour = vec4<f32>(0.0);
        hidden.conic = vec3<f32>(1.0, 0.0, 1.0);
        hidden.offset = vec2<f32>(0.0);
        return hidden;
    }

    let inv_det = 1.0 / det;
    let conic = vec3<f32>(c * inv_det, -b * inv_det, a * inv_det);

    let mid = 0.5 * (a + c);
    let disc = sqrt(max(0.1, mid * mid - det));
    let lambda1 = mid + disc;
    let radius = min(ceil(3.0 * sqrt(lambda1)), 512.0);
    let px_offset = corner * radius;

    let ndc = clip.xyz / clip.w;
    let ndc_offset = px_offset * 2.0 / max(frame.viewport.xy, vec2<f32>(1.0));

    var out: SplatOut;
    out.position = vec4<f32>(ndc.xy + ndc_offset, ndc.z, 1.0);
    out.colour = s.rgba;
    out.conic = conic;
    out.offset = px_offset;
    return out;
}

@fragment
fn fs_splat(in: SplatOut) -> @location(0) vec4<f32> {
    let d = in.offset;
    let power = -0.5 * (in.conic.x * d.x * d.x + 2.0 * in.conic.y * d.x * d.y + in.conic.z * d.y * d.y);
    if (power > 0.0 || power < -4.0) {
        discard;
    }
    let alpha = min(0.99, in.colour.a * exp(power));
    if (alpha < 1.0 / 255.0) {
        discard;
    }
    return vec4<f32>(in.colour.rgb, alpha);
}
