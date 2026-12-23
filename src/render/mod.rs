//! Rendering: camera, projections, culling, the wgpu point renderer and the
//! viewer settings shared with the UI.

pub mod camera;
pub mod culling;
pub mod device;
pub mod edl;
pub mod picking;
pub mod projection;
pub mod renderer;
pub mod scene;

pub use camera::{Camera, NavigationMode};
pub use projection::Projection;
pub use renderer::{ChunkCache, FramePlan, PointRenderer, UploadedCloud, plan_frame};
pub use scene::{ClipBox, EdlSettings, ViewSettings};

/// `true` when the clip box (if active) keeps the point at `p`.
pub fn point_clip(view: &ViewSettings, p: &[f64; 3]) -> bool {
    view.clip.keeps(p)
}

#[cfg(test)]
mod shader_tests {
    /// Parses and validates every WGSL source shipped in the binary.
    ///
    /// Shader mistakes otherwise surface only once a GPU device is created,
    /// which crashed the release binary on startup (`gl_FragCoord` is not
    /// WGSL, and a binding in the wrong group failed pipeline creation).
    ///
    /// The expected `(group, binding)` pairs mirror the pipeline layout in
    /// `renderer.rs` and the `set_bind_group` calls of the draw loop.
    type Binding = (u32, u32, &'static str);

    #[test]
    fn shaders_parse_and_validate() {
        let sources: [(&str, &str, &[Binding]); 3] = [
            (
                "points.wgsl",
                include_str!("points.wgsl"),
                &[(0, 0, "frame"), (1, 0, "cloud"), (2, 0, "depth_tex")],
            ),
            (
                "oit.wgsl",
                include_str!("oit.wgsl"),
                &[(0, 0, "oit_accum"), (0, 1, "oit_reveal")],
            ),
            (
                "splat3d.wgsl",
                include_str!("splat3d.wgsl"),
                &[(0, 0, "frame")],
            ),
        ];
        for (name, source, expected) in sources {
            let module = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));

            let mut bindings: Vec<(u32, u32, String)> = module
                .global_variables
                .iter()
                .filter_map(|(_, g)| {
                    g.binding
                        .as_ref()
                        .map(|b| (b.group, b.binding, g.name.clone().unwrap_or_default()))
                })
                .collect();
            bindings.sort();
            let found: Vec<(u32, u32, &str)> = bindings
                .iter()
                .map(|(g, b, n)| (*g, *b, n.as_str()))
                .collect();
            assert_eq!(
                found, expected,
                "{name} bindings drifted from the pipeline layout"
            );
        }
    }
}
