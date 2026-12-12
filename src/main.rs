//! PointForge binary entry point.
//!
//! Without arguments the docked workstation window opens; with a headless
//! operation flag (`--convert`, `--subsample`, `--sor`, `--ror`, `--icp`,
//! `--info`) the same engine runs in the terminal and exits.

use std::path::PathBuf;

use pointforge::app::PointForgeApp;
use pointforge::cli;

fn main() -> anyhow::Result<()> {
    // `--help` and `--version` exit inside clap.
    let cli = cli::parse();
    if !cli.is_empty() {
        std::process::exit(cli::run(&cli));
    }
    let start = std::env::args()
        .skip(1)
        .map(PathBuf::from)
        .find(|p| p.exists());
    let demo = cli
        .demo
        .as_deref()
        .and_then(pointforge::examples::SampleKind::parse);
    if cli.demo.is_some() && demo.is_none() {
        eprintln!(
            "error: unknown demo '{}'; pick one of: {}",
            cli.demo.as_deref().unwrap_or_default(),
            pointforge::examples::SampleKind::ALL
                .iter()
                .map(|k| k.name())
                .collect::<Vec<_>>()
                .join(", ")
        );
        std::process::exit(2);
    }
    run_gui(start, demo)
}

/// Opens the workstation window, optionally importing a file at startup.
fn run_gui(
    start: Option<PathBuf>,
    demo: Option<pointforge::examples::SampleKind>,
) -> anyhow::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(format!(
                "{} {}",
                pointforge::APP_NAME,
                pointforge::APP_VERSION
            ))
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([960.0, 600.0])
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        multisampling: 0,
        ..Default::default()
    };
    eframe::run_native(
        "pointforge",
        options,
        Box::new(move |cc| {
            let _ = cc;
            let mut app = PointForgeApp::new();
            if let Some(path) = start {
                app.open_path(path);
            }
            if let Some(kind) = demo {
                app.load_demo(kind);
            }
            Ok(Box::new(app) as Box<dyn eframe::App>)
        }),
    )
    .map_err(|err| anyhow::anyhow!("could not start the window: {err}"))
}
