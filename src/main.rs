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
    run_gui(start)
}

/// Opens the workstation window, optionally importing a file at startup.
fn run_gui(start: Option<PathBuf>) -> anyhow::Result<()> {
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
            Ok(Box::new(app) as Box<dyn eframe::App>)
        }),
    )
    .map_err(|err| anyhow::anyhow!("could not start the window: {err}"))
}
