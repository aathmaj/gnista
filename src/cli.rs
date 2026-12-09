//! Headless command line interface: every operation the GUI offers is
//! reachable from scripts and CI without opening a window.
//!
//! ```text
//! pointforge --convert in.copc.laz out.laz
//! pointforge --subsample in.laz out.ply --voxel 0.05
//! pointforge --sor in.las out.las --k 12 --sigma 1.5
//! pointforge --icp scan-a.laz scan-b.laz merged.laz
//! ```

use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use clap::Parser;

use crate::cloud::Cloud;
use crate::error::Error;
use crate::job::{JobOutcome, Progress};
use crate::ops::filters::{radius_outlier_filter, random_subsample, sor_filter, voxel_subsample};
use crate::ops::registration::{Transform, icp};

/// Arguments of the headless mode.
#[derive(Debug, Parser)]
#[command(name = "pointforge", version, about = "GPU point-cloud workstation")]
pub struct Cli {
    /// Convert a cloud between formats (extension decides the output format).
    #[arg(long, value_names = ["IN", "OUT"])]
    pub convert: Option<Vec<PathBuf>>,
    /// Subsample a cloud and write the result.
    #[arg(long, value_names = ["IN", "OUT"])]
    pub subsample: Option<Vec<PathBuf>>,
    /// Subsampling voxel size in world units (defaults to 1/500 of the diagonal).
    #[arg(long, value_name = "SIZE")]
    pub voxel: Option<f64>,
    /// Keep a random fraction of the points instead of a voxel grid.
    #[arg(long, value_name = "FRACTION")]
    pub random: Option<f64>,
    /// Statistical outlier removal.
    #[arg(long, value_names = ["IN", "OUT"])]
    pub sor: Option<Vec<PathBuf>>,
    /// Radius outlier removal: minimum neighbours inside a radius.
    #[arg(long, value_names = ["IN", "OUT"])]
    pub ror: Option<Vec<PathBuf>>,
    /// Neighbour count for the outlier filters.
    #[arg(long, default_value_t = 12)]
    pub k: usize,
    /// Standard deviation multiplier of the SOR filter.
    #[arg(long, default_value_t = 1.5)]
    pub sigma: f64,
    /// Neighbourhood radius of the ROR filter, in world units.
    #[arg(long, value_name = "SIZE")]
    pub radius: Option<f64>,
    /// Align the second cloud onto the first with ICP and write the merged result.
    #[arg(long, value_names = ["FROM", "TO", "OUT"])]
    pub icp: Option<Vec<PathBuf>>,
    /// Maximum ICP iterations.
    #[arg(long, default_value_t = 50)]
    pub iterations: usize,
    /// Print information about a cloud instead of processing it.
    #[arg(long, value_name = "IN")]
    pub info: Option<PathBuf>,
}

impl Cli {
    /// True when no headless operation was requested.
    pub fn is_empty(&self) -> bool {
        self.convert.is_none()
            && self.subsample.is_none()
            && self.sor.is_none()
            && self.ror.is_none()
            && self.icp.is_none()
            && self.info.is_none()
    }

    /// Runs the requested operation, returning the text to print on success.
    pub fn run(&self) -> anyhow::Result<String> {
        if let Some(path) = &self.info {
            return self.info_cloud(path);
        }
        if let Some(args) = &self.convert {
            let (input, output) = pair(args, "--convert")?;
            return self.convert_cloud(&input, &output);
        }
        if let Some(args) = &self.subsample {
            let (input, output) = pair(args, "--subsample")?;
            return self.subsample_cloud(&input, &output);
        }
        if let Some(args) = &self.sor {
            let (input, output) = pair(args, "--sor")?;
            return self.outliers(&input, &output, false);
        }
        if let Some(args) = &self.ror {
            let (input, output) = pair(args, "--ror")?;
            return self.outliers(&input, &output, true);
        }
        if let Some(args) = &self.icp {
            if args.len() != 3 {
                bail!("--icp needs FROM TO OUT, got {} paths", args.len());
            }
            return self.register(&args[0], &args[1], &args[2]);
        }
        bail!("no operation requested")
    }

    fn load(&self, path: &Path) -> anyhow::Result<Cloud> {
        let progress = Progress::new(1);
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("cloud")
            .to_string();
        let options = self.import_options(path);
        let outcome = crate::io::import_file(path, &name, &options, &progress)
            .with_context(|| format!("reading {}", path.display()))?;
        match outcome {
            JobOutcome::Cloud(cloud) => Ok(*cloud),
            JobOutcome::Clouds(mut clouds) => {
                if clouds.len() != 1 {
                    bail!(
                        "{} holds {} clouds; export one at a time",
                        path.display(),
                        clouds.len()
                    );
                }
                Ok(clouds.remove(0))
            }
            _ => bail!("{} did not produce a cloud", path.display()),
        }
    }

    /// Headless import settings: ASCII layouts are guessed with the same
    /// `sniff` the GUI's import dialog uses.
    fn import_options(&self, path: &Path) -> crate::formats::ImportOptions {
        let mut options = crate::formats::ImportOptions::default();
        let is_ascii = matches!(
            crate::formats::PointFormat::from_path(path),
            Some(crate::formats::PointFormat::Csv)
                | Some(crate::formats::PointFormat::Xyz)
                | Some(crate::formats::PointFormat::Txt)
        );
        if is_ascii {
            // A failed sniff leaves the defaults in place; the import then
            // reports the real problem with the file.
            if let Ok(preview) = crate::formats::ascii::sniff(path) {
                options.ascii.delimiter = preview.delimiter;
                options.ascii.has_header = preview.has_header;
                options.ascii.columns = preview.guess.clone();
            }
        }
        options
    }

    fn save(&self, cloud: &Cloud, path: &Path) -> anyhow::Result<String> {
        let progress = Progress::new(1);
        crate::io::export_clouds(path, std::slice::from_ref(cloud), &progress)
            .with_context(|| format!("writing {}", path.display()))?;
        Ok(format!(
            "wrote {} ({} points) to {}",
            cloud.meta.name,
            cloud.data.len(),
            path.display()
        ))
    }

    fn convert_cloud(&self, input: &Path, output: &Path) -> anyhow::Result<String> {
        let cloud = self.load(input)?;
        self.save(&cloud, output)
    }

    fn subsample_cloud(&self, input: &Path, output: &Path) -> anyhow::Result<String> {
        let cloud = self.load(input)?;
        let progress = Progress::new(1);
        let keep = if let Some(fraction) = self.random {
            random_subsample(&cloud.data, fraction, 0, &progress)?
        } else {
            let cell = self.voxel.unwrap_or_else(|| default_cell(&cloud));
            voxel_subsample(&cloud.data, cell, &progress)?
        };
        let mut out = cloud.clone();
        let removed = cloud.data.len().saturating_sub(keep.len());
        out.data = cloud.data.select(keep);
        out.bounds = out.data.bounds();
        out.meta.name = format!("{} [subsampled]", cloud.meta.name);
        out.touch();
        let mut report = self.save(&out, output)?;
        report.push_str(&format!(" (removed {removed} points)"));
        Ok(report)
    }

    fn outliers(&self, input: &Path, output: &Path, radius: bool) -> anyhow::Result<String> {
        let cloud = self.load(input)?;
        let progress = Progress::new(1);
        let cell = default_cell(&cloud) * 4.0;
        let keep = if radius {
            radius_outlier_filter(&cloud.data, self.radius.unwrap_or(cell), self.k, &progress)?
        } else {
            sor_filter(&cloud.data, self.k, self.sigma, cell, &progress)?
        };
        let mut out = cloud.clone();
        let removed = cloud.data.len().saturating_sub(keep.len());
        out.data = cloud.data.select(keep);
        out.bounds = out.data.bounds();
        out.meta.name = format!("{} [filtered]", cloud.meta.name);
        out.touch();
        let mut report = self.save(&out, output)?;
        report.push_str(&format!(" (removed {removed} outliers)"));
        Ok(report)
    }

    fn register(&self, from: &Path, to: &Path, output: &Path) -> anyhow::Result<String> {
        let a = self.load(from)?;
        let b = self.load(to)?;
        let progress = Progress::new(self.iterations.max(1) as u64);
        let report = icp(
            &a.data,
            &b.data,
            self.iterations.max(1),
            1e-6,
            Transform::default(),
            &progress,
            50_000,
            true,
        )?;
        let mut aligned = b.clone();
        let mut data = b.data.clone();
        for i in 0..data.len() {
            let p = report.transform.apply([data.x[i], data.y[i], data.z[i]]);
            data.x[i] = p[0];
            data.y[i] = p[1];
            data.z[i] = p[2];
        }
        aligned.data = data;
        aligned.bounds = aligned.data.bounds();
        aligned.meta.name = format!("{} [aligned]", b.meta.name);
        aligned.touch();
        let merged = self.save(&aligned, output)?;
        Ok(format!("{}\n{}", report.summary(), merged))
    }

    fn info_cloud(&self, path: &Path) -> anyhow::Result<String> {
        let cloud = self.load(path)?;
        let b = cloud.bounds;
        let mut out = String::new();
        out.push_str(&format!(
            "{}: {} points\n",
            path.display(),
            cloud.data.len()
        ));
        out.push_str(&format!(
            "bounds min [{:.4}, {:.4}, {:.4}] max [{:.4}, {:.4}, {:.4}]\n",
            b.min[0], b.min[1], b.min[2], b.max[0], b.max[1], b.max[2]
        ));
        out.push_str(&format!(
            "memory {:.2} MB\n",
            cloud.memory_bytes() as f64 / (1024.0 * 1024.0)
        ));
        out.push_str(&format!("has colour: {}\n", cloud.meta.has_color));
        out.push_str(&format!("scalar fields: {}\n", cloud.scalar_fields.len()));
        Ok(out)
    }
}

fn pair(args: &[PathBuf], flag: &str) -> anyhow::Result<(PathBuf, PathBuf)> {
    match args {
        [input, output] => Ok((input.clone(), output.clone())),
        _ => bail!("{flag} needs IN and OUT, got {} paths", args.len()),
    }
}

/// 1/500 of the cloud diagonal, floored to something the float precision can
/// still separate.
fn default_cell(cloud: &Cloud) -> f64 {
    let size = cloud.bounds.size();
    let diag = (size[0] * size[0] + size[1] * size[1] + size[2] * size[2]).sqrt();
    if diag.is_finite() && diag > 0.0 {
        diag / 500.0
    } else {
        1.0
    }
}

/// Entry point of the headless mode; returns the process exit code.
pub fn run(cli: &Cli) -> i32 {
    match cli.run() {
        Ok(report) => {
            println!("{report}");
            0
        }
        Err(err) => {
            eprintln!("error: {err:#}");
            1
        }
    }
}

/// Convenience for the GUI: parse `std::env::args` once at startup.
pub fn parse() -> Cli {
    Cli::parse()
}

/// Loads a cloud, reporting a friendly message for unsupported formats.
pub fn describe_format_error(err: &Error) -> String {
    match err {
        Error::UnsupportedFormat { path, detail } => format!("{}: {detail}", path.display()),
        other => other.to_string(),
    }
}

/// Re-exported so `main` can configure clap without importing it.
pub use clap::Parser as ClapParser;
