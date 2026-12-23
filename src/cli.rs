//! Headless command line interface: every operation the GUI offers is
//! reachable from scripts and CI without opening a window.
//!
//! ```text
//! gnista --convert in.copc.laz out.laz
//! gnista --subsample in.laz out.ply --voxel 0.05
//! gnista --sor in.las out.las --k 12 --sigma 1.5
//! gnista --icp scan-a.laz scan-b.laz merged.laz
//! ```

use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use clap::Parser;

use crate::cloud::Cloud;
use crate::error::Error;
use crate::job::{JobOutcome, Progress};
use crate::ops::cluster::{ClusterOptions, euclidean_cluster};
use crate::ops::filters::{radius_outlier_filter, random_subsample, sor_filter, voxel_subsample};
use crate::ops::ground::{CLASS_GROUND, CLASS_UNCLASSIFIED, GroundFilterOptions, classify_ground};
use crate::ops::m3c2::{M3c2Options, m3c2_distance};
use crate::ops::mesh::{c2m_distance, load_mesh, reconstruct_25d_mesh};
use crate::ops::raster::{
    build_dem, export_contours_csv, export_contours_dxf, export_dem_png, extract_contours,
};
use crate::ops::region_grow::{RegionGrowOptions, region_grow};
use crate::ops::registration::{Transform, icp};
use crate::ops::slice::{SliceAxis, multi_slice, slice_cloud};

/// Arguments of the headless mode.
#[derive(Debug, Parser)]
#[command(name = "gnista", version, about = "GPU point-cloud workstation")]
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
    /// Region growing segmentation: writes one file per cluster.
    #[arg(long, value_names = ["IN", "OUT"])]
    pub region_grow: Option<Vec<PathBuf>>,
    /// Euclidean connected-components clustering: writes one file per cluster.
    #[arg(long, value_names = ["IN", "OUT"])]
    pub cluster: Option<Vec<PathBuf>>,
    /// Ground classification filter (writes ASPRS class 2 for ground, 1 for non-ground).
    #[arg(long, value_names = ["IN", "OUT"])]
    pub ground_filter: Option<Vec<PathBuf>>,
    /// Grid cell size for `--ground-filter`, in world units (0 = auto).
    #[arg(long, default_value_t = 0.0, value_name = "SIZE")]
    pub grid_size: f64,
    /// Elevation tolerance above the ground surface for `--ground-filter`.
    #[arg(long, default_value_t = 0.45, value_name = "M")]
    pub height_threshold: f64,
    /// M3C2 signed change detection: `REF COMP OUT`.
    #[arg(long, value_names = ["REF", "COMP", "OUT"])]
    pub m3c2: Option<Vec<PathBuf>>,
    /// Cloud-to-Mesh distance: `CLOUD MESH_OR_CLOUD OUT`.
    #[arg(long, value_names = ["CLOUD", "MESH", "OUT"])]
    pub c2m: Option<Vec<PathBuf>>,
    /// Export a 2.5D Digital Elevation Model (DEM) PNG: `IN OUT.png`.
    #[arg(long, value_names = ["IN", "OUT"])]
    pub dem: Option<Vec<PathBuf>>,
    /// Apply shaded-relief hillshade to `--dem`.
    #[arg(long)]
    pub hillshade: bool,
    /// Extract elevation contours to DXF or CSV: `IN OUT.dxf`.
    #[arg(long, value_names = ["IN", "OUT"])]
    pub contours: Option<Vec<PathBuf>>,
    /// Vertical interval between contour lines for `--contours`.
    #[arg(long, default_value_t = 1.0, value_name = "M")]
    pub contour_interval: f64,
    /// Render a multi-cloud sequence (from `--demo` or `--render`) to numbered PNGs in `DIR`.
    #[arg(long, value_name = "DIR")]
    pub export_sequence: Option<PathBuf>,
    /// Render a multi-cloud sequence (or 360° turntable of `--demo`/`--render`) to an animated GIF.
    #[arg(long, value_name = "OUT.gif")]
    pub export_gif: Option<PathBuf>,
    /// Frame rate for `--export-gif` (default 12).
    #[arg(long, default_value_t = 12.0)]
    pub fps: f32,
    /// Convert a point cloud or spatial/IR scan to 3D Gaussian Splat (`.splat`): `IN OUT.splat`.
    #[arg(long, value_names = ["IN", "OUT"])]
    pub to_splat: Option<Vec<PathBuf>>,
    /// Convert a `.splat` file into a 2.5D triangle mesh (`.obj`): `IN.splat OUT.obj`.
    #[arg(long, value_names = ["IN", "OUT"])]
    pub splat_to_mesh: Option<Vec<PathBuf>>,
    /// Use watertight volumetric 3D voxel-boundary meshing for `--splat-to-mesh`.
    #[arg(long)]
    pub volumetric: bool,
    /// Fuse synchronized RGB or IR image + depth PNG into a `.splat` model: `COLOR_OR_IR DEPTH OUT.splat`.
    #[arg(long, value_names = ["COLOR", "DEPTH", "OUT"])]
    pub fuse_rgbd: Option<Vec<PathBuf>>,
    /// Prune low-opacity floater splats (supports `.splat` and INRIA 3DGS `.ply`): `IN OUT`.
    #[arg(long, value_names = ["IN", "OUT"])]
    pub prune_splat: Option<Vec<PathBuf>>,
    /// Minimum opacity `[0..1]` for `--prune-splat` and `--splat-to-mesh` (default 0.2).
    #[arg(long, default_value_t = 0.2)]
    pub min_opacity: f32,
    /// Extract keyframes from video (`ffmpeg`) and run `brush` 3DGS trainer: `VIDEO OUT.splat`.
    #[arg(long, value_names = ["VIDEO", "OUT"])]
    pub from_video: Option<Vec<PathBuf>>,
    /// Maximum normal deviation between neighbours, in degrees.
    #[arg(long, default_value_t = 15.0, value_name = "DEG")]
    pub angle: f32,
    /// Maximum surface variation a point may have and still join a cluster.
    #[arg(long, default_value_t = 0.05, value_name = "C")]
    pub curvature: f32,
    /// Minimum cluster size in points; smaller clusters are dropped.
    #[arg(long, default_value_t = 50, value_name = "N")]
    pub min_points: usize,
    /// Cross-section slices: writes one numbered file per slice.
    #[arg(long, value_names = ["IN", "OUT"])]
    pub slice: Option<Vec<PathBuf>>,
    /// Axis a `--slice` sweep steps along.
    #[arg(long, default_value = "z", value_name = "x|y|z")]
    pub slice_axis: String,
    /// Distance between slice planes of a `--slice` sweep, in world units.
    #[arg(long, value_name = "SIZE")]
    pub slice_step: Option<f64>,
    /// Thickness of each `--slice` slab (defaults to the step, so slabs touch).
    #[arg(long, value_name = "SIZE")]
    pub slice_thickness: Option<f64>,
    /// Print information about a cloud instead of processing it.
    #[arg(long, value_name = "IN")]
    pub info: Option<PathBuf>,
    /// Open the GUI on a synthetic demo scene (`terrain`, `building`,
    /// `topography`, `vegetation`, `two-scans`).
    #[arg(long, value_name = "NAME")]
    pub demo: Option<String>,
    /// Write a demo scene to a file and exit (`--demo terrain --write out.laz`).
    #[arg(long, value_name = "OUT")]
    pub write: Option<PathBuf>,
    /// Render a demo scene (or `--render IN`) to a PNG without a window.
    #[arg(long, value_name = "PNG")]
    pub screenshot: Option<PathBuf>,
    /// Cloud to render into `--screenshot` (defaults to the `--demo` sample).
    #[arg(long, value_name = "IN")]
    pub render: Option<PathBuf>,
    /// Screenshot resolution, e.g. `1920x1080`.
    #[arg(long, default_value = "1600x900", value_name = "WxH")]
    pub size: String,
    /// Rotation applied to the screenshot camera, in degrees.
    #[arg(long, default_value_t = 40.0)]
    pub yaw: f64,
    /// Elevation of the screenshot camera, in degrees.
    #[arg(long, default_value_t = 24.0)]
    pub pitch: f64,
    /// Seed of the demo generator.
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// Point size of the screenshot viewport, in pixels.
    #[arg(long, default_value_t = 2.5, value_name = "PX")]
    pub point_size: f32,
    /// Screenshot camera distance, as a multiple of the scene diagonal
    /// (defaults to framing the scene tightly).
    #[arg(long, value_name = "FACTOR")]
    pub distance: Option<f64>,
    /// Eye-dome lighting on the screenshot (`--no-edl` turns it off).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub edl: bool,
    /// Built-in eye-dome lighting preset: `Airborne Terrain`,
    /// `Indoor Architecture`, `Dense Vegetation` or `High-Density Fine`.
    #[arg(long, value_name = "NAME")]
    pub edl_preset: Option<String>,
    /// Strength of the eye-dome lighting shading (defaults to 1.0, or the
    /// value of the preset).
    #[arg(long, value_name = "S")]
    pub edl_strength: Option<f32>,
}

impl Cli {
    /// True when no headless operation was requested.
    pub fn is_empty(&self) -> bool {
        self.convert.is_none()
            && self.subsample.is_none()
            && self.sor.is_none()
            && self.ror.is_none()
            && self.icp.is_none()
            && self.region_grow.is_none()
            && self.cluster.is_none()
            && self.ground_filter.is_none()
            && self.m3c2.is_none()
            && self.c2m.is_none()
            && self.dem.is_none()
            && self.contours.is_none()
            && self.export_sequence.is_none()
            && self.export_gif.is_none()
            && self.to_splat.is_none()
            && self.splat_to_mesh.is_none()
            && self.fuse_rgbd.is_none()
            && self.prune_splat.is_none()
            && self.from_video.is_none()
            && self.slice.is_none()
            && self.info.is_none()
            && self.write.is_none()
            && self.screenshot.is_none()
    }

    /// Runs the requested operation, returning the text to print on success.
    pub fn run(&self) -> anyhow::Result<String> {
        if let Some(path) = &self.info {
            return self.info_cloud(path);
        }
        if let Some(path) = &self.write {
            return self.write_demo(path);
        }
        if let Some(path) = &self.screenshot {
            return self.render_screenshot(path);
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
        if let Some(args) = &self.region_grow {
            let (input, output) = pair(args, "--region-grow")?;
            return self.segment(&input, &output);
        }
        if let Some(args) = &self.cluster {
            let (input, output) = pair(args, "--cluster")?;
            return self.cluster_cloud(&input, &output);
        }
        if let Some(args) = &self.ground_filter {
            let (input, output) = pair(args, "--ground-filter")?;
            return self.ground_filter_cloud(&input, &output);
        }
        if let Some(args) = &self.m3c2 {
            if args.len() != 3 {
                bail!("--m3c2 needs REF COMP OUT, got {} paths", args.len());
            }
            return self.m3c2_cloud(&args[0], &args[1], &args[2]);
        }
        if let Some(args) = &self.c2m {
            if args.len() != 3 {
                bail!("--c2m needs CLOUD MESH OUT, got {} paths", args.len());
            }
            return self.c2m_cloud(&args[0], &args[1], &args[2]);
        }
        if let Some(args) = &self.dem {
            let (input, output) = pair(args, "--dem")?;
            return self.dem_export(&input, &output);
        }
        if let Some(args) = &self.contours {
            let (input, output) = pair(args, "--contours")?;
            return self.contours_export(&input, &output);
        }
        if let Some(dir) = &self.export_sequence {
            return self.export_sequence_dir(dir);
        }
        if let Some(path) = &self.export_gif {
            return self.export_sequence_gif(path);
        }
        if let Some(args) = &self.to_splat {
            let (input, output) = pair(args, "--to-splat")?;
            return self.cloud_to_splat_cmd(&input, &output);
        }
        if let Some(args) = &self.splat_to_mesh {
            let (input, output) = pair(args, "--splat-to-mesh")?;
            return self.splat_to_mesh_cmd(&input, &output);
        }
        if let Some(args) = &self.fuse_rgbd {
            if args.len() != 3 {
                bail!(
                    "--fuse-rgbd needs COLOR DEPTH OUT, got {} paths",
                    args.len()
                );
            }
            return self.fuse_rgbd_cmd(&args[0], &args[1], &args[2]);
        }
        if let Some(args) = &self.prune_splat {
            let (input, output) = pair(args, "--prune-splat")?;
            return self.prune_splat_cmd(&input, &output);
        }
        if let Some(args) = &self.from_video {
            let (video, output) = pair(args, "--from-video")?;
            return Ok(crate::ops::splat::video_to_splat(
                &video,
                &output,
                &Progress::new(1),
            )?);
        }
        if let Some(args) = &self.slice {
            let (input, output) = pair(args, "--slice")?;
            return self.slice_cloud(&input, &output);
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

    /// Region growing segmentation: one output file per cluster, named after
    /// the cluster label.
    fn segment(&self, input: &Path, output: &Path) -> anyhow::Result<String> {
        let cloud = self.load(input)?;
        let progress = Progress::new(1);
        let opts = RegionGrowOptions {
            angle_threshold_deg: self.angle,
            curvature_threshold: self.curvature,
            min_cluster_size: self.min_points,
            ..Default::default()
        };
        let result = region_grow(&cloud.data, &opts, &progress)?;
        if result.cluster_count == 0 {
            bail!(
                "no cluster reached --min-points {}; try a larger --angle, a higher --curvature or fewer points",
                self.min_points
            );
        }
        let mut children = Vec::with_capacity(result.cluster_count);
        for (label, indices) in result.clusters() {
            let mut child = cloud.clone();
            child.data = cloud.data.gather(&indices);
            child.bounds = child.data.bounds();
            child.scalar_fields.clear();
            child.meta.name = format!("region {label}");
            child.touch();
            children.push(child);
        }
        crate::io::export_clouds(output, &children, &Progress::new(1))
            .with_context(|| format!("writing {}", output.display()))?;
        let files = if children.len() == 1 {
            output.display().to_string()
        } else {
            format!("{}*", output.display())
        };
        Ok(format!(
            "{} clusters {:?} of {} points -> {files}",
            result.cluster_count,
            result.sizes,
            cloud.len()
        ))
    }

    /// Connected-components clustering: one output file per cluster.
    fn cluster_cloud(&self, input: &Path, output: &Path) -> anyhow::Result<String> {
        let cloud = self.load(input)?;
        let progress = Progress::new(1);
        let opts = ClusterOptions {
            radius: self.radius.unwrap_or(0.0),
            min_cluster_size: self.min_points,
        };
        let result = euclidean_cluster(&cloud.data, &opts, &progress)?;
        if result.cluster_count == 0 {
            bail!(
                "no cluster reached --min-points {}; try a larger --radius or fewer points",
                self.min_points
            );
        }
        let mut children = Vec::with_capacity(result.cluster_count);
        for (label, indices) in result.clusters() {
            let mut child = cloud.clone();
            child.data = cloud.data.gather(&indices);
            child.bounds = child.data.bounds();
            child.scalar_fields.clear();
            child.meta.name = format!("cluster {label}");
            child.touch();
            children.push(child);
        }
        crate::io::export_clouds(output, &children, &Progress::new(1))
            .with_context(|| format!("writing {}", output.display()))?;
        let files = if children.len() == 1 {
            output.display().to_string()
        } else {
            format!("{}*", output.display())
        };
        Ok(format!(
            "{} clusters {:?} (radius {:.3}) of {} points -> {files}",
            result.cluster_count,
            result.sizes,
            result.radius_used,
            cloud.len()
        ))
    }

    /// Ground classification filter: writes ASPRS class 2 (ground) and 1 (unclassified).
    fn ground_filter_cloud(&self, input: &Path, output: &Path) -> anyhow::Result<String> {
        let mut cloud = self.load(input)?;
        let progress = Progress::new(1);
        let opts = GroundFilterOptions {
            grid_size: self.grid_size,
            max_height_diff: self.height_threshold,
            ..Default::default()
        };
        let result = classify_ground(&cloud.data, &opts, &progress)?;
        let classes: Vec<u8> = result
            .is_ground
            .iter()
            .map(|&g| if g { CLASS_GROUND } else { CLASS_UNCLASSIFIED })
            .collect();
        cloud.data.classification = Some(classes);
        cloud.touch();
        let summary = self.save(&cloud, output)?;
        Ok(format!(
            "ground {}/{} (grid {:.2}) -> {summary}",
            result.ground_count,
            cloud.len(),
            result.grid_size_used
        ))
    }

    /// Batch slicing: one numbered output file per slab along `--slice-axis`.
    fn slice_cloud(&self, input: &Path, output: &Path) -> anyhow::Result<String> {
        let axis = SliceAxis::parse(&self.slice_axis).ok_or_else(|| {
            anyhow::anyhow!("unknown --slice-axis '{}'; pick x, y or z", self.slice_axis)
        })?;
        let step = self.slice_step.ok_or_else(|| {
            anyhow::anyhow!("--slice needs --slice-step <SIZE> to space the slabs")
        })?;
        let thickness = self.slice_thickness.unwrap_or(step);
        let cloud = self.load(input)?;
        let progress = Progress::new(1);
        let slabs = multi_slice(&cloud.data, axis, step, thickness, &progress)?;
        if slabs.is_empty() {
            bail!(
                "no slab of {} units along {} hold any point",
                thickness,
                axis.name()
            );
        }
        let children: Vec<Cloud> = slabs
            .iter()
            .enumerate()
            .map(|(i, slab)| {
                slice_cloud(
                    &cloud,
                    slab,
                    format!(
                        "slice {i:03} {:.3}..{:.3} {}",
                        slab.min,
                        slab.max,
                        axis.name()
                    ),
                )
            })
            .collect();
        crate::io::export_clouds(output, &children, &Progress::new(1))
            .with_context(|| format!("writing {}", output.display()))?;
        let files = if children.len() == 1 {
            output.display().to_string()
        } else {
            format!("{}*", output.display())
        };
        Ok(format!(
            "{} slices of {} points ({:.3} step, {:.3} thick) -> {files}",
            children.len(),
            cloud.len(),
            step,
            thickness
        ))
    }

    /// The demo clouds requested on the command line.
    fn demo_clouds(&self) -> anyhow::Result<Vec<Cloud>> {
        let name = self.demo.as_deref().unwrap_or("terrain");
        let kind = crate::examples::SampleKind::parse(name).ok_or_else(|| {
            anyhow::anyhow!(
                "unknown demo '{name}'; pick one of: {}",
                crate::examples::SampleKind::ALL
                    .iter()
                    .map(|k| k.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
        Ok(kind.build(self.seed))
    }

    /// M3C2 signed change detection between `reference` and `comparison`.
    fn m3c2_cloud(
        &self,
        reference_path: &Path,
        comp_path: &Path,
        output: &Path,
    ) -> anyhow::Result<String> {
        let mut reference = self.load(reference_path)?;
        let comp = self.load(comp_path)?;
        let progress = Progress::new(1);
        let opts = M3c2Options {
            proj_radius: self.radius.unwrap_or(0.0),
            ..Default::default()
        };
        let res = m3c2_distance(&reference.data, &comp.data, &opts, &progress)?;
        reference
            .scalar_fields
            .push(crate::cloud::ScalarField::from_values(
                crate::ops::m3c2::FIELD_DIST,
                res.finite_distances(),
            ));
        reference
            .scalar_fields
            .push(crate::cloud::ScalarField::from_values(
                crate::ops::m3c2::FIELD_UNCERTAINTY,
                res.finite_uncertainty(),
            ));
        reference.touch();
        let summary = self.save(&reference, output)?;
        Ok(format!(
            "M3C2 {}/{} valid points (proj_r {:.3}) -> {summary}",
            res.valid_count,
            reference.len(),
            res.proj_radius_used
        ))
    }

    /// Cloud-to-Mesh distance against `.obj`/`.stl` or a 2.5D reconstructed reference cloud.
    fn c2m_cloud(
        &self,
        cloud_path: &Path,
        mesh_path: &Path,
        output: &Path,
    ) -> anyhow::Result<String> {
        let mut cloud = self.load(cloud_path)?;
        let progress = Progress::new(1);
        let ext = mesh_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mesh = if ext == "obj" || ext == "stl" {
            load_mesh(mesh_path)?
        } else {
            let ref_cloud = self.load(mesh_path)?;
            reconstruct_25d_mesh(&ref_cloud.data, self.grid_size, &progress)?
        };
        let dists = c2m_distance(&cloud.data, &mesh, true, &progress)?;
        cloud
            .scalar_fields
            .push(crate::cloud::ScalarField::from_values(
                crate::ops::mesh::FIELD_C2M,
                dists,
            ));
        cloud.touch();
        let summary = self.save(&cloud, output)?;
        Ok(format!(
            "C2M against {} triangles -> {summary}",
            mesh.triangles.len()
        ))
    }

    /// Exports a 2.5D DEM (and optional hillshade) PNG.
    fn dem_export(&self, input: &Path, output: &Path) -> anyhow::Result<String> {
        let cloud = self.load(input)?;
        let dem = build_dem(&cloud.data, self.grid_size)?;
        export_dem_png(&dem, output, self.hillshade)?;
        Ok(format!(
            "DEM {}x{} (cell {:.3}, Z {:.2}..{:.2}) -> {}",
            dem.width,
            dem.height,
            dem.cell_size,
            dem.min_z,
            dem.max_z,
            output.display()
        ))
    }

    /// Extracts elevation contours to DXF or CSV.
    fn contours_export(&self, input: &Path, output: &Path) -> anyhow::Result<String> {
        let cloud = self.load(input)?;
        let dem = build_dem(&cloud.data, self.grid_size)?;
        let segs = extract_contours(&dem, self.contour_interval)?;
        let ext = output
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "csv" {
            export_contours_csv(&segs, output)?;
        } else {
            export_contours_dxf(&segs, output)?;
        }
        Ok(format!(
            "{} contour segments (interval {:.2}) -> {}",
            segs.len(),
            self.contour_interval,
            output.display()
        ))
    }

    /// Renders each cloud in a demo or `--render` input as a numbered PNG frame in `dir`.
    fn export_sequence_dir(&self, dir: &Path) -> anyhow::Result<String> {
        let (width, height) = parse_size(&self.size)?;
        std::fs::create_dir_all(dir)?;
        let (clouds, specs) = match &self.render {
            Some(input) => {
                let clouds = vec![self.load(input)?];
                let specs = clouds.iter().map(auto_color_spec).collect();
                (clouds, specs)
            }
            None => {
                let clouds = self.demo_clouds()?;
                let spec =
                    crate::examples::SampleKind::parse(self.demo.as_deref().unwrap_or("terrain"))
                        .map(|kind| kind.color_spec())
                        .unwrap_or(crate::cloud::RenderColorSpec::Rgb);
                let specs = vec![spec; clouds.len()];
                (clouds, specs)
            }
        };
        if clouds.is_empty() {
            bail!("no clouds to export");
        }
        let mut options = crate::examples::RenderOptions {
            width,
            height,
            yaw: self.yaw,
            pitch: self.pitch,
            ..Default::default()
        };
        options.view.point_size = self.point_size.max(1.0);
        options.view.edl.enabled = self.edl;
        if let Some(strength) = self.edl_strength {
            options.view.edl.strength = strength;
        }
        if let Some(distance) = self.distance {
            options.distance = distance;
        }
        if let Some(name) = &self.edl_preset {
            let preset = crate::render::edl::find(name)
                .ok_or_else(|| anyhow::anyhow!("unknown EDL preset '{name}'"))?;
            crate::render::edl::apply_preset(&preset, &mut options.view.edl);
        }
        for (idx, (cloud, spec)) in clouds.iter().zip(specs.iter()).enumerate() {
            let out_path = dir.join(format!("frame_{idx:04}.png"));
            let snapshot = crate::examples::gpu::render(
                std::slice::from_ref(cloud),
                std::slice::from_ref(spec),
                &options,
            )
            .map_err(|e| anyhow::anyhow!("rendering frame {idx}: {e}"))?;
            snapshot
                .save(&out_path)
                .map_err(|e| anyhow::anyhow!("writing {}: {e}", out_path.display()))?;
        }
        Ok(format!(
            "exported {} sequence frames ({width}x{height}) to {}",
            clouds.len(),
            dir.display()
        ))
    }

    /// Renders a multi-cloud sequence (or 36-frame 360° turntable if 1 cloud) to an animated GIF.
    fn export_sequence_gif(&self, output: &Path) -> anyhow::Result<String> {
        let (width, height) = parse_size(&self.size)?;
        let (clouds, specs) = match &self.render {
            Some(input) => {
                let clouds = vec![self.load(input)?];
                let specs = clouds.iter().map(auto_color_spec).collect();
                (clouds, specs)
            }
            None => {
                let clouds = self.demo_clouds()?;
                let spec =
                    crate::examples::SampleKind::parse(self.demo.as_deref().unwrap_or("terrain"))
                        .map(|kind| kind.color_spec())
                        .unwrap_or(crate::cloud::RenderColorSpec::Rgb);
                let specs = vec![spec; clouds.len()];
                (clouds, specs)
            }
        };
        if clouds.is_empty() {
            bail!("no clouds to export");
        }
        let mut options = crate::examples::RenderOptions {
            width,
            height,
            yaw: self.yaw,
            pitch: self.pitch,
            ..Default::default()
        };
        options.view.point_size = self.point_size.max(1.0);
        options.view.edl.enabled = self.edl;
        if let Some(strength) = self.edl_strength {
            options.view.edl.strength = strength;
        }
        if let Some(distance) = self.distance {
            options.distance = distance;
        }
        if let Some(name) = &self.edl_preset {
            let preset = crate::render::edl::find(name)
                .ok_or_else(|| anyhow::anyhow!("unknown EDL preset '{name}'"))?;
            crate::render::edl::apply_preset(&preset, &mut options.view.edl);
        }

        let mut frames = Vec::new();
        if clouds.len() == 1 {
            let steps = 36;
            for i in 0..steps {
                options.yaw = self.yaw + (i as f64) * (360.0 / steps as f64);
                let snap = crate::examples::gpu::render(&clouds, &specs, &options)
                    .map_err(|e| anyhow::anyhow!("rendering frame {i}: {e}"))?;
                frames.push((snap.width, snap.height, snap.rgba));
            }
        } else {
            for (idx, (cloud, spec)) in clouds.iter().zip(specs.iter()).enumerate() {
                let snap = crate::examples::gpu::render(
                    std::slice::from_ref(cloud),
                    std::slice::from_ref(spec),
                    &options,
                )
                .map_err(|e| anyhow::anyhow!("rendering frame {idx}: {e}"))?;
                frames.push((snap.width, snap.height, snap.rgba));
            }
        }
        crate::ui::capture::save_gif(&frames, self.fps, output)
            .map_err(|e| anyhow::anyhow!("writing {}: {e}", output.display()))?;
        Ok(format!(
            "exported {} GIF frames ({width}x{height} @ {:.0} fps) -> {}",
            frames.len(),
            self.fps,
            output.display()
        ))
    }

    fn cloud_to_splat_cmd(&self, input: &Path, output: &Path) -> anyhow::Result<String> {
        let cloud = self.load(input)?;
        let progress = Progress::new(1);
        let splat = crate::ops::splat::cloud_to_splat(&cloud.data, &progress)?;
        crate::formats::splat::write_splat(output, &splat)?;
        Ok(format!(
            "wrote {} Gaussian splats -> {}",
            splat.len(),
            output.display()
        ))
    }

    fn splat_to_mesh_cmd(&self, input: &Path, output: &Path) -> anyhow::Result<String> {
        let splat = if crate::formats::splat_ply::is_3dgs_ply(input) {
            crate::formats::splat_ply::read_inria_ply(input)?
        } else {
            crate::formats::splat::read_splat(input)?
        };
        let progress = Progress::new(1);
        let mesh = if self.volumetric {
            crate::ops::splat::splat_to_volumetric_mesh(
                &splat,
                self.min_opacity,
                self.grid_size,
                &progress,
            )?
        } else {
            crate::ops::splat::splat_to_mesh(&splat, self.min_opacity, self.grid_size, &progress)?
        };
        crate::ops::mesh::save_obj(output, &mesh)?;
        Ok(format!(
            "converted {} splats -> {} triangles ({})",
            splat.len(),
            mesh.triangles.len(),
            output.display()
        ))
    }

    fn fuse_rgbd_cmd(
        &self,
        color_path: &Path,
        depth_path: &Path,
        output: &Path,
    ) -> anyhow::Result<String> {
        let data = crate::ops::rgbd::fuse_rgbd_pair(color_path, depth_path, None, 1, 15.0)?;
        let progress = Progress::new(1);
        let splat = crate::ops::splat::cloud_to_splat(&data, &progress)?;
        if output
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("ply"))
        {
            crate::formats::splat_ply::write_inria_ply(output, &splat)?;
        } else {
            crate::formats::splat::write_splat(output, &splat)?;
        }
        Ok(format!(
            "fused {} RGB-D/IR pixels -> {} Gaussian splats ({})",
            data.len(),
            splat.len(),
            output.display()
        ))
    }

    fn prune_splat_cmd(&self, input: &Path, output: &Path) -> anyhow::Result<String> {
        let splat = if crate::formats::splat_ply::is_3dgs_ply(input) {
            crate::formats::splat_ply::read_inria_ply(input)?
        } else {
            crate::formats::splat::read_splat(input)?
        };
        let pruned = crate::ops::splat::prune_splats(&splat, self.min_opacity, f32::INFINITY);
        if output
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("ply"))
        {
            crate::formats::splat_ply::write_inria_ply(output, &pruned)?;
        } else {
            crate::formats::splat::write_splat(output, &pruned)?;
        }
        Ok(format!(
            "pruned {} -> {} splats (min_opacity {:.2}) -> {}",
            splat.len(),
            pruned.len(),
            self.min_opacity,
            output.display()
        ))
    }

    /// Writes the demo scene to `path` (one file per cloud for E57, a single
    /// file otherwise; extra clouds get a numeric suffix).
    fn write_demo(&self, path: &Path) -> anyhow::Result<String> {
        let clouds = self.demo_clouds()?;
        if self.demo.is_none() {
            bail!("--write needs --demo <NAME>");
        }
        let progress = Progress::new(1);
        let mut lines = Vec::new();
        for (i, cloud) in clouds.iter().enumerate() {
            let target = if clouds.len() == 1 {
                path.to_path_buf()
            } else {
                numbered(path, i)
            };
            crate::io::export_clouds(&target, std::slice::from_ref(cloud), &progress)
                .with_context(|| format!("writing {}", target.display()))?;
            lines.push(format!(
                "wrote {} ({} points) to {}",
                cloud.meta.name,
                cloud.data.len(),
                target.display()
            ));
        }
        Ok(lines.join("\n"))
    }

    /// Renders a scene headlessly and saves it as a PNG.
    fn render_screenshot(&self, path: &Path) -> anyhow::Result<String> {
        let (width, height) = parse_size(&self.size)?;
        let (clouds, specs) = match &self.render {
            Some(input) => {
                let clouds = vec![self.load(input)?];
                let specs = clouds.iter().map(auto_color_spec).collect();
                (clouds, specs)
            }
            None => {
                let clouds = self.demo_clouds()?;
                let spec =
                    crate::examples::SampleKind::parse(self.demo.as_deref().unwrap_or("terrain"))
                        .map(|kind| kind.color_spec())
                        .unwrap_or(crate::cloud::RenderColorSpec::Rgb);
                let specs = vec![spec; clouds.len()];
                (clouds, specs)
            }
        };
        if clouds.is_empty() {
            bail!("nothing to render");
        }
        let distance = match self.distance {
            Some(d) => {
                if !(d.is_finite() && d > 0.0) {
                    bail!("--distance must be a positive factor, got {d}");
                }
                Some(d)
            }
            None => None,
        };
        let mut options = crate::examples::RenderOptions {
            width,
            height,
            yaw: self.yaw,
            pitch: self.pitch,
            ..Default::default()
        };
        options.view.point_size = self.point_size.max(1.0);
        if let Some(name) = &self.edl_preset {
            let preset = crate::render::edl::find(name).ok_or_else(|| {
                anyhow::anyhow!(
                    "unknown EDL preset '{name}'; pick one of: {}",
                    crate::render::edl::PRESETS
                        .iter()
                        .map(|p| p.name)
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })?;
            crate::render::edl::apply_preset(&preset, &mut options.view.edl);
        } else {
            // Historically the headless renderer shaded at full strength.
            options.view.edl.strength = 1.0;
        }
        if let Some(strength) = self.edl_strength {
            if !strength.is_finite() || strength < 0.0 {
                bail!("--edl-strength must be a positive number, got {strength}");
            }
            options.view.edl.strength = strength;
        }
        options.view.edl.enabled = self.edl;
        if let Some(distance) = distance {
            options.distance = distance;
        }
        let snapshot = crate::examples::gpu::render(&clouds, &specs, &options)
            .map_err(|e| anyhow::anyhow!("rendering: {e}"))?;

        snapshot
            .save(path)
            .map_err(|e| anyhow::anyhow!("writing {}: {e}", path.display()))?;
        Ok(format!(
            "rendered {width}x{height} with {} -> {}",
            snapshot.adapter,
            path.display()
        ))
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

fn numbered(path: &Path, index: usize) -> PathBuf {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("cloud");
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("laz");
    path.with_file_name(format!("{stem}-{}{}", index + 1, dot_ext(ext)))
}

/// `.ext` or an empty string when the extension is missing.
fn dot_ext(ext: &str) -> String {
    if ext.is_empty() {
        String::new()
    } else {
        format!(".{ext}")
    }
}

/// Parses `1600x900` (also accepts `1600X900` and `1600*900`).
/// Picks the colouring that shows a loaded cloud best: its own RGB, then the
/// ASPRS class palette, then an elevation ramp.
fn auto_color_spec(cloud: &Cloud) -> crate::cloud::RenderColorSpec {
    let data = &cloud.data;
    if data.rgb.is_some() {
        crate::cloud::RenderColorSpec::Rgb
    } else if data.classification.is_some() {
        crate::cloud::RenderColorSpec::Classification {
            hide_invisible: false,
        }
    } else {
        crate::cloud::RenderColorSpec::Scalar {
            attribute: crate::cloud::ScalarAttribute::Elevation,
            map: crate::cloud::ColorMap::Viridis,
            min: 0.0,
            max: 0.0,
            clamp: true,
        }
    }
}

fn parse_size(text: &str) -> anyhow::Result<(u32, u32)> {
    let lower = text.to_ascii_lowercase();
    let (w, h) = lower
        .split_once('x')
        .or_else(|| lower.split_once('*'))
        .ok_or_else(|| anyhow::anyhow!("--size wants WIDTHxHEIGHT, got '{text}'"))?;
    let width: u32 = w
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("--size width must be a number, got '{w}'"))?;
    let height: u32 = h
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("--size height must be a number, got '{h}'"))?;
    if width == 0 || height == 0 {
        bail!("--size must be positive, got '{text}'");
    }
    Ok((width.min(8192), height.min(8192)))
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
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_accepts_x_and_star() {
        assert_eq!(parse_size("1600x900").unwrap(), (1600, 900));
        assert_eq!(parse_size("1600X900").unwrap(), (1600, 900));
        assert_eq!(parse_size("1600*900").unwrap(), (1600, 900));
        assert_eq!(parse_size(" 800 x 600 ").unwrap(), (800, 600));
    }

    #[test]
    fn size_rejects_zero_and_garbage() {
        assert!(parse_size("0x100").is_err());
        assert!(parse_size("100x0").is_err());
        assert!(parse_size("wide").is_err());
        assert!(parse_size("abcx100").is_err());
        assert!(parse_size("100xabc").is_err());
    }

    #[test]
    fn size_is_clamped_to_the_texture_limit() {
        assert_eq!(parse_size("100000x20000").unwrap(), (8192, 8192));
    }

    #[test]
    fn screenshot_colouring_prefers_rgb_then_classes_then_elevation() {
        use crate::cloud::{CloudData, RenderColorSpec};

        let mut data = CloudData::new();
        data.push_point([0.0, 0.0, 0.0]);
        let plain = Cloud::new_in_memory(1, "plain", data.clone());
        assert!(matches!(
            auto_color_spec(&plain),
            RenderColorSpec::Scalar { .. }
        ));

        let mut classed = data.clone();
        classed.classification = Some(vec![2]);
        let classed = Cloud::new_in_memory(1, "classed", classed);
        assert!(matches!(
            auto_color_spec(&classed),
            RenderColorSpec::Classification { .. }
        ));

        let mut coloured = data;
        coloured.rgb = Some(vec![[10, 20, 30]]);
        let coloured = Cloud::new_in_memory(1, "rgb", coloured);
        assert!(matches!(auto_color_spec(&coloured), RenderColorSpec::Rgb));
    }
}
