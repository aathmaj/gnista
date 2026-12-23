//! File import/export glue: format dispatch, progress reporting and the
//! conversion helpers shared by the GUI and the CLI.

use std::path::Path;

use crate::cloud::{Cloud, CloudData, RenderColorSpec};
use crate::error::{Error, Result};
use crate::formats::{ImportOptions, PointFormat};
use crate::job::{JobOutcome, Progress};

/// Formats offered in the save dialog.
pub const EXPORT_FORMATS: &[(&str, &str)] = &[
    ("laz", "LAZ (compressed LAS)"),
    ("las", "LAS"),
    ("copc.laz", "COPC (cloud optimized)"),
    ("e57", "E57"),
    ("ply", "PLY (binary)"),
    ("splat", "3D Gaussian Splat (.splat)"),
    ("csv", "CSV"),
];

/// Imports one file, dispatching on its extension.
pub fn import_file(
    path: &Path,
    name: &str,
    options: &ImportOptions,
    progress: &Progress,
) -> Result<JobOutcome> {
    let format = PointFormat::from_path(path).ok_or_else(|| Error::UnsupportedFormat {
        path: path.to_path_buf(),
        detail: "supported: las, laz, copc.laz, e57, ply, csv, xyz, txt".to_string(),
    })?;
    progress.set_total(100);
    progress.set_stage(format!("reading {}", format.name()));
    progress.check()?;
    let mut clouds: Vec<Cloud> = match format {
        PointFormat::Las | PointFormat::Laz => {
            vec![crate::formats::las::read_cloud(path, name.to_string())?]
        }
        PointFormat::Copc => {
            let info = crate::formats::copc::read_info(path)?;
            progress.set_total(info.point_count.max(1));
            progress.set_stage("streaming COPC".to_string());
            vec![crate::formats::copc::read_cloud(
                path,
                name.to_string(),
                None,
                None,
            )?]
        }
        PointFormat::E57 => crate::formats::e57::read_all(path)?,
        PointFormat::Ply => vec![crate::formats::ply::read_cloud(path, name.to_string())?],
        PointFormat::Splat => vec![crate::formats::splat::read_cloud(path, name.to_string())?],
        PointFormat::Csv | PointFormat::Xyz | PointFormat::Txt => {
            vec![read_ascii(path, name, options)?]
        }
    };
    progress.check()?;
    progress.set_done(progress.total());
    for cloud in clouds.iter_mut() {
        cloud.meta.source_path = Some(path.to_path_buf());
    }
    if clouds.is_empty() {
        return Err(Error::invalid(format!(
            "{} contains no clouds",
            path.display()
        )));
    }
    Ok(match clouds.len() {
        1 => JobOutcome::Cloud(Box::new(clouds.remove(0))),
        _ => JobOutcome::Clouds(clouds),
    })
}

/// Reads a delimited text file, completing the caller's column mapping when
/// it only covers part of the file.
///
/// `ImportOptions::default()` is what a script or the CLI passes: it maps X/Y/Z
/// and nothing else. Applying that verbatim to a 31 column survey export would
/// silently drop every other attribute, so a partially specified mapping is
/// refined from the layout of the file itself:
///
/// * a header row supplies the roles for the columns the caller left out;
/// * a comma (or semicolon, tab) separated file that matches the Gnista CSV
///   export layout keeps its intensity, classification and colour columns.
fn read_ascii(path: &Path, name: &str, options: &ImportOptions) -> Result<Cloud> {
    let mut ascii = options.ascii.clone();
    let only_xyz = ascii.columns.iter().all(|c| {
        matches!(
            c,
            crate::formats::ascii::AsciiColumn::X
                | crate::formats::ascii::AsciiColumn::Y
                | crate::formats::ascii::AsciiColumn::Z
        )
    });
    if only_xyz && !ascii.has_header {
        match crate::formats::ascii::sniff(path) {
            Ok(preview) if preview.guess.len() > ascii.columns.len() => {
                ascii.columns = preview.guess;
                ascii.has_header = preview.has_header;
                ascii.delimiter = preview.delimiter;
            }
            _ => {}
        }
    }
    crate::formats::ascii::read_cloud(path, name.to_string(), &ascii)
}

/// Writes clouds to `path`, picking the writer from the extension.
pub fn export_clouds(path: &Path, clouds: &[Cloud], progress: &Progress) -> Result<()> {
    if clouds.is_empty() {
        return Err(Error::invalid("nothing to export"));
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let copc = path
        .file_name()
        .and_then(|e| e.to_str())
        .map(|n| n.to_ascii_lowercase().ends_with(".copc.laz"))
        .unwrap_or(false);
    let format = if copc {
        Some(PointFormat::Copc)
    } else {
        PointFormat::from_extension(&ext)
    };
    let format = format.ok_or_else(|| Error::UnsupportedFormat {
        path: path.to_path_buf(),
        detail: "export supports las, laz, copc.laz, e57, ply and csv".to_string(),
    })?;
    progress.set_stage(format!("writing {}", format.name()));
    match format {
        PointFormat::Las | PointFormat::Laz => {
            for cloud in clouds {
                progress.check()?;
                let target = if clouds.len() > 1 {
                    numbered(path, &cloud.meta.name)
                } else {
                    path.to_path_buf()
                };
                crate::formats::las::write(&target, &cloud.data)?;
            }
        }
        PointFormat::Copc => {
            for cloud in clouds {
                progress.check()?;
                let target = if clouds.len() > 1 {
                    numbered(path, &cloud.meta.name)
                } else {
                    path.to_path_buf()
                };
                let temp = target.with_extension("tmp.las");
                crate::formats::las::write(&temp, &cloud.data)?;
                let result = crate::formats::copc::convert(&temp, &target, 50_000);
                let _ = std::fs::remove_file(&temp);
                result?;
            }
        }
        PointFormat::E57 => {
            crate::formats::e57::write(path, clouds)?;
        }
        PointFormat::Ply => {
            for cloud in clouds {
                progress.check()?;
                let target = if clouds.len() > 1 {
                    numbered(path, &cloud.meta.name)
                } else {
                    path.to_path_buf()
                };
                crate::formats::ply::write(&target, &cloud.data, true)?;
            }
        }
        PointFormat::Splat => {
            for cloud in clouds {
                progress.check()?;
                let target = if clouds.len() > 1 {
                    numbered(path, &cloud.meta.name)
                } else {
                    path.to_path_buf()
                };
                let splat = crate::ops::splat::cloud_to_splat(&cloud.data, progress)?;
                crate::formats::splat::write_splat(&target, &splat)?;
            }
        }
        PointFormat::Csv | PointFormat::Xyz | PointFormat::Txt => {
            for cloud in clouds {
                progress.check()?;
                let target = if clouds.len() > 1 {
                    numbered(path, &cloud.meta.name)
                } else {
                    path.to_path_buf()
                };
                crate::formats::csv_export::write(&target, &cloud.data)?;
            }
        }
    }
    progress.set_done(progress.total());
    Ok(())
}

/// Inserts `_<name>` before the extension so multi-cloud exports do not clash.
pub fn numbered(path: &Path, name: &str) -> std::path::PathBuf {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("cloud");
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let file = if ext.is_empty() {
        format!("{stem}_{clean}")
    } else {
        format!("{stem}_{clean}.{ext}")
    };
    path.with_file_name(file)
}

/// Default render colour for a freshly imported cloud.
pub fn default_spec(cloud: &Cloud) -> RenderColorSpec {
    if cloud.meta.has_color {
        RenderColorSpec::Rgb
    } else {
        RenderColorSpec::Uniform(cloud.meta.fallback_rgb)
    }
}

/// Concatenates clouds into one, used by `merge`.
pub fn merge(name: &str, clouds: &[&Cloud]) -> Result<Cloud> {
    let mut data = CloudData::new();
    for cloud in clouds {
        data.append(&cloud.data);
    }
    Ok(Cloud::new_in_memory(0, name, data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbered_keeps_extension() {
        let p = numbered(Path::new("scan.laz"), "part a");
        assert_eq!(
            p.file_name().and_then(|f| f.to_str()),
            Some("scan_part_a.laz")
        );
    }

    #[test]
    fn missing_file_is_an_error() {
        let progress = Progress::new(1);
        let err = import_file(
            Path::new("nope-123.ply"),
            "nope",
            &ImportOptions::default(),
            &progress,
        );
        assert!(err.is_err());
    }
}
