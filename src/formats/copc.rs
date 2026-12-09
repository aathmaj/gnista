//! COPC (Cloud Optimized Point Cloud) import, plus LAS to COPC conversion.
//!
//! A COPC file is an octree over the same LAS payload, so import reads the
//! hierarchy and streams the points at the requested level of detail. This makes
//! it possible to view a 10-billion-point file by loading only a coarse preview.

use std::path::Path;
use std::sync::OnceLock;

use copc_reader::{BoundsSelection, CopcReader, LodSelection};

use crate::cloud::{Aabb, Cloud, CloudData};
use crate::error::{Error, Result};

/// Header information of a COPC file.
#[derive(Clone, Debug)]
pub struct CopcInfo {
    pub point_count: u64,
    pub bounds: Option<Aabb>,
    pub node_count: usize,
    pub max_level: i32,
    pub has_color: bool,
}

/// Reads the COPC hierarchy and LAS header without decoding points.
pub fn read_info(path: &Path) -> Result<CopcInfo> {
    let reader = CopcReader::from_path(path).map_err(|e| Error::Copc(e.to_string()))?;
    let header = *reader.header();
    let entries = reader.file().hierarchy_walk();
    let max_level = entries.iter().map(|e| e.key.level).max().unwrap_or(0);
    let format = las::point::Format::new(header.point_data_record_format)
        .map_err(|e| Error::Copc(e.to_string()))?;
    Ok(CopcInfo {
        point_count: header.number_of_points,
        bounds: Some(Aabb::from_min_max(
            [header.min_x, header.min_y, header.min_z],
            [header.max_x, header.max_y, header.max_z],
        )),
        node_count: entries.len(),
        max_level,
        has_color: format.has_color,
    })
}

/// Streams the points of a COPC file at a given level of detail.
///
/// `max_level` of `None` reads full resolution; `Some(n)` reads everything down
/// to octree level `n`, which is the coarse preview shown while indexing.
pub fn read_cloud(
    path: &Path,
    name: String,
    max_level: Option<i32>,
    preview_limit: Option<usize>,
) -> Result<Cloud> {
    let mut reader = CopcReader::from_path(path).map_err(|e| Error::Copc(e.to_string()))?;
    let header = *reader.header();
    let has_color = las::point::Format::new(header.point_data_record_format)
        .map(|f| f.has_color)
        .unwrap_or(false);
    let lod = match max_level {
        None => LodSelection::All,
        Some(l) => LodSelection::LevelMinMax(0, l.saturating_add(1)),
    };
    let iter = reader
        .points(lod, BoundsSelection::All)
        .map_err(|e| Error::Copc(e.to_string()))?;

    let max_allowed = preview_limit.unwrap_or(usize::MAX);
    let mut data = CloudData::new();
    let mut intensities: Vec<f32> = Vec::new();
    let mut classes: Vec<u8> = Vec::new();
    let mut colors: Vec<[u8; 3]> = Vec::new();
    for p in iter {
        let p = p.map_err(|e| Error::Copc(e.to_string()))?;
        data.push_point([p.x, p.y, p.z]);
        intensities.push(p.intensity as f32);
        classes.push(u8::from(p.classification));
        if has_color {
            let c = p.color.unwrap_or_default();
            colors.push([
                (c.red >> 8) as u8,
                (c.green >> 8) as u8,
                (c.blue >> 8) as u8,
            ]);
        }
        if data.len() >= max_allowed {
            break;
        }
    }

    if data.is_empty() {
        return Err(Error::Copc(format!(
            "{} contains no readable points",
            path.display()
        )));
    }
    if has_color && colors.len() == data.len() {
        data.rgb = Some(colors);
    }
    let max_i = intensities.iter().copied().fold(0.0f32, f32::max);
    if max_i > 0.0 {
        intensities.iter_mut().for_each(|v| *v /= max_i);
    }
    data.intensity = Some(intensities);
    data.classification = Some(classes);
    data.ensure_aligned();

    let mut cloud = Cloud::new_in_memory(0, name, data);
    cloud.meta.has_color = has_color;
    cloud.meta.source_path = Some(path.to_path_buf());
    Ok(cloud)
}

/// The COPC writer streams through temporary files in the process temp
/// directory, which some hardened Windows configurations refuse; fall back to a
/// directory we know is writable (the app's own scratch space) then.
fn ensure_temp_dir() -> Result<()> {
    static CHECKED: OnceLock<()> = OnceLock::new();
    if CHECKED.get().is_some() {
        return Ok(());
    }
    let probe = std::env::temp_dir().join("pointforge-temp-probe");
    match std::fs::File::create(&probe) {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            let _ = CHECKED.set(());
            Ok(())
        }
        Err(_) => {
            let fallback = crate::scratch::scratch_root().join("tmp");
            std::fs::create_dir_all(&fallback).map_err(|e| Error::io(fallback.clone(), e))?;
            // `tempfile` honours TMPDIR/TEMP/TMP on every platform. Setting
            // environment variables is process-global, hence `unsafe` in 2024.
            unsafe {
                std::env::set_var("TMPDIR", &fallback);
                std::env::set_var("TEMP", &fallback);
                std::env::set_var("TMP", &fallback);
            }
            let _ = CHECKED.set(());
            Ok(())
        }
    }
}

/// Converts a LAS or LAZ file into COPC at `dest`.
///
/// COPC requires LAS point format 6, 7 or 8; the writer re-encodes the points so
/// older formats are upgraded transparently.
pub fn convert(source: &Path, dest: &Path, max_points_per_node: u32) -> Result<()> {
    ensure_temp_dir()?;
    let params = copc_writer::CopcWriterParams::new(max_points_per_node.max(1_000));
    let spill = dest
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("pointforge-spill");
    std::fs::create_dir_all(&spill).map_err(|e| Error::io(spill.clone(), e))?;
    let result = copc_writer::convert_las_to_copc_streaming(
        source,
        dest,
        &params,
        &spill,
        &copc_core::NeverCancel,
    );
    let _ = std::fs::remove_dir_all(&spill);
    result.map_err(|e| Error::Copc(redact_user_path(&e.to_string())))
}

/// `copc-writer` embeds absolute temp paths in its error text; keep logs tidy.
fn redact_user_path(text: &str) -> String {
    match std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        Ok(home) if !home.is_empty() => text.replace(&home, "~"),
        _ => text.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_file_is_an_error() {
        assert!(read_info(Path::new("nope-456.copc.laz")).is_err());
    }
}
