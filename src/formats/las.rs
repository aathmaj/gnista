//! LAS / LAZ import and export built on the `las` crate.
//!
//! Reading streams chunks of `PointData` so even multi-gigabyte LAZ files are
//! decoded without a huge single allocation. Intensities are normalised against
//! the per-file maximum so scalar ramps look consistent across scans.

use std::path::Path;

use las::{Builder, PointDataBuilder, Reader, Transform, Vector, Writer};
use rayon::prelude::*;

use crate::cloud::{Aabb, ClassTable, Cloud, CloudData};
use crate::error::{Error, Result};

/// Points decoded per streaming iteration.
const CHUNK_POINTS: u64 = 1 << 20;

/// Header-level information shown before the points are read.
#[derive(Clone, Debug)]
pub struct LasInfo {
    pub point_count: u64,
    pub point_format: u8,
    pub has_color: bool,
    pub has_gps_time: bool,
    pub bounds: Option<Aabb>,
    pub version: String,
    pub is_compressed: bool,
}

/// Reads only the header of a LAS/LAZ file.
pub fn read_info(path: &Path) -> Result<LasInfo> {
    let reader = Reader::from_path(path).map_err(|e| Error::Las(e.to_string()))?;
    let header = reader.header();
    let b = header.bounds();
    let format = *header.point_format();
    Ok(LasInfo {
        point_count: header.number_of_points(),
        point_format: format.to_u8().unwrap_or(0),
        has_color: format.has_color,
        has_gps_time: format.has_gps_time,
        bounds: Some(Aabb::from_min_max(
            [b.min.x, b.min.y, b.min.z],
            [b.max.x, b.max.y, b.max.z],
        )),
        version: format!("1.{}", header.version().minor),
        is_compressed: path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("laz")),
    })
}

/// Opens a LAS/LAZ file and streams every point into a fresh [`Cloud`].
pub fn read_cloud(path: &Path, name: String) -> Result<Cloud> {
    let (data, class_table, has_color) = read(path)?;
    let mut cloud = Cloud::new_in_memory(0, name, data);
    cloud.meta.has_color = has_color;
    cloud.meta.source_path = Some(path.to_path_buf());
    cloud.class_table = class_table;
    Ok(cloud)
}

/// Streams a LAS/LAZ file into memory, in a single pass over the file.
pub fn read(path: &Path) -> Result<(CloudData, ClassTable, bool)> {
    let mut reader = Reader::from_path(path).map_err(|e| Error::Las(e.to_string()))?;
    let header = reader.header().clone();
    let format = *header.point_format();
    let has_color = format.has_color;
    let has_gps = format.has_gps_time;
    let total = header.number_of_points();
    let capacity = total.min(u32::MAX as u64) as usize;

    let mut data = CloudData::with_capacity(capacity);
    let mut intensity_raw: Vec<u16> = Vec::with_capacity(capacity);
    let mut classes: Vec<u8> = Vec::with_capacity(capacity);
    let mut return_numbers: Vec<u8> = Vec::with_capacity(capacity);
    let mut returns: Vec<u8> = Vec::with_capacity(capacity);
    let mut colors: Vec<[u8; 3]> = Vec::with_capacity(if has_color { capacity } else { 0 });
    let mut times: Vec<f64> = Vec::with_capacity(if has_gps { capacity } else { 0 });
    let mut class_table = ClassTable::default();

    let mut read_total = 0u64;
    while read_total < total {
        let n = reader
            .read_points(CHUNK_POINTS.min(total - read_total))
            .map_err(|e| Error::Las(e.to_string()))?;
        let got = n.len() as u64;
        if got == 0 {
            break;
        }
        read_total += got;
        data.x.extend(n.x());
        data.y.extend(n.y());
        data.z.extend(n.z());
        intensity_raw.extend(n.intensity());
        classes.extend(n.classification());
        return_numbers.extend(n.return_number());
        returns.extend(n.number_of_returns());
        if has_color {
            if let Some(rgb) = n.rgb() {
                colors
                    .extend(rgb.map(|(r, g, b)| [(r >> 8) as u8, (g >> 8) as u8, (b >> 8) as u8]));
            } else {
                colors.extend(std::iter::repeat_n([128u8, 128, 128], got as usize));
            }
        }
        if has_gps {
            match n.gps_time() {
                Some(it) => times.extend(it),
                None => times.extend(std::iter::repeat_n(0.0, got as usize)),
            }
        }
    }

    if data.is_empty() {
        return Ok((data, class_table, has_color));
    }

    if has_color {
        data.rgb = Some(colors);
    }
    let max_intensity = intensity_raw.par_iter().copied().max().unwrap_or(0).max(1);
    data.intensity = Some(
        intensity_raw
            .par_iter()
            .map(|v| *v as f32 / max_intensity as f32)
            .collect(),
    );
    for &c in &classes {
        class_table.ensure(c);
    }
    data.classification = Some(classes);
    data.return_number = Some(return_numbers);
    data.number_of_returns = Some(returns);
    if has_gps {
        data.gps_time = Some(times);
    }
    data.ensure_aligned();
    Ok((data, class_table, has_color))
}

/// Writes a cloud to LAS, or to LAZ when the extension is `.laz`.
pub fn write(path: &Path, data: &CloudData) -> Result<()> {
    // `las` only writes LAZ when the `laz` feature is enabled, which it is.
    write_inner(path, data).map_err(|e| Error::Las(e.to_string()))
}

/// LAS point formats carry fixed attribute sets, so the header has to advertise
/// exactly the attributes that are actually present: a format-0 file whose
/// points carry GPS time is rejected by `las` ("attributes do not match").
fn format_code_for(data: &CloudData, has_gps: bool) -> u8 {
    let has_color = data.rgb.is_some();
    match (has_color, has_gps) {
        (true, true) => 3,
        (true, false) => 2,
        (false, true) => 1,
        (false, false) => 0,
    }
}

/// Strips every optional attribute the header does not advertise.
fn fit_to_format(data: &mut CloudData, code: u8) {
    if code & 0b10 == 0 {
        data.rgb = None;
    }
    if code & 0b01 == 0 {
        data.gps_time = None;
    }
}

fn write_inner(path: &Path, data: &CloudData) -> las::Result<()> {
    // `las` validates every attribute against the point format, so drop the
    // ones the chosen format cannot carry instead of failing the whole write.
    let mut owned = data.clone();
    // Only the presence of attributes decides the code: an intensity channel
    // does not change the LAS point format.
    let code = format_code_for(&owned, owned.gps_time.is_some());
    fit_to_format(&mut owned, code);
    let data: &CloudData = &owned;
    let format_code = code;
    let mut builder = Builder::from((1, 4));
    // Build the format by hand: `Format::new` leaves `extra_bytes` at its
    // default (2), which then never matches the points we write.
    let mut point_format = las::point::Format::new(format_code)?;
    point_format.extra_bytes = 0;
    builder.point_format = point_format;
    builder.generating_software = format!("PointForge {}", crate::APP_VERSION);

    // Quantise with a 1 mm scale anchored at the bounding-box corner so the
    // I32 offsets stay small even for UTM-sized scans.
    let bounds = data.bounds();
    let mut scales = [0.0f64; 3];
    let mut offsets = [0.0f64; 3];
    for axis in 0..3 {
        offsets[axis] = if bounds.is_empty() {
            0.0
        } else {
            bounds.min[axis]
        };
        scales[axis] = 0.001;
    }
    builder.transforms = Vector {
        x: Transform {
            scale: scales[0],
            offset: offsets[0],
        },
        y: Transform {
            scale: scales[1],
            offset: offsets[1],
        },
        z: Transform {
            scale: scales[2],
            offset: offsets[2],
        },
    };
    let header = builder.into_header()?;

    let n = data.x.len();
    let points: Vec<las::Point> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut p = las::Point::default();
            p.x = data.x[i];
            p.y = data.y[i];
            p.z = data.z[i];
            if let Some(c) = &data.intensity {
                p.intensity = (c[i].clamp(0.0, 1.0) * u16::MAX as f32) as u16;
            }
            if let Some(c) = &data.rgb {
                p.color = Some(las::Color {
                    red: (c[i][0] as u16) * 257,
                    green: (c[i][1] as u16) * 257,
                    blue: (c[i][2] as u16) * 257,
                });
            }
            if let Some(c) = &data.classification {
                p.classification =
                    las::point::Classification::new(c[i]).unwrap_or_else(|_| match c[i] {
                        12 => las::point::Classification::RoadSurface,
                        other => las::point::Classification::UserDefinable(other),
                    });
            }
            if let Some(c) = &data.return_number {
                p.return_number = c[i].clamp(1, 15);
            }
            if let Some(c) = &data.number_of_returns {
                p.number_of_returns = c[i].clamp(1, 15);
            }
            if let Some(c) = &data.gps_time {
                p.gps_time = Some(c[i]);
            }
            p
        })
        .collect();

    let mut writer = Writer::from_path(path, header)?;
    const BATCH: usize = 1 << 20;
    let mut start = 0;
    while start < points.len() {
        let end = (start + BATCH).min(points.len());
        let batch = points[start..end].to_vec();
        // `PointDataBuilder::new()` defaults to point format 0; build the slab
        // for the header's actual format so the records decode correctly.
        let pd = PointDataBuilder::new()
            .for_header(writer.header())
            .build_from_points(batch)?;
        writer.write_points(&pd)?;
        start = end;
    }
    writer.close()
}
