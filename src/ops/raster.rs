//! 2.5D Raster / DEM, hillshade PNG export, marching-squares contours, and
//! cross-section profile CSV / DXF export.

use std::io::Write;
use std::path::Path;

use crate::cloud::{CloudData, ColorMap};
use crate::error::{Error, Result};

/// Regular 2.5D elevation grid sampled over XY.
#[derive(Clone, Debug)]
pub struct DemGrid {
    pub width: usize,
    pub height: usize,
    pub min_x: f64,
    pub min_y: f64,
    pub cell_size: f64,
    /// Mean elevation per cell (`f64::NAN` where empty), row-major (`y * width + x`).
    pub z: Vec<f64>,
    pub min_z: f64,
    pub max_z: f64,
}

/// Builds a 2.5D Digital Elevation Model (mean Z per cell) from `data`.
pub fn build_dem(data: &CloudData, cell_size: f64) -> Result<DemGrid> {
    if data.is_empty() {
        return Err(Error::invalid("cannot build DEM from an empty cloud"));
    }
    let bounds = data.bounds();
    let span_x = bounds.size()[0].max(1e-3);
    let span_y = bounds.size()[1].max(1e-3);
    let cell = if cell_size > 0.0 && cell_size.is_finite() {
        cell_size
    } else {
        (span_x.max(span_y) / 128.0).max(1e-3)
    };
    let width = ((span_x / cell).ceil() as usize + 1).clamp(2, 2048);
    let height = ((span_y / cell).ceil() as usize + 1).clamp(2, 2048);
    let mut sum = vec![0.0f64; width * height];
    let mut cnt = vec![0u32; width * height];

    for i in 0..data.len() {
        let p = data.point(i);
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let gx = ((p[0] - bounds.min[0]) / cell).floor() as isize;
        let gy = ((p[1] - bounds.min[1]) / cell).floor() as isize;
        if gx >= 0 && gx < width as isize && gy >= 0 && gy < height as isize {
            let idx = gy as usize * width + gx as usize;
            sum[idx] += p[2];
            cnt[idx] += 1;
        }
    }

    let mut z = vec![f64::NAN; width * height];
    let mut min_z = f64::INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for i in 0..z.len() {
        if cnt[i] > 0 {
            let val = sum[i] / cnt[i] as f64;
            z[i] = val;
            min_z = min_z.min(val);
            max_z = max_z.max(val);
        }
    }
    if !min_z.is_finite() {
        return Err(Error::invalid(
            "DEM grid contains no finite elevation cells",
        ));
    }
    Ok(DemGrid {
        width,
        height,
        min_x: bounds.min[0],
        min_y: bounds.min[1],
        cell_size: cell,
        z,
        min_z,
        max_z,
    })
}

/// Exports a DEM heightmap or shaded-relief hillshade as an RGB PNG.
pub fn export_dem_png(dem: &DemGrid, path: &Path, hillshade: bool) -> Result<()> {
    let mut img = image::RgbImage::new(dem.width as u32, dem.height as u32);
    let span = (dem.max_z - dem.min_z).max(1e-6);
    // Sun vector (azimuth 315 deg, altitude 45 deg).
    let sun = [-0.5f64, 0.5, std::f64::consts::FRAC_1_SQRT_2];

    for y in 0..dem.height {
        for x in 0..dem.width {
            let idx = y * dem.width + x;
            let val = dem.z[idx];
            // Flip Y so north/top is up in image coordinates.
            let py = (dem.height - 1 - y) as u32;
            if !val.is_finite() {
                img.put_pixel(x as u32, py, image::Rgb([18, 20, 24]));
                continue;
            }
            let t = ((val - dem.min_z) / span) as f32;
            let mut rgb = ColorMap::Viridis.sample(t);
            if hillshade {
                let zl = dem.z[y * dem.width + x.saturating_sub(1)];
                let zr = dem.z[y * dem.width + (x + 1).min(dem.width - 1)];
                let zd = dem.z[y.saturating_sub(1) * dem.width + x];
                let zu = dem.z[(y + 1).min(dem.height - 1) * dem.width + x];
                let dzdx = if zl.is_finite() && zr.is_finite() {
                    (zr - zl) / (2.0 * dem.cell_size)
                } else {
                    0.0
                };
                let dzdy = if zd.is_finite() && zu.is_finite() {
                    (zu - zd) / (2.0 * dem.cell_size)
                } else {
                    0.0
                };
                let nx = -dzdx;
                let ny = -dzdy;
                let nz = 1.0;
                let len = (nx * nx + ny * ny + nz * nz).sqrt();
                let shade = ((nx * sun[0] + ny * sun[1] + nz * sun[2]) / len).clamp(0.15, 1.0);
                rgb = [
                    ((rgb[0] as f64) * shade).round() as u8,
                    ((rgb[1] as f64) * shade).round() as u8,
                    ((rgb[2] as f64) * shade).round() as u8,
                ];
            }
            img.put_pixel(x as u32, py, image::Rgb(rgb));
        }
    }
    img.save(path)
        .map_err(|e| Error::invalid(format!("saving DEM PNG: {e}")))?;
    Ok(())
}

/// Extracts marching-squares contour line segments at `interval` vertical spacing.
pub fn extract_contours(dem: &DemGrid, interval: f64) -> Result<Vec<([f64; 3], [f64; 3])>> {
    if !interval.is_finite() || interval <= 0.0 {
        return Err(Error::invalid("contour interval must be positive"));
    }
    let start_lvl = (dem.min_z / interval).ceil() as i64;
    let end_lvl = (dem.max_z / interval).floor() as i64;
    if end_lvl - start_lvl > 500 {
        return Err(Error::invalid(
            "too many contour levels (>500); increase --contour-interval",
        ));
    }

    let mut segments = Vec::new();
    for lvl in start_lvl..=end_lvl {
        let iso = lvl as f64 * interval;
        for y in 0..dem.height.saturating_sub(1) {
            for x in 0..dem.width.saturating_sub(1) {
                let z00 = dem.z[y * dem.width + x];
                let z10 = dem.z[y * dem.width + x + 1];
                let z11 = dem.z[(y + 1) * dem.width + x + 1];
                let z01 = dem.z[(y + 1) * dem.width + x];
                if ![z00, z10, z11, z01].iter().all(|v| v.is_finite()) {
                    continue;
                }
                let x0 = dem.min_x + (x as f64 + 0.5) * dem.cell_size;
                let x1 = dem.min_x + (x as f64 + 1.5) * dem.cell_size;
                let y0 = dem.min_y + (y as f64 + 0.5) * dem.cell_size;
                let y1 = dem.min_y + (y as f64 + 1.5) * dem.cell_size;

                let mut pts = Vec::with_capacity(4);
                let edges = [
                    ([x0, y0, z00], [x1, y0, z10]),
                    ([x1, y0, z10], [x1, y1, z11]),
                    ([x1, y1, z11], [x0, y1, z01]),
                    ([x0, y1, z01], [x0, y0, z00]),
                ];
                for (a, b) in edges {
                    let da = a[2] - iso;
                    let db = b[2] - iso;
                    if (da < 0.0 && db >= 0.0) || (da >= 0.0 && db < 0.0) {
                        let t = (iso - a[2]) / (b[2] - a[2]);
                        pts.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), iso]);
                    }
                }
                if pts.len() >= 2 {
                    segments.push((pts[0], pts[1]));
                    if pts.len() == 4 {
                        segments.push((pts[2], pts[3]));
                    }
                }
            }
        }
    }
    Ok(segments)
}

/// Exports 3D contour segments as an ASCII DXF file (`LINE` entities).
pub fn export_contours_dxf(segments: &[([f64; 3], [f64; 3])], path: &Path) -> Result<()> {
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(out, "0\nSECTION\n2\nENTITIES")?;
    for (a, b) in segments {
        writeln!(
            out,
            "0\nLINE\n8\nCONTOURS\n10\n{:.6}\n20\n{:.6}\n30\n{:.6}\n11\n{:.6}\n21\n{:.6}\n31\n{:.6}",
            a[0], a[1], a[2], b[0], b[1], b[2]
        )?;
    }
    writeln!(out, "0\nENDSEC\n0\nEOF")?;
    out.flush()?;
    Ok(())
}

/// Exports 3D contour segments as CSV (`x1,y1,z1,x2,y2,z2`).
pub fn export_contours_csv(segments: &[([f64; 3], [f64; 3])], path: &Path) -> Result<()> {
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(out, "x1,y1,z1,x2,y2,z2")?;
    for (a, b) in segments {
        writeln!(
            out,
            "{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
            a[0], a[1], a[2], b[0], b[1], b[2]
        )?;
    }
    out.flush()?;
    Ok(())
}

/// Exports 2D cross-section profile `(u, v)` samples as CSV.
pub fn export_profile_csv(samples: &[(f64, f64)], path: &Path) -> Result<()> {
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(out, "u,v")?;
    for (u, v) in samples {
        writeln!(out, "{u:.6},{v:.6}")?;
    }
    out.flush()?;
    Ok(())
}

/// Exports 2D cross-section profile `(u, v)` samples as ASCII DXF `POINT` entities.
pub fn export_profile_dxf(samples: &[(f64, f64)], path: &Path) -> Result<()> {
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(out, "0\nSECTION\n2\nENTITIES")?;
    for (u, v) in samples {
        writeln!(out, "0\nPOINT\n8\nPROFILE\n10\n{u:.6}\n20\n{v:.6}\n30\n0.0")?;
    }
    writeln!(out, "0\nENDSEC\n0\nEOF")?;
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_dem_and_extracts_contours() {
        let mut data = CloudData::new();
        for ix in 0..10 {
            for iy in 0..10 {
                data.push_point([ix as f64, iy as f64, ix as f64]);
            }
        }
        let dem = build_dem(&data, 1.0).expect("dem");
        let segs = extract_contours(&dem, 2.0).expect("contours");
        assert!(!segs.is_empty());
    }
}
