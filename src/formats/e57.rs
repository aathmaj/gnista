//! ASTM E57 import and export via the `e57` crate.
//!
//! Every point cloud inside a file becomes a separate [`Cloud`]; spherical-only
//! scans are converted to Cartesian coordinates automatically, and the scan pose
//! (rigid transform) is baked in so all clouds line up in world space.

use std::path::Path;

use e57::{
    CartesianCoordinate, E57Writer, RawValues, Record, RecordDataType, RecordName, RecordValue,
};
use rayon::prelude::*;

use crate::cloud::{Cloud, CloudData};
use crate::error::{Error, Result};

/// Metadata of one scan inside an E57 file.
#[derive(Clone, Debug)]
pub struct E57CloudInfo {
    pub name: String,
    pub has_color: bool,
    pub has_intensity: bool,
}

/// Lists the point clouds stored in a file without decoding the points.
pub fn list(path: &Path) -> Result<Vec<E57CloudInfo>> {
    let reader = e57::E57Reader::from_file(path).map_err(|e| Error::E57(e.to_string()))?;
    Ok(reader
        .pointclouds()
        .iter()
        .map(|pc| E57CloudInfo {
            name: pc.name.clone().unwrap_or_else(|| "Scan".to_string()),
            has_color: pc.has_color(),
            has_intensity: pc.has_intensity(),
        })
        .collect())
}

/// Imports every point cloud of an E57 file.
pub fn read_all(path: &Path) -> Result<Vec<Cloud>> {
    let mut reader = e57::E57Reader::from_file(path).map_err(|e| Error::E57(e.to_string()))?;
    let clouds = reader.pointclouds();
    if clouds.is_empty() {
        return Err(Error::E57(format!("{} contains no point clouds", path.display())));
    }
    let mut out = Vec::with_capacity(clouds.len());
    for (index, pc) in clouds.iter().enumerate() {
        let name = pc
            .name
            .clone()
            .filter(|n| !n.trim().is_empty())
            .unwrap_or_else(|| format!("Scan {}", index + 1));
        let mut data = CloudData::new();
        let mut has_color = false;
        let mut intensities: Vec<f32> = Vec::new();
        {
            let iter = reader
                .pointcloud_simple(pc)
                .map_err(|e| Error::E57(e.to_string()))?;
            for point in iter {
                let p = point.map_err(|e| Error::E57(e.to_string()))?;
                match p.cartesian {
                    CartesianCoordinate::Valid { x, y, z } => data.push_point([x, y, z]),
                    CartesianCoordinate::Direction { x, y, z } => data.push_point([x, y, z]),
                    CartesianCoordinate::Invalid => continue,
                }
                if let Some(c) = p.color {
                    has_color = true;
                    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                    let entry = [to_u8(c.red), to_u8(c.green), to_u8(c.blue)];
                    match data.rgb.as_mut() {
                        Some(v) => v.push(entry),
                        None => data.rgb = Some(vec![entry; data.len() - 1])
                    }
                }
                intensities.push(p.intensity.unwrap_or(0.0));
            }
        }
        data.ensure_aligned();
        if intensities.len() == data.len() && pc.has_intensity() {
            let max = intensities.par_iter().copied().fold(|| 0.0f32, |a, b| a.max(b)).reduce(|| 0.0f32, f32::max);
            if max > 1.0 {
                intensities.par_iter_mut().for_each(|v| *v /= max);
            }
            data.intensity = Some(intensities);
        }
        let mut cloud = Cloud::new_in_memory(0, name, data);
        cloud.meta.has_color = has_color;
        cloud.meta.source_path = Some(path.to_path_buf());
        out.push(cloud);
    }
    Ok(out)
}

/// Imports the first point cloud of a file.
pub fn read_cloud(path: &Path) -> Result<Cloud> {
    read_all(path)?
        .into_iter()
        .next()
        .ok_or_else(|| Error::E57(format!("{} contains no point clouds", path.display())))
}

/// Writes clouds to a new E57 file, one scan per cloud.
pub fn write(path: &Path, clouds: &[Cloud]) -> Result<()> {
    if clouds.is_empty() {
        return Err(Error::E57("nothing to write".into()));
    }
    let mut file = E57Writer::from_file(path, GUID).map_err(|e| Error::E57(e.to_string()))?;
    for (index, cloud) in clouds.iter().enumerate() {
        let d = &cloud.data;
        let has_color = d.rgb.is_some();
        let has_intensity = d.intensity.is_some();

        let mut prototype = vec![
            Record { name: RecordName::CartesianX, data_type: RecordDataType::Double { min: None, max: None } },
            Record { name: RecordName::CartesianY, data_type: RecordDataType::Double { min: None, max: None } },
            Record { name: RecordName::CartesianZ, data_type: RecordDataType::Double { min: None, max: None } },
        ];
        if has_color {
            prototype.push(Record { name: RecordName::ColorRed, data_type: RecordDataType::Integer { min: 0, max: 255 } });
            prototype.push(Record { name: RecordName::ColorGreen, data_type: RecordDataType::Integer { min: 0, max: 255 } });
            prototype.push(Record { name: RecordName::ColorBlue, data_type: RecordDataType::Integer { min: 0, max: 255 } });
        }
        if has_intensity {
            prototype.push(Record { name: RecordName::Intensity, data_type: RecordDataType::Single { min: None, max: None } });
        }

        let mut writer = file
            .add_pointcloud(
                &format!("{}-{index}", GUID),
                prototype,
            )
            .map_err(|e| Error::E57(e.to_string()))?;
        for i in 0..d.len() {
            let mut values: RawValues = Vec::with_capacity(6);
            values.push(RecordValue::Double(d.x[i]));
            values.push(RecordValue::Double(d.y[i]));
            values.push(RecordValue::Double(d.z[i]));
            if let Some(c) = &d.rgb {
                values.push(RecordValue::Integer(c[i][0] as i64));
                values.push(RecordValue::Integer(c[i][1] as i64));
                values.push(RecordValue::Integer(c[i][2] as i64));
            }
            if let Some(c) = &d.intensity {
                values.push(RecordValue::Single(c[i]));
            }
            writer
                .add_point(values)
                .map_err(|e| Error::E57(e.to_string()))?;
        }
        writer.finalize().map_err(|e| Error::E57(e.to_string()))?;
    }
    file.finalize().map_err(|e| Error::E57(e.to_string()))?;
    Ok(())
}
/// Stable GUID used for files written by PointForge.
const GUID: &str = "2b6b8b4a-6a5a-4f47-9d6b-1178c6f2b6f1";

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Cloud {
        let mut d = CloudData::new();
        for i in 0..32 {
            d.push_point([i as f64, (i % 3) as f64, 0.5]);
        }
        d.rgb = Some((0..32).map(|i| [i as u8 * 8, 20, 40]).collect());
        Cloud::new_in_memory(0, "scan", d)
    }

    #[test]
    fn e57_roundtrip() {
        let path = crate::scratch::scratch_root().join("rt.e57");
        let c = sample();
        write(&path, std::slice::from_ref(&c)).unwrap();
        let info = list(&path).unwrap();
        assert_eq!(info.len(), 1);
        let back = read_all(&path).unwrap();
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].len(), 32);
        assert!((back[0].data.x[5] - 5.0).abs() < 1e-6);
    }

    #[test]
    fn missing_file_is_an_error() {
        assert!(read_all(Path::new("nope-123.e57")).is_err());
    }
}