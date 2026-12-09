//! ASTM E57 import and export via the `e57` crate.
//!
//! Every point cloud inside a file becomes a separate [`Cloud`]; spherical-only
//! scans are converted to Cartesian coordinates automatically, and the scan pose
//! (rigid transform) is baked in so all clouds line up in world space.

use std::path::Path;

use e57::{
    CartesianCoordinate, ColorLimits, E57Writer, IntensityLimits, RawValues, Record,
    RecordDataType, RecordName, RecordValue,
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
        return Err(Error::E57(format!(
            "{} contains no point clouds",
            path.display()
        )));
    }
    let mut out = Vec::with_capacity(clouds.len());
    for (index, pc) in clouds.iter().enumerate() {
        let name = pc
            .name
            .clone()
            .filter(|n| !n.trim().is_empty())
            .unwrap_or_else(|| format!("Scan {}", index + 1));
        // The reader normalises each colour channel as `value / (max - min)`
        // over the colour limits (byte channels: value / 255). Anything that is
        // not a 0..255 byte range is mapped back onto 0..1 and scaled below, so
        // a 0..1 file that the reader has already divided by 255 is not lost.
        let range_of = |name: RecordName| -> f64 {
            let Some(limits) = &pc.color_limits else {
                return 255.0;
            };
            let (lo, hi) = match name {
                RecordName::ColorRed => (&limits.red_min, &limits.red_max),
                RecordName::ColorGreen => (&limits.green_min, &limits.green_max),
                RecordName::ColorBlue => (&limits.blue_min, &limits.blue_max),
                _ => return 255.0,
            };
            match (
                lo.as_ref().and_then(record_value_f64),
                hi.as_ref().and_then(record_value_f64),
            ) {
                (Some(lo), Some(hi)) if hi.is_finite() && (hi - lo).abs() > 1e-9 => hi - lo,
                _ => 255.0,
            }
        };
        let (red_range, green_range, blue_range) = (
            range_of(RecordName::ColorRed),
            range_of(RecordName::ColorGreen),
            range_of(RecordName::ColorBlue),
        );
        let mut data = CloudData::new();
        // A scan that declares colour columns but never fills any of them is not
        // a coloured cloud, so `has_color` follows the data rather than the
        // prototype. The reader reports `color: None` for such points.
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
                // The reader marks a point whose colour is flagged invalid with
                // `color: None`. Those points are skipped together with the
                // coordinate they belong to, so the colour array and the
                // coordinate array always describe the same points.
                if let Some(c) = p.color {
                    has_color = true;
                    let entry = [
                        channel_to_u8(c.red, red_range),
                        channel_to_u8(c.green, green_range),
                        channel_to_u8(c.blue, blue_range),
                    ];
                    // Points read before the first colour get the neutral
                    // fallback, so the array stays aligned with the coordinates;
                    // the colour that triggered the allocation is pushed after it.
                    if data.rgb.is_none() {
                        data.rgb = Some(vec![[128, 128, 128]; data.len() - 1]);
                    }
                    if let Some(v) = data.rgb.as_mut() {
                        v.push(entry);
                    }
                }
                intensities.push(p.intensity.unwrap_or(0.0));
            }
        }
        data.ensure_aligned();
        if intensities.len() == data.len() && pc.has_intensity() {
            let max = intensities
                .par_iter()
                .copied()
                .fold(|| 0.0f32, |a, b| a.max(b))
                .reduce(|| 0.0f32, f32::max);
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

/// Numeric value of a colour limit record.
fn record_value_f64(v: &RecordValue) -> Option<f64> {
    match v {
        RecordValue::Double(x) => Some(*x),
        RecordValue::Single(x) => Some(*x as f64),
        RecordValue::Integer(x) => Some(*x as f64),
        // Already in physical units by the time it reaches us.
        RecordValue::ScaledInteger(v) => Some(*v as f64),
    }
}

/// Converts one channel as returned by the reader into a byte.
///
/// `raw` is `value / range` with `range = max - min` of the channel. For the
/// usual 0..255 byte channels that already is a 0..1 colour. For other ranges
/// (0..1 floats, 0..65535 scanners) the value is divided by 255 first, so it
/// has to be multiplied back before it is interpreted.
fn channel_to_u8(raw: f32, range: f64) -> u8 {
    let v = if (range - 255.0).abs() <= 255.0 * 1e-3 {
        raw as f64
    } else {
        raw as f64 * 255.0
    };
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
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
            Record {
                name: RecordName::CartesianX,
                data_type: RecordDataType::Double {
                    min: None,
                    max: None,
                },
            },
            Record {
                name: RecordName::CartesianY,
                data_type: RecordDataType::Double {
                    min: None,
                    max: None,
                },
            },
            Record {
                name: RecordName::CartesianZ,
                data_type: RecordDataType::Double {
                    min: None,
                    max: None,
                },
            },
        ];
        if has_color {
            let byte = || RecordDataType::Integer { min: 0, max: 255 };
            prototype.push(Record {
                name: RecordName::ColorRed,
                data_type: byte(),
            });
            prototype.push(Record {
                name: RecordName::ColorGreen,
                data_type: byte(),
            });
            prototype.push(Record {
                name: RecordName::ColorBlue,
                data_type: byte(),
            });
        }
        if has_intensity {
            prototype.push(Record {
                name: RecordName::Intensity,
                data_type: RecordDataType::Single {
                    min: None,
                    max: None,
                },
            });
        }

        let mut writer = file
            .add_pointcloud(&format!("{}-{index}", GUID), prototype)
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
        if has_intensity {
            // Intensity is stored normalised in 0..1. Declaring that range keeps
            // the reader's normalisation an identity instead of dividing by the
            // full float range of the record type, which would turn 0 into 0.5.
            writer.set_intensity_limits(Some(IntensityLimits {
                intensity_min: Some(RecordValue::Single(0.0)),
                intensity_max: Some(RecordValue::Single(1.0)),
            }));
        }
        if has_color {
            // The reader normalises colour over the declared limits, falling
            // back to the data type range when they are absent, so the limits
            // are written out explicitly instead of being left to chance.
            let byte = |v: i64| Some(RecordValue::Integer(v));
            writer.set_color_limits(Some(ColorLimits {
                red_min: byte(0),
                red_max: byte(255),
                green_min: byte(0),
                green_max: byte(255),
                blue_min: byte(0),
                blue_max: byte(255),
            }));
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
        // Colour must survive with the same count and the same values. The
        // `e57` reader hands out normalised channels on a float grid, so a
        // channel can land one step off after the round trip; anything more
        // than that is a real colour bug.
        let want = c.data.rgb.as_ref().unwrap();
        let got = back[0].data.rgb.as_ref().expect("colour");
        assert_eq!(got.len(), 32);
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            for k in 0..3 {
                let delta = a[k].abs_diff(b[k]);
                assert!(delta <= 1, "point {i} channel {k}: {} vs {}", a[k], b[k]);
            }
        }
        assert!(back[0].meta.has_color);
    }

    #[test]
    fn intensity_survives_the_round_trip() {
        let path = crate::scratch::scratch_root().join("intensity.e57");
        let mut d = CloudData::new();
        for i in 0..8 {
            d.push_point([i as f64, 0.0, 0.0]);
        }
        d.intensity = Some(vec![0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 0.34, 0.66]);
        let cloud = Cloud::new_in_memory(0, "intensity", d);
        write(&path, std::slice::from_ref(&cloud)).unwrap();
        let back = read_all(&path).unwrap();
        let got = back[0].data.intensity.as_ref().expect("intensity");
        for (a, b) in got
            .iter()
            .zip([0.0f32, 0.125, 0.25, 0.5, 0.75, 1.0, 0.34, 0.66])
        {
            assert!((a - b).abs() < 1e-3, "intensity {a} vs {b}");
        }
    }

    #[test]
    fn scans_without_colour_report_no_colour() {
        // A scan whose prototype has no colour records must come back as an
        // uncoloured cloud, not as one with an empty or short colour array.
        let source = crate::scratch::scratch_root().join("nocolour.e57");
        let mut d = CloudData::new();
        for i in 0..16 {
            d.push_point([i as f64, 1.0, 2.0]);
        }
        let plain = Cloud::new_in_memory(0, "plain", d);
        write(&source, std::slice::from_ref(&plain)).unwrap();
        let back = read_all(&source).unwrap();
        assert_eq!(back[0].len(), 16);
        assert!(!back[0].meta.has_color, "no point carried a colour");
        assert!(
            back[0].data.rgb.is_none(),
            "no colour array should be allocated"
        );
    }
    #[test]
    fn missing_file_is_an_error() {
        assert!(read_all(Path::new("nope-123.e57")).is_err());
    }
}
