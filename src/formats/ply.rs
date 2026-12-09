//! PLY import and export (ASCII and both binary byte orders) via `ply-rs`.
//!
//! Properties are matched case-insensitively, so `x`/`X`, `red`/`r`, and
//! `scalar_*` conventions from common exporters are all understood. Normals are
//! imported when present, and files with extra elements (e.g. faces) are
//! imported as their `vertex` element only.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use ply_rs::parser::Parser;
use ply_rs::ply::{Encoding, Header, Ply, Property, PropertyDef, PropertyType, ScalarType};
use ply_rs::writer::Writer;

use crate::cloud::{Cloud, CloudData};
use crate::error::{Error, Result};

/// Carries a point's properties for import and export.
struct PointExport {
    props: Vec<(String, Property)>,
}

impl ply_rs::ply::PropertyAccess for PointExport {
    fn new() -> Self {
        Self { props: Vec::new() }
    }

    fn set_property(&mut self, name: String, property: Property) {
        self.props.push((name, property));
    }

    fn get_double(&self, name: &String) -> Option<f64> {
        self.props
            .iter()
            .find(|(k, _)| k == name)
            .and_then(|(_, p)| as_f64(p))
    }

    fn get_float(&self, name: &String) -> Option<f32> {
        self.get_double(name).map(|v| v as f32)
    }

    fn get_uchar(&self, name: &String) -> Option<u8> {
        self.get_double(name)
            .map(|v| v.clamp(0.0, 255.0).round() as u8)
    }
}

fn lower(s: &str) -> String {
    s.to_ascii_lowercase()
}

fn as_f64(p: &Property) -> Option<f64> {
    match p {
        Property::Double(v) => Some(*v),
        Property::Float(v) => Some(*v as f64),
        Property::Int(v) => Some(*v as f64),
        Property::UInt(v) => Some(*v as f64),
        Property::Short(v) => Some(*v as f64),
        Property::UShort(v) => Some(*v as f64),
        Property::Char(v) => Some(*v as f64),
        Property::UChar(v) => Some(*v as f64),
        _ => None,
    }
}

/// Gives the `(min, max)` range of a PLY property across a payload.
fn property_range(payload: &[PointExport], key: &str) -> Option<(f64, f64)> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for e in payload {
        if let Some((_, p)) = e.props.iter().find(|(k, _)| *k == key)
            && let Some(v) = as_f64(p)
            && v.is_finite()
        {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if lo <= hi { Some((lo, hi)) } else { None }
}

/// Declared type of a property in the file header, if the property exists.
fn declared_property_type(header: &Header, element: &str, name: &str) -> Option<PropertyType> {
    let def = header.elements.get(element)?;
    let def = def.properties.get(name)?;
    Some(def.data_type.clone())
}

/// Reads a PLY file into a fresh [`Cloud`].
pub fn read_cloud(path: &Path, name: String) -> Result<Cloud> {
    let data = read(path)?;
    let mut cloud = Cloud::new_in_memory(0, name, data);
    cloud.meta.has_color = cloud.data.rgb.is_some();
    cloud.meta.source_path = Some(path.to_path_buf());
    Ok(cloud)
}

/// Parses a PLY file into a [`CloudData`].
pub fn read(path: &Path) -> Result<CloudData> {
    let file = File::open(path).map_err(|e| Error::io(path.to_path_buf(), e))?;
    let parser = Parser::<PointExport>::new();
    let ply = parser
        .read_ply(&mut BufReader::new(file))
        .map_err(|e| Error::Ply(e.to_string()))?;

    let empty: Vec<PointExport> = Vec::new();
    let payload: &Vec<PointExport> = ply.payload.get("vertex").unwrap_or(&empty);
    if payload.is_empty() {
        return Err(Error::Ply(format!(
            "{} has no vertex element",
            path.display()
        )));
    }

    // Discover which properties exist once, instead of per point.
    let mut keys: Vec<String> = Vec::new();
    for e in payload.iter().take(64) {
        for (k, _) in &e.props {
            if !keys.contains(k) {
                keys.push(k.clone());
            }
        }
    }
    let find = |alts: &[&str]| -> Option<String> {
        alts.iter()
            .map(|a| lower(a))
            .find(|a| keys.iter().any(|k| lower(k) == *a))
            .and_then(|want| keys.iter().find(|k| lower(k) == want).cloned())
    };

    let kx = find(&["x", "px"]).ok_or_else(|| Error::Ply("missing x property".into()))?;
    let ky = find(&["y", "py"]).ok_or_else(|| Error::Ply("missing y property".into()))?;
    let kz = find(&["z", "pz"]).ok_or_else(|| Error::Ply("missing z property".into()))?;

    let red = find(&["red", "r", "diffuse_red"]);
    let green = find(&["green", "g", "diffuse_green"]);
    let blue = find(&["blue", "b", "diffuse_blue"]);
    let has_color = red.is_some() && green.is_some() && blue.is_some();
    let (kr, kg, kb) = (
        red.clone().unwrap_or_default(),
        green.clone().unwrap_or_default(),
        blue.clone().unwrap_or_default(),
    );
    // Colours may be stored as 0..255 integers or 0..1 floats. A property
    // declared as a float is only ever a normalised colour; an integer is only
    // rescaled when the whole file stays inside 0..1 (a float-valued writer
    // that stored them in an integer type).
    let color_float = has_color
        && match declared_property_type(&ply.header, "vertex", &kr) {
            Some(PropertyType::Scalar(ScalarType::Float | ScalarType::Double)) => true,
            Some(PropertyType::Scalar(
                ScalarType::Int | ScalarType::UInt | ScalarType::Short | ScalarType::UShort,
            )) => property_range(payload.as_slice(), &kr)
                .is_some_and(|(_, hi)| (0.0..=1.0).contains(&hi)),
            _ => false,
        };

    let k_intensity = find(&["intensity", "scalar_intensity"]);
    let k_class = find(&["classification", "class", "scalar_classification"]);
    let knx = find(&["nx", "normal_x"]);
    let kny = find(&["ny", "normal_y"]);
    let knz = find(&["nz", "normal_z"]);
    let has_normals = knx.is_some() && kny.is_some() && knz.is_some();

    let mut data = CloudData::with_capacity(payload.len());
    let mut intensities: Vec<f32> = Vec::with_capacity(payload.len());
    let mut classes: Vec<u8> = Vec::with_capacity(payload.len());
    let mut colors: Vec<[u8; 3]> = Vec::with_capacity(payload.len());
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(payload.len());
    for e in payload.iter() {
        let get = |key: &str| -> Option<f64> {
            e.props
                .iter()
                .find(|(k, _)| k == key)
                .and_then(|(_, p)| as_f64(p))
        };
        let xyz = (get(&kx), get(&ky), get(&kz));
        let (Some(x), Some(y), Some(z)) = xyz else {
            continue;
        };
        data.push_point([x, y, z]);
        if has_color {
            let to_u8 = |v: Option<f64>| -> u8 {
                let v = v.unwrap_or(128.0);
                let v = if color_float { v * 255.0 } else { v };
                v.clamp(0.0, 255.0).round() as u8
            };
            colors.push([to_u8(get(&kr)), to_u8(get(&kg)), to_u8(get(&kb))]);
        }
        if let Some(k) = &k_intensity {
            intensities.push(get(k).unwrap_or(0.0) as f32);
        }
        if let Some(k) = &k_class {
            classes.push(get(k).unwrap_or(0.0).clamp(0.0, 255.0) as u8);
        }
        if has_normals {
            normals.push([
                get(knx.as_deref().unwrap_or("nx")).unwrap_or(0.0) as f32,
                get(kny.as_deref().unwrap_or("ny")).unwrap_or(0.0) as f32,
                get(knz.as_deref().unwrap_or("nz")).unwrap_or(0.0) as f32,
            ]);
        }
    }

    if has_color && colors.len() == data.len() {
        data.rgb = Some(colors);
    }
    if intensities.len() == data.len() {
        let max = intensities.iter().copied().fold(0.0f32, f32::max);
        if max > 1.0 {
            intensities.iter_mut().for_each(|v| *v /= max);
        }
        data.intensity = Some(intensities);
    }
    if classes.len() == data.len() {
        data.classification = Some(classes);
    }
    if has_normals && normals.len() == data.len() {
        data.normals = Some(normals);
        data.normals_valid = Some(vec![1u8; data.len()]);
    }
    data.ensure_aligned();
    Ok(data)
}

/// Writes a cloud to a PLY file.
pub fn write(path: &Path, data: &CloudData, binary: bool) -> Result<()> {
    let mut ply = Ply::<PointExport>::new();
    ply.header.encoding = if binary {
        Encoding::BinaryLittleEndian
    } else {
        Encoding::Ascii
    };
    ply.header
        .comments
        .push("Generated by PointForge".to_string());

    let mut def = ply_rs::ply::ElementDef::new("vertex".to_string());
    let mut names: Vec<String> = Vec::new();
    let mut types: Vec<PropertyType> = Vec::new();
    let dbl = || PropertyType::Scalar(ScalarType::Double);
    let flt = || PropertyType::Scalar(ScalarType::Float);
    let uch = || PropertyType::Scalar(ScalarType::UChar);
    names.push("x".into());
    types.push(dbl());
    names.push("y".into());
    types.push(dbl());
    names.push("z".into());
    types.push(dbl());
    if data.rgb.is_some() {
        names.push("red".into());
        types.push(uch());
        names.push("green".into());
        types.push(uch());
        names.push("blue".into());
        types.push(uch());
    }
    if data.intensity.is_some() {
        names.push("intensity".into());
        types.push(flt());
    }
    if data.classification.is_some() {
        names.push("classification".into());
        types.push(uch());
    }
    if data.normals.is_some() {
        names.push("nx".into());
        types.push(flt());
        names.push("ny".into());
        types.push(flt());
        names.push("nz".into());
        types.push(flt());
    }
    for (n, t) in names.iter().zip(types.iter()) {
        def.properties
            .insert(n.clone(), PropertyDef::new(n.clone(), t.clone()));
    }
    ply.header.elements.insert("vertex".to_string(), def);

    let n = data.len();
    let mut verts: Vec<PointExport> = Vec::with_capacity(n);
    for i in 0..n {
        let mut props: Vec<(String, Property)> = Vec::with_capacity(names.len());
        props.push(("x".into(), Property::Double(data.x[i])));
        props.push(("y".into(), Property::Double(data.y[i])));
        props.push(("z".into(), Property::Double(data.z[i])));
        if let Some(c) = &data.rgb {
            props.push(("red".into(), Property::UChar(c[i][0])));
            props.push(("green".into(), Property::UChar(c[i][1])));
            props.push(("blue".into(), Property::UChar(c[i][2])));
        }
        if let Some(c) = &data.intensity {
            props.push(("intensity".into(), Property::Float(c[i])));
        }
        if let Some(c) = &data.classification {
            props.push(("classification".into(), Property::UChar(c[i])));
        }
        if let Some(c) = &data.normals {
            props.push(("nx".into(), Property::Float(c[i][0])));
            props.push(("ny".into(), Property::Float(c[i][1])));
            props.push(("nz".into(), Property::Float(c[i][2])));
        }
        verts.push(PointExport { props });
    }
    ply.payload.insert("vertex".to_string(), verts);

    let file = File::create(path).map_err(|e| Error::io(path.to_path_buf(), e))?;
    let writer = Writer::new();
    writer
        .write_ply(&mut std::io::BufWriter::new(file), &mut ply)
        .map_err(|e| Error::Ply(e.to_string()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> CloudData {
        let mut d = CloudData::with_capacity(64);
        for i in 0..64 {
            d.push_point([i as f64 * 0.5 - 16.0, (i % 5) as f64, 1.25 * i as f64]);
        }
        d.rgb = Some((0..64).map(|i| [i as u8 * 4, 3, 7]).collect());
        d
    }

    #[test]
    fn float_colours_are_detected_from_the_header_type() {
        // Vertex-declared floats that all happen to sit in 0.5..0.75 would be
        // mistaken for 0..255 bytes by a range guess; the declared type wins.
        let source = "ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
property float red
property float green
property float blue
end_header
0 0 0 0.5 0.25 0.75
1 0 0 1.0 0.0 0.5
2 0 0 0.0 1.0 0.25
";
        let path = crate::scratch::scratch_root().join("float_colour.ply");
        std::fs::write(&path, source).unwrap();
        let data = read(&path).unwrap();
        let rgb = data.rgb.expect("float colours are kept");
        assert_eq!(rgb[0], [128, 64, 191]);
        assert_eq!(rgb[1], [255, 0, 128]);
    }

    #[test]
    fn integer_colours_are_not_rescaled() {
        let path = crate::scratch::scratch_root().join("uc_colour.ply");
        let mut d = CloudData::with_capacity(4);
        for i in 0..4 {
            d.push_point([i as f64, 0.0, 0.0]);
        }
        d.rgb = Some(vec![[0, 1, 2], [10, 20, 30], [255, 254, 253], [7, 7, 7]]);
        write(&path, &d, false).unwrap();
        let back = read(&path).unwrap();
        assert_eq!(back.rgb.unwrap()[2], [255, 254, 253]);
    }

    #[test]
    fn ascii_roundtrip() {
        let path = crate::scratch::scratch_root().join("a.ply");
        let d = sample();
        write(&path, &d, false).unwrap();
        let back = read(&path).unwrap();
        assert_eq!(back.len(), 64);
        assert!((back.x[5] - d.x[5]).abs() < 1e-9);
        assert_eq!(back.rgb.as_ref().unwrap()[5], d.rgb.as_ref().unwrap()[5]);
    }

    #[test]
    fn binary_roundtrip() {
        let path = crate::scratch::scratch_root().join("b.ply");
        let d = sample();
        write(&path, &d, true).unwrap();
        let back = read(&path).unwrap();
        assert_eq!(back.len(), 64);
        assert!((back.z[9] - d.z[9]).abs() < 1e-9);
    }

    #[test]
    fn garbage_ply_is_an_error() {
        let path = crate::scratch::scratch_root().join("bad.ply");
        std::fs::write(&path, b"not a ply at all").unwrap();
        assert!(read(&path).is_err());
    }
}
