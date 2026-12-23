//! 3D Gaussian Splatting (`.splat`) binary reader and writer.
//!
//! Each splat occupies 32 bytes in standard antimatter15 `.splat` layout:
//! - `pos: [f32; 3]` (12 bytes)
//! - `scale: [f32; 3]` (12 bytes)
//! - `rgba: [u8; 4]` (4 bytes)
//! - `rot: [u8; 4]` (4 bytes, quantized quaternion `((q * 128) + 128)`)

use std::io::{Read, Write};
use std::path::Path;

use crate::cloud::{Cloud, CloudData, ScalarField};
use crate::error::{Error, Result};

/// Scalar field name for per-splat opacity `[0, 1]`.
pub const FIELD_OPACITY: &str = "Splat_opacity";

/// Scalar field name for mean per-splat scale.
pub const FIELD_SCALE: &str = "Splat_scale";

/// In-memory 3D Gaussian Splat collection.
#[derive(Clone, Debug, Default)]
pub struct GaussianSplat {
    pub positions: Vec<[f32; 3]>,
    pub scales: Vec<[f32; 3]>,
    pub rgba: Vec<[u8; 4]>,
    pub rotations: Vec<[u8; 4]>,
}

impl GaussianSplat {
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Converts this Gaussian splat set into a Gnista [`Cloud`] for viewing,
    /// clipping, measurement, and filtering.
    pub fn to_cloud(&self, name: impl Into<String>) -> Cloud {
        let n = self.len();
        let mut data = CloudData::with_capacity(n);
        let mut rgb = Vec::with_capacity(n);
        let mut opacities = Vec::with_capacity(n);
        let mut mean_scales = Vec::with_capacity(n);

        for i in 0..n {
            let p = self.positions[i];
            data.push_point([p[0] as f64, p[1] as f64, p[2] as f64]);
            let c = self.rgba[i];
            rgb.push([c[0], c[1], c[2]]);
            opacities.push(c[3] as f32 / 255.0);
            let s = self.scales[i];
            mean_scales.push((s[0] + s[1] + s[2]) / 3.0);
        }
        data.rgb = Some(rgb);
        data.ensure_aligned();

        let mut cloud = Cloud::new_in_memory(0, name, data);
        cloud
            .scalar_fields
            .push(ScalarField::from_values(FIELD_OPACITY, opacities));
        cloud
            .scalar_fields
            .push(ScalarField::from_values(FIELD_SCALE, mean_scales));
        cloud.touch();
        cloud
    }
}

/// Reads a standard 32-byte-per-splat `.splat` file.
pub fn read_splat(path: &Path) -> Result<GaussianSplat> {
    let mut file = std::fs::File::open(path).map_err(|e| Error::io(path.to_path_buf(), e))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|e| Error::io(path.to_path_buf(), e))?;

    if bytes.is_empty() || !bytes.len().is_multiple_of(32) {
        return Err(Error::Parse {
            format: "SPLAT".to_string(),
            path: path.to_path_buf(),
            detail: format!("file size {} is not a non-zero multiple of 32", bytes.len()),
        });
    }

    let count = bytes.len() / 32;
    let mut out = GaussianSplat {
        positions: Vec::with_capacity(count),
        scales: Vec::with_capacity(count),
        rgba: Vec::with_capacity(count),
        rotations: Vec::with_capacity(count),
    };

    for chunk in bytes.as_chunks::<32>().0 {
        let px = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let py = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
        let pz = f32::from_le_bytes(chunk[8..12].try_into().unwrap());
        let sx = f32::from_le_bytes(chunk[12..16].try_into().unwrap());
        let sy = f32::from_le_bytes(chunk[16..20].try_into().unwrap());
        let sz = f32::from_le_bytes(chunk[20..24].try_into().unwrap());
        let rgba = [chunk[24], chunk[25], chunk[26], chunk[27]];
        let rot = [chunk[28], chunk[29], chunk[30], chunk[31]];

        out.positions.push([px, py, pz]);
        out.scales.push([sx, sy, sz]);
        out.rgba.push(rgba);
        out.rotations.push(rot);
    }

    Ok(out)
}

/// Writes a [`GaussianSplat`] in standard 32-byte binary `.splat` format.
pub fn write_splat(path: &Path, splat: &GaussianSplat) -> Result<()> {
    let file = std::fs::File::create(path).map_err(|e| Error::io(path.to_path_buf(), e))?;
    let mut out = std::io::BufWriter::new(file);
    for i in 0..splat.len() {
        let p = splat.positions[i];
        let s = splat.scales[i];
        let c = splat.rgba[i];
        let r = splat.rotations[i];
        out.write_all(&p[0].to_le_bytes())?;
        out.write_all(&p[1].to_le_bytes())?;
        out.write_all(&p[2].to_le_bytes())?;
        out.write_all(&s[0].to_le_bytes())?;
        out.write_all(&s[1].to_le_bytes())?;
        out.write_all(&s[2].to_le_bytes())?;
        out.write_all(&c)?;
        out.write_all(&r)?;
    }
    out.flush()?;
    Ok(())
}

/// Reads a `.splat` file as a [`Cloud`].
pub fn read_cloud(path: &Path, name: String) -> Result<Cloud> {
    let splat = read_splat(path)?;
    Ok(splat.to_cloud(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splat_binary_roundtrip() {
        let splat = GaussianSplat {
            positions: vec![[1.0, 2.0, 3.0], [-4.0, 5.5, 6.25]],
            scales: vec![[0.05, 0.05, 0.02], [0.1, 0.1, 0.1]],
            rgba: vec![[200, 120, 60, 255], [10, 20, 30, 180]],
            rotations: vec![[255, 128, 128, 128], [128, 255, 128, 128]],
        };
        let path = crate::scratch::scratch_root().join("test_roundtrip.splat");
        write_splat(&path, &splat).expect("write");
        let loaded = read_splat(&path).expect("read");
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded.positions, splat.positions);
        assert_eq!(loaded.rgba, splat.rgba);
        let _ = std::fs::remove_file(&path);
    }
}
