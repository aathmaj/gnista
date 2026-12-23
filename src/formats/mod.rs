//! Importers and exporters. Each format module exposes both a synchronous
//! (worker-thread) entry point and shared metadata helpers.

pub mod ascii;
pub mod csv_export;
pub mod e57;
pub mod las;
pub mod ply;
pub mod splat;
pub mod splat_ply;

#[cfg(feature = "copc")]
pub mod copc;

use std::path::Path;

/// Every format Gnista can read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointFormat {
    Las,
    Laz,
    Copc,
    E57,
    Ply,
    Splat,
    Csv,
    Xyz,
    Txt,
}

impl PointFormat {
    /// Infers a format from the file extension, if recognized.
    pub fn from_path(path: &Path) -> Option<Self> {
        Self::from_extension(path.extension().and_then(|e| e.to_str()).unwrap_or(""))
    }

    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext.to_ascii_lowercase().as_str() {
            "las" => Some(PointFormat::Las),
            "laz" => Some(PointFormat::Laz),
            "copc" | "copc.laz" => Some(PointFormat::Copc),
            "e57" => Some(PointFormat::E57),
            "ply" => Some(PointFormat::Ply),
            "splat" => Some(PointFormat::Splat),
            "csv" => Some(PointFormat::Csv),
            "xyz" => Some(PointFormat::Xyz),
            "txt" => Some(PointFormat::Txt),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            PointFormat::Las => "LAS",
            PointFormat::Laz => "LAZ",
            PointFormat::Copc => "COPC",
            PointFormat::E57 => "E57",
            PointFormat::Ply => "PLY",
            PointFormat::Splat => "SPLAT",
            PointFormat::Csv => "CSV",
            PointFormat::Xyz => "XYZ",
            PointFormat::Txt => "Text",
        }
    }

    pub fn is_ascii(self) -> bool {
        matches!(self, PointFormat::Csv | PointFormat::Xyz | PointFormat::Txt)
    }
}

/// Column mapping for ASCII imports, chosen in the import dialog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsciiColumn {
    X,
    Y,
    Z,
    R,
    G,
    B,
    Intensity,
    Scalar,
    Classification,
    Ignore,
}

/// Everything an importer needs besides the path.
#[derive(Clone, Debug)]
pub struct ImportOptions {
    pub ascii: crate::formats::ascii::AsciiOptions,
    /// Target points per leaf chunk for the octree.
    pub voxel_points: usize,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            ascii: Default::default(),
            voxel_points: crate::octree::DEFAULT_VOXEL_POINTS,
        }
    }
}
