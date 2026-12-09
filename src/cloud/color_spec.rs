//! Attribute and colour-model definitions shared by the renderer and the UI.
//!
//! The UI *selects* a [`RenderColorSpec`]; a background job *evaluates* it into
//! per-point colour variants that the GPU renderer consumes directly.

use serde::{Deserialize, Serialize};

use super::colormap::ColorMap;

/// A computed scalar field stored on the CPU next to the source cloud.
#[derive(Clone, Debug)]
pub struct ScalarField {
    pub name: String,
    pub values: Vec<f32>,
    pub min: f32,
    pub max: f32,
}

impl ScalarField {
    pub fn from_values(name: impl Into<String>, mut values: Vec<f32>) -> Self {
        values.retain(|v| v.is_finite());
        let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
        for v in &values {
            min = min.min(*v);
            max = max.max(*v);
        }
        if !min.is_finite() || !max.is_finite() {
            min = 0.0;
            max = 1.0;
        }
        if max <= min {
            max = min + 1e-6;
        }
        Self {
            name: name.into(),
            values,
            min,
            max,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.values.capacity() * 4 + self.name.len()
    }
}

/// Scalar attributes that can drive a colour ramp.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScalarAttribute {
    Elevation,
    Intensity,
    ReturnNumber,
    NormalX,
    NormalY,
    NormalZ,
    /// A computed field referenced by index into the cloud [`super::Cloud::scalar_fields`].
    Field(usize),
}

impl ScalarAttribute {
    pub fn label(&self) -> String {
        match self {
            ScalarAttribute::Elevation => "Elevation (Z)".to_string(),
            ScalarAttribute::Intensity => "Intensity".to_string(),
            ScalarAttribute::ReturnNumber => "Return Number".to_string(),
            ScalarAttribute::NormalX => "Normal X".to_string(),
            ScalarAttribute::NormalY => "Normal Y".to_string(),
            ScalarAttribute::NormalZ => "Normal Z".to_string(),
            ScalarAttribute::Field(i) => format!("Scalar Field #{i}"),
        }
    }
}

/// How a cloud is coloured.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
pub enum RenderColorSpec {
    /// The cloud's own RGB attribute (or a flat grey fallback).
    #[default]
    Rgb,
    /// A single flat colour.
    Uniform([u8; 3]),
    Scalar {
        attribute: ScalarAttribute,
        map: ColorMap,
        min: f32,
        max: f32,
        /// Dim everything outside the ramp range instead of clamping.
        clamp: bool,
    },
    /// ASPRS class palette, optionally with a per-class visibility table.
    Classification {
        /// `true` when every point of an invisible class is drawn transparently
        /// (filtered) while still being available for picking and processing.
        hide_invisible: bool,
    },
}

/// What the GPU receives per point, variant-packed into 8 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ColorVariant {
    Rgb = 0,
    Rgb8 = 1,
    Ramp = 2,
    Class = 3,
    Flat = 4,
}
