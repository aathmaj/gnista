//! Colouring: the trashable scalar values the GPU can ramp from.
//!
//! Only a few kilobytes of values are needed per cloud (the GPU shader
//! interpolates between them), which lets very large out-of-core clouds be
//! coloured without touching every point on the CPU.

use std::collections::HashMap;

use rayon::prelude::*;

use super::{
    ColorMap,
    classification::ClassTable,
    cloud::Cloud,
    color_spec::{ColorVariant, RenderColorSpec, ScalarAttribute},
};

/// 16-bit scalar histogram used for the ramp editor and the properties panel.
#[derive(Clone, Debug, Default)]
pub struct ScalarStats {
    /// 1024-bin histogram over `[min, max]`.
    pub bins: Vec<u32>,
    pub min: f32,
    pub max: f32,
    pub count: usize,
    /// Percentile values at 2%, 50% and 98% for smart range defaults.
    pub p2: f32,
    pub p50: f32,
    pub p98: f32,
}

pub const HIST_BINS: usize = 1024;

/// Builds a histogram over a slice of floats, returning stats.
pub fn histogram(values: &[f32]) -> ScalarStats {
    let finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return ScalarStats {
            bins: vec![0; HIST_BINS],
            min: 0.0,
            max: 1.0,
            count: 0,
            p2: 0.0,
            p50: 0.0,
            p98: 1.0,
        };
    }
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for v in &finite {
        min = min.min(*v);
        max = max.max(*v);
    }
    if max <= min {
        max = min + 1e-6;
    }
    let scale = (HIST_BINS - 1) as f32 / (max - min);
    let mut bins = vec![0u32; HIST_BINS];
    for v in &finite {
        let b = (((*v - min) * scale) as usize).min(HIST_BINS - 1);
        bins[b] += 1;
    }
    let mut sorted = finite.clone();
    sorted.sort_unstable_by(f32::total_cmp);
    let pick = |q: f32| sorted[((sorted.len() - 1) as f32 * q) as usize];
    ScalarStats {
        bins,
        min,
        max,
        count: finite.len(),
        p2: pick(0.02),
        p50: pick(0.5),
        p98: pick(0.98),
    }
}

/// Statistics of an attribute (histogram, min/max and percentiles) for the
/// inspector and the ramp editor. Returns an empty histogram when the cloud
/// does not carry the attribute.
pub fn stats_for(cloud: &Cloud, attr: &ScalarAttribute) -> ScalarStats {
    match scalar_values(cloud, attr) {
        Some((values, _, _)) => histogram(&values),
        None => ScalarStats {
            bins: vec![0; HIST_BINS],
            min: 0.0,
            max: 1.0,
            count: 0,
            p2: 0.0,
            p50: 0.5,
            p98: 1.0,
        },
    }
}

/// The attributes a cloud can be coloured by, in menu order.
pub fn available_attributes(cloud: &Cloud) -> Vec<ScalarAttribute> {
    let data = &cloud.data;
    let mut out = vec![ScalarAttribute::Elevation];
    if data.intensity.is_some() {
        out.push(ScalarAttribute::Intensity);
    }
    if data.return_number.is_some() {
        out.push(ScalarAttribute::ReturnNumber);
    }
    if data.normals.is_some() {
        out.push(ScalarAttribute::NormalX);
        out.push(ScalarAttribute::NormalY);
        out.push(ScalarAttribute::NormalZ);
    }
    for (i, f) in cloud.scalar_fields.iter().enumerate() {
        let _ = f;
        out.push(ScalarAttribute::Field(i));
    }
    out
}
/// The compact per-cloud colour state uploaded to the GPU.
#[derive(Clone, Debug, Default)]
pub struct ColoringData {
    /// Packed 32xx colours (`r | g << 8 | b << 16`).
    pub colors: Vec<u32>,
    /// Ramp parameter per point (`0..1`).
    pub ramp: Vec<f32>,
    /// `-1.0` = invalid (kept fully dimmed), otherwise variant tag.
    pub variant: Vec<f32>,
    pub variant_enum: u32,
    /// 256-entry ramp LUT (8-bit).
    pub lut: Vec<[u8; 3]>,
    /// 256-entry ASPRS class LUT (8-bit); zero alpha flags hidden classes.
    pub class_lut: Vec<[u8; 4]>,
    pub hide_invisible_classes: bool,
    pub class_visibility: Vec<u8>,
}

impl ColoringData {
    /// Number of points described by this colouring (the point count, not the
    /// length of any single buffer: scalar modes only ship the ramp).
    pub fn len(&self) -> usize {
        self.ramp
            .len()
            .max(self.colors.len())
            .max(self.variant.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn pack(c: [u8; 3]) -> u32 {
    c[0] as u32 | (c[1] as u32) << 8 | (c[2] as u32) << 16
}

/// GPU buffer size in bytes for a cloud with `n` points and the given colour
/// state, used for the VRAM budget accounting.
pub fn coloring_bytes(n: usize, has_ramp: bool) -> usize {
    n * (4 + if has_ramp { 4 } else { 0 })
}

/// Samples a colour map into a fixed-size LUT of 256 sRGB entries.
pub fn build_lut(map: ColorMap) -> Vec<[u8; 3]> {
    (0..256).map(|i| map.sample(i as f32 / 255.0)).collect()
}

/// Builds the class LUT from a table.
pub fn build_class_lut(table: &ClassTable) -> Vec<[u8; 4]> {
    let mut lut = vec![[0u8; 4]; 256];
    for code in 0..=255u8 {
        let c = table.color(code);
        let visible = table.is_visible(code);
        lut[code as usize] = [c[0], c[1], c[2], if visible { 255 } else { 0 }];
    }
    lut
}

fn visibility_bytes(table: &ClassTable) -> Vec<u8> {
    (0..=255u8)
        .map(|code| table.is_visible(code) as u8)
        .collect()
}

/// Extracts the raw scalar values for an attribute. Field indices pointing
/// past the available fields are skipped.
pub fn scalar_values(cloud: &Cloud, attr: &ScalarAttribute) -> Option<(Vec<f32>, f32, f32)> {
    let data = &cloud.data;
    match attr {
        ScalarAttribute::Elevation => {
            let z: Vec<f32> = data.z.par_iter().map(|v| *v as f32).collect();
            Some(auto_range(z))
        }
        ScalarAttribute::Intensity => data.intensity.as_ref().map(|c| auto_range(c.clone())),
        ScalarAttribute::ReturnNumber => data
            .return_number
            .as_ref()
            .map(|c| auto_range(c.par_iter().map(|v| *v as f32).collect::<Vec<_>>())),
        ScalarAttribute::NormalX | ScalarAttribute::NormalY | ScalarAttribute::NormalZ => {
            let axis = match attr {
                ScalarAttribute::NormalX => 0,
                ScalarAttribute::NormalY => 1,
                _ => 2,
            };
            data.normals
                .as_ref()
                .map(|n| auto_range(n.par_iter().map(|v| v[axis]).collect::<Vec<_>>()))
        }
        ScalarAttribute::Field(i) => cloud
            .scalar_fields
            .get(*i)
            .map(|f| (f.values.clone(), f.min, f.max)),
    }
}

fn auto_range(mut v: Vec<f32>) -> (Vec<f32>, f32, f32) {
    let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
    for x in &v {
        if x.is_finite() {
            min = min.min(*x);
            max = max.max(*x);
        }
    }
    if !min.is_finite() {
        min = 0.0;
        max = 1.0;
    }
    if max <= min {
        max = min + 1e-6;
    }
    v.retain(|x| x.is_finite());
    (v, min, max)
}

/// Evaluates a colour spec over a whole cloud.
///
/// This is O(n / cores); callers run it on a background worker.
pub fn evaluate(cloud: &Cloud, spec: &RenderColorSpec) -> ColoringData {
    let data = &cloud.data;
    let n = data.len();
    let mut out = ColoringData {
        colors: Vec::new(),
        ramp: Vec::new(),
        variant: Vec::new(),
        variant_enum: 0,
        lut: Vec::new(),
        class_lut: built_lut(&cloud.class_table),
        hide_invisible_classes: false,
        class_visibility: Vec::new(),
    };
    match spec {
        RenderColorSpec::Rgb => {
            out.variant_enum = ColorVariant::Rgb as u32;
            match &data.rgb {
                Some(rgb) => {
                    let mut cols = Vec::with_capacity(n);
                    cols.extend(rgb.iter().map(|c| pack(*c) | (255 << 24)));
                    // Keep the alpha channel reserved for sRGB packing.
                    out.colors = rgb.par_iter().map(|c| pack(*c)).collect();
                    let _ = cols;
                }
                None => out.colors = vec![pack(cloud.meta.fallback_rgb); n],
            }
            out.variant = vec![1.0; n];
        }
        RenderColorSpec::Uniform(c) => {
            out.variant_enum = ColorVariant::Flat as u32;
            out.colors = vec![pack(*c); n];
            out.variant = vec![1.0; n];
        }
        RenderColorSpec::Classification { hide_invisible } => {
            out.variant_enum = ColorVariant::Class as u32;
            out.hide_invisible_classes = *hide_invisible;
            out.class_visibility = visibility_bytes(&cloud.class_table);
            out.colors = Vec::new();
            let classes = data.classification.as_deref();
            out.variant = match classes {
                Some(c) => c.par_iter().map(|code| *code as f32).collect(),
                None => vec![-1.0; n],
            };
        }
        RenderColorSpec::Scalar {
            attribute,
            map,
            min,
            max,
            clamp,
        } => {
            out.variant_enum = ColorVariant::Ramp as u32;
            out.lut = build_lut(*map);
            let (values, lo, hi) = scalar_values(cloud, attribute).unwrap_or((vec![], 0.0, 1.0));
            let (rmin, rmax) = if max > min { (*min, *max) } else { (lo, hi) };
            let span = (rmax - rmin).max(1e-12);
            let uses_class = matches!(attribute, ScalarAttribute::ReturnNumber);
            let _ = uses_class;
            let mut ramp = vec![-1.0f32; n];
            let variant = vec![1.0f32; n];
            if values.len() == n {
                for (i, v) in values.iter().enumerate() {
                    // Out-of-range values with `clamp` disabled stay outside
                    // `[0, 1]` so the shader can dim them instead of hiding them.
                    let raw = (*v as f64 - rmin as f64) / span as f64;
                    let t = if *clamp {
                        (raw as f32).clamp(0.0, 1.0)
                    } else {
                        raw as f32
                    };
                    ramp[i] = t;
                }
            }
            out.ramp = ramp;
            out.variant = variant;
        }
    }
    out
}

fn built_lut(table: &ClassTable) -> Vec<[u8; 4]> {
    build_class_lut(table)
}

/// Lightweight CPU-side lookup used by picking and inspection so the UI never
/// has to re-run the GPU-side colour evaluation.
pub fn cpu_color(
    cloud: &Cloud,
    spec: &RenderColorSpec,
    i: usize,
    lut_cache: &mut HashMap<String, Vec<[u8; 3]>>,
) -> [u8; 3] {
    match spec {
        RenderColorSpec::Rgb => cloud
            .data
            .rgb
            .as_ref()
            .map(|c| c[i])
            .unwrap_or(cloud.meta.fallback_rgb),
        RenderColorSpec::Uniform(c) => *c,
        RenderColorSpec::Classification { .. } => {
            let code = cloud
                .data
                .classification
                .as_ref()
                .map(|c| c[i])
                .unwrap_or(1);
            cloud.class_table.color(code)
        }
        RenderColorSpec::Scalar {
            attribute,
            map,
            min,
            max,
            clamp,
        } => {
            let (values, lo, hi) = scalar_values(cloud, attribute).unwrap_or((vec![], 0.0, 1.0));
            let (rmin, rmax) = if max > min { (*min, *max) } else { (lo, hi) };
            let _ = lut_cache;
            match values.get(i) {
                Some(v) => {
                    let raw = (*v - rmin) / (rmax - rmin).max(1e-12);
                    let t = if *clamp { raw.clamp(0.0, 1.0) } else { raw };
                    (*map).sample(t)
                }
                None => [255, 0, 255],
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::{CloudData, ScalarField};

    fn make_cloud() -> Cloud {
        let mut d = CloudData::new();
        for i in 0..100 {
            d.push_point([i as f64, 0.0, (i % 10) as f64]);
        }
        d.classification = Some((0..100).map(|i| (i % 5) as u8).collect());
        Cloud::new_in_memory(1, "test", d)
    }

    #[test]
    fn histogram_counts_and_percentiles() {
        let vals: Vec<f32> = (0..1000).map(|i| i as f32).collect();
        let s = histogram(&vals);
        assert_eq!(s.count, 1000);
        assert_eq!(s.bins.iter().sum::<u32>(), 1000);
        assert!((s.p50 - 499.0).abs() < 2.0);
        assert!(s.p2 < 50.0 && s.p98 > 950.0);
    }

    #[test]
    fn evaluate_elevation_ramp() {
        let c = make_cloud();
        let spec = RenderColorSpec::Scalar {
            attribute: ScalarAttribute::Elevation,
            map: ColorMap::Turbo,
            min: 0.0,
            max: 20.0,
            clamp: true,
        };
        let cd = evaluate(&c, &spec);
        assert_eq!(cd.ramp.len(), 100);
        assert_eq!(cd.lut.len(), 256);
        // Points sit at z = i % 10, so the ramp tracks height / 20.
        assert!((cd.ramp[0] - 0.0).abs() < 1e-2);
        assert!((cd.ramp[9] - 9.0 / 20.0).abs() < 1e-2);
        assert!((cd.ramp[25] - 5.0 / 20.0).abs() < 1e-2);
    }

    #[test]
    fn evaluate_classification_variants() {
        let c = make_cloud();
        let cd = evaluate(
            &c,
            &RenderColorSpec::Classification {
                hide_invisible: true,
            },
        );
        assert_eq!(cd.variant_enum, ColorVariant::Class as u32);
        assert_eq!(cd.variant[3], 3.0);
        assert_eq!(cd.class_lut.len(), 256);
    }

    #[test]
    fn missing_attribute_falls_back_to_invalid_variant() {
        let c = make_cloud();
        let spec = RenderColorSpec::Scalar {
            attribute: ScalarAttribute::Field(7),
            map: ColorMap::Viridis,
            min: 0.0,
            max: 1.0,
            clamp: true,
        };
        let cd = evaluate(&c, &spec);
        assert!(cd.ramp.iter().all(|v| *v < 0.0));
    }

    #[test]
    fn scalar_field_values_are_used() {
        let mut c = make_cloud();
        c.scalar_fields
            .push(ScalarField::from_values("test", vec![5.0; 100]));
        let spec = RenderColorSpec::Scalar {
            attribute: ScalarAttribute::Field(0),
            map: ColorMap::Jet,
            min: 0.0,
            max: 10.0,
            clamp: true,
        };
        let cd = evaluate(&c, &spec);
        assert!((cd.ramp[42] - 0.5).abs() < 1e-3);
    }
}
