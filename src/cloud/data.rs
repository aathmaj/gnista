//! Struct-of-arrays point storage.
//!
//! A [`CloudData`] holds only the attributes that actually exist in the source
//! file. Optional columns are `None` when the format does not provide them,
//! which keeps COPC and ASCII clouds lean while LAS/E57 clouds carry the full
//! attribute set.

use super::bounds::Aabb;
use rayon::prelude::*;

/// Primary RGB colour (8 bits per channel).
pub type Rgb = [u8; 3];

/// Struct-of-arrays storage for one point cloud (or cloud segment).
#[derive(Clone, Debug, Default)]
pub struct CloudData {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub rgb: Option<Vec<Rgb>>,
    /// Normalised intensity in `[0, 1]`.
    pub intensity: Option<Vec<f32>>,
    pub classification: Option<Vec<u8>>,
    pub return_number: Option<Vec<u8>>,
    pub number_of_returns: Option<Vec<u8>>,
    pub gps_time: Option<Vec<f64>>,
    /// Unit normals; meaningful only where `normals_valid` is non-zero.
    pub normals: Option<Vec<[f32; 3]>>,
    pub normals_valid: Option<Vec<u8>>,
}

impl CloudData {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(n: usize) -> Self {
        Self {
            x: Vec::with_capacity(n),
            y: Vec::with_capacity(n),
            z: Vec::with_capacity(n),
            ..Default::default()
        }
    }

    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    pub fn point(&self, i: usize) -> [f64; 3] {
        [self.x[i], self.y[i], self.z[i]]
    }

    pub fn push_point(&mut self, p: [f64; 3]) {
        self.x.push(p[0]);
        self.y.push(p[1]);
        self.z.push(p[2]);
    }

    pub fn push_rgb(&mut self, c: Rgb) {
        self.rgb.get_or_insert_with(Vec::new).push(c);
    }

    /// Resizes every optional column to the number of coordinate rows, filling
    /// new entries with defaults. Keeps all columns in lock-step.
    pub fn ensure_aligned(&mut self) {
        let n = self.x.len();
        macro_rules! align {
            ($col:expr, $default:expr) => {
                if let Some(col) = $col.as_mut() {
                    col.resize(n, $default);
                    col.truncate(n);
                }
            };
        }
        align!(self.rgb, [200, 200, 200]);
        align!(self.intensity, 0.0);
        align!(self.classification, 1);
        align!(self.return_number, 1);
        align!(self.number_of_returns, 1);
        align!(self.gps_time, 0.0);
        align!(self.normals, [0.0, 0.0, 1.0]);
        align!(self.normals_valid, 0);
    }

    /// Computes the tight bounding box, ignoring non-finite coordinates.
    pub fn bounds(&self) -> Aabb {
        let mut b = Aabb::empty();
        for i in 0..self.len() {
            let p = [self.x[i], self.y[i], self.z[i]];
            if p.iter().all(|v| v.is_finite()) {
                b.extend(&p);
            }
        }
        if b.is_empty() {
            Aabb::from_min_max([0.0; 3], [0.0; 3])
        } else {
            b
        }
    }

    /// First/last coordinate on each axis, ignoring non-finite rows.
    pub fn size(&self) -> [f64; 3] {
        let b = self.bounds();
        let s = b.size();
        [s[0].max(1e-9), s[1].max(1e-9), s[2].max(1e-9)]
    }

    /// Keeps only the rows listed in `keep` (sorted in place if necessary).
    pub fn select(&self, mut keep: Vec<u32>) -> CloudData {
        if keep.len() == self.len() && keep.iter().enumerate().all(|(i, &k)| k as usize == i) {
            return self.clone();
        }
        if !keep.windows(2).all(|w| w[0] < w[1]) {
            keep.sort_unstable();
            keep.dedup();
        }
        self.gather(&keep)
    }

    /// Gathers rows by index. Indices must be in bounds.
    pub fn gather(&self, idx: &[u32]) -> CloudData {
        fn pick<T: Copy + Default + Send + Sync>(
            col: &Option<Vec<T>>,
            idx: &[u32],
        ) -> Option<Vec<T>> {
            col.as_ref().map(|c| {
                idx.par_iter()
                    .map(|&i| c.get(i as usize).copied().unwrap_or_default())
                    .collect()
            })
        }
        let mut out = CloudData::with_capacity(idx.len());
        out.x = idx.par_iter().map(|&i| self.x[i as usize]).collect();
        out.y = idx.par_iter().map(|&i| self.y[i as usize]).collect();
        out.z = idx.par_iter().map(|&i| self.z[i as usize]).collect();
        out.rgb = pick(&self.rgb, idx);
        out.intensity = pick(&self.intensity, idx);
        out.classification = pick(&self.classification, idx);
        out.return_number = pick(&self.return_number, idx);
        out.number_of_returns = pick(&self.number_of_returns, idx);
        out.gps_time = pick(&self.gps_time, idx);
        out.normals = pick(&self.normals, idx);
        out.normals_valid = pick(&self.normals_valid, idx);
        out
    }

    /// Computes the index complement of an ascending selection.
    pub fn complement(&self, sorted_selected: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.len().saturating_sub(sorted_selected.len()));
        let mut it = sorted_selected.iter().copied().peekable();
        for i in 0..self.len() as u32 {
            while it.peek().is_some_and(|&s| s < i) {
                it.next();
            }
            if it.peek() != Some(&i) {
                out.push(i);
            }
        }
        out
    }

    /// Appends `other` to `self`, widening optional columns as needed.
    /// Absent columns on either side are filled with `default` values, which the
    /// caller then overrides with [`CloudData::set_column_defaults`].
    pub fn append(&mut self, other: &CloudData) {
        self.ensure_aligned();
        let n_self = self.len();
        let n_other = other.len();
        self.x.extend_from_slice(&other.x);
        self.y.extend_from_slice(&other.y);
        self.z.extend_from_slice(&other.z);
        macro_rules! merge {
            ($field:ident, $default:expr) => {
                match (self.$field.as_mut(), other.$field.as_ref()) {
                    (Some(a), Some(b)) => a.extend_from_slice(b),
                    (Some(a), None) => a.resize(n_self + n_other, $default),
                    (None, Some(b)) => {
                        let mut a = vec![$default; n_self];
                        a.extend_from_slice(b);
                        self.$field = Some(a);
                    }
                    (None, None) => {}
                }
            };
        }
        merge!(rgb, [180, 180, 180]);
        merge!(intensity, 0.0);
        merge!(classification, 1);
        merge!(return_number, 1);
        merge!(number_of_returns, 1);
        merge!(gps_time, 0.0);
        merge!(normals, [0.0, 0.0, 1.0]);
        merge!(normals_valid, 0);
    }

    /// Interleaved `[x, y, z, r, g, b]` `f32` buffer for the whole cloud.
    pub fn interleaved(&self, default_rgb: Rgb) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.len() * 6);
        for i in 0..self.len() {
            let c = self.rgb.as_ref().map(|c| c[i]).unwrap_or(default_rgb);
            out.extend_from_slice(&[
                self.x[i] as f32,
                self.y[i] as f32,
                self.z[i] as f32,
                c[0] as f32 / 255.0,
                c[1] as f32 / 255.0,
                c[2] as f32 / 255.0,
            ]);
        }
        out
    }

    pub fn has_color(&self) -> bool {
        self.rgb.is_some()
    }

    /// Rough memory footprint in bytes, including vector capacities.
    pub fn memory_bytes(&self) -> usize {
        let opt: usize = [
            self.rgb.as_ref().map(|c| c.capacity() * 3),
            self.intensity.as_ref().map(|c| c.capacity() * 4),
            self.classification.as_ref().map(|c| c.capacity()),
            self.return_number.as_ref().map(|c| c.capacity()),
            self.number_of_returns.as_ref().map(|c| c.capacity()),
            self.gps_time.as_ref().map(|c| c.capacity() * 8),
            self.normals.as_ref().map(|c| c.capacity() * 12),
            self.normals_valid.as_ref().map(|c| c.capacity()),
        ]
        .into_iter()
        .flatten()
        .sum();
        self.x.capacity() * 8 * 3 + opt
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> CloudData {
        let mut c = CloudData::new();
        for i in 0..10 {
            c.push_point([i as f64, (i * i) as f64, 0.0]);
        }
        c.rgb = Some((0..10).map(|i| [i as u8, 0, 0]).collect());
        c
    }

    #[test]
    fn gather_keeps_columns_aligned() {
        let c = sample();
        let g = c.gather(&[9, 0, 5]);
        assert_eq!(g.len(), 3);
        assert_eq!(g.x, vec![9.0, 0.0, 5.0]);
        assert_eq!(g.rgb.unwrap(), vec![[9, 0, 0], [0, 0, 0], [5, 0, 0]]);
    }

    #[test]
    fn complement_of_even_indices() {
        let c = sample();
        let keep: Vec<u32> = (0..10).filter(|i| i % 2 == 0).collect();
        assert_eq!(c.complement(&keep), vec![1, 3, 5, 7, 9]);
    }

    #[test]
    fn append_widens_absent_columns() {
        let mut a = CloudData::new();
        a.push_point([0.0, 0.0, 0.0]);
        a.rgb = Some(vec![[1, 2, 3]]);
        let mut b = CloudData::new();
        b.push_point([1.0, 1.0, 1.0]);
        b.push_point([2.0, 2.0, 2.0]);
        a.append(&b);
        assert_eq!(a.len(), 3);
        let rgb = a.rgb.unwrap();
        assert_eq!(rgb[0], [1, 2, 3]);
        assert_eq!(rgb[2], [180, 180, 180]);
    }

    #[test]
    fn bounds_skips_nan() {
        let mut c = CloudData::new();
        c.push_point([f64::NAN, 0.0, 0.0]);
        c.push_point([1.0, 2.0, 3.0]);
        let b = c.bounds();
        assert_eq!(b.min, [1.0, 2.0, 3.0]);
        assert_eq!(b.max, [1.0, 2.0, 3.0]);
    }
}
