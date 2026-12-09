//! Synthetic point clouds shared by the integration tests.
//!
//! Each integration test binary is its own crate, so the helpers live in a
//! module included with `#[path = "common/mod.rs"] mod common;` instead of
//! being linked from the library (which would ship test code to users).

#![allow(dead_code)]

use pointforge::cloud::CloudData;

/// A deterministic SplitMix64 generator; the tests must never depend on the
/// `rand` crate's stream, only on reproducibility within one build.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in `[lo, hi)`.
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    pub fn byte(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
}

/// `n` points on a tilted plane with mild noise, plus coordinates large enough
/// that `f32` would visibly lose precision.
pub fn plane(n: usize, seed: u64) -> CloudData {
    let mut rng = Rng::new(seed);
    let mut data = CloudData::with_capacity(n);
    for _ in 0..n {
        let x = rng.range(-10.0, 10.0);
        let y = rng.range(-10.0, 10.0);
        let z = 0.5 * x - 0.25 * y + rng.range(-0.01, 0.01);
        data.push_point([500_000.0 + x, 4_100_000.0 + y, 120.0 + z]);
    }
    data.ensure_aligned();
    data
}

/// A plane with every optional attribute populated, used by the round-trip
/// tests that check attribute preservation through the writers.
pub fn rich(n: usize, seed: u64) -> CloudData {
    let mut rng = Rng::new(seed);
    let mut data = plane(n, seed);
    let mut rgb = Vec::with_capacity(n);
    let mut intensity = Vec::with_capacity(n);
    let mut class = Vec::with_capacity(n);
    let mut returns = Vec::with_capacity(n);
    let mut gps = Vec::with_capacity(n);
    for i in 0..n {
        rgb.push([rng.byte(), rng.byte(), rng.byte()]);
        intensity.push(rng.unit() as f32);
        // Codes above 8 need LAS 1.4 point formats, so stay in the core range.
        class.push([2u8, 3, 5, 6][i % 4]);
        returns.push(1 + (i % 3) as u8);
        gps.push(i as f64 * 1e-4);
    }
    data.rgb = Some(rgb);
    data.intensity = Some(intensity);
    data.classification = Some(class);
    data.return_number = Some(returns.clone());
    data.number_of_returns = Some(returns);
    data.gps_time = Some(gps);
    data
}

/// A dense cube of `n` points in `[0, side]^3`.
pub fn cube(n: usize, side: f64, seed: u64) -> CloudData {
    let mut rng = Rng::new(seed);
    let mut data = CloudData::with_capacity(n);
    for _ in 0..n {
        data.push_point([
            rng.range(0.0, side),
            rng.range(0.0, side),
            rng.range(0.0, side),
        ]);
    }
    data.ensure_aligned();
    data
}

/// Largest per-axis difference between two clouds, or `f64::INFINITY` when the
/// point counts differ.
pub fn max_axis_error(a: &CloudData, b: &CloudData) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    let mut worst = 0.0f64;
    for i in 0..a.len() {
        for axis in 0..3 {
            let d = (a.point(i)[axis] - b.point(i)[axis]).abs();
            if d > worst {
                worst = d;
            }
        }
    }
    worst
}


/// Scratch directory that deletes itself when the test ends.
pub fn scratch(prefix: &str) -> pointforge::scratch::TempDir {
    pointforge::scratch::temp_dir(prefix)
}
