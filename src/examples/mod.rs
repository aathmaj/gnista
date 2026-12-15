//! Sample data and the headless screenshot tool.
//!
//! [`SampleKind`] turns a seed into a deterministic cloud that exercises every
//! code path the viewer cares about (RGB, intensity, ASPRS classes, topo-bathymetry,
//! multi-return airborne scans, multi-scan E57 and the ASCII importer).
//!
//! The checked-in files in `examples/data/` were written by these generators
//! (`gnista --demo <name> --write <file>`, seed 7), and the headless render
//! tests in `examples::gpu` draw them with [`Snapshot`], so the shaders, the
//! octree traversal and the EDL pass are covered without a window.

use serde::{Deserialize, Serialize};

use crate::cloud::{Cloud, CloudData, RenderColorSpec};

/// A deterministic synthetic dataset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SampleKind {
    /// Rough terrain with a building, two trees and a water pond (RGB + class).
    Terrain,
    /// Scan of a single building facade with intensity from a fake scanner.
    Building,
    /// Topo-bathymetric dataset: ground model plus a deep channel.
    Topography,
    /// Airborne multi-return scan of vegetation (return numbers populated).
    Vegetation,
    /// Two overlapping scans of the same object, useful for ICP demos.
    TwoScans,
    /// Plain ASCII rows for the import dialog.
    Ascii,
}

impl SampleKind {
    pub const ALL: [SampleKind; 6] = [
        SampleKind::Terrain,
        SampleKind::Building,
        SampleKind::Topography,
        SampleKind::Vegetation,
        SampleKind::TwoScans,
        SampleKind::Ascii,
    ];

    pub fn name(self) -> &'static str {
        match self {
            SampleKind::Terrain => "terrain",
            SampleKind::Building => "building",
            SampleKind::Topography => "topography",
            SampleKind::Vegetation => "vegetation",
            SampleKind::TwoScans => "two-scans",
            SampleKind::Ascii => "ascii",
        }
    }

    /// Parses the CLI name of a sample (`terrain`, `two-scans`, ...).
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|k| k.name() == name)
    }

    /// Number of clouds the sample produces (two for the registration demo).
    pub fn cloud_count(self) -> usize {
        match self {
            SampleKind::TwoScans => 2,
            _ => 1,
        }
    }

    /// The cloud(s) of this sample, already carrying a sensible colour spec.
    pub fn build(self, seed: u64) -> Vec<Cloud> {
        let mut rng = Rng::new(seed ^ hash_name(self.name()));
        let mut out = match self {
            SampleKind::Terrain => vec![terrain(&mut rng)],
            SampleKind::Building => vec![building(&mut rng)],
            SampleKind::Topography => vec![topography(&mut rng)],
            SampleKind::Vegetation => vec![vegetation(&mut rng)],
            SampleKind::TwoScans => two_scans(&mut rng),
            SampleKind::Ascii => vec![ascii_cloud(&mut rng)],
        };
        for (i, cloud) in out.iter_mut().enumerate() {
            cloud.id = i as u64 + 1;
            cloud.touch();
        }
        out
    }

    /// How the sample is best coloured.
    pub fn color_spec(self) -> RenderColorSpec {
        match self {
            SampleKind::Terrain | SampleKind::Building | SampleKind::Ascii => RenderColorSpec::Rgb,
            SampleKind::Topography => RenderColorSpec::Scalar {
                attribute: crate::cloud::ScalarAttribute::Elevation,
                map: crate::cloud::ColorMap::Viridis,
                min: 0.0,
                max: 0.0,
                clamp: true,
            },
            SampleKind::Vegetation => RenderColorSpec::Classification {
                hide_invisible: false,
            },
            SampleKind::TwoScans => RenderColorSpec::Classification {
                hide_invisible: false,
            },
        }
    }
}

/// xorshift64*: the samples must be reproducible on every machine and in every
/// dependency version, so no external RNG.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed | 1 }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in `[lo, hi)`.
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    /// Uniform integer in `[0, n)`.
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }

    /// Roughly normal noise (sum of 4 uniforms).
    pub fn noise(&mut self, sigma: f64) -> f64 {
        let u = self.unit() + self.unit() + self.unit() + self.unit() - 2.0;
        u * sigma
    }
}

fn hash_name(name: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in name.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn lerp3(a: [u8; 3], b: [u8; 3], t: f64) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (a[0] as f64 + (b[0] as f64 - a[0] as f64) * t).round() as u8,
        (a[1] as f64 + (b[1] as f64 - a[1] as f64) * t).round() as u8,
        (a[2] as f64 + (b[2] as f64 - a[2] as f64) * t).round() as u8,
    ]
}

fn smooth_noise(rng: &mut Rng, x: f64, y: f64, scale: f64, amp: f64) -> f64 {
    // Value-noise style: hash the lattice and interpolate, then take a few
    // octaves. Cheap and smooth enough to read as terrain.
    let mut total = 0.0;
    let mut amp_i = 1.0;
    let mut freq = scale;
    for _ in 0..3 {
        let gx = (x * freq).floor() as i64;
        let gy = (y * freq).floor() as i64;
        let fx = x * freq - gx as f64;
        let fy = y * freq - gy as f64;
        let corner = |dx: i64, dy: i64| -> f64 {
            let mut h = (gx + dx).wrapping_mul(0x1f1f_1f1f) as u64;
            h ^= (gy + dy).wrapping_mul(0x2545_f491) as u64;
            h ^= rng.state;
            h = h.wrapping_mul(0x100_0000_01b3);
            ((h >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let sx = fx * fx * (3.0 - 2.0 * fx);
        let sy = fy * fy * (3.0 - 2.0 * fy);
        let a = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * sx;
        let b = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * sx;
        total += (a + (b - a) * sy) * amp_i;
        amp_i *= 0.5;
        freq *= 2.13;
    }
    total * amp
}

/// Rough terrain with a building, two trees and a pond.
fn terrain(rng: &mut Rng) -> Cloud {
    let n = 60_000;
    let mut data = CloudData::with_capacity(n);
    let mut rgb = Vec::with_capacity(n);
    let mut class = Vec::with_capacity(n);
    let mut intensity = Vec::with_capacity(n);
    // UTM-like origin: exercises the RTE precision handling.
    let origin = [500_000.0, 4_100_000.0];
    while data.len() < n {
        let x = rng.range(-25.0, 25.0);
        let y = rng.range(-25.0, 25.0);
        let ground =
            1.5 * smooth_noise(rng, x, y, 0.12, 1.0) + 0.35 * smooth_noise(rng, x, y, 0.7, 1.0);
        let mut z = ground + rng.noise(0.02);
        let mut c = lerp3([90, 72, 48], [130, 108, 70], (ground + 2.0) / 4.0);
        let mut code = 2u8;
        // Building footprint.
        if x > 4.0 && x < 14.0 && y > -3.0 && y < 5.0 {
            let h = 7.5 + 0.3 * ((x - 4.0) / 10.0);
            if z < h {
                z = h;
                c = [196, 186, 168];
                code = 6;
            }
        }
        // Two trees: trunk column plus a noisy canopy.
        for (tx, ty, r) in [(12.0, -6.0, 2.2), (18.5, 2.0, 2.6)] {
            let dx = x - tx;
            let dy = y - ty;
            let d2 = dx * dx + dy * dy;
            if d2 < 0.09 {
                z = z.max(3.4);
                c = [110, 82, 58];
                code = 4;
            } else if d2 < r * r {
                let sphere = (r * r - d2).sqrt();
                z = z.max(3.4 + sphere * 0.9 + rng.noise(0.25));
                c = lerp3([40, 92, 36], [110, 160, 70], rng.unit());
                code = if z > 8.0 { 5 } else { 3 };
            }
        }
        // Pond.
        if x > -16.0 && x < -6.0 && y > -8.0 && y < 1.0 {
            let e = ((x + 11.0) / 5.0).powi(2) + ((y + 3.5) / 4.5).powi(2);
            if e < 1.0 {
                z = z.min(0.15);
                c = lerp3([40, 96, 150], [92, 148, 200], rng.unit() * 0.6);
                code = 9;
            }
        }
        data.push_point([origin[0] + x, origin[1] + y, z]);
        rgb.push(c);
        class.push(code);
        intensity.push((z / 10.0).clamp(0.0, 1.0) as f32);
    }
    data.rgb = Some(rgb);
    data.classification = Some(class);
    data.intensity = Some(intensity);
    Cloud::new_in_memory(1, "terrain", data)
}

/// A facade scan whose intensity follows the inverse-square falloff.
fn building(rng: &mut Rng) -> Cloud {
    let mut data = CloudData::with_capacity(40_000);
    let mut rgb = Vec::with_capacity(40_000);
    let mut intensity = Vec::with_capacity(40_000);
    let scanner = [500_012.0, 4_100_002.0, 4.0];
    while data.len() < 40_000 {
        let u = rng.range(0.0, 14.0);
        let v = rng.range(0.0, 11.0);
        let (x, y, z) = (500_000.0 + u, 4_100_000.0 + 0.02 * (v * 0.9).sin(), v);
        let mut c = lerp3([212, 206, 196], [172, 168, 160], rng.unit());
        // Windows: a regular grid punched into the facade.
        let win_u = ((u - 1.0) / 2.2).floor();
        let win_v = ((v - 1.4) / 2.6).floor();
        let in_window = (u - 1.0) % 2.2 < 1.3 && (v - 1.4) % 2.6 < 1.6 && u > 1.0 && v > 1.4;
        if in_window {
            let glass = ((win_u + win_v) as i64).rem_euclid(3);
            c = match glass {
                0 => [70, 92, 118],
                1 => [96, 120, 146],
                _ => [52, 66, 88],
            };
        }
        let d =
            ((x - scanner[0]).powi(2) + (y - scanner[1]).powi(2) + (z - scanner[2]).powi(2)).sqrt();
        let i = (1.0 / (d * d)).clamp(0.0, 1.0);
        data.push_point([x, y, z]);
        rgb.push(c);
        intensity.push(i as f32);
    }
    data.rgb = Some(rgb);
    data.intensity = Some(intensity);
    Cloud::new_in_memory(1, "building", data)
}

/// Ground model with a channel cut through it (colour by elevation).
fn topography(rng: &mut Rng) -> Cloud {
    let n = 80_000;
    let mut data = CloudData::with_capacity(n);
    for _ in 0..n {
        let x = rng.range(0.0, 200.0);
        let y = rng.range(0.0, 200.0);
        let mut z = 0.08 * x + 3.0 * smooth_noise(rng, x, y, 0.02, 1.0);
        let channel = ((y - 100.0) / 18.0).tanh();
        z -= 6.0 * (1.0 - channel.abs()) + 2.5 * smooth_noise(rng, x, y, 0.15, 1.0);
        data.push_point([x, y, z]);
    }
    Cloud::new_in_memory(1, "topography", data)
}

/// Airborne vegetation: return numbers and classes drive the display.
fn vegetation(rng: &mut Rng) -> Cloud {
    let n = 70_000;
    let mut data = CloudData::with_capacity(n);
    let mut class = Vec::with_capacity(n);
    let mut ret = Vec::with_capacity(n);
    let mut nret = Vec::with_capacity(n);
    let mut intensity = Vec::with_capacity(n);
    while data.len() < n {
        let x = rng.range(0.0, 120.0);
        let y = rng.range(0.0, 120.0);
        let ground = 2.0 * smooth_noise(rng, x, y, 0.05, 1.0) + 0.4;
        let tree = smooth_noise(rng, x, y, 0.08, 1.0);
        let (z, code, returns) = if tree > 0.15 {
            let h = ground + (tree - 0.15) * 22.0;
            let returns = 1 + rng.below(4) as u8;
            (
                rng.range(ground, h),
                if h - ground > 8.0 { 5 } else { 3 },
                returns,
            )
        } else {
            (
                ground + rng.noise(0.05),
                if rng.unit() < 0.03 { 11 } else { 2 },
                1,
            )
        };
        data.push_point([x, y, z]);
        class.push(code);
        ret.push(returns);
        nret.push(returns);
        intensity.push(rng.range(0.2, 1.0) as f32);
    }
    data.classification = Some(class);
    data.return_number = Some(ret);
    data.number_of_returns = Some(nret);
    data.intensity = Some(intensity);
    Cloud::new_in_memory(1, "vegetation", data)
}

/// Two overlapping scans of a rock face, rotated and offset.
fn two_scans(rng: &mut Rng) -> Vec<Cloud> {
    let mut base = CloudData::with_capacity(30_000);
    let mut i = 0;
    while i < 30_000 {
        let u = rng.range(-8.0, 8.0);
        let v = rng.range(-2.0, 6.0);
        let z = 2.0 * smooth_noise(rng, u, v, 0.3, 1.0) + rng.noise(0.03);
        base.push_point([u, v, z]);
        i += 1;
    }
    // Second scan: the first one seen from a slightly different pose.
    let angle = 2.5_f64.to_radians();
    let (s, c) = (angle.sin(), angle.cos());
    let shift = [0.42, -0.18, 0.05];
    let mut moved = CloudData::with_capacity(base.len());
    for k in 0..base.len() {
        let p = base.point(k);
        moved.push_point([
            c * p[0] - s * p[1] + shift[0],
            s * p[0] + c * p[1] + shift[1],
            p[2] + shift[2],
        ]);
    }
    let mut a = Cloud::new_in_memory(1, "scan-a", base);
    a.data.classification = Some(vec![2; a.data.len()]);
    let mut b = Cloud::new_in_memory(2, "scan-b", moved);
    b.data.classification = Some(vec![6; b.data.len()]);
    vec![a, b]
}

/// A small XYZ + RGB cloud, the layout the ASCII importer guesses.
fn ascii_cloud(rng: &mut Rng) -> Cloud {
    let mut data = CloudData::with_capacity(5_000);
    let mut rgb = Vec::with_capacity(5_000);
    for _ in 0..5_000 {
        let x = rng.range(0.0, 1.0);
        let y = rng.range(0.0, 1.0);
        let z = (x * x + y * y).sqrt() * 0.5 + rng.noise(0.01);
        data.push_point([x, y, z]);
        rgb.push(lerp3([30, 60, 200], [240, 200, 40], z * 2.0));
    }
    data.rgb = Some(rgb);
    Cloud::new_in_memory(1, "ascii-sample", data)
}

pub mod gpu;
pub use gpu::{RenderOptions, Snapshot};
