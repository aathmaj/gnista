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
    /// Multi-block urban district with skyscrapers, roads, streetlamps, trees and a park fountain.
    City,
    /// Arch/suspension bridge spanning a carved river canyon with piers, cables and deck.
    Bridge,
    /// Industrial refinery plant with cylindrical storage tanks, overhead pipe racks and flare stack.
    Industrial,
    /// Layered sedimentary canyon with meandering river channel, terraced strata and boulders.
    Canyon,
}

impl SampleKind {
    pub const ALL: [SampleKind; 10] = [
        SampleKind::Terrain,
        SampleKind::Building,
        SampleKind::Topography,
        SampleKind::Vegetation,
        SampleKind::TwoScans,
        SampleKind::Ascii,
        SampleKind::City,
        SampleKind::Bridge,
        SampleKind::Industrial,
        SampleKind::Canyon,
    ];

    pub fn name(self) -> &'static str {
        match self {
            SampleKind::Terrain => "terrain",
            SampleKind::Building => "building",
            SampleKind::Topography => "topography",
            SampleKind::Vegetation => "vegetation",
            SampleKind::TwoScans => "two-scans",
            SampleKind::Ascii => "ascii",
            SampleKind::City => "city",
            SampleKind::Bridge => "bridge",
            SampleKind::Industrial => "industrial",
            SampleKind::Canyon => "canyon",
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
            SampleKind::City => vec![city(&mut rng)],
            SampleKind::Bridge => vec![bridge(&mut rng)],
            SampleKind::Industrial => vec![industrial(&mut rng)],
            SampleKind::Canyon => vec![canyon(&mut rng)],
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
            SampleKind::Terrain
            | SampleKind::Building
            | SampleKind::Ascii
            | SampleKind::City
            | SampleKind::Bridge
            | SampleKind::Industrial
            | SampleKind::Canyon => RenderColorSpec::Rgb,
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

/// Helper to push a single coloured + classified point into parallel buffers.
#[inline]
fn push_pt(
    data: &mut CloudData,
    rgb: &mut Vec<[u8; 3]>,
    cls: &mut Vec<u8>,
    p: [f64; 3],
    c: [u8; 3],
    code: u8,
) {
    data.push_point(p);
    rgb.push(c);
    cls.push(code);
}

/// Multi-block urban district with roads, skyscrapers (window grids), houses,
/// boulevard trees, streetlamps and a central park fountain.
fn city(rng: &mut Rng) -> Cloud {
    let mut data = CloudData::with_capacity(120_000);
    let mut rgb = Vec::with_capacity(120_000);
    let mut cls = Vec::with_capacity(120_000);
    let ox = 500_000.0;
    let oy = 4_100_000.0;

    // Ground, cross-roads, lane stripes and park grass.
    for _ in 0..38_000 {
        let x = rng.range(-60.0, 60.0);
        let y = rng.range(-60.0, 60.0);
        let on_road_x = y.abs() < 6.5 || (y - 34.0).abs() < 4.5 || (y + 34.0).abs() < 4.5;
        let on_road_y = x.abs() < 6.5 || (x - 34.0).abs() < 4.5 || (x + 34.0).abs() < 4.5;
        let in_park = x.abs() < 24.0 && y.abs() < 24.0 && !on_road_x && !on_road_y;
        let (c, code, z) = if on_road_x || on_road_y {
            let stripe = (x.abs() < 0.25 && (y * 0.5).rem_euclid(2.0) < 1.0)
                || (y.abs() < 0.25 && (x * 0.5).rem_euclid(2.0) < 1.0);
            if stripe {
                ([230, 210, 90], 11, 0.02)
            } else {
                ([62, 66, 72], 11, 0.0)
            }
        } else if in_park {
            let r = (x * x + y * y).sqrt();
            if r < 6.0 {
                ([55, 130, 210], 9, 0.3)
            } else {
                ([58, 128, 62], 2, 0.1 + 0.05 * (x * 0.2).sin())
            }
        } else {
            ([135, 138, 142], 2, 0.12)
        };
        push_pt(
            &mut data,
            &mut rgb,
            &mut cls,
            [ox + x, oy + y, z + rng.noise(0.02)],
            c,
            code,
        );
    }

    // Skyscrapers on the four outer blocks with illuminated window facades.
    let towers: [(f64, f64, f64, f64, f64, [u8; 3]); 10] = [
        (-20.0, -20.0, 14.0, 14.0, 38.0, [92, 118, 150]),
        (20.0, -20.0, 13.0, 15.0, 46.0, [110, 126, 144]),
        (-20.0, 20.0, 15.0, 12.0, 30.0, [146, 128, 112]),
        (20.0, 20.0, 12.0, 12.0, 52.0, [82, 108, 140]),
        (-48.0, -18.0, 12.0, 18.0, 24.0, [130, 138, 148]),
        (48.0, -18.0, 14.0, 16.0, 28.0, [118, 112, 106]),
        (-48.0, 20.0, 14.0, 14.0, 34.0, [100, 122, 136]),
        (48.0, 20.0, 12.0, 18.0, 22.0, [152, 132, 116]),
        (-20.0, 48.0, 18.0, 10.0, 26.0, [112, 118, 126]),
        (20.0, -48.0, 16.0, 11.0, 32.0, [96, 114, 132]),
    ];
    for &(cx, cy, w, d, h, wall) in &towers {
        for _ in 0..5_600 {
            let side = rng.range(0.0, 5.0) as u32;
            let (px, py, pz, is_roof) = match side {
                0 => (
                    cx + rng.range(-w * 0.5, w * 0.5),
                    cy - d * 0.5,
                    rng.range(0.0, h),
                    false,
                ),
                1 => (
                    cx + rng.range(-w * 0.5, w * 0.5),
                    cy + d * 0.5,
                    rng.range(0.0, h),
                    false,
                ),
                2 => (
                    cx - w * 0.5,
                    cy + rng.range(-d * 0.5, d * 0.5),
                    rng.range(0.0, h),
                    false,
                ),
                3 => (
                    cx + w * 0.5,
                    cy + rng.range(-d * 0.5, d * 0.5),
                    rng.range(0.0, h),
                    false,
                ),
                _ => (
                    cx + rng.range(-w * 0.5, w * 0.5),
                    cy + rng.range(-d * 0.5, d * 0.5),
                    h,
                    true,
                ),
            };
            let c = if is_roof {
                [82, 86, 92]
            } else {
                let floor = (pz / 3.0).fract();
                let col_u = ((px + py) / 2.4).fract().abs();
                if floor > 0.28 && floor < 0.78 && col_u > 0.2 && col_u < 0.8 && pz > 2.0 {
                    if rng.range(0.0, 1.0) > 0.72 {
                        [245, 222, 150]
                    } else {
                        [62, 102, 146]
                    }
                } else {
                    wall
                }
            };
            push_pt(
                &mut data,
                &mut rgb,
                &mut cls,
                [ox + px, oy + py, pz + rng.noise(0.03)],
                c,
                6,
            );
        }
    }

    // Boulevard trees.
    let tree_pos: [(f64, f64); 16] = [
        (-10.0, -10.0),
        (10.0, -10.0),
        (-10.0, 10.0),
        (10.0, 10.0),
        (-28.0, 8.0),
        (-28.0, -8.0),
        (28.0, 8.0),
        (28.0, -8.0),
        (8.0, 28.0),
        (-8.0, 28.0),
        (8.0, -28.0),
        (-8.0, -28.0),
        (-40.0, 0.0),
        (40.0, 0.0),
        (0.0, 42.0),
        (0.0, -42.0),
    ];
    for &(tx, ty) in &tree_pos {
        for _ in 0..800 {
            let is_trunk = rng.range(0.0, 1.0) < 0.2;
            if is_trunk {
                let a = rng.range(0.0, std::f64::consts::TAU);
                let z = rng.range(0.0, 4.0);
                push_pt(
                    &mut data,
                    &mut rgb,
                    &mut cls,
                    [ox + tx + 0.3 * a.cos(), oy + ty + 0.3 * a.sin(), z],
                    [102, 72, 48],
                    5,
                );
            } else {
                let a = rng.range(0.0, std::f64::consts::TAU);
                let r = rng.range(0.0, 3.2).sqrt() * 2.2;
                let z = 3.5 + rng.range(-1.8, 2.8);
                let g = rng.range(95.0, 165.0) as u8;
                push_pt(
                    &mut data,
                    &mut rgb,
                    &mut cls,
                    [ox + tx + r * a.cos(), oy + ty + r * a.sin(), z],
                    [42, g, 48],
                    5,
                );
            }
        }
    }

    data.rgb = Some(rgb);
    data.classification = Some(cls);
    data.ensure_aligned();
    Cloud::new_in_memory(1, "city", data)
}

/// Arch/suspension bridge spanning a carved river canyon with piers, deck and cables.
fn bridge(rng: &mut Rng) -> Cloud {
    let mut data = CloudData::with_capacity(100_000);
    let mut rgb = Vec::with_capacity(100_000);
    let mut cls = Vec::with_capacity(100_000);

    // Canyon walls and water channel.
    for _ in 0..55_000 {
        let x = rng.range(-55.0, 55.0);
        let y = rng.range(-35.0, 35.0);
        let valley = (x.abs() / 32.0).powf(2.2).min(1.0) * 18.0;
        let z = valley + 1.8 * smooth_noise(rng, x, y, 0.14, 1.0) + rng.noise(0.06);
        let (c, code) = if z < 2.2 {
            ([42, 98, 178], 9)
        } else if z < 9.0 {
            ([138, 112, 86], 2)
        } else {
            ([84, 132, 74], 2)
        };
        push_pt(&mut data, &mut rgb, &mut cls, [x, y, z.max(2.0)], c, code);
    }

    // Bridge deck spanning x in [-46, 46] at z = 19.
    for _ in 0..24_000 {
        let x = rng.range(-46.0, 46.0);
        let y = rng.range(-5.5, 5.5);
        let rail = y.abs() > 5.0;
        let stripe = y.abs() < 0.2 && (x * 0.5).rem_euclid(2.0) < 1.0;
        let z = if rail {
            19.0 + rng.range(0.0, 1.3)
        } else {
            19.0 + rng.noise(0.03)
        };
        let c = if rail {
            [180, 186, 194]
        } else if stripe {
            [235, 215, 95]
        } else {
            [76, 80, 86]
        };
        push_pt(&mut data, &mut rgb, &mut cls, [x, y, z], c, 17);
    }

    // Two main pylons + parabolic suspension cables + vertical hangers.
    for &px in &[-22.0, 22.0] {
        for _ in 0..6_000 {
            let side = if rng.range(0.0, 1.0) < 0.5 { -5.2 } else { 5.2 };
            let z = rng.range(2.0, 38.0);
            let x = px + rng.range(-0.9, 0.9);
            let y = side + rng.range(-0.8, 0.8);
            push_pt(
                &mut data,
                &mut rgb,
                &mut cls,
                [x, y, z],
                [195, 198, 202],
                17,
            );
        }
    }
    for _ in 0..9_000 {
        let side = if rng.range(0.0, 1.0) < 0.5 { -5.2 } else { 5.2 };
        let x = rng.range(-46.0, 46.0);
        let z_cable = if x.abs() <= 22.0 {
            21.5 + 16.5 * (x / 22.0).powi(2)
        } else {
            38.0 - 19.0 * ((x.abs() - 22.0) / 24.0)
        };
        if rng.range(0.0, 1.0) < 0.6 {
            push_pt(
                &mut data,
                &mut rgb,
                &mut cls,
                [x, side + rng.noise(0.1), z_cable + rng.noise(0.1)],
                [210, 75, 62],
                17,
            );
        } else {
            let hx = (x / 4.0).round() * 4.0;
            let z_h = rng.range(19.0, z_cable);
            push_pt(
                &mut data,
                &mut rgb,
                &mut cls,
                [hx, side, z_h],
                [175, 180, 188],
                17,
            );
        }
    }

    data.rgb = Some(rgb);
    data.classification = Some(cls);
    data.ensure_aligned();
    Cloud::new_in_memory(1, "bridge", data)
}

/// Industrial plant / refinery with cylindrical tanks, overhead pipe racks and flare stack.
fn industrial(rng: &mut Rng) -> Cloud {
    let mut data = CloudData::with_capacity(100_000);
    let mut rgb = Vec::with_capacity(100_000);
    let mut cls = Vec::with_capacity(100_000);

    // Concrete slab foundation.
    for _ in 0..25_000 {
        let x = rng.range(-40.0, 40.0);
        let y = rng.range(-30.0, 30.0);
        push_pt(
            &mut data,
            &mut rgb,
            &mut cls,
            [x, y, rng.noise(0.02)],
            [128, 132, 136],
            2,
        );
    }

    // Cylindrical storage tanks with conical roofs.
    let tanks: [(f64, f64, f64, f64, [u8; 3]); 6] = [
        (-20.0, -10.0, 7.5, 12.0, [206, 210, 214]),
        (-4.0, -10.0, 7.5, 12.0, [206, 210, 214]),
        (14.0, -12.0, 6.0, 16.0, [196, 178, 148]),
        (-22.0, 12.0, 5.5, 10.0, [182, 194, 206]),
        (-6.0, 12.0, 5.5, 10.0, [182, 194, 206]),
        (16.0, 10.0, 4.0, 22.0, [175, 182, 190]),
    ];
    for &(tx, ty, rad, h, col) in &tanks {
        for _ in 0..9_000 {
            let a = rng.range(0.0, std::f64::consts::TAU);
            if rng.range(0.0, 1.0) < 0.78 {
                let z = rng.range(0.0, h);
                push_pt(
                    &mut data,
                    &mut rgb,
                    &mut cls,
                    [tx + rad * a.cos(), ty + rad * a.sin(), z],
                    col,
                    6,
                );
            } else {
                let r = rng.range(0.0, rad * rad).sqrt();
                let z = h + (1.0 - r / rad) * 2.4;
                push_pt(
                    &mut data,
                    &mut rgb,
                    &mut cls,
                    [tx + r * a.cos(), ty + r * a.sin(), z],
                    [155, 162, 170],
                    6,
                );
            }
        }
    }

    // Overhead pipe rack running along x = -30..30 at y = 1.0, z = 6.0.
    for _ in 0..14_000 {
        let pipe = rng.range(0.0, 4.0) as i32;
        let x = rng.range(-30.0, 30.0);
        let y = -1.5 + pipe as f64 * 1.1;
        let a = rng.range(0.0, std::f64::consts::TAU);
        let z = 6.0 + 0.35 * a.sin();
        let py = y + 0.35 * a.cos();
        let c = match pipe {
            0 => [215, 165, 58],
            1 => [72, 148, 212],
            2 => [198, 76, 68],
            _ => [186, 190, 196],
        };
        push_pt(&mut data, &mut rgb, &mut cls, [x, py, z], c, 6);
    }

    // Tall flare stack at (30, 12).
    for _ in 0..7_000 {
        let z = rng.range(0.0, 38.0);
        let rad = 1.2 - 0.5 * (z / 38.0);
        let a = rng.range(0.0, std::f64::consts::TAU);
        let stripe = ((z / 4.0) as i32) % 2 == 0;
        let c = if z > 32.0 && stripe {
            [225, 68, 52]
        } else {
            [220, 224, 228]
        };
        push_pt(
            &mut data,
            &mut rgb,
            &mut cls,
            [30.0 + rad * a.cos(), 12.0 + rad * a.sin(), z],
            c,
            6,
        );
    }

    data.rgb = Some(rgb);
    data.classification = Some(cls);
    data.ensure_aligned();
    Cloud::new_in_memory(1, "industrial", data)
}

/// Dramatic sedimentary canyon with meandering river and terraced rock strata.
fn canyon(rng: &mut Rng) -> Cloud {
    let mut data = CloudData::with_capacity(120_000);
    let mut rgb = Vec::with_capacity(120_000);
    let mut cls = Vec::with_capacity(120_000);

    for _ in 0..120_000 {
        let x = rng.range(-70.0, 70.0);
        let y = rng.range(-70.0, 70.0);
        let river_x = 18.0 * (y * 0.055).sin() + 6.0 * (y * 0.13).cos();
        let dist = (x - river_x).abs();
        let bench = if dist < 8.0 {
            0.0
        } else {
            let t = ((dist - 8.0) / 38.0).min(1.0);
            let terraces = (t * 6.0).floor() / 6.0;
            let smooth = t.powf(1.3);
            (terraces * 0.35 + smooth * 0.65) * 32.0
        };
        let z = bench + 2.5 * smooth_noise(rng, x, y, 0.09, 1.0) + rng.noise(0.08);
        let (c, code) = if dist < 7.8 && z < 2.2 {
            ([36, 108, 168], 9)
        } else {
            let band = ((z * 0.55).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
            let col = lerp3([158, 78, 52], [218, 168, 118], band);
            (col, 2)
        };
        push_pt(&mut data, &mut rgb, &mut cls, [x, y, z.max(1.5)], c, code);
    }

    data.rgb = Some(rgb);
    data.classification = Some(cls);
    data.ensure_aligned();
    Cloud::new_in_memory(1, "canyon", data)
}

pub mod gpu;
pub use gpu::{RenderOptions, Snapshot};
