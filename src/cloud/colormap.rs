//! LUT colour ramps for the scalar ramp editor.

use std::sync::{OnceLock, RwLock};

use serde::{Deserialize, Serialize};

/// Available scalar colour ramps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorMap {
    Viridis,
    Turbo,
    Jet,
    Inferno,
    Grayscale,
    Magma,
    Plasma,
    Cividis,
    Custom,
}

impl ColorMap {
    pub const ALL: [ColorMap; 9] = [
        ColorMap::Viridis,
        ColorMap::Turbo,
        ColorMap::Jet,
        ColorMap::Inferno,
        ColorMap::Grayscale,
        ColorMap::Magma,
        ColorMap::Plasma,
        ColorMap::Cividis,
        ColorMap::Custom,
    ];

    pub fn name(self) -> &'static str {
        match self {
            ColorMap::Viridis => "Viridis",
            ColorMap::Turbo => "Turbo",
            ColorMap::Jet => "Jet",
            ColorMap::Inferno => "Inferno",
            ColorMap::Grayscale => "Grayscale",
            ColorMap::Magma => "Magma",
            ColorMap::Plasma => "Plasma",
            ColorMap::Cividis => "Cividis",
            ColorMap::Custom => "Custom",
        }
    }

    /// Evaluates the ramp at a normalised position in [0, 1].
    pub fn sample(self, t: f32) -> [u8; 3] {
        let t = t.clamp(0.0, 1.0);
        if self == ColorMap::Custom {
            let guard = custom_store()
                .read()
                .unwrap_or_else(|poison| poison.into_inner());
            return sample_stops(&guard, t);
        }
        sample_stops(self.lut(), t)
    }

    fn lut(self) -> &'static [[u8; 3]; 32] {
        match self {
            ColorMap::Viridis => &VIRIDIS,
            ColorMap::Turbo => &TURBO,
            ColorMap::Jet => &JET,
            ColorMap::Inferno => &INFERNO,
            ColorMap::Grayscale => &GRAY,
            ColorMap::Magma => &MAGMA,
            ColorMap::Plasma => &PLASMA,
            ColorMap::Cividis => &CIVIDIS,
            ColorMap::Custom => &VIRIDIS,
        }
    }
}

/// Evaluates an arbitrary stop list at `t` in `[0, 1]`.
pub fn sample_stops(stops: &[[u8; 3]], t: f32) -> [u8; 3] {
    if stops.is_empty() {
        return [200, 200, 200];
    }
    if stops.len() == 1 {
        return stops[0];
    }
    let t = t.clamp(0.0, 1.0);
    let x = t * (stops.len() - 1) as f32;
    let i = (x.floor() as usize).min(stops.len() - 1);
    let f = x - i as f32;
    let j = (i + 1).min(stops.len() - 1);
    let (a, b) = (stops[i], stops[j]);
    [
        lerp_u8(a[0], b[0], f),
        lerp_u8(a[1], b[1], f),
        lerp_u8(a[2], b[2], f),
    ]
}

const DEFAULT_CUSTOM_STOPS: &[[u8; 3]] = &[
    [20, 40, 80],
    [32, 160, 190],
    [130, 220, 130],
    [245, 200, 70],
    [230, 80, 65],
];

fn custom_store() -> &'static RwLock<Vec<[u8; 3]>> {
    static STORE: OnceLock<RwLock<Vec<[u8; 3]>>> = OnceLock::new();
    STORE.get_or_init(|| RwLock::new(load_custom_stops()))
}

fn custom_ramp_path() -> Option<std::path::PathBuf> {
    crate::recent::config_dir().map(|d| d.join("custom_ramp.ron"))
}

fn load_custom_stops() -> Vec<[u8; 3]> {
    if let Some(path) = custom_ramp_path()
        && let Ok(text) = std::fs::read_to_string(path)
        && let Ok(stops) = ron::from_str::<Vec<[u8; 3]>>(&text)
        && stops.len() >= 2
    {
        return stops;
    }
    DEFAULT_CUSTOM_STOPS.to_vec()
}

/// Returns the current stops of [`ColorMap::Custom`].
pub fn custom_stops() -> Vec<[u8; 3]> {
    custom_store()
        .read()
        .unwrap_or_else(|poison| poison.into_inner())
        .clone()
}

/// Updates [`ColorMap::Custom`] stops (requires at least 2 stops) and persists
/// them under the user config directory.
pub fn set_custom_stops(stops: Vec<[u8; 3]>) {
    if stops.len() < 2 {
        return;
    }
    if let Ok(mut guard) = custom_store().write() {
        *guard = stops.clone();
    }
    if let Some(path) = custom_ramp_path() {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(encoded) = ron::to_string(&stops) {
            let _ = std::fs::write(path, encoded);
        }
    }
}

/// Resets [`ColorMap::Custom`] back to the default 5-stop palette.
pub fn reset_custom_stops() {
    set_custom_stops(DEFAULT_CUSTOM_STOPS.to_vec());
}

fn lerp_u8(a: u8, b: u8, f: f32) -> u8 {
    (a as f32 * (1.0 - f) + b as f32 * f)
        .round()
        .clamp(0.0, 255.0) as u8
}

const VIRIDIS: [[u8; 3]; 32] = [
    [68, 1, 84],
    [69, 10, 90],
    [70, 19, 96],
    [71, 28, 102],
    [70, 36, 108],
    [69, 45, 113],
    [67, 53, 117],
    [64, 62, 121],
    [61, 70, 124],
    [57, 78, 127],
    [53, 86, 128],
    [49, 94, 128],
    [45, 102, 128],
    [41, 110, 126],
    [37, 118, 123],
    [34, 126, 119],
    [32, 134, 114],
    [32, 141, 108],
    [34, 149, 101],
    [39, 156, 93],
    [47, 162, 84],
    [57, 169, 74],
    [69, 174, 64],
    [82, 180, 54],
    [96, 185, 44],
    [112, 189, 35],
    [129, 193, 27],
    [147, 197, 22],
    [165, 200, 19],
    [184, 203, 20],
    [203, 206, 24],
    [221, 209, 31],
];

const TURBO: [[u8; 3]; 32] = [
    [48, 18, 59],
    [57, 47, 120],
    [63, 75, 180],
    [58, 103, 234],
    [43, 131, 247],
    [27, 158, 232],
    [16, 181, 207],
    [10, 201, 178],
    [9, 218, 146],
    [14, 232, 113],
    [27, 242, 81],
    [52, 247, 52],
    [86, 247, 33],
    [124, 243, 20],
    [162, 234, 10],
    [198, 221, 5],
    [228, 203, 5],
    [250, 183, 10],
    [249, 158, 30],
    [247, 133, 62],
    [244, 109, 95],
    [239, 87, 127],
    [231, 67, 157],
    [219, 49, 185],
    [203, 34, 209],
    [183, 24, 228],
    [159, 18, 241],
    [133, 16, 246],
    [106, 19, 243],
    [80, 24, 232],
    [54, 29, 214],
    [31, 34, 191],
];

const JET: [[u8; 3]; 32] = [
    [0, 0, 131],
    [0, 0, 164],
    [0, 0, 197],
    [0, 0, 230],
    [0, 0, 255],
    [0, 16, 255],
    [0, 49, 255],
    [0, 82, 255],
    [0, 115, 255],
    [0, 148, 255],
    [0, 181, 255],
    [0, 214, 255],
    [0, 247, 255],
    [0, 255, 240],
    [0, 255, 207],
    [0, 255, 174],
    [0, 255, 141],
    [0, 255, 108],
    [0, 255, 75],
    [0, 255, 42],
    [0, 255, 9],
    [25, 255, 0],
    [58, 255, 0],
    [91, 255, 0],
    [124, 255, 0],
    [157, 255, 0],
    [190, 255, 0],
    [223, 255, 0],
    [255, 251, 0],
    [255, 218, 0],
    [255, 185, 0],
    [255, 152, 0],
];

const INFERNO: [[u8; 3]; 32] = [
    [0, 0, 4],
    [8, 4, 23],
    [18, 9, 46],
    [30, 12, 68],
    [43, 15, 85],
    [57, 16, 99],
    [71, 16, 111],
    [86, 16, 119],
    [100, 19, 123],
    [114, 23, 124],
    [128, 28, 122],
    [141, 35, 117],
    [154, 43, 111],
    [166, 53, 104],
    [178, 64, 96],
    [189, 77, 87],
    [199, 90, 78],
    [208, 105, 68],
    [217, 120, 58],
    [225, 137, 48],
    [231, 154, 38],
    [236, 171, 28],
    [240, 188, 19],
    [243, 206, 11],
    [245, 223, 7],
    [247, 240, 10],
    [246, 247, 33],
    [240, 245, 75],
    [233, 240, 117],
    [226, 236, 158],
    [218, 232, 198],
    [209, 228, 238],
];

const MAGMA: [[u8; 3]; 32] = [
    [0, 0, 4],
    [10, 5, 25],
    [22, 11, 50],
    [35, 15, 76],
    [49, 17, 97],
    [64, 18, 114],
    [79, 20, 127],
    [94, 24, 137],
    [109, 28, 145],
    [124, 33, 151],
    [138, 40, 154],
    [152, 47, 156],
    [165, 55, 156],
    [178, 63, 155],
    [190, 72, 152],
    [201, 81, 148],
    [211, 91, 143],
    [220, 102, 136],
    [228, 114, 129],
    [235, 126, 121],
    [242, 138, 113],
    [246, 152, 104],
    [250, 166, 96],
    [253, 180, 88],
    [254, 194, 82],
    [254, 208, 79],
    [254, 221, 82],
    [253, 233, 89],
    [252, 243, 103],
    [251, 250, 125],
    [251, 254, 158],
    [252, 255, 194],
];

const PLASMA: [[u8; 3]; 32] = [
    [13, 8, 135],
    [20, 11, 148],
    [32, 16, 162],
    [44, 18, 173],
    [57, 18, 183],
    [68, 16, 189],
    [80, 12, 194],
    [92, 8, 199],
    [103, 5, 203],
    [115, 3, 205],
    [125, 3, 207],
    [136, 5, 207],
    [146, 8, 207],
    [156, 12, 206],
    [166, 17, 204],
    [175, 22, 201],
    [184, 28, 197],
    [192, 36, 191],
    [200, 43, 184],
    [208, 50, 176],
    [215, 58, 168],
    [221, 66, 159],
    [227, 76, 149],
    [233, 86, 140],
    [238, 96, 131],
    [242, 108, 122],
    [246, 120, 113],
    [249, 133, 105],
    [252, 147, 97],
    [253, 161, 90],
    [254, 176, 84],
    [254, 191, 80],
];

const CIVIDIS: [[u8; 3]; 32] = [
    [0, 32, 76],
    [0, 37, 81],
    [4, 42, 84],
    [10, 47, 86],
    [15, 51, 88],
    [21, 56, 89],
    [26, 61, 90],
    [32, 65, 91],
    [37, 70, 91],
    [43, 75, 91],
    [49, 79, 90],
    [54, 84, 90],
    [60, 89, 89],
    [66, 94, 88],
    [72, 98, 87],
    [78, 103, 86],
    [84, 108, 85],
    [90, 113, 83],
    [96, 118, 82],
    [102, 123, 80],
    [108, 128, 78],
    [114, 133, 77],
    [121, 138, 75],
    [127, 143, 73],
    [133, 148, 71],
    [140, 153, 69],
    [146, 158, 67],
    [153, 163, 65],
    [159, 168, 63],
    [166, 173, 61],
    [173, 178, 59],
    [180, 183, 57],
];

const GRAY: [[u8; 3]; 32] = [
    [0, 0, 0],
    [8, 8, 8],
    [16, 16, 16],
    [25, 25, 25],
    [33, 33, 33],
    [41, 41, 41],
    [49, 49, 49],
    [58, 58, 58],
    [66, 66, 66],
    [74, 74, 74],
    [83, 83, 83],
    [91, 91, 91],
    [99, 99, 99],
    [107, 107, 107],
    [115, 115, 115],
    [123, 123, 123],
    [132, 132, 132],
    [140, 140, 140],
    [148, 148, 148],
    [156, 156, 156],
    [164, 164, 164],
    [172, 172, 172],
    [181, 181, 181],
    [189, 189, 189],
    [197, 197, 197],
    [205, 205, 205],
    [213, 213, 213],
    [222, 222, 222],
    [230, 230, 230],
    [238, 238, 238],
    [246, 246, 246],
    [255, 255, 255],
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_endpoints() {
        assert_eq!(ColorMap::Grayscale.sample(0.0), [0, 0, 0]);
        assert_eq!(ColorMap::Grayscale.sample(1.0), [255, 255, 255]);
        assert_eq!(ColorMap::Viridis.sample(0.0), [68, 1, 84]);
        assert_eq!(ColorMap::Turbo.sample(2.5), ColorMap::Turbo.sample(1.0));
    }
}
