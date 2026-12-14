//! Built-in eye-dome lighting presets.
//!
//! EDL strength and radius are scene dependent: aerial scans want a wide,
//! gentle halo, interiors a tight and strong one. The table below is the same
//! for the GUI (View tab) and the `--edl-preset` flag, so a screenshot and the
//! viewport can be matched exactly.

use crate::render::scene::EdlSettings;

/// One tuned preset; strength and radius map straight onto [`EdlSettings`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdlPreset {
    pub name: &'static str,
    pub strength: f32,
    pub radius: f32,
}

/// Presets offered in the View tab and by `--edl-preset`.
pub const PRESETS: [EdlPreset; 4] = [
    EdlPreset {
        name: "Airborne Terrain",
        strength: 0.85,
        radius: 3.5,
    },
    EdlPreset {
        name: "Indoor Architecture",
        strength: 1.20,
        radius: 2.0,
    },
    EdlPreset {
        name: "Dense Vegetation",
        strength: 0.55,
        radius: 5.0,
    },
    EdlPreset {
        name: "High-Density Fine",
        strength: 1.60,
        radius: 1.5,
    },
];

/// Shown in the View tab when the sliders no longer match a preset.
pub const CUSTOM: &str = "Custom";

/// Lookup by name, ignoring case and separators so `"airborne terrain"`,
/// `"Airborne-Terrain"` and `"airborne_terrain"` all resolve.
pub fn find(name: &str) -> Option<EdlPreset> {
    PRESETS
        .iter()
        .copied()
        .find(|preset| key(preset.name) == key(name))
}

/// Applies a preset by name; `false` when the name is unknown.
pub fn apply(name: &str, edl: &mut EdlSettings) -> bool {
    match find(name) {
        Some(preset) => {
            apply_preset(&preset, edl);
            true
        }
        None => false,
    }
}

/// Writes the preset values, enabling EDL along the way.
pub fn apply_preset(preset: &EdlPreset, edl: &mut EdlSettings) {
    edl.enabled = true;
    edl.strength = preset.strength;
    edl.radius = preset.radius;
}

/// Name of the preset the settings currently match, or [`CUSTOM`] once a
/// slider has been moved.
pub fn detect(edl: &EdlSettings) -> &'static str {
    PRESETS
        .iter()
        .find(|preset| {
            (edl.strength - preset.strength).abs() < 1e-3
                && (edl.radius - preset.radius).abs() < 1e-3
        })
        .map_or(CUSTOM, |preset| preset.name)
}

/// Normalised comparison key: lowercase alphanumerics only.
fn key(name: &str) -> String {
    name.chars()
        .filter(|c| c.is_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_preset_applies_and_is_detected() {
        for preset in PRESETS {
            let mut edl = EdlSettings::default();
            assert!(apply(preset.name, &mut edl), "{}", preset.name);
            assert!(edl.enabled);
            assert_eq!(edl.strength, preset.strength);
            assert_eq!(edl.radius, preset.radius);
            assert_eq!(detect(&edl), preset.name);
        }
    }

    #[test]
    fn names_are_case_and_separator_insensitive() {
        for text in [
            "airborne terrain",
            "Airborne-Terrain",
            "AIRBORNE_TERRAIN",
            "  airborne.terrain  ",
        ] {
            assert_eq!(find(text).map(|p| p.name), Some("Airborne Terrain"));
        }
        assert!(find("moonlight").is_none());
        assert!(!apply("moonlight", &mut EdlSettings::default()));
    }

    #[test]
    fn manual_adjustments_fall_back_to_custom() {
        let mut edl = EdlSettings::default();
        assert!(apply("Indoor Architecture", &mut edl));
        assert_eq!(detect(&edl), "Indoor Architecture");
        edl.strength += 0.25;
        assert_eq!(detect(&edl), CUSTOM);
    }

    #[test]
    fn presets_are_distinct_and_stay_in_slider_range() {
        for (i, preset) in PRESETS.iter().enumerate() {
            assert!((0.0..=2.0).contains(&preset.strength));
            assert!((0.5..=8.0).contains(&preset.radius));
            for other in &PRESETS[i + 1..] {
                assert!(
                    other.strength != preset.strength || other.radius != preset.radius,
                    "{} and {} map to the same settings",
                    preset.name,
                    other.name
                );
            }
        }
    }
}
