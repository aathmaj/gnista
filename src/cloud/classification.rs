//! ASPRS LAS classification table with per-class colours and visibility.

use serde::{Deserialize, Serialize};

/// One class entry: code, display name, colour and visibility toggle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClassificationClass {
    pub code: u8,
    pub name: String,
    pub color: [u8; 3],
    pub visible: bool,
}

/// Editable ASPRS classification palette.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClassTable {
    pub classes: Vec<ClassificationClass>,
    /// Colour assigned to undefined codes (64..=255 user classes get a hashed colour).
    pub other_color: [u8; 3],
}

const DEFAULT_CLASSES: &[(u8, &str, [u8; 3])] = &[
    (0, "Created, never classified", [128, 128, 128]),
    (1, "Unclassified", [220, 220, 220]),
    (2, "Ground", [150, 100, 60]),
    (3, "Low Vegetation", [120, 200, 120]),
    (4, "Medium Vegetation", [60, 160, 70]),
    (5, "High Vegetation", [20, 110, 40]),
    (6, "Building", [200, 160, 120]),
    (7, "Low Point (noise)", [255, 90, 90]),
    (8, "Model Key-point", [255, 215, 0]),
    (9, "Water", [50, 110, 220]),
    (10, "Rail", [90, 90, 130]),
    (11, "Road Surface", [100, 100, 100]),
    (12, "Overlap", [255, 140, 200]),
    (13, "Wire Guard", [180, 60, 190]),
    (14, "Wire Conductor", [200, 120, 220]),
    (15, "Transmission Tower", [230, 80, 80]),
    (16, "Wire Structure Connector", [240, 140, 60]),
    (17, "Bridge Deck", [160, 120, 110]),
    (18, "High Noise", [255, 0, 255]),
];

impl Default for ClassTable {
    fn default() -> Self {
        Self {
            classes: DEFAULT_CLASSES
                .iter()
                .map(|(code, name, color)| ClassificationClass {
                    code: *code,
                    name: (*name).to_string(),
                    color: *color,
                    visible: true,
                })
                .collect(),
            other_color: [255, 128, 0],
        }
    }
}

impl ClassTable {
    /// Looks up a class entry, if the code is registered.
    pub fn get(&self, code: u8) -> Option<&ClassificationClass> {
        self.classes.iter().find(|c| c.code == code)
    }

    /// Colour for a code, with a deterministic hashed colour for unknown codes.
    pub fn color(&self, code: u8) -> [u8; 3] {
        match self.get(code) {
            Some(c) => c.color,
            None => hash_color(code),
        }
    }

    pub fn is_visible(&self, code: u8) -> bool {
        self.get(code).map(|c| c.visible).unwrap_or(true)
    }

    /// Adds a missing class (e.g. after importing a cloud with a custom class).
    pub fn ensure(&mut self, code: u8) {
        if self.get(code).is_none() {
            self.classes.push(ClassificationClass {
                code,
                name: if code >= 64 {
                    format!("User {code}")
                } else {
                    format!("Reserved {code}")
                },
                color: hash_color(code),
                visible: true,
            });
            self.classes.sort_by_key(|c| c.code);
        }
    }
}

/// A stable colour derived from a class code so custom classes are distinguishable.
pub fn hash_color(code: u8) -> [u8; 3] {
    let h = (code as u32).wrapping_mul(2654435761);
    let r = 80 + ((h >> 16) & 0x7f) as u8;
    let g = 80 + ((h >> 8) & 0x7f) as u8;
    let b = 80 + (h & 0x7f) as u8;
    [r, g, b]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_table_has_ground() {
        let t = ClassTable::default();
        assert_eq!(t.get(2).unwrap().name, "Ground");
        assert!(t.is_visible(2));
    }

    #[test]
    fn ensure_adds_custom_class() {
        let mut t = ClassTable::default();
        t.ensure(200);
        assert!(t.get(200).is_some());
        assert_eq!(t.classes.last().unwrap().code, 200);
    }
}
