//! Double-precision axis-aligned bounding boxes.

use serde::{Deserialize, Serialize};
use std::fmt;

/// An axis-aligned bounding box stored in `f64`.
///
/// All world-space geometry in PointForge is stored in `f64` so that
/// georeferenced scans in UTM coordinates (millions of meters from the origin)
/// keep sub-millimetre precision.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl Default for Aabb {
    fn default() -> Self {
        Self::empty()
    }
}

impl Aabb {
    /// A degenerate box that absorbs any point via [`Aabb::extend`].
    pub const fn empty() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        }
    }

    pub fn from_min_max(min: [f64; 3], max: [f64; 3]) -> Self {
        Self { min, max }
    }

    /// Builds the tight box around an iterator of points.
    pub fn from_points<'a>(points: impl IntoIterator<Item = &'a [f64; 3]>) -> Self {
        let mut b = Self::empty();
        for p in points {
            b.extend(p);
        }
        b
    }

    pub fn is_empty(&self) -> bool {
        !(self.min[0] <= self.max[0] && self.min[1] <= self.max[1] && self.min[2] <= self.max[2])
    }

    pub fn extend(&mut self, p: &[f64; 3]) {
        for i in 0..3 {
            if p[i] < self.min[i] {
                self.min[i] = p[i];
            }
            if p[i] > self.max[i] {
                self.max[i] = p[i];
            }
        }
    }

    pub fn extend_box(&mut self, other: &Aabb) {
        if other.is_empty() {
            return;
        }
        for i in 0..3 {
            self.min[i] = self.min[i].min(other.min[i]);
            self.max[i] = self.max[i].max(other.max[i]);
        }
    }

    pub fn center(&self) -> [f64; 3] {
        [
            self.min[0] + (self.max[0] - self.min[0]) * 0.5,
            self.min[1] + (self.max[1] - self.min[1]) * 0.5,
            self.min[2] + (self.max[2] - self.min[2]) * 0.5,
        ]
    }

    pub fn size(&self) -> [f64; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    pub fn diagonal(&self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        let s = self.size();
        (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt()
    }

    /// The smallest cube that contains this box (used for octree roots).
    pub fn cube(&self) -> Aabb {
        if self.is_empty() {
            return *self;
        }
        let c = self.center();
        let half = self.size().iter().fold(0.0f64, |m, s| m.max(*s)) * 0.5;
        let half = if half > 0.0 { half } else { 1.0 };
        Aabb::from_min_max(
            [c[0] - half, c[1] - half, c[2] - half],
            [c[0] + half, c[1] + half, c[2] + half],
        )
    }

    pub fn contains(&self, p: &[f64; 3]) -> bool {
        (0..3).all(|i| p[i] >= self.min[i] && p[i] <= self.max[i])
    }

    pub fn intersects(&self, other: &Aabb) -> bool {
        (0..3).all(|i| self.min[i] <= other.max[i] && self.max[i] >= other.min[i])
    }

    pub fn intersection(&self, other: &Aabb) -> Option<Aabb> {
        if !self.intersects(other) {
            return None;
        }
        Some(Aabb::from_min_max(
            [
                self.min[0].max(other.min[0]),
                self.min[1].max(other.min[1]),
                self.min[2].max(other.min[2]),
            ],
            [
                self.max[0].min(other.max[0]),
                self.max[1].min(other.max[1]),
                self.max[2].min(other.max[2]),
            ],
        ))
    }

    pub fn corners(&self) -> [[f64; 3]; 8] {
        let [x0, y0, z0] = self.min;
        let [x1, y1, z1] = self.max;
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ]
    }
}

impl fmt::Display for Aabb {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "min({:.3}, {:.3}, {:.3}) max({:.3}, {:.3}, {:.3})",
            self.min[0], self.min[1], self.min[2], self.max[0], self.max[1], self.max[2]
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extend_and_bounds() {
        let mut b = Aabb::empty();
        b.extend(&[1.0, 2.0, 3.0]);
        b.extend(&[-1.0, 5.0, 0.0]);
        assert_eq!(b.min, [-1.0, 2.0, 0.0]);
        assert_eq!(b.max, [1.0, 5.0, 3.0]);
        assert!((b.center()[1] - 3.5).abs() < 1e-12);
        assert!(b.contains(&[0.0, 3.0, 1.0]));
        assert!(!b.contains(&[2.0, 3.0, 1.0]));
    }

    #[test]
    fn cube_is_cubic() {
        let b = Aabb::from_min_max([0.0, 0.0, 0.0], [10.0, 2.0, 4.0]);
        let c = b.cube();
        let s = c.size();
        assert!((s[0] - s[1]).abs() < 1e-9 && (s[1] - s[2]).abs() < 1e-9);
        assert!(c.contains(&[0.0, 0.0, 0.0]) && c.contains(&[10.0, 2.0, 4.0]));
        let utm = Aabb::from_min_max(
            [500_000.0, 4_000_000.0, 10.0],
            [500_010.0, 4_000_002.0, 14.0],
        );
        let c = utm.cube();
        assert!(c.contains(&utm.center()));
    }

    #[test]
    fn empty_intersect() {
        let e = Aabb::empty();
        let b = Aabb::from_min_max([0.0; 3], [1.0; 3]);
        assert!(e.is_empty());
        assert!(e.intersection(&b).is_none());
    }
}
