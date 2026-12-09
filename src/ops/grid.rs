//! Uniform spatial hash used by neighbourhood queries (outlier removal,
//! density, normals). It is deliberately simple: one `HashMap` of cell buckets
//! built in a single pass, which is cache friendly enough for point clouds that
//! fit in RAM and has no unsafe code.

use std::collections::HashMap;

use crate::cloud::CloudData;

/// Grid of `cell`-sized buckets over the XZ plane-independent 3D space.
pub struct SpatialGrid {
    cell: f64,
    buckets: HashMap<(i64, i64, i64), Vec<u32>>,
    points: Vec<[f64; 3]>,
}

impl SpatialGrid {
    pub fn new(data: &CloudData, cell: f64) -> Self {
        let cell = if cell.is_finite() && cell > 0.0 {
            cell
        } else {
            1.0
        };
        let mut buckets: HashMap<(i64, i64, i64), Vec<u32>> =
            HashMap::with_capacity(data.len() / 4 + 1);
        for i in 0..data.len() {
            let p = data.point(i);
            if !p.iter().all(|v| v.is_finite()) {
                continue;
            }
            buckets.entry(cell_of(p, cell)).or_default().push(i as u32);
        }
        Self {
            cell,
            buckets,
            points: (0..data.len()).map(|i| data.point(i)).collect(),
        }
    }

    pub fn cell_size(&self) -> f64 {
        self.cell
    }

    /// Rebuilds the bucket layout with a new cell size.
    pub fn with_cell_size(&self, cell: f64) -> Self {
        let cell = if cell.is_finite() && cell > 0.0 {
            cell
        } else {
            self.cell
        };
        let mut buckets: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();
        for (i, p) in self.points.iter().enumerate() {
            if p.iter().all(|v| v.is_finite()) {
                buckets.entry(cell_of(*p, cell)).or_default().push(i as u32);
            }
        }
        Self {
            cell,
            buckets,
            points: self.points.clone(),
        }
    }

    /// Indices of all points within `radius` of `p` (excluding `skip`).
    pub fn within(&self, p: [f64; 3], radius: f64, skip: Option<u32>) -> Vec<u32> {
        let mut out = Vec::new();
        let r2 = radius * radius;
        let lo = cell_of([p[0] - radius, p[1] - radius, p[2] - radius], self.cell);
        let hi = cell_of([p[0] + radius, p[1] + radius, p[2] + radius], self.cell);
        for ix in lo.0..=hi.0 {
            for iy in lo.1..=hi.1 {
                for iz in lo.2..=hi.2 {
                    if let Some(b) = self.buckets.get(&(ix, iy, iz)) {
                        for &i in b {
                            if Some(i) == skip {
                                continue;
                            }
                            let q = self.points[i as usize];
                            let d2 = (q[0] - p[0]).powi(2)
                                + (q[1] - p[1]).powi(2)
                                + (q[2] - p[2]).powi(2);
                            if d2 <= r2 {
                                out.push(i);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Distances to the `k` nearest neighbours, ascending (the point itself excluded).
    pub fn knn_distances(&self, p: [f64; 3], k: usize, skip: u32) -> Vec<f64> {
        self.knn_with_index(p, k, skip)
            .into_iter()
            .map(|(d, _)| d)
            .collect()
    }

    /// Exact k-nearest search (the point itself excluded).
    ///
    /// The query starts with the cell bucket and doubles its radius until at
    /// least `k` points are inside. Because the radius always doubles, the k-th
    /// distance is below half the radius at that point, so no point outside the
    /// searched region can be closer and the result is exact. To keep isolated
    /// outliers from scanning the whole cloud, the search gives up after
    /// `MAX_STEPS` doublings and returns whatever it found (usually nothing).
    pub fn knn_with_index(&self, p: [f64; 3], k: usize, skip: u32) -> Vec<(f64, u32)> {
        self.knn_within(p, k, skip, self.cell.max(1e-9) * 8.0)
    }

    /// Same exact search, but never stops before reaching `max_radius`.
    ///
    /// Callers that only care about *close* neighbours (registration, C2C) pass
    /// a small radius: points further away than that simply have no neighbour to
    /// report, which is very different from "search gave up early and returned
    /// nothing" for a point that is nearly on top of its target.
    pub fn knn_within(&self, p: [f64; 3], k: usize, skip: u32, max_radius: f64) -> Vec<(f64, u32)> {
        if k == 0 || !p.iter().all(|v| v.is_finite()) {
            return Vec::new();
        }

        const MAX_STEPS: usize = 3;
        let max_radius = max_radius.max(self.cell.max(1e-9));
        let mut radius = self.cell.max(1e-9);
        let mut found: Vec<(f64, u32)> = Vec::new();
        for _ in 0..MAX_STEPS {
            found.clear();
            let r2 = radius * radius;
            let lo = cell_of([p[0] - radius, p[1] - radius, p[2] - radius], self.cell);
            let hi = cell_of([p[0] + radius, p[1] + radius, p[2] + radius], self.cell);
            for ix in lo.0..=hi.0 {
                for iy in lo.1..=hi.1 {
                    for iz in lo.2..=hi.2 {
                        let Some(bucket) = self.buckets.get(&(ix, iy, iz)) else {
                            continue;
                        };
                        for &i in bucket {
                            if i == skip {
                                continue;
                            }
                            let q = self.points[i as usize];
                            let d2 = (q[0] - p[0]).powi(2)
                                + (q[1] - p[1]).powi(2)
                                + (q[2] - p[2]).powi(2);
                            if d2 <= r2 {
                                found.push((d2, i));
                            }
                        }
                    }
                }
            }

            if found.len() >= k || radius >= max_radius {
                break;
            }
            radius = (radius * 2.0).min(max_radius);
        }
        if found.is_empty() {
            return Vec::new();
        }
        found.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        found.truncate(k);
        found.into_iter().map(|(d2, i)| (d2.sqrt(), i)).collect()
    }

    /// Exact number of points strictly inside `radius` of index `i`, excluding itself.
    ///
    /// The search doubles its radius from the cell size and stops as soon as a
    /// shell comes back empty (an empty `3x3x3` block of cells is a conservative
    /// stopping point, so the count conservatively under-estimates rather than
    /// over-estimates). Isolated points therefore cost a handful of cell lookups.
    pub fn count_within(&self, i: u32, radius: f64) -> usize {
        let p = self.points[i as usize];
        self.count_within_point(p, radius, i)
    }

    /// Exact number of points within `radius` of an arbitrary position.
    pub fn count_within_point(&self, p: [f64; 3], radius: f64, skip: u32) -> usize {
        if !radius.is_finite() || radius <= 0.0 || !p.iter().all(|v| v.is_finite()) {
            return 0;
        }
        let r2 = radius * radius;
        let mut r = self.cell.max(1e-9);
        let mut count = 0usize;
        for _ in 0..32 {
            let lo = cell_of([p[0] - r, p[1] - r, p[2] - r], self.cell);
            let hi = cell_of([p[0] + r, p[1] + r, p[2] + r], self.cell);
            let mut any = false;
            let mut hit = 0usize;
            for ix in lo.0..=hi.0 {
                for iy in lo.1..=hi.1 {
                    for iz in lo.2..=hi.2 {
                        let Some(bucket) = self.buckets.get(&(ix, iy, iz)) else {
                            continue;
                        };
                        any = true;
                        for &j in bucket {
                            if j == skip {
                                continue;
                            }
                            let q = self.points[j as usize];
                            let d2 = (q[0] - p[0]).powi(2)
                                + (q[1] - p[1]).powi(2)
                                + (q[2] - p[2]).powi(2);
                            if d2 <= r2 {
                                hit += 1;
                            }
                        }
                    }
                }
            }
            count = hit;
            if any || r >= radius {
                break;
            }
            r *= 2.0;
        }
        count
    }

    /// Bounding box of the stored points.
    pub fn bounds(&self) -> crate::cloud::Aabb {
        let mut b = crate::cloud::Aabb::empty();
        for p in &self.points {
            if p.iter().all(|v| v.is_finite()) {
                b.extend(p);
            }
        }
        b
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

fn cell_of(p: [f64; 3], cell: f64) -> (i64, i64, i64) {
    (
        (p[0] / cell).floor() as i64,
        (p[1] / cell).floor() as i64,
        (p[2] / cell).floor() as i64,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_points() -> CloudData {
        let mut d = CloudData::new();
        for i in 0..100 {
            d.push_point([i as f64, 0.0, 0.0]);
        }
        d
    }

    #[test]
    fn radius_query_matches_bruteforce() {
        let d = grid_points();
        let g = SpatialGrid::new(&d, 4.0);
        let got = g.within([50.0, 0.0, 0.0], 3.0, Some(50));
        let mut expected: Vec<u32> = (47..=53).filter(|i| *i != 50).collect();
        expected.sort_unstable();
        let mut got_sorted = got;
        got_sorted.sort_unstable();
        assert_eq!(got_sorted, expected);
    }

    #[test]
    fn knn_returns_ascending_distances() {
        // A gentle 3D arc so every distance is distinct.
        let mut d = CloudData::new();
        for i in 0..400u32 {
            d.push_point([
                i as f64 * 0.1,
                (i as f64 * 0.07).sin(),
                (i as f64 * 0.05).cos(),
            ]);
        }
        let g = SpatialGrid::new(&d, 1.0);
        let q = [5.0, 0.0, 0.5];
        let dist = g.knn_distances(q, 4, u32::MAX);
        let mut brute: Vec<f64> = (0..d.len())
            .map(|i| {
                let p = d.point(i);
                ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
            })
            .collect();
        brute.sort_unstable_by(f64::total_cmp);
        assert_eq!(dist.len(), 4);
        for (a, b) in dist.iter().zip(&brute) {
            assert!((a - b).abs() < 1e-9, "{dist:?} vs {:?}", &brute[..4]);
        }
        assert!(dist[3] > dist[2] && dist[2] > dist[1] && dist[1] > dist[0]);
    }
}
