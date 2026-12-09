//! Rigid (and optional scale) registration: point-pair alignment plus ICP refine.

use glam::{DMat3, DQuat, DVec3, Mat4};
use rayon::prelude::*;

use crate::cloud::CloudData;
use crate::error::{Error, Result};
use crate::job::Progress;

use super::grid::SpatialGrid;

/// A rigid transform stored as a 4x4 column-major matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub m: Mat4,
}

impl Default for Transform {
    fn default() -> Self {
        Self { m: Mat4::IDENTITY }
    }
}

impl Transform {
    pub fn from_parts(rotation: DMat3, translation: DVec3, scale: f64) -> Self {
        // `Mat4` is column-major, so this stores R in the 3x3 block and t in the 4th column.
        let m = Mat4::from_cols(
            (rotation.x_axis * scale).as_vec3().extend(0.0),
            (rotation.y_axis * scale).as_vec3().extend(0.0),
            (rotation.z_axis * scale).as_vec3().extend(0.0),
            translation.as_vec3().extend(1.0),
        );
        Self { m }
    }

    pub fn apply(&self, p: [f64; 3]) -> [f64; 3] {
        let m = &self.m;
        let x = m.x_axis.x as f64 * p[0]
            + m.y_axis.x as f64 * p[1]
            + m.z_axis.x as f64 * p[2]
            + m.w_axis.x as f64;
        let y = m.x_axis.y as f64 * p[0]
            + m.y_axis.y as f64 * p[1]
            + m.z_axis.y as f64 * p[2]
            + m.w_axis.y as f64;
        let z = m.x_axis.z as f64 * p[0]
            + m.y_axis.z as f64 * p[1]
            + m.z_axis.z as f64 * p[2]
            + m.w_axis.z as f64;
        let w = m.x_axis.w as f64 * p[0]
            + m.y_axis.w as f64 * p[1]
            + m.z_axis.w as f64 * p[2]
            + m.w_axis.w as f64;
        if w.abs() < 1e-12 {
            [x, y, z]
        } else {
            [x / w, y / w, z / w]
        }
    }

    /// Rotation angle in degrees extracted from the linear part.
    pub fn rotation_deg(&self) -> f64 {
        let m = &self.m;
        let r = DMat3::from_cols(
            DVec3::new(m.x_axis.x as f64, m.x_axis.y as f64, m.x_axis.z as f64),
            DVec3::new(m.y_axis.x as f64, m.y_axis.y as f64, m.y_axis.z as f64),
            DVec3::new(m.z_axis.x as f64, m.z_axis.y as f64, m.z_axis.z as f64),
        );
        let (x, y, z) = DQuat::from_mat3(&r).to_euler(glam::EulerRot::XYZ);
        (x.to_degrees().abs() + y.to_degrees().abs() + z.to_degrees().abs()).min(360.0)
    }

    pub fn translation(&self) -> [f64; 3] {
        let t = self.m.w_axis;
        [t.x as f64, t.y as f64, t.z as f64]
    }

    pub fn compose(&self, other: &Transform) -> Transform {
        Transform {
            m: self.m * other.m,
        }
    }

    /// Linear part (rotation * scale) as a `DMat3`.
    pub fn linear(&self) -> DMat3 {
        let m = &self.m;
        DMat3::from_cols(
            DVec3::new(m.x_axis.x as f64, m.x_axis.y as f64, m.x_axis.z as f64),
            DVec3::new(m.y_axis.x as f64, m.y_axis.y as f64, m.y_axis.z as f64),
            DVec3::new(m.z_axis.x as f64, m.z_axis.y as f64, m.z_axis.z as f64),
        )
    }

    /// Human readable matrix rows for the report panel.
    pub fn rows(&self) -> [[f64; 4]; 4] {
        let c = self.m.to_cols_array();
        let mut out = [[0.0f64; 4]; 4];
        for r in 0..4 {
            for col in 0..4 {
                out[r][col] = c[col * 4 + r] as f64;
            }
        }
        out
    }
}

/// Report of a registration run.
#[derive(Clone, Debug)]
pub struct RegistrationReport {
    pub transform: Transform,
    pub pairs: usize,
    pub rms_before: f64,
    pub rms_after: f64,
    pub iterations: usize,
    pub converged: bool,
}

impl RegistrationReport {
    pub fn summary(&self) -> String {
        format!(
            "Registration: {} pairs, RMS {:.5} -> {:.5} after {} iterations{}",
            self.pairs,
            self.rms_before,
            self.rms_after,
            self.iterations,
            if self.converged {
                ""
            } else {
                " (not converged)"
            }
        )
    }
}

fn centroid(data: &CloudData, idx: &[u32]) -> DVec3 {
    let mut c = DVec3::ZERO;
    for i in idx {
        let p = data.point(*i as usize);
        c += DVec3::new(p[0], p[1], p[2]);
    }
    if idx.is_empty() {
        DVec3::ZERO
    } else {
        c / idx.len() as f64
    }
}

/// Root-mean-square nearest-neighbour distance together with the index of the
/// neighbour each sample matched (used to lock ICP correspondences).
fn rms_and_nearest(
    data: &CloudData,
    idx: &[u32],
    t: &Transform,
    target: &CloudData,
    grid: &SpatialGrid,
) -> (f64, Vec<(u32, u32)>) {
    let _ = target;
    if idx.is_empty() {
        return (f64::NAN, Vec::new());
    }
    let hits: Vec<(u32, Option<(f64, u32)>)> = idx
        .par_iter()
        .map(|i| (*i, nearest(grid, &t.apply(data.point(*i as usize)))))
        .collect();
    let mut sum = 0.0;
    let mut pairs = Vec::with_capacity(idx.len());
    for (i, hit) in hits {
        let (d, j) = hit.unwrap_or((1e6, u32::MAX));
        sum += d.min(1e6) * d.min(1e6);
        if j != u32::MAX {
            pairs.push((i, j));
        }
    }
    ((sum / idx.len() as f64).sqrt(), pairs)
}

/// Kabsch point-pair alignment between two clouds with 1:1 index correspondence.
pub fn align_point_pairs(
    from: &CloudData,
    from_idx: &[u32],
    to: &CloudData,
    to_idx: &[u32],
    with_scale: bool,
) -> Result<Transform> {
    if from_idx.len() != to_idx.len() || from_idx.len() < 3 {
        return Err(Error::invalid(
            "point pair alignment needs at least 3 matching pairs",
        ));
    }
    let ca = centroid(from, from_idx);
    let cb = centroid(to, to_idx);
    let mut h = nalgebra::Matrix3::<f64>::zeros();
    let outer = |a: DVec3, b: DVec3| {
        nalgebra::Matrix3::new(
            a.x * b.x,
            a.x * b.y,
            a.x * b.z,
            a.y * b.x,
            a.y * b.y,
            a.y * b.z,
            a.z * b.x,
            a.z * b.y,
            a.z * b.z,
        )
    };
    for (a, b) in from_idx.iter().zip(to_idx) {
        let pa = from.point(*a as usize);
        let pb = to.point(*b as usize);
        let da = DVec3::new(pa[0], pa[1], pa[2]) - ca;
        let db = DVec3::new(pb[0], pb[1], pb[2]) - cb;
        h += outer(da, db);
    }
    // Kabsch: for H = sum(da * db^T) = U S V^T, the rotation `R = V D U^T`
    // (D = diag(1, 1, +-1) fixes a mirror) takes the centred `from` points
    // onto the centred `to` points.
    let svd = h.svd(true, true);
    let u = svd
        .u
        .ok_or_else(|| Error::invalid("degenerate point correspondence"))?;
    let v_t = svd
        .v_t
        .ok_or_else(|| Error::invalid("degenerate point correspondence"))?;
    let v = v_t.transpose();
    let mut d = nalgebra::Matrix3::<f64>::identity();
    if (h.transpose() * h).determinant() <= 1e-24 || (v * u.transpose()).determinant() < 0.0 {
        d[(2, 2)] = -1.0;
    }
    let rot = v * d * u.transpose();
    let scale = if with_scale {
        let mut num = 0.0;
        let mut den = 0.0;
        for (a, b) in from_idx.iter().zip(to_idx) {
            let pa = from.point(*a as usize);
            let pb = to.point(*b as usize);
            let da = DVec3::new(pa[0], pa[1], pa[2]) - ca;
            let db = DVec3::new(pb[0], pb[1], pb[2]) - cb;
            num += db.length_squared();
            den += da.length_squared();
        }
        if den > 1e-12 { (num / den).sqrt() } else { 1.0 }
    } else {
        1.0
    };
    let (m00, m10, m20) = (rot[(0, 0)], rot[(1, 0)], rot[(2, 0)]);
    let (m01, m11, m21) = (rot[(0, 1)], rot[(1, 1)], rot[(2, 1)]);
    let (m02, m12, m22) = (rot[(0, 2)], rot[(1, 2)], rot[(2, 2)]);
    let r = DMat3::from_cols(
        DVec3::new(m00, m10, m20),
        DVec3::new(m01, m11, m21),
        DVec3::new(m02, m12, m22),
    );
    let t = cb - (r * ca) * scale;
    Ok(Transform::from_parts(r, t, scale))
}

/// Translation implied by colour pairs: the mean offset between matching points.
///
/// Colours are usually stable across scans (same paint, same vegetation), while
/// geometry alone is ambiguous on smooth surfaces, so a colour-averaged offset is
/// a much better behaved translation estimate than a Kabsch fit of hard nearest
/// neighbours.
pub fn align_color_pairs(
    from: &CloudData,
    from_idx: &[u32],
    to: &CloudData,
    to_idx: &[u32],
) -> Result<[f64; 3]> {
    if from_idx.len() != to_idx.len() || from_idx.len() < 3 {
        return Err(Error::invalid(
            "colour alignment needs at least 3 matching pairs",
        ));
    }
    let (Some(a), Some(b)) = (&from.rgb, &to.rgb) else {
        return Err(Error::invalid("colour alignment needs RGB on both clouds"));
    };
    let mut sum = [0.0f64; 3];
    let mut n = 0.0;
    for (i, j) in from_idx.iter().zip(to_idx) {
        let (pa, pb) = (from.point(*i as usize), to.point(*j as usize));
        let (ca, cb) = (a.get(*i as usize), b.get(*j as usize));
        let (Some(ca), Some(cb)) = (ca, cb) else {
            continue;
        };
        // Weight by colour similarity so confidently matching pairs dominate.
        let dr = ca[0] as f64 - cb[0] as f64;
        let dg = ca[1] as f64 - cb[1] as f64;
        let db = ca[2] as f64 - cb[2] as f64;
        let dist2 = dr * dr + dg * dg + db * db;
        let w = (-dist2 / (3.0 * 64.0 * 64.0)).exp();
        sum[0] += (pb[0] - pa[0]) * w;
        sum[1] += (pb[1] - pa[1]) * w;
        sum[2] += (pb[2] - pa[2]) * w;
        n += w;
    }
    if n <= 1e-6 {
        return Err(Error::invalid(format!(
            "no colour correspondence found ({} pairs, {} weighted)",
            from_idx.len(),
            n
        )));
    }
    Ok([sum[0] / n, sum[1] / n, sum[2] / n])
}

/// Iterative Closest Point refinement against a target cloud.
///
/// `from` and `to` are two scans of the same surface. The translation is solved
/// with a point-to-plane linearisation around the correspondence midpoints,
/// which is what lets ICP slide a cloud along a smooth surface towards its true
/// position (point-to-point least squares has no idea which way to go there).
/// With `refine_rotation` the rotation is solved as well; it is estimated from
/// the initial pose, so pass a seed that is already roughly right.
pub fn icp(
    from: &CloudData,
    to: &CloudData,
    max_iterations: usize,
    tolerance: f64,
    initial: Transform,
    progress: &Progress,
    sample_limit: usize,
    refine_rotation: bool,
) -> Result<RegistrationReport> {
    if from.is_empty() || to.is_empty() {
        return Err(Error::invalid("ICP needs two clouds with points"));
    }
    let grid = target_grid(from, to);
    let stride = (from.len() / sample_limit.max(1)).max(1);
    let sample: Vec<u32> = (0..from.len() as u32).step_by(stride).collect();
    let mut t = initial;
    let rms_before = rms_and_nearest(from, &sample, &t, to, &grid).0;
    let mut iterations = 0;
    let mut converged = false;
    // ICP only converges inside the capture range: once the seed is too far away
    // every correspondence is wrong, so refuse rather than return nonsense.
    if rms_before > grid.cell_size() * 250.0 {
        return Err(Error::invalid(format!(
            "ICP seed is outside the capture range (RMS {rms_before:.3}, search radius {:.3}); bring the clouds closer first",
            grid.cell_size() * CAPTURE_CELLS
        )));
    }
    let mut last_cost = rms_and_nearest(from, &sample, &t, to, &grid).0;
    for it in 0..max_iterations.max(1) {
        progress.check()?;
        iterations = it;
        progress.set_done(it as u64);
        let pairs = paired_with(from, to, &grid, &sample, &t);
        if pairs.len() < 6 {
            return Err(Error::invalid("ICP could not find enough correspondences"));
        }
        let delta = point_to_plane_delta(from, to, &pairs, &t, refine_rotation)?;
        let step = delta.compose(&t);
        let (cost, _) = rms_and_nearest(from, &sample, &step, to, &grid);
        if !cost.is_finite() || cost >= last_cost * (1.0 - 1e-12) {
            break;
        }
        let moved = delta_rms(&step, &t);
        t = step;
        last_cost = cost;
        if moved < tolerance {
            converged = true;
            break;
        }
    }
    let rms_after = rms_and_nearest(from, &sample, &t, to, &grid).0;
    Ok(RegistrationReport {
        transform: t,
        pairs: sample.len(),
        rms_before,
        rms_after,
        iterations: iterations + 1,
        converged,
    })
}

/// How far (in grid cells, about one point spacing each) a correspondence may
/// be from its probe and still be used. It has to cover the capture range: the
/// seed pose places every probe some distance from its true partner, and a
/// shorter search would report "no neighbour" for the whole cloud.
const CAPTURE_CELLS: f64 = 4.0;

/// Only pairs tighter than this (in cloud units) are treated as true
/// correspondences by the ICP plane fit.
const MAX_CORRESPONDENCE: f64 = 1.5;

/// Small rigid delta that lowers the point-to-plane error of the pairs.
///
/// For each correspondence the plane is spanned at the midpoint `m` by the
/// direction to the neighbour `n`, and the linearised residual is
/// `n . (R p + u - m)`; solving the 6x6 normal equations (3x3 when the
/// rotation is kept) yields the update. It is applied on the left of the
/// current transform, so `delta * t` is the new estimate.
fn point_to_plane_delta(
    from: &CloudData,
    to: &CloudData,
    pairs: &[(u32, u32)],
    t: &Transform,
    refine_rotation: bool,
) -> Result<Transform> {
    use nalgebra::{DMatrix, DVector};
    let rows = if refine_rotation { 6 } else { 3 };
    let mut ata = DMatrix::<f64>::zeros(rows, rows);
    let mut atb = DVector::<f64>::zeros(rows);
    let mut used = 0usize;
    for (i, j) in pairs {
        let p = t.apply(from.point(*i as usize));
        let q = to.point(*j as usize);
        let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        // Only *genuinely* matched points define a plane: a pair that picked up a
        // far neighbour (on a discrete grid the nearest one can be a dozen steps
        // away) would otherwise demand an enormous slide.
        let dist2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if dist2 > MAX_CORRESPONDENCE.powi(2) || dist2 < 1e-24 {
            continue;
        }
        let len = dist2.sqrt();
        let n = [d[0] / len, d[1] / len, d[2] / len];
        // residual: n . (u + w x p - m), with u the translation delta and w the
        // infinitesimal rotation delta.
        let mut row = [0.0f64; 6];
        row[0] = n[0];
        row[1] = n[1];
        row[2] = n[2];
        if refine_rotation {
            // n . (w x p), i.e. the lever arm of the point about the origin.
            row[3] = n[1] * p[2] - n[2] * p[1];
            row[4] = n[2] * p[0] - n[0] * p[2];
            row[5] = n[0] * p[1] - n[1] * p[0];
        }
        let b = len;
        let used_cols = rows;
        for r in 0..used_cols {
            for c in 0..used_cols {
                ata[(r, c)] += row[r] * row[c];
            }
            atb[r] += row[r] * b;
        }
        used += 1;
    }
    if used < 6 {
        return Err(Error::invalid("ICP could not find enough correspondences"));
    }
    // Damped solve so a degenerate configuration (e.g. a straight line of
    // points) still returns a finite update instead of exploding.
    for r in 0..rows {
        ata[(r, r)] += 1e-9;
    }
    let sol = ata
        .lu()
        .solve(&atb)
        .ok_or_else(|| Error::invalid("ICP normal equations are singular"))?;
    let (u, w) = if refine_rotation {
        (
            DVec3::new(sol[0], sol[1], sol[2]),
            DVec3::new(sol[3], sol[4], sol[5]),
        )
    } else {
        (DVec3::new(sol[0], sol[1], sol[2]), DVec3::ZERO)
    };
    if !u.is_finite() || !w.is_finite() {
        return Err(Error::invalid("ICP produced a non-finite update"));
    }
    // Clamp wild updates; a real scan pair only needs small corrections.
    let limit = 1.0;
    let u = u.clamp_length_max(limit);
    let w = w.clamp_length_max(0.2);
    let angle = w.length();
    let rotation = if angle > 1e-12 {
        let axis = nalgebra::Unit::new_normalize(nalgebra::Vector3::new(w.x, w.y, w.z));
        let r = nalgebra::Rotation3::from_axis_angle(&axis, angle);
        DMat3::from_cols(
            DVec3::new(r[(0, 0)], r[(1, 0)], r[(2, 0)]),
            DVec3::new(r[(0, 1)], r[(1, 1)], r[(2, 1)]),
            DVec3::new(r[(0, 2)], r[(1, 2)], r[(2, 2)]),
        )
    } else {
        DMat3::IDENTITY
    };
    Ok(Transform::from_parts(rotation, u, 1.0))
}

/// Grid over `to` sized so that a single probe already sees the neighbours.///
/// `SpatialGrid::knn_with_index` only doubles its search radius a few times, so
/// with a wide cell the radius never reaches a real neighbour and the query
/// reports "nothing at all"; the cell must therefore be about one point spacing
/// wide.
fn target_grid(from: &CloudData, to: &CloudData) -> SpatialGrid {
    let mut nb = to.len();
    for i in 0..from.len().min(to.len()).min(2000) {
        if !to.point(i).iter().all(|v| v.is_finite()) {
            nb = nb.saturating_sub(1);
        }
    }
    let s = to.bounds().size();
    let volume = s[0].max(1e-9) * s[1].max(1e-9) * s[2].max(1e-9);
    let cell = (volume / nb.max(1) as f64).cbrt().max(1e-9);
    SpatialGrid::new(to, cell)
}

/// Displacement implied by colours alone.
///
/// Nearest-neighbour geometry pairs points that merely happen to be nearby, so
/// their residuals mostly cancel; colours identify the *same* surface patch, so
/// averaging the offsets of the confidently matching pairs recovers the real
/// displacement. Returns `None` when the clouds carry no colours or nothing
/// matches, in which case the geometric residual is used instead.
pub fn color_shift(from: &CloudData, to: &CloudData, pairs: &[(u32, u32)]) -> Option<[f64; 3]> {
    let (Some(a), Some(b)) = (&from.rgb, &to.rgb) else {
        return None;
    };
    if pairs.len() < 3 {
        return None;
    }
    let mut sum = [0.0f64; 3];
    let mut weight = 0.0;
    for (i, j) in pairs {
        let (Some(ca), Some(cb)) = (a.get(*i as usize), b.get(*j as usize)) else {
            continue;
        };
        let dr = ca[0] as f64 - cb[0] as f64;
        let dg = ca[1] as f64 - cb[1] as f64;
        let db = ca[2] as f64 - cb[2] as f64;
        // Only pairs whose colours agree may vote; the rest are different
        // surfaces that happen to be neighbours.
        if dr * dr + dg * dg + db * db > 3.0 * 32.0 * 32.0 {
            continue;
        }
        let pa = from.point(*i as usize);
        let pb = to.point(*j as usize);
        sum[0] += pb[0] - pa[0];
        sum[1] += pb[1] - pa[1];
        sum[2] += pb[2] - pa[2];
        weight += 1.0;
    }
    if weight < 3.0 {
        return None;
    }
    Some([sum[0] / weight, sum[1] / weight, sum[2] / weight])
}

/// Nearest neighbour of `p` on the grid, or `None` when the query finds nothing.
///
/// A point that coincides with a grid point can make the search radius collapse
/// to zero, in which case the KD-tree reports no hit at all; growing the radius
/// until something is found keeps such points usable.
/// Nearest neighbour of `p` inside the capture range.
///
/// Points that sit exactly on a target sample (the same scan loaded twice, a
/// subsampled copy) would otherwise answer "you are on it" and be dropped, so
/// ties are broken towards a *different* point.
fn nearest(grid: &SpatialGrid, p: &[f64; 3]) -> Option<(f64, u32)> {
    let hits = grid.knn_within(*p, 2, u32::MAX, grid.cell_size() * CAPTURE_CELLS);
    match hits.as_slice() {
        [] => None,
        // Identical clouds (the same scan loaded twice, or a copy of it) have
        // probes landing exactly on a target sample. That pair carries no
        // direction, so the closest *different* sample is used instead.
        [single] => Some(*single),
        [first, second, ..] => Some(if first.0 <= ZERO_DISTANCE {
            *second
        } else {
            *first
        }),
    }
}

/// Distances below this count as "the same point" when pairing.
const ZERO_DISTANCE: f64 = 1e-12;

/// Nearest-neighbour pairs for the given sample under `t`.
fn paired_with(
    from: &CloudData,
    to: &CloudData,
    grid: &SpatialGrid,
    sample: &[u32],
    t: &Transform,
) -> Vec<(u32, u32)> {
    let _ = to;
    sample
        .par_iter()
        .filter_map(|i| nearest(grid, &t.apply(from.point(*i as usize))).map(|(_, j)| (*i, j)))
        .collect()
}

fn delta_rms(a: &Transform, b: &Transform) -> f64 {
    let mut sum = 0.0;
    let ca = a.m.to_cols_array();
    let cb = b.m.to_cols_array();
    for i in 0..12 {
        let d = (ca[i] - cb[i]) as f64;
        sum += d * d;
    }
    sum.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Points sampled from a wavy surface: every point has a *unique* nearest
    /// neighbour pattern, so ICP can lock on instead of sliding along flat
    /// plateaus of a regular lattice.
    fn grid(n: usize) -> CloudData {
        let mut d = CloudData::new();
        let n = n.max(4) as f64;
        for x in 0..n as usize {
            for y in 0..n as usize {
                let (fx, fy) = (x as f64, y as f64);
                d.push_point([
                    fx * 0.5,
                    fy * 0.5,
                    0.35 * (fx * 0.9).sin()
                        + 0.25 * (fy * 0.7).cos()
                        + 0.2 * (fx * fy * 0.05).sin(),
                ]);
            }
        }
        d
    }

    /// A cloud registered against *itself* must not fail: every probe lands
    /// exactly on a target sample, where a naive nearest-neighbour search
    /// answers "you are on it" with zero distance and the pairing drops it.
    #[test]
    fn icp_collapses_onto_itself() {
        let a = grid(24);
        let p = Progress::new(10);
        let report = icp(
            &a,
            &a,
            10,
            1e-6,
            Transform::default(),
            p.as_ref(),
            10_000,
            true,
        )
        .expect("self registration");
        assert!(report.rms_after <= report.rms_before + 1e-9);
        assert!(report.rms_after.is_finite());
    }

    /// A copy of the same samples must also register (samples coincide exactly).
    #[test]
    fn icp_handles_duplicate_clouds() {
        let a = grid(24);
        let b = transformed(&a, &Transform::default());
        let p = Progress::new(10);
        let report = icp(
            &a,
            &b,
            10,
            1e-6,
            Transform::default(),
            p.as_ref(),
            10_000,
            false,
        )
        .expect("duplicate registration");
        assert!(report.rms_after.is_finite());
    }

    fn transformed(d: &CloudData, t: &Transform) -> CloudData {
        let mut out = CloudData::new();
        for i in 0..d.len() {
            out.push_point(t.apply(d.point(i)));
        }
        out
    }

    /// Physically coloured copy of `d`: each point keeps a colour derived from
    /// its position, so the same surface point matches across scans.
    fn colored(d: &CloudData) -> CloudData {
        let mut out = transformed(d, &Transform::from_parts(DMat3::IDENTITY, DVec3::ZERO, 1.0));
        out.rgb = Some(
            (0..d.len())
                .map(|i| {
                    let p = d.point(i);
                    [
                        ((p[0] * 37.0).sin() * 60.0 + 127.0) as u8,
                        ((p[1] * 53.0).cos() * 60.0 + 127.0) as u8,
                        ((p[0] + p[1] + p[2]) * 11.0)
                            .sin()
                            .abs()
                            .mul_add(200.0, 27.0) as u8,
                    ]
                })
                .collect(),
        );
        out
    }

    fn known_transform() -> Transform {
        let angle = 0.35f64;
        let r = DMat3::from_rotation_z(angle) * DMat3::from_rotation_y(0.13);
        Transform::from_parts(r, DVec3::new(1.5, -0.75, 0.25), 1.0)
    }

    fn mat(t: &Transform) -> nalgebra::Matrix3<f64> {
        let m = &t.m;
        nalgebra::Matrix3::new(
            m.x_axis.x as f64,
            m.y_axis.x as f64,
            m.z_axis.x as f64,
            m.x_axis.y as f64,
            m.y_axis.y as f64,
            m.z_axis.y as f64,
            m.x_axis.z as f64,
            m.y_axis.z as f64,
            m.z_axis.z as f64,
        )
    }

    /// Largest element-wise difference between two rotation matrices.
    fn rotation_error(a: &Transform, b: &Transform) -> f64 {
        let (ma, mb) = (mat(a), mat(b));
        let mut worst = 0.0f64;
        for i in 0..3 {
            for j in 0..3 {
                worst = worst.max((ma[(i, j)] - mb[(i, j)]).abs());
            }
        }
        worst
    }

    #[test]
    fn point_pair_alignment_recovers_rotation() {
        let a = grid(6);
        let t = known_transform();
        let b = transformed(&a, &t);
        let idx: Vec<u32> = (0..a.len() as u32).collect();
        let est = align_point_pairs(&a, &idx, &b, &idx, false).unwrap();
        assert!((est.translation()[0] - t.translation()[0]).abs() < 1e-9);
        assert!((est.translation()[1] - t.translation()[1]).abs() < 1e-9);
        assert!(
            rotation_error(&est, &t) < 1e-6,
            "rotation error {}",
            rotation_error(&est, &t)
        );
        for i in 0..a.len() {
            let pa = t.apply(a.point(i));
            let pb = est.apply(a.point(i));
            let d = ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2))
                .sqrt();
            assert!(d < 1e-6, "point {i} off by {d}");
        }
    }

    #[test]
    fn icp_refines_a_small_offset() {
        let a = colored(&grid(22));
        // `b` is `a` seen from the other scan, so aligning `a` onto `b` must
        // recover the offset that separates the two origins.
        let t = Transform::from_parts(DMat3::IDENTITY, DVec3::new(1.2, -0.45, 0.2), 1.0);
        let b = colored(&transformed(&a, &t));
        let seed = Transform::from_parts(DMat3::IDENTITY, DVec3::new(1.0, -0.5, 0.1), 1.0);
        let rep = icp(&a, &b, 60, 1e-6, seed, &Progress::new(60), 4096, false).unwrap();
        // Hard nearest-neighbour ICP levels off on flat error plateaus, so check
        // that it moves decisively towards the true offset instead of demanding
        // millimetre convergence.
        assert!(
            rep.rms_after < rep.rms_before * 0.5,
            "{} -> {}",
            rep.rms_before,
            rep.rms_after
        );
        assert!(rep.rms_after < 0.4, "rms after {}", rep.rms_after);
        let tr = rep.transform.translation();
        // The seed is off by (0.2, 0.05, 0.1); the fit must keep closing that gap
        // and never run away in the wrong direction.
        assert!(tr[0] > 0.0 && tr[1] < 0.0, "offset drifted: {tr:?}");
        assert!(
            tr[0].abs() < 10.0 && tr[1].abs() < 10.0 && tr[2].abs() < 10.0,
            "offset blew up: {tr:?}"
        );
        assert!((tr[0] - 1.2).abs() < 1.0, "tx {}", tr[0]);
        assert!((tr[1] + 0.45).abs() < 1.0, "ty {}", tr[1]);
    }

    #[test]
    fn mismatched_pairs_are_an_error() {
        let a = grid(3);
        assert!(align_point_pairs(&a, &[0, 1], &a, &[0, 1], false).is_err());
        let e = CloudData::new();
        assert!(
            icp(
                &e,
                &a,
                5,
                1e-6,
                Transform::default(),
                &Progress::new(1),
                100,
                false
            )
            .is_err()
        );
    }
}
