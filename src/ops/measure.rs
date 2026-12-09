//! Measurement helpers: distances, polylines, angles and picked point records.

/// A picked point with every attribute the inspector can show.
#[derive(Clone, Debug)]
pub struct PickedPoint {
    pub cloud: u64,
    pub index: u32,
    pub position: [f64; 3],
    pub rgb: Option<[u8; 3]>,
    pub intensity: Option<f32>,
    pub classification: Option<u8>,
    pub scalar: Option<(String, f32)>,
    pub gps_time: Option<f64>,
}

impl PickedPoint {
    pub fn label(&self) -> String {
        format!(
            "({:.4}, {:.4}, {:.4})",
            self.position[0], self.position[1], self.position[2]
        )
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// Straight line distance and the axis deltas.
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub from: [f64; 3],
    pub to: [f64; 3],
    pub length: f64,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
}

impl Segment {
    pub fn new(from: [f64; 3], to: [f64; 3]) -> Self {
        let d = sub(to, from);
        Self {
            from,
            to,
            length: norm(d),
            dx: d[0],
            dy: d[1],
            dz: d[2],
        }
    }

    pub fn summary(&self) -> String {
        format!(
            "Distance {:.6} m  (dX {:.6}, dY {:.6}, dZ {:.6})",
            self.length, self.dx, self.dy, self.dz
        )
    }
}

/// 3-point angle with the vertex in the middle.
#[derive(Clone, Copy, Debug)]
pub struct Angle {
    pub a: [f64; 3],
    pub vertex: [f64; 3],
    pub b: [f64; 3],
    pub degrees: f64,
    /// Twice the triangle area, useful as a sanity check.
    pub area: f64,
}

impl Angle {
    pub fn new(a: [f64; 3], vertex: [f64; 3], b: [f64; 3]) -> Self {
        let u = sub(a, vertex);
        let v = sub(b, vertex);
        let lu = norm(u);
        let lv = norm(v);
        let degrees = if lu < 1e-12 || lv < 1e-12 {
            f64::NAN
        } else {
            (dot(u, v) / (lu * lv)).clamp(-1.0, 1.0).acos().to_degrees()
        };
        let c = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        Self {
            a,
            vertex,
            b,
            degrees,
            area: norm(c) * 0.5,
        }
    }

    pub fn summary(&self) -> String {
        format!("Angle {:.4} deg", self.degrees)
    }
}

/// Total length and per-segment lengths of a polyline.
#[derive(Clone, Debug, Default)]
pub struct Polyline {
    pub points: Vec<[f64; 3]>,
}

impl Polyline {
    pub fn push(&mut self, p: [f64; 3]) {
        self.points.push(p);
    }

    pub fn pop(&mut self) {
        let _ = self.points.pop();
    }

    pub fn segments(&self) -> Vec<Segment> {
        self.points
            .windows(2)
            .map(|w| Segment::new(w[0], w[1]))
            .collect()
    }

    pub fn length(&self) -> f64 {
        self.segments().iter().map(|s| s.length).sum()
    }

    pub fn closed_length(&self) -> f64 {
        if self.points.len() < 3 {
            return self.length();
        }
        self.length() + Segment::new(self.points[self.points.len() - 1], self.points[0]).length
    }

    pub fn summary(&self) -> String {
        format!(
            "Polyline: {} vertices, length {:.6} m (closed {:.6} m)",
            self.points.len(),
            self.length(),
            self.closed_length()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_deltas() {
        let s = Segment::new([1.0, 2.0, 3.0], [4.0, 6.0, 3.0]);
        assert!((s.length - 5.0).abs() < 1e-12);
        assert!((s.dx - 3.0).abs() < 1e-12);
        assert!((s.dy - 4.0).abs() < 1e-12);
        assert_eq!(s.dz, 0.0);
    }

    #[test]
    fn right_angle_is_ninety() {
        let a = Angle::new([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert!((a.degrees - 90.0).abs() < 1e-9);
        assert!((a.area - 0.5).abs() < 1e-12);
    }

    #[test]
    fn degenerate_angle_is_nan() {
        let a = Angle::new([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        assert!(a.degrees.is_nan());
    }

    #[test]
    fn polyline_lengths() {
        let mut p = Polyline::default();
        p.push([0.0, 0.0, 0.0]);
        p.push([1.0, 0.0, 0.0]);
        p.push([1.0, 1.0, 0.0]);
        assert!((p.length() - 2.0).abs() < 1e-12);
        assert!((p.closed_length() - 2.0 - 2.0f64.sqrt()).abs() < 1e-12);
    }
}
