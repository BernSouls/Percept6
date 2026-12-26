//! Uniform-grid spatial hash, box tests, polyline tangents and distances.
//!
//! Replaces the pure half of `core/spatial.py` without numpy or scipy. The
//! image operations (`normalize_2d`, `build_pyramid`) are feature-layer
//! filters and do not belong here.

use std::collections::BTreeMap;

/// A 2-D point.
pub type Point = [f64; 2];

/// Uniform grid over 2-D anchor positions with deterministic iteration.
///
/// Cells are keyed by integer grid coordinates. Within a cell, entries are
/// sorted by the canonical little-endian encoding of the anchor ID, which
/// matches the Python `serialize_value(anchor)` order for integer anchors.
#[derive(Debug, Clone)]
pub struct SpatialHash {
    cell_size: f64,
    cells: BTreeMap<(i64, i64), Vec<(u64, Point)>>,
}

impl SpatialHash {
    /// Build from `(anchor_id, position)` pairs.
    pub fn new(positions: impl IntoIterator<Item = (u64, Point)>, cell_size: f64) -> Self {
        let cell_size = cell_size.max(1e-9);
        let mut cells: BTreeMap<(i64, i64), Vec<(u64, Point)>> = BTreeMap::new();
        for (anchor, pos) in positions {
            let ci = (pos[0] / cell_size).floor() as i64;
            let cj = (pos[1] / cell_size).floor() as i64;
            cells.entry((ci, cj)).or_default().push((anchor, pos));
        }
        for bucket in cells.values_mut() {
            bucket.sort_by_key(|(anchor, _)| anchor.to_le_bytes());
        }
        Self { cell_size, cells }
    }

    /// Effective cell size (floored at 1e-9).
    pub fn cell_size(&self) -> f64 {
        self.cell_size
    }

    /// Anchors within `radius` of `pos` (inclusive), in deterministic order.
    pub fn neighbors(&self, pos: Point, radius: f64) -> Vec<(u64, Point)> {
        let r_cells = (radius / self.cell_size).ceil() as i64 + 1;
        let ci = (pos[0] / self.cell_size).floor() as i64;
        let cj = (pos[1] / self.cell_size).floor() as i64;
        let r2 = radius * radius;
        let mut out = Vec::new();
        for di in -r_cells..=r_cells {
            for dj in -r_cells..=r_cells {
                if let Some(bucket) = self.cells.get(&(ci + di, cj + dj)) {
                    for &(anchor, p) in bucket {
                        let dx = p[0] - pos[0];
                        let dy = p[1] - pos[1];
                        if dx * dx + dy * dy <= r2 {
                            out.push((anchor, p));
                        }
                    }
                }
            }
        }
        out
    }
}

/// True if `anchor_pos` lies inside any `[x0, y0, x1, y1]` box (inclusive).
/// An empty box list accepts every position.
pub fn anchor_in_boxes(anchor_pos: Point, boxes: &[[f64; 4]]) -> bool {
    if boxes.is_empty() {
        return true;
    }
    let [x, y] = anchor_pos;
    boxes
        .iter()
        .any(|[x0, y0, x1, y1]| *x0 <= x && x <= *x1 && *y0 <= y && y <= *y1)
}

/// Local tangent at one end of an ordered polyline.
///
/// Returns 0.0 for a polyline with fewer than two points. The angle follows
/// the Python convention `atan2(dx, dy)`.
pub fn tangent_at(polyline: &[Point], at_start: bool, span: usize) -> f64 {
    let n = polyline.len();
    if n < 2 {
        return 0.0;
    }
    let span = span.max(1).min(n - 1);
    let (p1, p2) = if at_start {
        (polyline[0], polyline[span])
    } else {
        (polyline[n - 1 - span], polyline[n - 1])
    };
    (p2[0] - p1[0]).atan2(p2[1] - p1[1])
}

/// Euclidean distance over at most three dimensions.
pub fn pos_dist(a: &[f64], b: &[f64]) -> f64 {
    let dims = a.len().min(b.len()).min(3);
    let mut total = 0.0;
    for i in 0..dims {
        let d = a[i] - b[i];
        total += d * d;
    }
    total.sqrt()
}
