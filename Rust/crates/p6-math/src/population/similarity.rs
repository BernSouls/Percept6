//! Chance-corrected population overlap, aggregation and the overlap matrix.
//!
//! Replaces the similarity half of `core/population.py`. Belongs here:
//! centred cosine, measured-axis aggregation and batch overlap. Does NOT
//! belong here: mover's distance (see `distance.rs`) or axis declarations.

use crate::MathError;

use super::axis::PopAxis;

/// Centred vector and its sum of squares, in element order.
fn centered_form(vec: &[f64]) -> (Vec<f64>, f64) {
    let n = vec.len();
    if n == 0 {
        return (Vec::new(), 0.0);
    }
    let mean = vec.iter().sum::<f64>() / n as f64;
    let mut out = Vec::with_capacity(n);
    let mut ss = 0.0;
    for &x in vec {
        let d = x - mean;
        out.push(d);
        ss += d * d;
    }
    (out, ss)
}

/// Pearson correlation of two activity vectors (chance correction against the
/// uniform null). Returns 0.0 on a length mismatch or when either vector has
/// no variance (`sum of squares <= 1e-18`).
pub fn centered_cosine(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    if n == 0 || b.len() != n {
        return 0.0;
    }
    let (ca, va) = centered_form(a);
    if va <= 1e-18 {
        return 0.0;
    }
    let (cb, vb) = centered_form(b);
    if vb <= 1e-18 {
        return 0.0;
    }
    let mut num = 0.0;
    for (dx, dy) in ca.iter().zip(&cb) {
        num += dx * dy;
    }
    (num / (va * vb).sqrt()).clamp(-1.0, 1.0)
}

/// True when the activity vector has any shape (non-zero centred variance).
pub fn informative(vec: &[f64]) -> bool {
    if vec.is_empty() {
        return false;
    }
    let mean = vec.iter().sum::<f64>() / vec.len() as f64;
    vec.iter().any(|&x| {
        let d = x - mean;
        d > 1e-12 || d < -1e-12
    })
}

/// Chance-corrected overlap of one axis, or `None` when the axis is unmeasured.
pub fn axis_similarity_measured(a: &[f64], b: &[f64]) -> Option<f64> {
    if !informative(a) || !informative(b) {
        return None;
    }
    if a == b {
        return Some(1.0);
    }
    let c = centered_cosine(a, b);
    Some(if c > 0.0 { c } else { 0.0 })
}

/// Scalar view of `axis_similarity_measured`: an unmeasured axis reads 0.0.
pub fn axis_similarity(a: &[f64], b: &[f64]) -> f64 {
    axis_similarity_measured(a, b).unwrap_or(0.0)
}

/// `(similarity or None, coverage)` over the axes both sides measured.
///
/// `None` similarity means no axis was measured on both sides. A layout
/// mismatch returns `(Some(0.0), 0.0)`: "not comparable", which callers read
/// as a fallback to bins.
pub fn population_similarity_measured(
    pop_a: &[Vec<f64>],
    pop_b: &[Vec<f64>],
    axes: &[PopAxis],
) -> (Option<f64>, f64) {
    if pop_a.len() != pop_b.len() || pop_a.len() != axes.len() {
        return (Some(0.0), 0.0);
    }
    let mut total = 0.0;
    let mut wsum = 0.0;
    let mut wall = 0.0;
    for ((axis, va), vb) in axes.iter().zip(pop_a).zip(pop_b) {
        if va.len() != axis.n_bins as usize || vb.len() != axis.n_bins as usize {
            return (Some(0.0), 0.0);
        }
        let w = axis.weight;
        wall += w;
        let Some(got) = axis_similarity_measured(va, vb) else {
            continue;
        };
        total += w * got;
        wsum += w;
    }
    if wall <= 0.0 {
        return (Some(0.0), 0.0);
    }
    if wsum <= 0.0 {
        return (None, 0.0);
    }
    (Some(total / wsum), wsum / wall)
}

/// Weighted mean of per-axis overlaps over the measured axes (or `None`).
pub fn population_similarity(
    pop_a: &[Vec<f64>],
    pop_b: &[Vec<f64>],
    axes: &[PopAxis],
) -> Option<f64> {
    population_similarity_measured(pop_a, pop_b, axes).0
}

/// Overlap over the axes both sides actually carry, skipping axes a side
/// lacks and axes either side left flat.
pub fn aligned_population_similarity(
    pop_a: &[Vec<f64>],
    pop_b: &[Vec<f64>],
    axes: &[PopAxis],
) -> Option<f64> {
    if pop_a.is_empty() || pop_b.is_empty() || axes.is_empty() {
        return Some(0.0);
    }
    let mut total = 0.0;
    let mut wsum = 0.0;
    let mut n = 0usize;
    for (i, axis) in axes.iter().enumerate() {
        if i >= pop_a.len() || i >= pop_b.len() {
            continue;
        }
        let (va, vb) = (&pop_a[i], &pop_b[i]);
        if va.len() != axis.n_bins as usize || vb.len() != axis.n_bins as usize {
            continue;
        }
        n += 1;
        let Some(got) = axis_similarity_measured(va, vb) else {
            continue;
        };
        total += axis.weight * got;
        wsum += axis.weight;
    }
    if n == 0 {
        return Some(0.0);
    }
    if wsum <= 0.0 {
        return None;
    }
    Some(total / wsum)
}

/// Contract check: one vector per axis, each of length `n_bins`, finite and >= 0.
pub fn validate_population(pop: &[Vec<f64>], axes: &[PopAxis]) -> Result<(), MathError> {
    if pop.len() != axes.len() {
        return Err(MathError::PopulationArity {
            got: pop.len(),
            expected: axes.len(),
        });
    }
    for (axis, v) in axes.iter().zip(pop) {
        if v.len() != axis.n_bins as usize {
            return Err(MathError::VectorLength {
                axis: axis.name.clone(),
                got: v.len(),
                expected: axis.n_bins as usize,
            });
        }
        if v.iter().any(|&a| !a.is_finite() || a < 0.0) {
            return Err(MathError::InvalidActivity {
                axis: axis.name.clone(),
            });
        }
    }
    Ok(())
}

/// The matrix form of the same reading, for every pair of populations.
///
/// Returns an `na x nb` matrix in `[0, 1]`. A cell with no measured axis reads
/// 0.0; a ragged or missing axis layout returns a zero matrix.
pub fn population_overlap_matrix(
    pop_a: &[Vec<Vec<f64>>],
    pop_b: &[Vec<Vec<f64>>],
    axes: &[PopAxis],
) -> Vec<Vec<f64>> {
    let na = pop_a.len();
    let nb = pop_b.len();
    let zeros = || vec![vec![0.0; nb]; na];
    if na == 0 || nb == 0 {
        return zeros();
    }
    let mut total = vec![vec![0.0; nb]; na];
    let mut wsum = vec![vec![0.0; nb]; na];
    for (k, axis) in axes.iter().enumerate() {
        let Some(rows_a) = axis_rows(pop_a, k) else {
            return zeros();
        };
        let Some(rows_b) = axis_rows(pop_b, k) else {
            return zeros();
        };
        if rows_a[0].len() != rows_b[0].len() {
            return zeros();
        }
        let centered_a: Vec<(Vec<f64>, f64, bool)> =
            rows_a.iter().map(|row| centered_row(row)).collect();
        let centered_b: Vec<(Vec<f64>, f64, bool)> =
            rows_b.iter().map(|row| centered_row(row)).collect();
        let w = axis.weight;
        for i in 0..na {
            for j in 0..nb {
                let (row_a, ss_a, info_a) = &centered_a[i];
                let (row_b, ss_b, info_b) = &centered_b[j];
                let den = (ss_a * ss_b).sqrt();
                let mut num = 0.0;
                for (x, y) in row_a.iter().zip(row_b) {
                    num += x * y;
                }
                let cos = if den > 1e-18 {
                    (num / den).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                if *info_a && *info_b {
                    total[i][j] += w * cos.max(0.0);
                    wsum[i][j] += w;
                }
            }
        }
    }
    let mut out = zeros();
    for i in 0..na {
        for j in 0..nb {
            out[i][j] = if wsum[i][j] > 0.0 {
                (total[i][j] / wsum[i][j]).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
    }
    out
}

fn axis_rows(pops: &[Vec<Vec<f64>>], k: usize) -> Option<Vec<&[f64]>> {
    let mut rows = Vec::with_capacity(pops.len());
    for pop in pops {
        rows.push(pop.get(k)?.as_slice());
    }
    let width = rows.first()?.len();
    if rows.iter().any(|row| row.len() != width) {
        return None;
    }
    Some(rows)
}

fn centered_row(row: &[f64]) -> (Vec<f64>, f64, bool) {
    if row.is_empty() {
        return (Vec::new(), 0.0, false);
    }
    let mean = row.iter().sum::<f64>() / row.len() as f64;
    let mut centered = Vec::with_capacity(row.len());
    let mut ss = 0.0;
    let mut has_shape = false;
    for &x in row {
        let d = x - mean;
        centered.push(d);
        ss += d * d;
        if d > 1e-12 || d < -1e-12 {
            has_shape = true;
        }
    }
    (centered, ss, has_shape)
}
