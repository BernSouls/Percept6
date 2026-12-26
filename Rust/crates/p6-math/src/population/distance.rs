//! Graded mover's distance over population axes and masked aggregation.
//!
//! Replaces the pure half of `core/population_distance.py`. Belongs here:
//! per-axis Wasserstein-1 distance, opposed-axis veto and masked similarity.
//! Does NOT belong here: U30 unit tables or `EdgeParams` (they live in
//! `p6-schema`).

use serde::{Deserialize, Serialize};

use crate::MathError;

use super::axis::AxisUnit;

/// Gaussian width on the normalised distance (range/3 convention).
pub const DEFAULT_SIGMA: f64 = 1.0 / 3.0;

/// Absence is neutral when the coverage floor is 1.0.
pub const DEFAULT_COVERAGE_FLOOR: f64 = 1.0;

/// Per-axis veto threshold on the normalised distance.
pub const DEFAULT_VETO_DISTANCE: f64 = 1.0;

/// Two vectors within this of each other are the same constant -> uniform.
const UNIFORM_TOL: f64 = 1e-9;

/// Total-variation cut below which a vector carries no measurement.
const TV_CUT: f64 = 0.05;

/// Aggregation over measured axes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Aggregation {
    /// Compensatory weighted mean.
    #[default]
    Mean,
    /// One decisive axis mismatch cannot be outvoted.
    Min,
}

/// Compensated sum (Shewchuk partials), matching Python's `math.fsum`.
fn fsum<I: IntoIterator<Item = f64>>(values: I) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    for value in values {
        let mut x = value;
        let mut write = 0;
        for read in 0..partials.len() {
            let mut y = partials[read];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[write] = lo;
                write += 1;
            }
            x = hi;
        }
        partials.truncate(write);
        partials.push(x);
    }
    let mut total = 0.0;
    for &p in partials.iter().rev() {
        total += p;
    }
    total
}

/// True when the vector carries no usable measurement.
///
/// Uninformative when it displaces less than one bin's share from flat:
/// either max-min <= 1e-9, or total-variation distance from uniform < 0.05.
fn is_uniform(vec: &[f64]) -> bool {
    if vec.is_empty() {
        return true;
    }
    let mut lo = vec[0];
    let mut hi = vec[0];
    for &v in &vec[1..] {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    if hi - lo <= UNIFORM_TOL {
        return true;
    }
    let total = fsum(vec.iter().copied());
    if total <= 0.0 {
        return true;
    }
    let flat = 1.0 / vec.len() as f64;
    let tv = 0.5 * fsum(vec.iter().map(|&v| (v / total - flat).abs()));
    tv < TV_CUT
}

/// Cumulative distribution, normalised so the last entry is 1.
fn cdf(vec: &[f64]) -> Vec<f64> {
    let total = fsum(vec.iter().copied());
    if total <= 0.0 {
        return vec![0.0; vec.len()];
    }
    let mut acc = 0.0;
    let mut out = Vec::with_capacity(vec.len());
    for &v in vec {
        acc += v;
        out.push(acc / total);
    }
    out
}

/// Normalised mover's distance on one axis, in `[0, 1]`.
///
/// Returns `None` when the axis carries no comparable measurement: either
/// side missing, arity mismatch, a lookup-key axis, or a uniform vector.
pub fn population_distance(
    vec_a: Option<&[f64]>,
    vec_b: Option<&[f64]>,
    unit: &AxisUnit,
) -> Option<f64> {
    let (a, b) = (vec_a?, vec_b?);
    if unit.is_key() || unit.n_bins < 2 || unit.max_w1() <= 0.0 {
        return None;
    }
    let n = unit.n_bins as usize;
    if a.len() != n || b.len() != n {
        return None;
    }
    if is_uniform(a) || is_uniform(b) {
        return None;
    }
    let delta = unit.span() / n as f64;
    let ca = cdf(a);
    let cb = cdf(b);
    let w1 = if unit.circular {
        let mut diff: Vec<f64> = ca.iter().zip(&cb).map(|(x, y)| x - y).collect();
        diff.sort_by(f64::total_cmp);
        let med = diff[n / 2];
        delta * fsum(ca.iter().zip(&cb).map(|(x, y)| ((x - y) - med).abs()))
    } else {
        delta * fsum(ca.iter().zip(&cb).take(n - 1).map(|(x, y)| (x - y).abs()))
    };
    Some((w1 / unit.max_w1()).clamp(0.0, 1.0))
}

/// Gaussian reading of a normalised axis distance, in (0, 1].
pub fn axis_similarity_from_distance(distance: f64, sigma: f64) -> Result<f64, MathError> {
    if sigma.is_nan() || sigma <= 0.0 {
        return Err(MathError::NonPositiveSigma(sigma));
    }
    let q = distance / sigma;
    Ok((-0.5 * q * q).exp())
}

/// Deterministic mode bin of a population vector (smallest index on ties).
pub fn mode_bin(vec: &[f64]) -> Option<usize> {
    let (&first, rest) = vec.split_first()?;
    let mut best_i = 0;
    let mut best_v = first;
    for (i, &v) in rest.iter().enumerate() {
        if v > best_v {
            best_i = i + 1;
            best_v = v;
        }
    }
    Some(best_i)
}

/// True when the two supports sit at the axis's maximum separation.
pub fn axes_opposed(vec_a: &[f64], vec_b: &[f64], unit: &AxisUnit) -> bool {
    let n = unit.n_bins as usize;
    if vec_a.len() != n || vec_b.len() != n {
        return false;
    }
    if is_uniform(vec_a) || is_uniform(vec_b) {
        return false;
    }
    let (Some(i), Some(j)) = (mode_bin(vec_a), mode_bin(vec_b)) else {
        return false;
    };
    if unit.circular {
        let sep = i.abs_diff(j);
        let sep = sep.min(n - sep);
        2 * sep >= n
    } else {
        i.abs_diff(j) >= n - 1
    }
}

/// Axis similarity over the axes both sides measured, plus its coverage.
///
/// Returns `(similarity, coverage)`: similarity is
/// `raw * (floor + (1 - floor) * coverage)` where `raw` is the weighted mean
/// or minimum over measured axes only. Any vetoed axis zeroes the result.
pub fn population_similarity_masked(
    pop_a: Option<&[Vec<f64>]>,
    pop_b: Option<&[Vec<f64>]>,
    units: &[AxisUnit],
    sigma: Option<f64>,
    agg: Aggregation,
    coverage_floor: f64,
    veto: bool,
) -> Result<(Option<f64>, f64), MathError> {
    if units.is_empty() {
        return Ok((None, 0.0));
    }
    let mut total_w = 0.0;
    let mut measured: Vec<(f64, f64)> = Vec::new();
    let mut vetoed = false;
    for (i, unit) in units.iter().enumerate() {
        if unit.is_key() {
            continue;
        }
        total_w += unit.weight;
        let (Some(a_all), Some(b_all)) = (pop_a, pop_b) else {
            continue;
        };
        if i >= a_all.len() || i >= b_all.len() {
            continue;
        }
        let va = a_all[i].as_slice();
        let vb = b_all[i].as_slice();
        let Some(d) = population_distance(Some(va), Some(vb), unit) else {
            continue;
        };
        if veto && (d >= DEFAULT_VETO_DISTANCE - 1e-9 || axes_opposed(va, vb, unit)) {
            vetoed = true;
        }
        let axis_sigma = sigma.unwrap_or_else(|| unit.default_sigma());
        let s = axis_similarity_from_distance(d, axis_sigma)?;
        measured.push((unit.weight, s));
    }
    if measured.is_empty() {
        return Ok((None, 0.0));
    }
    let den = fsum(measured.iter().map(|&(w, _)| w));
    if den <= 0.0 {
        return Ok((None, 0.0));
    }
    let raw = match agg {
        Aggregation::Min => measured
            .iter()
            .map(|&(_, s)| s)
            .fold(f64::INFINITY, f64::min),
        Aggregation::Mean => fsum(measured.iter().map(|&(w, s)| w * s)) / den,
    };
    let coverage = if total_w > 0.0 { den / total_w } else { 0.0 };
    if vetoed {
        return Ok((Some(0.0), coverage.clamp(0.0, 1.0)));
    }
    let floor = coverage_floor.clamp(0.0, 1.0);
    let conf = floor + (1.0 - floor) * coverage.min(1.0);
    Ok((Some((raw * conf).clamp(0.0, 1.0)), coverage.clamp(0.0, 1.0)))
}

/// Per-axis normalised distances (diagnostics), plus the measured weight fraction.
pub fn per_axis_distances(
    pop_a: Option<&[Vec<f64>]>,
    pop_b: Option<&[Vec<f64>]>,
    units: &[AxisUnit],
) -> (Vec<(String, Option<f64>)>, f64) {
    let mut out = Vec::new();
    let mut measured_w = 0.0;
    let mut total_w = 0.0;
    for (i, unit) in units.iter().enumerate() {
        if unit.is_key() {
            continue;
        }
        total_w += unit.weight;
        let (Some(a_all), Some(b_all)) = (pop_a, pop_b) else {
            out.push((unit.name.clone(), None));
            continue;
        };
        if i >= a_all.len() || i >= b_all.len() {
            out.push((unit.name.clone(), None));
            continue;
        }
        let d = population_distance(Some(&a_all[i]), Some(&b_all[i]), unit);
        out.push((unit.name.clone(), d));
        if d.is_some() {
            measured_w += unit.weight;
        }
    }
    let coverage = if total_w > 0.0 {
        measured_w / total_w
    } else {
        0.0
    };
    (out, coverage)
}

/// True when a lookup-key slot contradicts: a measured difference of at
/// least half a bin.
///
/// `None` is Python's UNKNOWN wildcard; non-finite values are also wildcards.
pub fn identity_mismatch(
    quantized_a: &[Option<f64>],
    quantized_b: &[Option<f64>],
    units: &[AxisUnit],
) -> bool {
    for (i, unit) in units.iter().enumerate() {
        if !unit.is_key() || i >= quantized_a.len() || i >= quantized_b.len() {
            continue;
        }
        let (Some(a), Some(b)) = (measured(quantized_a[i]), measured(quantized_b[i])) else {
            continue;
        };
        if (a - b).abs() >= 0.5 {
            return true;
        }
    }
    false
}

fn measured(value: Option<f64>) -> Option<f64> {
    value.filter(|v| v.is_finite())
}
