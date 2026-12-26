//! Tuning-curve profiles, mixture merging and centre recovery.
//!
//! Replaces the curve half of `core/population.py`. Belongs here: bump shapes
//! and distribution merging. Does NOT belong here: similarity or distance.

use std::f64::consts::TAU;

use crate::MathError;

use super::axis::PopAxis;

/// Wrapped distance in bins (`abs(d)`, wrapped on a circular axis).
fn wrapped_bin_distance(d: f64, n_bins: u32, circular: bool) -> f64 {
    let mut d = d.abs();
    if circular && n_bins > 0 {
        let n = f64::from(n_bins);
        d %= n;
        d = d.min(n - d);
    }
    d
}

/// Normalised tuning bump centred at `center_bins` (a continuous bin index).
///
/// Circular axes wrap. Returns an L1-normalised vector of length `n_bins`.
pub fn soft_bump_bins(center_bins: f64, axis: &PopAxis) -> Vec<f64> {
    let n = axis.n_bins as usize;
    let s = axis.sigma_bins;
    let mut act = Vec::with_capacity(n);
    let mut total = 0.0;
    for j in 0..n {
        let d = wrapped_bin_distance(j as f64 - center_bins, axis.n_bins, axis.circular);
        let q = d / s;
        let a = (-0.5 * q * q).exp();
        act.push(a);
        total += a;
    }
    if total <= 0.0 {
        return vec![1.0 / n as f64; n];
    }
    act.iter().map(|a| a / total).collect()
}

/// Tuning bump for a continuous value in `[lo, hi]`.
///
/// A linear axis maps its span onto `n - 1`, so `hi` centres on the last
/// neuron; a circular axis maps onto `n`.
pub fn soft_bump_from_value(value: f64, lo: f64, hi: f64, axis: &PopAxis) -> Vec<f64> {
    let span = hi - lo;
    let center = if span <= 0.0 {
        0.0
    } else {
        let mut v = value;
        if !axis.circular {
            v = v.clamp(lo, hi);
        }
        let n = if axis.circular {
            f64::from(axis.n_bins)
        } else {
            f64::from(axis.n_bins.saturating_sub(1))
        };
        (v - lo) / span * n
    };
    soft_bump_bins(center, axis)
}

/// Continuous bin position a tuning bump is centred at (inverse of `soft_bump_bins`).
///
/// Circular axes use the circular mean. A wrong vector length is an error
/// (Python silently returned 0.0).
pub fn population_centre_bins(vec: &[f64], axis: &PopAxis) -> Result<f64, MathError> {
    let n = axis.n_bins as usize;
    if vec.len() != n {
        return Err(MathError::VectorLength {
            axis: axis.name.clone(),
            got: vec.len(),
            expected: n,
        });
    }
    if n == 0 {
        return Ok(0.0);
    }
    if axis.circular {
        let mut s = 0.0;
        let mut c = 0.0;
        for (j, &a) in vec.iter().enumerate() {
            let ang = TAU * j as f64 / n as f64;
            s += a * ang.sin();
            c += a * ang.cos();
        }
        if s.abs() < 1e-15 && c.abs() < 1e-15 {
            return Ok(0.0);
        }
        let frac = (s.atan2(c) / TAU).rem_euclid(1.0);
        Ok(frac * n as f64)
    } else {
        let mut total = 0.0;
        let mut acc = 0.0;
        for (j, &a) in vec.iter().enumerate() {
            acc += j as f64 * a;
            total += a;
        }
        if total <= 0.0 {
            return Ok(0.0);
        }
        Ok(acc / total)
    }
}

/// Merge two member populations into a cluster centroid.
///
/// Each axis's vectors are averaged with weights `(n_a, n_b)` and
/// L1-renormalised. The more-populated side is returned unchanged when
/// layouts disagree, so a merge never destroys evidence.
pub fn merge_populations(
    pop_a: &[Vec<f64>],
    n_a: f64,
    pop_b: &[Vec<f64>],
    n_b: f64,
    axes: &[PopAxis],
) -> Vec<Vec<f64>> {
    if pop_a.is_empty() {
        return pop_b.to_vec();
    }
    if pop_b.is_empty() {
        return pop_a.to_vec();
    }
    if pop_a.len() != pop_b.len() || pop_a.len() != axes.len() {
        return if n_a >= n_b {
            pop_a.to_vec()
        } else {
            pop_b.to_vec()
        };
    }
    let wa = if n_a > 0.0 { n_a } else { 1.0 };
    let wb = if n_b > 0.0 { n_b } else { 1.0 };
    let wsum = wa + wb;
    let mut out = Vec::with_capacity(axes.len());
    for (va, vb) in pop_a.iter().zip(pop_b) {
        if va.len() != vb.len() {
            out.push(if n_a >= n_b { va.clone() } else { vb.clone() });
            continue;
        }
        let mut merged: Vec<f64> = va
            .iter()
            .zip(vb)
            .map(|(a, b)| (wa * a + wb * b) / wsum)
            .collect();
        let total: f64 = merged.iter().sum();
        if total > 0.0 {
            for m in &mut merged {
                *m /= total;
            }
        }
        out.push(merged);
    }
    out
}

/// Normalised sum of member bumps (a break-stable ensemble distribution).
///
/// `weights` defaults to uniform; a weight count that differs from the centre
/// count is an error (Python silently truncated the shorter list).
pub fn mixture_bins(
    centers: &[f64],
    axis: &PopAxis,
    weights: Option<&[f64]>,
) -> Result<Vec<f64>, MathError> {
    let n = axis.n_bins as usize;
    let uniform = vec![1.0 / n as f64; n];
    if centers.is_empty() {
        return Ok(uniform);
    }
    if let Some(ws) = weights {
        if ws.len() != centers.len() {
            return Err(MathError::WeightLengthMismatch {
                centers: centers.len(),
                weights: ws.len(),
            });
        }
    }
    let mut acc = vec![0.0; n];
    for (index, &center) in centers.iter().enumerate() {
        let weight = weights.map_or(1.0, |ws| ws[index]);
        let bump = soft_bump_bins(center, axis);
        for (slot, b) in acc.iter_mut().zip(&bump) {
            *slot += weight * b;
        }
    }
    let total: f64 = acc.iter().sum();
    if total <= 0.0 {
        return Ok(uniform);
    }
    Ok(acc.into_iter().map(|a| a / total).collect())
}
