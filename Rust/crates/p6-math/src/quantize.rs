//! Deterministic quantizers from `core/quantize.py`.
//!
//! Belongs here: value -> bin index with explicit range checks. Does NOT
//! belong here: slot layouts, axis declarations or similarity rules.

use crate::MathError;

/// Generic cap for signature quantization.
pub const MAX_BINS: u32 = 20;

/// Quantize `value` into `[0, n_bins - 1]` over `[lo, hi]`.
///
/// Bin `k` holds `value` in `[lo + k*(hi-lo)/n_bins, lo + (k+1)*(hi-lo)/n_bins)`.
/// Non-finite values, zero bins and an empty (or reversed) range are errors.
pub fn q_linear(value: f64, n_bins: u32, lo: f64, hi: f64) -> Result<u32, MathError> {
    if n_bins == 0 {
        return Err(MathError::ZeroBins);
    }
    if !value.is_finite() {
        return Err(MathError::NonFiniteQuantize(value));
    }
    if hi.is_nan() || lo.is_nan() || hi <= lo {
        return Err(MathError::InvalidRange { lo, hi });
    }
    let v = value.clamp(lo, hi);
    let norm = (v - lo) / (hi - lo);
    let q = (norm * f64::from(n_bins)).floor();
    Ok(q.clamp(0.0, f64::from(n_bins - 1)) as u32)
}

/// Quantize a non-negative scalar into `[0, max_bins]` by `floor(value / step)`.
pub fn q_unsigned(value: f64, step: f64, max_bins: u32) -> Result<u32, MathError> {
    if step.is_nan() || step <= 0.0 {
        return Err(MathError::NonPositiveStep(step));
    }
    if !value.is_finite() {
        return Err(MathError::NonFiniteQuantize(value));
    }
    let v = value.max(0.0);
    let q = (v / step).floor();
    if q > f64::from(max_bins) {
        return Ok(max_bins);
    }
    Ok(q as u32)
}

/// Quantize a signed value in `[-1, 1]` into `[0, max_bins - 1]`.
/// Values outside `[-1, 1]` are clamped.
pub fn q_signed(value: f64, max_bins: u32) -> Result<u32, MathError> {
    if !value.is_finite() {
        return Err(MathError::NonFiniteQuantize(value));
    }
    if max_bins == 0 {
        return Err(MathError::ZeroBins);
    }
    let v = value.clamp(-1.0, 1.0);
    let norm = (v + 1.0) * 0.5;
    let q = (norm * f64::from(max_bins)).floor();
    if q >= f64::from(max_bins) {
        return Ok(max_bins - 1);
    }
    Ok(q as u32)
}

/// `q_linear` with an explicit clamp to `[lo, hi]` first (half-open range).
pub fn q_linear_safe(v: f64, n_bins: u32, lo: f64, hi: f64) -> Result<u32, MathError> {
    let clamped = if hi > lo { v.clamp(lo, hi) } else { v };
    q_linear(clamped, n_bins, lo, hi)
}
