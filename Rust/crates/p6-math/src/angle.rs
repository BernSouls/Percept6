//! Axial angle helpers and orientation conventions.
//!
//! Extracted from `core/quantize.py` and the bottom of `core/slots.py`.
//! Belongs here: angle arithmetic. Does NOT belong here: quantizers, slot
//! layouts or any detection-dependent rule.

use std::f64::consts::PI;

use crate::MathError;

/// Undirected (axial) angle difference in [0, pi/2].
pub fn axial_difference(a: f64, b: f64) -> f64 {
    let d = (a - b).abs() % PI;
    d.min(PI - d)
}

/// Bar tangent for a Gabor orientation, wrapped to [0, pi).
///
/// The bank theta IS the bar tangent in image coordinates; the old +pi/2
/// rotation was a 90-degree error, so this is the identity modulo pi.
pub fn carrier_to_tangent(theta_rad: f64) -> f64 {
    theta_rad.rem_euclid(PI)
}

/// Map a bank theta index to its signature bin: floor(it * n_theta / nt).
///
/// Returns an error when `nt` is zero (Python raised ZeroDivisionError).
pub fn theta_to_bin(it: u32, nt: u32, n_theta: u32) -> Result<f64, MathError> {
    if nt == 0 {
        return Err(MathError::ZeroDivisor);
    }
    Ok(((u64::from(it) * u64::from(n_theta)) / u64::from(nt)) as f64)
}
