//! Layer 2: pure math.
//!
//! Hash-stable serialization, quantizers, angle helpers, spatial hashing and
//! graded population coding. This layer knows nothing about cats, edges,
//! lenses, images or I/O, and it does not depend on `p6-core` or any file.
//! Every function is deterministic and free of global state.

pub mod angle;
pub mod assignment;
pub mod hash;
pub mod population;
pub mod quantize;
pub mod spatial;

use thiserror::Error;

/// Errors for invalid numeric or structural inputs.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum MathError {
    #[error("cannot serialize non-finite float: {0}")]
    NonFiniteFloat(f64),
    #[error("float out of 64-bit serialization range: {0}")]
    FloatOutOfRange(f64),
    #[error("cannot quantize non-finite value: {0}")]
    NonFiniteQuantize(f64),
    #[error("n_bins must be positive")]
    ZeroBins,
    #[error("hi must be > lo, got lo={lo}, hi={hi}")]
    InvalidRange { lo: f64, hi: f64 },
    #[error("quantize step must be positive, got {0}")]
    NonPositiveStep(f64),
    #[error("sigma must be > 0, got {0}")]
    NonPositiveSigma(f64),
    #[error("axis {axis}: {field} must be {requirement}")]
    InvalidAxis {
        axis: String,
        field: &'static str,
        requirement: &'static str,
    },
    #[error("population has {got} axes but {expected} were declared")]
    PopulationArity { got: usize, expected: usize },
    #[error("axis {axis}: vector length {got} != n_bins {expected}")]
    VectorLength {
        axis: String,
        got: usize,
        expected: usize,
    },
    #[error("axis {axis}: activity must be finite and >= 0")]
    InvalidActivity { axis: String },
    #[error("mixture has {centers} centres but {weights} weights")]
    WeightLengthMismatch { centers: usize, weights: usize },
    #[error("theta_to_bin: nt must be positive")]
    ZeroDivisor,
    #[error("cost matrix row {row} has {got} columns, expected {expected}")]
    RaggedMatrix {
        row: usize,
        got: usize,
        expected: usize,
    },
    #[error("cost matrix value at ({row}, {col}) is not finite: {value}")]
    NonFiniteMatrixValue { row: usize, col: usize, value: f64 },
}
