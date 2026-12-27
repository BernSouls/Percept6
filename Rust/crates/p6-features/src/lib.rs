//! Layer 5: pure front-end features.
//!
//! Ports the signal layer below the graph: `core/spatial.py` image operations,
//! `perception/filters.py`, `perception/noise_floor.py`, `perception/polar.py`,
//! the dense local-difference field of `perception/local_difference.py`, and
//! the anchor band helpers of `lenses/_anchors.py`.
//!
//! Every function is pure and takes its configuration explicitly
//! (`&FrontEndParams`, `&LensParams`, `&ColourParams`, `&FeaturesParams` or
//! `&Config`). There is no global or mutable configuration state. Buffers are
//! flat row-major `Vec<T>` with explicit `(height, width)` and checked bounds.
//! Nothing below this layer imports `p6-features`; this crate does not depend
//! on `p6-model` or `p6-schema`.

pub mod anchors;
pub mod dense_field;
pub mod filters;
pub mod gabor;
pub mod image;
pub mod polar;

pub use anchors::*;
pub use dense_field::*;
pub use filters::*;
pub use gabor::*;
pub use image::*;
pub use polar::*;

use thiserror::Error;

/// Errors from front-end feature computations.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum FeatureError {
    /// A grid or image was created with a zero dimension.
    #[error("image dimensions must be non-zero")]
    EmptyDimensions,
    /// A buffer length does not match the declared shape.
    #[error("shape mismatch in {context}: expected {expected}, got {got}")]
    ShapeMismatch {
        context: String,
        expected: String,
        got: String,
    },
    /// A Gaussian sigma is negative or not finite.
    #[error("sigma must be finite and >= 0, got {0}")]
    InvalidSigma(f64),
    /// A kernel is not a valid odd square support.
    #[error("invalid kernel: {0}")]
    InvalidKernel(String),
    /// A parameter that must be positive was not.
    #[error("parameter {name} must be {requirement}, got {value}")]
    InvalidParameter {
        name: &'static str,
        requirement: &'static str,
        value: f64,
    },
    /// A dense-node slot name is not part of the DENSE_FIELD layout.
    #[error("DENSE_FIELD has no slot named {0}")]
    UnknownSlot(String),
    /// A lower-layer math error.
    #[error(transparent)]
    Math(#[from] p6_math::MathError),
}
