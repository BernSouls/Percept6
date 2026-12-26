//! Keypoint population arm tuning.
//! Mirrors the keypoint population block of `parameters/_text.py`; the graded
//! keypoint constitution itself is `Config::keypoint_profile`.

use serde::{Deserialize, Serialize};

use super::super::KeypointPopulationVariant;

/// Keypoint population settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeypointParams {
    /// Population tuning variant (FIT winner: theta2-balanced).
    pub kp_graded_pop_variant: KeypointPopulationVariant,
    /// Emit population payloads on keypoint signatures.
    pub kp_graded_population: bool,
    /// Refuse to read a keypoint population payload that is missing.
    pub kp_population_payload_strict: bool,
    /// Apply anisotropy ratio to keypoint structure.
    pub kp_anisotropy_ratio: bool,
    /// Noise-floor multiplier of the keypoint detector.
    pub kp_noise_floor_k: f64,
}
