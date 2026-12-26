//! Feature gates, the graded soft gate and anchor number bands.
//! Mirrors the FE/anchor block of `parameters/_text.py`.

use serde::{Deserialize, Serialize};

/// Feature-gate and anchor settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeaturesParams {
    /// Use sub-pixel peak positions.
    pub fe_subpixel_peak_pos: bool,
    /// Replace the channel pass/fail gate with a graded weight.
    pub fe_soft_channel_gate: bool,
    /// Signal percentile used to normalise candidate signals.
    pub fe_soft_gate_percentile: f64,
    /// Band half-width around the threshold, normalised-signal units.
    pub fe_soft_gate_band: f64,
    /// Absolute noise floor added to every graded weight.
    pub fe_soft_gate_noise_floor: f64,
    /// Graded weight also becomes the edge signal weight.
    pub fe_soft_gate_edge_weight: bool,
    /// Centre shift of the soft gate.
    pub fe_soft_gate_centre_shift: f64,
    /// First anchor index of the peak band.
    pub peak_anchor_base: u64,
    /// Offset of the chain anchor band above the peak base.
    pub chain_anchor_offset: u64,
    /// Offset of the corner anchor band above the peak band.
    pub corner_anchor_offset: u64,
}
