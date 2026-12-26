//! Fragmented ownership, occlusion, depth and interior-field cues.
//! Mirrors the boundary-ownership/interior block of `parameters/_text.py`.

use serde::{Deserialize, Serialize};

/// Per-source depth-vote trust (Python: `DEPTH_SOURCE_TRUST`).
///
/// All values are unmeasured priors, not tuned. T-junctions are trusted above
/// border-ownership votes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DepthSourceTrust {
    /// Trust of a T-junction vote.
    pub tjunction: f64,
    /// Trust of a border-ownership vote.
    pub border_ownership: f64,
}

/// Log-odds weights of the ownership vote (Python: `BO_LOGODDS_WEIGHTS`).
///
/// Derived by logistic fit on a synthetic corpus, never from a score. Contrast
/// polarity is deliberately not a voter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoLogoddsWeights {
    /// Weight of the convexity voter.
    pub convexity: f64,
    /// Weight of the enclosure voter.
    pub enclosure: f64,
    /// Weight of the T-junction voter.
    pub t_junction: f64,
}

/// Ownership and interior-field settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OwnershipParams {
    /// Minimum occlusion confidence.
    pub occlusion_min_confidence: f64,
    /// Depth sigma of the 3-D occlusion cue.
    pub occlusion_3d_sigma_depth: f64,
    /// Trust per depth-vote source.
    pub depth_source_trust: DepthSourceTrust,
    /// Minimum strength of a border-ownership depth vote.
    pub depth_bo_min_strength: f64,
    /// Maximum texture bin of the ownership cue.
    pub bo_texture_bin_max: f64,
    /// Richness fallback when the cue is unmeasured.
    pub bo_richness_fallback: f64,
    /// Weight of the curvature cue.
    pub bo_curvature_weight: f64,
    /// Weight of the texture cue.
    pub bo_texture_weight: f64,
    /// Weight of the colour cue.
    pub bo_color_weight: f64,
    /// Weight of the gravity cue.
    pub bo_gravity_weight: f64,
    /// Scale of the ownership cue.
    pub bo_cue_scale: f64,
    /// Scale of the gravity cue.
    pub bo_gravity_scale: f64,
    /// Enable fragmented ownership.
    pub bo_fragment_ownership_enabled: bool,
    /// Consensus window as a fraction of the chain.
    pub bo_consensus_window_frac: f64,
    /// Minimum signed turn for a consensus flip, radians.
    pub bo_corner_flip_min_turn: f64,
    /// Partner-search radius as a multiple of the flank offset.
    pub bo_partner_radius_scale: f64,
    /// Same-chain neighbours excluded from partner search.
    pub bo_partner_exclude_neighbours: u32,
    /// Slope of the ownership calibration.
    pub bo_calibration_slope: f64,
    /// Intercept of the ownership calibration.
    pub bo_calibration_intercept: f64,
    /// Multi-scale enclosure probes as multiples of INTERIOR_PROBE_PX.
    pub bo_surround_probes: [f64; 3],
    /// Log-odds weights of the ownership vote.
    pub bo_logodds_weights: BoLogoddsWeights,
    /// Emit signed ownership edges.
    pub bo_signed_edge_enabled: bool,
    /// Interior edge penalty.
    pub interior_edge_penalty: f64,
    /// Scale of the enclosure term.
    pub interior_enclosure_scale: f64,
    /// Work-buffer size of the interior field.
    pub interior_work_size: usize,
    /// Probe distance of the interior field, pixels.
    pub interior_probe_px: f64,
    /// Number of cached interior fields.
    pub interior_field_cache_size: usize,
    /// Percentile floor of an interior edge.
    pub interior_edge_floor_pct: f64,
    /// Noise multiplier of the interior edge threshold.
    pub interior_edge_noise_k: f64,
    /// Scale percentile of an interior edge.
    pub interior_edge_scale_pct: f64,
    /// Absolute minimum of an interior edge.
    pub interior_edge_abs_min: f64,
    /// Interior chroma barrier.
    pub interior_chroma_barrier: bool,
    /// Interior texture barrier.
    pub interior_texture_barrier: bool,
}
