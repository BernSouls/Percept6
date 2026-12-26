//! Orientation lens, contour-orientation continuity and association fields.
//! Mirrors the orientation block of `parameters/_text.py`.

use serde::{Deserialize, Serialize};

/// Orientation and association-field settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrientationParams {
    /// Number of orientation bins on [0, pi).
    pub orientation_n_theta: u32,
    /// Number of elongation bins over [0, 1].
    pub orientation_n_elong: u32,
    /// Elongation above which the major axis is skipped.
    pub orientation_elong_skip: f64,
    /// Minimum gradient magnitude for an orientation reading.
    pub orientation_gradient_min: f64,
    /// Target member count of an orientation segment.
    pub orientation_segment_target_n: u32,
    /// Minimum arc length of a segment, in pixels.
    pub orientation_segment_min_arc: f64,
    /// Maximum segments per region.
    pub orientation_segment_max_per_region: u32,
    /// Number of arc samples per segment.
    pub orientation_segment_n_arc: u32,
    /// Maximum segment arc length, in pixels.
    pub orientation_segment_arc_max: f64,
    /// Number of position samples per segment.
    pub orientation_segment_n_pos: u32,
    /// Minimum polyline length for a segment.
    pub orientation_segment_min_polyline: u32,
    /// Angular tolerance sigma of continuity, radians.
    pub orientation_continuity_sigma_theta: f64,
    /// Positional tolerance as a fraction of sigma_p.
    pub orientation_continuity_sigma_p_frac: f64,
    /// Gap decay along the axis, as a multiple of scene L_med.
    pub orientation_continuity_tau_gap_frac: f64,
    /// Search radius as a multiple of tau_gap.
    pub orientation_continuity_range_tau_mult: f64,
    /// Minimum signal for a port to count as supported.
    pub orientation_continuity_port_min_signal: f64,
    /// Signal factor for non-mutual winners.
    pub orientation_continuity_mutual_floor: f64,
    /// sqrt(s_fwd * s_bwd) cut for a strong interior.
    pub orientation_continuity_bipole_strong: f64,
    /// 1.0 = polarity is slot-only, with no signal effect.
    pub orientation_continuity_polarity_flip_gain: f64,
    /// Angular sigma of the angle relation, radians (pi / 12).
    pub orientation_angle_relation_sigma_theta: f64,
    /// Kappa of the angle relation.
    pub orientation_angle_relation_kappa: f64,
    /// Bin count of the rich orientation marginal.
    pub orientation_rich_marginal_bins: u32,
    /// Number of contrast bins.
    pub orientation_n_contrast: u32,
    /// Minimum response for an orientation reading.
    pub orientation_min_response: f64,
    /// Number of phase bins.
    pub orientation_phase_bins: u32,
    /// Number of orientation contrast bins.
    pub orientation_contrast_bins: u32,
    /// Semisaturation contrast of the orientation lens.
    pub orientation_c50: f64,
    /// Maximum angular step per association-field hop (pi / GABOR_N_THETA).
    pub af_max_delta_theta: f64,
    /// Perpendicular tolerance as a fraction of the field width.
    pub af_perp_frac: f64,
    /// Longitudinal extension multiplier.
    pub af_longitudinal_mult: f64,
    /// Angular sigma of the association field.
    pub af_sigma_theta: f64,
    /// Association-field gain.
    pub af_gain: f64,
}
