//! Contour tracing, peaks, curvature, end-stopping, illusory contours and the
//! junction/connection grammar. Mirrors the contour block of `parameters/_text.py`.

use serde::{Deserialize, Serialize};

/// Contour and junction-geometry settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContourParams {
    /// Maximum gap between a T-junction stem and its bar, pixels.
    pub t_junction_max_gap: f64,
    /// Maximum perpendicular deviation of a T-junction, fraction of length.
    pub t_junction_max_perp_dev: f64,
    /// Minimum arc of the foreign contour at a T-junction, pixels.
    pub t_junction_min_foreign_arc: f64,
    /// Minimum polyline length of a chain.
    pub chain_min_polyline: u32,
    /// Minimum contour length in pixels.
    pub contour_min_length: u32,
    /// Maximum tracing steps per contour.
    pub contour_max_tracing_steps: usize,
    /// Maximum contour seeds.
    pub contour_max_seeds: usize,
    /// Angular sigma for contour grouping, radians.
    pub contour_sigma_theta: f64,
    /// Distance sigma for contour grouping, pixels.
    pub contour_sigma_dist: f64,
    /// Power of the cosine orientation term.
    pub contour_cos_power: f64,
    /// Minimum contour strength to trace.
    pub contour_strength_threshold: f64,
    /// Absolute floor of contour strength.
    pub contour_min_abs_strength: f64,
    /// Interior percentile used to normalise the contour field.
    pub contour_interior_percentile: f64,
    /// Sequence length of the contour sign sequence.
    pub contour_n_seq: u32,
    /// Odd number of sign-sequence levels; zero on the centre level.
    pub contour_seq_levels: u32,
    /// Corner if |turn| > this fraction of pi.
    pub contour_corner_turn_frac: f64,
    /// Maximum total turning of a contour, radians (8 pi).
    pub contour_total_turn_max: f64,
    /// Corners within this many bins of 90 deg use geometry.
    pub contour_geom_band_bins: u32,
    /// Clip of contour peak strength.
    pub contour_peak_strength_clip: f64,
    /// Clip of contour peak coherence.
    pub contour_peak_coherence_clip: f64,
    /// Target arc length of an object-centred polar fragment, fraction of radius.
    pub contour_fragment_len_frac: f64,
    /// Menger-curvature clamp of a contour fragment.
    pub contour_fragment_kappa_cap: f64,
    /// Ridge spacing of the contour field, fraction of sigma.
    pub peak_ridge_spacing_frac: f64,
    /// Peak gate as a fraction of the summed-integration maximum.
    pub peak_min_integration_frac: f64,
    /// Absolute peak integration floor.
    pub peak_min_integration_abs: f64,
    /// Maximum path turning for a cocircular link, radians (pi / 6).
    pub cocircular_max_path_angle: f64,
    /// Wide sigma of the cocircular kernel, fraction of sigma.
    pub cocircular_wide_sigma_frac: f64,
    /// Weight of the cocircular term.
    pub cocircular_weight: f64,
    /// Angular sigma of the curvature cue.
    pub curvature_sigma_theta: f64,
    /// Minimum turn for a curvature reading, radians.
    pub curvature_min_delta_theta: f64,
    /// Maximum curvature radius, fraction of scale.
    pub curvature_max_radius_frac: f64,
    /// Flank kappa of the end-stopped cell.
    pub endstop_flank_kappa: f64,
    /// Flank energy as a fraction of the centre energy.
    pub endstop_energy_frac: f64,
    /// Double-endstop ratio.
    pub endstop_double_ratio: f64,
    /// Numerical epsilon of the end-stop test.
    pub endstop_eps: f64,
    /// Non-maximum-suppression multiplier for end-stops.
    pub endstop_nms_mult: f64,
    /// Rim fraction of the end-stop support.
    pub endstop_rim_frac: f64,
    /// Maximum end-stop radius, fraction of scale.
    pub endstop_max_radius_frac: f64,
    /// k for the end-stopped-MAP floor: med + k * MAD.
    pub endstop_energy_k: f64,
    /// Absolute floor of the end-stopped-MAP test.
    pub endstop_eps_q: f64,
    /// Maximum gap for an illusory contour link.
    pub kappa_illusory_max_gap: f64,
    /// Angular tolerance of an illusory contour, radians (pi / 12).
    pub illusory_angle_tol_rad: f64,
    /// Maximum illusory-contour candidates.
    pub illusory_max_candidates: usize,
    /// Parallel tolerance of the complex-curve template, radians (pi / 12).
    pub curve_complex_parallel_tol_rad: f64,
    /// Bin count of the complex-curve template.
    pub curve_complex_template_bins: u32,
    /// Minimum boundary turn for a corner vertex, radians.
    pub corner_min_turn: f64,
    /// T/X collinearity tolerance, radians (pi / 6).
    pub junction_collinear_tol: f64,
    /// Base uniformity tolerance of a star junction, radians (pi / 12).
    pub junction_star_tol: f64,
    /// Arm count where the junction z saturates to 1.0.
    pub junction_saturation_arms: u32,
    /// Arm-clustering tolerance of the junction lens (pi / 36).
    pub junction_arm_cluster_tol: f64,
    /// Kappa of the junction radius cue.
    pub kappa_junction_radius: f64,
    /// Kappa of surround suppression.
    pub kappa_surround_suppress: f64,
    /// Kappa of contour continuity.
    pub kappa_contour_continuity: f64,
    /// Kappa of the junction-contour cue.
    pub kappa_junction_contour: f64,
    /// Similarity gate of surround suppression (dimensionless).
    pub theta_surround_suppress: f64,
    /// Similarity gate of a contour edge.
    pub theta_contour_edge: f64,
    /// Maximum contour pairs emitted per step.
    pub max_contour_pairs_per_step: usize,
    /// Maximum junction-contour pairs emitted per step.
    pub max_junction_contour_pairs: usize,
}
