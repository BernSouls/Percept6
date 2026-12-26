//! Graded population coding: tuning curves, overlap similarity and mover's distance.
//!
//! Belongs here: axis declarations, bump profiles, chance-corrected overlap and
//! per-axis distance for graded populations. Does NOT belong here: signature or
//! edge tables (those live in `p6-schema`) and any I/O.

mod axis;
mod curve;
mod distance;
mod similarity;

pub use axis::{AxisUnit, PopAxis, Quantiser, DEFAULT_SIGMA_BINS};
pub use curve::{
    merge_populations, mixture_bins, population_centre_bins, soft_bump_bins, soft_bump_from_value,
};
pub use distance::{
    axes_opposed, axis_similarity_from_distance, identity_mismatch, mode_bin, per_axis_distances,
    population_distance, population_similarity_masked, Aggregation, DEFAULT_COVERAGE_FLOOR,
    DEFAULT_SIGMA, DEFAULT_VETO_DISTANCE,
};
pub use similarity::{
    aligned_population_similarity, axis_similarity, axis_similarity_measured, centered_cosine,
    informative, population_overlap_matrix, population_similarity, population_similarity_measured,
    validate_population,
};
