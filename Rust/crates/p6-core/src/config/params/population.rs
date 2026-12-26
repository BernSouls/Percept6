//! Population coding switches and tuning curves.
//! Mirrors the population block of `parameters/_text.py`.

use serde::{Deserialize, Serialize};

/// Signature similarity implementation (Python: `SIMILARITY_MODE`).
///
/// Python snapshots the env string at import and reads any value other than
/// `"gaussian"` as linear. The enum keeps both arms explicit and rejects
/// unknown strings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimilarityMode {
    /// Gaussian graded kernel (shipped default).
    #[default]
    Gaussian,
    /// Legacy linear L1 kernel.
    Linear,
}

/// Population-coding settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopulationParams {
    /// Signature similarity implementation.
    pub similarity_mode: SimilarityMode,
    /// Enable graded population readings for signatures.
    pub population_coding_enabled: bool,
    /// Enable graded population readings for edge parameters.
    pub edge_population_coding_enabled: bool,
    /// Sigma fallback for range-0 slots (bin units).
    pub sigma_fallback_for_range0: f64,
    /// Orientation tuning width in bins (narrower than DEFAULT_SIGMA_BINS).
    pub pop_orientation_sigma_bins: f64,
}
