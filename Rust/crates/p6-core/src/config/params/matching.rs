//! Matcher distances, graph caps and retrieval bounds.
//! Mirrors the matcher block of `parameters/_text.py`.

use serde::{Deserialize, Serialize};

/// Aggregation over measured population axes (Python: `MATCHER_POP_DIST_AGG`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PopDistAgg {
    /// Compensatory weighted mean.
    #[default]
    Mean,
    /// One decisive axis mismatch cannot be outvoted.
    Min,
}

/// Dense-field normaliser (Python: `DENSE_NORMALISER`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenseNormaliser {
    /// Local normalisation (shipped).
    #[default]
    Local,
    /// Local normalisation without the per-cell floor.
    LocalNone,
    /// Global normalisation.
    Global,
    /// No normalisation.
    None,
}

/// Matcher and graph-retrieval settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatchingParams {
    /// Use graded population distance for the edge-parameter metric.
    pub matcher_use_population_distance: bool,
    /// Coverage floor; 1.0 = absent axes are neutral.
    pub matcher_pop_dist_coverage_floor: f64,
    /// Aggregation over measured axes.
    pub matcher_pop_dist_agg: PopDistAgg,
    /// Normaliser of the dense field.
    pub dense_normaliser: DenseNormaliser,
    /// View-graph classes to drop (empty by default).
    pub viewgraph_drop_classes: Vec<String>,
    /// Allow unparameterised structural edge matches.
    pub edge_unparameterised_structural_match: bool,
    /// Unmeasured slots are not evidence (no floor similarity).
    pub edge_unmeasured_is_not_evidence: bool,
    /// Cross-type polymorphic family projection prior (10% discount).
    pub edge_cross_family_prior: f64,
    /// Maximum probabilistic D_max index.
    pub d_max: u32,
    /// Maximum previous-memory entries.
    pub max_m_prev_size: usize,
    /// K_TOPOLOGY bound.
    pub topology_k_max: u32,
    /// Kappa of the degree cue.
    pub degree_kappa: f64,
    /// Radius floor of the degree cue.
    pub degree_radius_floor: f64,
    /// Minimum spatial-hash cell size, pixels.
    pub spatial_cell_min: f64,
}
