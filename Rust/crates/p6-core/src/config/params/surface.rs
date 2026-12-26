//! Surface grouping, region-shape and symmetry descriptors.
//! Mirrors the surface/region block of `parameters/_text.py`.

use serde::{Deserialize, Serialize};

/// Surface grouping and shape-descriptor settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceParams {
    /// Colour distance scale (RGB in [0, 1]^3).
    pub surface_grouping_sigma_c: f64,
    /// Texture distance scale (roughness/isotropy in [0, 1]^2).
    pub surface_grouping_sigma_t: f64,
    /// Raw-signal floor before max-normalisation.
    pub surface_grouping_min_signal: f64,
    /// Minimum signal spread; below this no edges are emitted.
    pub surface_grouping_spread_min: f64,
    /// Candidate radius as a multiple of the region scale.
    pub surface_grouping_radius_mult: f64,
    /// Maximum normal difference of a grouped surface, degrees.
    pub surface_grouping_max_normal_deg: f64,
    /// Maximum material difference of a grouped surface.
    pub surface_grouping_max_material_diff: f64,
    /// Curvature bins of the region-shape descriptor.
    pub region_shape_curv_bins: u32,
    /// Histogram levels of the region-shape descriptor.
    pub region_shape_hist_levels: u32,
    /// Area bins of the region-shape descriptor.
    pub region_shape_area_bins: u32,
    /// Aspect bins of the region-shape descriptor.
    pub region_shape_aspect_bins: u32,
    /// Resample count of the symmetry descriptor.
    pub sym_resample_n: u32,
    /// Number of symmetry axes.
    pub sym_n_axes: u32,
    /// Tau of the symmetry kernel.
    pub sym_tau: f64,
    /// Fold threshold of the symmetry descriptor.
    pub sym_fold_threshold: f64,
    /// Isotropic spread of the symmetry descriptor.
    pub sym_isotropic_spread: f64,
    /// Bin marking an undefined symmetry axis.
    pub sym_axis_undefined_bin: u32,
}
