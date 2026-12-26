//! Field pyramid, divisive normalisation, content-driven nodes and lens
//! population pooling. Mirrors the lens/field block of `parameters/_text.py`.

use serde::{Deserialize, Serialize};

/// Lens and field-computation settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LensParams {
    /// Make divisive normalisation orientation-selective.
    pub field_divisive_theta_selective: bool,
    /// Number of pyramid levels.
    pub pyramid_n_levels: u32,
    /// Smallest pyramid image side, in pixels.
    pub min_pyramid_dim: u32,
    /// Base sigma of the divisive normalisation pool.
    pub divisive_sigma: f64,
    /// Spatial pooling radius of the divisive pool.
    pub divisive_pool_radius: f64,
    /// Gaussian sigma of the divisive pool.
    pub divisive_pool_sigma: f64,
    /// Weight of the spatial term in divisive normalisation.
    pub divisive_w_spatial: f64,
    /// Weight of the cross-orientation term in divisive normalisation.
    pub divisive_w_cross: f64,
    /// Orientation pooling width in radians.
    pub divisive_sigma_theta: f64,
    /// Log2 spatial-frequency width of the divisive pool.
    pub divisive_sigma_sf: f64,
    /// Anisotropic pooling radius in pixels.
    pub divisive_aniso_pool_radius: f64,
    /// Minimum texture window in pixels.
    pub texture_min_window: u32,
    /// Use the Gabor bank for texture-defined boundaries.
    pub texture_boundary_gabor: bool,
    /// Window energy as a fraction of the field energy.
    pub content_window_energy_frac: f64,
    /// Maximum content window in pixels.
    pub content_window_max_px: f64,
    /// Cell energy as a fraction of the window energy.
    pub content_cell_energy_frac: f64,
    /// Minimum cell energy for a dense node.
    pub content_cell_energy_floor: f64,
    /// Material-scale thinning distance for keypoint nodes, in pixels.
    pub content_keypoint_sep_px: f64,
    /// Maximum dense nodes per kind.
    pub content_node_max_per_kind: usize,
    /// Normalise the lens population pool.
    pub lens_pool_normalize: bool,
    /// Prior mass added to the lens population pool.
    pub lens_pool_prior_mass: f64,
    /// Noise floor as a fraction of gain-normalised energy.
    pub b18_noise_floor: f64,
    /// Semisaturation floor of the B18 gain control.
    pub b18_sigma0: f64,
    /// Weight of the (theta, sf) cross-channel pool.
    pub b18_w_center: f64,
    /// Weight of the spatial surround.
    pub b18_w_surround: f64,
    /// Surround sigma as a multiple of the typical receptive-field sigma.
    pub b18_surround_ratio: f64,
    /// Use radial circularity for the boundary lens.
    pub boundary_circularity_radial: bool,
    /// Derive lens area from shape rather than pixels.
    pub lens_area_from_shape: bool,
    /// Resolve lens anchors on the pyramid grid.
    pub lens_anchor_resolution: bool,
}
