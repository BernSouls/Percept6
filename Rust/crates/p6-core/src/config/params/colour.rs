//! Colour opponent channels, retinex, illuminant and grey-world settings.
//! Mirrors the colour block of `parameters/_text.py`.

use serde::{Deserialize, Serialize};

/// Transfer applied to luminance in the grey-world reading (Python: `GREY_FORM`).
///
/// Python silently falls back to linear for any unknown string; the enum
/// rejects typos at load time instead.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GreyForm {
    /// Shipped linear luminance reading.
    #[default]
    Linear,
    /// Perceptual CIE L* on the 0..1 scale (Python also accepts `"l*"`).
    #[serde(alias = "l*")]
    Lstar,
}

/// Colour lens and boundary-colour settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColourParams {
    /// Colour-contrast neighbourhood radius, pixels.
    pub color_contrast_radius: u32,
    /// Top fraction used for the illuminant estimate.
    pub illuminant_top_frac: f64,
    /// Attach opponent retinex channels on the sparse path.
    pub observation_retinex_on_sparse: bool,
    /// Run the oriented bank on opponent chroma planes.
    pub chromatic_oriented_bank: bool,
    /// Luminance bins.
    pub color_lum_bins: u32,
    /// Red-green opponent bins.
    pub color_rg_bins: u32,
    /// Blue-yellow opponent bins.
    pub color_by_bins: u32,
    /// Saturation bins.
    pub color_sat_bins: u32,
    /// Hue bins (circular, range 8.0).
    pub color_hue_bins: u32,
    /// Retinex sigma ratio for the fine L/M channels.
    pub color_retinex_sigma_fine_ratio: f64,
    /// Retinex sigma ratio for the coarse S channels.
    pub color_retinex_sigma_coarse_ratio: f64,
    /// Log-opponent alpha of the L/M channels.
    pub color_log_opponent_alpha_lm: f64,
    /// Log-opponent alpha of the S channels (2.5 * 1.8).
    pub color_log_opponent_alpha_s: f64,
    /// Weight of the blue-yellow channel.
    pub color_by_weight: f64,
    /// Saturation scale.
    pub color_sat_scale: f64,
    /// Illuminant fraction of the colour lens.
    pub color_illum_frac: f64,
    /// Achromatic epsilon of the colour lens.
    pub color_achromatic_eps: f64,
    /// Luminance transfer used by the grey-world reading.
    pub grey_form: GreyForm,
}
