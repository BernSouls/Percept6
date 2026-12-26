//! Gabor front end, retinal ON/OFF rectification, luminance adaptation and the
//! reference frame size. Mirrors the front-end block of `parameters/_text.py`.

use serde::{Deserialize, Serialize};

/// Front-end filter and adaptation settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrontEndParams {
    /// Number of Gabor orientations.
    pub gabor_n_theta: u32,
    /// Number of spatial-frequency bands.
    pub gabor_n_sf: u32,
    /// Lowest spatial frequency (cycles per pixel).
    pub gabor_sf_min: f64,
    /// Highest spatial frequency (cycles per pixel).
    pub gabor_sf_max: f64,
    /// Gaussian envelope width as a fraction of the wavelength.
    pub gabor_sigma_x_frac: f64,
    /// Envelope aspect ratio (minor / major axis).
    pub gabor_aspect: f64,
    /// Maximum Gabor kernel size in pixels.
    pub gabor_kernel_max: u32,
    /// Size the kernel from the largest sigma instead of the per-band sigma.
    pub gabor_kernel_size_from_max_sigma: bool,
    /// Pooling radius as a fraction of the receptive field.
    pub gabor_complex_pool_rf_frac: f64,
    /// Orientation smoothing of the complex pool (0 = off).
    pub gabor_complex_pool_sigma_theta: f64,
    /// Use the FFT path above this kernel size.
    pub fft_kernel_threshold: u32,
    /// SIFT-style histogram clamp threshold.
    pub b1_hist_clamp: f64,
    /// Minimum phase resultant length for a phase difference.
    pub b1_phase_r_min: f64,
    /// Spatial pooling width across positions for phase consistency.
    pub b1_phase_across_sigma: f64,
    /// Heeger semisaturation on gain-normalised energy.
    pub b1_norm_sigma: f64,
    /// Orientation width of the divisive normalisation pool.
    pub b1_norm_sigma_theta: f64,
    /// Log2 spatial-frequency width for cosine similarity.
    pub b2_cos_sigma_sf: f64,
    /// Simple-cell gain.
    pub simple_cell_gain: f64,
    /// Minimum phase SNR for a simple-cell reading.
    pub simple_phase_snr_min: f64,
    /// SNR floor of a simple-cell reading.
    pub simple_snr_floor: f64,
    /// Signed phase-0 response above which an anchor is ON/OFF-dominant.
    pub polarity_on_threshold: f64,
    /// Center sigma of the retinal difference-of-Gaussians.
    pub retinal_center_sigma: f64,
    /// Surround sigma as a multiple of the center sigma.
    pub retinal_surround_mult: f64,
    /// Adaptation scale as a fraction of the short image side.
    pub lum_adapt_frac: f64,
    /// Semisaturation slope: L0 + A * local_mean.
    pub lum_adapt_a: f64,
    /// Semisaturation floor so true black stays black.
    pub lum_adapt_l0: f64,
    /// Reference frame diagonal in pixels (sqrt(256^2 + 256^2)).
    pub front_end_ref_diagonal_px: f64,
}
