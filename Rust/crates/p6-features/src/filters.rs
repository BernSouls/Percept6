//! Retinal, opponent-colour and oriented receptive-field filters, ported from
//! `perception/filters.py` with the robust noise floor of
//! `perception/noise_floor.py`.
//!
//! The Gaussian filter reproduces SciPy's default `mode="reflect"` (half-sample
//! symmetric) boundary and its float32/float64 accumulation order. Small
//! kernels use the direct SciPy `ndimage.convolve` order; large kernels use a
//! radix-2 FFT convolution with the same symmetric padding.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::image::{map_index, reflect_index, BorderMode, Grid2D, RgbImage};
use crate::FeatureError;
use p6_core::config::{ColourParams, FrontEndParams, GreyForm};

/// Small additive constant used by the adaptation and floor formulas.
pub const TINY: f64 = 1e-12;

/// BT.709 luminance weights applied on linear light.
pub const BT709_Y: [f64; 3] = [0.2126, 0.7152, 0.0722];

/// sRGB (linear) to CIE XYZ matrix, rows.
pub const M_SRGB_TO_XYZ: [[f64; 3]; 3] = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
];

/// CIE XYZ to LMS matrix, rows.
pub const M_XYZ_TO_LMS: [[f64; 3]; 3] = [
    [0.4002, 0.7076, -0.0808],
    [-0.2263, 1.1653, 0.0457],
    [0.0000, 0.0000, 0.9182],
];

// ---------------------------------------------------------------------------
// NumPy-compatible reductions (pairwise summation, median)

const PW_BLOCKSIZE: usize = 128;

fn pairwise_sum_f64_inner(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = -0.0_f64;
        for &v in a {
            res += v;
        }
        return res;
    }
    if n <= PW_BLOCKSIZE {
        let mut r = [0.0_f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        let block_end = n - (n % 8);
        while i < block_end {
            for k in 0..8 {
                r[k] += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum_f64_inner(&a[..n2]) + pairwise_sum_f64_inner(&a[n2..])
}

fn pairwise_sum_f32_inner(a: &[f32]) -> f32 {
    let n = a.len();
    if n < 8 {
        let mut res = -0.0_f32;
        for &v in a {
            res += v;
        }
        return res;
    }
    if n <= PW_BLOCKSIZE {
        let mut r = [0.0_f32; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        let block_end = n - (n % 8);
        while i < block_end {
            for k in 0..8 {
                r[k] += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum_f32_inner(&a[..n2]) + pairwise_sum_f32_inner(&a[n2..])
}

/// NumPy `np.sum` of a flat float64 buffer.
pub fn pairwise_sum_f64(a: &[f64]) -> f64 {
    pairwise_sum_f64_inner(a)
}

/// NumPy `np.sum` of a flat float32 buffer.
pub fn pairwise_sum_f32(a: &[f32]) -> f32 {
    pairwise_sum_f32_inner(a)
}

/// NumPy `float(np.mean(x))` for a float32 array (float32 sum then divide).
pub fn mean_f32(a: &[f32]) -> f32 {
    if a.is_empty() {
        return f32::NAN;
    }
    pairwise_sum_f32(a) / a.len() as f32
}

/// NumPy `float(np.mean(x))` for a float64 array.
pub fn mean_f64(a: &[f64]) -> f64 {
    if a.is_empty() {
        return f64::NAN;
    }
    pairwise_sum_f64(a) / a.len() as f64
}

/// NumPy `float(np.median(x))` for a float32 array (float32 result).
pub fn median_f32(a: &[f32]) -> f32 {
    if a.is_empty() {
        return f32::NAN;
    }
    if a.iter().any(|v| v.is_nan()) {
        return f32::NAN;
    }
    let mut sorted = a.to_vec();
    sorted.sort_by(f32::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0_f32
    }
}

/// NumPy `float(np.median(x))` for a float64 array.
pub fn median_f64(a: &[f64]) -> f64 {
    if a.is_empty() {
        return f64::NAN;
    }
    if a.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let mut sorted = a.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0_f64
    }
}

// ---------------------------------------------------------------------------
// Robust noise floor (`perception/noise_floor.py`)

/// Return `(med, mad, floor)` for the finite values in `x`, where
/// `floor = med + k * mad` (`perception/noise_floor.py::measured_floor`).
///
/// Non-finite values are excluded. Empty or all-non-finite input returns
/// `(0.0, 0.0, 0.0)`. `mad` is the raw median absolute deviation, not scaled
/// to a Gaussian sigma.
pub fn measured_floor(x: &[f64], k: f64) -> (f64, f64, f64) {
    let mut a: Vec<f64> = x.iter().copied().filter(|v| v.is_finite()).collect();
    if a.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let med = median_f64(&a);
    for v in &mut a {
        *v = (*v - med).abs();
    }
    let mad = median_f64(&a);
    (med, mad, med + k * mad)
}

/// `measured_floor(x, 3.0)` convenience for the endstop energy gate.
pub fn measured_floor_k3(x: &[f64]) -> (f64, f64, f64) {
    measured_floor(x, 3.0)
}

// ---------------------------------------------------------------------------
// Gaussian filter (SciPy `gaussian_filter`, mode="reflect" default)

fn gaussian_weights(sigma: f64) -> Result<Vec<f64>, FeatureError> {
    if !sigma.is_finite() || sigma < 0.0 {
        return Err(FeatureError::InvalidSigma(sigma));
    }
    if sigma == 0.0 {
        return Ok(vec![1.0]);
    }
    let radius = (4.0 * sigma + 0.5) as usize;
    let sigma2 = sigma * sigma;
    let mut weights = Vec::with_capacity(2 * radius + 1);
    for i in -(radius as isize)..=(radius as isize) {
        let x = i as f64;
        weights.push((-0.5 / sigma2 * (x * x)).exp());
    }
    let sum = pairwise_sum_f64(&weights);
    for w in &mut weights {
        *w /= sum;
    }
    Ok(weights)
}

fn gaussian_axis_f32(
    input: &Grid2D<f32>,
    sigma: f64,
    mode: BorderMode,
    axis_rows: bool,
) -> Result<Grid2D<f32>, FeatureError> {
    let (h, w) = (input.height(), input.width());
    let weights = gaussian_weights(sigma)?;
    let radius = (weights.len() / 2) as isize;
    let mut out = vec![0.0_f32; h * w];
    if weights.len() == 1 {
        out.copy_from_slice(input.data());
        return Grid2D::new(h, w, out);
    }
    if axis_rows {
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0_f64;
                for (k, &wt) in weights.iter().enumerate() {
                    let iy = map_index(y as isize + k as isize - radius, h, mode);
                    acc += wt * f64::from(input.data()[iy * w + x]);
                }
                out[y * w + x] = acc as f32;
            }
        }
    } else {
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0_f64;
                for (k, &wt) in weights.iter().enumerate() {
                    let ix = map_index(x as isize + k as isize - radius, w, mode);
                    acc += wt * f64::from(input.data()[y * w + ix]);
                }
                out[y * w + x] = acc as f32;
            }
        }
    }
    Grid2D::new(h, w, out)
}

fn gaussian_axis_f64(
    input: &Grid2D<f64>,
    sigma: f64,
    mode: BorderMode,
    axis_rows: bool,
) -> Result<Grid2D<f64>, FeatureError> {
    let (h, w) = (input.height(), input.width());
    let weights = gaussian_weights(sigma)?;
    let radius = (weights.len() / 2) as isize;
    let mut out = vec![0.0_f64; h * w];
    if weights.len() == 1 {
        out.copy_from_slice(input.data());
        return Grid2D::new(h, w, out);
    }
    if axis_rows {
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0_f64;
                for (k, &wt) in weights.iter().enumerate() {
                    let iy = map_index(y as isize + k as isize - radius, h, mode);
                    acc += wt * input.data()[iy * w + x];
                }
                out[y * w + x] = acc;
            }
        }
    } else {
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0_f64;
                for (k, &wt) in weights.iter().enumerate() {
                    let ix = map_index(x as isize + k as isize - radius, w, mode);
                    acc += wt * input.data()[y * w + ix];
                }
                out[y * w + x] = acc;
            }
        }
    }
    Grid2D::new(h, w, out)
}

/// SciPy `gaussian_filter` on a float32 grid under the chosen boundary mode.
///
/// Each axis pass rounds its output to float32, exactly as SciPy does, and
/// sigma 0 returns a copy.
pub fn gaussian_filter_f32(
    input: &Grid2D<f32>,
    sigma: f64,
    mode: BorderMode,
) -> Result<Grid2D<f32>, FeatureError> {
    if !sigma.is_finite() || sigma < 0.0 {
        return Err(FeatureError::InvalidSigma(sigma));
    }
    if sigma == 0.0 {
        return Ok(input.clone());
    }
    let first = gaussian_axis_f32(input, sigma, mode, true)?;
    gaussian_axis_f32(&first, sigma, mode, false)
}

/// SciPy `gaussian_filter` on a float64 grid under the chosen boundary mode.
pub fn gaussian_filter_f64(
    input: &Grid2D<f64>,
    sigma: f64,
    mode: BorderMode,
) -> Result<Grid2D<f64>, FeatureError> {
    if !sigma.is_finite() || sigma < 0.0 {
        return Err(FeatureError::InvalidSigma(sigma));
    }
    if sigma == 0.0 {
        return Ok(input.clone());
    }
    let first = gaussian_axis_f64(input, sigma, mode, true)?;
    gaussian_axis_f64(&first, sigma, mode, false)
}

// ---------------------------------------------------------------------------
// 2D convolution (SciPy `ndimage.convolve` reflect; FFT path for large kernels)

fn check_odd_square(kernel: &Grid2D<f32>) -> Result<(), FeatureError> {
    if kernel.height() != kernel.width() || kernel.height() % 2 == 0 {
        return Err(FeatureError::InvalidKernel(format!(
            "kernel must be odd and square, got {}x{}",
            kernel.height(),
            kernel.width()
        )));
    }
    Ok(())
}

/// Same-size 2D convolution under SciPy's `mode="reflect"`, matching
/// `scipy.ndimage.convolve(img, kernel, mode="reflect")` (double accumulator,
/// row-major kernel traversal, float32 output).
pub fn convolve2d_reflect(
    img: &Grid2D<f32>,
    kernel: &Grid2D<f32>,
) -> Result<Grid2D<f32>, FeatureError> {
    check_odd_square(kernel)?;
    let (h, w) = (img.height(), img.width());
    let (kh, kw) = (kernel.height(), kernel.width());
    let (cy, cx) = ((kh / 2) as isize, (kw / 2) as isize);
    let mut out = vec![0.0_f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0_f64;
            for p in 0..kh {
                let iy = reflect_index(y as isize + p as isize - cy, h);
                let krow = kh - 1 - p;
                for q in 0..kw {
                    let ix = reflect_index(x as isize + q as isize - cx, w);
                    let kval = f64::from(kernel.data()[krow * kw + (kw - 1 - q)]);
                    acc += kval * f64::from(img.data()[iy * w + ix]);
                }
            }
            out[y * w + x] = acc as f32;
        }
    }
    Grid2D::new(h, w, out)
}

fn fft_in_place(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * 2.0 * PI / len as f64;
        let (wlen_re, wlen_im) = (ang.cos(), ang.sin());
        let half = len / 2;
        let mut i = 0;
        while i < n {
            let mut w_re = 1.0_f64;
            let mut w_im = 0.0_f64;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
            i += len;
        }
        len <<= 1;
    }
}

fn fft2d_in_place(re: &mut [f64], im: &mut [f64], rows: usize, cols: usize, inverse: bool) {
    let mut row_re = vec![0.0_f64; cols];
    let mut row_im = vec![0.0_f64; cols];
    for r in 0..rows {
        let base = r * cols;
        row_re.copy_from_slice(&re[base..base + cols]);
        row_im.copy_from_slice(&im[base..base + cols]);
        fft_in_place(&mut row_re, &mut row_im, inverse);
        re[base..base + cols].copy_from_slice(&row_re);
        im[base..base + cols].copy_from_slice(&row_im);
    }
    let mut col_re = vec![0.0_f64; rows];
    let mut col_im = vec![0.0_f64; rows];
    for c in 0..cols {
        for r in 0..rows {
            col_re[r] = re[r * cols + c];
            col_im[r] = im[r * cols + c];
        }
        fft_in_place(&mut col_re, &mut col_im, inverse);
        for r in 0..rows {
            re[r * cols + c] = col_re[r];
            im[r * cols + c] = col_im[r];
        }
    }
}

fn next_power_of_two(n: usize) -> usize {
    let mut p = 1usize;
    while p < n {
        p <<= 1;
    }
    p
}

/// Same-size convolution for large kernels through a zero-padded FFT, with the
/// same symmetric (reflect) padding as the direct path. The result matches
/// `scipy.signal.fftconvolve(np.pad(img, ..., "symmetric"), kernel, "valid")`
/// up to floating-point rounding.
pub fn convolve2d_fft_reflect(
    img: &Grid2D<f32>,
    kernel: &Grid2D<f32>,
) -> Result<Grid2D<f32>, FeatureError> {
    check_odd_square(kernel)?;
    let (h, w) = (img.height(), img.width());
    let (kh, kw) = (kernel.height(), kernel.width());
    let (ph, pw) = (kh / 2, kw / 2);
    let pad_h = h + 2 * ph;
    let pad_w = w + 2 * pw;
    let full_h = pad_h + kh - 1;
    let full_w = pad_w + kw - 1;
    let rows = next_power_of_two(full_h);
    let cols = next_power_of_two(full_w);
    let mut a_re = vec![0.0_f64; rows * cols];
    let mut a_im = vec![0.0_f64; rows * cols];
    for py in 0..pad_h {
        let iy = reflect_index(py as isize - ph as isize, h);
        for px in 0..pad_w {
            let ix = reflect_index(px as isize - pw as isize, w);
            a_re[py * cols + px] = f64::from(img.data()[iy * w + ix]);
        }
    }
    let mut b_re = vec![0.0_f64; rows * cols];
    let mut b_im = vec![0.0_f64; rows * cols];
    for ky in 0..kh {
        for kx in 0..kw {
            b_re[ky * cols + kx] = f64::from(kernel.data()[ky * kw + kx]);
        }
    }
    fft2d_in_place(&mut a_re, &mut a_im, rows, cols, false);
    fft2d_in_place(&mut b_re, &mut b_im, rows, cols, false);
    for i in 0..rows * cols {
        let re = a_re[i] * b_re[i] - a_im[i] * b_im[i];
        let im = a_re[i] * b_im[i] + a_im[i] * b_re[i];
        a_re[i] = re;
        a_im[i] = im;
    }
    fft2d_in_place(&mut a_re, &mut a_im, rows, cols, true);
    let scale = 1.0 / ((rows * cols) as f64);
    let mut out = vec![0.0_f32; h * w];
    for y in 0..h {
        let fy = y + kh - 1;
        for x in 0..w {
            let fx = x + kw - 1;
            out[y * w + x] = (a_re[fy * cols + fx] * scale) as f32;
        }
    }
    Grid2D::new(h, w, out)
}

/// Same-size convolution choosing the direct SciPy path when the kernel side is
/// at most `fft_threshold`, else the reflect-padded FFT path.
pub fn convolve_same_f32(
    img: &Grid2D<f32>,
    kernel: &Grid2D<f32>,
    fft_threshold: u32,
) -> Result<Grid2D<f32>, FeatureError> {
    if kernel.height() <= fft_threshold as usize {
        convolve2d_reflect(img, kernel)
    } else {
        convolve2d_fft_reflect(img, kernel)
    }
}

// ---------------------------------------------------------------------------
// sRGB transfer and grey

/// sRGB gamma decode on one float32 value (weak-scalar float32 arithmetic).
pub fn srgb_to_linear_f32_value(c: f32) -> f32 {
    if c <= 0.04045_f32 {
        c / 12.92_f32
    } else {
        ((c + 0.055_f32) / 1.055_f32).powf(2.4_f32)
    }
}

/// sRGB gamma decode on one float64 value.
pub fn srgb_to_linear_f64_value(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// sRGB gamma decode on a float32 grid.
pub fn srgb_to_linear_f32(grid: &Grid2D<f32>) -> Grid2D<f32> {
    grid.map(|&v| srgb_to_linear_f32_value(v))
}

/// sRGB gamma decode on a float64 grid.
pub fn srgb_to_linear_f64(grid: &Grid2D<f64>) -> Grid2D<f64> {
    grid.map(|&v| srgb_to_linear_f64_value(v))
}

/// Inverse sRGB transfer on one float64 value (`filters._linear_to_srgb`).
pub fn linear_to_srgb_f64_value(lin: f64) -> f64 {
    if lin <= 0.0031308 {
        12.92 * lin
    } else {
        1.055 * lin.max(0.0).powf(1.0 / 2.4) - 0.055
    }
}

/// The three opponent channels of `perception/filters.py::opponent_channels`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpponentChannels {
    /// Luminance (BT.709 on linear light, or L* when configured), adapt-free.
    pub lum: Grid2D<f32>,
    /// Red-green opponent `r - g`.
    pub rg: Grid2D<f32>,
    /// Blue-yellow opponent `b - 0.5 * (r + g)`.
    pub by: Grid2D<f32>,
}

fn rgb_max(rgb: &RgbImage) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for p in rgb.data() {
        for &ch in p {
            let v = f64::from(ch);
            if v.is_nan() {
                return f64::NAN;
            }
            if v > m {
                m = v;
            }
        }
    }
    m
}

/// `filters.linear_grey`: BT.709 luminance on linear light from an sRGB image.
///
/// Float values with max above 1.5 are treated as 0..255 and divided by 255 in
/// float64 before clipping. The configured `GreyForm` selects linear or CIE L*
/// output.
pub fn linear_grey(rgb: &RgbImage, grey_form: GreyForm) -> Result<Grid2D<f32>, FeatureError> {
    let m = rgb_max(rgb);
    let scale = if m > 1.5 { 255.0 } else { 1.0 };
    let mut data = Vec::with_capacity(rgb.data().len());
    for p in rgb.data() {
        let mut lin = [0.0_f64; 3];
        for c in 0..3 {
            let v = (f64::from(p[c]) / scale).clamp(0.0, 1.0);
            lin[c] = srgb_to_linear_f64_value(v);
        }
        let mut y = lin[0] * BT709_Y[0] + lin[1] * BT709_Y[1] + lin[2] * BT709_Y[2];
        if grey_form == GreyForm::Lstar {
            y = if y > 216.0 / 24389.0 {
                116.0 * y.cbrt() - 16.0
            } else {
                y * 24389.0 / 27.0
            } / 100.0;
        }
        data.push(y as f32);
    }
    Grid2D::new(rgb.height(), rgb.width(), data)
}

/// `filters.opponent_channels`: luminance plus the two opponent channels.
///
/// `linear_chroma` gamma-decodes the chroma inputs; `colour.grey_form` selects
/// the luminance transfer.
pub fn opponent_channels(
    rgb: &RgbImage,
    linear_chroma: bool,
    colour: &ColourParams,
) -> Result<OpponentChannels, FeatureError> {
    let lum = linear_grey(rgb, colour.grey_form)?;
    let scale = if rgb_max(rgb) > 1.5 {
        255.0_f32
    } else {
        1.0_f32
    };
    let (h, w) = (rgb.height(), rgb.width());
    let mut rg = Vec::with_capacity(rgb.data().len());
    let mut by = Vec::with_capacity(rgb.data().len());
    for p in rgb.data() {
        let mut c = [0.0_f32; 3];
        for k in 0..3 {
            let v = p[k] / scale;
            c[k] = if linear_chroma {
                let clipped = v.clamp(0.0_f32, 1.0_f32);
                srgb_to_linear_f32_value(clipped)
            } else {
                v
            };
        }
        rg.push(c[0] - c[1]);
        by.push(c[2] - 0.5_f32 * (c[0] + c[1]));
    }
    Ok(OpponentChannels {
        lum,
        rg: Grid2D::new(h, w, rg)?,
        by: Grid2D::new(h, w, by)?,
    })
}

/// `perception/chain_flanks.py::planes_from_rgb`: the front end's own planes
/// (`lum` adapted, `rg`/`by` raw signed) as used by the dense field.
pub fn planes_from_rgb(
    rgb: &RgbImage,
    linear_chroma: bool,
    frontend: &FrontEndParams,
    colour: &ColourParams,
) -> Result<OpponentChannels, FeatureError> {
    let opp = opponent_channels(rgb, linear_chroma, colour)?;
    let lum = luminance_adapt(&opp.lum, frontend)?;
    Ok(OpponentChannels {
        lum,
        rg: opp.rg,
        by: opp.by,
    })
}

// ---------------------------------------------------------------------------
// Retinal and luminance adaptation filters

/// Difference-of-Gaussians retinal receptive field (`filters.center_surround`).
///
/// `center_sigma` defaults to `frontend.retinal_center_sigma`; `surround_sigma`
/// defaults to `frontend.retinal_surround_mult * center_sigma`.
pub fn center_surround(
    lum: &Grid2D<f32>,
    center_sigma: Option<f64>,
    surround_sigma: Option<f64>,
    frontend: &FrontEndParams,
) -> Result<Grid2D<f32>, FeatureError> {
    let center_sigma = center_sigma.unwrap_or(frontend.retinal_center_sigma);
    let surround_sigma = surround_sigma.unwrap_or(frontend.retinal_surround_mult * center_sigma);
    let c = gaussian_filter_f32(lum, center_sigma, BorderMode::Reflect)?;
    let s = gaussian_filter_f32(lum, surround_sigma, BorderMode::Reflect)?;
    Grid2D::new(
        lum.height(),
        lum.width(),
        c.data()
            .iter()
            .zip(s.data())
            .map(|(&a, &b)| a - b)
            .collect(),
    )
}

/// Split luminance into non-negative retinal ON and OFF channels
/// (`filters.split_on_off`).
pub fn split_on_off(
    lum: &Grid2D<f32>,
    center_sigma: Option<f64>,
    frontend: &FrontEndParams,
) -> Result<(Grid2D<f32>, Grid2D<f32>), FeatureError> {
    let dog = center_surround(lum, center_sigma, None, frontend)?;
    let on = Grid2D::new(
        dog.height(),
        dog.width(),
        dog.data().iter().map(|&v| v.max(0.0_f32)).collect(),
    )?;
    let off = Grid2D::new(
        dog.height(),
        dog.width(),
        dog.data().iter().map(|&v| (-v).max(0.0_f32)).collect(),
    )?;
    Ok((on, off))
}

/// Divisive local luminance adaptation (`filters.luminance_adapt`):
/// `R = L / (L + L0 + A * Lbar + TINY)` in float64 after clipping negative
/// input to zero, returned as float32.
pub fn luminance_adapt(
    lum: &Grid2D<f32>,
    frontend: &FrontEndParams,
) -> Result<Grid2D<f32>, FeatureError> {
    let (h, w) = (lum.height(), lum.width());
    let clipped: Vec<f64> = lum.data().iter().map(|&v| f64::from(v).max(0.0)).collect();
    let grid = Grid2D::new(h, w, clipped)?;
    let s = (frontend.lum_adapt_frac * h.min(w) as f64).max(2.0);
    let lbar = gaussian_filter_f64(&grid, s, BorderMode::Reflect)?;
    let mut out = Vec::with_capacity(h * w);
    for (&l, &lb) in grid.data().iter().zip(lbar.data()) {
        let den = l + frontend.lum_adapt_l0 + frontend.lum_adapt_a * lb + TINY;
        out.push((l / den) as f32);
    }
    Grid2D::new(h, w, out)
}

/// Absolute difference from a Gaussian surround (`filters.color_contrast`).
pub fn color_contrast(channel: &Grid2D<f32>, radius: f64) -> Result<Grid2D<f32>, FeatureError> {
    let surround = gaussian_filter_f32(channel, radius / 2.0, BorderMode::Reflect)?;
    Grid2D::new(
        channel.height(),
        channel.width(),
        channel
            .data()
            .iter()
            .zip(surround.data())
            .map(|(&a, &b)| (a - b).abs())
            .collect(),
    )
}

// ---------------------------------------------------------------------------
// Illuminant estimate and colour constancy

fn rgb01(rgb: &RgbImage) -> Vec<[f64; 3]> {
    let mut out: Vec<[f64; 3]> = rgb
        .data()
        .iter()
        .map(|p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
        .collect();
    let mut m = f64::NEG_INFINITY;
    for p in &out {
        for &v in p {
            if v.is_nan() {
                m = f64::NAN;
            } else if v > m {
                m = v;
            }
        }
    }
    if m > 1.5 {
        for p in &mut out {
            for v in p.iter_mut() {
                *v /= 255.0;
            }
        }
    }
    out
}

fn clipped_srgb01(rgb: &RgbImage) -> Vec<[f64; 3]> {
    let mut v = rgb01(rgb);
    for p in &mut v {
        for c in p.iter_mut() {
            *c = c.clamp(0.0, 1.0);
        }
    }
    v
}

fn illuminant_from_srgb(srgb: &[[f64; 3]], top_frac: f64) -> [f32; 3] {
    let n = srgb.len();
    let mut lin = Vec::with_capacity(n);
    let mut lum = Vec::with_capacity(n);
    for p in srgb {
        let l = [
            srgb_to_linear_f64_value(p[0]),
            srgb_to_linear_f64_value(p[1]),
            srgb_to_linear_f64_value(p[2]),
        ];
        let y = l[0] * BT709_Y[0] + l[1] * BT709_Y[1] + l[2] * BT709_Y[2];
        lum.push(y as f32);
        lin.push(l);
    }
    if n == 0 {
        return [1.0, 1.0, 1.0];
    }
    let raw_k = ((n as f64) * top_frac) as i64;
    let k = raw_k.max(1) as usize;
    let k = k.min(n);
    let mut sorted = lum.clone();
    sorted.sort_by(f32::total_cmp);
    let thresh = sorted[n - k];
    let mut mean = [0.0_f64; 3];
    let mut count = 0usize;
    for i in 0..n {
        if lum[i] >= thresh {
            mean[0] += lin[i][0];
            mean[1] += lin[i][1];
            mean[2] += lin[i][2];
            count += 1;
        }
    }
    if count == 0 {
        return [1.0, 1.0, 1.0];
    }
    let cnt = count as f64;
    let mean = [mean[0] / cnt, mean[1] / cnt, mean[2] / cnt];
    let m = mean[0].max(mean[1]).max(mean[2]);
    if m > 0.0 {
        [
            (mean[0] / m) as f32,
            (mean[1] / m) as f32,
            (mean[2] / m) as f32,
        ]
    } else {
        [1.0, 1.0, 1.0]
    }
}

/// Mean linear-light RGB of the brightest `top_frac` pixels by BT.709
/// luminance, normalised so its max component is 1
/// (`filters.illuminant_estimate`).
pub fn illuminant_estimate(rgb: &RgbImage, top_frac: f64) -> Result<[f32; 3], FeatureError> {
    let srgb = clipped_srgb01(rgb);
    Ok(illuminant_from_srgb(&srgb, top_frac))
}

/// Von Kries illuminant normalisation in linear light, re-encoded to sRGB
/// (`filters.color_constancy`).
pub fn color_constancy(rgb: &RgbImage, top_frac: f64) -> Result<RgbImage, FeatureError> {
    let (h, w) = (rgb.height(), rgb.width());
    let srgb = clipped_srgb01(rgb);
    let illum = illuminant_from_srgb(&srgb, top_frac);
    let mut out = Vec::with_capacity(h * w);
    for p in &srgb {
        let mut px = [0.0_f32; 3];
        for c in 0..3 {
            let lin = srgb_to_linear_f64_value(p[c]);
            let den = f64::from(illum[c]).max(1e-6);
            let corrected = (lin / den).max(0.0);
            let encoded = linear_to_srgb_f64_value(corrected);
            px[c] = encoded.clamp(0.0, 1.0) as f32;
        }
        out.push(px);
    }
    RgbImage::new(h, w, out)
}

// ---------------------------------------------------------------------------
// Opponent retinex (`filters.compute_opponent_retinex`)

/// Log-opponent Retinex channels (all float64).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetinexChannels {
    /// Luminance log-opponent, `tanh`-compressed.
    pub lum_comp: Grid2D<f64>,
    /// Red-green log-opponent, `tanh`-compressed.
    pub rg_comp: Grid2D<f64>,
    /// Blue-yellow log-opponent, `tanh`-compressed.
    pub by_comp: Grid2D<f64>,
    /// Normalised saturation in [0, 1].
    pub sat_norm: Grid2D<f64>,
    /// Hue in [0, 2*pi), zero below the achromatic epsilon.
    pub hue: Grid2D<f64>,
}

fn rem_positive_zero(x: f64, modulus: f64) -> f64 {
    let r = x.rem_euclid(modulus);
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

/// Compute Retinex-normalised log-opponent (Weber-scaled) channels
/// (`filters.compute_opponent_retinex`).
pub fn compute_opponent_retinex(
    rgb: &RgbImage,
    extraction_scale: f64,
    colour: &ColourParams,
) -> Result<RetinexChannels, FeatureError> {
    let (h, w) = (rgb.height(), rgb.width());
    let eps = 1e-4;
    let scale = if rgb_max(rgb) > 1.0 { 255.0 } else { 1.0 };
    let mut rgb_float = Vec::with_capacity(h * w);
    for p in rgb.data() {
        rgb_float.push([
            (f64::from(p[0]) / scale).max(0.0),
            (f64::from(p[1]) / scale).max(0.0),
            (f64::from(p[2]) / scale).max(0.0),
        ]);
    }
    let mut log_l = vec![0.0_f64; h * w];
    let mut log_m = vec![0.0_f64; h * w];
    let mut log_s = vec![0.0_f64; h * w];
    for i in 0..h * w {
        let lin = [
            srgb_to_linear_f64_value(rgb_float[i][0]),
            srgb_to_linear_f64_value(rgb_float[i][1]),
            srgb_to_linear_f64_value(rgb_float[i][2]),
        ];
        let mut xyz = [0.0_f64; 3];
        for r in 0..3 {
            xyz[r] = lin[0] * M_SRGB_TO_XYZ[r][0]
                + lin[1] * M_SRGB_TO_XYZ[r][1]
                + lin[2] * M_SRGB_TO_XYZ[r][2];
        }
        let mut lms = [0.0_f64; 3];
        for r in 0..3 {
            lms[r] = xyz[0] * M_XYZ_TO_LMS[r][0]
                + xyz[1] * M_XYZ_TO_LMS[r][1]
                + xyz[2] * M_XYZ_TO_LMS[r][2];
        }
        log_l[i] = (lms[0].max(0.0) + eps).ln();
        log_m[i] = (lms[1].max(0.0) + eps).ln();
        log_s[i] = (lms[2].max(0.0) + eps).ln();
    }
    let log_l = Grid2D::new(h, w, log_l)?;
    let log_m = Grid2D::new(h, w, log_m)?;
    let log_s = Grid2D::new(h, w, log_s)?;

    let sigma_fine = (extraction_scale * colour.color_retinex_sigma_fine_ratio).max(1.0);
    let sigma_coarse = (sigma_fine * colour.color_retinex_sigma_coarse_ratio).max(2.0);
    let s_ill = (colour.color_illum_frac * h.min(w) as f64)
        .max(sigma_fine)
        .max(2.0);
    let illum_l = gaussian_filter_f64(&log_l, s_ill, BorderMode::Reflect)?;
    let illum_m = gaussian_filter_f64(&log_m, s_ill, BorderMode::Reflect)?;
    let illum_s = gaussian_filter_f64(&log_s, sigma_coarse.max(s_ill), BorderMode::Reflect)?;

    let sub = |a: &Grid2D<f64>, b: &Grid2D<f64>| {
        Grid2D::new(
            h,
            w,
            a.data()
                .iter()
                .zip(b.data())
                .map(|(&x, &y)| x - y)
                .collect(),
        )
    };
    let r_l = sub(&log_l, &illum_l)?;
    let r_m = sub(&log_m, &illum_m)?;
    let r_s = sub(&log_s, &illum_s)?;

    let sigma_smooth = (0.1 * sigma_fine).max(1.0);
    let r_l = gaussian_filter_f64(&r_l, sigma_smooth, BorderMode::Reflect)?;
    let r_m = gaussian_filter_f64(&r_m, sigma_smooth, BorderMode::Reflect)?;
    let r_s = gaussian_filter_f64(&r_s, sigma_smooth, BorderMode::Reflect)?;

    let alpha_lm = colour.color_log_opponent_alpha_lm;
    let alpha_s = colour.color_log_opponent_alpha_s;
    let mut lum_raw = Vec::with_capacity(h * w);
    let mut rg_raw = Vec::with_capacity(h * w);
    let mut by_raw = Vec::with_capacity(h * w);
    for i in 0..h * w {
        let rl = r_l.data()[i];
        let rm = r_m.data()[i];
        let rs = r_s.data()[i];
        lum_raw.push((rl + rm).min(2.5 * alpha_lm).max(-2.5 * alpha_lm));
        rg_raw.push((rl - rm).min(2.5 * alpha_lm).max(-2.5 * alpha_lm));
        let by_w = (rs - (rl + rm) / 2.0) * colour.color_by_weight;
        by_raw.push(by_w.min(2.5 * alpha_s).max(-2.5 * alpha_s));
    }

    let mut hue = Vec::with_capacity(h * w);
    let mut sat_norm = Vec::with_capacity(h * w);
    let mut lum_comp = Vec::with_capacity(h * w);
    let mut rg_comp = Vec::with_capacity(h * w);
    let mut by_comp = Vec::with_capacity(h * w);
    for i in 0..h * w {
        let rg = rg_raw[i];
        let by = by_raw[i];
        let h_val = rem_positive_zero(by.atan2(rg), 2.0 * PI);
        let sat_raw = (rg * rg + by * by).sqrt();
        hue.push(if sat_raw < colour.color_achromatic_eps {
            0.0
        } else {
            h_val
        });
        sat_norm.push((sat_raw / colour.color_sat_scale).clamp(0.0, 1.0));
        lum_comp.push((lum_raw[i] / alpha_lm).tanh());
        rg_comp.push((rg / alpha_lm).tanh());
        by_comp.push((by / alpha_s).tanh());
    }
    Ok(RetinexChannels {
        lum_comp: Grid2D::new(h, w, lum_comp)?,
        rg_comp: Grid2D::new(h, w, rg_comp)?,
        by_comp: Grid2D::new(h, w, by_comp)?,
        sat_norm: Grid2D::new(h, w, sat_norm)?,
        hue: Grid2D::new(h, w, hue)?,
    })
}

// ---------------------------------------------------------------------------
// Python-compatible rounding

/// Python `round(x, ndigits)` for a float: correctly rounded decimal output
/// with ties to even.
pub fn round_digits(x: f64, digits: i32) -> f64 {
    if !x.is_finite() {
        return x;
    }
    if digits >= 0 {
        let s = format!("{:.*}", digits as usize, x);
        s.parse::<f64>().unwrap_or(x)
    } else {
        let factor = 10f64.powi(-digits);
        (x / factor).round_ties_even() * factor
    }
}

/// Python `round(x)` to an integer: ties to even.
pub fn round_ties_even_i64(x: f64) -> i64 {
    x.round_ties_even() as i64
}
