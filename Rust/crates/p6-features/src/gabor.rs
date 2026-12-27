//! V1 Gabor filter bank and its responses (`perception/filters.py::GaborBank`,
//! `_gabor_kernel`, `compute_responses`).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::filters::{convolve_same_f32, pairwise_sum_f64};
use crate::image::Grid2D;
use crate::FeatureError;
use p6_core::config::FrontEndParams;

/// NumPy `np.geomspace(start, stop, num)` for float64 endpoints.
///
/// Uses `10 ** linspace(log10(start), log10(stop), num)`, with the first and
/// last elements overwritten by the exact endpoints when `num > 1`.
pub fn geomspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return Vec::new();
    }
    let log_start = start.log10();
    let log_stop = stop.log10();
    if num == 1 {
        return vec![start];
    }
    let step = (log_stop - log_start) / (num - 1) as f64;
    let mut out: Vec<f64> = (0..num)
        .map(|i| {
            let y = i as f64 * step + log_start;
            10f64.powf(y)
        })
        .collect();
    out[0] = start;
    out[num - 1] = stop;
    out
}

/// A default Gabor bank: `kernels` is the zero-padded bank of shape
/// `(n_theta, n_sf, n_phases, max_size, max_size)` in float32 row-major order,
/// with `theta` and `sf` as float32 vectors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GaborBank {
    n_theta: usize,
    n_sf: usize,
    n_phases: usize,
    max_size: usize,
    kernels: Vec<f32>,
    theta: Vec<f32>,
    sf: Vec<f32>,
}

impl GaborBank {
    /// Build the bank for a front-end scale (`GaborBank.build_default`).
    ///
    /// `scale` is `_front_end_scale(h, w)` of the frame: the spatial-frequency
    /// band is divided by it so the bank stays tuned to the same physical
    /// structures at any resolution. Kernel sizes are capped by an odd-scaled
    /// `gabor_kernel_max`.
    pub fn build_default(scale: f64, params: &FrontEndParams) -> Result<Self, FeatureError> {
        let n_theta = params.gabor_n_theta as usize;
        let n_sf = params.gabor_n_sf as usize;
        if n_theta == 0 {
            return Err(FeatureError::InvalidParameter {
                name: "gabor_n_theta",
                requirement: ">= 1",
                value: params.gabor_n_theta as f64,
            });
        }
        if n_sf == 0 {
            return Err(FeatureError::InvalidParameter {
                name: "gabor_n_sf",
                requirement: ">= 1",
                value: params.gabor_n_sf as f64,
            });
        }
        let n_phases = 2usize;
        let s = scale.max(1e-6);
        let sfs = geomspace(params.gabor_sf_min / s, params.gabor_sf_max / s, n_sf);
        let phases = [0.0_f64, PI / 2.0];
        struct Spec {
            isf: usize,
            sf: f64,
            sx: f64,
            sy: f64,
            size: usize,
        }
        let mut specs = Vec::with_capacity(n_sf);
        let mut max_size = 1usize;
        for (isf, &sf) in sfs.iter().enumerate() {
            let sx = params.gabor_sigma_x_frac / sf;
            let sy = sx / params.gabor_aspect;
            let sigma_for_size = if params.gabor_kernel_size_from_max_sigma {
                sx.max(sy)
            } else {
                sx
            };
            let mut size = 2 * (3.0 * sigma_for_size).ceil() as usize + 1;
            let mut cap = crate::filters::round_ties_even_i64(
                f64::from(params.gabor_kernel_max) * s.max(1.0),
            );
            if cap % 2 == 0 {
                cap += 1;
            }
            let cap = cap.max(1) as usize;
            size = size.min(cap);
            if size % 2 == 0 {
                size += 1;
            }
            max_size = max_size.max(size);
            specs.push(Spec {
                isf,
                sf,
                sx,
                sy,
                size,
            });
        }
        let mut kernels = vec![0.0_f32; n_theta * n_sf * n_phases * max_size * max_size];
        let stride_isf = n_phases * max_size * max_size;
        let stride_it = n_sf * stride_isf;
        let stride_ip = max_size * max_size;
        for spec in &specs {
            let off = (max_size - spec.size) / 2;
            for it in 0..n_theta {
                let theta = it as f64 * PI / n_theta as f64;
                for (ip, &phase) in phases.iter().enumerate() {
                    let k = gabor_kernel(theta, spec.sf, phase, spec.sx, spec.sy, spec.size);
                    for y in 0..spec.size {
                        for x in 0..spec.size {
                            let idx = it * stride_it
                                + spec.isf * stride_isf
                                + ip * stride_ip
                                + (y + off) * max_size
                                + (x + off);
                            kernels[idx] = k[y * spec.size + x];
                        }
                    }
                }
            }
        }
        let theta: Vec<f32> = (0..n_theta)
            .map(|k| (k as f64 * PI / n_theta as f64) as f32)
            .collect();
        let sf: Vec<f32> = sfs.iter().map(|&v| v as f32).collect();
        Ok(Self {
            n_theta,
            n_sf,
            n_phases,
            max_size,
            kernels,
            theta,
            sf,
        })
    }

    /// Number of orientations.
    pub fn n_theta(&self) -> usize {
        self.n_theta
    }

    /// Number of spatial-frequency bands.
    pub fn n_sf(&self) -> usize {
        self.n_sf
    }

    /// Number of quadrature phases (always 2).
    pub fn n_phases(&self) -> usize {
        self.n_phases
    }

    /// Side length of the zero-padded kernels.
    pub fn max_size(&self) -> usize {
        self.max_size
    }

    /// Raw padded kernel buffer, shape `(n_theta, n_sf, n_phases, max_size, max_size)`.
    pub fn kernels_data(&self) -> &[f32] {
        &self.kernels
    }

    /// Orientation vector (radians, float32).
    pub fn theta(&self) -> &[f32] {
        &self.theta
    }

    /// Spatial-frequency vector (cycles per pixel, float32).
    pub fn sf(&self) -> &[f32] {
        &self.sf
    }

    /// One padded kernel as a `max_size x max_size` grid.
    pub fn kernel(&self, it: usize, isf: usize, ip: usize) -> Result<Grid2D<f32>, FeatureError> {
        let dims = [self.n_theta, self.n_sf, self.n_phases];
        if it >= dims[0] || isf >= dims[1] || ip >= dims[2] {
            return Err(FeatureError::ShapeMismatch {
                context: "GaborBank::kernel".to_string(),
                expected: format!("it < {}, isf < {}, ip < {}", dims[0], dims[1], dims[2]),
                got: format!("it={it}, isf={isf}, ip={ip}"),
            });
        }
        let stride_isf = self.n_phases * self.max_size * self.max_size;
        let stride_it = self.n_sf * stride_isf;
        let stride_ip = self.max_size * self.max_size;
        let base = it * stride_it + isf * stride_isf + ip * stride_ip;
        Grid2D::new(
            self.max_size,
            self.max_size,
            self.kernels[base..base + stride_ip].to_vec(),
        )
    }
}

/// One oriented Gabor kernel (`filters._gabor_kernel`): a Gaussian envelope
/// times a cosine carrier, mean-subtracted and unit-normalised in float64,
/// returned as float32 row-major `size x size`.
#[allow(clippy::too_many_arguments)]
pub fn gabor_kernel(
    theta: f64,
    sf: f64,
    phase: f64,
    sigma_x: f64,
    sigma_y: f64,
    size: usize,
) -> Vec<f32> {
    let half = size as f64 / 2.0;
    let start = -half + 0.5;
    let g: Vec<f64> = (0..size).map(|i| start + i as f64).collect();
    let ct = theta.cos();
    let st = theta.sin();
    let mut k = vec![0.0_f64; size * size];
    for (i, &a0) in g.iter().enumerate() {
        for (j, &a1) in g.iter().enumerate() {
            let x_t = a0 * ct - a1 * st;
            let y_t = a0 * st + a1 * ct;
            let env = (-0.5 * ((x_t / sigma_x).powi(2) + (y_t / sigma_y).powi(2))).exp();
            let carrier = (2.0 * PI * sf * x_t + phase).cos();
            k[i * size + j] = env * carrier;
        }
    }
    let mean = pairwise_sum_f64(&k) / k.len() as f64;
    for v in &mut k {
        *v -= mean;
    }
    let squares: Vec<f64> = k.iter().map(|v| v * v).collect();
    let n = pairwise_sum_f64(&squares).sqrt();
    if n > 0.0 {
        for v in &mut k {
            *v /= n;
        }
    }
    k.iter().map(|&v| v as f32).collect()
}

/// Gabor responses of one channel (`filters.compute_responses`).
///
/// `simple` has shape `(n_theta, n_sf, n_phases, H, W)`, `complex_` and
/// `phase` have shape `(n_theta, n_sf, H, W)`, all float32 row-major.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GaborResponses {
    n_theta: usize,
    n_sf: usize,
    n_phases: usize,
    height: usize,
    width: usize,
    simple: Vec<f32>,
    complex_: Vec<f32>,
    phase: Vec<f32>,
}

impl GaborResponses {
    /// Number of orientations.
    pub fn n_theta(&self) -> usize {
        self.n_theta
    }

    /// Number of spatial-frequency bands.
    pub fn n_sf(&self) -> usize {
        self.n_sf
    }

    /// Number of phases.
    pub fn n_phases(&self) -> usize {
        self.n_phases
    }

    /// Image height.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Image width.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Raw simple-cell buffer, shape `(n_theta, n_sf, n_phases, H, W)`.
    pub fn simple_data(&self) -> &[f32] {
        &self.simple
    }

    /// Raw complex-cell energy buffer, shape `(n_theta, n_sf, H, W)`.
    pub fn complex_data(&self) -> &[f32] {
        &self.complex_
    }

    /// Raw phase buffer, shape `(n_theta, n_sf, H, W)`.
    pub fn phase_data(&self) -> &[f32] {
        &self.phase
    }

    /// Contiguous `H*W` slice of simple responses for one `(it, isf, ip)`.
    pub fn simple_at(&self, it: usize, isf: usize, ip: usize) -> Result<&[f32], FeatureError> {
        let plane = self.height * self.width;
        let idx = (it * self.n_sf + isf) * self.n_phases + ip;
        self.simple
            .get(idx * plane..(idx + 1) * plane)
            .ok_or_else(|| FeatureError::ShapeMismatch {
                context: "GaborResponses::simple_at".to_string(),
                expected: format!(
                    "it < {}, isf < {}, ip < {}",
                    self.n_theta, self.n_sf, self.n_phases
                ),
                got: format!("it={it}, isf={isf}, ip={ip}"),
            })
    }

    /// Contiguous `H*W` slice of complex energy for one `(it, isf)`.
    pub fn complex_at(&self, it: usize, isf: usize) -> Result<&[f32], FeatureError> {
        let plane = self.height * self.width;
        let idx = it * self.n_sf + isf;
        self.complex_
            .get(idx * plane..(idx + 1) * plane)
            .ok_or_else(|| FeatureError::ShapeMismatch {
                context: "GaborResponses::complex_at".to_string(),
                expected: format!("it < {}, isf < {}", self.n_theta, self.n_sf),
                got: format!("it={it}, isf={isf}"),
            })
    }

    /// Contiguous `H*W` slice of phase for one `(it, isf)`.
    pub fn phase_at(&self, it: usize, isf: usize) -> Result<&[f32], FeatureError> {
        let plane = self.height * self.width;
        let idx = it * self.n_sf + isf;
        self.phase
            .get(idx * plane..(idx + 1) * plane)
            .ok_or_else(|| FeatureError::ShapeMismatch {
                context: "GaborResponses::phase_at".to_string(),
                expected: format!("it < {}, isf < {}", self.n_theta, self.n_sf),
                got: format!("it={it}, isf={isf}"),
            })
    }

    /// Complex energy for one `(it, isf)` as a grid.
    pub fn complex_grid(&self, it: usize, isf: usize) -> Result<Grid2D<f32>, FeatureError> {
        Grid2D::new(self.height, self.width, self.complex_at(it, isf)?.to_vec())
    }
}

/// The sigma in pixels of one bank band `isf` (`local_difference.bank_sigma`).
///
/// The band frequency is read from the bank's float32 `sf` vector and widened
/// to float64 before the division, exactly as Python does.
pub fn bank_sigma(
    bank: &GaborBank,
    isf: usize,
    frontend: &FrontEndParams,
) -> Result<f64, FeatureError> {
    let sf = *bank
        .sf()
        .get(isf)
        .ok_or_else(|| FeatureError::ShapeMismatch {
            context: "bank_sigma".to_string(),
            expected: format!("isf < {}", bank.sf().len()),
            got: format!("isf={isf}"),
        })?;
    Ok(frontend.gabor_sigma_x_frac / f64::from(sf).max(1e-9))
}

/// Run the whole bank on one float32 channel (`filters.compute_responses`).
///
/// Each kernel response is a reflect-padded convolution; the direct SciPy path
/// is used while the kernel side is at most `frontend.fft_kernel_threshold`.
pub fn compute_responses(
    bank: &GaborBank,
    img: &Grid2D<f32>,
    frontend: &FrontEndParams,
) -> Result<GaborResponses, FeatureError> {
    let nt = bank.n_theta();
    let nsf = bank.n_sf();
    let nph = bank.n_phases();
    let (h, w) = (img.height(), img.width());
    let plane = h * w;
    let mut simple = vec![0.0_f32; nt * nsf * nph * plane];
    for it in 0..nt {
        for isf in 0..nsf {
            for ip in 0..nph {
                let kernel = bank.kernel(it, isf, ip)?;
                let resp = convolve_same_f32(img, &kernel, frontend.fft_kernel_threshold)?;
                let base = ((it * nsf + isf) * nph + ip) * plane;
                simple[base..base + plane].copy_from_slice(resp.data());
            }
        }
    }
    let mut complex_ = vec![0.0_f32; nt * nsf * plane];
    let mut phase = vec![0.0_f32; nt * nsf * plane];
    for it in 0..nt {
        for isf in 0..nsf {
            let idx = it * nsf + isf;
            let s0_base = (idx * nph) * plane;
            let s1_base = s0_base + plane;
            let out_base = idx * plane;
            for p in 0..plane {
                let s0 = simple[s0_base + p];
                let s1 = simple[s1_base + p];
                complex_[out_base + p] = (s0 * s0 + s1 * s1).sqrt();
                phase[out_base + p] = s1.atan2(s0);
            }
        }
    }
    Ok(GaborResponses {
        n_theta: nt,
        n_sf: nsf,
        n_phases: nph,
        height: h,
        width: w,
        simple,
        complex_,
        phase,
    })
}
