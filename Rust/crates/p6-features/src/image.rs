//! Flat row-major 2D grids, RGB images and the image operations of
//! `core/spatial.py` (`normalize_2d`, `_blur_2x`, `build_pyramid`).
//!
//! Python uses NumPy float32 arrays and SciPy's half-sample symmetric
//! boundary (`mode="reflect"`, equal to `np.pad(..., mode="symmetric")`).
//! Every stage that Python stores in float32 is rounded to float32 here too,
//! so golden parity is bit-level rather than merely close.

use serde::{Deserialize, Serialize};

use crate::filters::gaussian_filter_f32;
use crate::FeatureError;
use p6_core::config::LensParams;

/// Boundary extension used by SciPy filters.
///
/// `Reflect` is SciPy's `mode="reflect"`: the half-sample symmetric extension
/// `(d c b a | a b c d | d c b a)` (edge pixel duplicated, equal to NumPy's
/// `mode="symmetric"`). `Nearest` repeats the edge pixel
/// (`a a a a | a b c d | d d d d`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BorderMode {
    /// Half-sample symmetric extension (SciPy `reflect`).
    #[default]
    Reflect,
    /// Replicate the nearest edge pixel (SciPy `nearest`).
    Nearest,
}

/// A checked, row-major 2D grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Grid2D<T> {
    height: usize,
    width: usize,
    data: Vec<T>,
}

impl<T> Grid2D<T> {
    /// Build a grid from row-major data. Zero dimensions and length
    /// mismatches are errors.
    pub fn new(height: usize, width: usize, data: Vec<T>) -> Result<Self, FeatureError> {
        if height == 0 || width == 0 {
            return Err(FeatureError::EmptyDimensions);
        }
        let expected = height
            .checked_mul(width)
            .ok_or(FeatureError::InvalidParameter {
                name: "grid_shape",
                requirement: "fit in usize",
                value: f64::NAN,
            })?;
        if data.len() != expected {
            return Err(FeatureError::ShapeMismatch {
                context: "Grid2D".to_string(),
                expected: format!("{height}x{width}={expected}"),
                got: format!("{}", data.len()),
            });
        }
        Ok(Self {
            height,
            width,
            data,
        })
    }

    /// Build a grid from a function of `(y, x)`.
    pub fn from_fn(
        height: usize,
        width: usize,
        mut f: impl FnMut(usize, usize) -> T,
    ) -> Result<Self, FeatureError> {
        if height == 0 || width == 0 {
            return Err(FeatureError::EmptyDimensions);
        }
        let mut data = Vec::with_capacity(height * width);
        for y in 0..height {
            for x in 0..width {
                data.push(f(y, x));
            }
        }
        Ok(Self {
            height,
            width,
            data,
        })
    }

    /// Internal constructor for shapes already validated by the caller.
    pub(crate) fn from_parts_unchecked(height: usize, width: usize, data: Vec<T>) -> Self {
        debug_assert_eq!(data.len(), height * width);
        debug_assert!(height > 0 && width > 0);
        Self {
            height,
            width,
            data,
        }
    }

    /// Row count.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Column count.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Number of cells.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// True when the grid has no cells (never true for a constructed grid).
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Row-major buffer.
    pub fn data(&self) -> &[T] {
        &self.data
    }

    /// Mutable row-major buffer.
    pub fn data_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Checked cell access.
    pub fn get(&self, y: usize, x: usize) -> Option<&T> {
        if y < self.height && x < self.width {
            Some(&self.data[y * self.width + x])
        } else {
            None
        }
    }

    /// Checked mutable cell access.
    pub fn get_mut(&mut self, y: usize, x: usize) -> Option<&mut T> {
        if y < self.height && x < self.width {
            let idx = y * self.width + x;
            Some(&mut self.data[idx])
        } else {
            None
        }
    }

    /// Row slice, checked.
    pub fn row(&self, y: usize) -> Option<&[T]> {
        if y < self.height {
            let start = y * self.width;
            Some(&self.data[start..start + self.width])
        } else {
            None
        }
    }

    /// Map every cell into a new grid.
    pub fn map<U>(&self, mut f: impl FnMut(&T) -> U) -> Grid2D<U> {
        let data = self.data.iter().map(&mut f).collect();
        Grid2D {
            height: self.height,
            width: self.width,
            data,
        }
    }
}

impl Grid2D<f32> {
    /// A grid of zeros.
    pub fn zeros(height: usize, width: usize) -> Result<Self, FeatureError> {
        Self::filled(height, width, 0.0)
    }

    /// A grid filled with one value.
    pub fn filled(height: usize, width: usize, value: f32) -> Result<Self, FeatureError> {
        if height == 0 || width == 0 {
            return Err(FeatureError::EmptyDimensions);
        }
        Ok(Self {
            height,
            width,
            data: vec![value; height * width],
        })
    }
}

impl Grid2D<f64> {
    /// A grid of zeros.
    pub fn zeros(height: usize, width: usize) -> Result<Self, FeatureError> {
        if height == 0 || width == 0 {
            return Err(FeatureError::EmptyDimensions);
        }
        Ok(Self {
            height,
            width,
            data: vec![0.0; height * width],
        })
    }
}

/// A checked 3-channel RGB image with float32 channels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RgbImage {
    height: usize,
    width: usize,
    data: Vec<[f32; 3]>,
}

impl RgbImage {
    /// Build from row-major RGB pixels.
    pub fn new(height: usize, width: usize, data: Vec<[f32; 3]>) -> Result<Self, FeatureError> {
        if height == 0 || width == 0 {
            return Err(FeatureError::EmptyDimensions);
        }
        let expected = height * width;
        if data.len() != expected {
            return Err(FeatureError::ShapeMismatch {
                context: "RgbImage".to_string(),
                expected: format!("{height}x{width}={expected}"),
                got: format!("{}", data.len()),
            });
        }
        Ok(Self {
            height,
            width,
            data,
        })
    }

    /// Build from packed 8-bit RGB bytes (`height * width * 3`), scaling by
    /// `1 / 255` in float32 exactly as the Python front end does.
    pub fn from_rgb8(height: usize, width: usize, bytes: &[u8]) -> Result<Self, FeatureError> {
        if height == 0 || width == 0 {
            return Err(FeatureError::EmptyDimensions);
        }
        let pixels = height * width;
        if bytes.len() != pixels * 3 {
            return Err(FeatureError::ShapeMismatch {
                context: "RgbImage::from_rgb8".to_string(),
                expected: format!("{}", pixels * 3),
                got: format!("{}", bytes.len()),
            });
        }
        let mut data = Vec::with_capacity(pixels);
        for i in 0..pixels {
            let r = f32::from(bytes[3 * i]) / 255.0_f32;
            let g = f32::from(bytes[3 * i + 1]) / 255.0_f32;
            let b = f32::from(bytes[3 * i + 2]) / 255.0_f32;
            data.push([r, g, b]);
        }
        Ok(Self {
            height,
            width,
            data,
        })
    }

    /// Row count.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Column count.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Row-major pixels.
    pub fn data(&self) -> &[[f32; 3]] {
        &self.data
    }

    /// Checked pixel access.
    pub fn get(&self, y: usize, x: usize) -> Option<&[f32; 3]> {
        if y < self.height && x < self.width {
            Some(&self.data[y * self.width + x])
        } else {
            None
        }
    }

    /// One channel (`0` = R, `1` = G, `2` = B) as a grid.
    pub fn channel(&self, channel: usize) -> Result<Grid2D<f32>, FeatureError> {
        if channel >= 3 {
            return Err(FeatureError::InvalidParameter {
                name: "channel",
                requirement: "0, 1 or 2",
                value: channel as f64,
            });
        }
        let data = self.data.iter().map(|p| p[channel]).collect();
        Grid2D::new(self.height, self.width, data)
    }

    /// Largest channel value in the image (`None` only for an empty image,
    /// which a constructed image never is).
    pub fn max_value(&self) -> f32 {
        let mut m = f32::NEG_INFINITY;
        for p in &self.data {
            for &v in p {
                if v.is_nan() {
                    return f32::NAN;
                }
                if v > m {
                    m = v;
                }
            }
        }
        m
    }
}

/// Reflect an array index about the array edge (SciPy `mode="reflect"`).
pub(crate) fn reflect_index(index: isize, len: usize) -> usize {
    if len == 1 {
        return 0;
    }
    let n = len as isize;
    let period = 2 * n;
    let mut i = index.rem_euclid(period);
    if i >= n {
        i = period - 1 - i;
    }
    i as usize
}

/// Clamp an array index to the array (SciPy `mode="nearest"`).
pub(crate) fn nearest_index(index: isize, len: usize) -> usize {
    if index < 0 {
        0
    } else if index >= len as isize {
        len - 1
    } else {
        index as usize
    }
}

/// Map an out-of-range index under the chosen boundary mode.
pub(crate) fn map_index(index: isize, len: usize, mode: BorderMode) -> usize {
    match mode {
        BorderMode::Reflect => reflect_index(index, len),
        BorderMode::Nearest => nearest_index(index, len),
    }
}

/// Divisive normalization with an isotropic Gaussian pool (`core/spatial.py`).
///
/// `response` is float32. The pool is a reflect-boundary Gaussian filter of
/// the response, and the result is `response / (sigma + pooled)` in float32.
pub fn normalize_2d(
    response: &Grid2D<f32>,
    sigma: Option<f64>,
    pool_radius: Option<f64>,
    params: &LensParams,
) -> Result<Grid2D<f32>, FeatureError> {
    let sigma = sigma.unwrap_or(params.divisive_sigma);
    let pool_radius = pool_radius.unwrap_or(params.divisive_pool_radius);
    let pooled = gaussian_filter_f32(response, pool_radius, BorderMode::Reflect)?;
    let sigma32 = sigma as f32;
    let mut out = Vec::with_capacity(response.len());
    for (&r, &p) in response.data().iter().zip(pooled.data()) {
        out.push(r / (sigma32 + p));
    }
    Grid2D::new(response.height(), response.width(), out)
}

/// Blur with a sigma-1 reflect-boundary Gaussian and keep every second pixel
/// (`core/spatial.py::_blur_2x`).
pub fn blur_2x(img: &Grid2D<f32>) -> Result<Grid2D<f32>, FeatureError> {
    let blurred = gaussian_filter_f32(img, 1.0, BorderMode::Reflect)?;
    let h = img.height().div_ceil(2);
    let w = img.width().div_ceil(2);
    let mut data = Vec::with_capacity(h * w);
    for y in (0..img.height()).step_by(2) {
        for x in (0..img.width()).step_by(2) {
            data.push(*blurred.get(y, x).expect("blurred grid keeps input shape"));
        }
    }
    Grid2D::new(h, w, data)
}

/// Gaussian pyramid; level 0 is the float32 input, each next level halves
/// (`core/spatial.py::build_pyramid`).
///
/// `n_levels = None` (or `Some(0)`, matching Python's `n_levels or default`)
/// uses `params.pyramid_n_levels`.
pub fn build_pyramid(
    img: &Grid2D<f32>,
    n_levels: Option<usize>,
    params: &LensParams,
) -> Result<Vec<Grid2D<f32>>, FeatureError> {
    let levels = match n_levels {
        None | Some(0) => params.pyramid_n_levels as usize,
        Some(n) => n,
    };
    let mut out = Vec::with_capacity(levels);
    if levels == 0 {
        return Ok(out);
    }
    out.push(img.clone());
    for _ in 1..levels {
        let next = blur_2x(out.last().expect("at least one level"))?;
        out.push(next);
    }
    Ok(out)
}
