//! The dense local-difference field (`perception/local_difference.py`).
//!
//! A node wherever the local content differs from its neighbourhood, at
//! several Gabor scales, at every location the Weber-normalised difference
//! clears a threshold. A uniform region produces nothing; a shading gradient,
//! a colour edge, a texture boundary and a contour produce nodes.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::filters::{
    gaussian_filter_f32, mean_f32, median_f32, pairwise_sum_f64, planes_from_rgb, round_digits,
};
use crate::gabor::{bank_sigma, compute_responses, GaborBank};
use crate::image::{map_index, BorderMode, Grid2D, RgbImage};
use crate::FeatureError;
use p6_core::config::{Config, DenseNormaliser};

/// The class name every dense node's signature carries.
pub const DENSE_CLASS: &str = "DENSE_FIELD";

/// Scales used, as indices into the Gabor bank's spatial-frequency axis.
pub const DENSE_SCALES: [usize; 3] = [0, 2, 4];

/// Pool radius as a fraction of the scale's own sigma.
pub const POOL_FRAC: f64 = 0.5;
/// Centre radius as a fraction of the scale's own sigma.
pub const CENTRE_FRAC: f64 = 0.5;
/// Surround radius as a fraction of the scale's own sigma.
pub const SURROUND_FRAC: f64 = 1.5;
/// Threshold on the normalised local difference.
pub const DENSE_TAU: f64 = 0.25;
/// Local-maximum footprint as a fraction of the scale's sigma.
pub const PEAK_FRAC: f64 = 0.75;
/// Greedy packing spacing as a fraction of the scale's sigma.
pub const MIN_SPACING_FRAC: f64 = 1.5;
/// The pre-fix control: peaks only, no packing.
pub const DENSE_PEAK_ONLY: bool = false;
/// Floor on the Weber denominator, in pooled-energy units.
pub const WEBER_EPS: f64 = 1e-3;
/// Denominator floor as a fraction of the frame's median surround energy.
pub const DENOM_FLOOR_FRAC: f64 = 0.5;
/// Default normaliser name (the configured value comes from
/// `MatchingParams::dense_normaliser`).
pub const DENSE_NORMALISER: &str = "local";

/// One slot of the DENSE_FIELD signature layout (`core/registries.py`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenseSlotSpec {
    /// Slot name.
    pub name: &'static str,
    /// Inclusive lower bound.
    pub lo: f64,
    /// Inclusive upper bound (the circular span for `theta`).
    pub hi: f64,
    /// Number of bins.
    pub n_bins: usize,
    /// True for the circular axial orientation slot.
    pub circular: bool,
}

/// The seven DENSE_FIELD slots, in order:
/// `theta, coh, energy, lum, rg, by, sigma`.
pub const DENSE_FIELD_SLOTS: [DenseSlotSpec; 7] = [
    DenseSlotSpec {
        name: "theta",
        lo: 0.0,
        hi: std::f64::consts::PI,
        n_bins: 12,
        circular: true,
    },
    DenseSlotSpec {
        name: "coh",
        lo: 0.0,
        hi: 1.0,
        n_bins: 8,
        circular: false,
    },
    DenseSlotSpec {
        name: "energy",
        lo: 0.0,
        hi: 1.0,
        n_bins: 8,
        circular: false,
    },
    DenseSlotSpec {
        name: "lum",
        lo: 0.0,
        hi: 1.0,
        n_bins: 8,
        circular: false,
    },
    DenseSlotSpec {
        name: "rg",
        lo: -1.0,
        hi: 1.0,
        n_bins: 8,
        circular: false,
    },
    DenseSlotSpec {
        name: "by",
        lo: -1.0,
        hi: 1.0,
        n_bins: 8,
        circular: false,
    },
    DenseSlotSpec {
        name: "sigma",
        lo: 0.0,
        hi: 1.0,
        n_bins: 6,
        circular: false,
    },
];

fn slot_normalised(spec: &DenseSlotSpec, value: f64) -> f64 {
    let span = spec.hi - spec.lo;
    if span <= 0.0 {
        return 0.0;
    }
    if spec.circular {
        let r = (value - spec.lo).rem_euclid(span);
        r / span
    } else {
        (value.min(spec.hi).max(spec.lo) - spec.lo) / span
    }
}

fn slot_quantise(spec: &DenseSlotSpec, value: f64) -> i64 {
    let n = spec.n_bins as i64;
    let t = slot_normalised(spec, value);
    let mut pos = t * spec.n_bins as f64;
    if !spec.circular {
        pos = pos.min((spec.n_bins - 1) as f64).max(0.0);
    }
    let q = pos.floor() as i64;
    if spec.circular {
        q.rem_euclid(n)
    } else {
        q.clamp(0, n - 1)
    }
}

/// The bin index of each measured value through its named slot quantiser
/// (`local_difference._quantise_slots`).
pub fn quantise_slots(values: &[f64]) -> Result<Vec<f64>, FeatureError> {
    if values.len() != DENSE_FIELD_SLOTS.len() {
        return Err(FeatureError::ShapeMismatch {
            context: "DENSE_FIELD slot layout".to_string(),
            expected: format!("{} slots", DENSE_FIELD_SLOTS.len()),
            got: format!("{} values", values.len()),
        });
    }
    Ok(DENSE_FIELD_SLOTS
        .iter()
        .zip(values)
        .map(|(s, &v)| slot_quantise(s, v) as f64)
        .collect())
}

/// One dense node: where it is, at what scale, and what it holds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DenseNode {
    /// Column position.
    pub x: f64,
    /// Row position.
    pub y: f64,
    /// Scale index into the Gabor bank's spatial-frequency axis.
    pub scale_index: usize,
    /// Filter sigma at this scale, pixels.
    pub sigma_px: f64,
    /// Support radius, `max(1.5, 1.5 * sigma_px)`.
    pub support_px: f64,
    /// The Weber-normalised local difference that minted the node.
    pub activity: f64,
    /// The registered slot values, in slot order (quantised bin indices).
    pub slots: Vec<f64>,
    /// The same measurements before quantisation, in slot order.
    pub values: Vec<f64>,
    /// `Some((theta_c, coh_c))`: chromatic orientation and coherence measured
    /// on the oriented chromatic tensor; `None` when the chromatic bank is off.
    pub chroma: Option<(f64, f64)>,
}

impl DenseNode {
    /// The node's anchor tuple: `(x, y, scale_index as f64)`.
    pub fn anchor(&self) -> (f64, f64, f64) {
        (self.x, self.y, self.scale_index as f64)
    }

    /// Dominant local orientation, axial, in `[0, pi)`.
    pub fn theta(&self) -> f64 {
        self.values[0]
    }

    /// Orientation coherence, the vector strength of the orientation marginal.
    pub fn coh(&self) -> f64 {
        self.values[1]
    }

    /// The Weber-normalised local difference that minted the node.
    pub fn energy(&self) -> f64 {
        self.values[2]
    }

    /// One value by slot name (`theta`, `coh`, `energy`, `lum`, `rg`, `by`,
    /// `sigma`).
    pub fn slot(&self, name: &str) -> Result<f64, FeatureError> {
        DENSE_FIELD_SLOTS
            .iter()
            .position(|s| s.name == name)
            .map(|idx| self.values[idx])
            .ok_or_else(|| FeatureError::UnknownSlot(name.to_string()))
    }
}

/// Per-scale statistics of the dense field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScaleStats {
    /// Scale index.
    pub scale_index: usize,
    /// Sigma, rounded to 3 decimals.
    pub sigma_px: f64,
    /// Number of nodes at this scale.
    pub n_nodes: usize,
    /// Mean activity map value, rounded to 6 decimals.
    pub activity_mean: f64,
    /// Max activity map value, rounded to 6 decimals.
    pub activity_max: f64,
    /// Fraction of pixels that are nodes, rounded to 6 decimals.
    pub mask_frac: f64,
}

/// Field-wide statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DenseStats {
    /// Per-scale entries, in the processed order.
    pub scales: Vec<ScaleStats>,
    /// Threshold used.
    pub tau: f64,
    /// Number of orientations in the bank.
    pub n_theta: usize,
    /// Total node count.
    pub n_nodes: usize,
}

/// The field of one image: its nodes plus the maps they were read from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DenseField {
    /// Nodes, canonically ordered by `(scale_index, y, x)`.
    pub nodes: Vec<DenseNode>,
    /// Per-scale combined activity map.
    pub activity: BTreeMap<usize, Grid2D<f32>>,
    /// Per-scale luminance activity map.
    pub activity_lum: BTreeMap<usize, Grid2D<f32>>,
    /// Per-scale chromatic activity map.
    pub activity_col: BTreeMap<usize, Grid2D<f32>>,
    /// Per-scale boolean node mask.
    pub masks: BTreeMap<usize, Grid2D<bool>>,
    /// Field statistics.
    pub stats: DenseStats,
}

/// Options of [`dense_field`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DenseFieldOptions {
    /// Scale indices to process (out-of-range indices are skipped).
    pub scales: Vec<usize>,
    /// Threshold override; `None` uses [`DENSE_TAU`].
    pub tau: Option<f64>,
    /// Boundary mode of every filter (`Reflect` or `Nearest`).
    pub border_mode: BorderMode,
    /// Gamma-decode the opponent chroma planes before filtering.
    pub linear_chroma: bool,
}

impl Default for DenseFieldOptions {
    fn default() -> Self {
        Self {
            scales: DENSE_SCALES.to_vec(),
            tau: None,
            border_mode: BorderMode::Reflect,
            linear_chroma: true,
        }
    }
}

fn norm01(v: f64) -> f64 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, 1.0)
    }
}

fn norm_planes_lum(lum: &Grid2D<f32>) -> Grid2D<f32> {
    let mut max_v = f32::NEG_INFINITY;
    for &v in lum.data() {
        if v > max_v {
            max_v = v;
        }
    }
    let scaled: Vec<f32> = if max_v > 1.5 {
        lum.data().iter().map(|&v| v / 255.0_f32).collect()
    } else {
        lum.data().to_vec()
    };
    let clipped: Vec<f32> = scaled.iter().map(|&v| v.clamp(0.0_f32, 1.0_f32)).collect();
    Grid2D::from_parts_unchecked(lum.height(), lum.width(), clipped)
}

fn local_maxima_mask(activity: &Grid2D<f32>, sigma: f64, mode: BorderMode) -> Grid2D<bool> {
    let (h, w) = (activity.height(), activity.width());
    let size = (2 * (PEAK_FRAC * sigma).ceil() as usize + 1).max(3);
    let half = (size / 2) as isize;
    let tau32 = DENSE_TAU as f32;
    let mut out = vec![false; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut max_v = f32::NEG_INFINITY;
            for p in 0..size {
                let iy = map_index(y as isize + p as isize - half, h, mode);
                for q in 0..size {
                    let ix = map_index(x as isize + q as isize - half, w, mode);
                    let v = activity.data()[iy * w + ix];
                    if v > max_v {
                        max_v = v;
                    }
                }
            }
            let a = activity.data()[y * w + x];
            out[y * w + x] = a >= max_v && a >= tau32;
        }
    }
    Grid2D::from_parts_unchecked(h, w, out)
}

/// The node mask at one scale: greedy packing of the above-threshold sites
/// (`local_difference._pack`).
///
/// Order is by activity descending, ties by `(y, x)`. A site is rejected when
/// a site already taken lies closer than `spacing_frac * sigma` in Euclidean
/// distance. `peak_only` (or a non-positive spacing) falls back to local
/// maxima.
pub fn pack_mask(
    activity: &Grid2D<f32>,
    sigma: f64,
    tau: f64,
    spacing_frac: Option<f64>,
    peak_only: Option<bool>,
    border_mode: BorderMode,
) -> Grid2D<bool> {
    let sf = spacing_frac.unwrap_or(MIN_SPACING_FRAC);
    if peak_only.unwrap_or(DENSE_PEAK_ONLY) || sf <= 0.0 {
        return local_maxima_mask(activity, sigma, border_mode);
    }
    let (h, w) = (activity.height(), activity.width());
    let mut cands: Vec<(usize, usize, f64)> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let v = activity.data()[y * w + x];
            let vd = f64::from(v);
            if vd >= tau {
                cands.push((y, x, vd));
            }
        }
    }
    if cands.is_empty() {
        return Grid2D::from_parts_unchecked(h, w, vec![false; h * w]);
    }
    cands.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });
    let r = sf * sigma;
    let r2 = r * r;
    let rad = r.ceil() as i64;
    if rad <= 0 {
        let mut cand_mask = vec![false; h * w];
        for &(y, x, _) in &cands {
            cand_mask[y * w + x] = true;
        }
        return Grid2D::from_parts_unchecked(h, w, cand_mask);
    }
    let mut taken = vec![false; h * w];
    for &(y, x, _) in &cands {
        if taken[y * w + x] {
            continue;
        }
        let y0 = (y as i64 - rad).max(0) as usize;
        let y1 = (y as i64 + rad + 1).min(h as i64) as usize;
        let x0 = (x as i64 - rad).max(0) as usize;
        let x1 = (x as i64 + rad + 1).min(w as i64) as usize;
        let mut blocked = false;
        'window: for wy in y0..y1 {
            for wx in x0..x1 {
                if taken[wy * w + wx] {
                    let dy = wy as i64 - y as i64;
                    let dx = wx as i64 - x as i64;
                    let d2 = (dy * dy + dx * dx) as f64;
                    if d2 <= r2 {
                        blocked = true;
                        break 'window;
                    }
                }
            }
        }
        if !blocked {
            taken[y * w + x] = true;
        }
    }
    Grid2D::from_parts_unchecked(h, w, taken)
}

fn denominator(surround: &Grid2D<f32>, med: f64, normaliser: DenseNormaliser) -> Grid2D<f32> {
    let (h, w) = (surround.height(), surround.width());
    match normaliser {
        DenseNormaliser::Global => {
            let v = med.max(WEBER_EPS) as f32;
            Grid2D::from_parts_unchecked(h, w, vec![v; h * w])
        }
        DenseNormaliser::None => Grid2D::from_parts_unchecked(h, w, vec![1.0_f32; h * w]),
        DenseNormaliser::LocalNone => surround.map(|&v| v.max(WEBER_EPS as f32)),
        DenseNormaliser::Local => {
            let floor = (DENOM_FLOOR_FRAC * med).max(WEBER_EPS) as f32;
            surround.map(|&v| v.max(floor))
        }
    }
}

fn abs_diff_ratio(centre: &Grid2D<f32>, surround: &Grid2D<f32>, den: &Grid2D<f32>) -> Vec<f32> {
    centre
        .data()
        .iter()
        .zip(surround.data())
        .zip(den.data())
        .map(|((&c, &s), &d)| (c - s).abs() / d)
        .collect()
}

/// The dense local-difference field of one image (`local_difference.dense_field`).
///
/// `config` supplies the front-end, colour and dense-normaliser settings.
/// Returns the nodes (canonically ordered by scale, then `y`, then `x`), the
/// per-scale maps and the statistics.
pub fn dense_field(
    rgb: &RgbImage,
    options: &DenseFieldOptions,
    config: &Config,
) -> Result<DenseField, FeatureError> {
    let frontend = &config.params.frontend;
    let colour = &config.params.colour;
    let normaliser = config.params.matching.dense_normaliser;
    let (h, w) = (rgb.height(), rgb.width());
    let plane = h * w;
    let planes = planes_from_rgb(rgb, options.linear_chroma, frontend, colour)?;
    let lum = norm_planes_lum(&planes.lum);
    let scale_fe = (h.min(w) as f64 / 256.0).max(1e-6);
    let bank = GaborBank::build_default(scale_fe, frontend)?;
    let resp = compute_responses(&bank, &lum, frontend)?;
    let nt = bank.n_theta();
    let nsf = bank.n_sf();
    let energy_all = resp.complex_data();
    let energy_chroma: Option<Vec<f32>> = if colour.chromatic_oriented_bank {
        let rg_resp = compute_responses(&bank, &planes.rg, frontend)?;
        let by_resp = compute_responses(&bank, &planes.by, frontend)?;
        let rg_c = rg_resp.complex_data();
        let by_c = by_resp.complex_data();
        Some(
            rg_c.iter()
                .zip(by_c.iter())
                .map(|(&a, &b)| a.max(b))
                .collect(),
        )
    } else {
        None
    };

    let thr = options.tau.unwrap_or(DENSE_TAU);
    let mut nodes: Vec<DenseNode> = Vec::new();
    let mut activity_maps: BTreeMap<usize, Grid2D<f32>> = BTreeMap::new();
    let mut activity_lum_maps: BTreeMap<usize, Grid2D<f32>> = BTreeMap::new();
    let mut activity_col_maps: BTreeMap<usize, Grid2D<f32>> = BTreeMap::new();
    let mut mask_maps: BTreeMap<usize, Grid2D<bool>> = BTreeMap::new();
    let mut scale_stats: Vec<ScaleStats> = Vec::new();
    let theta_bank: Vec<f64> = bank.theta().iter().map(|&v| f64::from(v)).collect();

    for &isf in &options.scales {
        if isf >= nsf {
            continue;
        }
        let sigma = bank_sigma(&bank, isf, frontend)?;
        // Sequential float32 sum over orientations, matching NumPy axis-0 sum.
        let mut summed = vec![0.0_f32; plane];
        for it in 0..nt {
            let base = (it * nsf + isf) * plane;
            for p in 0..plane {
                summed[p] += energy_all[base + p];
            }
        }
        let summed_grid = Grid2D::from_parts_unchecked(h, w, summed);
        let pool = (POOL_FRAC * sigma).max(0.8);
        let centre_sigma = (CENTRE_FRAC * sigma).max(0.6);
        let surround_sigma = (SURROUND_FRAC * sigma).max(1.2);
        let pooled = gaussian_filter_f32(&summed_grid, pool, options.border_mode)?;
        let centre = gaussian_filter_f32(&pooled, centre_sigma, options.border_mode)?;
        let surround = gaussian_filter_f32(&pooled, surround_sigma, options.border_mode)?;
        let med = f64::from(median_f32(surround.data()));
        let web_den = denominator(&surround, med, normaliser);
        let act_lum_data = abs_diff_ratio(&centre, &surround, &web_den);
        let act_lum = Grid2D::from_parts_unchecked(h, w, act_lum_data);

        let mut act_col_data = vec![0.0_f32; plane];
        for signed in [&planes.rg, &planes.by] {
            let psigned = gaussian_filter_f32(signed, pool, options.border_mode)?;
            let centre_s = gaussian_filter_f32(&psigned, centre_sigma, options.border_mode)?;
            let surround_s = gaussian_filter_f32(&psigned, surround_sigma, options.border_mode)?;
            let abs_signed = signed.map(|&v| v.abs());
            let mag = gaussian_filter_f32(&abs_signed, pool, options.border_mode)?;
            let den_mag = gaussian_filter_f32(&mag, surround_sigma, options.border_mode)?;
            let gc = f64::from(median_f32(den_mag.data()));
            let cden = denominator(&den_mag, gc, normaliser);
            let col = abs_diff_ratio(&centre_s, &surround_s, &cden);
            for p in 0..plane {
                act_col_data[p] = act_col_data[p].max(col[p]);
            }
        }
        let act_col = Grid2D::from_parts_unchecked(h, w, act_col_data);
        let activity_data: Vec<f32> = act_lum
            .data()
            .iter()
            .zip(act_col.data())
            .map(|(&a, &b)| a.max(b))
            .collect();
        let activity = Grid2D::from_parts_unchecked(h, w, activity_data);
        let mask = pack_mask(&activity, sigma, thr, None, None, options.border_mode);

        let lum_s = gaussian_filter_f32(&lum, pool, options.border_mode)?;
        let rg_s = gaussian_filter_f32(&planes.rg, pool, options.border_mode)?;
        let by_s = gaussian_filter_f32(&planes.by, pool, options.border_mode)?;
        let mut theta_marg: Vec<Grid2D<f32>> = Vec::with_capacity(nt);
        for it in 0..nt {
            let base = (it * nsf + isf) * plane;
            let grid = Grid2D::from_parts_unchecked(h, w, energy_all[base..base + plane].to_vec());
            theta_marg.push(gaussian_filter_f32(&grid, pool, options.border_mode)?);
        }
        let theta_marg_c: Option<Vec<Grid2D<f32>>> = match &energy_chroma {
            Some(ec) => {
                let mut v = Vec::with_capacity(nt);
                for it in 0..nt {
                    let base = (it * nsf + isf) * plane;
                    let grid = Grid2D::from_parts_unchecked(h, w, ec[base..base + plane].to_vec());
                    v.push(gaussian_filter_f32(&grid, pool, options.border_mode)?);
                }
                Some(v)
            }
            None => None,
        };

        for idx in 0..plane {
            if !mask.data()[idx] {
                continue;
            }
            let y = idx / w;
            let x = idx % w;
            let p: Vec<f64> = theta_marg
                .iter()
                .map(|g| f64::from(g.data()[idx]).max(0.0))
                .collect();
            let tot = pairwise_sum_f64(&p);
            let (theta_c, coh) = if tot <= TINY_THRESHOLD {
                (0.0, 0.0)
            } else {
                let probs: Vec<f64> = p.iter().map(|&v| v / tot).collect();
                let prod_c: Vec<f64> = probs
                    .iter()
                    .zip(theta_bank.iter())
                    .map(|(&pv, &th)| pv * (2.0 * th).cos())
                    .collect();
                let prod_s: Vec<f64> = probs
                    .iter()
                    .zip(theta_bank.iter())
                    .map(|(&pv, &th)| pv * (2.0 * th).sin())
                    .collect();
                let c = pairwise_sum_f64(&prod_c);
                let s = pairwise_sum_f64(&prod_s);
                let hval = c.hypot(s);
                let coh = if hval < 1.0 { hval } else { 1.0 };
                let theta_c = rem_positive_zero(0.5 * s.atan2(c), std::f64::consts::PI);
                (theta_c, coh)
            };
            let chroma = match &theta_marg_c {
                Some(tc) => {
                    let q: Vec<f64> = tc
                        .iter()
                        .map(|g| f64::from(g.data()[idx]).max(0.0))
                        .collect();
                    let tot_c = pairwise_sum_f64(&q);
                    if tot_c > TINY_THRESHOLD {
                        let probs: Vec<f64> = q.iter().map(|&v| v / tot_c).collect();
                        let prod_c: Vec<f64> = probs
                            .iter()
                            .zip(theta_bank.iter())
                            .map(|(&pv, &th)| pv * (2.0 * th).cos())
                            .collect();
                        let prod_s: Vec<f64> = probs
                            .iter()
                            .zip(theta_bank.iter())
                            .map(|(&pv, &th)| pv * (2.0 * th).sin())
                            .collect();
                        let cc = pairwise_sum_f64(&prod_c);
                        let ss = pairwise_sum_f64(&prod_s);
                        let h_c = cc.hypot(ss);
                        let coh_c = if h_c < 1.0 { h_c } else { 1.0 };
                        let theta_c_c = rem_positive_zero(0.5 * ss.atan2(cc), std::f64::consts::PI);
                        Some((theta_c_c, coh_c))
                    } else {
                        Some((0.0, 0.0))
                    }
                }
                None => None,
            };
            let vals: Vec<f64> = vec![
                theta_c,
                coh,
                norm01(f64::from(activity.data()[idx])),
                norm01(f64::from(lum_s.data()[idx])),
                f64::from(rg_s.data()[idx]).clamp(-1.0, 1.0),
                f64::from(by_s.data()[idx]).clamp(-1.0, 1.0),
                norm01(sigma.max(1e-3).log2() / 5.0),
            ];
            let slots = quantise_slots(&vals)?;
            nodes.push(DenseNode {
                x: x as f64,
                y: y as f64,
                scale_index: isf,
                sigma_px: sigma,
                support_px: (1.5 * sigma).max(1.5),
                activity: f64::from(activity.data()[idx]),
                slots,
                values: vals,
                chroma,
            });
        }

        let mut max_act = f32::NEG_INFINITY;
        for &v in activity.data() {
            if v > max_act {
                max_act = v;
            }
        }
        let mask_sum = mask.data().iter().filter(|&&v| v).count();
        scale_stats.push(ScaleStats {
            scale_index: isf,
            sigma_px: round_digits(sigma, 3),
            n_nodes: mask_sum,
            activity_mean: round_digits(f64::from(mean_f32(activity.data())), 6),
            activity_max: round_digits(f64::from(max_act), 6),
            mask_frac: round_digits(mask_sum as f64 / plane as f64, 6),
        });
        activity_lum_maps.insert(isf, act_lum);
        activity_col_maps.insert(isf, act_col);
        activity_maps.insert(isf, activity);
        mask_maps.insert(isf, mask);
    }

    nodes.sort_by(|a, b| {
        a.scale_index
            .cmp(&b.scale_index)
            .then_with(|| a.y.total_cmp(&b.y))
            .then_with(|| a.x.total_cmp(&b.x))
    });
    let n_nodes = nodes.len();
    Ok(DenseField {
        nodes,
        activity: activity_maps,
        activity_lum: activity_lum_maps,
        activity_col: activity_col_maps,
        masks: mask_maps,
        stats: DenseStats {
            scales: scale_stats,
            tau: thr,
            n_theta: nt,
            n_nodes,
        },
    })
}

const TINY_THRESHOLD: f64 = 1e-12;

fn rem_positive_zero(x: f64, modulus: f64) -> f64 {
    let r = x.rem_euclid(modulus);
    if r == 0.0 {
        0.0
    } else {
        r
    }
}
