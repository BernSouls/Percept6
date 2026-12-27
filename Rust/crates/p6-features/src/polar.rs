//! Polar boundary fragments and outline measurements
//! (`perception/polar.py`).

use std::f64::consts::{FRAC_PI_2, PI};

use serde::{Deserialize, Serialize};

use crate::filters::round_ties_even_i64;

/// One contour fed to [`polar_boundary_fragments`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ContourInput {
    /// Ordered `(x, y)` vertices; `None` or short lists are skipped.
    pub polyline: Option<Vec<[f64; 2]>>,
    /// True for a closed contour (the seam and direction are canonicalised).
    pub is_closed: bool,
}

/// Options of [`polar_boundary_fragments`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolarOptions {
    /// Fragment length as a fraction of the host radius.
    pub frag_frac: f64,
    /// Curvature cap (1 / pixels) applied before binning.
    pub kappa_cap: f64,
    /// Minimum vertex count of an accepted contour.
    pub min_points: usize,
    /// Optional `(x, y)` centre overriding the vertex centroid `C_obj`.
    pub center: Option<[f64; 2]>,
}

impl Default for PolarOptions {
    fn default() -> Self {
        Self {
            frag_frac: 0.35,
            kappa_cap: 8.0,
            min_points: 12,
            center: None,
        }
    }
}

/// One object-centred boundary fragment (Pasupathy & Connor).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolarFragment {
    /// Index of the host contour in the input list.
    pub contour: usize,
    /// Fragment index along its host contour.
    pub frag: usize,
    /// Arc-length midpoint `(x, y)`.
    pub mid: [f64; 2],
    /// Arc length of the fragment.
    pub arc: f64,
    /// Normalised signed Menger curvature (signed by the reference point).
    pub kappa_n: f64,
    /// Axial chord direction in [0, pi).
    pub tangent: f64,
    /// Polar angle of the midpoint in [0, 2*pi).
    pub theta: f64,
    /// Midpoint radius as a fraction of the object radius `R`.
    pub r: f64,
    /// Quantised bins `(kappa 0..8, theta 0..23, r 0..7, tangent-vs-radial 0..7)`.
    pub bins: [f64; 4],
    /// Continuous asinh-compressed signed curvature in [-1, 1].
    pub kappa_c: f64,
    /// Continuous polar angle (same as `theta`).
    pub theta_c: f64,
    /// Continuous normalised radius (same as `r`).
    pub r_c: f64,
    /// Absolute tangent-vs-radial angle in [0, pi/2].
    pub tvr_c: f64,
    /// Host arc position of the fragment start.
    pub host_arc_start: f64,
    /// Host arc position of the fragment end.
    pub host_arc_end: f64,
}

/// Summary of the object frame shared by all fragments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolarSummary {
    /// Object centre `(cx, cy)`.
    pub center: [f64; 2],
    /// Object radius `R` (90th percentile of vertex distances).
    pub r: f64,
    /// Target fragment length `max(4, frag_frac * R)`.
    pub target_len: f64,
}

fn rem_positive_zero(x: f64, modulus: f64) -> f64 {
    let r = x.rem_euclid(modulus);
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

fn hypot2(dx: f64, dy: f64) -> f64 {
    dx.hypot(dy)
}

/// Wrap an axial angle into `[-pi/2, pi/2)` (`polar._axial_wrap_sf`).
pub fn axial_wrap_sf(x: f64) -> f64 {
    rem_positive_zero(x + FRAC_PI_2, PI) - FRAC_PI_2
}

/// Menger curvature `4A/(abc)`, positive when the arc bends toward reference
/// point `c` (`polar.signed_menger`).
pub fn signed_menger(p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], c: [f64; 2]) -> f64 {
    let a = hypot2(p2[0] - p1[0], p2[1] - p1[1]);
    let b = hypot2(p3[0] - p2[0], p3[1] - p2[1]);
    let d = hypot2(p3[0] - p1[0], p3[1] - p1[1]);
    if a < 1e-9 || b < 1e-9 || d < 1e-9 {
        return 0.0;
    }
    let turn = (p2[0] - p1[0]) * (p3[1] - p2[1]) - (p2[1] - p1[1]) * (p3[0] - p2[0]);
    let side = (p3[0] - p1[0]) * (c[1] - p1[1]) - (p3[1] - p1[1]) * (c[0] - p1[0]);
    let sign = |v: f64| -> f64 {
        if v > 0.0 {
            1.0
        } else if v < 0.0 {
            -1.0
        } else {
            0.0
        }
    };
    let s = sign(turn) * sign(side);
    2.0 * turn.abs() / (a * b * d) * s
}

fn midpoint(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0]
}

/// Cut a polyline at exact host-arc distances (`polar._arc_split`).
///
/// Fragment boundaries interpolate within segments, retaining interior
/// vertices. The short terminal remainder follows the historical half-length
/// admission rule. Each accepted piece has at least three points.
pub fn arc_split(poly: &[[f64; 2]], target: f64) -> Vec<Vec<[f64; 2]>> {
    if poly.len() < 2 || target <= 0.0 {
        return Vec::new();
    }
    let mut frags: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut cur: Vec<[f64; 2]> = vec![poly[0]];
    let mut acc = 0.0_f64;
    for end in &poly[1..] {
        let end = *end;
        let mut start = *cur.last().expect("cur is never empty");
        let mut remaining = hypot2(end[0] - start[0], end[1] - start[1]);
        while remaining > 1e-12 && acc + remaining >= target {
            let fraction = (target - acc) / remaining;
            let cut = [
                start[0] + fraction * (end[0] - start[0]),
                start[1] + fraction * (end[1] - start[1]),
            ];
            cur.push(cut);
            if cur.len() == 2 {
                let m = midpoint(cur[0], cut);
                cur.insert(1, m);
            }
            frags.push(std::mem::take(&mut cur));
            cur = vec![cut];
            acc = 0.0;
            start = cut;
            remaining = hypot2(end[0] - start[0], end[1] - start[1]);
        }
        if remaining > 1e-12 {
            cur.push(end);
            acc += remaining;
        }
    }
    if acc >= 0.5 * target {
        if cur.len() == 2 {
            let m = midpoint(cur[0], cur[cur.len() - 1]);
            cur.insert(1, m);
        }
        frags.push(cur);
    }
    frags
}

/// Arc-length midpoint and total length of one fragment (`polar._arc_mid`).
pub fn arc_mid(fr: &[[f64; 2]]) -> ([f64; 2], f64) {
    let lengths: Vec<f64> = fr
        .windows(2)
        .map(|w| hypot2(w[1][0] - w[0][0], w[1][1] - w[0][1]))
        .collect();
    let mut total = 0.0_f64;
    for &l in &lengths {
        total += l;
    }
    let half = total / 2.0;
    let mut travelled = 0.0_f64;
    for (i, &length) in lengths.iter().enumerate() {
        let a = fr[i];
        let b = fr[i + 1];
        if travelled + length >= half && length > 0.0 {
            let t = (half - travelled) / length;
            return ([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])], total);
        }
        travelled += length;
    }
    (*fr.last().expect("fragment is non-empty"), total)
}

fn lex_less(a: [f64; 2], b: [f64; 2]) -> bool {
    if a[0] < b[0] {
        true
    } else if a[0] > b[0] {
        false
    } else {
        a[1] < b[1]
    }
}

fn percentile_90_sorted(sorted: &[f64]) -> f64 {
    let idx = (0.9 * (sorted.len() - 1) as f64) as usize;
    sorted[idx]
}

/// Pasupathy & Connor object-centred fragments from contours
/// (`polar.polar_boundary_fragments`).
///
/// Returns `(fragments, Some(summary))`; degenerate input (too few points or
/// zero radius) returns `(vec![], None)`.
pub fn polar_boundary_fragments(
    contours: &[ContourInput],
    options: &PolarOptions,
) -> (Vec<PolarFragment>, Option<PolarSummary>) {
    let frag_frac = options.frag_frac;
    let kappa_cap = options.kappa_cap;
    let min_points = options.min_points;
    let mut polys: Vec<(usize, Vec<[f64; 2]>)> = Vec::new();
    for (ci, c) in contours.iter().enumerate() {
        let Some(pl) = &c.polyline else {
            continue;
        };
        if pl.len() < min_points || pl.is_empty() {
            continue;
        }
        let mut points: Vec<[f64; 2]> = pl.clone();
        if c.is_closed {
            if points.first() == points.last() {
                points.pop();
            }
            if points.is_empty() {
                continue;
            }
            let mut seam = 0usize;
            for i in 1..points.len() {
                if lex_less(points[i], points[seam]) {
                    seam = i;
                }
            }
            let mut rotated: Vec<[f64; 2]> = Vec::with_capacity(points.len());
            rotated.extend_from_slice(&points[seam..]);
            rotated.extend_from_slice(&points[..seam]);
            points = rotated;
            if points.len() >= 2 && lex_less(points[points.len() - 1], points[1]) {
                let mut reversed = Vec::with_capacity(points.len());
                reversed.push(points[0]);
                reversed.extend(points[1..].iter().rev().copied());
                points = reversed;
            }
            points.push(points[0]);
        }
        polys.push((ci, points));
    }
    let pts: Vec<[f64; 2]> = polys
        .iter()
        .flat_map(|(_, pl)| pl.iter().copied())
        .collect();
    if pts.len() < 2 * min_points {
        return (Vec::new(), None);
    }
    let (cx, cy) = match options.center {
        Some(c) => (c[0], c[1]),
        None => {
            let mut sx = 0.0_f64;
            let mut sy = 0.0_f64;
            for p in &pts {
                sx += p[0];
                sy += p[1];
            }
            let n = pts.len() as f64;
            (sx / n, sy / n)
        }
    };
    let mut dist: Vec<f64> = pts.iter().map(|p| hypot2(p[0] - cx, p[1] - cy)).collect();
    dist.sort_by(f64::total_cmp);
    let r_obj = percentile_90_sorted(&dist);
    if r_obj < 1e-6 {
        return (Vec::new(), None);
    }
    let target = (frag_frac * r_obj).max(4.0);
    let s_scale = kappa_cap.asinh();
    let mut out: Vec<PolarFragment> = Vec::new();
    for (ci, pl) in &polys {
        let ref_point = [cx, cy];
        let mut hx = 0.0_f64;
        let mut hy = 0.0_f64;
        for p in pl {
            hx += p[0];
            hy += p[1];
        }
        let n_pl = pl.len() as f64;
        hx /= n_pl;
        hy /= n_pl;
        let mut radii: Vec<f64> = pl.iter().map(|p| hypot2(p[0] - hx, p[1] - hy)).collect();
        radii.sort_by(f64::total_cmp);
        let host_r = percentile_90_sorted(&radii);
        let host_target = (frag_frac * host_r).max(4.0);
        let mut arc_start = 0.0_f64;
        for (k, fr) in arc_split(pl, host_target).iter().enumerate() {
            let (mid, arc) = arc_mid(fr);
            let p0 = fr[0];
            let p1 = fr[fr.len() - 1];
            let kappa_n = signed_menger(p0, mid, p1, ref_point) * r_obj;
            let kc = kappa_n.min(kappa_cap).max(-kappa_cap);
            let kb = if s_scale > 0.0 {
                let q = round_ties_even_i64(kc.asinh() / s_scale * 4.0) + 4;
                q.clamp(0, 8) as f64
            } else {
                4.0
            };
            let th = rem_positive_zero((mid[1] - cy).atan2(mid[0] - cx), 2.0 * PI);
            let tb = (round_ties_even_i64(th / (2.0 * PI) * 24.0)).rem_euclid(24) as f64;
            let rr = hypot2(mid[0] - cx, mid[1] - cy) / r_obj;
            let rb = ((rr.min(1.0) * 8.0) as i64).clamp(0, 7) as f64;
            let tvr = axial_wrap_sf((p1[1] - p0[1]).atan2(p1[0] - p0[0]) - th).abs();
            let vb = ((tvr / (PI / 2.0) * 8.0) as i64).clamp(0, 7) as f64;
            let chord = rem_positive_zero((p1[1] - p0[1]).atan2(p1[0] - p0[0]), PI);
            let kappa_c = if s_scale > 0.0 {
                kc.asinh() / s_scale
            } else {
                0.0
            };
            out.push(PolarFragment {
                contour: *ci,
                frag: k,
                mid,
                arc,
                kappa_n,
                tangent: chord,
                theta: th,
                r: rr,
                bins: [kb, tb, rb, vb],
                kappa_c,
                theta_c: th,
                r_c: rr,
                tvr_c: tvr,
                host_arc_start: arc_start,
                host_arc_end: arc_start + arc,
            });
            arc_start += arc;
        }
    }
    (
        out,
        Some(PolarSummary {
            center: [cx, cy],
            r: r_obj,
            target_len: target,
        }),
    )
}

/// Signed shortest angular difference `a - b` in `(-pi, pi]`
/// (`polar._angle_diff`).
pub fn angle_diff(a: f64, b: f64) -> f64 {
    let mut d = rem_positive_zero(a - b, 2.0 * PI);
    if d > PI {
        d -= 2.0 * PI;
    }
    d
}

/// Absolute shortest distance between two axial angles mod pi
/// (`polar._axial_angle_diff`).
pub fn axial_angle_diff(a: f64, b: f64) -> f64 {
    let d = (rem_positive_zero(a, PI) - rem_positive_zero(b, PI)).abs();
    d.min(PI - d)
}
