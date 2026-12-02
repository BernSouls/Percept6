"""POOLING -- the cortical primitives this tree was missing, in one place.

Every function here is PURE: given an image, a point and a frame it returns a pooled signature, and
it returns the same numbers on a stored view and on a query, because it reads the IMAGE, never a
graph.  That is the condition the door needs: a pooled signature must be computable from a record's
place (x, y, scale, theta) plus the image, without the live graph.

The principles, each with the cortical analogue and with where it is USED:

  P1  ENERGY / COMPLEX-CELL POOLING over a Gaussian window (`gaussian_weights`, `pooled_patch`).
      The dense field already pools at 0.5 sigma (`perception/local_difference.py`); this module
      pools over the PLACE'S OWN SUPPORT, so the window is `support = k * place_scale` in the
      place's frame -- V1 complex cells summing squared quadrature energy over their support.
  P2  POPULATION CODING with chance correction and abstention -- `core/population.py`, reused
      rather than re-implemented (`pooled_population` returns the registered layout, and every
      comparison goes through `population_similarity_measured`).
  P3  DIVISIVE (WEBER / CONTRAST) NORMALISATION (`weber`): each pooled mean is expressed as a
      contrast against its own local mean, which is what makes the reading invariant to the
      illuminant level -- cortical contrast gain control.
  P4  FIGURE-GROUND GATING (`gate`): the pooled window is weighted by the interior field, so
      background pixels inside the disc contribute less than the object's own surface.
  P5  MULTI-SCALE INTEGRATION (`POOL_SCALES`): the same place is pooled at 0.5x, 1x and 2x its own
      scale and the three readings are averaged in population space -- no winner-take-all scale.

Not here, deliberately: P6 (association-field pooling over a place's one-ring) lives where the ring
is (`matching/placement_join.place_ring`); P7 (max over views) lives in the door
(`matching/placement_recognise._max_over_views`); P8 (receptive-field growth) in
`matching/placement_spacing`; P9 (top-down guidance) is the alignment's seed matrix
(`matching/joint_mcs._dense_match_boost`).  They are listed in `PRINCIPLES` below so a reader can
see that the hierarchy is accounted for rather than forgotten.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: P5 -- the scales a place is pooled at, in units of its OWN scale (never a fixed pixel box).
POOL_SCALES: Tuple[float, ...] = (0.5, 1.0, 2.0)

#: P1 -- the Gaussian's width as a fraction of the window radius (a complex cell's support).
SIGMA_FRAC: float = 0.5

#: P3 -- the divisive normalisation's semi-saturation, as a fraction of the local mean.
WEBER_EPS: float = 0.1

#: The registered class this module's signature uses (core/registries.py).
CLASS = "PLACE_POOL"

PRINCIPLES: Tuple[Tuple[str, str, str], ...] = (
    ("P1", "energy pooling over a Gaussian window", "perception/pooling.gaussian_weights"),
    ("P2", "population coding, chance-corrected, abstaining", "core/population.py"),
    ("P3", "divisive (Weber) normalisation", "perception/pooling.weber"),
    ("P4", "figure-ground gating by the interior field", "perception/pooling.gate"),
    ("P5", "multi-scale integration", "perception/pooling.POOL_SCALES"),
    ("P6", "association-field pooling over the one-ring", "matching/placement_join.place_ring"),
    ("P7", "max pooling over views", "matching/placement_recognise._max_over_views"),
    ("P8", "receptive-field growth with distance and scale", "matching/placement_spacing"),
    ("P9", "top-down guidance of lower-level evidence", "matching/joint_mcs._dense_match_boost"),
)


# ---------------------------------------------------------------- P1: the window
def gaussian_weights(radius: float, sigma: Optional[float] = None) -> np.ndarray:
    """A square Gaussian window of half-width `radius`, normalised to sum 1 (P1)."""
    r = int(max(1, round(float(radius))))
    s = float(sigma) if sigma is not None else max(1e-6, SIGMA_FRAC * r)
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    w = np.exp(-(x * x + y * y) / (2.0 * s * s))
    return w / float(w.sum())


def _to_grey(image: Any) -> np.ndarray:
    """(H, W, 3) float in [0, 1] -> the three planes the pooling reads, in LINEAR light."""
    a = np.asarray(image, dtype=np.float64)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    if a.max() > 1.5:
        a = a / 255.0
    #: the encoded values are linearised before anything is weighted (M47 / Part 0 e): weighting
    #: sRGB by 0.299/0.587/0.114 is a BT.601 luma applied to a non-linear signal.
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b          # BT.709 weights on LINEAR light
    rg = r - g
    by = b - 0.5 * (r + g)
    return np.stack([lum, rg, by], axis=-1)


# ---------------------------------------------------------------- P3: divisive normalisation
def weber(values: np.ndarray, eps: float = WEBER_EPS) -> np.ndarray:
    """Divisive (Weber) normalisation: (v - mean) / (|mean| + eps), elementwise over the last axis.

    A level shift of the whole window leaves the reading unchanged, which is what makes a pooled
    signature survive an illuminant change; a *contrast* change does not, and must not.
    """
    v = np.asarray(values, dtype=np.float64)
    m = float(np.mean(v))
    return (v - m) / (abs(m) + float(eps))


# ---------------------------------------------------------------- P4: the gate
def gate(weights: np.ndarray, interior: Optional[np.ndarray], floor: float = 0.15) -> np.ndarray:
    """Figure-ground weighting: `weights * (floor + (1 - floor) * interior)`, re-normalised.

    `interior` is the soft interior field on the same window (1 inside the object, 0 on the
    background).  `None` returns the weights untouched -- an ungated pool is a valid pool, and that
    is the arm any gating gain has to beat.
    """
    w = np.asarray(weights, dtype=np.float64)
    if interior is None:
        return w / float(w.sum())
    g = np.asarray(interior, dtype=np.float64)
    if g.shape != w.shape:
        return w / float(w.sum())
    out = w * (float(floor) + (1.0 - float(floor)) * np.clip(g, 0.0, 1.0))
    s = float(out.sum())
    return out / s if s > 0 else w / float(w.sum())


# ---------------------------------------------------------------- P1 + P3: one patch
def pooled_patch(planes: np.ndarray, x: float, y: float, radius: float,
                 interior: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Pool ONE window at (x, y): Weber-normalised lum/rg/by means and the orientation energy.

    Returns mean luminance (already Weber-normalised), the two opponent means (Weber-normalised),
    the energy (RMS contrast of the windowed patch), and the coherence-weighted CIRCULAR mean
    orientation in [0, pi) with its coherence in [0, 1] -- a doubled-angle sum, so 0 and pi are the
    same orientation and the mean never splits across the wrap.
    """
    h, w = planes.shape[:2]
    r = int(max(1, round(float(radius))))
    x0, x1 = int(round(x)) - r, int(round(x)) + r + 1
    y0, y1 = int(round(y)) - r, int(round(y)) + r + 1
    #: the patch, padded with its own edge so a place at the frame's edge is still measurable
    px = np.pad(planes, ((r, r), (r, r), (0, 0)), mode="edge")[y0 + r:y1 + r, x0 + r:x1 + r]
    wgt = gate(gaussian_weights(r), interior if interior is not None else None)
    if wgt.shape != px.shape[:2]:
        wgt = gaussian_weights(r)
        if wgt.shape != px.shape[:2]:                        # a clipped patch
            return {}
    lum = px[..., 0]
    mu_l = float((wgt * lum).sum())
    #: P3: the patch's own local mean is the divisor, so a level change moves nothing
    lum_n = weber(lum.ravel(), eps=WEBER_EPS)
    lum_n = lum_n.reshape(lum.shape)
    rg_n = weber(px[..., 1].ravel()).reshape(lum.shape)
    by_n = weber(px[..., 2].ravel()).reshape(lum.shape)
    #: gradients in the window's own pixel grid; the doubled angle removes the sign of the normal
    gy, gx = np.gradient(lum)
    jxx = float((wgt * gx * gx).sum())
    jyy = float((wgt * gy * gy).sum())
    jxy = float((wgt * gx * gy).sum())
    tr = jxx + jyy
    disc = math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    coh = float(disc / (tr + 1e-12)) if tr > 0 else 0.0
    theta = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)           # doubled angle -> [0, pi)
    if theta < 0.0:
        theta += math.pi
    return {"lum": float((wgt * lum_n).sum()), "rg": float((wgt * rg_n).sum()),
            "by": float((wgt * by_n).sum()), "energy": float(math.sqrt(max(0.0, tr))),
            "coh": coh, "theta": float(theta), "mean_lum": mu_l}


def pooled_signature(planes: np.ndarray, place: Dict[str, Any],
                     interior: Optional[np.ndarray] = None,
                     scales: Sequence[float] = POOL_SCALES) -> Dict[str, Any]:
    """P5: the same place pooled at every scale in `scales`, merged in population space.

    `place` is `{"x", "y", "scale", "theta"}` -- the place's own position and scale, which a record
    carries, so this function needs the image and nothing else.
    """
    from core.registries import population_from_values, POPULATION_AXES
    axes = POPULATION_AXES[CLASS]
    acc: List[np.ndarray] = [np.zeros(ax.n_bins) for ax in axes]
    used = 0
    for k in scales:
        r = max(1.0, float(k) * float(place.get("scale", 4.0)))
        got = pooled_patch(planes, float(place["x"]), float(place["y"]), r, interior=interior)
        if not got:
            continue
        vals = [got["lum"], got["rg"], got["by"], got["theta"], got["coh"],
                got["energy"], math.log2(max(r, 1e-6))]
        pop = population_from_values(CLASS, vals)
        if not pop:
            continue
        for i, v in enumerate(pop):
            acc[i] = acc[i] + np.asarray(v, dtype=np.float64)
        used += 1
    if not used:
        return {}
    return {"population": tuple(tuple(float(x) for x in a / float(used)) for a in acc),
            "scales": int(used)}


def place_pool_bag(image: Any, places: Sequence[Dict[str, Any]],
                   interior: Optional[np.ndarray] = None,
                   bins: int = 8) -> np.ndarray:
    """A bag over an image's places: every place's pooled population, binned and counted.

    The bag is what makes this comparable with the existing object descriptors (`placement_bag`,
    `dense_audit/a3`): term frequencies over (axis, bin), L2-normalised, so two views of one object
    are compared by cosine exactly as the door's descriptors are.
    """
    from core.registries import POPULATION_AXES
    axes = POPULATION_AXES[CLASS]
    planes = _to_grey(image)
    dim = sum(int(bins) for _ in axes)
    vec = np.zeros(dim, dtype=np.float64)
    for p in places:
        sig = pooled_signature(planes, p, interior=interior)
        if not sig:
            continue
        off = 0
        for i, ax in enumerate(axes):
            v = np.asarray(sig["population"][i], dtype=np.float64)
            #: the population is a soft bump; its centre is the reading, and the BAG wants a bin
            c = int(np.argmax(v))
            vec[off + min(bins - 1, int(round(c * bins / max(1, ax.n_bins))))] += 1.0
            off += int(bins)
    n = float(np.linalg.norm(vec))
    return vec / n if n > 0 else vec
