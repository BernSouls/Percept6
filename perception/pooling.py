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

#: P3 -- the divisive normalisation's semi-saturation, as a fraction of the SURROUND's mean.
WEBER_EPS: float = 0.1

#: P3 -- the surround's inner and outer radius as multiples of the support radius.  The normaliser
#: is the ANNULUS mean, not the window's own mean: dividing a window by its own mean drives every
#: flat patch to zero, which is exactly the near-constant colour axis the M47 build shipped.
SURROUND_INNER: float = 1.25
SURROUND_OUTER: float = 3.0

#: P4 -- below this figure-ground coverage a place ABSTAINS from the image's pooled reading.
GATE_FLOOR: float = 0.25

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
def weber(values: np.ndarray, reference: Optional[float] = None,
          eps: float = WEBER_EPS) -> np.ndarray:
    """Divisive (Weber) normalisation against a REFERENCE, not against the window's own mean.

    [M48 / B1] THE M47 DEFECT.  Normalising a window by its OWN mean makes a flat patch read 0.0 on
    every element whatever its brightness, so the "colour" axes became near-constant across places
    and nothing in the build noticed.  The reference is now the SURROUND (the annulus mean around
    the support): `(v - ref) / (|ref| + eps)`.

    Two readings come out of this and they are kept apart:
      * the CONTRAST channel -- the window's mean minus the surround's, over the surround: invariant
        to a global level shift, which is what makes it survive an illuminant change;
      * the ABSOLUTE channel -- `log2((mean + eps) / (ref + eps))`: a level reading that a global
        shift DOES move, so brightness and colour are still measurable.
    """
    v = np.asarray(values, dtype=np.float64)
    ref = float(np.mean(v)) if reference is None else float(reference)
    return (v - ref) / (abs(ref) + float(eps))


def level_channels(window_mean: float, surround_mean: float,
                   eps: float = WEBER_EPS) -> Tuple[float, float]:
    """(contrast, absolute level) of a pooled window against its surround -- the two channels."""
    w = float(window_mean)
    r = float(surround_mean)
    contrast = (w - r) / (abs(r) + float(eps))
    level = math.log2((abs(w) + float(eps)) / (abs(r) + float(eps)))
    return float(contrast), float(level)


def annulus(radius: float, inner: float = SURROUND_INNER, outer: float = SURROUND_OUTER
            ) -> np.ndarray:
    """The surround: a ring from `inner*radius` to `outer*radius`, normalised (P3)."""
    r_out = int(max(2, round(float(outer) * float(radius))))
    r_in = float(inner) * float(radius)
    y, x = np.mgrid[-r_out:r_out + 1, -r_out:r_out + 1].astype(np.float64)
    d = np.hypot(x, y)
    m = (d >= r_in) & (d <= r_out)
    w = m.astype(np.float64)
    s = float(w.sum())
    return w / s if s > 0 else w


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
    """Pool ONE window at (x, y), against its SURROUND, keeping level and contrast apart.

    Returns, for each of luminance and the two opponent channels, the CONTRAST reading (the window's
    mean against the annulus mean, invariant to a global level shift) and, for luminance, the
    ABSOLUTE level (log2 of the ratio), plus the orientation energy: the RMS contrast of the
    windowed patch, the coherence, and the coherence-weighted circular mean orientation in [0, pi)
    taken as a doubled-angle sum so the wrap never splits the mean.

    [M48 / B1+B2] the divisive reference is the annulus (`annulus`), and the figure-ground gate
    (`gate`) weights the window when an interior field is supplied -- so a background patch inside
    the disc contributes almost nothing, which is what P4 is for.
    """
    h, w = planes.shape[:2]
    r = int(max(1, round(float(radius))))
    r_out = int(max(2, round(SURROUND_OUTER * float(radius))))
    #: the patch and its surround, both padded with the frame's own edge (a place at the border is
    #: still measurable)
    pad = r_out
    px = np.pad(planes, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    cx, cy = int(round(x)) + pad, int(round(y)) + pad
    win = px[cy - r:cy + r + 1, cx - r:cx + r + 1]
    if win.shape[0] != 2 * r + 1 or win.shape[1] != 2 * r + 1:
        return {}
    #: [M48 / B2] the interior field is sliced on the SAME window (zero outside the frame), so the
    #: gate weights the object's own surface above the background inside the disc; a wrong shape
    #: used to fall silently back to the ungated window, which made gating a no-op.
    weights = gaussian_weights(r)
    if interior is not None:
        g = np.asarray(interior, dtype=np.float64)
        if g.ndim == 3:
            g = g.mean(axis=-1)
        gp = np.pad(g, pad, mode="constant", constant_values=0.0)
        gw = gp[cy - r:cy + r + 1, cx - r:cx + r + 1]
        wgt = gate(weights, gw if gw.shape == weights.shape else None)
    else:
        wgt = gate(weights, None)
    #: [M48 / B2] the FIGURE-GROUND COVERAGE: the share of the window's weight that falls on the
    #: interior, before renormalisation.  This is the confidence a place carries, and it is what a
    #: background place's near-zero contribution is made of -- renormalising alone would hide it.
    cover = float((weights * np.clip(gw, 0.0, 1.0)).sum()) if interior is not None and \
        gw.shape == weights.shape else 1.0
    ring = annulus(r)
    sur = px[cy - (ring.shape[0] // 2):cy + (ring.shape[0] // 2) + 1,
             cx - (ring.shape[1] // 2):cx + (ring.shape[1] // 2) + 1]
    if sur.shape[:2] != ring.shape:
        ring = np.ones(sur.shape[:2]) / float(sur.shape[0] * sur.shape[1])
    out: Dict[str, float] = {}
    names = ("lum", "rg", "by")
    for i, name in enumerate(names):
        ch = win[..., i]
        mu = float((wgt * ch).sum())
        ref = float((ring * sur[..., i]).sum())
        con, lvl = level_channels(mu, ref)
        out[name + "_con"] = con
        if name == "lum":
            out["lum_abs"] = lvl
            lum = ch
    #: orientation from the window's own gradients, normalised by the surround's luminance so a
    #: global level change does not move the energy reading
    ref_lum = max(1e-6, float((ring * sur[..., 0]).sum()))
    gy, gx = np.gradient(lum / ref_lum)
    jxx = float((wgt * gx * gx).sum())
    jyy = float((wgt * gy * gy).sum())
    jxy = float((wgt * gx * gy).sum())
    tr = jxx + jyy
    disc = math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    out["coh"] = float(disc / (tr + 1e-12)) if tr > 0 else 0.0
    theta = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)
    out["theta"] = float(theta if theta >= 0.0 else theta + math.pi)
    out["energy"] = float(math.sqrt(max(0.0, tr)))
    out["mass"] = float(wgt.sum())
    out["cover"] = float(cover)
    return out


def pooled_signature(planes: np.ndarray, place: Dict[str, Any],
                     interior: Optional[np.ndarray] = None,
                     scales: Sequence[float] = POOL_SCALES,
                     combine: str = "mean") -> Dict[str, Any]:
    """P5: the same place pooled at every scale in `scales`, merged in population space.

    `place` is `{"x", "y", "scale"}` -- the place's OWN recorded position and scale (B4: never the
    nearest-neighbour spacing, which is a property of the sampling, not of the place).  The reading
    is the registered PLACE_POOL layout: three contrast channels, the absolute level, the circular
    orientation with its coherence, the energy, and the log2 of the radius pooled at.
    """
    from core.registries import population_from_values, POPULATION_AXES
    axes = POPULATION_AXES[CLASS]
    #: [M51 / STEP 2] MAX (top-k) INSTEAD OF MEAN ACROSS SCALES.  Measured in M47: averaging a
    #: place's whole support over its scales destroyed the local maximum (PLACE_POOL 0.771 against
    #: the dense field's 0.887 at k=1).  `combine="max"` takes the elementwise maximum over the
    #: scales per axis and renormalises, so the sharpest reading of the place survives the pooling
    #: and the weaker scales cannot dilute it.
    acc: List[np.ndarray] = [np.zeros(ax.n_bins) for ax in axes]
    used = 0
    covers = 0.0
    for k in scales:
        r = max(1.0, float(k) * float(place.get("scale", 4.0)))
        got = pooled_patch(planes, float(place["x"]), float(place["y"]), r, interior=interior)
        if not got:
            continue
        vals = [got["lum_con"], got["rg_con"], got["by_con"], got["lum_abs"],
                got["theta"], got["coh"], got["energy"], math.log2(max(r, 1e-6))]
        pop = population_from_values(CLASS, vals)
        if not pop:
            continue
        for i, v in enumerate(pop):
            v = np.asarray(v, dtype=np.float64)
            if str(combine) == "max":
                acc[i] = np.maximum(acc[i], v)
            else:
                acc[i] = acc[i] + v
        covers += float(got.get("cover", 1.0))
        used += 1
    if not used:
        return {}
    if str(combine) == "max":
        out = []
        for a in acc:
            t = float(a.sum())
            out.append(tuple(float(x) for x in (a / t if t > 0 else a)))
        return {"population": tuple(out), "scales": int(used),
                "mass": float(sum(1.0 for _ in range(used))),
                "cover": float(covers) / float(used) if used else 0.0,
                "combine": "max"}
    return {"population": tuple(tuple(float(x) for x in a / float(used)) for a in acc),
            "scales": int(used), "mass": float(sum(1.0 for _ in range(used))),
            "cover": float(covers) / float(used) if used else 0.0}


def place_population(image: Any, places: Sequence[Dict[str, Any]],
                     interior: Optional[np.ndarray] = None,
                     scales: Sequence[float] = POOL_SCALES) -> Any:
    """B3: an IMAGE's pooled reading -- the SOFT SUM of its places' populations, not a bin count.

    [M48 / B3] The M47 descriptor binned each place's population ARGMAX and counted bins, then
    compared the counts by an uncentred cosine.  Two defects in one line: the argmax throws away
    everything the population carries, and an uncentred cosine over counts has a large shared
    baseline.  The reading is now the sum of the places' populations (a soft sum, so a place at the
    edge of two bins contributes to both), divided by the number of places so the vector is a MEAN
    population for the image.  Comparison is `core.population.population_similarity_measured` --
    centred, chance-corrected, abstaining on flat axes (`pool_similarity`).
    """
    from core.registries import POPULATION_AXES
    axes = POPULATION_AXES[CLASS]
    planes = _to_grey(image)
    acc: List[np.ndarray] = [np.zeros(ax.n_bins) for ax in axes]
    wsum = 0.0
    for p in places:
        sig = pooled_signature(planes, p, interior=interior, scales=scales)
        if not sig:
            continue
        #: a place whose window is mostly background is weighted by the little it covers; below the
        #: floor it ABSTAINS rather than voting with noise (P4 + P2)
        wgt = float(sig.get("cover", 1.0))
        if interior is not None and wgt < GATE_FLOOR:
            continue
        for i, v in enumerate(sig["population"]):
            acc[i] = acc[i] + wgt * np.asarray(v, dtype=np.float64)
        wsum += wgt
    if wsum <= 0.0:
        return None
    return tuple(tuple(float(x) for x in a / wsum) for a in acc)


def pool_similarity(pop_a: Any, pop_b: Any) -> Tuple[Optional[float], float]:
    """Chance-corrected population overlap of two pooled readings: (sim or None, coverage)."""
    from core import population as POP
    from core.registries import POPULATION_AXES
    if pop_a is None or pop_b is None:
        return None, 0.0
    return POP.population_similarity_measured(pop_a, pop_b, POPULATION_AXES[CLASS])


def place_pool_bag(image: Any, places: Sequence[Dict[str, Any]],
                   interior: Optional[np.ndarray] = None,
                   bins: int = 8) -> np.ndarray:
    """[M47 form, kept only for the a8 comparison] population argmax, counted into a bag.

    Superseded by `place_population` + `pool_similarity` (B3): the argmax discards everything the
    population carries and an uncentred cosine over counts shares a baseline.  Nothing ships on it.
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
            c = int(np.argmax(v))
            vec[off + min(bins - 1, int(round(c * bins / max(1, ax.n_bins))))] += 1.0
            off += int(bins)
    n = float(np.linalg.norm(vec))
    return vec / n if n > 0 else vec
