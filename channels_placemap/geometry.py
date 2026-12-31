"""Shared public geometry helpers for the place-map channels.

[Commit G2/F31] ``normed_readouts`` / ``wrap_angle`` /
``wrap_signed_pi`` / ``in_region`` promoted here from their former
homes (continuity.py / placemap_frame.py) so readouts, frame and
continuity code share ONE implementation; the old private names
remain as aliases in their original modules (tests import them).
[Commit G2/F33] ``structure_tensor_stats`` is the single Di Zenzo
tail (discriminant / coherence / dominant angle) shared by the
pooled-tensor, polarity, curvature, chroma-histogram and precompute
sites; accumulation (sums vs means vs elementwise fields) stays at
each site, the tail expressions are identical.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

import contracts.contracts as CT
from contracts.contracts import PlaceReadouts


def wrap_angle(a: float) -> float:
    """Angle wrapped to [0, 2*pi)."""
    return a % (2.0 * math.pi)


def wrap_signed_pi(a: float, b: float) -> float:
    """Signed (b - a) folded to (-pi, pi]."""
    return (b - a + math.pi) % (2.0 * math.pi) - math.pi


def normed_readouts(readouts: Sequence[PlaceReadouts], channel: str,
                    descriptor_version: Optional[str] = None) -> np.ndarray:
    """[AUDIT 2] FIXED physical-scale normalization: division by
    contracts.READOUT_SCALES only.  NO per-view mean/std subtraction -- each
    view's own centering erases absolute colour/texture identity across
    images (red vs green becomes "both average") and would make cross-image
    readout vectors incomparable.  The same units apply to every view/object,
    so absolute L*, a*, b*, roughness, contrast and curvature survive.

    [Build F] descriptor version is detected from the readout dims; v1 and
    v2 have separate FIT-only scale tables (never shared across versions).
    """
    version = (descriptor_version if descriptor_version is not None
               else CT.descriptor_version_of_readouts(readouts))
    mat = np.asarray([getattr(r, channel.lower()) for r in readouts],
                     dtype=np.float64)
    #: [Part 2C-IND] _normed keeps the FULL schema width (downstream
    #: vsim/profile validation needs the schema dims); feature
    #: slicing happens at the DISTANCE consumers, which must run
    #: over contracts.feature_dims(channel, version) only.
    return mat / np.asarray(CT.readout_scales_for(version)[channel],
                            dtype=np.float64)


def in_region(pts: np.ndarray, region: Optional[Sequence[float]]) -> np.ndarray:
    """Boolean mask of points inside ``region=(cx, cy, extent)``.

    The fovea region is the disk of radius ``extent / 2`` around (cx, cy);
    ``None`` keeps every point.  Works for an (N, 2) array or an empty one.
    """
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if region is None:
        return np.ones(len(arr), dtype=bool)
    if len(region) != 3:
        raise ValueError("region must be (cx, cy, extent), got %r" % (region,))
    cx, cy, ext = float(region[0]), float(region[1]), float(region[2])
    if not (math.isfinite(cx) and math.isfinite(cy)
            and math.isfinite(ext) and ext > 0.0):
        raise ValueError("region must be finite with extent > 0")
    if not len(arr):
        return np.zeros(0, dtype=bool)
    return np.hypot(arr[:, 0] - cx, arr[:, 1] - cy) <= 0.5 * ext


def structure_tensor_stats(jxx, jyy, jxy):
    """Di Zenzo structure-tensor tail: ``(trace, disc, coherence, angle)``.

    ``disc = sqrt(max((jxx-jyy)^2 + 4*jxy^2, 0))`` is sqrt(lam_max -
    lam_min) * ... precisely (lam_max - lam_min); coherence =
    disc/tr clipped to [0, 1] (0 when tr == 0); angle = dominant
    gradient direction ``0.5*atan2(2*jxy, jxx-jyy)``.  Scalar inputs
    return Python floats computed with ``math`` (bit-identical to the
    former per-site expressions); array inputs return arrays computed
    elementwise with ``np.maximum``/``np.arctan2`` (likewise
    identical).  Accumulation of jxx/jyy/jxy stays at the caller.
    """
    if np.ndim(jxx) == 0 and np.ndim(jyy) == 0 and np.ndim(jxy) == 0:
        tr = jxx + jyy
        disc = math.sqrt(max((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
        coh = float(min(max(disc / tr, 0.0), 1.0)) if tr > 0 else 0.0
        ang = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)
        return float(tr), float(disc), coh, float(ang)
    tr = jxx + jyy
    disc = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
    coh = np.divide(disc, tr, out=np.zeros_like(disc, dtype=np.float64),
                    where=tr > 0)
    coh = np.clip(coh, 0.0, 1.0)
    ang = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    return tr, disc, coh, ang
