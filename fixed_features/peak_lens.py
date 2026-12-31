"""V1 peak lens. Owns the contour-field cache and emits CONTOUR_PEAK only.

Peak i in the field's original order has anchor PEAK_ANCHOR_BASE + i. The
field's order is never re-sorted when allocating anchors: chain membership
indexes that same list. Position is stored outside the arity-8 signature.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import contracts._text as P
from contracts.types import Detection
from contours_ownership.contour_field import field_from_luminance, field_fingerprint
from contours_ownership.contour_peak import peaks_to_contour_peak_detections
from fixed_features.derived_base import HigherLens


def _field_key(lum: np.ndarray, v1_triple: Any = None) -> Tuple:
    """(shape, content hash, parameter fingerprint) for the field cache.

    [BUG-03 / A6] The observation-attached cache must not hand a grayscale run
    the field built from a colour run (or vice versa), so the key folds in the
    exact input luminance, not just observation identity.
    [A7/FF-22a] the V1 triple joins the key (identity + shapes): the
    field keeps the triple's chromatic max-combine, so a cache built
    from a luminance-only triple must not serve a chromatic-triple
    caller (or vice versa) on the same luminance bytes.
    """
    h = hashlib.blake2b(np.ascontiguousarray(lum).tobytes(), digest_size=16).digest()
    _tfp = None
    if v1_triple is not None:
        try:
            _tfp = (id(v1_triple),
                    tuple(np.asarray(_t).shape for _t in v1_triple))
        except (TypeError, AttributeError, ValueError):  # [C2/FF-21] shape reads on the triple
            _tfp = (id(v1_triple), None)
    return (lum.shape, h, field_fingerprint(), _tfp)


def sfs_for_observation(observation: Any,
                        lum_shape: Any = None) -> Optional[np.ndarray]:
    """[A4] Spatial frequencies for a lens, from cached observation state.

    SurfaceLens/TextureBoundaryLens used to call field_from_luminance
    (a full field pass) just to read ``sfs``.  Read the observation's
    cached contour field first, then its Gabor bank sfs; as a last
    resort replicate contour_field's own geomspace ladder exactly
    (same constants and front_end_scale), so values are unchanged.
    """
    f = getattr(observation, "_contour_field_cache", None) \
        if observation is not None else None
    if isinstance(f, dict) and f.get("sfs") is not None:
        return np.asarray(f["sfs"], dtype=np.float64)
    sfs = getattr(observation, "_gabor_sfs", None) \
        if observation is not None else None
    if sfs is not None:
        return np.asarray(sfs, dtype=np.float64)
    from contours_ownership import contour_field as _cf

    scale = 1.0
    if lum_shape is not None:
        scale = float(_cf.front_end_scale(int(lum_shape[0]),
                                          int(lum_shape[1])))
    return np.geomspace(
        _cf._GABOR_SF_MIN / max(scale, 1e-6),
        _cf._GABOR_SF_MAX / max(scale, 1e-6),
        _cf._GABOR_N_SF).astype(np.float64)


def field_for_observation(observation: Any, luminance: Any = None) -> Optional[Dict]:
    """Share one field per observation between V1 PeakLens and V2 ChainLens."""
    cached = None
    if observation is not None:
        c = getattr(observation, "_contour_field_cache", None)
        if isinstance(c, dict) and "peaks" in c and "endstop" in c:
            cached = c
    if luminance is None and observation is not None:
        getter = getattr(observation, "get_luminance", None)
        if callable(getter):
            luminance = getter()
    lum = None
    if luminance is not None:
        arr = np.asarray(luminance)
        # [A7/FF-22a] uint8 frames scale to [0, 1] HERE, once: the
        # 2-D path below used to astype(float32) the raw 0..255
        # values (a differently-scaled field), and float [0, 1]
        # arrays are NOT touched (no max-based guessing).
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        if arr.ndim == 3:
            from fixed_features.filters import luminance_adapt, opponent_channels
            arr = luminance_adapt(opponent_channels(arr.astype(np.float32))[..., 0])
        if arr.ndim == 2:
            lum = arr.astype(np.float32, copy=False)
    _triple_pre = getattr(observation, "_v1_triple", None) \
        if observation is not None else None
    key = _field_key(lum, _triple_pre) if lum is not None else None
    if cached is not None:
        cached_key = getattr(observation, "_contour_field_cache_key", None)
        # No key available (no luminance): trust the observation-scoped cache.
        if key is None or cached_key == key:
            return cached
    if lum is None:
        return None
    # [M60 / AUDIT A1] Pass the observation's own V1 triple so the field keeps the
    # chromatic max-combine instead of recomputing luminance-only after the
    # one-entry cache was evicted by the settle loop's coarse pass.
    _triple = getattr(observation, "_v1_triple", None) if observation is not None else None
    field = field_from_luminance(lum, v1_triple=_triple)
    if observation is not None:
        try:
            observation._contour_field_cache = field
            if key is not None:
                observation._contour_field_cache_key = key
        except (AttributeError, TypeError):
            pass
    return field


class PeakLens(HigherLens):
    """First-stage peak detections; chain formation belongs exclusively to V2."""

    def step(
        self, t: int, concept_graph: Any, sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]],
        current_detections: Dict[str, List[Detection]],
        extraction_scale: float = 0.0, envelope_mask: Any = None,
        observation: Any = None, luminance: Any = None, **kwargs: Any,
    ) -> List[Detection]:
        field = field_for_observation(observation, luminance)
        if field is None:
            return []
        peaks = field.get("peaks") or []
        if len(peaks) >= int(P.CHAIN_ANCHOR_OFFSET):
            raise ValueError("peak count collides with chain anchor range")
        # The adapter uses the field's exact list order when index-addressing.
        next_index = iter(range(len(peaks)))
        def allocate(y: int, x: int) -> int:
            return int(P.PEAK_ANCHOR_BASE) + next(next_index)
        out = peaks_to_contour_peak_detections(
            peaks, allocate, anchor_positions, extraction_scale,
            preserve_input_order=True, t=t,
        )
        self._emitted_total += len(out)
        return out
