"""fixed_features/derived_base.py -- extracted from derived.py
(Move 3.5).

MOVE ONLY: whole top-level statements, verbatim.
"""
from __future__ import annotations

import math

import numpy as np
from typing import Any, Dict, List, Optional, Tuple
import contracts._text as P
from contracts.hashing import (  # noqa: F401
    clamp,
    hash_64,
    serialize_int,
    serialize_tuple,
)
from contracts.quantize import (  # noqa: F401
    q_linear,
)
from fixed_features.derived_common import (  # noqa: F401
    _endstopped_fp,
    compute_endstopped_map,
)
from contracts.types import (  # noqa: F401
    Detection,
    TypedSignature,
)
from contracts.registries import POPULATION_SLOTS, population_from_values, quantise  # noqa: F401

# [B7] the ENDSTOPPED unit table, by name: the lens's bins are quantise()d
# through these specs so the lookup key and the graded population name
# the same measurements (the ends slot is a lookup_key and stays direct).
_ENDSTOPPED_SPEC = {s.name: s for s in POPULATION_SLOTS["ENDSTOPPED"]}

class HigherLens:
    """Base class for all higher lenses. Each subclass initializes its
    per-instance counters in __init__ and implements step()."""

    def __init__(self) -> None:
        self._emitted_total: int = 0
        self._skipped_no_position: int = 0
        self._skipped_no_content: int = 0
        self._skipped_no_color: int = 0
        self._skipped_no_size: int = 0
        self._skipped_no_component: int = 0
        # [PHASE F] Content detections excluded from Part pooling by the
        # BorderOwnership figure-ground gate (ground side of a boundary).
        self._skipped_ground_side: int = 0
        # [PHASE B] Step 5. Candidates that passed every structural pre-check
        # and so reached the signature/emission stage. This is the
        # diagnostic that distinguishes "the lens found nothing to work
        # with" (candidates == 0) from "the lens found candidates and threw
        # all of them away" (candidates > 0, emitted == 0) — the second is a
        # bug, the first is usually just a quiet scene.
        self._candidates_evaluated: int = 0

    def step(
        self,
        t: int,
        concept_graph: Any,
        sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]],
        current_detections: Dict[str, List[Detection]],
        extraction_scale: float = 0.0,
        envelope_mask: Optional[
            Tuple[Tuple[float, float, float, float], ...]
        ] = None,
        observation: Optional[Any] = None,
        update_homeostasis: bool = True,
        object_envelope: Optional[
            Tuple[float, float, float, float]
        ] = None,
        scale_level: int = 0,
    ) -> List[Detection]:
        raise NotImplementedError

    def get_diagnostics(self) -> Dict[str, int]:
        return {
            "emitted_total": self._emitted_total,
            "skipped_no_position": self._skipped_no_position,
            "skipped_no_content": self._skipped_no_content,
            "skipped_no_color": self._skipped_no_color,
            "skipped_no_size": self._skipped_no_size,
            "skipped_no_component": self._skipped_no_component,
            "skipped_ground_side": self._skipped_ground_side,
        }

class EndStoppedLens(HigherLens):
    """[D1] Hypercomplex (End-Stopped) Lens.
    Emits ENDSTOPPED detections at termination peaks."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._emitted_total = 0
        self._candidates_evaluated = 0

    def step(
        self,
        t: int,
        concept_graph: Any = None,
        sig_provider: Any = None,
        anchor_positions: Optional[Dict[Any, Tuple[float, ...]]] = None,
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]] = None,
        current_detections: Optional[Dict[str, List[Detection]]] = None,
        extraction_scale: float = 0.0,
        envelope_mask: Optional[Tuple[Tuple[float, float, float, float], ...]] = None,
        observation: Any = None,
        **kwargs: Any,
    ) -> List[Detection]:
        if observation is None:
            return []

        Eg = getattr(observation, "_gabor_complex", None)
        if Eg is None:
            return []

        thetas = getattr(observation, "_gabor_thetas", None)
        sfs = getattr(observation, "_gabor_sfs", None)
        if thetas is None or sfs is None:
            return []

        from scipy.ndimage import maximum_filter

        gmax = float(Eg.max()) if Eg.size > 0 else 0.0
        if gmax < 1e-6:
            return []

        # [M57 / 3.2] WHICH LENGTH WAS THE CONSTANT.  The end-stopped flank length is
        # `L_opt = kappa * GABOR_SIGMA_X_FRAC / sf`, i.e. it is already expressed in units of
        # the BANK's kernel, and the bank is built at `_front_end_scale(h, w)` -- so the FLANK
        # already tracks the frame and multiplying kappa by that scale again would make the
        # receptive field shrink as the image grows.
        #
        # The NMS WINDOW and the rim are the pixel quantities: `L_px = kappa * 3` is a constant
        # 4.5 px whatever the frame, so at 128 px the window suppressed a 3x3 region of an object
        # that occupies half the image, while at 512 it was a 4.5 px speck on an object ten times
        # larger and every ripple of the response survived.  Measured on one synthetic object at
        # 128/256/512 px, terminations per object: constant window 43 / 218 / 410 (2.0x more at
        # 512 than at 128); window scaled with the frame 266 / 218 / 146 (1.8x the other way);
        # window scaled and rim NOT scaled (the rim is a border guard, a pixel safety margin, not
        # a property of the object) 154 / 218 / 155.  That last one is the fix.
        _fe_scale = 1.0
        try:
            from contours_ownership.contour_field import front_end_scale as _fes
            _h, _w = int(Eg.shape[-2]), int(Eg.shape[-1])
            _fe_scale = float(_fes(_h, _w))
        except (ImportError, AttributeError, TypeError, ValueError):  # pragma: no cover - defensive  # [C2/FF-21]
            _fe_scale = 1.0
        # THE NMS WINDOW AND THE RIM ARE DIFFERENT KINDS OF QUANTITY.  The window is how
        # far apart on the OBJECT two terminations must be, so it is the flank length times
        # the frame scale; the rim is a BORDER GUARD -- a safety margin from the pad band,
        # a pure pixel count -- so it is the flank length alone, unscaled.  Scaling both was
        # measured (one synthetic object at 128/256/512 px): 0.67 / 1.00 / 3.11 relative
        # terminations, i.e. it moved the problem instead of fixing it; the window alone
        # gives 1.22 / 1.00 / 0.67, and the two effects are what the combined 2.04 / 1.00 /
        # 1.41 was.  What remains is the discrete peak map (a 3 px window on a 512 px frame
        # cannot resolve the object's own 4-px-apart ripples), which this lens does not own:
        # the FIELD's peak extraction decides it.
        _kappa = float(P.ENDSTOP_FLANK_KAPPA)

        # [A4] memoised map (shared with the chord gate): one compute
        # per observation instead of recomputing here; the cached
        # rel_best uses the identical max-combination formula.
        # [FIX-4] the memo is honoured only when BOTH caches are seeded
        # (the chord gate via endstopped_map_for seeds both).  Otherwise
        # compute through this module's compute_endstopped_map seam --
        # the pre-A4 call site -- and seed both caches.  The old code
        # called endstopped_map_for unconditionally and returned []
        # when it produced None, making the compute branch dead and
        # breaking any caller/test that patches the seam (the A4
        # endstopped test failure): a fresh observation double has no
        # seeded cache, so the memo path computed the REAL map and the
        # patched evidence never reached the lens.
        _rel = getattr(observation, "_endstopped_rel_cache", None)
        _cached = getattr(observation, "_endstopped_map_cache", None)
        # [A7/FF-22a] memo honoured only on fingerprint match (same
        # Eg/thetas/kappa/double-ratio the map was computed from).
        _fp = _endstopped_fp(Eg, thetas, _kappa)
        if getattr(observation, "_endstopped_map_fp", None) != _fp:
            _rel = None
            _cached = None
        if _rel is not None and _cached is not None:
            rel_best, side = _cached[0], _cached[1]
            rel_s, rel_d = _rel
        else:
            rel_s, rel_d, side = compute_endstopped_map(
                Eg, thetas, sfs, kappa=_kappa)
            # identical combination to endstopped_map_for (derived_common)
            rel_best = np.where(rel_d >= P.ENDSTOP_DOUBLE_RATIO * rel_s,
                                rel_d, rel_s)
            try:
                observation._endstopped_map_fp = _fp
                observation._endstopped_rel_cache = (rel_s, rel_d)
                observation._endstopped_map_cache = (
                    np.ascontiguousarray(rel_best),
                    np.ascontiguousarray(side), list(thetas),
                    np.ascontiguousarray(Eg))
            except Exception:                                  # pragma: no cover
                pass

        # [B7] TWO energy conditions: the relative frac-of-max AND the
        # frame's own measured noise floor (med + 3*MAD -- the k=3 the
        # noise_floor module records for this gate).  A channel can
        # clear a quarter of a hot frame's max while sitting inside
        # that frame's background noise.
        # [FIX-4] the floor is PER-CHANNEL (each (theta, sf) plane's own
        # med+3MAD): a single global floor let one hot channel's spread
        # gate out every other channel, and on a uniformly hot fixture
        # it exceeded gmax itself (floor 1.9 > max 1.0 -> zero emissions
        # anywhere -- the degenerate half of the A4 test failure).
        from fixed_features.noise_floor import measured_floor
        _floor_c = np.array(
            [[measured_floor(Eg[_it, _isf], 3.0)[2]
              for _isf in range(Eg.shape[1])]
             for _it in range(Eg.shape[0])], dtype=np.float64)
        energy_ok = ((Eg >= P.ENDSTOP_ENERGY_FRAC * gmax)
                     & (Eg >= _floor_c[:, :, None, None]))
        win = np.max(np.where(energy_ok, rel_best, -np.inf), axis=(0, 1))

        L_px = max(1.0, _kappa * 3.0)
        # the NMS window is in pixels on the OBJECT, so it is the flank length times the
        # frame's own scale (`_fe_scale` is 1.0 at the 256x256 reference).
        size = max(3, int(round(P.ENDSTOP_NMS_MULT * L_px * _fe_scale)))
        # [Audit] strict positivity: on a flat plateau win == 0 everywhere
        # satisfies >= the max filter and emitted z=0 detections with no
        # terminator contrast at all.
        peaks = (win > 0.0) & (win >= maximum_filter(win, size=size)) & energy_ok.any(axis=(0, 1))

        rim = int(round(P.ENDSTOP_RIM_FRAC * L_px))
        if rim > 0:
            peaks[:rim, :] = False
            peaks[-rim:, :] = False
            peaks[:, :rim] = False
            peaks[:, -rim:] = False

        emitted: List[Detection] = []
        n_theta = P.ORIENTATION_N_THETA
        nsf = len(sfs)
        ys, xs = np.nonzero(peaks)
        self._candidates_evaluated += len(ys)
        for y, x in zip(ys.tolist(), xs.tolist()):
            # [Audit] argmax over energy-qualified channels only (win
            # already masks with -inf; the raw rel_best argmax could
            # pick a low-energy channel with a higher ratio).
            channel = int(np.argmax(np.where(
                energy_ok[:, :, y, x], rel_best[:, :, y, x], -np.inf)))
            it, isf = divmod(channel, rel_best.shape[1])
            rel_s_v = float(rel_s[it, isf, y, x])
            rel_d_v = float(rel_d[it, isf, y, x])
            strength = max(rel_s_v, rel_d_v)
            if rel_d_v >= P.ENDSTOP_DOUBLE_RATIO * rel_s_v:
                ends = 0
            else:
                ends = 2 if int(side[it, isf, y, x]) > 0 else 1

            # [B7] bins through the ENDSTOPPED unit table (POPULATION_
            # SLOTS); the ends slot is a lookup_key categorical and
            # keeps its direct assignment above.
            _es_spec = _ENDSTOPPED_SPEC
            theta_bin = quantise(_es_spec["theta"],
                                 (it / max(len(thetas), 1)) * math.pi)
            sf_bin = quantise(_es_spec["sf"], isf / max(nsf - 1, 1))
            strength_bin = quantise(_es_spec["strength"],
                                    clamp(strength, 0.0, 1.0))

            syn = hash_64(
                serialize_tuple([
                    serialize_int(y),
                    serialize_int(x),
                    serialize_int(it),
                    serialize_int(isf),
                ])
            )
            if anchor_positions is not None and isinstance(anchor_positions, dict):
                anchor_positions[syn] = (float(x), float(y))

            _es_slots = (
                float(theta_bin),
                float(sf_bin),
                float(ends),
                float(strength_bin),
            )
            # [GRADED POPULATION] Built from the CONTINUOUS measurements: the
            # terminator's orientation (in radians), the scale index
            # (normalised), the SIGNED open side (-1 open toward -a, +1
            # toward +a, 0 no end) and the end-stop strength. The bins stay
            # the lookup key.
            _es_pop = population_from_values(
                "ENDSTOPPED",
                ((it / max(len(thetas), 1)) * math.pi,
                 (isf / max(nsf - 1, 1)),
                 (0.0 if ends == 0 else (1.0 if ends == 2 else -1.0)),
                 float(clamp(strength, 0.0, 1.0))))
            emitted.append(
                Detection(
                    k="EndStopped",
                    source_layer=0,
                    scale=0,
                    sigma=TypedSignature(
                        kind="CANONICAL",
                        class_="ENDSTOPPED",
                        relation="LINE_TERMINATION",
                        quantized=_es_slots,
                        population=_es_pop,
                    ),
                    alpha=syn,
                    z=strength,
                    t=t,
                    rho=(("entity", syn, 0, "+"),),
                )
            )
        self._emitted_total += len(emitted)
        return emitted

    def get_diagnostics(self) -> Dict[str, int]:
        return {
            "candidates_evaluated": self._candidates_evaluated,
            "emitted_total": self._emitted_total,
        }

