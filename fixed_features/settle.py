"""Coarse-to-fine settling of image detections."""
from __future__ import annotations

from dataclasses import dataclass

import contracts._text as P
from fixed_features.base import LensExecutor


@dataclass(frozen=True)
class _FrameAnchors:
    entity_indices: range
    t: int = 0


class SettleLoop:
    """Refine fine-scale detections, updating presence once per presentation."""

    def __init__(self, run_coarse_pass: bool = False):
        self.lenses = LensExecutor()
        # [A6/FF-13] opt-in coarse pass (see step): default off.
        self.run_coarse_pass = bool(run_coarse_pass)
        # [B4] the last step's settle outcome, recorded instead of leaving
        # convergence implicit in the iteration count nobody kept.
        self.converged: bool = False
        self.last_iterations: int = 0

    def step(self, t, obs, *, anchor_positions=None):
        # [A6/FF-13] the coarse pass's detections were DISCARDED and
        # its homeostasis isolated -- it only warmed lens caches at
        # the price of a full second run_all over the coarse frame.
        # Skipped by default; opt back in with run_coarse_pass=True.
        # Kept unconditionally when SETTLE_MAX_ITERS < 1: then the
        # fine loop never runs and the coarse pass is the only thing
        # that sets LensExecutor.t (base.py run_all: self.t = t).
        if not self.run_coarse_pass and P.SETTLE_MAX_ITERS >= 1:
            coarse_obs = None
        else:
            coarse_obs = obs.at_scale(P.PYRAMID_N_LEVELS - 1)
        if coarse_obs is not obs and coarse_obs is not None:
            coarse_anchors = _FrameAnchors(range(coarse_obs.num_atoms()))
            # [B4] the coarse pass is now ISOLATED: update_homeostasis=False
            # propagates through every emission/manual update in the
            # executor, so the coarse pass moves no theta/C/F/M_prev and
            # writes no coarse anchors into the fine-scale position map.
            # (It previously updated lens homeostasis despite asking not
            # to -- only the presence update honoured the flag.)
            self.lenses.run_all(coarse_anchors, coarse_obs, t - 1,
                                update_homeostasis=False, anchor_positions={})

        anchors = _FrameAnchors(range(obs.num_atoms()), t)
        prev_dets = detections = set()
        # The former hypothesis stability was always 1 on the image route.
        threshold = 1.0 - P.SETTLE_STABILITY_EPS
        self.converged = False
        for iteration in range(P.SETTLE_MAX_ITERS):
            detections = set(self.lenses.run_all(
                anchors, obs, t, update_homeostasis=iteration == 0,
                anchor_positions=anchor_positions))
            self.last_iterations = iteration + 1
            # [A7/FF-22a] the old `1.0 > threshold` conjunct made
            # SETTLE_STABILITY_EPS <= 0 a silent never-converge trap
            # (threshold >= 1 unreachable by any stability <= 1);
            # stability > threshold already encodes that, so the
            # conjunct is dropped -- behaviour identical, intent clear.
            if iteration > 0 and _det_stability(prev_dets, detections) > threshold:
                self.converged = True
                break
            prev_dets = detections
        return detections


def _det_stability(prev, curr):
    if not prev and not curr:
        return 1.0
    a = {hash(d) for d in prev}
    b = {hash(d) for d in curr}
    return len(a & b) / max(len(a | b), 1)
