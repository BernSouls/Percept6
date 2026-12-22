"""Coarse-to-fine settling of image detections."""
from __future__ import annotations

from dataclasses import dataclass

import parameters as P
from lenses.base import LensExecutor


@dataclass(frozen=True)
class _FrameAnchors:
    entity_indices: range
    t: int = 0


class SettleLoop:
    """Refine fine-scale detections, updating presence once per presentation."""

    def __init__(self):
        self.lenses = LensExecutor()

    def step(self, t, obs, *, anchor_positions=None):
        coarse_obs = obs.at_scale(P.PYRAMID_N_LEVELS - 1)
        if coarse_obs is not obs and coarse_obs is not None:
            coarse_anchors = _FrameAnchors(range(coarse_obs.num_atoms()))
            # Preserve the coarse pass's lens state updates, without writing
            # coarse anchors into the fine-scale position map or changing presence.
            self.lenses.run_all(coarse_anchors, coarse_obs, t - 1,
                                update_homeostasis=False, anchor_positions={})

        anchors = _FrameAnchors(range(obs.num_atoms()), t)
        prev_dets = detections = set()
        # The former hypothesis stability was always 1 on the image route.
        threshold = 1.0 - P.SETTLE_STABILITY_EPS
        for iteration in range(P.SETTLE_MAX_ITERS):
            detections = set(self.lenses.run_all(
                anchors, obs, t, update_homeostasis=iteration == 0,
                anchor_positions=anchor_positions))
            if iteration > 0 and 1.0 > threshold and _det_stability(prev_dets, detections) > threshold:
                break
            prev_dets = detections
        return detections


def _det_stability(prev, curr):
    if not prev and not curr:
        return 1.0
    a = {hash(d) for d in prev}
    b = {hash(d) for d in curr}
    return len(a & b) / max(len(a | b), 1)
