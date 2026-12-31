"""Commit C follow-up pins: the REAL fold-step/surface-fold emission
rate is the GATED rate (``|dact| > max(SURFACE_ACT_STEP_MIN, p75)``),
not the raw pairwise ``|dSURFACE[26]| > 0.05`` fraction Commit C
reported (0.82-0.86).  Measured on cat1 (640x360): raw 0.875/0.892
vs gated fold emission 97/2944 = 3.3% (f15) and 83/2934 = 2.8%
(f40) of _emit_surface candidate evaluations; a uniform view emits
ZERO fold edges (the absolute 0.05 noise floor).  These pins encode
both invariants.  No production code change: Commit C's SURFACE[26]
mean-activity fix already landed; this corrects the reported metre
and guards the gate."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import channels_placemap.continuity as CT
import channels_placemap.placemap as PM


def _build(img, tag):
    import cv2
    tmp = Path(tempfile.mkdtemp(prefix="cfold_"))
    p = str(tmp / "i.png")
    cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return PM.build_place_map(p, view_id=f"{tag}:0", object_id=tag), p


def _flat_img():
    rng = np.random.default_rng(1)
    return (120 + rng.integers(0, 2, (200, 200, 1))).repeat(3, axis=2) \
        .astype(np.uint8)


def _texhalf_img():
    rng = np.random.default_rng(2)
    img = np.full((200, 200, 3), 128, dtype=np.uint8)
    tex = (110 + rng.integers(0, 90, (200, 100, 1))).repeat(3, axis=2) \
        .astype(np.uint8)
    img[:, 100:] = tex
    return img


def test_flat_view_emits_zero_fold_edges():
    """Design intent (continuity.py step-branch comment): an
    (almost) uniform view must emit ZERO fold_step/surface_fold
    edges -- the SURFACE_ACT_STEP_MIN absolute floor, not the p75,
    governs noise-only activity differences."""
    pm, p = _build(_flat_img(), "flat")
    geoms = CT.build_channel_geometries(pm, p)
    kinds = Counter(e.kind for e in geoms["SURFACE"].edges)
    assert kinds.get("fold_step", 0) == 0
    assert kinds.get("surface_fold", 0) == 0
    assert kinds.get("texture_boundary", 0) == 0


def test_fold_emission_is_gated_far_below_raw_activity_rate():
    """On a half-textured view the emitted fold rate (folds per
    _emit_surface candidate evaluation) is strictly positive but
    far below BOTH the raw pairwise |dSURFACE[26]|>0.05 rate and
    10%: the binding threshold is max(0.05, global p75 of |dact|),
    and candidate pairs are local/feature-similar by construction.
    (Probe values: raw 0.341, gated 15/2874 = 0.005.)"""
    pm, p = _build(_texhalf_img(), "texhalf")
    act = np.array([r.surface[26] for r in pm.readouts], float)
    iu = np.triu_indices(len(act), k=1)
    raw_rate = float(np.mean(np.abs(act[iu[0]] - act[iu[1]]) > 0.05))

    count = {"n": 0}
    orig = CT._emit_surface

    def counting(*a, **k):
        count["n"] += 1
        return orig(*a, **k)

    CT._emit_surface = counting
    try:
        geoms = CT.build_channel_geometries(pm, p)
    finally:
        CT._emit_surface = orig

    kinds = Counter(e.kind for e in geoms["SURFACE"].edges)
    folds = kinds.get("fold_step", 0) + kinds.get("surface_fold", 0)
    assert count["n"] > 0 and folds > 0
    gated_rate = folds / count["n"]
    assert gated_rate < raw_rate
    assert gated_rate < 0.10
