"""[1A.1] build_atoms_fit two-clip smoke: full FIT + DEV path.

Regression: 4455453 deleted ``negs[stem] = _make_negatives(...)``
when removing Arm A, leaving ``negs = {}`` -- both the FIT
materialisation (:280) and the DEV evaluation (:380) crashed with
KeyError on ``negs[stem]``.  This test drives ``build()`` end-to-end
on two tiny synthetic clips (one pinned FIT, one pinned DEV) so the
restored assignment is exercised at both consumption sites.
"""
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "build_atoms_fit", ROOT / "scripts" / "build_atoms_fit.py")
BAF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BAF)


def _clip(path, seed):
    rng = np.random.default_rng(seed)
    w, h = 64, 48
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    base = (rng.random((h, w)) * 60 + 90).astype(np.float64)
    blob = np.exp(-((xx - 32) ** 2 + (yy - 24) ** 2) / (2 * 9.0 ** 2)) * 120
    frames = []
    for t in range(3):
        img = base + blob * (0.7 + 0.15 * t) + t * 3.0
        frames.append(np.clip(img, 0, 255).astype(np.uint8))
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                         10.0, (w, h), isColor=False)
    assert vw.isOpened(), "mp4v writer unavailable in this cv2 build"
    for f in frames:
        vw.write(f)
    vw.release()


def _pairs(path, stem, group):
    recs = []
    for pid, x in enumerate((14.0, 32.0, 50.0)):
        recs.append(dict(
            session_id=stem, instance_group=group, point_id=pid,
            frame_a=0, frame_b=2, x_a=x, y_a=24.0, x_b=x + 1.0, y_b=24.0,
            radius=6.0, is_grid=False, kind="track",
            channels=["BOUNDARY", "COLOUR"],
            step_fb_err=0.1, affine_keyframe_fb_err=0.2,
            geometric_change=False, photometric_change=True,
            photo_delta=0.05, use_for_identity=True,
            use_for_view_spread=False))
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return recs


def test_make_negatives_restored_assignment(tmp_path):
    recs = _pairs(tmp_path / "x_pairs.jsonl", "x", "g")
    negs = BAF._make_negatives(recs, np.random.default_rng(0))
    # same (frame_a, frame_b, radius) group, endpoints 18px apart
    # (> 2.5 * 6) -> every positive gets a negative partner.
    assert set(negs) == {0, 1, 2}
    assert all(j != i for i, j in negs.items())


def test_build_atoms_fit_two_clip_smoke(tmp_path):
    videos = {}
    for stem, group, seed in (("clipA", "gA", 1), ("clipB", "gB", 2)):
        vp = tmp_path / ("%s.mp4" % stem)
        _clip(vp, seed)
        _pairs(tmp_path / ("%s_pairs.jsonl" % stem), stem, group)
        videos[stem] = str(vp)
    out = tmp_path / "atoms_fit.npz"
    artifact = BAF.build(str(tmp_path), videos, smoke=[], seed=0,
                         out_path=str(out),
                         split_overrides=["clipA=fit", "clipB=dev"])
    assert artifact is not None
    assert out.exists()
