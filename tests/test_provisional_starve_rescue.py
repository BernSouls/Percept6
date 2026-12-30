"""[Phase 3.2(c)] provisional starve rescue in
``mechanisms.attention_memory.provisional_seeds``.

Background: cat3 trace t100 abstains forever
(``empty_stage=fg_empty``: banked, 48 matched places, zero fg
identity in the pools).  The fg-gated provisional proposal also
starved there (split abstention empties the fg set while tracks
exist).  The rescue ranks ALL finite track rows by the same
STRICT enclosure bar (>0.5, top-150) when the fg selection yields
< 3 points; the runner now also engages the provisional pool
whenever all verified pools are empty (pre-bank or post-bank).

Pins:
* all-bg tracks + enclosure blob -> rescue returns blob rows.
* fg enclosure path sufficient -> legacy fg-only selection
  (bg rows with high enclosure are NOT admitted).
* no enclosure map + empty fg -> None (no unranked all-rows
  dump -- the measured 79% flood stays rejected).
* motion branch sufficient -> unchanged fg motion selection.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mechanisms.attention_memory.provisional_seeds import (  # noqa: E402
    provisional_seed_points,
)

W, H = 90, 40


def _tracks(n=12):
    prev = np.tile([10., 10.], (n, 1)) + np.arange(n)[:, None] * [6., 3.]
    return prev, prev.copy()   # zero-ish motion: residuals ~0


def _enc_blob(x0, x1):
    e = np.zeros((H, W))
    e[5:35, x0:x1] = 0.9
    return e


def test_all_bg_tracks_rescued_by_enclosure():
    prev, cur = _tracks()
    cur = cur + [0.2, 0.1]
    bgv = np.ones(12, bool)          # split abstained: no fg rows
    out = provisional_seed_points((prev, cur, bgv), _enc_blob(45, 85), W, H)
    assert out is not None and len(out) >= 3
    assert (out[:, 0] >= 45).all()   # only enclosure-blob rows


def test_fg_enclosure_path_unchanged_when_sufficient():
    prev, cur = _tracks()
    bgv = np.array([False] * 4 + [True] * 8)
    enc = _enc_blob(5, 30) + _enc_blob(45, 85)   # both blobs high
    out = provisional_seed_points((prev, cur, bgv), enc, W, H)
    assert out is not None
    # legacy: fg rows only (x = 10,16,22,28), bg blob ignored
    assert np.allclose(sorted(out[:, 0]), [10., 16., 22., 28.])


def test_no_enclosure_map_no_unranked_dump():
    prev, cur = _tracks()
    bgv = np.ones(12, bool)
    assert provisional_seed_points((prev, cur, bgv), None, W, H) is None


def test_motion_branch_sufficient_unchanged():
    # no enclosure evidence anywhere -> legacy motion set is the
    # last resort, unchanged
    prev, cur = _tracks()
    bgv = np.array([False, False, False] + [True] * 9)
    cur[0] += [5., 0.]
    cur[1] += [6., 0.]
    cur[2] += [7., 0.]
    out = provisional_seed_points(
        (prev, cur, bgv), np.zeros((H, W)), W, H)
    assert out is not None and len(out) == 3
    assert np.allclose(sorted(out[:, 0]), [15., 22., 29.])  # cur pos


def test_motion_enc_weak_prefers_enclosure_rescue():
    # [Phase 3.2(c) refinement] fg motion rows on open background
    # (enc 0; cat3 t100 disease: 41 motion pts, 1 enclosure pass)
    # must yield to the enclosure fallbacks when a blob exists.
    prev, cur = _tracks()
    bgv = np.array([False, False, False] + [True] * 9)
    cur[0] += [5., 0.]
    cur[1] += [6., 0.]
    cur[2] += [7., 0.]
    out = provisional_seed_points((prev, cur, bgv), _enc_blob(45, 85), W, H)
    assert out is not None and len(out) >= 3
    assert (out[:, 0] >= 45).all()   # enclosure blob, not motion pts


def test_motion_enc_strong_subset_returned():
    # fg motion rows inside the enclosure blob -> strong subset
    # (legacy motion points, enclosure-supported) returned.
    prev, cur = _tracks()
    bgv = np.array([False, False, False] + [True] * 9)
    cur[0] += [5., 0.]
    cur[1] += [6., 0.]
    cur[2] += [7., 0.]
    enc = _enc_blob(5, 30) + _enc_blob(45, 85)
    out = provisional_seed_points((prev, cur, bgv), enc, W, H)
    assert out is not None and len(out) == 3
    assert np.allclose(sorted(out[:, 0]), [15., 22., 29.])
