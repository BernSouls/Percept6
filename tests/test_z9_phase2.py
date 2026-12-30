"""[Build Z9 Part 2] split_bg_fg hypothesis-compare tests.

Moved to p6ext/fg_split.py from scripts/pc_eval_video.py (thin
re-export kept).  Pins:
- shaken camera with only 12 still points: dominant (camera)
  motion wins, blanket tracks are background, not foreground;
- featureless border still refuses RANSAC promotion (turntable
  guard, also pinned in tests/test_build_u.py);
- ambiguous 50/50 split abstains with empty fg;
- still camera keeps the strict witnesses (near-identity H1).
"""
import numpy as np
import pytest

from mechanisms.motion_ego_rigidity.fg_split import split_bg_fg
from mechanisms.motion_ego_rigidity.fg_split import split_bg_fg as _mod_fn


def _grid(n, lo=10.0, hi=118.0, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(lo, hi, size=(n, 2))


def _rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def test_reexport_identity():
    import os as _os, sys as _sys
    _scripts = _os.path.join(_os.path.dirname(_os.path.dirname(
        _os.path.abspath(__file__))), "scripts")
    if _scripts not in _sys.path:
        _sys.path.insert(0, _scripts)
    import pc_eval_video as PEV
    assert PEV.split_bg_fg is _mod_fn


def test_shaken_camera_twelve_still_points_dominant_wins():
    wh = (128, 128)
    still = _grid(12, seed=7)                       # >=12, spread ok
    mov_base = _grid(300, seed=8)
    c = np.array([64.0, 64.0])
    mov = c + (mov_base - c) @ _rot(2.0).T + np.array([4.0, -1.0])
    prev = np.vstack([still, mov_base])
    cur = np.vstack([still, mov])
    ages = np.full(len(prev), 5)
    mask, mode = split_bg_fg(prev, cur, ages, wh,
                             border_textured=True, return_mode=True)
    assert mode == "dominant"
    assert mask[12:].sum() >= 250        # blanket/camera tracks = bg
    assert not mask[:12].any()           # still points are not bg


def test_featureless_border_refuses_promotion_new_module():
    wh = (128, 128)
    prev = _grid(60, seed=1)
    centre = np.array([64.0, 64.0])
    cur = centre + (prev - centre) @ _rot(4.0).T + np.array([1.5, 0.0])
    ages = np.full(60, 5)
    mask, mode = split_bg_fg(prev, cur, ages, wh,
                             border_textured=False, return_mode=True)
    assert mode == "static_strict_featureless"
    assert mask.sum() == 0


def test_ambiguous_split_abstains_empty_fg():
    wh = (128, 128)
    still = _grid(40, seed=11)
    mov_base = _grid(40, seed=12)
    mov = mov_base + np.array([6.0, 0.0])
    prev = np.vstack([still, mov_base])
    cur = np.vstack([still, mov])
    ages = np.full(len(prev), 5)
    mask, mode = split_bg_fg(prev, cur, ages, wh, seed=3,
                             border_textured=True, return_mode=True)
    assert mode.startswith("abstain")
    # [Build Z9.5 Bug A] abstain returns EMPTY bg (unobservable ego);
    # callers must yield fg=[] on abstain, never fg = ~bg.
    assert not mask.any()


def test_still_camera_keeps_strict_witnesses():
    wh = (128, 128)
    still = _grid(100, seed=13)
    fg_base = _grid(30, seed=14)
    fg = fg_base + np.array([8.0, 3.0])
    prev = np.vstack([still, fg_base])
    cur = np.vstack([still, fg])
    ages = np.full(len(prev), 5)
    mask, mode = split_bg_fg(prev, cur, ages, wh,
                             border_textured=True, return_mode=True)
    assert mode == "static_strict"
    assert mask[:100].all() and not mask[100:].any()


# ------------------------------------------------------- [Z9.5 Bug A/B]
def test_z95_fourteen_still_hundred_pan_dominant_bg():
    """14 still + 100 pan: dominant motion wins, pan = bg (no
    12-point strict short-circuit)."""
    wh = (128, 128)
    still = _grid(14, seed=21)
    pan_base = _grid(100, seed=22)
    c = np.array([64.0, 64.0])
    pan = c + (pan_base - c) @ _rot(2.0).T + np.array([4.0, -1.0])
    prev = np.vstack([still, pan_base])
    cur = np.vstack([still, pan])
    ages = np.full(len(prev), 5)
    mask, mode = split_bg_fg(prev, cur, ages, wh,
                             border_textured=True, return_mode=True)
    assert mode == "dominant"
    assert mask[14:].sum() >= 90          # pan tracks are bg witnesses
    assert not mask[:14].any()


def test_z95_age1_static_tracks_classified_bg():
    """[F3] age==1 still tracks must enter bg (fg=0 when still),
    not leak into fg by complement."""
    wh = (128, 128)
    pts5 = _grid(50, seed=23)
    pts1 = _grid(50, seed=24)
    prev = np.vstack([pts5, pts1])
    cur = prev.copy()
    ages = np.array([5] * 50 + [1] * 50)
    mask, mode = split_bg_fg(prev, cur, ages, wh,
                             border_textured=True, return_mode=True)
    assert mask.all()                     # fg = ~bg is empty
    assert mode in ("static_strict", "dominant")


def test_z95_age1_pan_tracks_classified_bg_under_dominant():
    """[F3] age==1 tracks moving with the camera are bg under the
    winning dominant hypothesis (aged subset decides, all finite
    tracks classified)."""
    wh = (128, 128)
    base5 = _grid(60, seed=25)
    base1 = _grid(60, seed=26)
    c = np.array([64.0, 64.0])
    def pan(p):
        return c + (p - c) @ _rot(2.0).T + np.array([4.0, -1.0])
    prev = np.vstack([base5, base1])
    cur = np.vstack([pan(base5), pan(base1)])
    ages = np.array([5] * 60 + [1] * 60)
    mask, mode = split_bg_fg(prev, cur, ages, wh, seed=4,
                             border_textured=True, return_mode=True)
    assert mode == "dominant"
    assert mask.all()                     # everything camera-coherent


def test_z95_ambiguous_abstains_empty_bg_contract():
    """[Bug A] 50/50 split: abstain_ambiguous + EMPTY bg mask."""
    wh = (128, 128)
    still = _grid(40, seed=31)
    mov_base = _grid(40, seed=32)
    mov = mov_base + np.array([6.0, 0.0])
    prev = np.vstack([still, mov_base])
    cur = np.vstack([still, mov])
    ages = np.full(len(prev), 5)
    mask, mode = split_bg_fg(prev, cur, ages, wh, seed=3,
                             border_textured=True, return_mode=True)
    assert mode == "abstain_ambiguous"
    assert not mask.any()                 # unobservable ego, not all-bg
