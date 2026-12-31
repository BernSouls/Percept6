"""[Commit 3] Object support decoupled from motion-only cropping.

Two pins:

* ``_z4_motion_gate``: belief (motion) points clustered on a
  mover at x~12 must not crop the gate disk away from still
  object support at x=90.  With bank-matched static witness
  points (``_static_matched_pts``) spanning the support, the
  accepted region widens to cover it (extent at/near the
  growth cap, right edge past the control's).  Control: no
  static witness adds nothing (honest pre-bank).  Pre-fix
  the support union does not exist and the region stays at
  the 0.55*max_extent floor around the mover.

* ``provisional_seed_points``: when the motion-defined fg
  selection is a small minority (<1/3) of ALL enclosure-strong
  track rows (cat1 t15 disease: split labels only the moving
  head fg; the still body rides dominant background motion),
  the enclosure-ranked all-rows set joins the proposal.
  Sufficient fg selections stay fg-only (legacy contract).
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from attention_memory.provisional_seeds import provisional_seed_points  # noqa: E402
from orchestrator.runner import Stage1Runner  # noqa: E402


def _gate_runner(support=True):
    r = Stage1Runner([])
    r._image = np.zeros((100, 100, 3), np.uint8)
    bel_pts = tuple(
        (12.0 + dx, 50.0 + dy)
        for dx in (-2.0, 0.0, 2.0) for dy in (-2.0, 0.0))[:8]
    r.last_top_down_belief = NS(active=True,
                                expected_fg_points=bel_pts)
    r._pm = NS(
        support_radius=10.0, extent=80.0,
        places=[NS(anchor=(float(x), 50.0))
                for x in range(10, 91, 10)])
    r._parts2d = {}
    r._positions2d = {}
    r._cur_view_id = "v1"
    r._z4_last_region = None
    r._z4_gate_calls = 0
    r._z4_region_extent = 80.0
    r._z4_max_extent = 0.0
    # Bank-matched static witness: still-support anchors at
    # x=10..90 (the mover cluster is at x~12).  Control: none.
    r._static_matched_pts = (
        np.array([[float(x), 50.0] for x in range(10, 91, 10)])
        if support else np.zeros((0, 2)))
    r._get_attn = lambda: None
    r._attn_verify_pm = lambda pm: NS(action="abstain")
    return r


def test_gate_support_union_widens_region_past_mover():
    region_sup, _, _ = _gate_runner(support=True)._z4_motion_gate(None)
    region_ctl, _, _ = _gate_runner(support=False)._z4_motion_gate(None)
    assert region_sup is not None and region_ctl is not None
    # Control: mover-only disk at the 0.55*80 floor, right edge ~34.
    assert region_ctl[2] < 60.0
    assert region_ctl[0] + region_ctl[2] / 2.0 < 40.0
    # Support union: extent grows toward the cap and the disk
    # reaches well into the still support (x=90 anchors).
    assert region_sup[2] > 2.0 * region_ctl[2]
    assert region_sup[0] + region_sup[2] / 2.0 > 60.0


def test_gate_support_count_recorded():
    r = _gate_runner(support=True)
    r._z4_motion_gate(None)
    assert r._gate_support_pts == 9  # anchors x=10..90 inside mask


def _enc(w=90, h=40):
    e = np.zeros((h, w))
    e[5:35, 5:30] = 0.9
    e[5:35, 45:85] = 0.9
    return e


def _tracks(fg_xs, bg_xs):
    xs = list(fg_xs) + list(bg_xs)
    prev = np.array([[float(x), 10.0] for x in xs])
    cur = prev.copy()  # zero motion: residuals ~0
    bgv = np.array([False] * len(fg_xs) + [True] * len(bg_xs))
    return prev, cur, bgv


def test_provisional_fg_minority_unions_enclosure_strong_rows():
    # fg = 3 left rows; all enclosure-strong = 3 + 7 right rows.
    # fg fraction 3/10 < 1/3 -> all-rows ranked set joins.
    prev, cur, bgv = _tracks([10, 16, 22],
                             [46, 52, 58, 64, 70, 76, 82])
    out = provisional_seed_points((prev, cur, bgv), _enc(), 90, 40)
    assert out is not None
    xs = set(np.round(out[:, 0]).astype(int))
    assert {10, 16, 22} <= xs          # fg selection retained
    assert xs & {46, 58, 70, 82}       # still-body rows admitted


def test_provisional_fg_sufficient_stays_fg_only():
    # fg = 4 of 6 enclosure-strong rows (>=1/3) -> legacy fg-only.
    prev, cur, bgv = _tracks([10, 16, 22, 28], [52, 70])
    out = provisional_seed_points((prev, cur, bgv), _enc(), 90, 40)
    assert out is not None
    assert set(np.round(out[:, 0]).astype(int)) == {10, 16, 22, 28}
