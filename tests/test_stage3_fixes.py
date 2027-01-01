"""Stage 3 (N5 / belief_lab audit / N6) targeted tests.

N5: the provisional minority-union trigger compares UNIQUE fg
points against the unique enclosure-strong count (I4 fixed the
strong side; the row-count side still suppressed the union when
the fg selection was duplication-heavy).
belief_lab audit: filter_seed_points must not Lab-gate on a
belief_lab handed over with NO belief mask (no mask = no belief,
belief_present/CF-11 semantics); recorded in info.
N6: f1_probe GT lookup maps capture index -> source index
(stride 2): white k30 -> t0060.
"""
import sys

import numpy as np

sys.path.insert(0, "scripts")

from attention_memory.provisional_seeds import provisional_seed_points
from figure.figure import filter_seed_points


# ---------------------------------------------------------------- N5
def test_n5_provisional_union_uses_unique_fg_count():
    H, W = 40, 200
    enc = np.zeros((H, W))
    enc[5:35, 5:60] = 0.9
    enc[5:35, 100:190] = 0.9
    # fg: 10 unique points x4 duplicated rows, moving (+5, 0).
    fg_unique = [(float(x), 10.0) for x in range(8, 58, 5)]
    prev_fg, cur_fg = [], []
    for p in fg_unique:
        for _ in range(4):
            prev_fg.append(p)
            cur_fg.append((p[0] + 5.0, p[1]))
    # still-body: 80 unique enclosure-strong rows, zero motion.
    bg_unique = [(float(x), 20.0) for x in range(102, 182)]
    prev = np.array(prev_fg + bg_unique, float)
    cur = np.array(cur_fg + bg_unique, float)
    bgv = np.array([False] * len(prev_fg) + [True] * len(bg_unique), bool)
    out = provisional_seed_points((prev, cur, bgv), enc, W, H)
    assert out is not None
    xs = set(np.round(out[:, 0]).astype(int))
    # unique fg 10*3=30 < 90 unique strong -> minority union fires.
    assert len(xs & {int(p[0]) for p in bg_unique}) >= 10
    # fg selection retained (at moved positions).
    assert {int(p[0]) + 5 for p in fg_unique} <= xs


# ------------------------------------------------------- belief_lab
def _cluster_pts():
    pts = np.array([[20, 20], [23, 21], [21, 24], [24, 24],
                    [19, 23]], float)
    return pts


def test_belief_lab_without_mask_does_not_gate():
    pts = _cluster_pts()
    pc = np.full(len(pts), 0.9)
    pl = np.tile([170.0, -25.0, -35.0], (len(pts), 1))  # far from proto
    kept, info = filter_seed_points(
        pts, pc, pl, belief_mask=None,
        belief_lab=np.array([100.0, 20.0, 10.0]))
    assert info["belief_lab_no_mask_ignored"] is True
    assert info["reason"] != "belief_lab_gate_empty"
    assert len(kept) == len(pts)


def test_belief_lab_with_mask_still_gates():
    pts = _cluster_pts()
    pc = np.full(len(pts), 0.9)
    pl = np.tile([170.0, -25.0, -35.0], (len(pts), 1))
    belief = np.zeros((100, 100), bool)
    belief[10:40, 10:40] = True
    kept, info = filter_seed_points(
        pts, pc, pl, belief_mask=belief,
        belief_lab=np.array([100.0, 20.0, 10.0]))
    assert info["belief_lab_no_mask_ignored"] is False
    assert len(kept) == 0
    assert info["reason"] == "belief_lab_gate_empty"


# ---------------------------------------------------------------- N6
def test_n6_f1_probe_gt_uses_source_index():
    import f1_probe
    cap_fr = {"mask": np.zeros((72, 128), bool), "enclosure": None,
              "seed_info": {}, "seed_pixels": 0, "seed_source": None,
              "abstain_reason": None}
    out = f1_probe.target_metrics("white", 30, cap_fr, None, None)
    # capture k30 at stride 2 -> source t0060 (exists in iou_masks).
    assert out["gt_frame"] == 60
    assert out["gt_mask_frac"] > 0.0
    assert out["iou"] == 0.0  # empty mask vs real GT: scored, not None


def test_n6_f1_probe_stride_matches_loader():
    import f1_probe
    import inspect_channels as IC
    assert f1_probe.CAPTURE_STRIDE == 2
    # loader default the probe relies on (explicit now, kept honest)
    import inspect as _i
    assert _i.signature(IC.load_frames).parameters["stride"].default == 2
