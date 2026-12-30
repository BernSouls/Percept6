"""[Phase A3d] founding-cohort guards.

1. Fold cap: _founding_cohort expansion bounded to founding +
   next epoch.  Long tracks whose founding pins dwindled must
   not silently fold many later epochs to reach min_n.
2. Hinge-coverage guard: a founding cohort covering only one
   side of the part (far side occluded at founding) must not
   read rigid forever -- _stage2_test_part extends the cohort
   chronologically (logged) until principal-axis coverage >= 50%.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mechanisms.orchestrator.runner as R
from mechanisms.motion_ego_rigidity.rigidity import Persist


def test_founding_cohort_fold_cap():
    ep = {}
    tids = []
    for e in (1, 2, 3, 4):
        for k in range(2):
            t = f"e{e}_{k}"
            ep[t] = e
            tids.append(t)
    c = R._founding_cohort(tids, ep, 1, min_n=8)
    # founding (2) + next epoch (2) only -- NOT folded to 8.
    assert set(c) == {"e1_0", "e1_1", "e2_0", "e2_1"}


def test_founding_cohort_numeric_epoch_order():
    ep = {"a": "10", "b": "10", "c": "2", "d": "2", "e": "2", "f": "2",
          "g": "2", "h": "2", "i": "2", "j": "2"}
    c = R._founding_cohort(list(ep), ep, None, min_n=8)
    # numeric founding epoch is "2" (8 pins) -- lexical order
    # would found at "10" and fold both groups (10 pins).
    assert all(ep[t] == "2" for t in c) and len(c) == 8


def _fake_hinge_side():
    from types import SimpleNamespace as NS
    r = R.Stage1Runner([], enable_stage2=True)
    r.controller.step = lambda obs_list: "t"
    r.focal_px = 110.0
    r._image = np.zeros((128, 128, 3), np.uint8)
    canon, epochs, meas, rec = {}, {}, {}, {}
    # founding pins: LEFT side only (right side occluded at founding)
    for i in range(10):
        tid = f"L{i}"
        X = np.array([-0.8 + 0.6 * i / 9.0, -0.5 + 0.1 * i, 3.4])
        canon[tid] = X
        epochs[tid] = 1
        meas[tid] = (NS(anchor=(64.0 + 30.0 * X[0],
                                64.0 + 30.0 * X[1])), 3.4, None)
        rec[tid] = (1.0, np.array([0.1, 0.0]))
    # later pins: RIGHT side, articulated (progressive shear)
    for i in range(10):
        tid = f"R{i}"
        X = np.array([0.2 + 0.6 * i / 9.0, -0.5 + 0.1 * i, 3.4])
        canon[tid] = X
        epochs[tid] = 20
        uv = (64.0 + 30.0 * X[0],
              64.0 + 30.0 * X[1] + 34.0 * (i / 9.0))
        meas[tid] = (NS(anchor=uv), 3.4, None)
        rec[tid] = (1.0, np.array([0.1, 0.0]))
    r._parts["part"] = {"canon": canon, "persist": Persist(1),
                        "canon_epoch": epochs, "_founded_at": 1,
                        "baseline": 1.0}
    pm = NS(centroid=(64.0, 64.0), extent=2.0)
    return r, meas, rec, pm


def test_one_sided_founding_cohort_expands_for_coverage():
    r, meas, rec, pm = _fake_hinge_side()
    r._stage2_test_part("part", list(meas), meas, rec, pm)
    rig = [e for e in r.stage2_log if e.get("kind") == "rigidity"]
    verdicts = [e for e in rig if "verdict" in e]
    assert verdicts and verdicts[-1]["verdict"] == "non_rigid"
    assert any(e.get("why") == "cohort_coverage_expand" for e in rig)
    assert verdicts[-1]["n"] > 10  # cohort extended beyond founding


def test_full_coverage_cohort_not_extended():
    # founding cohort already spans the part -> no expansion log.
    from types import SimpleNamespace as NS
    r = R.Stage1Runner([], enable_stage2=True)
    r.controller.step = lambda obs_list: "t"
    r.focal_px = 110.0
    r._image = np.zeros((128, 128, 3), np.uint8)
    canon, epochs, meas, rec = {}, {}, {}, {}
    for i in range(20):
        tid = f"t{i}"
        # founding pins span BOTH extremes (full x and full y);
        # late pins are interior -- coverage already complete.
        if i < 10:
            X = np.array([-0.8 + 1.6 * i / 9.0,
                          -0.6 if i % 2 == 0 else 0.6, 3.4])
        else:
            X = np.array([-0.4 + 0.8 * ((i - 10) % 10) / 9.0,
                          -0.3 + 0.06 * (i - 10), 3.4])
        canon[tid] = X
        epochs[tid] = 1 if i < 10 else 20
        meas[tid] = (NS(anchor=(64.0 + 30.0 * X[0],
                                64.0 + 30.0 * X[1])), 3.4, None)
        rec[tid] = (1.0, np.array([0.1, 0.0]))
    r._parts["part"] = {"canon": canon, "persist": Persist(1),
                        "canon_epoch": epochs, "_founded_at": 1,
                        "baseline": 1.0}
    pm = NS(centroid=(64.0, 64.0), extent=2.0)
    r._stage2_test_part("part", list(meas), meas, rec, pm)
    rig = [e for e in r.stage2_log if e.get("kind") == "rigidity"]
    assert not any(e.get("why") == "cohort_coverage_expand" for e in rig)
