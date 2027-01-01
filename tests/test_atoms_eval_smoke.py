"""[Part 6 / Stage 4] eval smoke suite.

Pins the honest-reporting contract of scripts/eval_learned_atoms.py:
  * held-out section SKIPPED cleanly when --sessions-root omitted;
  * held-out precheck enforces >=20 sessions / >=18 instances /
    >=3 kinds / >=1000 negatives and rejects unlabelled sessions;
  * session-bootstrap CI + ARI helpers behave sanely;
  * % bg context from eval-only IoU masks (missing dir -> None);
  * end-to-end smoke run on tiny clips produces every arm with
    honest UNDERPOWERED/EXPLORATORY criteria labels (never PASS
    on a 1-group dev split).
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

spec = importlib.util.spec_from_file_location(
    "eval_learned_atoms", ROOT / "scripts" / "eval_learned_atoms.py")
EV = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EV)

spec_baf = importlib.util.spec_from_file_location(
    "build_atoms_fit", ROOT / "scripts" / "build_atoms_fit.py")
BAF = importlib.util.module_from_spec(spec_baf)
spec_baf.loader.exec_module(BAF)


def _clip(path, seed):
    import cv2
    rng = np.random.default_rng(seed)
    w, h = 64, 48
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    base = (rng.random((h, w)) * 60 + 90).astype(np.float64)
    blob = np.exp(-((xx - 32) ** 2 + (yy - 24) ** 2) / (2 * 9.0 ** 2)) * 120
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                         10.0, (w, h), isColor=False)
    assert vw.isOpened()
    for t in range(3):
        vw.write(np.clip(base + blob * (0.7 + 0.15 * t) + t * 3.0, 0, 255)
                 .astype(np.uint8))
    vw.release()


def _pairs(path, stem, group):
    recs = []
    for pid, x in enumerate((14.0, 32.0, 50.0)):
        recs.append(dict(
            session_id=stem, instance_group=group, point_id=pid,
            frame_a=0, frame_b=2, x_a=x, y_a=24.0, x_b=x + 1.0, y_b=24.0,
            radius=6.0, is_grid=False, kind="track",
            channels=["BOUNDARY", "COLOUR"], step_fb_err=0.1,
            affine_keyframe_fb_err=0.2, geometric_change=False,
            photometric_change=True, photo_delta=0.05,
            use_for_identity=True, use_for_view_spread=False))
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return recs


def test_heldout_precheck_enforcement():
    few = [{"session_id": "s%d" % i, "instance_group": "g%d" % i}
           for i in range(5)]
    ok, reasons = EV.heldout_precheck(few, 5000)
    assert not ok
    assert any("sessions" in r for r in reasons)
    assert any("instances" in r for r in reasons)
    unlab = [{"session_id": "s%d" % i, "instance_group": None}
             for i in range(25)]
    ok2, reasons2 = EV.heldout_precheck(unlab, 5000)
    assert not ok2 and any("unlabelled" in r for r in reasons2)
    good = [{"session_id": "s%d" % i, "instance_group": "g%d" % (i % 18),
             "kind": "k%d" % (i % 3)} for i in range(20)]
    ok3, reasons3 = EV.heldout_precheck(good, 1000)
    assert ok3, reasons3
    ok4, reasons4 = EV.heldout_precheck(good, 999)
    assert not ok4 and any("negatives" in r for r in reasons4)


def test_bootstrap_and_ari_helpers():
    assert EV.adjusted_rand_index([1, 1, 2, 2], [1, 1, 2, 2]) == 1.0
    ari = EV.adjusted_rand_index([1, 1, 2, 2], [1, 2, 1, 2])
    assert ari is not None and abs(ari) < 0.6
    per = {"s1": 1, "s2": 2, "s3": 3}
    lo, hi, pt = EV.bootstrap_delta_ci(
        per, lambda sample: float(sum(per[s] for s in sample)))
    assert lo <= pt <= hi and hi > lo


def test_bg_context_fraction(tmp_path):
    mdir = tmp_path / "iou_masks"
    mdir.mkdir()
    mask = np.zeros((48, 64), dtype=np.uint8)
    mask[10:20, 10:20] = 1
    np.save(str(mdir / "s_f0.npy"), mask)
    eps = [("s", 0, 15.0, 15.0, 8.0), ("s", 0, 50.0, 40.0, 8.0),
           ("missing", 0, 0.0, 0.0, 8.0)]
    v = EV.bg_context_fraction(eps, str(mdir))
    assert v == pytest.approx(0.5)
    assert EV.bg_context_fraction(eps, str(tmp_path / "nope")) is None
    assert EV.bg_context_fraction(eps, None) is None


def test_smoke_eval_end_to_end(tmp_path):
    videos = {}
    for stem, group, seed in (("clipA", "gA", 1), ("clipB", "gB", 2),
                              ("clipC", "gC", 3)):
        vp = tmp_path / ("%s.mp4" % stem)
        _clip(vp, seed)
        _pairs(tmp_path / ("%s_pairs.jsonl" % stem), stem, group)
        videos[stem] = str(vp)
    fit_out = tmp_path / "atoms_fit_full.json"
    BAF.build(str(tmp_path), videos, smoke=[], seed=0,
              out_path=str(fit_out),
              split_overrides=["clipA=fit", "clipB=fit", "clipC=dev"],
              full=True, report_path=str(tmp_path / "fit_report.json"))
    out = tmp_path / "eval_report.json"
    report = EV.run_evaluation(
        str(tmp_path), videos, str(fit_out), out=str(out),
        bootstrap_B=20)
    assert out.exists()
    assert report["heldout"]["status"] == "SKIPPED"
    for split in ("dev",):
        arms = report["splits"][split]["arms"]
        assert set(arms) == set(EV.ARMS)
        assert arms["A"]["status"] == "SKIPPED"
        for arm in ("B_own", "C_coarse", "D", "BAG"):
            assert "all_tpr" in arms[arm]
    crit = report["criteria"]
    assert crit["C_B_own"] == "EXPLORATORY"
    assert crit["Latency"] == "SKIPPED"
    assert "UNDERPOWERED" in crit["note"] or "underpowered" in crit["note"]
    assert report["kind_ari"]["ari"] is None
