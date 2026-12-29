"""[Part 2.5b] --full mode: report structure, fail-closed hygiene,
endpoint-cache equivalence, variant-transform plumbing.

Full mode runs the production FIT (identical artifacts to 2.5a apart
from mode="full"), then evaluates TEST, compares the three curve
transforms (sim_cal / dspace / sim_inv) fitted on FIT, and issues
raw-floor GO/STOP verdicts per form.  Diagnostic (a) on the mined
corpus kept sim_cal (dspace score-only TPR collapses to 0; sim_inv
ties sim_cal exactly; tie-broken post-curve recovers raw exactly).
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

from matching.atoms import fit_artifacts as FA  # noqa: E402


def _clip(path, seed):
    rng = np.random.default_rng(seed)
    w, h = 64, 48
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    base = (rng.random((h, w)) * 60 + 90).astype(np.float64)
    blob = np.exp(-((xx - 32) ** 2 + (yy - 24) ** 2) / (2 * 9.0 ** 2)) * 120
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                         10.0, (w, h), isColor=False)
    assert vw.isOpened(), "mp4v writer unavailable in this cv2 build"
    for t in range(3):
        img = base + blob * (0.7 + 0.15 * t) + t * 3.0
        vw.write(np.clip(img, 0, 255).astype(np.uint8))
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


def _three_clips(tmp_path, groups=("gA", "gB", "gC")):
    videos = {}
    for (stem, group, seed) in zip(("clipA", "clipB", "clipC"), groups,
                                   (1, 2, 3)):
        vp = tmp_path / ("%s.mp4" % stem)
        _clip(vp, seed)
        _pairs(tmp_path / ("%s_pairs.jsonl" % stem), stem, group)
        videos[stem] = str(vp)
    return videos


def test_full_mode_report_structure(tmp_path):
    videos = _three_clips(tmp_path)
    out = tmp_path / "atoms_fit_full.json"
    report_path = tmp_path / "report.json"
    artifact = BAF.build(
        str(tmp_path), videos, smoke=[], seed=0, out_path=str(out),
        split_overrides=["clipA=fit", "clipB=dev", "clipC=test"],
        full=True, report_path=str(report_path))
    assert artifact.mode == "full"
    assert out.exists() and report_path.exists()
    report = json.loads(report_path.read_text())
    assert report["mode"] == "full"
    assert report["schema"] == FA.SCHEMA
    assert report["report_floor_tpr"] == FA.REPORT_FLOOR_TPR
    for split in ("dev", "test"):
        assert set(report["variants"][split]) == set(FA.FORMS)
        assert set(report["production"][split]) == {
            "BOUNDARY", "COLOUR", "SURFACE", "LAYOUT"}
    for f in FA.FORMS:
        assert report["verdicts"][f] in ("GO", "STOP")
        for split in ("dev", "test"):
            entry = report["variants"][split][f]
            assert "n_pos_total" in entry and "coverage" in entry
            if "raw_tpr" in entry:
                assert set(entry["variants"]) == {
                    "sim_cal", "dspace", "sim_inv"}
    assert report["tier_agreement"]["ablated"] is False
    # artifact round-trips through the frozen schema
    loaded = FA.AtomsFit.load(str(out))
    assert loaded.mode == "full"
    assert loaded.split_map == artifact.split_map


def test_full_mode_hygiene_fail_closed(tmp_path):
    # same instance_group pinned to two splits must fail closed in
    # full mode exactly as in raw mode (assert_split_hygiene).
    videos = _three_clips(tmp_path, groups=("gX", "gX", "gC"))
    with pytest.raises(AssertionError):
        BAF.build(str(tmp_path), videos, smoke=[], seed=0,
                  out_path=str(tmp_path / "x.json"),
                  split_overrides=["clipA=fit", "clipB=dev",
                                   "clipC=test"],
                  full=True,
                  report_path=str(tmp_path / "r.json"))


def test_endpoint_cache_equivalence(tmp_path):
    vp = tmp_path / "clipA.mp4"
    _clip(vp, 1)
    recs = _pairs(tmp_path / "clipA_pairs.jsonl", "clipA", "gA")
    cache = str(tmp_path / "cache")
    d1 = BAF._extract_session(str(vp), recs, cache_dir=cache)
    d2 = BAF._extract_session(str(vp), recs, cache_dir=cache)
    assert set(d1.endpoints) == set(d2.endpoints)
    for k in d1.endpoints:
        f1, f2 = d1.endpoints[k][0], d2.endpoints[k][0]
        assert set(f1) == set(f2)
        for form in f1:
            assert np.allclose(np.asarray(f1[form].vec),
                               np.asarray(f2[form].vec))


def test_variant_transforms_monotone_and_bounded():
    xs = _x = np.linspace(0.0, 5.0, 26)
    for name, xf in BAF._variant_transforms(0.7).items():
        vals = [xf(float(d)) for d in xs]
        # every transform is strictly decreasing in d_raw
        assert all(b < a for a, b in zip(vals, vals[1:])), name
    assert BAF._variant_transforms(0.7)["dspace"](0.0) == 0.0
    assert BAF._variant_transforms(0.7)["sim_inv"](0.0) == 1.0
    assert abs(BAF._variant_transforms(0.7)["sim_cal"](0.0) - 0.5) < 1e-12
