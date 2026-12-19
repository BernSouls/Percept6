"""Tests for [M70 Item 6] calibration: zero-signal, support floor, LOO-21,
stale-digest refusal, OFF-mode fail-closed."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import parameters as P                                        # noqa: E402

from matching.m70 import calibration as CAL                   # noqa: E402
from matching.m70 import _require_enabled                     # noqa: E402


@pytest.fixture(autouse=True)
def _m70_on():
    #: per-test ON only -- never at import time (collection-time flips
    #: leak into other modules' fail-closed tests).
    old = bool(getattr(P, "MATCH_M70_ENABLED", False))
    P.MATCH_M70_ENABLED = True
    yield
    P.MATCH_M70_ENABLED = old


def _signal_pair_values(n_same=40, n_cross=40, seed=7):
    """Synthetic separable agreements + object ids (fit32-style names)."""
    rng = np.random.default_rng(seed)
    vals, labs, oa, ob = [], [], [], []
    objs = ["apple/%d" % i for i in range(1, 9)]
    for i in range(n_same):
        vals.append(float(rng.uniform(0.75, 1.0)))
        labs.append(True)
        oa.append(objs[i % 8])
        ob.append(objs[i % 8])
    for i in range(n_cross):
        vals.append(float(rng.uniform(0.0, 0.45)))
        labs.append(False)
        oa.append(objs[i % 8])
        ob.append(objs[(i + 3) % 8])
    return vals, labs, oa, ob


# ---------------------------------------------------------------- zero-signal
def test_zero_signal_cross_only_is_exact_neutral():
    """No same pairs -> neutral curve: chance == 0.0 AND max |llr| == 0.0."""
    res16 = json.loads((ROOT / "Topology" / "m58_null_reserved.json")
                       .read_text())["residual"]
    n = 24
    vals = list(np.linspace(0.05, 0.95, n))
    labs = [False] * n
    oa = [res16[i % len(res16)] for i in range(n)]
    ob = [res16[(i + 5) % len(res16)] for i in range(n)]
    ev = CAL.fit_evidence(vals, labs, oa, ob, "BOUNDARY", "node")
    assert ev.chance == 0.0
    assert ev.max_abs == 0.0
    assert all(ev.score(v) == 0.0 for v in (0.0, 0.3, 0.5, 0.9, 1.0))


def test_zero_signal_same_only_is_exact_neutral():
    vals, labs, oa, ob = _signal_pair_values()
    ev = CAL.fit_evidence(vals, [True] * len(vals), oa, ob, "COLOUR", "edge")
    assert ev.chance == 0.0 and ev.max_abs == 0.0


def test_signal_fit_keeps_chance_exactly_zero():
    vals, labs, oa, ob = _signal_pair_values()
    ev = CAL.fit_evidence(vals, labs, oa, ob, "SURFACE", "node")
    assert ev.chance == 0.0                      # frozen, never fitted
    assert ev.max_abs > 0.0                      # but the curve has signal
    assert ev.score(0.95) > ev.score(0.05)       # monotone-ish separation


def test_nonzero_chance_is_rejected_at_construction():
    with pytest.raises(ValueError, match="chance"):
        CAL.Evidence(channel="BOUNDARY", relation="node",
                     edges=CAL.EDGES, llr=(0.0,) * CAL.NBINS,
                     support=(10,) * CAL.NBINS, chance=0.05)


# --------------------------------------------------------------- support floor
def test_support_floor_returns_neutral_below_four_objects():
    # bin 0 (values near 0.05): cross pairs from only 3 distinct objects
    vals, labs, oa, ob = [], [], [], []
    tri = ["apple/1", "apple/2", "apple/3"]
    for i in range(6):
        vals.append(0.01 + 0.007 * i)
        labs.append(False)
        oa.append(tri[i % 3])
        ob.append(tri[(i + 1) % 3])
    # bin 9 (values near 0.95): same pairs from 8 distinct objects
    oct_ = ["car/%d" % i for i in range(1, 9)]
    for i in range(24):
        vals.append(0.91 + 0.003 * i)
        labs.append(True)
        oa.append(oct_[i % 8])
        ob.append(oct_[i % 8])
    ev = CAL.fit_evidence(vals, labs, oa, ob, "BOUNDARY", "node")
    assert max(ev.support[:1]) < CAL.MIN_SUPPORT
    assert ev.score(0.05) == 0.0                 # floor: neutral
    assert ev.support[CAL.NBINS - 1] >= CAL.MIN_SUPPORT
    assert ev.score(0.95) != 0.0                 # supported bin carries LLR


def test_score_on_direct_evidence_respects_floor():
    ev = CAL.Evidence(channel="COLOUR", relation="edge", edges=CAL.EDGES,
                      llr=tuple(0.5 for _ in range(CAL.NBINS)),
                      support=(3,) * CAL.NBINS, chance=0.0)
    assert ev.score(0.5) == 0.0
    ev2 = CAL.Evidence(channel="COLOUR", relation="edge", edges=CAL.EDGES,
                       llr=tuple(0.5 for _ in range(CAL.NBINS)),
                       support=(4,) * CAL.NBINS, chance=0.0)
    assert ev2.score(0.5) == 0.5


# ------------------------------------------------------------------- LOO-21
def test_loo_objects_are_the_21_shared_impostors():
    assert len(CAL.LOO_OBJECTS) == 21
    assert len(set(CAL.LOO_OBJECTS)) == 21
    manifest = json.loads((ROOT / "Topology" / "m66_s6_fit_manifest.json")
                          .read_text())
    required = set(manifest["loo_required_for"])
    assert required <= set(CAL.LOO_OBJECTS)      # the 16 overlap is inside
    fit = set(manifest["fit_objects"])
    assert set(CAL.LOO_OBJECTS) <= fit           # all 21 are fit32 objects


def test_loo_fit_excludes_held_out_pairs():
    vals, labs, oa, ob = _signal_pair_values()
    # plant the held-out object with extreme values in both classes
    vals = list(vals) + [0.99, 0.01]
    labs = list(labs) + [True, False]
    oa = list(oa) + ["apple/9", "apple/9"]
    ob = list(ob) + ["apple/9", "car/5"]
    held = "apple/9"
    loo = CAL.fit_loo_evidence(vals, labs, oa, ob, "BOUNDARY", "node", held)
    keep = [i for i, (a, b) in enumerate(zip(oa, ob)) if held not in (a, b)]
    manual = CAL.fit_evidence([vals[i] for i in keep], [labs[i] for i in keep],
                              [oa[i] for i in keep], [ob[i] for i in keep],
                              "BOUNDARY", "node")
    assert loo.llr == manual.llr
    assert loo.chance == 0.0
    # full fit (held-in) must differ from the LOO fit -> the held-out pairs
    # really are excluded, not silently ignored
    full = CAL.fit_evidence(vals, labs, oa, ob, "BOUNDARY", "node")
    assert full.llr != loo.llr


def test_loo_over_all_21_produces_curves_for_each():
    vals, labs, oa, ob = _signal_pair_values(n_same=64, n_cross=64, seed=11)
    for held in CAL.LOO_OBJECTS:
        ev = CAL.fit_loo_evidence(vals, labs, oa, ob, "SURFACE", "edge", held)
        assert ev.chance == 0.0
        assert len(ev.llr) == CAL.NBINS


# ------------------------------------------------------- stale provenance
def test_stale_code_digest_refuses_load(tmp_path):
    pkg = tmp_path / "fake_pkg"
    pkg.mkdir()
    (pkg / "m70_mod.py").write_text("X = 1\n")
    vals, labs, oa, ob = _signal_pair_values(n_same=16, n_cross=16)
    ev = CAL.fit_evidence(vals, labs, oa, ob, "BOUNDARY", "node", root=pkg)
    out = tmp_path / "profile.json"
    CAL.save_profile(out, {"BOUNDARY:node": ev}, root=pkg)
    curves, _ = CAL.load_profile(out, root=pkg)      # fresh stamp verifies
    assert "BOUNDARY:node" in curves
    (pkg / "m70_mod.py").write_text("X = 2   # code moved on\n")
    with pytest.raises(ValueError, match="stale M70 payload"):
        CAL.load_profile(out, root=pkg)


# ----------------------------------------------------------- OFF fail-closed
def test_off_mode_is_fail_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(P, "MATCH_M70_ENABLED", False)
    with pytest.raises(RuntimeError, match="disabled"):
        CAL.fit_evidence([0.5], [True], ["a"], ["a"], "BOUNDARY", "node")
    with pytest.raises(RuntimeError, match="disabled"):
        CAL.save_profile(tmp_path / "p.json", {})
    with pytest.raises(RuntimeError, match="disabled"):
        CAL.load_profile(tmp_path / "p.json")
    with pytest.raises(RuntimeError, match="disabled"):
        CAL.fit_loo_evidence([0.5], [True], ["a"], ["a"], "BOUNDARY",
                             "node", "a")
    with pytest.raises(RuntimeError, match="disabled"):
        _require_enabled("m70.calibration.test")
