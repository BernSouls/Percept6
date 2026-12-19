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


def _signal_pair_values(n_same=160, n_cross=160, seed=7):
    """Synthetic separable-but-OVERLAPPING agreements + object ids.

    [P0-1/P0-2] the distributions must overlap so quantile bins contain
    BOTH classes with >= MIN_SUPPORT distinct objects -- disjoint clusters
    make every bin single-class, which the floor correctly zeroes (see the
    zero-positive-bin test below).
    """
    rng = np.random.default_rng(seed)
    vals, labs, oa, ob = [], [], [], []
    objs = ["apple/%d" % i for i in range(1, 17)]
    for i in range(n_same):
        vals.append(float(rng.uniform(0.35, 1.0)))
        labs.append(True)
        oa.append(objs[i % 16])
        ob.append(objs[i % 16])
    for i in range(n_cross):
        vals.append(float(rng.uniform(0.0, 0.75)))
        labs.append(False)
        oa.append(objs[i % 16])
        ob.append(objs[(i + 5) % 16])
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
    #: [P0-2] PAVA-monotone KNOTS (score() additionally hard-floors
    #: unsupported outer bins to 0.0 by P0-1, so the grid is not
    #: monotone across a floor boundary -- by design)
    assert all(b >= a - 1e-9 for a, b in zip(ev.llr, ev.llr[1:]))
    #: separation inside the MIXED region (extreme single-class bins are
    #: floored to 0 by P0-1, so they cannot carry the comparison)
    assert ev.score(0.62) > ev.score(0.40)
    #: [P0-1] pair counts are recorded and complete
    assert sum(ev.n_same) + sum(ev.n_cross) == len(vals)
    assert sum(ev.n_same) == sum(1 for x in labs if x)


def test_nonzero_chance_is_rejected_at_construction():
    with pytest.raises(ValueError, match="chance"):
        CAL.Evidence(channel="BOUNDARY", relation="node",
                     edges=CAL.EDGES, llr=(0.0,) * CAL.NBINS,
                     support=(10,) * CAL.NBINS, chance=0.05)


# --------------------------------------------------------------- support floor
def test_pure_tail_bins_keep_smoothed_log_odds():
    """[bugfix] disjoint clusters: every bin is single-class, but a
    populated curve must NOT zero its pure tails -- Jeffreys-smoothed
    log-odds keep the correct polarity (negative where only cross pairs
    live, positive where only same pairs live) and the curve stays
    monotone.  (The old per-bin floor wiped exactly these bins.)"""
    rng = np.random.default_rng(3)
    vals = list(rng.uniform(0.9, 1.0, 200)) + list(rng.uniform(0.0, 0.1, 200))
    labs = [True] * 200 + [False] * 200
    objs = ["o%d" % (i % 16) for i in range(400)]
    ev = CAL.fit_evidence(vals, labs, objs, objs, "BOUNDARY", "node")
    assert ev.chance == 0.0
    assert ev.max_abs > 0.0, "pure-tail bins must keep their log-odds"
    assert ev.score(0.95) > 0.0, "same-only tail: evidence FOR same"
    assert ev.score(0.05) < 0.0, "cross-only tail: evidence FOR cross"
    grid = [ev.score(x) for x in np.linspace(0.0, 1.0, 101)]
    assert all(b >= a - 1e-12 for a, b in zip(grid, grid[1:])), grid


def test_support_is_recorded_per_bin_and_curve_has_signal():
    """[P0-1 audit] overlapping data: per-bin support/n_same/n_cross are
    recorded for transparency; the curve itself carries signal and score()
    is monotone (no per-bin floor)."""
    vals, labs, oa, ob = _signal_pair_values()
    ev = CAL.fit_evidence(vals, labs, oa, ob, "BOUNDARY", "node")
    assert max(ev.support) > 0, ev.support
    assert sum(ev.n_same) == sum(1 for x in labs if x)
    assert sum(ev.n_cross) == sum(1 for x in labs if not x)
    assert ev.max_abs > 0.0
    grid = [ev.score(x) for x in np.linspace(0.0, 1.0, 101)]
    assert any(v != 0.0 for v in grid)
    assert all(b >= a - 1e-12 for a, b in zip(grid, grid[1:]))


def test_support_is_audit_only_and_score_never_floors():
    """[bugfix] score() must NOT zero low-support bins -- the zero-signal
    guarantee is the CURVE-LEVEL guard (no positives / no negatives /
    too few distinct objects -> exact neutral)."""
    ev = CAL.Evidence(channel="COLOUR", relation="edge", edges=CAL.EDGES,
                      llr=tuple(0.5 for _ in range(CAL.NBINS)),
                      support=(0,) * CAL.NBINS, chance=0.0)
    assert ev.score(0.5) == pytest.approx(0.5)   # support is audit-only
    assert ev.score(0.0) == pytest.approx(0.5)
    #: curve-level guard: both classes present but < MIN_SUPPORT distinct
    #: objects overall -> exact neutral curve (0.0 everywhere)
    vals = [0.2, 0.4, 0.6, 0.8, 0.3, 0.7]
    labs = [True, True, True, False, False, False]
    oa = ["a/1", "a/2", "a/3", "a/4", "a/1", "a/2"]
    ob = ["a/1", "a/2", "a/3", "a/4", "a/3", "a/4"]   # 4 distinct < 8
    small = CAL.fit_evidence(vals, labs, oa, ob, "BOUNDARY", "node")
    assert small.max_abs == 0.0
    assert small.chance == 0.0
    assert all(small.score(x) == 0.0 for x in (0.0, 0.5, 1.0))


def test_score_is_non_decreasing_on_dense_grid():
    """MANDATORY: score() itself is non-decreasing across a dense [0, 1]
    grid for a fitted curve (the Phase-B floor bug broke exactly this)."""
    vals, labs, oa, ob = _signal_pair_values()
    for ch, rel in (("BOUNDARY", "node"), ("COLOUR", "edge"),
                    ("SURFACE", "node"), ("STRUCTURE", "edge")):
        ev = CAL.fit_evidence(vals, labs, oa, ob, ch, rel)
        grid = [ev.score(x) for x in np.linspace(0.0, 1.0, 201)]
        assert all(b >= a - 1e-12 for a, b in zip(grid, grid[1:])), \
            (ch, rel, grid)


def test_profile_curves_score_non_decreasing_on_dense_grid():
    """MANDATORY: ALL stored profile curves (incl. GEOM after the
    polarity fix) must score non-decreasing on a dense grid.  Raw JSON
    load (no provenance verify) so the test guards the curve MATH even
    if the code moved on since the last refit."""
    doc = json.loads((ROOT / "Topology" / "m70_llr_profile.json").read_text())
    assert doc["schema"] == "m70-llr-profile-v2"
    assert len(doc["curves"]) == 9, sorted(doc["curves"])
    for key, cd in sorted(doc["curves"].items()):
        ev = CAL.LLRCurve.from_dict(cd)
        assert ev.chance == 0.0
        grid = [ev.score(x) for x in np.linspace(0.0, 1.0, 201)]
        assert all(b >= a - 1e-12 for a, b in zip(grid, grid[1:])), \
            (key, grid)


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
        assert 1 <= len(ev.llr) <= CAL.NBINS     #: [P0-2] quantile bins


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
