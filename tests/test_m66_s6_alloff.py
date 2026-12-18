"""[M66 / Step 1, done-criterion (c)] the `alloff` arm reproduces Stage 5.

Scores the EIGHT fastest stored Stage-5 DEV rows (deterministic: smallest
stored `pair_s`, ties broken by (query, cand, bin)) through
`m66_s6_dev._score_dev_row(row, "alloff")` and requires the WHOLE stored `seg`
tree to match to 1e-9 (floats) with every discrete field identical.

Why the whole tree: `m65_s5_dev.json` rows carry no mapping -- the mapping is
pinned through its fingerprints (`n_mapped`, `direction`, `node/edge_coverage`,
`rounds_used`, `budget_exhausted`, `score`, `preclip`), all compared here.
`t_align` is wall-clock seconds and is the one field excluded (never comparable
across machines).

This is also the regression net for the Step-1 routing change: FE is OFF under
`alloff`, so `route_profile` must NOT run (it would FileNotFoundError on the
fitted profile, which this arm legitimately never reads).

Slow by construction (~1 min/row on this box -- full channel alignments).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "m66_s6_dev_alloff_under_test", str(ROOT / "work" / "tools" / "m66_s6_dev.py"))
DEV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(DEV)

STORED = ROOT / "Topology" / "m65_s5_dev.json"
N_ROWS = 8
TOL = 1e-9


def _stored_rows() -> list:
    with open(STORED) as f:
        data = json.load(f)
    assert data["schema"] == "m65-s5-dev-v1"
    assert len(data["rows"]) == 192
    rows = sorted(data["rows"],
                  key=lambda r: (r["pair_s"], r["query"], r["cand"], r["bin"]))
    return rows[:N_ROWS]


def _diff_val(path: str, old, new) -> list:
    if isinstance(old, float):
        if isinstance(new, float) and abs(new - old) <= TOL:
            return []
        return [(path, old, new)]
    if old == new:
        return []
    return [(path, old, new)]


def _diff_seg(old: dict, new: dict) -> list:
    """Every stored key, recursed; only `t_align` (wall-clock) is excluded."""
    bad = []
    for k in old:
        if k == "t_align":
            continue
        ov = old[k]
        if k == "channels":
            for ch, oc in ov.items():
                nc = (new.get("channels") or {}).get(ch) or {}
                for kk, vv in oc.items():
                    bad += _diff_val("channels.%s.%s" % (ch, kk), vv,
                                     nc.get(kk, "<MISSING>"))
            continue
        nv = new.get(k, "<MISSING>")
        if isinstance(ov, dict):
            if not isinstance(nv, dict):
                bad.append((k, ov, nv))
                continue
            for kk, vv in ov.items():
                bad += _diff_val("%s.%s" % (k, kk), vv, nv.get(kk, "<MISSING>"))
            continue
        bad += _diff_val(k, ov, nv)
    return bad


@pytest.fixture(scope="module")
def scored():
    """The eight rows scored under `alloff`, sequentially (memory discipline)."""
    rows = _stored_rows()
    out = []
    for row in rows:
        t0 = time.perf_counter()
        rec = DEV._score_dev_row(dict(row), "alloff")
        out.append((row, rec, round(time.perf_counter() - t0, 1)))
    return out


def test_alloff_never_routes_a_profile(scored):
    """FE is off: no profile routing, no fitted-file dependency, no probe hatch."""
    for row, rec, _ in scored:
        assert rec["arm"] == "alloff"
        assert rec["profile"] == ""
        assert rec.get("null_profile_note") is None
        assert rec["null_profile_path"].endswith("channel_null_profile_s5.json")


def test_alloff_reproduces_the_stored_stage5_segs(scored):
    problems = []
    for row, rec, dt in scored:
        bad = _diff_seg(row["seg"], rec["seg"])
        if bad:
            problems.append(("%s-%s %s (%.1fs)"
                             % (row["query"], row["cand"], row["bin"], dt), bad))
    assert not problems, "stored-vs-alloff seg differences: %s" % problems


def test_alloff_rows_carry_the_step1_swap_diagnostics(scored):
    """The Step-1 exports ride every channel record through `_slim_seg`."""
    for row, rec, _ in scored:
        for ch, nc in (rec["seg"].get("channels") or {}).items():
            if nc.get("score") is None:
                continue                      # present-empty record: no alignment ran
            assert type(nc.get("swap_capped")) is bool, (row, ch, nc)
            assert type(nc.get("swap_cand_total")) is int, (row, ch, nc)
            assert type(nc.get("swap_cand_evaluated")) is int, (row, ch, nc)
