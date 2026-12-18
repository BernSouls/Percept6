"""[M66 Step 0] foundation-audit guards: code-digest keying + fail-closed quarantine.

Step 0 of the foundation audit pins three contracts:

  1. `feature_evidence.code_digest()` keys every cached fit fragment and every DEV
     row on the scorer CODE bytes (alignment / channel_graphs / channel_fusion /
     feature_evidence) plus the ACTIVE profile + null content -- absence is part of
     the key (the Step 0 quarantine renamed both to `*.STALE_pre_fix`).  `--resume`
     and the fit aggregate therefore refuse anything computed under different code
     or a different profile: stale is never reusable, never silently merged.
  2. a S6 swap counter with a non-positive share would run the swap pass with NO
     share cap (silently uncapped) -- `global_consistency_alignment` raises
     ValueError instead.  Counter OFF (the default) with share 0 is untouched.
  3. the quarantined pre-fix profile/null loaders fail CLOSED (FileNotFoundError
     on a missing path), never a silent fallback to a lower-stage artifact.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import parameters as P                                                       # noqa: E402
import matching.channel_graphs as CG                                         # noqa: E402
import matching.feature_evidence as FEV                                      # noqa: E402
import matching.alignment as A                                               # noqa: E402


# --------------------------------------------------------------------------- module loading
def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FIT = _load("m66_s6_fit_under_test", "work/tools/m66_s6_fit.py")
DEV = _load("m66_s6_dev_under_test", "work/tools/m66_s6_dev.py")


@pytest.fixture(autouse=True)
def _restore_match_flags():
    """configure_s5 / apply_arm flip MATCH_* on P; put them back afterwards."""
    snap = {k: v for k, v in vars(P).items() if k.startswith("MATCH_")}
    yield
    for k in [k for k in vars(P) if k.startswith("MATCH_") and k not in snap]:
        delattr(P, k)
    for k, v in snap.items():
        setattr(P, k, v)


# --------------------------------------------------------------------------- code_digest
def _fake_base(tmp_path: Path) -> Path:
    """A directory holding the four code files + the two state files."""
    for name in FEV._CODE_DIGEST_FILES:
        (tmp_path / name).write_text("code-%s" % name, encoding="utf-8")
    for name in FEV._CODE_DIGEST_STATE:
        (tmp_path / name).write_text('{"state": "%s"}' % name, encoding="utf-8")
    return tmp_path


def test_code_digest_is_deterministic_and_tracks_code_bytes(tmp_path):
    base = _fake_base(tmp_path)
    d1 = FEV.code_digest(base=base)
    assert FEV.code_digest(base=base) == d1              # pure, deterministic
    (base / "alignment.py").write_text("MUTATED", encoding="utf-8")
    d2 = FEV.code_digest(base=base)
    assert d2 != d1                                      # one byte of code moves the key
    (base / "alignment.py").write_text("code-alignment.py", encoding="utf-8")
    assert FEV.code_digest(base=base) == d1              # and back again


def test_code_digest_tracks_state_content_and_absence(tmp_path):
    base = _fake_base(tmp_path)
    d_full = FEV.code_digest(base=base)
    (base / "channel_null_profile_s6.json").write_text('{"v": 2}', encoding="utf-8")
    d_null = FEV.code_digest(base=base)
    assert d_null != d_full                              # a NEW null invalidates keys
    (base / "feature_evidence_s6.json").unlink()
    d_nofe = FEV.code_digest(base=base)
    assert d_nofe not in (d_full, d_null)                 # absence is part of the key


def test_code_digest_missing_code_file_fails_loud(tmp_path):
    base = _fake_base(tmp_path)
    (base / "channel_fusion.py").unlink()
    with pytest.raises(FileNotFoundError):
        FEV.code_digest(base=base)                       # missing CODE = error, not "<absent>"


def test_code_digest_default_is_cached_and_refreshable():
    d1 = FEV.code_digest()
    assert FEV.code_digest() == d1                       # per-process cache
    assert FEV.code_digest(refresh=True) == d1           # files unchanged -> same key
    assert len(d1) == 64


# --------------------------------------------------------------------------- fit fragments
def _fit_row() -> dict:
    return {"query": "apple/3", "cand": "car/5", "bin": "N", "is_truth": True}


def _fake_pair_stats(calls: dict):
    def pair_stats(row):
        calls["n"] += 1
        return {"tau": {"ch": ["BOUNDARY"], "cls": [0], "pa": [0], "pb": [1],
                        "dev": [0.5]},
                "counts": {"channels": {}}}
    return pair_stats


@pytest.mark.parametrize("stored", ["wrong", "missing"])
def test_fit_task_refuses_to_reuse_a_stale_fragment(tmp_path, monkeypatch, stored):
    """Cache hit ONLY on an exact digest match; anything else recomputes and
    re-stamps the fragment with the current digest (stale = not reusable)."""
    monkeypatch.setattr(FIT, "ROWS_DIR", tmp_path)
    calls = {"n": 0}
    monkeypatch.setattr(FIT, "pair_stats", _fake_pair_stats(calls))
    row = _fit_row()
    js = tmp_path / (FIT._row_key(row) + ".counts.json")

    r = FIT._task(row)                                   # fresh compute + stamp
    assert r["cached"] is False and calls["n"] == 1
    assert json.loads(js.read_text())["code_digest"] == FEV.code_digest()

    r = FIT._task(row)                                   # exact match -> hit
    assert r["cached"] is True and calls["n"] == 1

    doc = json.loads(js.read_text())
    if stored == "wrong":
        doc["code_digest"] = "0" * 64
    else:
        doc.pop("code_digest")
    js.write_text(json.dumps(doc))
    r = FIT._task(row)                                   # stale -> recompute
    assert r["cached"] is False and calls["n"] == 2
    assert json.loads(js.read_text())["code_digest"] == FEV.code_digest()


def _write_fragment(dirpath: Path, row: dict, digest) -> None:
    import numpy as np
    key = FIT._row_key(row)
    np.savez(dirpath / (key + ".npz"),
             ch=np.array(["BOUNDARY"], dtype="U16"),
             cls=np.array([0], dtype=np.int32),
             pa=np.array([0], dtype=np.int32),
             pb=np.array([1], dtype=np.int32),
             dev=np.array([0.5], dtype=np.float32))
    (dirpath / (key + ".counts.json")).write_text(
        json.dumps({"code_digest": digest, "channels": {}}), encoding="utf-8")


def test_fit_load_all_refuses_fragments_keyed_to_another_digest(tmp_path,
                                                                monkeypatch):
    """Backstop: even a direct aggregate over a stale fragment aborts loudly."""
    monkeypatch.setattr(FIT, "ROWS_DIR", tmp_path)
    row = _fit_row()
    _write_fragment(tmp_path, row, "0" * 64)
    with pytest.raises(SystemExit, match="REFUSED"):
        FIT._load_all([row])
    _write_fragment(tmp_path, row, FEV.code_digest())    # current key -> loads
    arrays, pair_meta, counts, class_of, pat_of, missing = FIT._load_all([row])
    assert missing == [] and len(pair_meta) == 1
    assert len(arrays["dev"]) == 1


# --------------------------------------------------------------------------- dev rows
_PLAN_ROW = {"query": "apple/1", "cand": "car/3", "bin": "N",
             "query_view": "066-063", "stored_label": "090-045"}


def _dev_args() -> argparse.Namespace:
    return argparse.Namespace(kind="dev", workers=1, max_pairs=0,
                              resume=True, analyse=False)


def _patch_dev_run(tmp_path: Path, monkeypatch, rows: list) -> Path:
    """Point run() at a throwaway DEV_OUT + a stand-in profile + a 1-row plan.

    The FEATURE_FULL gate must pass (it fires before the digest gate), and the
    plan only exists to feed plan_digest / the todo machinery -- scoring is
    forced off with max_pairs=0.
    """
    out = tmp_path / "m66_s6_dev.json"
    out.write_text(json.dumps({"schema": DEV.SCHEMA_DEV, "rows": rows}),
                   encoding="utf-8")
    fake_feature = tmp_path / "feature_evidence_s6.json"
    fake_feature.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(DEV, "DEV_OUT", out)
    monkeypatch.setattr(DEV, "FEATURE_FULL", fake_feature)
    monkeypatch.setattr(DEV.S5, "dev_plan", lambda: [dict(_PLAN_ROW)])
    return out


@pytest.mark.parametrize("digest", ["wrong", "missing"])
def test_dev_resume_refuses_rows_keyed_to_a_different_digest(tmp_path, monkeypatch,
                                                             digest):
    """--resume loads implicitly: ANY stored row without THIS run's code digest
    (including pre-fix rows with no key at all) aborts the run -- never merged."""
    row = {"arm": "full", "query": "apple/1", "cand": "car/3", "bin": "N",
           "final_score": 0.5}
    if digest == "wrong":
        row["code_digest"] = "0" * 64
    _patch_dev_run(tmp_path, monkeypatch, [row])
    with pytest.raises(SystemExit, match="REFUSED"):
        DEV.run("dev", _dev_args())


def test_dev_run_accepts_matching_digest_and_stamps_rows(tmp_path, monkeypatch):
    """The happy path: rows keyed to the current digest run, and _save stamps
    every row + the file so the NEXT resume can check them."""
    row = {"arm": "full", "query": "apple/1", "cand": "car/3", "bin": "N",
           "final_score": 0.5, "code_digest": FEV.code_digest()}
    out = _patch_dev_run(tmp_path, monkeypatch, [row])
    assert DEV.run("dev", _dev_args()) == 0
    saved = json.loads(out.read_text())
    assert saved["code_digest"] == FEV.code_digest()
    assert saved["rows"] and all(r.get("code_digest") == FEV.code_digest()
                                 for r in saved["rows"])


# --------------------------------------------------------------------------- uncapped swap
def _tiny_world():
    """A 6-node chain pair with a shuffled correspondence (deterministic)."""
    import random
    rng = random.Random(2)
    n = 6
    nodes_a = list(range(n))
    nodes_b = list(range(1000, 1000 + n))
    ordb = list(range(n))
    rng.shuffle(ordb)
    edges_a = tuple((i, i + 1, "CLS") for i in range(n - 1))
    edges_b = tuple((1000 + ordb[i], 1000 + ordb[i + 1], "CLS")
                    for i in range(n - 1))
    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        sim[i][ordb[i]] = 0.9
    return nodes_a, nodes_b, edges_a, edges_b, sim


def _gca():
    na, nb, ea, eb, sim = _tiny_world()
    return A.global_consistency_alignment(
        na, nb, lambda u, v: 0.0, edges_a=ea, edges_b=eb,
        systematicity_weight=0.5, rounds=4, max_pair_evals=600, sim=sim)


@pytest.mark.parametrize("share", [0.0, -0.5])
def test_counter_with_nonpositive_share_raises(monkeypatch, share):
    """Counter ON + share <= 0 would run the swap pass UNCAPPED -> refuse."""
    monkeypatch.setattr(P, "MATCH_S6_SWAP_COUNTER", True, raising=False)
    monkeypatch.setattr(P, "MATCH_S6_SWAP_BUDGET_SHARE", share, raising=False)
    with pytest.raises(ValueError, match="MATCH_S6_SWAP_COUNTER"):
        _gca()


def test_counter_guard_leaves_the_off_path_and_positive_share_alone(monkeypatch):
    monkeypatch.setattr(P, "MATCH_S6_SWAP_COUNTER", False, raising=False)
    monkeypatch.setattr(P, "MATCH_S6_SWAP_BUDGET_SHARE", 0.0, raising=False)
    _gca()                                               # default OFF: no raise
    monkeypatch.setattr(P, "MATCH_S6_SWAP_COUNTER", True, raising=False)
    monkeypatch.setattr(P, "MATCH_S6_SWAP_BUDGET_SHARE", 0.10, raising=False)
    _gca()                                               # counter ON + share > 0


# --------------------------------------------------------------------------- fail-closed loaders
def test_feature_profile_loader_fails_closed_on_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        FEV.load_feature_evidence_profile(path=str(tmp_path / "nope.json"))


def test_null_profile_loader_fails_closed_on_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        CG.load_channel_null_profile(path=str(tmp_path / "nope.json"))


def test_default_feature_profile_fails_closed_while_quarantined(monkeypatch):
    """Step 0 renamed the pre-fix profile: the DEFAULT load must raise while it
    is absent (after Step 3 regenerates it this skips; the missing-file contract
    stays pinned by the explicit-path test above)."""
    monkeypatch.setattr(P, "MATCH_S6_FEATURE_PROFILE", "", raising=False)
    if (ROOT / "matching" / "feature_evidence_s6.json").exists():
        pytest.skip("profile installed (post-Step-3); quarantine state not present")
    with pytest.raises(FileNotFoundError):
        FEV.load_feature_evidence_profile()
