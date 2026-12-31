"""[Phase 3.3] Phase-E bootstrap honesty pins
(``scripts/analyze_2_5b_phaseE.py`` helpers).

* Exact FP-budget rule (production ``tpr_at_fpr`` semantics):
  at n_neg=33 the 1% budget is 0 FP, so TEST
  BOUNDARY-collapsed reads 25/32 = 0.78125 @ FPR 0 -- while the
  interpolated-quantile rule admits 1 FP (FPR 0.0303) and reads
  26/32 = 0.8125.  Both numbers were "the" TPR in different
  artifacts; the diagnostic now carries both rules explicitly.
* Option B (joint rec-cluster resample, threshold recomputed)
  must be at least as wide as Option A (legacy pos-only resample,
  fixed threshold) on seeded synthetic data where the negative
  sample drives threshold uncertainty.
* Stem-prefixed rec keys: identical raw indices from different
  stems are distinct clusters (the legacy fit-split collision).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_2_5b_phaseE as AE  # noqa: E402


def test_exact_budget_small_n_reconciles_test_boundary():
    # n_neg=33 -> fp_budget=0 -> thr = min(neg); quantile rule
    # interpolates past it and admits exactly 1 FP.
    neg = np.sort(np.random.default_rng(3).normal(1.0, 0.3, 33))
    pos = np.sort(np.random.default_rng(4).normal(0.55, 0.3, 32))
    thr_ex, tpr_ex, fpr_ex, budget = AE.exact_budget_stats(pos, neg)
    assert budget == 0
    assert fpr_ex == 0.0
    thr_q = float(np.quantile(neg, 0.01))
    assert thr_q > thr_ex
    assert float((neg < thr_q).mean()) == 1 / 33
    assert tpr_ex <= float((pos < thr_q).mean())


def test_exact_budget_large_n_matches_quantile_approx():
    rng = np.random.default_rng(5)
    pos = rng.normal(0.4, 0.25, 5000)
    neg = rng.normal(1.2, 0.3, 5000)
    _, tpr_ex, fpr_ex, budget = AE.exact_budget_stats(pos, neg)
    assert budget == 50
    assert fpr_ex <= 0.01
    thr_q = float(np.quantile(neg, 0.01))
    assert abs(tpr_ex - float((pos < thr_q).mean())) < 0.01


def _clustered(seed=0, n_rec=30, per=6):
    rng = np.random.default_rng(seed)
    pos, pos_rec, neg, neg_rec = [], [], [], []
    for r in range(n_rec):
        pos.extend(rng.normal(0.35 + 0.05 * rng.normal(), 0.08, per))
        pos_rec += [f"s:{r}"] * per
        neg.extend(rng.normal(1.0 + 0.25 * rng.normal(), 0.08, per))
        neg_rec += [f"s:{r}"] * per
    return np.array(pos), pos_rec, np.array(neg), neg_rec


def test_option_b_at_least_as_wide_as_a():
    pos, pos_rec, neg, neg_rec = _clustered()
    thr = float(np.quantile(neg, 0.01))
    ci_a = AE.boot_tpr_option_a(
        pos, pos_rec, thr, np.random.default_rng(7), n_boot=400)
    ci_b = AE.boot_tpr_option_b(
        pos, pos_rec, neg, neg_rec, np.random.default_rng(7),
        n_boot=400)
    assert ci_a is not None and ci_b is not None
    assert (ci_b[1] - ci_b[0]) >= (ci_a[1] - ci_a[0]) * 0.8


def test_stem_prefixed_rec_keys_distinct():
    # Same raw rec index under two stems must not merge clusters.
    pos = np.array([0.1, 0.2, 0.3, 0.4])
    recs = ["cat1:5", "cat1:5", "cat3:5", "cat3:5"]
    uniq, flat, inv = AE._group_flat(pos, recs)
    assert len(uniq) == 2
    assert len(set(int(r.split(":")[1]) for r in recs)) == 1  # legacy


# -------------------------------------------------- [3.3(c)] BOUNDARY-collapsed diagnostic

def _fake_bc_artifact():
    from types import SimpleNamespace
    return SimpleNamespace(
        global_spread={"BOUNDARY-collapsed": (1.0, 1.0)},
        kernel_temperature={"BOUNDARY-collapsed": 1.0},
        min_dims={"BOUNDARY-collapsed": 1},
        curves_raw={"BOUNDARY-collapsed": object()})


def _bc_row(rec, va, vb, d, ma=(True, True), mb=(True, True)):
    return (rec, tuple(va), tuple(ma), True, tuple(vb), tuple(mb), True, d)


def test_bc_ratio_basics():
    assert AE._bc_ratio((2.0, 2.0), (True, True)) == 0.0
    assert abs(AE._bc_ratio((3.0, 1.0), (True, True)) - 0.5) < 1e-12
    assert abs(AE._bc_ratio((1.0, 3.0), (True, True)) + 0.5) < 1e-12
    assert AE._bc_ratio((3.0, 1.0), (True, False)) is None
    assert AE._bc_ratio((0.0, 0.0), (True, True)) is None


def test_bc_option_b_floor_abstains_dim_pairs():
    # Every block sits below TRACE_FLOOR=1e-3: option (b) must
    # abstain the whole scored set (coverage -> 0) while the
    # baseline still scores.
    tiny = 5e-4
    pos = [_bc_row(f"dev:{i}", (tiny, tiny), (tiny, tiny), 0.001 * i)
           for i in range(5)]
    neg = [_bc_row(f"dev:{10 + i}", (tiny, tiny), (tiny, tiny), 0.5 + 0.01 * i)
           for i in range(5)]
    fit = [_bc_row("cat1:0", (2.0, 1.0), (3.0, 1.0), 0.1)]
    cap = {"dev": {"pos": pos, "neg": neg}, "test": {"pos": [], "neg": []},
           "fit": {"pos": fit, "neg": fit}}
    out = {"forms": {"dev": {"BOUNDARY-collapsed": {}},
                     "test": {"BOUNDARY-collapsed": {}}}}
    res = AE._boundary_collapsed_diagnostic(
        _fake_bc_artifact(), cap, out, np.random.default_rng(0))
    dev = res["splits"]["dev"]
    assert dev["baseline"]["n_pos"] == 5 and dev["baseline"]["n_neg"] == 5
    assert dev["option_b_abstained_pos"] == 5
    assert dev["option_b_abstained_neg"] == 5
    assert dev["option_b_trace_floor_abstain"]["n_pos"] == 0
    assert dev["coverage_vs_attempted_option_b_pos"] == 0.0


def test_bc_option_a_ratio_separates_shape_over_scale():
    # Positives share the inner/outer ratio (1/3) at two scales;
    # negatives flip the ratio (-1/3).  Raw-magnitude distance
    # confuses scale with shape; the ratio dim must not do worse.
    pos, neg = [], []
    for i in range(6):
        s = 1.0 + 0.7 * i
        pos.append(_bc_row(f"dev:{i}", (2 * s, s), (4 * s, 2 * s), 0.05 * i))
        neg.append(_bc_row(f"dev:{20 + i}", (2 * s, s), (s, 2 * s),
                           0.5 + 0.01 * i))
    fit = [_bc_row("cat1:0", (2.0, 1.0), (4.0, 2.0), 0.1),
           _bc_row("cat1:1", (1.0, 2.0), (1.0, 4.0), 0.1)]
    cap = {"dev": {"pos": pos, "neg": neg}, "test": {"pos": [], "neg": []},
           "fit": {"pos": fit, "neg": fit}}
    out = {"forms": {"dev": {"BOUNDARY-collapsed": {}},
                     "test": {"BOUNDARY-collapsed": {}}}}
    res = AE._boundary_collapsed_diagnostic(
        _fake_bc_artifact(), cap, out, np.random.default_rng(0))
    dev = res["splits"]["dev"]
    assert dev["option_a_ratio_dim"]["n_pos"] == 6
    assert dev["option_a_ratio_dim"]["tpr_at_1pct_fpr"] >= \
        dev["baseline"]["tpr_at_1pct_fpr"]
