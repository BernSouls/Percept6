"""M70 v2.3.1 hygiene tests: salvaged helpers, fusion standardization,
vectorized correspondence parity, and binder isolation."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
from matching.m70 import CHANNELS, correspondence as COR
from work.tools import m70_fusion as FU
from matching.m70 import geometry_ops as GO, graph_keys as GK
from matching.m70.contracts import READOUT_TEMPERATURE
from matching.m70.continuity import dim_agreement


# ------------------------------------------------------------ geometry_ops
def test_axial_wrap_and_mean():
    assert GO.axial_wrap(0.0) == pytest.approx(0.0)
    assert GO.axial_wrap(math.pi / 2.0) == pytest.approx(-math.pi / 2.0)
    assert GO.axial_wrap(math.pi) == pytest.approx(0.0, abs=1e-12)
    # 170 deg and 10 deg are 20 deg apart axially -> mean 0 (mod pi)
    a, b = math.radians(170.0), math.radians(10.0)
    got = GO.axial_mean(a, b)
    expected = math.radians(180.0) % math.pi
    assert min(abs(got - expected), abs(abs(got - expected) - math.pi)) < 1e-12


def test_assoc_pair_geometry_symmetric_and_explicit_none():
    kw = dict(sigma_theta=0.5, sigma_p=1.0, tau=2.0)
    a = GO.assoc_pair_geometry(0.2, (0.0, 0.0), 0.3, (4.0, 0.0), **kw)
    b = GO.assoc_pair_geometry(0.3, (4.0, 0.0), 0.2, (0.0, 0.0), **kw)
    assert a is not None and b is not None
    assert a[0] == pytest.approx(b[0])
    assert a[1] == pytest.approx(b[1])
    assert a[2] == pytest.approx(b[2])
    assert GO.assoc_pair_geometry(0.2, (1.0, 1.0), 0.3, (1.0, 1.0), **kw) is None
    assert GO.assoc_pair_geometry(float("nan"), (0.0, 0.0), 0.3,
                                  (1.0, 0.0), **kw) is None


def test_footprint_is_dimension_agnostic_and_none_extent_for_one_point():
    centre, extent = GO.footprint([(0.0, 0.0), (4.0, 0.0), (0.0, 3.0)])
    assert centre == pytest.approx((4.0 / 3.0, 1.0))
    assert extent is not None and extent > 0.0
    c1, e1 = GO.footprint([(1.0, 2.0, 3.0), None])
    assert c1 == pytest.approx((1.0, 2.0, 3.0)) and e1 is None
    assert GO.footprint([None, (float("nan"), 0.0)]) == (None, None)


def test_size_ratio_and_containment_absence_rules():
    assert GO.size_ratio(2.0, 4.0) == pytest.approx(1.0)
    assert GO.size_ratio(0.0, 0.0, 2.0, 8.0) == pytest.approx(2.0)
    assert GO.size_ratio(0.0, 0.0) is None
    assert GO.size_ratio(0.0, 0.0, 2.0, None) is None
    # zero separation: distance is measured (0), bearing is absent (None)
    got = GO.containment_values((1.0, 2.0), (1.0, 2.0), 4.0,
                                parent_extent=2.0, child_extent=1.0)
    assert got["rel_dist"] == pytest.approx(0.0)
    assert got["polar_angle"] is None
    assert got["scale_ratio"] == pytest.approx(-1.0)
    # single-member self comparison: everything absent
    same = GO.containment_values((1.0, 2.0), (1.0, 2.0), 4.0,
                                 parent_single_member=True)
    assert same == {"rel_dist": None, "polar_angle": None, "scale_ratio": None}
    assert GO.containment_values(None, (1.0, 2.0), 4.0)["rel_dist"] is None


# -------------------------------------------------------------- graph_keys
def test_canonical_keys_are_pure_and_order_independent():
    cg = type("CG", (), {})()
    cg._pattern_node_id_by_key = {("B", b"bb"): 2, ("A", b"aa"): 1}
    assert GK.canonical_node_key(cg, 1) == ("A", b"aa")
    assert GK.canonical_node_key(cg, 99) == ("", b"", 99)
    assert not hasattr(cg, "_canonical_key_cache")  # no mutation
    assert GK.canonical_pair_key(cg, 1, 2) == GK.canonical_pair_key(cg, 2, 1)
    assert GK.canonical_pair_key(cg, 2, 1) == (("A", b"aa"), ("B", b"bb"))
    idx = GK.content_key_index(cg)
    assert idx == {1: ("A", b"aa"), 2: ("B", b"bb")}


def test_median_nn_distance_and_effective_radius():
    assert GK.median_nn_distance([(0.0, 0.0)]) is None
    assert GK.median_nn_distance([]) is None
    pts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (10.0, 0.0, 0.0)]
    # nearest distances: 1, 1, 9 -> median 1
    assert GK.median_nn_distance(pts) == pytest.approx(1.0)
    assert GK.effective_degree_radius(None, kappa=1.5,
                                      floor=1e-6) == pytest.approx(1e-6)
    assert GK.effective_degree_radius(2.0, kappa=1.5,
                                      floor=1e-6) == pytest.approx(3.0)
    assert GK.effective_degree_radius(0.0, kappa=1.5,
                                      floor=0.5) == pytest.approx(0.5)


def test_symmetric_knn_filter_union_distance_and_identity():
    cands = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (0, 3, 1.0)]
    assert GK.symmetric_knn_filter(cands, 0) is cands
    pos = {0: (0.0, 0.0), 1: (1.0, 0.0), 2: (2.0, 0.0), 3: (100.0, 0.0)}
    kept = GK.symmetric_knn_filter(cands, 1, node_positions=pos)
    assert any({c[0], c[1]} == {0, 1} for c in kept)
    assert all({c[0], c[1]} != {0, 3} for c in kept)
    # order independence
    out2 = GK.symmetric_knn_filter(list(reversed(cands)), 1, node_positions=pos)
    assert {(min(c[0], c[1]), max(c[0], c[1])) for c in kept} == \
        {(min(c[0], c[1]), max(c[0], c[1])) for c in out2}


# -------------------------------------------------- vectorized parity
@pytest.mark.parametrize("kernel_mode", ["per_dim", "legacy"])
def test_agreement_matrices_match_scalar_kernel_both_modes(kernel_mode):
    rng = np.random.default_rng(7)
    n_a, n_b = 5, 4
    za = {ch: rng.normal(size=(n_a, 3)) for ch in CHANNELS}
    zb = {ch: rng.normal(size=(n_b, 3)) for ch in CHANNELS}
    ch_mats, feat_mat, comb_mat = COR._agreement_matrices(
        za, zb, kernel_mode)
    assert ch_mats.shape == (len(CHANNELS), n_a, n_b)
    for ci, ch in enumerate(CHANNELS):
        for i in range(n_a):
            for j in range(n_b):
                expected = dim_agreement(za[ch][i], zb[ch][j],
                                         READOUT_TEMPERATURE[ch], kernel_mode)
                assert ch_mats[ci, i, j] == pytest.approx(expected, abs=1e-12)
                assert feat_mat[i, j] == pytest.approx(
                    float(np.mean([ch_mats[c, i, j]
                                   for c in range(len(CHANNELS))])), abs=1e-12)
                if kernel_mode == "legacy":
                    q = np.mean([float(np.mean(
                        (za[c][i] - zb[c][j]) ** 2)) / READOUT_TEMPERATURE[c]
                        for c in CHANNELS])
                    exp_comb = math.exp(-q)
                else:
                    exp_comb = COR._geometric_mean([ch_mats[c, i, j]
                                                    for c in range(len(CHANNELS))])
                assert comb_mat[i, j] == pytest.approx(exp_comb, abs=1e-12)
    assert COR._feature_matrix(za, zb, kernel_mode) == pytest.approx(feat_mat)


def test_relational_term_vectorized_matches_scalar_formula():
    rng = np.random.default_rng(8)
    pa = rng.normal(size=(6, 2))
    pb = rng.normal(size=(6, 2))
    pairs = [(i, i) for i in range(6)]
    A = np.array([[0.9, -0.2], [0.2, 0.9]])
    got = COR._relational_term(pairs, pa, pb, A)
    R = A
    vals = []
    for u in range(6):
        for v in range(u + 1, 6):
            va = (pa[v] - pa[u]) @ R.T
            vb = pb[v] - pb[u]
            na, nb = float(np.hypot(*va)), float(np.hypot(*vb))
            ba = math.atan2(float(va[1]), float(va[0]))
            bb = math.atan2(float(vb[1]), float(vb[0]))
            vals.append(COR._bearing_agreement(ba, bb)
                        * COR._ratio_agreement(na, nb, 1.0))
    assert got == pytest.approx(float(np.mean(vals)), abs=1e-12)


# ---------------------------------------------------- fusion standardize
def _fusion_rows():
    rows = []
    for i in range(40):
        lab = i < 20
        fold = 0 if (i % 2 == 0) else 1
        rng = np.random.default_rng(100 + i)
        bag = (0.8 if lab else 0.2) + float(rng.normal(scale=0.05))
        rel = (0.7 if lab else 0.3) + float(rng.normal(scale=0.05))
        node = {}
        edge = {}
        for ch in CHANNELS:
            node[ch] = (0.9 if lab else 0.1) + float(rng.normal(scale=0.05))
            edge[ch] = (0.6 if lab else 0.4) + float(rng.normal(scale=0.05))
        fd = FU.feature_dict(bag=bag, node=node, edge=edge, coverage=0.8,
                             matched_count=20.0, relational=rel)
        rows.append({"features": fd, "label": lab, "fold": fold})
    return rows


def test_fusion_standardize_flag_default_preserves_baseline_and_no_leak():
    rows = _fusion_rows()
    base = FU.fit_fusion_model(rows, l2_grid=(0.1, 1.0))
    assert "standardize" not in base
    std = FU.fit_fusion_model(rows, l2_grid=(0.1, 1.0), standardize=True)
    FU.validate_model(std)
    assert std["standardize"] is True
    assert std["coef_space"] == "standardized"
    names = std["feature_names"]
    X = FU.matrix_from_dicts([r["features"] for r in rows], names)
    assert np.asarray(std["train_mean"]) == pytest.approx(X.mean(axis=0))
    assert np.asarray(std["train_std"]) == pytest.approx(
        np.where(X.std(axis=0) < 1e-9, 1.0, X.std(axis=0)))
    # OOF predictions exactly reproduce fold-local train-only standardization
    y = np.asarray([r["label"] for r in rows], dtype=bool)
    folds = np.asarray([r["fold"] for r in rows], dtype=int)
    recon = np.zeros(len(rows))
    for f in sorted(set(folds)):
        tr, te = folds != f, folds == f
        mu = X[tr].mean(axis=0)
        sd = X[tr].std(axis=0)
        sd = np.where(sd < 1e-9, 1.0, sd)
        m = FU.fit_logistic((X[tr] - mu) / sd, y[tr], l2=std["l2"],
                            standardize=False)
        recon[te] = FU._sigmoid(((X[te] - mu) / sd) @ np.asarray(m["coef"])
                                + float(m["intercept"]))
    assert std["oof_predictions"] == pytest.approx(
        [round(float(v), 6) for v in recon], abs=1e-9)
    # predictions are ranking-equivalent to baseline and model_score applies
    # the stored standardization
    sample = rows[0]["features"]
    assert 0.0 <= FU.model_score(std, sample) <= 1.0
    assert std["oof_auc"] == pytest.approx(base["oof_auc"])


# ------------------------------------------------------ binder isolation
def test_m70_hot_path_never_imports_binder():
    m70 = ROOT / "matching" / "m70"
    for p in sorted(m70.glob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert "binder" not in a.name, (p.name, a.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "binder" not in mod, (p.name, mod)
                assert all("binder" not in a.name for a in node.names), p.name


def test_binder_retirement_doc_lists_live_callers():
    doc = (ROOT / "Topology" / "BINDER_RETIREMENT.md").read_text(
        encoding="utf-8")
    for caller in ("eth80_frontend.py", "memory/cores.py",
                   "memory/builder.py", "matching/canonical_order.py",
                   "tests/test_m61_step4a_clique.py"):
        assert caller in doc
    for name in ("geometry_ops.py", "graph_keys.py", "symmetric_knn_filter",
                 "containment_values", "canonical_node_key"):
        assert name in doc


def test_fusion_feature_filters_and_defaults():
    assert FU.active_feature_names() == list(FU.FEATURE_NAMES)
    assert FU.active_feature_names(exclude_features=["STRUCTURE"]) == [
        n for n in FU.FEATURE_NAMES if not n.startswith("STRUCTURE:")]
    assert FU.active_feature_names(exclude_features=["edges"]) == [
        n for n in FU.FEATURE_NAMES if not n.endswith(":edge")]
    assert FU.active_feature_names(include_features=["nodes", "coverage"]) == [
        n for n in FU.FEATURE_NAMES
        if n.endswith(":node") or n == "coverage"]
    with pytest.raises(ValueError, match="unknown fusion feature filter"):
        FU.active_feature_names(exclude_features=["NOPE"])
    rows = _fusion_rows()
    full = FU.fit_fusion_model(rows, standardize=True)
    drop = FU.fit_fusion_model(rows, standardize=True,
                               exclude_features=["matched_count"])
    assert len(full["feature_names"]) == 12
    assert len(drop["feature_names"]) == 11
    assert "matched_count" not in drop["feature_names"]
    assert not hasattr(__import__("matching.m70.correspondence", fromlist=["x"]),
                       "_filter")  # no module-level leak


def test_vote_conflict_is_none_for_non_per_channel_source_contract():
    # The return contract is exercised on real pairs in M70 tests; here pin
    # the source literal so a future edit cannot silently restore 0.0.
    txt = (ROOT / "matching" / "m70" / "correspondence.py").read_text(
        encoding="utf-8")
    assert '"vote_conflict": _vote_conflict(channel_top, best_key)' in txt
    assert 'if vote_mode == "per_channel" else None' in txt


def test_fitter_stats_cache_key_ignores_fusion_only_toggles():
    sys_path_added = False
    import sys
    tools = str(ROOT / "work" / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
        sys_path_added = True
    import parameters as P
    old = bool(getattr(P, "MATCH_M70_ENABLED", False))
    try:
        P.MATCH_M70_ENABLED = True
        import m70_llr_fit as FIT
        cfg = dict(FIT.ABLATION_DEFAULTS)
        k1 = FIT.stats_ablation_key(cfg)
        cfg2 = dict(cfg, use_bag=False, use_relational=False)
        assert FIT.stats_ablation_key(cfg2) == k1
        cfg3 = dict(cfg, assign_mode="local")
        assert FIT.stats_ablation_key(cfg3) != k1
        assert FIT.parse_workers(["--workers", "1"]) == 1
        assert FIT.parse_workers([]) == FIT.DEFAULT_WORKERS
    finally:
        P.MATCH_M70_ENABLED = old
