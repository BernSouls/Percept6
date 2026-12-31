"""M70 v2.3.1 hygiene tests: salvaged helpers, fusion standardization,
vectorized correspondence parity, and binder isolation."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
from contracts.contracts import CHANNELS
import similarity_scoring.correspondence as COR
import contracts.geometry_ops as GO
import contracts.graph_keys as GK
from similarity_scoring.correspondence_proposals import _geometric_mean
from similarity_scoring.correspondence_refine import _agreement_matrices, _feature_matrix
from similarity_scoring.correspondence_score import _bearing_agreement, _ratio_agreement, _relational_term
from contracts.contracts import READOUT_TEMPERATURE
from channels_placemap.continuity import dim_agreement


# ------------------------------------------------------------ geometry_ops (size_ratio only)
def test_size_ratio_absent_rules():
    #: [Part 2C-GEO] geometry_ops now carries ONLY size_ratio (the sole
    #: production-consumed helper, via dorsal looming); the removed
    #: test-only helpers (axial_*, assoc_pair_geometry, footprint,
    #: containment_values) are gone with their tests.
    assert GO.size_ratio(2.0, 4.0) == pytest.approx(1.0)
    assert GO.size_ratio(0.0, 0.0, 2.0, 8.0) == pytest.approx(2.0)
    assert GO.size_ratio(0.0, 0.0) is None
    assert GO.size_ratio(0.0, 0.0, 2.0, None) is None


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
    ch_mats, feat_mat, comb_mat = _agreement_matrices(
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
                    exp_comb = _geometric_mean([ch_mats[c, i, j]
                                                    for c in range(len(CHANNELS))])
                assert comb_mat[i, j] == pytest.approx(exp_comb, abs=1e-12)
    assert _feature_matrix(za, zb, kernel_mode) == pytest.approx(feat_mat)


def test_relational_term_vectorized_matches_scalar_formula():
    rng = np.random.default_rng(8)
    pa = rng.normal(size=(6, 2))
    pb = rng.normal(size=(6, 2))
    pairs = [(i, i) for i in range(6)]
    A = np.array([[0.9, -0.2], [0.2, 0.9]])
    got = _relational_term(pairs, pa, pb, A)
    R = A
    vals = []
    for u in range(6):
        for v in range(u + 1, 6):
            va = (pa[v] - pa[u]) @ R.T
            vb = pb[v] - pb[u]
            na, nb = float(np.hypot(*va)), float(np.hypot(*vb))
            ba = math.atan2(float(va[1]), float(va[0]))
            bb = math.atan2(float(vb[1]), float(vb[0]))
            vals.append(_bearing_agreement(ba, bb)
                        * _ratio_agreement(na, nb, 1.0))
    assert got == pytest.approx(float(np.mean(vals)), abs=1e-12)


# ---------------------------------------------------- fusion standardize


# ------------------------------------------------------ binder isolation
def test_m70_hot_path_never_imports_binder():
    for _pkg in ("contracts", "fixed_features", "contours_ownership",
                 "consensus", "enclosure", "figure", "motion_ego_rigidity",
                 "channels_placemap", "similarity_scoring", "attention_memory",
                 "geometry_3d", "learned_atoms", "orchestrator",
                 "diagnostics_eval"):
        for p in sorted((ROOT / _pkg).rglob("*.py")):
            tree = ast.parse(p.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        assert "binder" not in a.name, (p.name, a.name)
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert "binder" not in mod, (p.name, mod)
                    assert all("binder" not in a.name for a in node.names), p.name


def test_vote_conflict_is_none_for_non_per_channel_source_contract():
    # The return contract is exercised on real pairs in M70 tests; here pin
    # the source literal so a future edit cannot silently restore 0.0.
    txt = (ROOT / "similarity_scoring" / "correspondence.py").read_text(
        encoding="utf-8")
    assert '"vote_conflict": _vote_conflict(channel_top, best_key)' in txt
    assert 'if vote_mode == "per_channel" else None' in txt
