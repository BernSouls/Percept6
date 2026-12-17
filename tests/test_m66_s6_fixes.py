"""M66 / Stage 6 Phase 1 audit fixes -- targeted tests for A2/A3/A5/B1/B2/B5/B7/B8/C1-C9.

WHAT IS PINNED HERE

  * C4/B-side wiring  -- `_relational_agreement` reads GRAPH B's weights at B's ids on
    the v side (disjoint A/B integer ids prove the old A-bound lookup cannot produce
    the answer), both numerators use the min(w_a, w_b) pair rule, and `align_channel`
    actually passes `edge_weight_fn_b` / `pair_weight_fn` to the aligner.
  * C8/B1 outlier     -- one 3.0 weight in B no longer shrinks A's normal 1.0 nodes:
    the grid factor is min(wA, wB) on a fixed 1.0 reference, never max(A, B).
  * C5/B2 cost        -- the derived unmatched cost reads the WEIGHTED corrected cells
    under S6 (the scale of the matrix it gates) and the shipped raw-grid formula with
    S6 off.
  * C1/B8 counters    -- `swap_evals` counts only swap-phase COMPUTATIONS (cache hits
    excluded), `swap_rel_calls` counts the questions, `pair_evals` keeps the shipped
    cumulative semantics; the share cap binds both.
  * C2/abort          -- a cap hit inside `_swap_delta` aborts atomically: the mapping
    stays a valid injective map and repeated runs are identical.
  * C9/identity       -- with every S6 switch OFF the synthetic probe pair reproduces
    the baseline grid / mapping / scores exactly (golden values captured from the
    558f329 baseline code).
  * C6/A5 raw cohort  -- raw-evidence cohort fuses un-shrunk utilities and MOVES scores
    (an ordering the shrunk fusion gets wrong is corrected).
  * B5 fail-closed    -- env override, explicit nulls and lower-stage profile content
    are all refused under an S6 arm unless MATCH_S6_PROBE_ALLOW_BASE_NULLS=1.
  * B7 motif cache    -- LRU bound (no full clear), bounded degree (no O(deg^2) walk
    on a dense node), broad-class motif keys stable across quantized variants.
  * A8/B3 metadata    -- `mass_a`/`mass_b` ARE the weighted divisors, and the preclip
    uses the same weighted arithmetic as the clipped score.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

import parameters as P                                                       # noqa: E402
import matching.alignment as A                                              # noqa: E402
import matching.channel_graphs as CG                                         # noqa: E402
from matching.alignment import global_consistency_alignment                  # noqa: E402


# ----------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------
def _profile_dict(weights, similarity=None, channel="SURFACE"):
    return {
        "schema": "m66-feature-evidence-v1", "learned_on": "fit32",
        "fit_object_ids": ["apple/3"],
        "fit_manifest": {"query_objects": ["apple/3"], "cand_objects": ["apple/3"],
                         "res16_used_for_fit": False, "conf16_used_for_fit": False,
                         "dev_impostor_overlap": [], "loo": False},
        "similarity": similarity or {"broad": {}, "patterns": {}},
        "weights": weights,
    }


def _write_profile(tmp_path, data):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(data))
    return str(path)


class _S6Profile:
    """Context manager: MATCH_S6_FEATURE_EVIDENCE on with a temp profile."""
    def __init__(self, tmp_path, data):
        self.path = _write_profile(tmp_path, data)
        self._old = None

    def __enter__(self):
        self._old = (P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE)
        P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE = True, self.path
        return self

    def __exit__(self, *exc):
        P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE = self._old
        return False


def _capture_gca(monkeypatch):
    """Spy on the aligner call inside align_channel; returns the kwargs recorder."""
    captured = {}

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            mapping={}, budget_exhausted=False, swap_evals=0, node_coverage=0.0,
            rounds_used=0, abstained_nodes=(), kept_distinct_nodes=(),
            edge_coverage=lambda: 0.0)

    monkeypatch.setattr(A, "global_consistency_alignment", spy)
    return captured


def _world(n: int = 60, seed: int = 2):
    """The planted-order pair from the swap-share tests (disjoint A/B id bands)."""
    rng = random.Random(seed)
    nodes_a = list(range(n))
    nodes_b = list(range(1000, 1000 + n))
    ordb = list(range(n))
    rng.shuffle(ordb)
    edges_a = tuple((i, i + 1, "CLS") for i in range(n - 1))
    edges_b = tuple((1000 + ordb[i], 1000 + ordb[i + 1], "CLS") for i in range(n - 1))
    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        sim[i][ordb[i]] = 0.85 + 0.1 * rng.random()
        for _ in range(4):
            j = rng.randrange(n)
            if sim[i][j] == 0.0 and j != ordb[i]:
                sim[i][j] = 0.10 + 0.35 * rng.random()
    return nodes_a, nodes_b, edges_a, edges_b, sim


@pytest.fixture
def _s6_share(monkeypatch):
    monkeypatch.setattr(P, "MATCH_S5_SWAP_BUDGET_SHARE", 0.0, raising=False)
    monkeypatch.setattr(P, "MATCH_S6_SWAP_COUNTER", True, raising=False)
    monkeypatch.setattr(P, "MATCH_S6_SWAP_BUDGET_SHARE", 0.10, raising=False)
    monkeypatch.setattr(P, "MATCH_S6_FEATURE_EVIDENCE", False, raising=False)


# ----------------------------------------------------------------------------------
# C4 -- B-side relational weights, disjoint ids, min(w_a, w_b) pair rule
# ----------------------------------------------------------------------------------
def _rel_world():
    """A 3-node chain pair with DISJOINT id bands: A in [0..2], B in [100..102]."""
    edges_a = ((0, 1, "CLS"), (0, 2, "CLS"))
    edges_b = ((100, 101, "CLS"), (100, 999, "CLS"))
    inc_a = A.build_incidence(edges_a)
    inc_b = A.build_incidence(edges_b)
    a_dir, a_und = A._edge_indexes(edges_a)
    b_dir, b_und = A._edge_indexes(edges_b)
    mapping = {0: 100, 1: 101, 2: 102}
    rev = {v: u for u, v in mapping.items()}
    return dict(inc_a=inc_a, inc_b=inc_b, a_dir=a_dir, a_und=a_und,
                b_dir=b_dir, b_und=b_und, mapping=mapping, rev=rev)


def test_relational_agreement_reads_b_weights_at_b_ids(monkeypatch):
    """[C4 / A2] The v side denominators/numerators come from the B fn at B ids.

    The A fn is rigged to return 7.0 at B's ids (what the old hard-bound lookup did:
    A's edge_params evaluated at B node ids).  With a real B fn wired, the answer is
    exactly the B-weighted reading; with fn_b=None the shipped single-fn behaviour is
    reproduced bit-identically.
    """
    monkeypatch.setattr(P, "EDGE_MATCH_USE_CONFIDENCE", True, raising=False)
    w = _rel_world()

    def fn_a(x, y, et):
        return 7.0 if int(x) >= 100 else 1.0        # garbage at B ids (id collision)

    def fn_b(x, y, et):
        return 0.2                                  # B's real learned weight

    common = dict(edge_similarity=None, checkable=True)
    new = A._relational_agreement(
        0, 100, w["mapping"], w["inc_a"], w["inc_b"], w["b_dir"], w["b_und"],
        w["a_dir"], w["a_und"], w["rev"],
        edge_weight_fn=fn_a, edge_weight_fn_b=fn_b, **common)
    # u side: relations of 0 = (0,1) preserved, (0,2) image absent.
    #   denom = wA(0,1) + wA(0,2) = 2.0; term = min(wA(0,1), wB(100,101)) = 0.2
    # v side: relation (100,101) preserved -> min(wB, wA(image)) / wB = 1.0;
    #   (100,999) has no preimage and checkable=True contributes nothing.
    assert new == pytest.approx(min(0.2 / 2.0, 1.0))

    legacy = A._relational_agreement(
        0, 100, w["mapping"], w["inc_a"], w["inc_b"], w["b_dir"], w["b_und"],
        w["a_dir"], w["a_und"], w["rev"],
        edge_weight_fn=fn_a, edge_weight_fn_b=None, **common)
    # shipped single-fn behaviour: u side 1/2; v side denom fn_a(100,101)=7,
    # numerator fn_a(0,1)=1 -> 1/7.
    assert legacy == pytest.approx(min(0.5, 1.0 / 7.0))
    assert new != legacy


def test_align_channel_wires_b_fn_and_pair_weight(monkeypatch, tmp_path):
    """[C4/C8/B1] align_channel passes edge_weight_fn_b + pair_weight_fn, and the grid
    carries min(wA, wB) on the fixed 1.0 reference (no max(A,B) outlier shrink)."""
    from core.types import TypedSignature
    sig = TypedSignature("CANONICAL", class_="Texture", quantized=(1.,))
    sig_outlier = TypedSignature("CANONICAL", class_="Blob", quantized=(2.,))
    # A: two Texture nodes (w=1).  B: one Texture (w=1) + one Blob (w=3 outlier).
    data = _profile_dict({"w_node": {"SURFACE": {"Texture": 1.0, "Blob": 3.0}}})
    captured = _capture_gca(monkeypatch)
    a = SimpleNamespace(nodes=[0, 1], edges=[(0, 1, "CLS")], edge_params={})
    b = SimpleNamespace(nodes=[100, 101], edges=[(100, 101, "CLS")], edge_params={})
    sa = {0: ("Texture", sig), 1: ("Texture", sig)}
    sb = {100: ("Texture", sig), 101: ("Blob", sig_outlier)}
    before_edge_match = getattr(P, "EDGE_MATCH_USE_CONFIDENCE", None)
    with _S6Profile(tmp_path, data):
        CG.align_channel(a, b, sa, sb, "SURFACE", node_chance={"Texture": 0.2, "Blob": 0.3})
    assert captured["edge_weight_fn_b"] is not None
    assert captured["pair_weight_fn"] is not None
    # align_channel suspends EDGE_MATCH_USE_CONFIDENCE for the S6 arm and restores it
    assert getattr(P, "EDGE_MATCH_USE_CONFIDENCE", None) == before_edge_match
    # the B fn really reads graph B: a B-only node id resolves through it
    assert captured["edge_weight_fn_b"](100, 101, "CLS") > 0.0
    # pair factor is min(wA, wB) with NO cross-side max: Texture x Texture = 1.0
    assert captured["pair_weight_fn"](0, 100) == 1.0
    # the handed grid: the Texture->Texture cell keeps its FULL corrected value
    # (the old max(A,B)=3 normalisation would have shrunk it to 1/3)
    import matching.objective as OBJ
    grid = CG._node_grid(a, b, [0, 1], [100, 101], sa, sb, "SURFACE")
    cc = OBJ.corrected_grid(grid, ["Texture", "Texture"], ["Texture", "Blob"],
                            {"Texture": 0.2, "Blob": 0.3})
    sim = captured["sim"]
    assert float(sim[0][0]) == pytest.approx(float(cc[0, 0]) * 1.0)
    assert float(sim[0][0]) != pytest.approx(float(cc[0, 1]) * 0.0 + float(cc[0, 0]) / 3.0)


def test_align_channel_off_passes_no_s6_kwargs(monkeypatch, tmp_path):
    """[C9] S6 off: edge_weight_fn_b and pair_weight_fn are None, EDGE_MATCH untouched."""
    from core.types import TypedSignature
    sig = TypedSignature("CANONICAL", class_="Texture", quantized=(1.,))
    captured = _capture_gca(monkeypatch)
    a = SimpleNamespace(nodes=[0], edges=[], edge_params={})
    b = SimpleNamespace(nodes=[100], edges=[], edge_params={})
    sa, sb = {0: ("Texture", sig)}, {100: ("Texture", sig)}
    before = getattr(P, "EDGE_MATCH_USE_CONFIDENCE", None)
    old = P.MATCH_S6_FEATURE_EVIDENCE
    P.MATCH_S6_FEATURE_EVIDENCE = False
    try:
        CG.align_channel(a, b, sa, sb, "SURFACE", node_chance={"Texture": 0.2})
    finally:
        P.MATCH_S6_FEATURE_EVIDENCE = old
    assert captured["edge_weight_fn_b"] is None
    assert captured["pair_weight_fn"] is None
    assert getattr(P, "EDGE_MATCH_USE_CONFIDENCE", None) == before


# ----------------------------------------------------------------------------------
# C5/B2 -- derived unmatched cost on the weighted scale
# ----------------------------------------------------------------------------------
def test_derived_unmatched_cost_reads_weighted_cells_under_s6(monkeypatch, tmp_path):
    import matching.objective as OBJ
    from core.types import TypedSignature
    sig_a = TypedSignature("CANONICAL", class_="Texture", quantized=(1.,))
    sig_b = TypedSignature("CANONICAL", class_="Texture", quantized=(1.,))
    data = _profile_dict({"w_node": {"SURFACE": {"Texture": 0.5}}})
    captured = _capture_gca(monkeypatch)
    a = SimpleNamespace(nodes=[0], edges=[], edge_params={})
    b = SimpleNamespace(nodes=[100], edges=[], edge_params={})
    sa, sb = {0: ("Texture", sig_a)}, {100: ("Texture", sig_b)}
    grid = CG._node_grid(a, b, [0], [100], sa, sb, "SURFACE")
    assert float(grid[0, 0]) > 0.0                     # identical quantized -> positive cell
    cc = OBJ.corrected_grid(grid, ["Texture"], ["Texture"], {"Texture": 0.2})
    raw_pos = [float(v) for v in grid.flat if float(v) > 0.0]
    wtd_pos = [float(v) * 0.5 for v in cc.flat if float(v) > 0.0]   # min(0.5, 0.5)
    # the implementation's own iso_w / beta arithmetic, replicated exactly
    iso_w = (min(float(getattr(P, "MATCH_ISOLATED_NODE_WEIGHT", 1.0)), 0.5)
             if bool(getattr(P, "MATCH_EXCLUDE_ISOLATED_FROM_CORRESPONDENCE", False))
             else float(getattr(P, "MATCH_ISOLATED_NODE_WEIGHT", 1.0)))
    beta = float(P.MATCH_SYSTEMATICITY_WEIGHT)
    raw_cost = (math.fsum(raw_pos) / len(raw_pos)) * (1.0 - beta) * iso_w
    wtd_cost = (math.fsum(wtd_pos) / len(wtd_pos)) * (1.0 - beta) * iso_w
    monkeypatch.setattr(P, "MATCH_UNMATCHED_COST_DERIVED", True, raising=False)
    with _S6Profile(tmp_path, data):
        CG.align_channel(a, b, sa, sb, "SURFACE", node_chance={"Texture": 0.2})
    assert captured["unmatched_cost"] == pytest.approx(wtd_cost)
    assert captured["unmatched_cost"] != pytest.approx(raw_cost)
    # S6 off keeps the SHIPPED arithmetic bit-identically -- including the frozen
    # Stage 4/5 list comprehension, whose loop variable `v` is the B-side NODE ID
    # (only reachable with MATCH_UNMATCHED_COST_DERIVED on, which is OFF by default;
    # the bit-identity pin forbids touching it here).  Replicated verbatim below.
    old = P.MATCH_S6_FEATURE_EVIDENCE
    P.MATCH_S6_FEATURE_EVIDENCE = False
    try:
        CG.align_channel(a, b, sa, sb, "SURFACE", node_chance={"Texture": 0.2})
    finally:
        P.MATCH_S6_FEATURE_EVIDENCE = old
    na_, nb_ = [0], [100]
    shipped_pos = [float(v) for i, u in enumerate(na_) for j, v in enumerate(nb_)
                   if float(grid[i, j]) > 0.0]
    shipped_cost = ((math.fsum(shipped_pos) / len(shipped_pos))
                    * (1.0 - beta) * iso_w)
    assert captured["unmatched_cost"] == pytest.approx(shipped_cost)


# ----------------------------------------------------------------------------------
# C1/B8 -- swap counter semantics
# ----------------------------------------------------------------------------------
def _run_s6(share, budget=600, rounds=4):
    na, nb, ea, eb, sim = _world()
    old_share = P.MATCH_S6_SWAP_BUDGET_SHARE
    P.MATCH_S6_SWAP_BUDGET_SHARE = float(share)
    try:
        return global_consistency_alignment(
            na, nb, lambda u, v: 0.0, edges_a=ea, edges_b=eb,
            systematicity_weight=0.5, rounds=rounds, max_pair_evals=budget, sim=sim)
    finally:
        P.MATCH_S6_SWAP_BUDGET_SHARE = old_share


def test_swap_evals_counts_computations_not_cache_hits(_s6_share, monkeypatch):
    """[C1/B8] swap_evals <= swap_rel_calls <= pair_evals; cache OFF makes the first
    two equal (every swap-phase question is a computation)."""
    r = _run_s6(0.10)
    cap = int(600 * 0.10)
    assert 0 < r.swap_evals <= cap
    assert r.swap_evals <= r.swap_rel_calls
    assert r.pair_evals >= r.swap_rel_calls
    assert r.swap_rel_calls > 0
    monkeypatch.setattr(A, "_REL_CACHE_ON", False)
    r2 = _run_s6(0.10)
    # cache OFF: every swap-phase question is a computation, except at most the one
    # the share cap REFUSES (counted as a question, never as a computation)
    assert 0 <= r2.swap_rel_calls - r2.swap_evals <= 1
    assert r2.swap_evals <= cap
    # cache ON: hits never burn the share, so never MORE computations than uncached
    assert r.swap_evals <= r2.swap_evals
    assert r.swap_rel_calls >= r.swap_evals


def test_share_cap_binds_and_pair_evals_stay_consistent(_s6_share):
    r = _run_s6(0.10)
    cap = int(600 * 0.10)
    assert r.swap_evals <= cap
    assert r.pair_evals >= r.swap_rel_calls >= r.swap_evals
    assert r.pair_evals > 0


def test_mid_swap_cap_hit_aborts_atomically(_s6_share):
    """[C2] A cap hit inside _swap_delta leaves a valid injective mapping; runs are
    deterministic."""
    # cap = int(600 * share) ~= 5 -> binds inside the first multi-eval swap delta
    r1 = _run_s6(5.0 / 600.0)
    r2 = _run_s6(5.0 / 600.0)
    assert r1.swap_evals <= 5
    assert r1.mapping == r2.mapping                  # atomic abort is deterministic
    assert len(set(r1.mapping.values())) == len(r1.mapping)   # injective
    assert set(r1.mapping) <= set(range(60))
    assert set(r1.mapping.values()) <= set(range(1000, 1060))


# ----------------------------------------------------------------------------------
# C9 -- all-S6-OFF bit identity vs the 558f329 baseline (golden values)
# ----------------------------------------------------------------------------------
_GOLDEN = {
    "grid": [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    "mapping": [[0, 100], [1, 101], [2, 102]],
    "score": 1.0,
    "preclip": 1.0,
    "cs": {"score": 1.0, "preclip": 1.0, "node_credit": 3.0, "edge_credit": 2.0,
           "mass_a": 3, "mass_b": 3, "edge_mass_a": 2, "edge_mass_b": 2},
    "fused": 1.0,
    "sym_dir": "forward",
}


def test_s6_off_is_bit_identical_to_the_baseline_golden():
    """[C9] With every S6 switch OFF the synthetic pair reproduces the baseline
    grid / mapping / scores captured from commit 558f329."""
    import numpy as np
    from core.types import TypedSignature
    sig = TypedSignature("CANONICAL", class_="Texture", quantized=(1.,))
    sig2 = TypedSignature("CANONICAL", class_="Blob", quantized=(2., 3.))
    a = SimpleNamespace(nodes=[0, 1, 2], edges=[(0, 1, "CLS"), (1, 2, "CLS")],
                        edge_params={})
    b = SimpleNamespace(nodes=[100, 101, 102], edges=[(100, 101, "CLS"), (101, 102, "CLS")],
                        edge_params={})
    sa = {0: ("Texture", sig), 1: ("Texture", sig), 2: ("Blob", sig2)}
    sb = {100: ("Texture", sig), 101: ("Texture", sig), 102: ("Blob", sig2)}
    node_chance = {"Texture": 0.2, "Blob": 0.3}
    old = (P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_SWAP_COUNTER,
           P.MATCH_S6_SWAP_BUDGET_SHARE, P.MATCH_S6_COHORT_LIVE,
           P.MATCH_S6_COHORT_RAW_EVIDENCE)
    P.MATCH_S6_FEATURE_EVIDENCE = False
    P.MATCH_S6_SWAP_COUNTER = False
    P.MATCH_S6_SWAP_BUDGET_SHARE = 0.0
    P.MATCH_S6_COHORT_LIVE = False
    P.MATCH_S6_COHORT_RAW_EVIDENCE = False
    try:
        g = CG._node_grid(a, b, [0, 1, 2], [100, 101, 102], sa, sb, "SURFACE")
        assert np.asarray(g).tolist() == _GOLDEN["grid"]
        sc = CG.align_channel(a, b, sa, sb, "SURFACE", node_chance=node_chance)
        assert sorted(sc["mapping"].items()) == [tuple(x) for x in _GOLDEN["mapping"]]
        assert sc["score"] == pytest.approx(_GOLDEN["score"])
        assert sc["preclip"] == pytest.approx(_GOLDEN["preclip"])
        rec = CG.channel_score(a, b, sa, sb, {0: 100, 1: 101, 2: 102},
                               channel="SURFACE", grid=g, node_chance=node_chance,
                               edge_chance={(1, 0, "CLS"): 0.2})
        for k, v in _GOLDEN["cs"].items():
            got = rec[k]
            if isinstance(v, float):
                assert got == pytest.approx(v), k
            else:
                assert got == v, k
        res = {"SURFACE": {"score": sc["score"], "preclip": sc["preclip"],
                           "n_a": 3, "n_b": 3, "present": True}}
        nulls = {"BOUNDARY": 0.3, "COLOUR": 0.27, "SURFACE": 0.21, "STRUCTURE": 0.35}
        fused = CG.fused_pair_score(res, nulls=nulls, raw_nulls=nulls, bind=None)
        assert fused["score"] == pytest.approx(_GOLDEN["fused"])
        sc2 = CG.align_channel_symmetric(a, b, sa, sb, "SURFACE",
                                         node_chance=node_chance)
        assert sc2.get("direction") == _GOLDEN["sym_dir"]
    finally:
        (P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_SWAP_COUNTER,
         P.MATCH_S6_SWAP_BUDGET_SHARE, P.MATCH_S6_COHORT_LIVE,
         P.MATCH_S6_COHORT_RAW_EVIDENCE) = old


# ----------------------------------------------------------------------------------
# C6/A5 -- raw-evidence cohort moves scores (and fixes the ordering)
# ----------------------------------------------------------------------------------
def _cohort_entry(raw, rel):
    return {"utilities": {c: rel * raw.get(c, 0.0) for c in ("SURFACE",)},
            "raw_utilities": {c: raw.get(c, 0.0) for c in ("SURFACE",)},
            "reliabilities": {c: (rel if c == "SURFACE" else 0.0)
                              for c in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")},
            "contradiction_factor": 1.0, "binding_factor": 1.0}


def test_raw_cohort_fusion_moves_scores_and_corrects_ordering():
    """[C6/A5] shrunk fusion (r*e+ with p=3) ranks the impostor first; raw fusion
    reads the un-shrunk e+ and ranks the truth first."""
    from matching import channel_fusion as CF
    priors = {c: 1.0 for c in CF.CHANNELS}
    truth = _cohort_entry({"SURFACE": 0.8}, rel=0.05)     # raw strong, reliability floor
    impostor = _cohort_entry({"SURFACE": 0.2}, rel=1.0)   # raw weak, reliability full
    gallery = [truth, impostor]
    shrunk = CF.cohort_score(gallery, priors, raw_evidence=False)
    raw = CF.cohort_score(gallery, priors, raw_evidence=True)
    s_shrunk = [x["score"] for x in shrunk["scores"]]
    s_raw = [x["score"] for x in raw["scores"]]
    assert s_raw != s_shrunk                            # the fix MOVES scores
    assert s_raw[0] > s_raw[1]                          # raw ranks the truth first
    assert s_shrunk[0] < s_shrunk[1]                    # the artefact the audit found


def test_raw_cohort_requires_raw_utilities_and_skips_no_view_entries():
    from matching import channel_fusion as CF
    priors = {c: 1.0 for c in CF.CHANNELS}
    good = _cohort_entry({"SURFACE": 0.8}, rel=0.5)
    bad = dict(good)
    del bad["raw_utilities"]
    with pytest.raises(ValueError, match="raw_utilities"):
        CF.cohort_weights([good, bad], priors, raw_evidence=True)
    with pytest.raises(ValueError, match="raw_utilities"):
        CF.cohort_score([good, bad], priors, raw_evidence=True)
    # a no-view object (all reliabilities zero) is excluded from the spread
    no_view = {"utilities": {}, "raw_utilities": {}, "reliabilities": {}}
    out = CF.cohort_weights([good, no_view], priors, raw_evidence=True)
    assert "SURFACE" in out["weights"]


def test_cohort_refuse_raw_mode_fails_loudly_without_raw_utilities(monkeypatch):
    """[B6] Under raw-evidence cohort, a fused record WITHOUT raw_utilities raises
    (the silent raw_utilities->utilities fallback is gone) -- never a fabricated copy.
    With the key present, cohort_refuse runs and preserves it."""
    monkeypatch.setattr(P, "MATCH_S6_COHORT_RAW_EVIDENCE", True, raising=False)
    monkeypatch.setattr(P, "MATCH_S6_COHORT_LIVE", True, raising=False)
    monkeypatch.setattr(P, "MATCH_COHORT_CONTRAST", True, raising=False)
    fused_no_raw = {"score": 0.5, "utilities": {"SURFACE": 0.5},
                    "reliabilities": {"SURFACE": 1.0},
                    "contradiction_factor": 1.0, "binding_factor": 1.0}
    with pytest.raises(ValueError, match="raw_utilities"):
        CG.cohort_refuse([{"fused": dict(fused_no_raw)}])
    fused_raw = dict(fused_no_raw, raw_utilities={"SURFACE": 0.5})
    out = CG.cohort_refuse([{"fused": dict(fused_raw)}])
    assert out["applied"] is True
    assert len(out["scores"]) == 1
    assert 0.0 <= out["scores"][0]["score"] <= 1.0


# ----------------------------------------------------------------------------------
# B5 -- fail-closed null enforcement
# ----------------------------------------------------------------------------------
def test_s6_arm_refuses_lower_stage_env_override(monkeypatch, tmp_path):
    monkeypatch.setattr(P, "MATCH_S6_FEATURE_EVIDENCE", True, raising=False)
    lower = tmp_path / "channel_null_profile_s5.json"
    lower.write_text("{}")
    monkeypatch.setenv("MATCH_CHANNEL_NULL_PROFILE", str(lower))
    with pytest.raises(ValueError, match="MATCH_CHANNEL_NULL_PROFILE"):
        CG.channel_null_profile_path()
    # pointing AT the dedicated S6 file is fine without the probe flag
    s6 = tmp_path / "channel_null_profile_s6.json"
    monkeypatch.setenv("MATCH_CHANNEL_NULL_PROFILE", str(s6))
    assert CG.channel_null_profile_path() == s6
    # the explicit probe-only flag borrows the lower-stage file on purpose
    monkeypatch.setenv("MATCH_CHANNEL_NULL_PROFILE", str(lower))
    monkeypatch.setenv("MATCH_S6_PROBE_ALLOW_BASE_NULLS", "1")
    assert CG.channel_null_profile_path() == lower
    # S6 off: the shipped precedence (env override wins) is unchanged
    monkeypatch.setattr(P, "MATCH_S6_FEATURE_EVIDENCE", False, raising=False)
    assert CG.channel_null_profile_path() == lower


def test_s6_arm_refuses_profile_content_from_a_lower_stage(monkeypatch, tmp_path):
    src = ROOT / "matching" / "channel_null_profile_s5.json"
    data = json.loads(src.read_text())
    assert data.get("stage") == "m65-s5"
    impostor = tmp_path / "channel_null_profile_s6.json"
    impostor.write_text(json.dumps(data))
    monkeypatch.setattr(P, "MATCH_S6_FEATURE_EVIDENCE", True, raising=False)
    monkeypatch.delenv("MATCH_S6_PROBE_ALLOW_BASE_NULLS", raising=False)
    with pytest.raises(ValueError, match="m66-s6"):
        CG.load_channel_null_profile(impostor)
    data["stage"] = "m66-s6"
    impostor.write_text(json.dumps(data))
    CG.load_channel_null_profile(impostor)          # accepted
    # the probe flag opts out (calibration probes during bring-up)
    data["stage"] = "m65-s5"
    impostor.write_text(json.dumps(data))
    monkeypatch.setenv("MATCH_S6_PROBE_ALLOW_BASE_NULLS", "1")
    CG.load_channel_null_profile(impostor)


def test_explicit_nulls_mismatch_is_refused_under_s6(monkeypatch):
    fixed = {"BOUNDARY": 0.3, "COLOUR": 0.27, "SURFACE": 0.21, "STRUCTURE": 0.35}
    other = dict(fixed, SURFACE=0.99)
    monkeypatch.setattr(P, "MATCH_S6_FEATURE_EVIDENCE", True, raising=False)
    monkeypatch.setattr(CG, "channel_nulls", lambda profile=None: dict(fixed))
    monkeypatch.setattr(CG, "channel_raw_nulls", lambda profile=None: dict(fixed))
    res = {"SURFACE": {"score": 0.5, "preclip": 0.4, "n_a": 1, "n_b": 1, "present": True}}
    with pytest.raises(ValueError, match="explicit nulls differ"):
        CG.fused_pair_score(res, nulls=other, raw_nulls=dict(fixed), bind=None)
    with pytest.raises(ValueError, match="explicit raw nulls differ"):
        CG.fused_pair_score(res, nulls=dict(fixed), raw_nulls=other, bind=None)
    # matching nulls pass through untouched
    out = CG.fused_pair_score(res, nulls=dict(fixed), raw_nulls=dict(fixed), bind=None)
    assert 0.0 <= out["score"] <= 1.0
    # the probe flag opts out
    monkeypatch.setenv("MATCH_S6_PROBE_ALLOW_BASE_NULLS", "1")
    out = CG.fused_pair_score(res, nulls=other, raw_nulls=other, bind=None)
    assert 0.0 <= out["score"] <= 1.0


# ----------------------------------------------------------------------------------
# B7 -- motif cache: LRU bound, degree guard, broad-class keys
# ----------------------------------------------------------------------------------
class _SpyProfile:
    def __init__(self):
        self.calls = []

    def edge_weight(self, channel, et, ep, motif_keys):
        self.calls.append(tuple(motif_keys))
        return 1.0


def test_edge_context_cache_is_lru_bounded(monkeypatch):
    monkeypatch.setattr(CG, "_S6_EDGE_CONTEXTS", CG.OrderedDict())
    spy = _SpyProfile()
    graphs = []
    for i in range(18):
        g = SimpleNamespace(nodes=[0, 1], edges=[(0, 1, "CLS")], edge_params={})
        graphs.append(g)
        sigs = {0: ("Texture", None), 1: ("Blob", None)}
        CG._s6_edge_weight(spy, "SURFACE", g, 0, 1, "CLS", sigs)
    assert len(CG._S6_EDGE_CONTEXTS) <= CG._S6_EDGE_CONTEXT_MAX   # bounded, no growth
    # eviction is LRU (least recently used first), not a full clear:
    # the FIRST graph is gone, a RECENT one is still cached
    assert graphs[0] is not None
    assert all(ctx["graph"] is not graphs[0] for ctx in CG._S6_EDGE_CONTEXTS.values())
    assert any(ctx["graph"] is graphs[-1] for ctx in CG._S6_EDGE_CONTEXTS.values())


def test_high_degree_node_gets_no_motif_walk(monkeypatch):
    """[B7] the O(deg^2) size-4 enumeration is skipped above the declared cap."""
    monkeypatch.setattr(CG, "_S6_EDGE_CONTEXTS", CG.OrderedDict())
    spy = _SpyProfile()
    n_leaves = CG._S6_MOTIF_MAX_NEIGHBORS + 5
    edges = [(0, i, "CLS") for i in range(1, n_leaves + 1)]
    g = SimpleNamespace(nodes=list(range(n_leaves + 1)), edges=edges, edge_params={})
    sigs = {i: ("Texture", None) for i in range(n_leaves + 1)}
    CG._s6_edge_weight(spy, "SURFACE", g, 0, 1, "CLS", sigs)
    assert spy.calls[-1] == ()                       # no motif keys at all
    # a small graph DOES get motifs, keyed by broad class
    spy2 = _SpyProfile()
    g2 = SimpleNamespace(nodes=[0, 1, 2], edges=[(0, 1, "CLS"), (1, 2, "CLS")],
                         edge_params={})
    sigs2 = {0: ("Texture", SimpleNamespace(quantized=(1.,))),
             1: ("Blob", SimpleNamespace(quantized=(9.,))),
             2: ("Blob", SimpleNamespace(quantized=(7.,)))}
    CG._s6_edge_weight(spy2, "SURFACE", g2, 0, 1, "CLS", sigs2)
    assert any(k.startswith("motif2:") for k in spy2.calls[-1])
    assert all("SimpleNamespace" not in k for k in spy2.calls[-1])
    # class-based keys are stable across quantized variants of the same class:
    # a FRESH graph (its own context) with different quantized signatures of the
    # same broad classes must produce the identical motif keys
    spy3 = _SpyProfile()
    g3 = SimpleNamespace(nodes=[0, 1, 2], edges=[(0, 1, "CLS"), (1, 2, "CLS")],
                         edge_params={})
    sigs3 = {0: ("Texture", SimpleNamespace(quantized=(3., 4.))),
             1: ("Blob", SimpleNamespace(quantized=(5., 6.))),
             2: ("Blob", SimpleNamespace(quantized=(7., 8.)))}
    CG._s6_edge_weight(spy3, "SURFACE", g3, 0, 1, "CLS", sigs3)
    assert spy3.calls[-1] == spy2.calls[-1]
    assert spy2.calls[-1] != ()                        # the small graph DID get motifs
    assert all(k.startswith(("motif2:", "motif3:")) for k in spy2.calls[-1])


# ----------------------------------------------------------------------------------
# A8 / B3 -- metadata masses and the weighted preclip decision
# ----------------------------------------------------------------------------------
def test_channel_score_reports_the_weighted_divisors(tmp_path):
    from core.types import TypedSignature
    sig = TypedSignature("CANONICAL", class_="Blob", quantized=(1.,))
    data = _profile_dict({"w_node": {"SURFACE": {"Blob": 3.0}}})
    a = SimpleNamespace(nodes=[0], edges=[], edge_params={})
    b = SimpleNamespace(nodes=[1], edges=[], edge_params={})
    import numpy as np
    with _S6Profile(tmp_path, data):
        rec = CG.channel_score(a, b, {0: ("Blob", sig)}, {1: ("Blob", sig)},
                               {0: 1}, channel="SURFACE", grid=np.array([[1.0]]),
                               node_chance={"Blob": 0.2}, edge_chance={})
    # mass_a/mass_b ARE the divisors the terms used: sum of the node weights (3.0)
    assert rec["mass_a"] == pytest.approx(3.0)
    assert rec["mass_b"] == pytest.approx(3.0)
    assert rec["node_credit"] == pytest.approx(3.0)   # 1.0 * min(3, 3)
    assert rec["score"] == pytest.approx(1.0)


def test_preclip_uses_the_same_weighted_arithmetic(tmp_path):
    """[B3 DECISION] weights gate positive AND negative evidence symmetrically: a
    floor-weighted pair's contribution scales with its weight in BOTH the clipped
    score and the preclip (same weighted masses), never a different scale."""
    from core.types import TypedSignature
    import numpy as np
    high = TypedSignature("CANONICAL", class_="High", quantized=(1.,))
    low = TypedSignature("CANONICAL", class_="Low", quantized=(2.,))
    data = _profile_dict({"w_node": {"SURFACE": {"High": 1.0, "Low": 0.05}}})
    a = SimpleNamespace(nodes=[0, 1], edges=[], edge_params={})
    b = SimpleNamespace(nodes=[2, 3], edges=[], edge_params={})
    sa = {0: ("High", high), 1: ("Low", low)}
    sb = {2: ("High", high), 3: ("Low", low)}
    grid = np.array([[1.0, 0.0], [0.0, 0.5]])
    chance = {"High": 0.2, "Low": 0.2}
    with _S6Profile(tmp_path, data):
        rec = CG.channel_score(a, b, sa, sb, {0: 2, 1: 3}, channel="SURFACE",
                               grid=grid, node_chance=chance, edge_chance={})
    # credit = 1.0*1.0 + 0.375*0.05 = 1.01875 ; mass = 1.05
    expect = (1.0 + 0.375 * 0.05) / (1.0 + 0.05)
    assert rec["score"] == pytest.approx(expect)
    assert rec["preclip"] == pytest.approx(expect)
    unweighted = (1.0 + 0.375) / 2.0
    assert rec["score"] != pytest.approx(unweighted)
    assert rec["mass_a"] == pytest.approx(1.05)
