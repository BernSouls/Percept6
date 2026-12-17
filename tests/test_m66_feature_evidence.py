from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from matching.feature_evidence import (  # noqa: E402
    FeatureEvidenceProfile, FeatureWeightScorer, estimate_weight, raw_distance,
    select_tau, similarity,
)


def _profile():
    return FeatureEvidenceProfile.from_dict({
        "schema": "m66-feature-evidence-v1", "learned_on": "fit32",
        "fit_object_ids": ["apple/3", "apple/4"],
        "fit_manifest": {"query_objects": ["apple/3"], "cand_objects": ["apple/4"],
                         "res16_used_for_fit": False, "conf16_used_for_fit": False,
                         "dev_impostor_overlap": [], "loo": False},
        "similarity": {"broad": {"COLOUR": {"Blob": {"tau": 1.5}}},
                       "patterns": {"COLOUR": {"motif:spot": 2.0}}},
        "weights": {"w_node": {"COLOUR": {"Blob": 1.25}},
                    "w_motif": {"COLOUR": {"motif:spot": 2.5}}},
    })


def test_measurement_tolerance_and_weight_are_separate():
    assert raw_distance((0, 0), (3, 4)) == pytest.approx(math.sqrt(12.5))
    assert similarity(2.0, 2.0) == pytest.approx(math.exp(-1))
    scorer = FeatureWeightScorer(_profile())
    out = scorer.score("COLOUR", "Blob", 1.0)
    assert out["deviance"] == 1.0 and out["tau"] == 1.5 and out["weight"] == 1.25
    assert out["weighted_similarity"] == pytest.approx(math.exp(-(1 / 1.5) ** 2) * 1.25)
    assert _profile().tau("COLOUR", "motif:spot") == 2.0  # pattern overrides broad
    assert _profile().weight("w_motif", "COLOUR", "motif:spot") == 2.5
    from core.types import TypedSignature
    sig = TypedSignature("CANONICAL", class_="Blob", quantized=(1.,))
    pdata = dict(_profile().data)
    from matching.feature_evidence import pattern_key
    pdata["weights"] = {"w_node": {"COLOUR": {"Blob": .5,
                                                  pattern_key(sig): 2.5}}}
    prof = FeatureEvidenceProfile.from_dict(pdata)
    assert prof.node_weight("COLOUR", sig) == 2.5
    assert prof.node_weight("COLOUR", TypedSignature("CANONICAL", class_="Blob",
                                                       quantized=(2.,))) == .5


def test_nonidentical_quantized_pattern_uses_pattern_tau_in_node_grid(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    import parameters as P
    import matching.channel_graphs as CG
    from core.types import TypedSignature
    from matching.feature_evidence import pattern_key
    a_sig = TypedSignature("CANONICAL", class_="DENSE_FIELD_CHROMA", quantized=(1., 1.))
    b_sig = TypedSignature("CANONICAL", class_="DENSE_FIELD_CHROMA", quantized=(1., 2.))
    assert a_sig.quantized != b_sig.quantized
    pattern_b = pattern_key(b_sig)
    profile = {"schema": "m66-feature-evidence-v1", "learned_on": "fit32",
        "fit_object_ids": ["apple/3"],
        "fit_manifest": {"query_objects": ["apple/3"], "cand_objects": ["apple/3"],
                         "res16_used_for_fit": False, "conf16_used_for_fit": False,
                         "dev_impostor_overlap": [], "loo": False},
        "similarity": {"broad": {"COLOUR": {"DENSE_FIELD_CHROMA": {"tau": 1.0}}},
                       "patterns": {"COLOUR": {pattern_b: {"tau": 2.0}}},
                       "weights": {}}, "weights": {}}
    path = tmp_path / "profile.json"; path.write_text(json.dumps(profile))
    old = (P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE)
    a = SimpleNamespace(nodes=[0], edges=[]); b = SimpleNamespace(nodes=[1], edges=[])
    sa, sb = {0: ("DENSE_FIELD_CHROMA", a_sig)}, {1: ("DENSE_FIELD_CHROMA", b_sig)}
    try:
        P.MATCH_S6_FEATURE_EVIDENCE = False
        base = CG._node_grid(a, b, [0], [1], sa, sb, "COLOUR")[0, 0]
        P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE = True, str(path)
        tuned = CG._node_grid(a, b, [0], [1], sa, sb, "COLOUR")[0, 0]
    finally:
        P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE = old
    assert 0.0 < base < 1.0
    assert tuned > base


def test_edge_weight_combines_edge_place_motif_and_continuity_families():
    data = dict(_profile().data)
    data["weights"] = {
        "w_edge": {"SURFACE": {"BOUNDARY_SUCCESSOR": 2.0, "ContourRel": 2.0}},
        "w_place": {"SURFACE": {"ContourRel": 2.0}},
        "w_motif": {"SURFACE": {"motif3:a|b|c": 2.0}},
        "w_continuity": {"SURFACE": {"BOUNDARY_SUCCESSOR": 2.0}},
    }
    prof = FeatureEvidenceProfile.from_dict(data)
    from types import SimpleNamespace
    got = prof.edge_weight("SURFACE", "BOUNDARY_SUCCESSOR",
                           SimpleNamespace(class_="ContourRel", quantized=(1, 2)),
                           ["motif3:a|b|c"])
    assert got == pytest.approx(2.0)


def test_tau_narrows_only_when_positive_minus_impostor_strictly_improves():
    good = select_tau([0.1, 0.15, 0.2], [0.3, 0.4, 1.2], base_tau=1.0)
    assert good["accepted"] and good["tau"] < 1.0
    bad = select_tau([1.0, 1.1], [0.05, 0.1], base_tau=1.0)
    assert bad["accepted"] is False and bad["tau"] == 1.0


def test_select_tau_rejects_base_below_one_widening_that_raises_impostors():
    """[C7 / A6] base_tau < 1: a widening into (base, 1.0] that raises the impostor
    mean is rejected even though the old `tau > 1.0` guard let it through."""
    r = select_tau([0.6, 0.6, 0.6], [3.0, 3.0, 3.0], base_tau=0.6)
    assert r["tau"] <= 0.6 + 1e-15
    assert r["accepted"] is False
    # the same widening would have been accepted by the hole: separation improves
    sep_wide = (similarity(0.6, 0.75) - similarity(3.0, 0.75))
    assert sep_wide > r["separation_base"]


def test_tau_is_clamped_and_impostor_similarity_must_not_increase_when_widening():
    r = select_tau([0.1, 0.2], [0.4, 0.5], base_tau=1.0)
    assert 0.5 <= r["tau"] <= 3.0
    if r["tau"] > 1.0:
        assert r["impostor_mean"] <= sum(similarity(x, 1.0) for x in (.4, .5)) / 2 + 1e-12


def test_jeffreys_wilson_weight_is_clamped_and_significance_gated():
    """[M66 audit fix 2] THREE-way gate: significantly positive -> exp(LLR) in the
    clamps; significantly impostor-skewed -> below 1.0 (floored at 0.05); anything
    else (ubiquitous non-discriminative, sparse) -> NEUTRAL 1.0, never the floor."""
    strong = estimate_weight(90, 10, 100, 100)
    assert strong["wilson_lcb_beats_chance"] and .05 <= strong["weight"] <= 3.0
    assert strong["weight"] > 1.0 and strong["regime"] == "positive"
    # non-discriminative: both rates equal -> neutral, NOT floor (the collapse fix)
    weak = estimate_weight(50, 50, 100, 100)
    assert not weak["wilson_lcb_beats_chance"] and not weak["wilson_ucb_below_chance"]
    assert weak["weight"] == 1.0 and weak["regime"] == "neutral"
    # significantly impostor-skewed: below 1.0, graded by LLR, floored at 0.05
    harmful = estimate_weight(10, 90, 100, 100)
    assert harmful["wilson_ucb_below_chance"] and harmful["regime"] == "negative"
    assert .05 <= harmful["weight"] < 1.0
    extreme = estimate_weight(0, 50, 100, 100)
    assert extreme["wilson_ucb_below_chance"] and extreme["weight"] == .05
    # sparse / no evidence either way: absence of evidence -> neutral
    sparse = estimate_weight(1, 0, 5, 5)
    assert not sparse["wilson_lcb_beats_chance"] and sparse["weight"] == 1.0


def test_channel_score_normalizes_weighted_node_credit_by_weighted_mass(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    import numpy as np
    import parameters as P
    from matching.channel_graphs import channel_score
    profile = {
        "schema": "m66-feature-evidence-v1", "learned_on": "fit32",
        "fit_object_ids": ["apple/3"],
        "fit_manifest": {"query_objects": ["apple/3"], "cand_objects": ["apple/3"],
                         "res16_used_for_fit": False, "conf16_used_for_fit": False,
                         "dev_impostor_overlap": [], "loo": False},
        "similarity": {"broad": {}, "patterns": {}},
        "weights": {"w_node": {"SURFACE": {"Blob": 3.0}}},
    }
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    old = (P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE)
    P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE = True, str(path)
    try:
        a = SimpleNamespace(nodes=[0], edges=[])
        b = SimpleNamespace(nodes=[1], edges=[])
        rec = channel_score(a, b, {0: ("Blob", None)}, {1: ("Blob", None)},
                            {0: 1}, channel="SURFACE", grid=np.array([[1.0]]),
                            node_chance={"Blob": 0.2}, edge_chance={})
    finally:
        P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE = old
    assert rec["score"] == pytest.approx(1.0)
    assert rec["preclip"] == pytest.approx(1.0)


def test_weighted_edge_mass_and_credit_remain_bounded(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    import numpy as np
    import parameters as P
    from matching.channel_graphs import channel_score
    profile = {"schema": "m66-feature-evidence-v1", "learned_on": "fit32",
        "fit_object_ids": ["apple/3"],
        "fit_manifest": {"query_objects": ["apple/3"], "cand_objects": ["apple/3"],
                         "res16_used_for_fit": False, "conf16_used_for_fit": False,
                         "dev_impostor_overlap": [], "loo": False},
        "similarity": {"broad": {}, "patterns": {}},
        "weights": {"w_edge": {"SURFACE": {"BOUNDARY_SUCCESSOR": 3.0}}}}
    path = tmp_path / "profile.json"; path.write_text(json.dumps(profile))
    old = (P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE)
    P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE = True, str(path)
    a = SimpleNamespace(nodes=[0, 1], edges=[(0, 1, "BOUNDARY_SUCCESSOR")], edge_params={})
    b = SimpleNamespace(nodes=[2, 3], edges=[(2, 3, "BOUNDARY_SUCCESSOR")], edge_params={})
    sa = {0: ("Blob", None), 1: ("Blob", None)}
    sb = {2: ("Blob", None), 3: ("Blob", None)}
    try:
        rec = channel_score(a, b, sa, sb, {0: 2, 1: 3}, channel="SURFACE",
                            grid=np.ones((2, 2)), node_chance={"Blob": .2},
                            edge_chance={(1, 0, "BOUNDARY_SUCCESSOR"): .2})
    finally:
        P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE = old
    assert 0.0 <= rec["score"] <= 1.0
    assert rec["edge_credit"] <= max(rec["edge_mass_a"], rec["edge_mass_b"]) + 1e-12


def test_profile_refuses_res16_conf16_and_wrong_schema():
    d = _profile().data.copy(); d["learned_on"] = "res16"
    with pytest.raises(ValueError): FeatureEvidenceProfile.from_dict(d)
    d = _profile().data.copy(); d["fit_manifest"] = {"res16_used_for_fit": True,
        "conf16_used_for_fit": False, "query_objects": [], "cand_objects": []}
    with pytest.raises(ValueError): FeatureEvidenceProfile.from_dict(d)
    d = _profile().data.copy(); d["schema"] = "bad"
    with pytest.raises(ValueError): FeatureEvidenceProfile.from_dict(d)
    d = _profile().data.copy(); d["fit_object_ids"] = ["apple/5"]
    with pytest.raises(ValueError): FeatureEvidenceProfile.from_dict(d)  # conf16 object
    d = _profile().data.copy(); d["weights"]["w_node"]["COLOUR"]["Blob"] = 4.0
    with pytest.raises(ValueError): FeatureEvidenceProfile.from_dict(d)
    d = _profile().data.copy(); d["similarity"]["broad"]["COLOUR"]["Blob"]["tau"] = 4.0
    with pytest.raises(ValueError): FeatureEvidenceProfile.from_dict(d)


def test_tau_for_pair_is_commutative_and_strict():
    """[C3 / A4] tau_for_pair(a, b) == tau_for_pair(b, a); the stricter learned tau wins."""
    data = dict(_profile().data)
    data["similarity"] = {"broad": {"SURFACE": {"Blob": {"tau": 1.0}}},
                          "patterns": {"SURFACE": {"pat-loose": {"tau": 2.5},
                                                   "pat-strict": {"tau": 0.5}}}}
    prof = FeatureEvidenceProfile.from_dict(data)
    fwd = prof.tau_for_pair("SURFACE", "pat-loose", "pat-strict", "Blob")
    rev = prof.tau_for_pair("SURFACE", "pat-strict", "pat-loose", "Blob")
    assert fwd == rev == 0.5                      # strict min, in BOTH orders
    one = prof.tau_for_pair("SURFACE", "pat-loose", "pat-missing", "Blob")
    one_rev = prof.tau_for_pair("SURFACE", "pat-missing", "pat-loose", "Blob")
    assert one == one_rev == 2.5                  # single learned endpoint applies
    none = prof.tau_for_pair("SURFACE", "x", "y", "Blob")
    assert none == 1.0                            # broad-class fallback


def test_node_grid_tau_is_symmetric_across_directions(tmp_path):
    """[C3] _node_grid(A, B) and _node_grid(B, A) carry the same tau per cell pair."""
    import json
    from types import SimpleNamespace
    import parameters as P
    import matching.channel_graphs as CG
    from core.types import TypedSignature
    from matching.feature_evidence import pattern_key
    a_sig = TypedSignature("CANONICAL", class_="DENSE_FIELD_CHROMA", quantized=(1., 1.))
    b_sig = TypedSignature("CANONICAL", class_="DENSE_FIELD_CHROMA", quantized=(1., 2.))
    profile = {"schema": "m66-feature-evidence-v1", "learned_on": "fit32",
        "fit_object_ids": ["apple/3"],
        "fit_manifest": {"query_objects": ["apple/3"], "cand_objects": ["apple/3"],
                         "res16_used_for_fit": False, "conf16_used_for_fit": False,
                         "dev_impostor_overlap": [], "loo": False},
        "similarity": {"broad": {"COLOUR": {"DENSE_FIELD_CHROMA": {"tau": 1.0}}},
                       "patterns": {"COLOUR": {pattern_key(a_sig): {"tau": 2.0},
                                               pattern_key(b_sig): {"tau": 0.5}}}},
        "weights": {}}
    path = tmp_path / "profile.json"; path.write_text(json.dumps(profile))
    old = (P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE)
    a = SimpleNamespace(nodes=[0], edges=[]); b = SimpleNamespace(nodes=[1], edges=[])
    sa, sb = {0: ("DENSE_FIELD_CHROMA", a_sig)}, {1: ("DENSE_FIELD_CHROMA", b_sig)}
    try:
        P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE = True, str(path)
        fwd = CG._node_grid(a, b, [0], [1], sa, sb, "COLOUR")[0, 0]
        rev = CG._node_grid(b, a, [1], [0], sb, sa, "COLOUR")[0, 0]
    finally:
        P.MATCH_S6_FEATURE_EVIDENCE, P.MATCH_S6_FEATURE_PROFILE = old
    assert fwd == rev                              # commutative tau -> identical cell
    # strict min(2.0, 0.5) = 0.5 narrows the cell below the tau=1 kernel
    assert 0.0 < fwd < 1.0


def test_edge_weight_does_not_double_count_rel_eq_et():
    """[A7] edge params without their own class make rel == et; w_edge must count once."""
    from types import SimpleNamespace
    data = dict(_profile().data)
    data["weights"] = {"w_edge": {"SURFACE": {"BOUNDARY_SUCCESSOR": 2.0}},
                       "w_place": {}}
    prof = FeatureEvidenceProfile.from_dict(data)
    # no class_ on the params -> rel falls back to et; the old code appended w_edge twice
    got = prof.edge_weight("SURFACE", "BOUNDARY_SUCCESSOR",
                           SimpleNamespace(quantized=()), "")
    assert got == pytest.approx(2.0)
    # a second family at a different value: dedup gives the 2-entry geometric mean
    # (2.0 * 0.5)**0.5 = 1.0; the old double count gave (2*2*0.5)**(1/3) = 2**(1/3)
    data["weights"]["w_place"] = {"SURFACE": {"BOUNDARY_SUCCESSOR": 0.5}}
    prof2 = FeatureEvidenceProfile.from_dict(data)
    mixed = prof2.edge_weight("SURFACE", "BOUNDARY_SUCCESSOR",
                              SimpleNamespace(quantized=()), "")
    assert mixed == pytest.approx(1.0)
    assert mixed != pytest.approx((2.0 * 2.0 * 0.5) ** (1.0 / 3.0))


def test_missing_weight_default_is_neutral_inside_a_fit_family():
    """[M66 audit fix 2 -- supersedes B4's floor default] an unseen key is NEUTRAL
    (1.0): absence of evidence, not evidence of harm.  The old floor default sent
    every unseen motif through edge_weight's geometric mean at 0.05 and dragged
    almost every edge to ~0.06; only learned entries with significant impostor
    skew may sit below 1.0."""
    prof = _profile()
    assert prof.missing_weight_default("w_node", "COLOUR") == 1.0   # family fit
    assert prof.missing_weight_default("w_node", "STRUCTURE") == 1.0  # family not fit
    from core.types import TypedSignature
    novel = TypedSignature("CANONICAL", class_="IllusoryContour", quantized=(7.,))
    assert prof.node_weight("COLOUR", novel) == 1.0
    from types import SimpleNamespace
    data = dict(_profile().data)
    data["weights"] = {"w_edge": {"SURFACE": {"BOUNDARY_SUCCESSOR": 2.0}}}
    p2 = FeatureEvidenceProfile.from_dict(data)
    unseen = p2.edge_weight("SURFACE", "NOVEL_EDGE_TYPE",
                            SimpleNamespace(quantized=()), "")
    assert unseen == 1.0                        # measured family, unseen key -> neutral
    data["weights"] = {}
    p3 = FeatureEvidenceProfile.from_dict(data)
    assert p3.edge_weight("SURFACE", "ANY", SimpleNamespace(quantized=()), "") == 1.0
    # a LEARNED impostor-skewed motif entry (significant negative skew, floored by
    # estimate_weight) may still sit below 1.0 -- that is the only legal low path
    data["weights"] = {"w_motif": {"SURFACE": {"rare:hash": .05}}}
    p4 = FeatureEvidenceProfile.from_dict(data)
    learned_low = p4.edge_weight("SURFACE", "SOME_TYPE",
                                 SimpleNamespace(quantized=()), "rare:hash")
    assert .05 <= learned_low < 1.0


def test_pattern_key_is_canonical_across_numeric_representations():
    """[B10] python floats, ints and numpy scalars hash to the same pattern key."""
    import numpy as np
    from core.types import TypedSignature
    a = TypedSignature("CANONICAL", class_="Blob", quantized=(1.0, 2.0, -0.0))
    b = TypedSignature("CANONICAL", class_="Blob", quantized=(np.float64(1.0), 2, 0.0))
    from matching.feature_evidence import pattern_key
    assert pattern_key(a) == pattern_key(b)
    c = TypedSignature("CANONICAL", class_="Blob", quantized=(1.0, 2.5))
    assert pattern_key(a) != pattern_key(c)


def test_manifest_requires_dev_impostor_overlap_and_loo():
    """[A9 / D9] a profile fit on FIT32 must declare its DEV-impostor overlap + LOO."""
    base = dict(_profile().data)
    m = dict(base["fit_manifest"]); del m["dev_impostor_overlap"]
    d = dict(base); d["fit_manifest"] = m
    with pytest.raises(ValueError, match="dev_impostor_overlap"):
        FeatureEvidenceProfile.from_dict(d)
    m = dict(base["fit_manifest"]); m["dev_impostor_overlap"] = ["apple/4"]; m["loo"] = False
    d = dict(base); d["fit_manifest"] = m
    with pytest.raises(ValueError, match="loo"):
        FeatureEvidenceProfile.from_dict(d)
    m = dict(base["fit_manifest"]); m["dev_impostor_overlap"] = ["apple/5"]
    d = dict(base); d["fit_manifest"] = m
    with pytest.raises(ValueError, match="outside"):
        FeatureEvidenceProfile.from_dict(d)
    from matching.feature_evidence import DEV_IMPOSTOR_OVERLAP, FIT32_OBJECT_IDS
    assert len(DEV_IMPOSTOR_OVERLAP) == 16
    assert DEV_IMPOSTOR_OVERLAP <= FIT32_OBJECT_IDS
    m = dict(base["fit_manifest"]); m["dev_impostor_overlap"] = sorted(DEV_IMPOSTOR_OVERLAP)
    m["loo"] = True
    d = dict(base); d["fit_manifest"] = m; d["fit_object_ids"] = sorted(FIT32_OBJECT_IDS)
    FeatureEvidenceProfile.from_dict(d)          # accepted
