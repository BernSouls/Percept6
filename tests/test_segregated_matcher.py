"""M64 / STAGE 3.4 -- the segregated-channel matcher wiring, pinned.

The matcher is unchanged unless `MATCH_SEGREGATED_CHANNELS` is ON.  With the flag OFF the
historical `joint_mcs` path runs untouched (pinned by a spy: the channel path is never
entered); with it ON the pair is scored through the four-channel partition, aligned per
channel, and fused against the reserved-reference channel nulls.

Synthetic graphs only: the real signature kernel on identical contexts, no corpus needed.
"""
from __future__ import annotations

import math
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

import parameters as P                                                          # noqa: E402
from core.graph_types import Subgraph                                           # noqa: E402
from core.schema import EdgeParams                                              # noqa: E402
from core.types import EdgeType, TypedSignature                                 # noqa: E402
from matching import channel_graphs as CG                                       # noqa: E402
import matching.joint_mcs as JM                                                 # noqa: E402


@pytest.fixture(autouse=True)
def _flag_off_by_default():
    """Every test starts with the segregated-channel switch OFF and restores it."""
    old = getattr(P, "MATCH_SEGREGATED_CHANNELS", False)
    P.MATCH_SEGREGATED_CHANNELS = False
    try:
        yield
    finally:
        P.MATCH_SEGREGATED_CHANNELS = old


def _sig(cls: str, theta: float = 0.25, q=(0.0, 0.5)):
    return TypedSignature(kind="CANONICAL", class_=cls, relation="CONTEXT",
                          quantized=tuple(q), population=((theta, 1.0 - theta),))


def _world():
    """Two tiny graphs sharing a Boundary and a Blob node each, anchored and alike."""
    sigs_a = {1: ("Boundary", _sig("Boundary", 0.2)), 2: ("Blob", _sig("Blob", 0.6))}
    sigs_b = {10: ("Boundary", _sig("Boundary", 0.2)), 20: ("Blob", _sig("Blob", 0.6))}
    a = Subgraph(nodes=frozenset({1, 2}), edges=frozenset())
    a.anchor_of_node = {1: (1.0, 1.0), 2: (5.0, 5.0)}
    object.__setattr__(a, "sigs", sigs_a)
    b = Subgraph(nodes=frozenset({10, 20}), edges=frozenset())
    b.anchor_of_node = {10: (1.0, 1.0), 20: (5.0, 5.0)}
    object.__setattr__(b, "sigs", sigs_b)
    return a, b, sigs_a, sigs_b


def test_off_flag_never_enters_the_channel_path(monkeypatch):
    called = {"n": 0}

    def spy(*args, **kwargs):
        called["n"] += 1
        raise AssertionError("the segmented channel path ran with the flag OFF")

    monkeypatch.setattr(JM, "_segmented_channel_joint_mcs", spy)
    # the flag is OFF by default (the fixture above): the historical path is taken.
    assert bool(getattr(P, "MATCH_SEGREGATED_CHANNELS", False)) is False
    a, b, sa, sb = _world()
    # an empty-edge graph pair is cheap; the point is only which path is entered
    try:
        res = JM.joint_mcs(a, b, sa, sb)
    finally:
        pass
    assert called["n"] == 0
    assert getattr(res, "channel_record", None) is None
    assert isinstance(res, JM.JointMCS)


def test_on_flag_enters_the_channel_path_and_returns_a_channel_record(monkeypatch):
    from types import SimpleNamespace

    seen = {}

    def fake_score_channel_pair(ga, gb, sigs_a, sigs_b, *, images=None, **kw):
        seen["ga"], seen["gb"] = ga, gb
        seen["images"] = images
        rec = {
            "fused": {"score": 0.75, "utilities": {}, "reliabilities": {}},
            "channels": {
                "BOUNDARY": {"score": 0.8, "mapping": {1: 10}, "n_a": 1, "n_b": 1},
                "COLOUR": {"score": None, "mapping": {}, "n_a": 0, "n_b": 0},
                "SURFACE": {"score": 0.7, "mapping": {2: 20}, "n_a": 1, "n_b": 1},
                "STRUCTURE": {"score": None, "mapping": {}, "n_a": 0, "n_b": 0},
            },
            "bridge": {"kappa": 1.0},
            "presence": {},
        }
        return rec

    monkeypatch.setattr(CG, "score_channel_pair", fake_score_channel_pair)
    P.MATCH_SEGREGATED_CHANNELS = True
    a, b, sa, sb = _world()
    res = JM.joint_mcs(a, b, sa, sb, placement_images=(None, None))
    assert res.score == 0.75
    assert res.score_shipped == 0.75
    assert res.mapping == {1: 10, 2: 20}           # union of the per-channel mappings
    assert res.channel_record is not None
    assert res.channel_record["fused"]["score"] == 0.75
    assert seen["ga"] is a and seen["gb"] is b     # no dense wiring handed over -> graphs as given


def test_on_flag_partitions_the_joined_view_when_dense_wiring_is_handed_over(monkeypatch):
    from types import SimpleNamespace

    seen = {}

    def fake_score_channel_pair(ga, gb, sigs_a, sigs_b, *, images=None, **kw):
        seen["ga"], seen["gb"] = ga, gb
        return {"fused": {"score": 0.5}, "channels": {}, "bridge": None, "presence": {}}

    monkeypatch.setattr(CG, "score_channel_pair", fake_score_channel_pair)
    P.MATCH_SEGREGATED_CHANNELS = True
    a, b, sa, sb = _world()
    ja = SimpleNamespace(nodes=frozenset({1, 2, 99}), marked="joined_a")
    jb = SimpleNamespace(nodes=frozenset({10, 20, 99}), marked="joined_b")
    JM.joint_mcs(a, b, sa, sb, placement_images=(None, None), dense_wiring=(ja, jb))
    assert getattr(seen["ga"], "marked", None) == "joined_a"
    assert getattr(seen["gb"], "marked", None) == "joined_b"


@pytest.mark.skipif(not CG.channel_null_profile_path().is_file(),
                    reason="channel null profile not calibrated yet")
def test_on_flag_real_channel_path_scores_a_synthetic_pair():
    """End to end through the real partition/aligner/fusion on a tiny synthetic pair."""
    P.MATCH_SEGREGATED_CHANNELS = True
    a, b, sa, sb = _world()
    res = JM.joint_mcs(a, b, sa, sb)
    assert res.channel_record is not None
    rec = res.channel_record
    assert set(rec["channels"]) == set(CG.CHANNELS)
    assert 0.0 <= res.score <= 1.0
    assert res.score == pytest.approx(rec["fused"]["score"], abs=1e-12)
    # the mapping is the union of the per-channel mappings (one-to-one, channels disjoint)
    union = {}
    for ch in CG.CHANNELS:
        union.update(rec["channels"][ch].get("mapping") or {})
    assert res.mapping == {int(u): int(v) for u, v in union.items()}
    assert len(set(res.mapping.values())) == len(res.mapping)
    # an empty channel is present-empty: score None, never a fabricated zero
    for ch in CG.CHANNELS:
        c = rec["channels"][ch]
        if int(c.get("n_a", 0)) == 0 or int(c.get("n_b", 0)) == 0:
            assert c.get("score") in (None, 0.0)


def test_score_channel_pair_uses_supplied_nulls_and_reports_channels():
    from matching import objective as OBJ
    sigs_a = {1: ("Boundary", _sig("Boundary", 0.2)), 2: ("Surface", _sig("Surface", 0.4))}
    sigs_b = {10: ("Boundary", _sig("Boundary", 0.2)), 20: ("Surface", _sig("Surface", 0.4))}
    a = Subgraph(nodes=frozenset({1, 2}), edges=frozenset())
    a.anchor_of_node = {1: (1.0, 1.0), 2: (4.0, 4.0)}
    object.__setattr__(a, "sigs", sigs_a)
    b = Subgraph(nodes=frozenset({10, 20}), edges=frozenset())
    b.anchor_of_node = {10: (1.0, 1.0), 20: (4.0, 4.0)}
    object.__setattr__(b, "sigs", sigs_b)
    nulls = {c: 0.1 for c in CG.CHANNELS}
    out = CG.score_channel_pair(a, b, sigs_a, sigs_b, knn=False,
                                nulls=nulls, raw_nulls=nulls, bind=False)
    assert set(out["channels"]) == set(CG.CHANNELS)
    assert out["bridge"] is None
    assert "fused" in out and "score" in out["fused"]
    # channels with no nodes on both sides are absent (present False, reliability 0)
    for ch in ("COLOUR", "STRUCTURE"):
        assert out["presence"][ch]["present"] is False
        assert out["fused"]["reliabilities"][ch] == 0.0
    for ch in ("BOUNDARY", "SURFACE"):
        assert out["presence"][ch]["present"] is True
        assert out["fused"]["reliabilities"][ch] == 1.0
        assert out["channels"][ch]["score"] is not None
        assert 0.0 <= out["channels"][ch]["score"] <= 1.0


def test_cohort_refuse_without_contrast_returns_pair_scores_unchanged():
    cands = [
        {"fused": {"score": 0.6, "utilities": {"BOUNDARY": 0.2}, "reliabilities": {"BOUNDARY": 1.0}}},
        {"fused": {"score": 0.4, "utilities": {"BOUNDARY": 0.1}, "reliabilities": {"BOUNDARY": 1.0}}},
    ]
    old = P.MATCH_COHORT_CONTRAST
    P.MATCH_COHORT_CONTRAST = False
    try:
        out = CG.cohort_refuse(cands, priors={c: 1.0 for c in CG.CHANNELS})
    finally:
        P.MATCH_COHORT_CONTRAST = old
    assert out["applied"] is False
    assert [s["score"] for s in out["scores"]] == [0.6, 0.4]
    assert out["weights"] == {c: 1.0 for c in CG.CHANNELS}


def test_multiview_pair_score_off_scores_only_the_first_view(monkeypatch):
    calls = []

    def fake_score(query_graph, gallery_graph, query_sigs, gallery_sigs, **kw):
        calls.append(gallery_graph)
        return {"fused": {"score": 0.1 * len(calls)}, "channels": {}, "bridge": None,
                "presence": {}}

    monkeypatch.setattr(CG, "score_channel_pair", fake_score)
    old = P.MATCH_MULTIVIEW
    P.MATCH_MULTIVIEW = False
    try:
        out = CG.multiview_pair_score(object(), {}, None,
                                      [(object(), {}, None), (object(), {}, None)])
    finally:
        P.MATCH_MULTIVIEW = old
    assert out["applied"] is False
    assert len(calls) == 1
    assert out["view_index"] == 0
    assert out["score"] == pytest.approx(0.1)


def test_multiview_pair_score_on_takes_the_max_over_the_fused_view_scores(monkeypatch):
    def fake_score(query_graph, gallery_graph, query_sigs, gallery_sigs, **kw):
        val = getattr(gallery_graph, "val", 0.0)
        return {"fused": {"score": val}, "channels": {}, "bridge": None, "presence": {}}

    monkeypatch.setattr(CG, "score_channel_pair", fake_score)
    old = P.MATCH_MULTIVIEW
    P.MATCH_MULTIVIEW = True
    try:
        views = [(type("V", (), {"val": 0.2})(), {}, None),
                 (type("V", (), {"val": 0.7})(), {}, None),
                 (type("V", (), {"val": 0.5})(), {}, None)]
        out = CG.multiview_pair_score(object(), {}, None, views)
    finally:
        P.MATCH_MULTIVIEW = old
    assert out["applied"] is True
    assert out["view_index"] == 1
    assert out["score"] == pytest.approx(0.7)
    assert len(out["views"]) == 3


def test_multiview_pair_score_forwards_dense_field_raw_nulls_and_bind(monkeypatch):
    """[Stage 4.1 fix 1.3] dense_field / raw_nulls / bind reach score_channel_pair."""
    seen = {}

    def fake_score(query_graph, gallery_graph, query_sigs, gallery_sigs, **kw):
        seen.update(kw)
        return {"fused": {"score": 0.3}, "channels": {}, "bridge": None, "presence": {}}

    monkeypatch.setattr(CG, "score_channel_pair", fake_score)
    old = P.MATCH_MULTIVIEW
    P.MATCH_MULTIVIEW = True
    try:
        CG.multiview_pair_score(object(), {}, None, [(object(), {}, None)],
                                dense_field=False, raw_nulls={"COLOUR": 0.2}, bind=False)
    finally:
        P.MATCH_MULTIVIEW = old
    assert seen.get("dense_field") is False
    assert seen.get("raw_nulls") == {"COLOUR": 0.2}
    assert seen.get("bind") is False


def test_multiview_cohort_score_selects_view_per_object_post_fusion_then_cohort(monkeypatch):
    """[Stage 4.1 fix 1.3] OBJECT-level protocol: v*(G_i) = argmax_v S_pair(Q, G_v)
    per object (POST-FUSION, never per channel), then ONE cohort_refuse over the chosen
    best views.  Fake score_channel_pair returns the view's own fused score."""
    calls = []

    def fake_score(query_graph, gallery_graph, query_sigs, gallery_sigs, **kw):
        val = float(getattr(gallery_graph, "val", 0.0))
        calls.append(val)
        fused = {"score": val,
                 "utilities": {"BOUNDARY": val, "COLOUR": 0.1,
                               "SURFACE": 0.1, "STRUCTURE": 0.1},
                 "reliabilities": {c: 1.0 for c in CG.CHANNELS},
                 "contradiction_factor": 1.0, "binding_factor": 1.0}
        return {"fused": fused, "channels": {}, "bridge": None, "presence": {}}

    monkeypatch.setattr(CG, "score_channel_pair", fake_score)
    old_mv, old_cc = P.MATCH_MULTIVIEW, P.MATCH_COHORT_CONTRAST
    P.MATCH_MULTIVIEW = True
    P.MATCH_COHORT_CONTRAST = False
    try:
        def V(x):
            return (type("V", (), {"val": x})(), {}, None)
        objects = [
            [V(0.2), V(0.7), V(0.5)],      # object 0: best view index 1 (0.7)
            [V(0.9), V(0.1)],              # object 1: best view index 0 (0.9)
        ]
        out = CG.multiview_cohort_score(object(), {}, None, objects)
    finally:
        P.MATCH_MULTIVIEW, P.MATCH_COHORT_CONTRAST = old_mv, old_cc
    assert out["applied_multiview"] is True
    assert [o["view_index"] for o in out["objects"]] == [1, 0]
    assert [o["pair_score"] for o in out["objects"]] == [pytest.approx(0.7), pytest.approx(0.9)]
    # every view of every object was scored exactly once (5 calls)
    assert sorted(calls) == [0.1, 0.2, 0.5, 0.7, 0.9]
    # cohort ran ONCE at object level over the two chosen views
    assert out["cohort"]["applied"] is False
    assert len(out["cohort"]["scores"]) == 2
    assert out["objects"][1]["cohort_score"] >= out["objects"][0]["cohort_score"]
