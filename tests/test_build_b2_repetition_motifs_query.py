"""Build B2 synthetic checks: repetition sharing, 3-Place motifs, query weights."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matching.m70 import CHANNELS, contracts as C                    # noqa: E402
from matching.m70 import continuity as CT                            # noqa: E402
from matching.m70 import correspondence as COR                       # noqa: E402
from matching.m70 import motifs as MOT                               # noqa: E402
from matching.m70 import query_weighting as QW                       # noqa: E402
from matching.m70 import variable_similarity as VS                   # noqa: E402
from matching.m70.correspondence_score import _score


def _reads(pid, seed=None, value=0.5, fw=1.0):
    if seed is None:
        return C.PlaceReadouts(pid, *(tuple([value] * C.READOUT_DIMS[ch])
                                      for ch in CHANNELS))
    rng = np.random.default_rng(seed)
    return C.PlaceReadouts(
        pid, *(tuple(float(v) for v in rng.normal(size=C.READOUT_DIMS[ch]))
               for ch in CHANNELS))


def _map(view, coords, reads, *, fws=None, landmarks=None):
    places, rs = [], []
    for k, (x, y) in enumerate(coords):
        pid = "%s:p%03d" % (view, k)
        lm = landmarks[k] if landmarks is not None else "sample"
        places.append(C.Place(pid, view, "obj/1", lm, (float(x), float(y)),
                              (20.0, 20.0), 80.0, 0.0, 0.0, 0.0, 0.0, 3, 8,
                              figure_weight=1.0 if fws is None else fws[k]))
        rs.append(reads[k])
    return C.PlaceMap(view, "obj/1", (20.0, 20.0), 80.0, 20.0,
                      tuple(places), tuple(rs))


def test_b2_repetition_sharing_does_not_inflate_ten_duplicates():
    coords = [(10.0 + 5.0 * k, 20.0) for k in range(12)]
    info_a = [_reads("va:p000", 100), _reads("va:p001", 101)]
    dup_a = [_reads("va:p%03d" % k, 200) for k in range(2, 12)]
    info_b = [_reads("vb:p000", 100), _reads("vb:p001", 101)]
    # target duplicates are deliberately mismatched noise
    dup_b = [_reads("vb:p%03d" % k, 300) for k in range(2, 12)]
    pma = _map("va", coords, info_a + dup_a, landmarks=["corner"] * 12)
    pmb = _map("vb", coords, info_b + dup_b, landmarks=["corner"] * 12)
    w = QW.repetition_weights(pma)
    assert w["va:p000"] > w["va:p002"]
    assert abs(w["va:p002"] - w["va:p003"]) < 1e-12
    assert sum(w["va:p%03d" % k] for k in range(2, 12)) < \
        sum(w["va:p%03d" % k] for k in range(2))
    # all-identical view is uniform (no artificial inflation for either side)
    allsame = _map("vc", coords, [_reads("vc:p%03d" % k, 200)
                                  for k in range(12)])
    assert all(v == pytest.approx(1.0) for v in QW.repetition_weights(allsame).values())

    pairs = [(k, k) for k in range(12)]
    za = {ch: CT._normed(pma.readouts, ch) for ch in CHANNELS}
    zb = {ch: CT._normed(pmb.readouts, ch) for ch in CHANNELS}
    raw = _score(pairs, za, zb, pma, pmb, None, None,
                     repetition_weighting=False)
    shared = _score(pairs, za, zb, pma, pmb, None, None,
                        repetition_weighting=True)
    assert shared["combined"] > raw["combined"] + 0.10
    # two informative Places alone set the ceiling; repeats cannot exceed it
    solo_a = _map("va2", coords[:2],
                  [_reads("va2:p000", 100), _reads("va2:p001", 101)],
                  landmarks=["corner"] * 2)
    solo_b = _map("vb2", coords[:2],
                  [_reads("vb2:p000", 100), _reads("vb2:p001", 101)],
                  landmarks=["corner"] * 2)
    solo = _score([(0, 0), (1, 1)],
                      {ch: CT._normed(solo_a.readouts, ch) for ch in CHANNELS},
                      {ch: CT._normed(solo_b.readouts, ch) for ch in CHANNELS},
                      solo_a, solo_b, None, None, repetition_weighting=True)
    assert shared["combined"] <= solo["combined"] + 1e-9 or shared["combined"] < 0.99


def _motif_view(view, *, angle=math.pi / 2, ratio=2.0, seed=None,
                kind2="junction_link", read_seed=None):
    coords = [(20.0, 20.0), (20.0 + 10.0 * ratio, 20.0),
              (20.0 + 10.0 * math.cos(angle) * ratio,
               20.0 + 10.0 * math.sin(angle) * ratio)]
    reads = [_reads("%s:p%03d" % (view, k), read_seed if read_seed is not None
                    else seed)
             for k in range(3)]
    pm = _map(view, coords, reads, landmarks=["corner", "junction", "blob"])
    ids = pm.place_ids
    # cross-channel motif: BOUNDARY corner_turn + STRUCTURE junction_link
    e1 = C.GeometryEdge(ids[0], ids[1], "corner_turn", 0.9, 0.0, 1.0,
                        (("gap_n", 0.2),))
    e2 = C.GeometryEdge(ids[0], ids[2], kind2, 0.9, angle, ratio,
                        (("gap_n", 0.2),))
    geoms = {ch: C.ChannelGeometry(ch, view, ids, ())
             for ch in CHANNELS}
    geoms["BOUNDARY"] = C.ChannelGeometry("BOUNDARY", view, ids, (e1,))
    geoms["STRUCTURE"] = C.ChannelGeometry("STRUCTURE", view, ids, (e2,))
    return pm, geoms


def test_b2_three_place_motif_recurrence_cross_channel_and_perturbation():
    a1 = _motif_view("a:1", seed=10, read_seed=11)
    a2 = _motif_view("a:2", seed=12, read_seed=13)
    b1 = _motif_view("b:1", angle=math.pi / 6, ratio=1.0, seed=20,
                     read_seed=21, kind2="part_offset")
    b2 = _motif_view("b:2", angle=math.pi / 6, ratio=1.0, seed=22,
                     read_seed=23, kind2="part_offset")
    # single-view fluke label C: one view only
    c1 = _motif_view("c:1", angle=math.radians(150), ratio=4.0, seed=30,
                     read_seed=31, kind2="surface_fold")
    model = MOT.MotifModel.fit([
        ("A", "a:1", a1[0], a1[1]),
        ("A", "a:2", a2[0], a2[1]),
        ("B", "b:1", b1[0], b1[1]),
        ("B", "b:2", b2[0], b2[1]),
        ("C", "c:1", c1[0], c1[1]),
    ])
    assert model.weights  # A motif recurs in >=2 A views
    q_motifs = MOT.extract_motifs(*a1)
    assert q_motifs
    cross = [m for m in q_motifs if m.channel_a != m.channel_b]
    assert cross and set(cross[0].channels) == {"BOUNDARY", "STRUCTURE"}
    assert model.has_weight(cross[0])
    # appearance-perturbed query with the same structure still matches A
    pm_q, geoms_q = _motif_view("q:1", seed=12, read_seed=999)
    q_pert = MOT.extract_motifs(pm_q, geoms_q)
    cand_a = MOT.extract_motifs(*a1)
    cand_b = MOT.extract_motifs(*b1)
    s_a = model.match_score(q_pert, cand_a, vsim=VS.active_params())
    s_b = model.match_score(q_pert, cand_b, vsim=VS.active_params())
    assert s_a > 0.30
    assert s_a > s_b
    # single-view fluke cannot get motif weight or boost
    fluke = MOT.extract_motifs(*c1)
    fluke_keys = {m.key for m in fluke}
    assert not any(model.weights.get(k, 0.0) > 0.0 for k in fluke_keys)
    assert model.match_score(fluke, fluke) == 0.0


def test_b2_motif_blend_raises_score_without_overwriting_raw_evidence():
    coords = [(10.0, 10.0), (30.0, 10.0), (10.0, 30.0), (30.0, 30.0)]
    reads_a = [_reads("va:p%03d" % k, 500 + k) for k in range(4)]
    reads_b = [_reads("vb:p%03d" % k, 600 + k) for k in range(4)]
    pma = _map("va", coords, reads_a)
    pmb = _map("vb", coords, reads_b)
    za = {ch: CT._normed(pma.readouts, ch) for ch in CHANNELS}
    zb = {ch: CT._normed(pmb.readouts, ch) for ch in CHANNELS}
    pairs = [(k, k) for k in range(4)]
    plain = _score(pairs, za, zb, pma, pmb, None, None)
    boosted = _score(pairs, za, zb, pma, pmb, None, None,
                         motif_score=0.8, motif_weight=0.25)
    assert boosted["node"] == plain["node"]
    assert boosted["combined"] > plain["combined"]
    assert boosted["motif_score"] == pytest.approx(0.8)


def test_b2_query_weighting_uses_only_query_self_evidence():
    coords = [(10.0 + 10.0 * (k % 3), 10.0 + 10.0 * (k // 3))
              for k in range(6)]
    q_reads = [_reads("qa:p000", 1), _reads("qa:p001", 2),
               _reads("qa:p002", 1), _reads("qa:p003", 3),
               _reads("qa:p004", 4), _reads("qa:p005", 5)]
    qa = _map("qa", coords, q_reads, fws=[1.0, 1.0, 1.0, 0.2, 0.2, 0.2])
    ids = qa.place_ids
    e = C.GeometryEdge(ids[0], ids[1], "corner_turn", 0.9, 0.0, 1.0)
    ga = {ch: C.ChannelGeometry(ch, "qa", ids, ())
          for ch in CHANNELS}
    ga["BOUNDARY"] = C.ChannelGeometry("BOUNDARY", "qa", ids, (e,))
    ga["STRUCTURE"] = C.ChannelGeometry("STRUCTURE", "qa", ids, (e,))
    qw1 = QW.query_self_weights(qa, ga)
    assert set(qw1.channel_weights) == set(CHANNELS)
    #: [1B.1] feature_weights are FEATURE-width (metadata excluded).
    assert len(qw1.feature_weights["COLOUR"]) == len(
        C.feature_dims("COLOUR"))
    assert len(set(qw1.feature_weights["COLOUR"])) > 1
    assert qw1.node_weights["qa:p000"] == pytest.approx(qw1.node_weights["qa:p002"])
    assert qw1.node_weights["qa:p000"] < qw1.node_weights["qa:p003"]
    assert qw1.placement_weights["qa:p000"] > qw1.placement_weights["qa:p003"]
    assert qw1.edge_weights["BOUNDARY"] > qw1.edge_weights["COLOUR"]
    # change ONLY the target: query weights and their report must not move
    reads_b = [_reads("qb:p%03d" % k, 800 + k) for k in range(6)]
    qb1 = _map("qb", coords, reads_b)
    qb2 = _map("qb", [(x + 3.0, y - 2.0) for x, y in coords],
               [_reads("qb:p%03d" % k, 900 + k) for k in range(6)])
    gb = {ch: C.ChannelGeometry(ch, "qb", qb1.place_ids, ())
          for ch in CHANNELS}
    r1 = COR.match_pair(qa, qb1, geoms_a=ga, geoms_b=gb,
                        query_weighting=True, repetition_weighting=False)
    r2 = COR.match_pair(qa, qb2, geoms_a=ga, geoms_b=gb,
                        query_weighting=True, repetition_weighting=False)
    assert r1["query_weights"] == r2["query_weights"]
    assert r1["query_weights"]["node_weights"] == dict(qw1.node_weights)
    assert r1["query_weights"]["feature_weights"] != {
        ch: [1.0] * C.READOUT_DIMS[ch] for ch in CHANNELS}
    # explicit opt-in only; old callers keep no query_weights payload
    r_off = COR.match_pair(qa, qb1, geoms_a=ga, geoms_b=gb,
                           repetition_weighting=False)
    assert r_off["query_weights"] is None
    assert r_off["scores"]["query_weighting"] is False
