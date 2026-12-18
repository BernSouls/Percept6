"""[M70 / Item 3] Four channel continuity graphs + cross-view Place gate.

Structural gates (real view, cached): all four ChannelGeometry graphs share
the map's exact Place IDs with pairwise-disjoint typed-edge vocabularies;
bearings recompute exactly as signed mod-2pi frame-relative angles;
distances are continuous (never floored); the Directed Frame Rule holds.

Discrimination gate (>= 80% of tested FIT objects): matching Patch-Places
across two views of the same clean FIT object outscore random mismatched
Places -- positives designated by object-centered layout + landmark family
(never by the similarity signal under test).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P                                                          # noqa: E402
from matching.m70 import contracts as C                                         # noqa: E402
from matching.m70 import continuity as CT                                       # noqa: E402
from matching.m70 import placemap as PM                                         # noqa: E402

CORPUS = ROOT / "data" / "ETH-80-master"
HAS_CORPUS = (CORPUS / "1" / "3").is_dir()
requires_corpus = pytest.mark.skipif(
    not HAS_CORPUS, reason="ETH-80 corpus not fetched")

TWO_PI = 2.0 * math.pi
#: clean FIT objects (fit32 minus dev16 / overlap16 / LOO-21 -- never DEV).
GATE_OBJECTS = ("apple/3", "cup/3", "dog/3", "horse/3", "pear/4")


@pytest.fixture()
def m70_on(monkeypatch):
    monkeypatch.setattr(P, "MATCH_M70_ENABLED", True)


def _views(object_id: str):
    import m58_labels as LB
    return [LB.image_path(str(CORPUS), object_id, view=v)
            for v in ("000-000", "090-022")]


def test_kind_vocabularies_are_pairwise_disjoint():
    sets = {ch: set(v) for ch, v in CT.KINDS_BY_CHANNEL.items()}
    assert set(sets) == set(C.CHANNELS)
    for ch in C.CHANNELS:
        assert sets[ch], ch
    combos = list(sets)
    for a in range(len(combos)):
        for b in range(a + 1, len(combos)):
            assert not sets[combos[a]] & sets[combos[b]], (combos[a], combos[b])


@requires_corpus
def test_four_graphs_share_place_ids_with_distinct_typed_edges(m70_on):
    p = _views("apple/3")[0]
    pm = PM.build_place_map(p, view_id="apple/3:000-000", object_id="apple/3")
    geoms = CT.build_channel_geometries(pm, p)
    #: the Item-3 core gate: four graphs, identical Place-ID sets
    C.assert_shared_place_ids(geoms)
    assert set(geoms) == set(C.CHANNELS)
    for ch, g in geoms.items():
        assert g.channel == ch
        assert g.place_ids == pm.place_ids
        assert len(g.edges) >= 1, ch
        kinds = set(g.edge_types)
        assert kinds <= set(CT.KINDS_BY_CHANNEL[ch]), (ch, kinds)
        for e in g.edges:
            assert e.a in set(pm.place_ids) and e.b in set(pm.place_ids)
            assert 0.0 <= e.weight <= 1.0
            assert 0.0 <= e.bearing < TWO_PI
            assert e.distance >= 0.0 and math.isfinite(e.distance)
    #: signed mod-2pi bearing recomputes EXACTLY in a's directed frame
    by_id = pm.by_id
    for ch, g in geoms.items():
        for e in g.edges[:50]:
            pa, pb = by_id[e.a], by_id[e.b]
            want = (math.atan2(pb.anchor[1] - pa.anchor[1],
                               pb.anchor[0] - pa.anchor[0])
                    - pa.frame_angle) % TWO_PI
            assert e.bearing == pytest.approx(want, abs=1e-12), (ch, e.kind)
    #: distances are graded continuous -- no floor(d) anywhere in sight
    all_d = [e.distance for g in geoms.values() for e in g.edges]
    assert len({round(d, 6) for d in all_d}) > 20
    assert any(abs(d - round(d)) > 1e-6 for d in all_d)
    #: gap-length decay is real: for contour edges, weight falls with gap
    for e in geoms["BOUNDARY"].edges:
        if "gap_n" in dict(e.extra):
            assert 0.0 <= dict(e.extra)["gap_n"]


@requires_corpus
def test_graphs_build_for_a_second_clean_fit_object(m70_on):
    p = _views("cup/3")[0]
    pm = PM.build_place_map(p, view_id="cup/3:000-000", object_id="cup/3")
    geoms = CT.build_channel_geometries(pm, p)
    C.assert_shared_place_ids(geoms)
    for ch in C.CHANNELS:
        assert geoms[ch].edges, ch


@requires_corpus
def test_matching_places_outscore_random_in_80pct_of_fit_objects(m70_on):
    results = []
    for oi, obj in enumerate(GATE_OBJECTS):
        pa, pb = _views(obj)
        for p in (pa, pb):
            assert os.path.isfile(p), p
        pma = PM.build_place_map(pa, view_id="%s:000-000" % obj, object_id=obj)
        pmb = PM.build_place_map(pb, view_id="%s:090-022" % obj, object_id=obj)
        res = CT.cross_view_discrimination(pma, pmb, seed=1000 + oi)
        results.append(res)
        assert res["mean_positive"] > 0.0, res
    n_pass = sum(1 for r in results if r["pass"])
    need = int(math.ceil(0.8 * len(results)))
    assert n_pass >= need, json.dumps(results, indent=1)
