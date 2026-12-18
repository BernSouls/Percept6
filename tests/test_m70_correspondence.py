"""[M70 / Item 4] ONE shared correspondence: contracts, binding, 2.0s gate.

Gate (handoff): single-pair matching median <= 2.0 s.  Also pinned here:
the ONE shared Place A->Place B correspondence comes back contract-valid with
all four channel scores at the SAME shared pairs (binding comes free -- no
CrossChannelBridge, no per-channel re-alignment), and same-object matches
outscore cross-object mismatched matches on clean FIT objects.
"""
from __future__ import annotations

import math
import os
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P                                                          # noqa: E402
from matching.m70 import contracts as C                                         # noqa: E402
from matching.m70 import correspondence as CO                                   # noqa: E402
from matching.m70 import continuity as CT                                       # noqa: E402
from matching.m70 import placemap as PM                                         # noqa: E402

CORPUS = ROOT / "data" / "ETH-80-master"
HAS_CORPUS = (CORPUS / "1" / "3").is_dir()
requires_corpus = pytest.mark.skipif(
    not HAS_CORPUS, reason="ETH-80 corpus not fetched")

GATE_OBJECTS = ("apple/3", "cup/3", "dog/3", "horse/3", "pear/4")
PAIR_BUDGET_S = 2.0


@pytest.fixture()
def m70_on(monkeypatch):
    monkeypatch.setattr(P, "MATCH_M70_ENABLED", True)


def _maps(object_id: str):
    import m58_labels as LB
    out = []
    for view in ("000-000", "090-022"):
        p = LB.image_path(str(CORPUS), object_id, view=view)
        out.append(PM.build_place_map(
            p, view_id="%s:%s" % (object_id, view), object_id=object_id))
    return out


def test_match_pair_fails_closed_without_the_flag():
    old = P.MATCH_M70_ENABLED
    try:
        P.MATCH_M70_ENABLED = False
        with pytest.raises(RuntimeError, match="M70 is disabled"):
            CO.match_pair(None, None)
    finally:
        P.MATCH_M70_ENABLED = old


@requires_corpus
def test_single_pair_median_within_two_seconds_and_binding_is_shared(m70_on):
    maps = {obj: _maps(obj) for obj in GATE_OBJECTS}
    seconds = []
    same_scores = {}
    #: same-object pairs WITH the continuity geometries (topology path live)
    for obj in GATE_OBJECTS:
        pa, pb = maps[obj]
        geoms_a = CT.build_channel_geometries(
            pa, _path_for(obj, "000-000"))
        geoms_b = CT.build_channel_geometries(
            pb, _path_for(obj, "090-022"))
        res = CO.match_pair(pa, pb, geoms_a=geoms_a, geoms_b=geoms_b)
        al = res["alignment"]
        seconds.append(res["seconds"])
        same_scores[obj] = al.combined_score
        assert isinstance(al, C.SharedAlignment)
        assert al.query_view.endswith("000-000") and al.stored_view.endswith("090-022")
        assert len(al.pairs) >= 30, (obj, len(al.pairs))   # ONE substantive map
        assert len(set(a for a, _ in al.pairs)) == len(al.pairs)
        #: all four channels scored at the SAME shared correspondence
        assert sorted(ch for ch, _ in al.channel_scores) == sorted(C.CHANNELS)
        for ch, v in al.channel_scores:
            assert math.isfinite(v) and 0.0 <= v <= 1.0, (ch, v)
        assert math.isfinite(al.combined_score)
        assert 0.0 <= al.tilt_deg <= 90.0 or -90.0 <= al.tilt_deg <= 0.0
        assert al.scale_x > 0.0 and al.scale_y > 0.0
        #: pose families vote a bounded out-of-plane tilt (45-90 views ok)
        assert abs(al.tilt_deg) <= 90.0
    #: cross-object impostor pairs WITHOUT geometries (topology-zero path)
    cross = [("apple/3", "cup/3"), ("cup/3", "dog/3"), ("dog/3", "horse/3"),
             ("horse/3", "pear/4"), ("pear/4", "apple/3")]
    cross_scores = {}
    for qa, sb in cross:
        pa = maps[qa][0]
        pb = maps[sb][1]
        res = CO.match_pair(pa, pb)
        seconds.append(res["seconds"])
        cross_scores[(qa, sb)] = res["alignment"].combined_score
        al = res["alignment"]
        assert len(al.channel_scores) == 4
    #: THE GATE: median single-pair matching time <= 2.0 s
    med = statistics.median(seconds)
    assert med <= PAIR_BUDGET_S, (sorted(seconds), med)
    #: same-object correspondence beats mismatched correspondence, every object
    for obj in GATE_OBJECTS:
        best_cross = max(v for (a, b), v in cross_scores.items()
                         if a == obj or b == obj)
        assert same_scores[obj] > best_cross, (obj, same_scores[obj],
                                               best_cross)


def _path_for(object_id: str, view: str) -> str:
    import m58_labels as LB
    return LB.image_path(str(CORPUS), object_id, view=view)
