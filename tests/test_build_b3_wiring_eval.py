"""Build B3 checks: ordered wiring, audit checklist, clean eval helpers."""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mechanisms.contracts.contracts import CHANNELS
import mechanisms.contracts.contracts as C
import mechanisms.channels_placemap.continuity as CT
import mechanisms.diagnostics_eval.evaluation as EV
import mechanisms.similarity_scoring.pipeline as PIPE
import mechanisms.similarity_scoring.variable_similarity as VS
from mechanisms.similarity_scoring.recognition import ViewGraph


def _reads(pid, seed=None, value=0.5):
    if seed is None:
        return C.PlaceReadouts(pid, *(tuple([value] * C.READOUT_DIMS[ch])
                                      for ch in CHANNELS))
    rng = np.random.default_rng(seed)
    return C.PlaceReadouts(
        pid, *(tuple(float(v) for v in rng.normal(size=C.READOUT_DIMS[ch]))
               for ch in CHANNELS))


def _map(view, obj, coords, reads, fws=None):
    places, rs = [], []
    for k, (x, y) in enumerate(coords):
        pid = "%s:p%03d" % (view, k)
        places.append(C.Place(pid, view, obj, "sample",
                              (float(x), float(y)), (20.0, 20.0), 80.0,
                              0.0, 0.0, 0.0, 0.0, 3, 8,
                              figure_weight=1.0 if fws is None else fws[k]))
        rs.append(reads[k])
    return C.PlaceMap(view, obj, (20.0, 20.0), 80.0, 20.0,
                      tuple(places), tuple(rs))


def _coords(n=6):
    return [(15.0 + 9.0 * k, 25.0 + 3.0 * (k % 3)) for k in range(n)]


def _view(view, obj, seed):
    coords = _coords()
    pm = _map(view, obj, coords,
              [_reads("%s:p%03d" % (view, k), seed + k) for k in range(len(coords))])
    geoms = {}
    ids = pm.place_ids
    for ch in CHANNELS:
        e = C.GeometryEdge(ids[0], ids[1], "near_link", 0.8, 0.0, 0.2,
                           (("gap_n", 0.1),))
        geoms[ch] = C.ChannelGeometry(ch, view, ids, (e,))
    return ViewGraph(pm, geoms)


def test_b3_pipeline_wires_modules_in_order_and_gates_dorsal_for_stills():
    q = _view("q:1", "obj/q", 100)
    a1 = _view("a:1", "obj/a", 100)
    a2 = _view("a:2", "obj/a", 101)
    b1 = _view("b:1", "obj/b", 300)
    stored = [PIPE.StoredObject("obj/a", (a1, a2)),
              PIPE.StoredObject("obj/b", (b1,))]
    cfg = PIPE.PipelineConfig(
        vsim=VS.active_params(), top_m=10,
        salience_image=np.zeros((32, 32), dtype=np.uint8),
        video=False, motion_field=None)
    out = PIPE.run_query(q, stored, cfg)
    assert out["stage_order"] == [
        "retrieval", "query_weighting_bounded_knobs", "bundle3d",
        "salience_attention", "matching"]
    assert out["ranking"][0] == "obj/a"
    assert "query_weights" in out
    # multi-view stored object gets 3D bundles; single-view object abstains
    assert len(out["bundles"]) == 2 * len(a1.places.places)
    assert {b.distinct_view_ids for b in out["bundles"]} == {
        ("a:1", "a:2")}
    # dorsal is cleanly gated off for still images
    assert out["dorsal"]["used"] is False
    assert out["dorsal"]["reason"] == "still_image_no_dorsal"
    # salience + attention ran and produced a circle/region when image given
    sal = [s for s in out["stages"] if s["stage"] == "salience_attention"][0]
    assert sal["n_circles"] >= 1
    assert out["region"] is not None
    # knob stage never stacks on structure_modulated
    wk = [s for s in out["stages"]
          if s["stage"] == "query_weighting_bounded_knobs"][0]
    assert wk["knob_accepted"] is False
    assert "already" in wk["knob_reason"] or wk["knob_scale"] == 1.0
    # query-only weights are used, and matching stage counted all top pairs
    mat = [s for s in out["stages"] if s["stage"] == "matching"][0]
    assert mat["n_pairs"] >= 1
    assert all("query_weights" in v for v in out["views"])


def test_b3_audit_checklist_typed_anchors_cache_and_narrow_excepts():
    import mechanisms.fixed_features._anchors as _anchors
    # typed 4-tuple role anchor unwraps in member findings
    det = types.SimpleNamespace(rho=(("member", (1000000001, 2, 3, 4)),))
    assert _anchors.chain_member_peaks(det) == [1000000001]
    # keypoint tuple is NOT blindly unwrapped
    from mechanisms.fixed_features.v4 import _member_anchor
    assert _member_anchor(("kp", 7, 8)) == ("kp", 7, 8)
    assert _member_anchor((1000000001, 2, 3, 4)) == 1000000001
    # id()-keyed caches removed from continuity and population
    src_cont = (ROOT / "mechanisms/channels_placemap/continuity.py").read_text(encoding="utf-8")
    assert "_NORMED_CACHE" not in src_cont
    src_pop = (ROOT / "mechanisms/contracts/population.py").read_text(encoding="utf-8")
    assert "key = id(vec)" not in src_pop
    # content cache works identically for equal vectors
    import mechanisms.contracts.population as population
    a = population._centered_form((1.0, 2.0, 3.0))
    b = population._centered_form([1.0, 2.0, 3.0])
    assert a == b
    assert all(not isinstance(k, int)
               for k in population._CENTERED_CACHE.keys())
    # broad except Exception cleared from touched m70 matching modules
    for rel in ("mechanisms/similarity_scoring/correspondence.py",
                "mechanisms/channels_placemap/continuity.py"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "except Exception" not in text, rel


def test_b3_evaluation_is_explicit_disjoint_and_has_bag_baseline():
    # ETH-80 absence is explicit, not hidden
    assert EV.find_eth80() is None or isinstance(EV.find_eth80(), Path)
    # generated images are >=128 and masks are returned separately (eval only)
    img, mask = EV.render_scene(EV.SPECS["confirm_triangle"], "base", 128)
    assert img.shape == (128, 128, 3) and mask.shape == (128, 128)
    assert mask.dtype == bool and mask.any()
    # object-level split disjoint
    assert set(EV.FIT_OBJECTS).isdisjoint(EV.CONFIRM_OBJECTS)
    # BAG baseline is deterministic and bounded
    coords = _coords()
    pma = _map("a", "obj/a", coords, [_reads("a:p%03d" % k, 10 + k)
                                      for k in range(len(coords))])
    pmb = _map("b", "obj/b", coords, [_reads("b:p%03d" % k, 10 + k)
                                      for k in range(len(coords))])
    s1 = EV.bag_score(pma, pmb)
    s2 = EV.bag_score(pma, pmb)
    assert s1 == pytest.approx(s2)
    assert 0.0 <= s1 <= 1.0
    assert len(EV.CONFIRM_OBJECTS) >= 12
    assert VS.robust_fuse_channels({"COLOUR": 0.75}, {"COLOUR": 1.5}) == pytest.approx(0.75)


def test_eth80_builder_split_and_view_cache(tmp_path, monkeypatch):
    from PIL import Image

    eth = tmp_path / 'eth'
    for category in range(8):
        for object_index in range(4):
            folder = eth / str(category) / str(object_index)
            folder.mkdir(parents=True)
            for v, value in [('000-000', 100), ('090-022', 120)]:
                Image.new('RGB', (8, 8), (value, 70, 80)).save(folder / f'obj-{v}.png')
        mask_folder = eth / str(category) / 'maps' / '1'
        mask_folder.mkdir(parents=True)
        Image.new('L', (8, 8)).save(mask_folder / 'mask.png')
    monkeypatch.setattr(EV, 'find_eth80', lambda: eth)
    calls = []

    def load(path):
        calls.append(path)
        return types.SimpleNamespace(fields=None)

    monkeypatch.setattr(EV.frontend, 'load_view', load)
    monkeypatch.setattr(EV.PM, 'build_place_map', lambda *a, **k: object())
    monkeypatch.setattr(EV.CON, 'build_channel_geometries', lambda *a, **k: {})
    output = tmp_path / 'views'
    EV._cached_view.cache_clear()
    try:
        fit = EV.build_eth80_views(output, fit_only=True)
        assert len(calls) == 24
        assert not fit['views']['confirm']
        full = EV.build_eth80_views(output)
        assert len(full['confirm_ids']) == 24
        assert not any('maps' in label for label in full['confirm_ids'])
        assert set(full['fit_ids']).isdisjoint(full['confirm_ids'])
        assert len(calls) == 24 + 24 * 4
        first = full['fit_ids'][0]
        assert full['views']['fit'][first]['base'] is fit['views']['fit'][first]['base']
    finally:
        EV._cached_view.cache_clear()
