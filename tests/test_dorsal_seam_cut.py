"""[Phase 3 Item 1] dorsal propose-only seam cuts, hinge links and
fragment preservation in ``mechanisms.motion_ego_rigidity.dorsal``.

Pins:
* seam: a cut proposal stops the blind ``link_radius`` merge of two
  co-moving blobs (one round, propose-only); keep/absent votes
  cannot create links; applied cuts are provenance-tagged.
* hinge: a hinge-linked pair overrides a seam-cut vote for that
  pair only, and is tagged.
* fragments: velocity-isolated singleton fragments are preserved
  (tagged) under ``preserve_fragments=True`` and silently merged
  under the legacy default.
* legacy-None parity: ``seam_cut=None, hinge_links=None,
  preserve_fragments=False`` is identical to the plain call.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mechanisms.contracts.contracts as C
import mechanisms.motion_ego_rigidity.dorsal as D
from mechanisms.motion_ego_rigidity.dorsal import Component, Flow, MotionField


def _placemap(view, anchors, *, centroid=(72.0, 48.0), extent=120.0):
    vals = dict(BOUNDARY=(0.05,) * 17, COLOUR=(5.0,) * 6 + (0.1, 0.0),
                SURFACE=(0.05,) * 10, STRUCTURE=(0.02,) * 24)
    places = []
    for k, (x, y) in enumerate(anchors):
        places.append(C.Place(
            place_id="%s:p%03d" % (view, k), view_id=view,
            object_id="o/" + view.split(":")[0], landmark="sample",
            anchor=(float(x), float(y)), centroid=centroid, extent=extent,
            frame_angle=0.0,
            r_norm=math.hypot(x - centroid[0], y - centroid[1]) / extent,
            theta=math.atan2(y - centroid[1], x - centroid[0]) % (2 * math.pi),
            curvature_norm=0.0, n_rings=3, n_sectors=8))
    reads = tuple(C.PlaceReadouts(
        place_id=p.place_id, boundary=vals["BOUNDARY"],
        colour=vals["COLOUR"], surface=vals["SURFACE"],
        structure=vals["STRUCTURE"]) for p in places)
    return C.PlaceMap(view_id=view, object_id="o/" + view.split(":")[0],
                      centroid=centroid, extent=extent, support_radius=26.0,
                      places=tuple(places), readouts=reads)


def _field(pm, vel_fn):
    return MotionField(tuple(
        Flow(place_id=p.place_id, vx=float(vel_fn(p)[0]),
             vy=float(vel_fn(p)[1]), confidence=0.9) for p in pm.places))


def _col(p):
    return int(round((p.anchor[0] - 30.0) / 12.0))


def _two_blob_scene():
    """Static majority (cols 0-7, 80%) locks the dominant fit; two fg
    blobs (cols 8 and 9) share the SAME residual (1.0, 0) -- blind
    common-fate merging links them (shear 0, well inside link_radius).
    Returns (pm, field, blobA_ids, blobB_ids)."""
    anchors = [(30.0 + 12.0 * c, 30.0 + 12.0 * r)
               for r in range(4) for c in range(10)]
    pm = _placemap("d:000-000", anchors)
    G = (2.0, 0.5)

    def vel(p):
        return (G[0] + (1.0 if _col(p) >= 8 else 0.0), G[1])

    by_col = {p.place_id: _col(p) for p in pm.places}
    blob_a = {pid for pid, c in by_col.items() if c in (8,)}
    blob_b = {pid for pid, c in by_col.items() if c in (9,)}
    return pm, _field(pm, vel), blob_a, blob_b


def _cross_pairs(blob_a, blob_b):
    return {(a, b): "BOUNDARY" for a in sorted(blob_a) for b in sorted(blob_b)}


def test_seam_cut_stops_blind_merge_and_tags_provenance():
    pm, field, blob_a, blob_b = _two_blob_scene()
    plain = D.analyze(pm, field)
    assert len(plain.components) == 1, plain.components
    assert set(plain.components[0].place_ids) == blob_a | blob_b
    assert plain.components[0].tags == ()

    cut = D.analyze(pm, field, seam_cut=_cross_pairs(blob_a, blob_b))
    assert len(cut.components) == 2, cut.components
    got = [set(c.place_ids) for c in cut.components]
    assert blob_a in got and blob_b in got
    for c in cut.components:
        assert "seam_cut:BOUNDARY" in c.tags, c.tags


def test_seam_keep_vote_cannot_create_or_remove_links():
    pm, field, blob_a, blob_b = _two_blob_scene()
    keep = {(a, b): "keep:COLOUR" for a in sorted(blob_a) for b in sorted(blob_b)}
    out = D.analyze(pm, field, seam_cut=keep)
    # keep proposals never cut and never tag: blind merge stands.
    assert len(out.components) == 1
    assert out.components[0].tags == ()


def test_hinge_link_overrides_seam_cut_for_that_pair_only():
    pm, field, blob_a, blob_b = _two_blob_scene()
    bridge = (sorted(blob_a)[0], sorted(blob_b)[0])
    out = D.analyze(pm, field, seam_cut=_cross_pairs(blob_a, blob_b),
                    hinge_links={bridge: "occlusion_order"})
    # the single hinge bridge re-links the blobs; every other cross
    # pair stays cut (provenance records both events).
    assert len(out.components) == 1, out.components
    assert set(out.components[0].place_ids) == blob_a | blob_b
    assert "hinge:occlusion_order" in out.components[0].tags
    assert "seam_cut:BOUNDARY" in out.components[0].tags


def test_seam_cut_validation():
    pm, field, _, _ = _two_blob_scene()
    with pytest.raises(ValueError):
        D.analyze(pm, field, seam_cut={("only-one",): "BOUNDARY"})
    with pytest.raises(ValueError):
        D.analyze(pm, field, seam_cut={("a", "b"): 3})
    with pytest.raises(ValueError):
        D.analyze(pm, field, hinge_links={("a",)})


class _NS:
    def __init__(self, vx, vy):
        self.vx, self.vy = vx, vy


def test_singleton_fragment_preserved_only_when_opted_in():
    pts, vels, ids = [], [], []
    for j in range(4):
        for i in range(4):
            pts.append((50.0 + 12 * i, 50.0 + 12 * j)); vels.append((0.0, 0.0))
            ids.append(f"P{len(ids)}")
    # one velocity-deviant place chained inside the parent component
    pts.append((104.0, 62.0)); vels.append((1.2, 0.0)); ids.append("DEV")
    residual = [_NS(vx=v[0], vy=v[1]) for v in vels]
    comp = Component(tuple(ids), (60.0, 60.0), (0.0, 0.0, 120.0, 120.0),
                     (0.0, 0.0))
    legacy = D._rigidity_split([comp], pts, residual, ids, floor=0.06)
    assert len(legacy) == 1 and set(legacy[0].place_ids) == set(ids)
    assert legacy[0].tags == ()

    kept = D._rigidity_split([comp], pts, residual, ids, floor=0.06,
                             preserve_fragments=True)
    by_ids = {frozenset(c.place_ids): c for c in kept}
    assert frozenset({"DEV"}) in by_ids
    assert "fragment" in by_ids[frozenset({"DEV"})].tags
    rest = by_ids[frozenset(set(ids) - {"DEV"})]
    assert "fragment" not in rest.tags


def test_spatial_singleton_fragment_tagged_under_preserve():
    pts, vels, ids = [], [], []
    for j in range(3):
        for i in range(3):
            pts.append((50.0 + 10 * i, 50.0 + 10 * j)); vels.append(0.0)
            ids.append(f"P{len(ids)}")
    pts.append((400.0, 400.0)); vels.append(0.0); ids.append("FAR")
    residual = [_NS(vx=0.0, vy=0.0) for _ in vels]
    comp = Component(tuple(ids), (60.0, 60.0), (0.0, 0.0, 420.0, 420.0),
                     (0.0, 0.0))
    kept = D._rigidity_split([comp], pts, residual, ids, floor=0.4,
                             preserve_fragments=True)
    singletons = [c for c in kept if len(c.place_ids) == 1]
    assert [c.place_ids for c in singletons] == [("FAR",)]
    assert "fragment" in singletons[0].tags


def test_legacy_none_parity():
    pm, field, blob_a, blob_b = _two_blob_scene()
    plain = D.analyze(pm, field)
    explicit = D.analyze(pm, field, seam_cut=None, hinge_links=None,
                         preserve_fragments=False)
    assert explicit.components == plain.components
    assert explicit.geometry.edges == plain.geometry.edges
    assert all(c.tags == () for c in explicit.components)
    # seam_cut={} (can't-tell everywhere) is also legacy-identical
    empty = D.analyze(pm, field, seam_cut={}, hinge_links=set())
    assert empty.components == plain.components
    assert empty.geometry.edges == plain.geometry.edges
