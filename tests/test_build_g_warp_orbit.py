"""Build G tests: binder deletion, bounded local warp, dorsal.orbit_depth on v2.

Fast and synthetic (no ETH-80, no graph build beyond a tiny zeros image):

* ``orchestration/binder.py`` is gone and nothing in the live writer path
  imports it; the frontend digest still computes (it no longer lists the
  deleted file).
* Bounded local warp (``match_pair(local_warp=True)``) recovers a smooth
  depth-like warp (post-warp residual < global-affine residual) with its
  displacement clipped at the budget, and does NOT inflate an unrelated
  impostor's score.
* ``dorsal.orbit_depth`` works on descriptor-v2 maps (it reads anchors and
  alignment IDs only -- no v1 readout indices), recovers known depths, and
  abstains cleanly (``observable=False`` / ``observable_z=False``) when the
  view change is degenerate or the rigidity residual is too large.  It
  never presents the z=0.0 sentinel as a measured depth.
"""
from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matching.m70 import CHANNELS                          # noqa: E402
from matching.m70 import contracts as C                    # noqa: E402
from matching.m70 import correspondence as COR             # noqa: E402
from matching.m70 import dorsal                            # noqa: E402


# ------------------------------------------------------------------ helpers
def _v2_readout(pid: str, vals) -> C.PlaceReadouts:
    return C.PlaceReadouts(
        place_id=pid, boundary=tuple(vals["BOUNDARY"]),
        colour=tuple(vals["COLOUR"]), surface=tuple(vals["SURFACE"]),
        structure=tuple(vals["STRUCTURE"]))


def _placemap(view: str, anchors, vals_list, *, support: float = 26.0,
              centroid=(50.0, 50.0)) -> C.PlaceMap:
    places, reads = [], []
    for k, ((x, y), vals) in enumerate(zip(anchors, vals_list)):
        pid = "%s:p%03d" % (view, k)
        places.append(C.Place(
            place_id=pid, view_id=view, object_id="o/" + view.split(":")[0],
            landmark="sample", anchor=(float(x), float(y)),
            centroid=centroid, extent=100.0, frame_angle=0.0,
            r_norm=math.hypot(x - centroid[0], y - centroid[1]) / 100.0,
            theta=math.atan2(y - centroid[1], x - centroid[0]) % (2 * math.pi),
            curvature_norm=0.0, n_rings=3, n_sectors=8))
        reads.append(_v2_readout(pid, vals))
    return C.PlaceMap(view_id=view, object_id="o/" + view.split(":")[0],
                      centroid=centroid, extent=100.0, support_radius=support,
                      places=tuple(places), readouts=tuple(reads))


def _vals(rng: np.random.Generator, n: int):
    out = []
    for _ in range(n):
        v = {ch: tuple(float(x) for x in rng.normal(size=C.READOUT_DIMS_V2[ch]))
             for ch in CHANNELS}
        v["COLOUR"] = v["COLOUR"][:7] + (0.0,)          # valid (not abstained)
        out.append(v)
    return out


def _warp_scene():
    rng = np.random.default_rng(7)
    anchors = [(14 + 12 * i, 14 + 12 * j) for j in range(7) for i in range(7)]
    vals = _vals(rng, len(anchors))
    a = _placemap("a:0", anchors, vals)

    def warp(x, y):
        return (x + 8 * math.sin((y - 14) / 72 * math.pi),
                y + 5 * math.sin((x - 14) / 72 * math.pi))

    anchors_b = [warp(x, y) for x, y in anchors]
    vals_b = []
    for k in range(len(anchors)):
        nb = {ch: tuple(vals[k][ch][d] + float(rng.normal(scale=0.03))
                         for d in range(C.READOUT_DIMS_V2[ch]))
              for ch in CHANNELS}
        nb["COLOUR"] = nb["COLOUR"][:7] + (0.0,)
        vals_b.append(nb)
    b = _placemap("b:0", anchors_b, vals_b)
    # impostor: same anchors, readouts permuted (unrelated place identity)
    perm = np.random.default_rng(11).permutation(len(anchors))
    c = _placemap("c:0", anchors_b, [vals_b[int(i)] for i in perm])
    return a, b, c


# ------------------------------------------------------------------ no binder
def test_binder_module_is_deleted_and_unimported():
    assert not (ROOT / "orchestration" / "binder.py").exists()
    import importlib.util
    try:
        found = importlib.util.find_spec("orchestration.binder")
    except (ModuleNotFoundError, ValueError):
        found = None
    assert found is None
    for rel in ("graph/build.py", "graph/cache.py", "lenses/v2.py",
                "matching/m70/correspondence.py", "matching/m70/dorsal.py"):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all("binder" not in a.name for a in node.names), rel
            elif isinstance(node, ast.ImportFrom):
                assert node.module is None or "binder" not in node.module, rel
    # frontend provenance still computes with the file gone from the list
    from graph.cache import frontend_source_digest
    assert frontend_source_digest()


def test_build_graph_mints_without_binder_edges():
    import graph.build as GB
    g = GB.build_graph(np.zeros((24, 24, 3), dtype=np.uint8), name="tiny")
    assert g.subgraph.edges == frozenset()
    assert isinstance(g.sigs, dict) and isinstance(g.node_positions, dict)
    assert isinstance(g.subgraph.anchor_of_node, dict)


# ------------------------------------------------------------------ bounded warp
def test_bounded_local_warp_recovers_smooth_warp_and_bounds_displacement():
    a, b, _c = _warp_scene()
    base = COR.match_pair(a, b)
    assert "local_warp" not in base and "orbit_depth" not in base
    warped = COR.match_pair(a, b, local_warp=True, warp_budget_frac=0.3,
                            warp_kernel_frac=1.0)
    lw = warped["local_warp"]
    assert lw["enabled"] is True
    assert lw["budget_px"] == pytest.approx(0.3 * a.support_radius)
    # displacement budget is a hard bound, impostor-proof by construction
    assert lw["max_disp_px"] <= lw["budget_px"] * (1 + 1e-9)
    # the smooth depth-like residual is recovered by the warp field
    assert lw["median_warped_residual_px"] < lw["median_global_residual_px"]
    # and scoring the true mate does not degrade
    assert warped["scores"]["combined"] >= base["scores"]["combined"] - 1e-9


def test_bounded_local_warp_does_not_inflate_impostor():
    a, b, c = _warp_scene()
    true_warped = COR.match_pair(a, b, local_warp=True, warp_budget_frac=0.3,
                                 warp_kernel_frac=1.0)
    imp_base = COR.match_pair(a, c)
    imp_warped = COR.match_pair(a, c, local_warp=True, warp_budget_frac=0.3,
                                warp_kernel_frac=1.0)
    assert imp_warped["local_warp"]["max_disp_px"] \
        <= imp_warped["local_warp"]["budget_px"] * (1 + 1e-9)
    # warp must not buy the impostor a materially higher score...
    assert imp_warped["scores"]["combined"] \
        <= imp_base["scores"]["combined"] + 1e-9
    # ...and the true mate still wins by a wide margin under the warp
    assert true_warped["scores"]["combined"] \
        > imp_warped["scores"]["combined"] + 0.1


def test_local_warp_requires_consistency_and_positive_knobs():
    a, b, _c = _warp_scene()
    with pytest.raises(ValueError):
        COR.match_pair(a, b, local_warp=True, local_consistency=False)
    with pytest.raises(ValueError):
        COR.match_pair(a, b, local_warp=True, warp_budget_frac=0.0)


# ------------------------------------------------------------------ orbit_depth on v2
def _camera(e_deg, a_deg):
    e, a = np.deg2rad((e_deg, a_deg))
    return np.array([[math.cos(a), 0., math.sin(a)],
                     [math.sin(e) * math.sin(a), math.cos(e),
                      -math.sin(e) * math.cos(a)],
                     [-math.cos(e) * math.sin(a), math.sin(e),
                      math.cos(e) * math.cos(a)]])


def _orbit_scene(corrupt: int = -1):
    rng = np.random.default_rng(3)
    offsets = [(-20.0, -10.0), (0.0, 0.0), (15.0, 20.0), (25.0, -15.0)]
    zs = [-6.0, 0.0, 4.0, 8.0]
    ca, cb = (50.0, 50.0), (60.0, 55.0)
    va, vb = "000-000", "045-000"
    R = _camera(45, 0) @ _camera(0, 0).T
    anchors_a = [(ca[0] + x, ca[1] + y) for x, y in offsets]
    anchors_b = []
    for (x, y), z in zip(offsets, zs):
        p = (R @ np.array([x, y, z]))[:2] + np.array(cb)
        anchors_b.append((float(p[0]), float(p[1])))
    if corrupt >= 0:
        x, y = anchors_b[corrupt]
        anchors_b[corrupt] = (x + 30.0, y - 30.0)
    vals = _vals(rng, 4)
    ma = _placemap("oa:000-000", anchors_a, vals, centroid=ca)
    mb = _placemap("ob:045-000", anchors_b, vals, centroid=cb)
    # pin the descriptor version: these are v2 maps (17/8/10/24), so any
    # v1 column-index bug in orbit_depth would fail loudly here.
    assert C.descriptor_version_of_map(ma) == "v2"
    pairs = tuple((pa.place_id, pb.place_id)
                  for pa, pb in zip(ma.places, mb.places))
    al = C.SharedAlignment(query_view=ma.view_id, stored_view=mb.view_id,
                           pairs=pairs, rotation=0.0, scale_x=1.0, scale_y=1.0,
                           translation=(0.0, 0.0), tilt_deg=0.0,
                           combined_score=0.0, channel_scores=())
    return ma, mb, al, va, vb, zs


def test_orbit_depth_recovers_depth_on_v2():
    ma, mb, al, va, vb, zs = _orbit_scene()
    lifted, depths, meta = dorsal.orbit_depth(ma, mb, al, va, vb)
    assert meta["sin_angle"] > 0.15
    for d, z, p in zip(depths, zs, lifted.places):
        assert d.observable and d.reason == "ok"
        assert d.z == pytest.approx(z, abs=1e-6)
        assert p.observable_z is True
        assert p.z == pytest.approx(z, abs=1e-6)


def test_orbit_depth_abstains_on_degenerate_view_change():
    ma, mb, al, va, _vb, _zs = _orbit_scene()
    lifted, depths, _meta = dorsal.orbit_depth(ma, mb, al, va, va)
    for d, p in zip(depths, lifted.places):
        assert not d.observable and d.reason == "low_sin_angle"
        # sentinel only: z=0.0 is never presented as a measured depth
        assert p.observable_z is False and p.z == 0.0 and p.sigma_z == 0.0


def test_orbit_depth_abstains_on_rigidity_violation():
    ma, mb, al, va, vb, _zs = _orbit_scene(corrupt=1)
    _lifted, depths, _meta = dorsal.orbit_depth(ma, mb, al, va, vb)
    assert not depths[1].observable
    assert depths[1].reason == "high_rigidity_residual"
    assert all(d.observable for i, d in enumerate(depths) if i != 1)


def test_match_pair_orbit_wiring_and_graceful_abstention():
    a, b, _c = _warp_scene()
    res = COR.match_pair(a, b, orbit_views=("000-000", "045-000"))
    od = res["orbit_depth"]
    assert od["n_places"] == len(a.places)
    assert 0 <= od["n_observable"] <= od["n_places"]
    assert od["observable_frac"] == pytest.approx(
        od["n_observable"] / od["n_places"])
    bad = COR.match_pair(a, b, orbit_views=("bogus", "045-000"))
    assert bad["orbit_depth"]["observable_frac"] == 0.0
    assert bad["orbit_depth"]["depths"] == []
    assert bad["orbit_depth"]["reason"].startswith("abstain:")


def test_folded_attribute_never_claims_a_position(monkeypatch):
    """[Build G] Transplant of retired test_m60a3_topology section 2.

    The binder's `_remember_node_position` guard now lives in
    `graph/build.py:_remember_position`: a folded global attribute (a
    non-place lens standing for dozens of locations) must never be pinned
    to whichever anchor sorted first.  Behavioral version against the
    live function with a recording ConceptGraph stand-in.
    """
    import parameters as P
    from graph.build import _remember_position

    class _CG:
        def __init__(self):
            self.noted = {}

        def note_pattern_node_position(self, nid, p):
            self.noted[nid] = p

    class _Det:
        def __init__(self, k, alpha, place_pos=None):
            self.k = k
            self.alpha = alpha
            self._place_pos = place_pos

    cg = _CG()
    pos = {(1.0, 2.0): (1.0, 2.0)}
    monkeypatch.setattr(P, "FE_PLACE_LAYER", True)
    # Folded attribute (non-place lens), no measured place -> refused.
    _remember_position(cg, 7, _Det("Polarity", (1.0, 2.0)), pos)
    assert 7 not in cg.noted
    # Place lens may take the step-map position while the layer is on.
    _remember_position(cg, 8, _Det("Contour", (1.0, 2.0)), pos)
    assert cg.noted.get(8) == (1.0, 2.0)
    # A detection that measured its own place wins regardless of lens.
    _remember_position(cg, 9, _Det("Polarity", (1.0, 2.0), (3.0, 4.0)), pos)
    assert cg.noted.get(9) == (3.0, 4.0)
    # Place layer off -> step map refused even for place lenses.
    monkeypatch.setattr(P, "FE_PLACE_LAYER", False)
    _remember_position(cg, 10, _Det("Contour", (1.0, 2.0)), pos)
    assert 10 not in cg.noted


def test_bag_score_excludes_abstained_colour_rows():
    """[Build G] bag_score must not NaN-poison on abstained COLOUR rows.

    place_features sets the COLOUR block of abstained rows (colour[7] > 0.5)
    to NaN by design; bag_score excludes non-finite channel slices from the
    pair mean, so a fully-abstained candidate scores exactly like the
    3-channel (keep_channels) BAG.
    """
    from matching.m70 import evaluation as EV
    base_vals = dict(BOUNDARY=(0.1,) * 17, COLOUR=(10.0,) * 6 + (0.1, 0.0),
                     SURFACE=(0.2,) * 10, STRUCTURE=(0.05,) * 24)
    abst_vals = dict(base_vals, COLOUR=(10.0,) * 6 + (0.1, 1.0))
    anchors = [(40.0, 40.0), (60.0, 50.0), (50.0, 65.0)]
    pm_q = _placemap("q:0", anchors, [base_vals] * 3)
    pm_c = _placemap("c:0", anchors, [abst_vals] * 3)
    full = EV.bag_score(pm_q, pm_c)
    assert math.isfinite(full)
    three = EV.bag_score(pm_q, pm_c,
                         keep_channels=("BOUNDARY", "SURFACE", "STRUCTURE"))
    assert full == pytest.approx(three)
    # mixed candidate: one abstained row among finite rows stays finite too
    pm_m = _placemap("c:0", anchors, [base_vals, abst_vals, base_vals])
    assert math.isfinite(EV.bag_score(pm_q, pm_m))
