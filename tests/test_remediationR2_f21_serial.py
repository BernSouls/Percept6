"""Remediation R2 pins (audit of Commits B-F):
F21 signed==0 zero vector, symmetric chord crossing, vec-only
_graph_flags denominator, _place_figure_weight uniform clip/abstain,
PlaceMap D-field serialization, continuity dist/gap_n semantics.
"""
from __future__ import annotations

import math
import types

import numpy as np
import pytest

import contracts.contracts as C
import channels_placemap.continuity as CT
from channels_placemap.placemap_frame import _place_figure_weight
from channels_placemap.placemap_readouts import _graph_flags


def _q_signed(v, bins=8):
    v = max(-1.0, min(1.0, float(v)))
    return float(min(bins - 1, int(math.floor((v + 1.0) * 0.5 * bins))))


def test_R2_v2_zero_signed_emits_zero_vector(monkeypatch):
    import fixed_features.v2 as V2
    import contours_ownership.fragment_ownership as FO

    rec0 = {"arc": 0.5, "signed": 0.0, "curvature": 0.0, "strength": 0.0,
            "normal": (1.0, 0.0), "alpha": 1, "vertex": 3}
    rec_neg = {"arc": 0.5, "signed": -0.5, "curvature": 0.0,
               "strength": 0.5, "normal": (1.0, 0.0), "alpha": 1,
               "vertex": 4}
    monkeypatch.setattr(FO, "fragment_ownership_records",
                        lambda *a, **k: [rec0, rec_neg])
    lens = object.__new__(V2.BorderOwnershipLens)
    lens._skipped_no_boundary = 0
    lens._skipped_nonfinite = 0
    lens._candidates_evaluated = 0
    out = lens._emit_fragment_ownership(
        0, {"PEAK_CHAIN": [object()]}, {}, 1.0, None)
    assert len(out) == 2
    q0 = out[0].sigma.quantized
    # ambiguous: zero-vector bins (decode +/-0.125), NOT +normal (7, 4)
    assert q0[4] == _q_signed(0.0) and q0[5] == _q_signed(0.0)
    assert q0[4] != _q_signed(1.0)
    qn = out[1].sigma.quantized
    assert qn[4] == _q_signed(-1.0)  # sign(signed) * normal preserved


def test_R2_graph_flags_vec_denominator_vec_only():
    q6 = (0.0, _q_signed(0.9), 0.0, _q_signed(0.9), _q_signed(-1.0),
          _q_signed(0.0))

    def sig(q):
        return ("BorderOwnership",
                types.SimpleNamespace(class_="BORDER_OWNERSHIP",
                                      quantized=q))
    g = types.SimpleNamespace(sigs={7: sig(q6), 8: sig(q6[:4])})
    fl = _graph_flags(g, [7, 8], flag_mode="soft",
                      place_xy=(0.0, 0.0), support_r=10.0)
    vx, vy = fl["border_own_vec"]
    assert vx < -0.7 and abs(vy) < 0.2, fl["border_own_vec"]


def _emit(i_xy, j_xy, vi, vj, bo=(0.8, -0.8)):
    z = np.zeros((2, 58))
    chord = math.atan2(j_xy[1] - i_xy[1], j_xy[0] - i_xy[0])
    out = []
    CT._emit_boundary(out, 0, 1, 0.5, 0.0, 0.1, chord,
                      np.array([0.0, 0.0]), np.ones(2), np.zeros(2),
                      np.zeros(2), np.zeros(2), z, "per_dim",
                      term=np.zeros(2), t_junc=np.zeros(2),
                      border_own=np.array(bo, dtype=float),
                      vertex_junc=np.zeros(2),
                      border_vec=np.array([vi, vj], dtype=float))
    return [r[3] for r in out]


def test_R2_chord_test_symmetric_no_orthogonal_false_fire():
    # crossing still passes both directions
    assert "border_ownership" in _emit((-1, 0), (1, 0), (-1.0, 0.0),
                                       (-1.0, 0.0))
    assert "border_ownership" in _emit((1, 0), (-1, 0), (-1.0, 0.0),
                                       (-1.0, 0.0))
    # orthogonal owner vectors: pre-fix ((p1>0.15) != (p2>0.15)) fired
    assert "border_ownership" not in _emit((0, 0), (1, 0), (1.0, 0.0),
                                           (0.0, 1.0))
    # same-side facing pairs (p1 = p2 = +1) reject under product form
    assert "border_ownership" not in _emit((0, 0), (1, 0), (1.0, 0.0),
                                           (-1.0, 0.0))


def test_R2_place_figure_weight_uniform_clip_and_abstain():
    fig = np.full((40, 40), 0.3)
    # over-unit projection clips to +/-1 (centroid is -x from the
    # place): vec (-1.8,0) -> proj +1.8 -> clip +1 ->
    # base = 0.75*0.3 + 0.25*1.0 = 0.475 (pre-fix unclipped: 0.575);
    # vec (+1.8,0) -> proj -1 -> base 0.75*0.3 = 0.225 (pre-fix 0.125)
    w = _place_figure_weight(fig, True, 25.0, 20.0, 6.0, 0.0,
                             border_own_vec=(-1.8, 0.0),
                             centroid=(20.0, 20.0))
    assert w == pytest.approx(0.475)
    w_neg = _place_figure_weight(fig, True, 25.0, 20.0, 6.0, 0.0,
                                 border_own_vec=(1.8, 0.0),
                                 centroid=(20.0, 20.0))
    assert w_neg == pytest.approx(0.225)
    # empty (off-frame) disk abstains 0.5, never fabricated 1.0
    w2 = _place_figure_weight(fig, True, -50.0, -50.0, 6.0, 0.0)
    assert w2 == pytest.approx(0.5)


def test_R2_placemap_serialization_roundtrip():
    pl = C.Place("p", "v", "o", "sample", (1.0, 2.0), (3.0, 4.0),
                 10.0, 0.0, 0.0, 0.0, 0.0, 3, 8)
    ro = C.PlaceReadouts(
        place_id="p",
        boundary=tuple(0.0 for _ in range(C.READOUT_DIMS["BOUNDARY"])),
        colour=tuple(0.0 for _ in range(C.READOUT_DIMS["COLOUR"])),
        surface=tuple(0.0 for _ in range(C.READOUT_DIMS["SURFACE"])),
        structure=tuple(0.0 for _ in range(C.READOUT_DIMS["STRUCTURE"])))
    pm = C.PlaceMap(view_id="v", object_id="o", centroid=(1.0, 2.0),
                    extent=40.0, support_radius=8.0, places=(pl,),
                    readouts=(ro,), colour_constancy="none",
                    frame_origin="objectness", frame_anisotropy=0.42,
                    border_uniform=True)
    back = C.PlaceMap.from_dict(pm.to_dict())
    assert back.frame_origin == "objectness"
    assert back.frame_anisotropy == pytest.approx(0.42)
    assert back.border_uniform is True
    d = pm.to_dict()
    for k in ("frame_origin", "frame_anisotropy", "border_uniform"):
        del d[k]
    legacy = C.PlaceMap.from_dict(d)
    assert legacy.frame_origin == ""
    assert legacy.frame_anisotropy == pytest.approx(-1.0)
    assert legacy.border_uniform is False


def test_R2_continuity_dist_extent_gapn_support(tmp_path):
    import cv2
    import channels_placemap.placemap as PM

    rng = np.random.default_rng(3)
    img = np.clip(rng.normal(128, 40, (96, 128, 3)), 0, 255).astype(np.uint8)
    p = str(tmp_path / "tex.png")
    cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    pm = PM.build_place_map(p, view_id="tex:r2", object_id="tex")
    geoms = CT.build_channel_geometries(pm, p)
    anch = {pl.place_id: np.asarray(pl.anchor, float) for pl in pm.places}
    checked = 0
    for g in geoms.values():
        for e in g.edges:
            ex = dict(e.extra)
            if "gap_n" not in ex:
                continue
            gap = float(np.linalg.norm(anch[e.a] - anch[e.b]))
            assert e.distance == pytest.approx(gap / pm.extent, rel=1e-9)
            assert ex["gap_n"] == pytest.approx(
                gap / pm.support_radius, rel=1e-9)
            checked += 1
            if checked >= 25:
                break
        if checked >= 25:
            break
    assert checked >= 25
