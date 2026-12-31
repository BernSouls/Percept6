"""Commit E pins (F21 real ownership vectors + chord-geometry tests).

Threading: fragment record `normal` (owner = sign(signed)*normal)
-> v2 quantized slots [4]/[5] -> _graph_flags mean vector ->
Place.border_own_vec -> continuity chord test / _place_figure_weight
projection.  Canonical emitter geometry: border vertical x=0, figure
on the left (owner vector (-1,0) everywhere near the border).
Measured on cat1 f15 (fresh graph cache): 42% of places carry
|vec|>=0.15; border_ownership edges chord=108 vs scalar=3.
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


def _sig(q):
    return ("BorderOwnership",
            types.SimpleNamespace(class_="BORDER_OWNERSHIP", quantized=q))


def _q_signed(v, bins=8):
    v = max(-1.0, min(1.0, float(v)))
    return float(min(bins - 1, int(math.floor((v + 1.0) * 0.5 * bins))))


def test_F21_graph_flags_aggregates_owner_vector():
    # owner vector (-1, 0) at strength ~1: slots signed_dir mid-high,
    # nx bin for -1 (0), ny bin for 0 (4)
    q6 = (0.0, _q_signed(0.9), 0.0, _q_signed(0.9), _q_signed(-1.0),
          _q_signed(0.0))
    g = types.SimpleNamespace(sigs={7: _sig(q6)})
    fl = _graph_flags(g, [7], flag_mode="soft",
                      place_xy=(0.0, 0.0), support_r=10.0)
    vx, vy = fl["border_own_vec"]
    assert vx < -0.7 and abs(vy) < 0.2, fl["border_own_vec"]
    assert abs(fl["border_own"]) > 0.5          # legacy scalar kept
    # legacy 4-slot signature: vec absent -> (0,0), scalar unchanged
    g4 = types.SimpleNamespace(sigs={7: _sig(q6[:4])})
    fl4 = _graph_flags(g4, [7], flag_mode="soft",
                       place_xy=(0.0, 0.0), support_r=10.0)
    assert fl4["border_own_vec"] == (0.0, 0.0)
    assert fl4["border_own"] == pytest.approx(fl["border_own"])


def test_F21_place_vec_roundtrip_and_legacy_fallback():
    pl = C.Place('p', 'v', 'o', 'sample', (1.0, 2.0), (3.0, 4.0),
                 10.0, 0.0, 0.0, 0.0, 0.0, 3, 8,
                 border_own_vec=(-0.8, 0.1))
    assert C.Place.from_dict(pl.to_dict()).border_own_vec == \
        pytest.approx((-0.8, 0.1))
    d = pl.to_dict(); del d["border_own_vec"]
    assert C.Place.from_dict(d).border_own_vec == (0.0, 0.0)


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


V = (-1.0, 0.0)


def test_F21_chord_test_classifies_canonical_geometry():
    assert "border_ownership" in _emit((-1, 0), (1, 0), V, V)   # in->out
    assert "border_ownership" in _emit((1, 0), (-1, 0), V, V)   # out->in
    assert "border_ownership" not in _emit((-1, 0), (-1, 2), V, V)  # along in
    assert "border_ownership" not in _emit((1, 0), (1, 2), V, V)    # along out
    # scalar fallback when vectors absent (legacy maps unchanged):
    assert "border_ownership" in _emit((-1, 0), (-1, 2), (0.0, 0.0),
                                       (0.0, 0.0))


def test_F21_figure_weight_vector_projection():
    fig = np.zeros((40, 40))
    interior = np.zeros((40, 40))
    interior[:, :20] = 0.9
    interior[:, 20:] = 0.1
    kw = dict(interior_map=interior)
    # owner vec pointing toward centroid (left, -x) from x=25 (right of
    # centroid at 20,20): projection + -> boosts figure weight vs enc 0.1
    w_vec = _place_figure_weight(fig, False, 25.0, 20.0, 6.0, -0.9,
                                 border_own_vec=(-1.0, 0.0),
                                 centroid=(20.0, 20.0), **kw)
    w_scalar = _place_figure_weight(fig, False, 25.0, 20.0, 6.0, -0.9, **kw)
    assert w_vec > w_scalar
    # owner vec pointing AWAY from centroid (figure on the other side)
    # suppresses vs the scalar reading
    w_away = _place_figure_weight(fig, False, 25.0, 20.0, 6.0, 0.9,
                                  border_own_vec=(1.0, 0.0),
                                  centroid=(20.0, 20.0), **kw)
    w_scalar2 = _place_figure_weight(fig, False, 25.0, 20.0, 6.0, 0.9, **kw)
    assert w_away < w_scalar2


def test_F21_v2_emit_appends_owner_direction_slots():
    src = open("fixed_features/v2.py").read()
    assert "_sgn * float(_nrm[0])" in src and "_sgn * float(_nrm[1])" in src
    assert CT.BORDER_OWN_CHORD_TEST is True
