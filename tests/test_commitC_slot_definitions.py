"""Commit C pins (F11 SURFACE slots / feature_dims, F12 pooled chroma).

F11: SURFACE[26] is the true mean activity on the lum-only path too
(was tensor trace, starving the 0.05 fold-step gate: measured
pairwise |dAct|>0.05 firing fraction 0.000 pre-fix -> 0.82-0.86
post-fix on cat1, t5-t26).  Slots [25]/[27] retired from
feature_dims (one strength number written twice on the lum path).
F12: COLOUR[48:51] pools the Di Zenzo opponent tensor on BOTH fresh
and tracked builds; _nearest_dense_chroma deleted.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

import contracts.contracts as C
import channels_placemap.placemap_readouts as RO
from channels_placemap.placemap_readouts import _readouts_for


def _fields():
    h = w = 40
    yy, xx = np.mgrid[0:h, 0:w]
    grey = np.exp(-((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (2 * 6.0 ** 2))
    gy, gx = np.gradient(grey)
    A = 30.0 * np.tanh((xx - w / 2) / 3.0)
    B = 10.0 * np.tanh((yy - h / 2) / 3.0)
    gya, gxa = np.gradient(A)
    gyb, gxb = np.gradient(B)
    return grey, gx, gy, (gxa, gya, gxb, gyb), A, B


def _readout(act_value=0.3, with_nodes=False, with_chroma=True):
    grey, gx, gy, chroma, A, B = _fields()
    place = C.Place('p', 'v', 'o', 'sample', (20.0, 20.0), (20.0, 20.0),
                    40.0, 0.0, 0.0, 0.0, 0.0, 3, 8)
    nodes = []
    dense_pts = np.empty((0, 2))
    if with_nodes:
        nodes = [types.SimpleNamespace(
            x=20.0, y=20.0, activity=0.9, theta=0.3, coh=0.8,
            chroma=(0.0, 0.99), scale_index=0)]
        dense_pts = np.array([[20.0, 20.0]])
    kw = dict(place=place, grey=grey, grad_mag=np.hypot(gx, gy),
              L=grey * 100.0, A=A, B=B,
              act_map=np.full_like(grey, float(act_value)),
              g=types.SimpleNamespace(sigs={}), gids=[], nodes=nodes,
              graph_pts=np.empty((0, 2)), dense_pts=dense_pts,
              support_r=10.0, gx=gx, gy=gy)
    if with_chroma:
        kw["chroma_grad"] = chroma
    return _readouts_for(**kw)


def test_F11_lum_path_surface26_is_mean_activity_not_trace():
    r = _readout(act_value=0.3)
    #: pooled constant act_map -> every sector 0.3 -> mean 0.3
    assert r.surface[26] == pytest.approx(0.3, abs=1e-9)
    #: duplicates retained as metadata readings (sum to ~1)
    assert r.surface[25] + r.surface[27] == pytest.approx(1.0, abs=1e-9)


def test_F11_surface_meta_dims_retired_from_features():
    fd = C.feature_dims("SURFACE")
    assert 25 not in fd and 27 not in fd
    assert 26 in fd and 24 in fd and 28 in fd
    assert len(fd) == 31                                # 33 - 2 retired


def test_F12_pooled_chroma_both_paths_and_estimator_deleted():
    assert not hasattr(RO, "_nearest_dense_chroma")
    #: fresh path (dense bank present): pooled triple still wins --
    #: vertical chroma edge in A -> tangent along y -> (-1, ~0, coh)
    r = _readout(with_nodes=True)
    assert r.colour[48] < -0.3, r.colour[48:51]
    assert abs(r.colour[49]) < 0.3, r.colour[48:51]
    assert r.colour[50] > 0.3, r.colour[48:51]
    #: no chroma_grad -> absent sentinel (direct-caller fallback)
    r0 = _readout(with_chroma=False)
    assert list(r0.colour[48:51]) == [0.0, 0.0, 0.0]
