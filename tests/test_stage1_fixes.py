"""Stage 1 (N1/N2/N4/N7) targeted tests.

N1: the completion par-hard strip reads the SAME inside-definition
as growth (seed-connected deep enclosure under par_waive_connected),
so closing/fill cannot re-admit ridge pixels growth rejected.
N2: strong_typed_wall() reads the unsuppressed cause_raw/
strength_raw typing; the completion _wall cap includes
CAUSE_TEXTURE_ONLY.
N4: trim_prototype() falls back to the cold-kept-point median Lab
on a first pop (persist.lab is None).
N7: strength_norm is a parameter (cfg-sourced at call sites).
"""
import dataclasses
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from consensus.consensus import (CAUSE_MULTI, CAUSE_TEXTURE_ONLY,
                                 compute_boundary_layers)
import figure.figure as FF
from figure.figure import strong_typed_wall, trim_prototype

H, W = 96, 128


def _lab2rgb(L, A, B):
    lab8 = np.stack([np.clip(L * 2.55, 0, 255), np.clip(A + 128, 0, 255),
                     np.clip(B + 128, 0, 255)], axis=2).astype(np.uint8)
    return cv2.cvtColor(lab8, cv2.COLOR_Lab2RGB)


def _ring_scene():
    """Ring subject (r16-32) around a bg pocket; the top ring segment
    carries enc 0.95 but is NOT seed-connected to the pocket under
    connectivity (parallax ridge blocks it); pocket enc 0.95."""
    yy, xx = np.mgrid[0:H, 0:W]
    r2 = (xx - 64) ** 2 + (yy - 48) ** 2
    ring = (r2 <= 32 ** 2) & (r2 >= 16 ** 2)
    pocket = r2 < 16 ** 2
    topseg = ring & (yy < 30)
    rng = np.random.default_rng(3)
    L = np.where(ring, 60.0, 85.0) + rng.normal(0, 0.7, (H, W))
    A = np.where(ring, 12.0, -4.0) + rng.normal(0, 0.7, (H, W))
    B = np.where(ring, 18.0, -6.0) + rng.normal(0, 0.7, (H, W))
    img = _lab2rgb(L, A, B)
    layers = compute_boundary_layers(img)
    enc = np.full((H, W), 0.2, np.float32)
    enc[ring] = 0.5
    enc[topseg] = 0.95
    enc[pocket] = 0.95
    par = np.zeros((H, W))
    par[16:32, 63:66] = 0.6
    seeds = FF.seeds_from_points([(64.0, 72.0)], (H, W), radius=3)
    empty = np.zeros((H, W), bool)
    return img, layers, enc, par, seeds, empty


def test_n1_par_strip_connected_removes_ridge_px():
    img, layers, enc, par, seeds, empty = _ring_scene()
    ridge = np.zeros((H, W), bool)
    ridge[16:32, 63:66] = True

    def run(connected):
        return FF.build_figure(
            img, layers, seeds, parallax=par,
            cfg=FF.FigureConfig(parallax_hard=0.25,
                                par_waive_connected=connected,
                                close_radius=2, texture_coh_hi=1.1),
            enclosure=enc, parallax_eroded_mask=empty)

    reg_conn = run(True)
    reg_leg = run(False)
    assert not reg_conn.abstain_reason
    # Connected waiver: closing/fill must not re-admit ridge pixels
    # (the pocket's enc>0.85 no longer counts as "inside" for the
    # strip; only seed-connected deep enclosure does).
    assert int((reg_conn.mask & ridge).sum()) == 0
    # Legacy cfg (no deep-connected mask -> enc>0.85 inside): the
    # strip is inert on the pocket side and ridge px leak back in.
    assert int((reg_leg.mask & ridge).sum()) > 0


def _fake_layers(cause, strength, cause_raw=None, strength_raw=None):
    return SimpleNamespace(
        cause=np.asarray(cause), strength=np.asarray(strength, float),
        cause_raw=None if cause_raw is None else np.asarray(cause_raw),
        strength_raw=(None if strength_raw is None
                      else np.asarray(strength_raw, float)))


def test_n2_strong_typed_wall_reads_raw_typing():
    # Raw typing says TEXTURE_ONLY strong; suppressed typing demotes
    # to NONE weak. The helper must read the RAW evidence.
    lay = _fake_layers(cause=[[0]], strength=[[0.5]],
                       cause_raw=[[CAUSE_TEXTURE_ONLY]],
                       strength_raw=[[3.0]])
    assert bool(strong_typed_wall(lay)[0, 0])
    # MULTI below norm -> False; COLOUR_ONLY strong -> False (not a
    # typed wall by this helper's definition).
    lay = _fake_layers(cause=[[CAUSE_MULTI, 2]], strength=[[1.0, 5.0]])
    assert not strong_typed_wall(lay).any()
    # Fallback: no raw arrays -> cause/strength read directly.
    lay = _fake_layers(cause=[[CAUSE_TEXTURE_ONLY]], strength=[[2.5]])
    assert bool(strong_typed_wall(lay)[0, 0])


def test_n7_strength_norm_is_parameterised():
    lay = _fake_layers(cause=[[CAUSE_TEXTURE_ONLY]], strength=[[2.5]])
    assert bool(strong_typed_wall(lay, strength_norm=2.0)[0, 0])
    assert not bool(strong_typed_wall(lay, strength_norm=3.0)[0, 0])
    # The figure cfg carries the norm the runner/eval stamp uses.
    assert FF.FigureConfig().strength_norm == pytest.approx(2.0)


def _with_cause(layers, sel, cause_val, strength_val):
    c = layers.cause.copy()
    s = layers.strength.copy()
    cr = None if layers.cause_raw is None else layers.cause_raw.copy()
    sr = None if layers.strength_raw is None else layers.strength_raw.copy()
    c[sel] = cause_val
    s[sel] = strength_val
    if cr is not None:
        cr[sel] = cause_val
    if sr is not None:
        sr[sel] = strength_val
    return dataclasses.replace(layers, cause=c, strength=s,
                               cause_raw=cr, strength_raw=sr)


def test_n2_completion_wall_includes_texture_only():
    yy, xx = np.mgrid[0:H, 0:W]
    disc = (xx - 40) ** 2 + (yy - 48) ** 2 <= 18 ** 2
    slit = disc & (xx >= 50) & (yy >= 47) & (yy <= 49)
    subj = disc & ~slit
    rng = np.random.default_rng(3)
    L = np.where(subj, 60.0, 85.0) + rng.normal(0, 0.5, (H, W))
    A = np.where(subj, 12.0, -4.0) + rng.normal(0, 0.5, (H, W))
    B = np.where(subj, 18.0, -6.0) + rng.normal(0, 0.5, (H, W))
    img = _lab2rgb(L, A, B)
    layers = compute_boundary_layers(img)
    seeds = FF.seeds_from_points([(40.0, 48.0)], (H, W), radius=3)
    cfg = FF.FigureConfig(close_radius=2, texture_coh_hi=1.1)

    lay_tex = _with_cause(layers, slit, CAUSE_TEXTURE_ONLY, 3.0)
    lay_none = _with_cause(layers, slit, 0, 0.0)
    reg_tex = FF.build_figure(img, lay_tex, seeds, cfg=cfg)
    reg_none = FF.build_figure(img, lay_none, seeds, cfg=cfg)
    assert not reg_tex.abstain_reason and not reg_none.abstain_reason
    # Closing bridges the slit in both runs; the completion wall cap
    # removes the strong TEXTURE_ONLY additions near exterior bg.
    assert int((reg_none.mask & slit).sum()) > 0
    assert int((reg_tex.mask & slit).sum()) < int((reg_none.mask & slit).sum())


def test_n4_trim_prototype_fallback():
    persist = np.array([50.0, 10.0, -5.0])
    cold = np.array([60.0, 0.0, 0.0])
    assert np.allclose(trim_prototype(persist, cold), persist)
    # First pop: persist.lab is None -> cold median installs.
    assert np.allclose(trim_prototype(None, cold), cold)
    assert trim_prototype(None, None) is None
