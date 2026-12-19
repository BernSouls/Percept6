"""[v2.1 Batch B] Synthetic tests for the perceptual upgrades.

Covers: junction type split (T occlusion vs Y/L/ARROW 3D vertex), edge
reciprocity flag, coarse low-frequency colour dims (L* mean / contrast /
coarse chroma), smooth frame_angle blend across r_norm = 0.12, and the
updated contract round-trip/dims. No ETH-80 required.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P                                             # noqa: E402
from matching.m70 import CHANNELS, contracts as C                  # noqa: E402
from matching.m70 import continuity as CT                          # noqa: E402
from matching.m70 import correspondence as COR                     # noqa: E402
from matching.m70 import placemap as PM                            # noqa: E402


@pytest.fixture(autouse=True)
def _m70_on():
    old = bool(getattr(P, "MATCH_M70_ENABLED", False))
    P.MATCH_M70_ENABLED = True
    yield
    P.MATCH_M70_ENABLED = old


def _place(x=10.0, y=10.0):
    return C.Place(place_id="v:p000", view_id="o/1:0", object_id="o/1",
                   landmark="sample", anchor=(x, y), centroid=(50.0, 50.0),
                   extent=100.0, frame_angle=0.0, r_norm=0.0, theta=0.0,
                   curvature_norm=0.0, n_rings=3, n_sectors=8)


def test_v21_contract_dims_and_roundtrip():
    assert C.READOUT_DIMS == {"BOUNDARY": 39, "COLOUR": 57,
                              "SURFACE": 33, "STRUCTURE": 5}
    r = C.PlaceReadouts(place_id="p",
                        boundary=tuple(0.1 for _ in range(39)),
                        colour=tuple(0.1 for _ in range(57)),
                        surface=tuple(0.1 for _ in range(33)),
                        structure=tuple(0.1 for _ in range(5)))
    assert C.PlaceReadouts.from_dict(r.to_dict()) == r
    import m70_fit_readouts as FR
    import m70_patch_contracts as PC
    assert FR.SCALE_FLOORS == C.READOUT_SCALE_FLOORS
    assert PC.SCALE_FLOORS == C.READOUT_SCALE_FLOORS
    assert set(FR.SCALE_FLOORS) == set(C.CHANNELS)
    #: readouts refit dims agree with the contract
    src = (ROOT / "work" / "tools" / "m70_fit_readouts.py").read_text(
        encoding="utf-8")
    assert '"BOUNDARY": 39, "COLOUR": 57' in src


def test_colour_anchor_lab_slice_excludes_coarse_dims():
    assert CT._COLOUR_ANCHOR == slice(51, 54)
    assert CT._COLOUR_ANCHOR.stop <= 54
    r = C.PlaceReadouts(place_id="p",
                        boundary=tuple(0.0 for _ in range(39)),
                        colour=tuple(float(i) for i in range(57)),
                        surface=tuple(0.0 for _ in range(30)),
                        structure=tuple(0.0 for _ in range(5)))
    assert r.colour[CT._COLOUR_ANCHOR] == (51.0, 52.0, 53.0)
    assert r.colour[54:57] == (54.0, 55.0, 56.0)


def test_junction_type_split_distinguishes_T_from_3d_vertices():
    #: real graph sigs: s[0] = Detection.k carries the subtype (lenses/v2.py
    #: writes "T", "Y", "L", "Arrow", "Corner"), s[1].class_ stays
    #: "JUNCTION" (or "CORNER" for CornerLens).
    entries = [
        ("T", "JUNCTION"), ("Y", "JUNCTION"), ("L", "JUNCTION"),
        ("Arrow", "JUNCTION"), ("Corner", "JUNCTION"),
        ("Corner", "CORNER"), ("BORDER_OWNERSHIP", "BORDER_OWNERSHIP"),
    ]
    sigs = {}
    for k, (kind, cls) in enumerate(entries, 1):
        sigs[k] = (kind, SimpleNamespace(class_=cls,
                                         quantized=(0.0, 7.0, 0.0, 7.0)))
    g = SimpleNamespace(sigs=sigs)
    flags = PM._graph_flags(g, list(range(1, 8)))
    import math
    assert flags["t_junction"] == pytest.approx(1.0 - math.exp(-1.0))
    assert flags["vertex_junction"] == pytest.approx(1.0 - math.exp(-3.0))
    #: backward-compatible counts: JunctionLens k="Corner" stays a junction,
    #: CornerLens class_="CORNER" is the corner family.
    assert flags["junction"] == pytest.approx(1.0 - math.exp(-5.0))
    assert flags["corner"] == pytest.approx(1.0 - math.exp(-1.0))
    assert flags["termination"] == 0.0
    #: synthetic fallback: generic k + subtype in class_ still works
    g2 = SimpleNamespace(sigs={
        1: ("JUNCTION", SimpleNamespace(class_="T", quantized=())),
        2: ("JUNCTION", SimpleNamespace(class_="ARROW", quantized=())),
    })
    f2 = PM._graph_flags(g2, [1, 2])
    assert f2["t_junction"] == pytest.approx(1.0 - math.exp(-1.0))
    assert f2["vertex_junction"] == pytest.approx(1.0 - math.exp(-1.0))
    #: wired into BOUNDARY readout slots 28/29
    place = _place()
    zero = np.zeros((20, 20))
    r = PM._readouts_for(
        place=place, grey=np.full((20, 20), 100.0), grad_mag=zero,
        L=zero, A=zero, B=zero, act_map=None, g=g, gids=list(range(1, 8)),
        nodes=[], graph_pts=np.tile([10.0, 10.0], (7, 1)),
        dense_pts=np.zeros((0, 2)), support_r=2.0)
    assert len(r.boundary) == 39
    assert r.boundary[28] == pytest.approx(1.0 - math.exp(-1.0))
    assert r.boundary[29] == pytest.approx(1.0 - math.exp(-3.0))


def test_bend_sign_zero_is_neutral_not_c_curve():
    assert COR._extra_agreement({"bend_sign": 0.0},
                                {"bend_sign": -1.0}) == pytest.approx(0.5)
    assert COR._extra_agreement({"bend_sign": 0.0},
                                {"bend_sign": 1.0}) == pytest.approx(0.5)
    assert COR._extra_agreement({"bend_sign": -1.0},
                                {"bend_sign": 1.0}) == 0.0
    assert COR._extra_agreement({"bend_sign": 1.0},
                                {"bend_sign": 1.0}) == pytest.approx(1.0)


def test_comb_geometric_mean_vetoes_one_collapsed_channel():
    scores = [1.0, 1.0, 1.0, 1e-6]
    geo = COR._geometric_mean(scores)
    assert geo < float(np.mean(scores))
    assert geo == pytest.approx(1e-6 ** 0.25, rel=1e-5)
    #: real per-dim agreement of a collapsed channel drives comb down
    a = np.zeros(5)
    b = np.full(5, 100.0)
    collapsed = COR.dim_agreement(a, b, 1.0, "per_dim")
    assert collapsed < 1e-5
    assert COR._geometric_mean([1.0, 1.0, 1.0, collapsed]) < 0.2


def test_edge_reciprocity_cue_is_soft_in_extra_agreement():
    #: matching reciprocal flags -> 1.0; mismatch is soft, never a hard 0.0
    assert COR._extra_agreement({"reciprocal": 1.0},
                                {"reciprocal": 1.0}) == pytest.approx(1.0)
    both0 = COR._extra_agreement({"reciprocal": 0.0},
                                 {"reciprocal": 0.0})
    assert both0 == pytest.approx(1.0)
    mismatch = COR._extra_agreement({"reciprocal": 1.0},
                                    {"reciprocal": 0.0})
    assert 0.0 < mismatch < 0.6
    #: one-sided key is skipped (neutral) like every other extra key
    assert COR._extra_agreement({"reciprocal": 1.0}, {}) == 0.0  # keyless side
    #: builder writes extra["reciprocal"] for every edge (verified E2E Part A)


def test_coarse_colour_dims_are_written_for_low_frequency_stability():
    place = _place()
    grey = np.full((20, 20), 100.0)
    zero = np.zeros((20, 20))
    #: smooth linear L* ramp across the patch + constant chroma
    L = np.tile(np.linspace(40.0, 80.0, 20)[None, :], (20, 1))
    A = np.full((20, 20), 10.0)
    B = np.full((20, 20), 5.0)
    r = PM._readouts_for(
        place=place, grey=grey, grad_mag=zero, L=L, A=A, B=B,
        act_map=None, g=SimpleNamespace(sigs={}), gids=[],
        nodes=[], graph_pts=np.zeros((0, 2)),
        dense_pts=np.zeros((0, 2)), support_r=2.0)
    assert len(r.colour) == 57
    assert r.colour[54] > 0.0                   # coarse L* mean
    assert r.colour[55] > 0.0                   # coarse L* contrast (ramp)
    assert r.colour[56] == pytest.approx(
        float(np.hypot(10.0, 5.0)), abs=1e-6)   # coarse chroma mean
    #: without coarse maps (fallback) the dims are still finite
    r2 = PM._readouts_for(
        place=place, grey=grey, grad_mag=zero, L=L, A=A, B=B,
        act_map=None, g=SimpleNamespace(sigs={}), gids=[],
        nodes=[], graph_pts=np.zeros((0, 2)),
        dense_pts=np.zeros((0, 2)), support_r=2.0)
    assert all(math.isfinite(v) for v in r2.colour[54:57])


def test_frame_angle_blend_has_no_180_degree_jump_at_r_norm_012():
    #: polarity opposite to the radial axis (pi away): old hard switch at
    #: r_norm = 0.12 flipped the frame by 180 degrees.
    def frame(rn):
        return PM._directed_frame(10.0, 5.0, 5.0, 5.0, r_norm=rn,
                                  polarity=math.pi, coherence=0.8)

    a = frame(0.119)
    b = frame(0.121)
    diff = abs((b - a + math.pi) % (2 * math.pi) - math.pi)
    assert diff < 0.1                          # old jump would be ~pi
    #: exact polarity at/below the low end, exact radial above the high end
    assert frame(0.05) == pytest.approx(math.pi)
    assert frame(0.30) == pytest.approx(0.0)
    #: monotone path between them
    vals = [frame(rn) for rn in np.linspace(0.06, 0.24, 19)]
    assert all(vals[i] >= vals[i + 1] - 1e-9 for i in range(len(vals) - 1))
    #: low coherence ignores polarity entirely (radial)
    assert PM._directed_frame(10.0, 5.0, 5.0, 5.0, r_norm=0.15,
                              polarity=math.pi, coherence=0.1) == \
        pytest.approx(0.0)
