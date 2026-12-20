"""[v2.1] Targeted synthetic tests for the representation-hardening pass.

Every test here nails one verified audit bug:
  * bounded per-dim kernel (one outlier dim cannot collapse a channel),
  * physical scale floors for sparse/bounded readout slots,
  * real signed isophote curvature + flat-patch tangent gating,
  * STRUCTURE bilateral_symmetry on reflection-invariant dims only,
  * BOUNDARY: no duplicate symmetry_axis, geometry before endpoint flags,
    tight collinear, curvature sign (C vs S), corner_turn weight at 90 deg,
  * absolute step floors (uniform / tiny noise emits zero step kinds),
  * roughness floor, count=1 isotropy shrinkage, opponent deadband,
    part_offset decay at large gap_n.
No ETH-80 required.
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
from matching.m70 import retrieval as RT                           # noqa: E402


@pytest.fixture(autouse=True)
def _m70_on():
    old = bool(getattr(P, "MATCH_M70_ENABLED", False))
    P.MATCH_M70_ENABLED = True
    yield
    P.MATCH_M70_ENABLED = old


def _place(x=10.0, y=10.0, extent=100.0):
    return C.Place(place_id="v:p000", view_id="o/1:0", object_id="o/1",
                   landmark="sample", anchor=(x, y), centroid=(50.0, 50.0),
                   extent=extent, frame_angle=0.0, r_norm=0.0, theta=0.0,
                   curvature_norm=0.0, n_rings=3, n_sectors=8)


# --------------------------------------------- 1. bounded per-dim kernel
def test_single_outlier_dim_does_not_collapse_channel():
    z = np.zeros((2, C.READOUT_DIMS["BOUNDARY"]))
    z[1, 0] = 20.0                     # one huge z-difference in one dim
    per = CT._agr(z, 0, 1, 1.88, "per_dim")
    leg = CT._agr(z, 0, 1, 1.88, "legacy")
    assert per > 0.9                   # 27/28 dims agree exactly
    assert leg < 0.01
    #: same kernel in correspondence._score raw node and _place_feature
    za = {ch: np.zeros((1, C.READOUT_DIMS[ch])) for ch in CHANNELS}
    zb = {ch: np.zeros((1, C.READOUT_DIMS[ch])) for ch in CHANNELS}
    zb["COLOUR"][0, 0] = 20.0
    pf = COR._place_feature(0, 0, za, zb, "per_dim")
    expected = float(np.mean([
        CT.dim_agreement(za[ch][0], zb[ch][0],
                         C.READOUT_TEMPERATURE[ch], "per_dim")
        for ch in CHANNELS]))
    assert pf == pytest.approx(expected, abs=1e-12)
    assert pf > 0.9
    with pytest.raises(ValueError, match="kernel_mode"):
        COR.match_pair(None, None, kernel_mode="bogus")
    with pytest.raises(ValueError, match="kernel_mode"):
        CT.build_channel_geometries(None, "unused", kernel_mode="bogus")
    with pytest.raises(ValueError, match="kernel_mode"):
        RT.place_features(None, kernel_mode="bogus")
    #: legacy remains selectable and differs from the default
    z_small = np.zeros((2, C.READOUT_DIMS["STRUCTURE"]))
    z_small[1, 0] = 2.0
    assert CT.dim_agreement(z_small[0], z_small[1], 1.5, "per_dim") > \
        CT.dim_agreement(z_small[0], z_small[1], 1.5, "legacy")


def test_physical_scale_floors_are_installed_and_validated():
    for ch, dims in C.READOUT_SCALE_FLOORS.items():
        for slot, floor in dims.items():
            assert C.READOUT_SCALES[ch][slot] >= floor - 1e-12
    #: [v2.3 Block A] non-destructive floor: fitted values above the floor
    #: are KEPT (no longer overwritten with the floor).
    assert C.READOUT_SCALES["BOUNDARY"][24] == pytest.approx(0.4236)
    assert C.READOUT_SCALES["BOUNDARY"][25] == pytest.approx(0.2500)
    assert C.READOUT_SCALES["BOUNDARY"][30] == pytest.approx(0.3850)
    assert C.READOUT_SCALES["BOUNDARY"][26] == pytest.approx(0.50)
    assert C.READOUT_SCALES["SURFACE"][26] == pytest.approx(0.25)
    assert C.READOUT_SCALES["SURFACE"][30] == pytest.approx(69.78)
    assert C.READOUT_SCALES["STRUCTURE"][3] == pytest.approx(0.25)
    import m70_fit_readouts as FR
    import m70_patch_contracts as PC
    assert FR.SCALE_FLOORS == C.READOUT_SCALE_FLOORS
    assert PC.SCALE_FLOORS == C.READOUT_SCALE_FLOORS


# --------------------------------------------- 2. isophote curvature + gating
def test_isophote_curvature_distinguishes_curved_contour_and_flat_ramp():
    yy, xx = np.mgrid[0:65, 0:65].astype(np.float64)
    r = np.hypot(xx - 32.0, yy - 32.0)
    gy, gx = np.gradient(r)
    gxx = np.gradient(gx, axis=1)
    gyy = np.gradient(gy, axis=0)
    gxy = 0.5 * (np.gradient(gx, axis=0) + np.gradient(gy, axis=1))
    iy, ix = 32, 40                    # radius 8 on the x axis

    k_curve = PM.isophote_curvature(
        gx[iy, ix], gy[iy, ix], gxx[iy, ix], gxy[iy, ix], gyy[iy, ix],
        0.8, extent=1.0)
    assert abs(k_curve) > 0.05
    #: inverted concavity flips the sign
    k_inv = PM.isophote_curvature(
        -gx[iy, ix], -gy[iy, ix], -gxx[iy, ix], -gxy[iy, ix],
        -gyy[iy, ix], 0.8, extent=1.0)
    assert k_curve * k_inv < 0.0
    #: flat ramp: linear intensity -> zero curvature
    ramp = PM.isophote_curvature(1.0, 0.0, 0.0, 0.0, 0.0, 0.8, extent=1.0)
    assert ramp == 0.0
    #: coherence gate: flat/low-coherence patch makes no curvature claim
    assert PM.isophote_curvature(
        gx[iy, ix], gy[iy, ix], gxx[iy, ix], gxy[iy, ix], gyy[iy, ix],
        0.0, extent=1.0) == 0.0
    #: zero gradient also gated to 0.0
    assert PM.isophote_curvature(0.0, 0.0, 1.0, 0.0, 1.0, 0.9, extent=1.0) == 0.0


def test_flat_patch_emits_no_spurious_boundary_edges():
    z_bnd = np.zeros((2, C.READOUT_DIMS["BOUNDARY"]))
    out = []
    #: both tangents collide at pi/2 because gx = gy = 0; coh = 0 gates them
    CT._emit_boundary(out, 0, 1, 0.3, 0.0, 0.1, chord=0.0,
                      tang=np.array([math.pi / 2, math.pi / 2]),
                      coh=np.array([0.0, 0.0]),
                      corner=np.array([0.0, 0.0]),
                      junc=np.array([0.0, 0.0]),
                      curv=np.array([0.0, 0.0]), z_bnd=z_bnd)
    assert out == []
    #: with coherence, aligned tangents emit contour_collinear
    CT._emit_boundary(out, 0, 1, 0.3, 0.0, 0.1, chord=0.0,
                      tang=np.array([0.0, 0.0]),
                      coh=np.array([0.8, 0.6]),
                      corner=np.array([0.9, 0.0]),   # corner does NOT preempt
                      junc=np.array([0.0, 0.0]),
                      curv=np.array([0.0, 0.0]), z_bnd=z_bnd)
    assert out and out[0][3] == "contour_collinear"
    assert out[0][0] > 0.0


def test_collinear_requires_both_endpoints_aligned():
    z_bnd = np.zeros((2, C.READOUT_DIMS["BOUNDARY"]))
    out = []
    #: endpoint 0 aligned (cos^2 = 1), endpoint 1 at 65 deg -> cos^2 ~ 0.18
    #: -> sum 1.18 < 1.2 AND min < 0.25: must NOT be collinear
    t1 = math.radians(65.0)
    CT._emit_boundary(out, 0, 1, 0.3, 0.0, 0.1, chord=0.0,
                      tang=np.array([0.0, t1]),
                      coh=np.array([1.0, 1.0]),
                      corner=np.array([0.0, 0.0]),
                      junc=np.array([0.0, 0.0]),
                      curv=np.array([0.0, 0.0]), z_bnd=z_bnd)
    assert not out or out[0][3] != "contour_collinear"


def test_cocircular_curvature_sign_separates_c_and_s_curves():
    z_bnd = np.zeros((2, C.READOUT_DIMS["BOUNDARY"]))
    tang = np.array([0.0, 0.0])
    coh = np.array([1.0, 1.0])
    zero = np.array([0.0, 0.0])

    def emit(curv):
        out = []
        CT._emit_boundary(out, 0, 1, 0.3, 0.0, 0.1,
                          chord=math.pi / 2, tang=tang, coh=coh,
                          corner=zero, junc=zero, curv=np.asarray(curv),
                          z_bnd=z_bnd)
        assert out and out[0][3] == "contour_cocircular", out
        return out[0][0], dict(out[0][6])

    w_c, ex_c = emit([1.0, 2.0])       # same sign = C-curve
    w_s, ex_s = emit([1.0, -2.0])      # opposite sign = S-curve
    assert ex_c["curv_agree"] == 1.0 and ex_c["bend_sign"] == 1.0
    assert ex_s["curv_agree"] == 0.0 and ex_s["bend_sign"] == -1.0
    assert w_c > w_s
    w_flat, ex_flat = emit([0.0, 0.0])
    assert ex_flat["curv_agree"] == 0.5
    assert w_flat == pytest.approx(0.75 * w_c, rel=1e-6)


# --------------------------------------------- 3. bilateral symmetry
def test_bilateral_symmetry_fires_on_mirrored_points():
    #: [v2.2 refit-proof] express the synthetic z-differences as multiples of
    #: the FITTED STRUCTURE temperature instead of raw numbers tuned to one
    #: refit: the reflection-invariant slots (0, 3, 4) agree tightly
    #: (dz^2 = 0.2*T) while the (cos,sin) slots 1,2 negate for a mirrored
    #: pair (dz^2 = 5*T), so the full-channel agreement drops below 0.5 while
    #: the invariant-subset agreement stays ~0.82.
    T_struct = C.READOUT_TEMPERATURE["STRUCTURE"]
    z = np.zeros((2, C.READOUT_DIMS["STRUCTURE"]))
    base = np.array([0.3, 1.0, 0.5, 0.8, 0.4])
    other = base.copy()
    for k in (0, 3, 4):                # reflection-invariant: close
        other[k] = base[k] + math.sqrt(0.4 * T_struct)
    for k in (1, 2):                   # (cos, sin) negate under reflection
        other[k] = -base[k] - math.sqrt(10.0 * T_struct)
    z[0] = base
    z[1] = other
    #: full-channel agreement (old rule) is well below 0.5 while the
    #: reflection-invariant subset (0, 3, 4) agrees at ~0.67 >= 0.5.
    assert CT._agr(z, 0, 1, T_struct, "per_dim") < 0.45
    out = []
    CT._emit_structure(out, 0, 1, 0.3, 0.0, 0.1,
                       rs=np.array([0.5, 0.5]),
                       thetas=np.array([0.5, -0.5]),
                       z_str=z, kernel_mode="per_dim",
                       mirror_alpha=0.0)
    assert out and out[0][3] == "bilateral_symmetry"
    #: duplicate weak symmetry_axis is gone from BOUNDARY
    assert "symmetry_axis" not in CT.KINDS_BY_CHANNEL["BOUNDARY"]
    assert "symmetry_axis" not in CT.KIND_FAMILY


# --------------------------------------------- 4. geometry_only_weight
def test_geometry_only_weight_corner_turn_keeps_half_weight_at_90deg():
    def w(kind, extra):
        e = C.GeometryEdge(a="p0", b="p1", kind=kind, weight=0.9,
                           bearing=0.0, distance=0.1, extra=extra)
        return CT.geometry_only_weight(e)

    c90 = w("corner_turn", (("turn_rad", math.pi / 2), ("gap_n", 0.0)))
    assert c90 == pytest.approx(0.5, abs=1e-9)          # old value was 0.0
    col = w("contour_collinear", (("turn_rad", 0.0), ("gap_n", 0.0)))
    assert col == pytest.approx(1.0, abs=1e-9)
    col90 = w("contour_collinear", (("turn_rad", math.pi / 2), ("gap_n", 0.0)))
    assert col90 == pytest.approx(0.0, abs=1e-9)
    par = w("parallel_edge", (("sin_chord", 0.9), ("gap_n", 0.0)))
    assert par == pytest.approx(0.81, abs=1e-9)
    junc = w("junction_link", (("gap_n", 0.0),))
    assert junc == pytest.approx(0.7, abs=1e-9)
    sh = w("shading_continuity", (("normal_agree", 1.0), ("gap_n", 0.0)))
    assert sh == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------- 5. steps, roughness, isotropy
def test_uniform_tiny_noise_emits_zero_step_kinds():
    #: COLOUR: anchor Lab differs by ~0.001 -> smooth, never contrast_step
    out = []
    labs = np.array([[50.0, 10.0, 10.0], [50.001, 10.001, 10.0]])
    z_col = np.zeros((2, C.READOUT_DIMS["COLOUR"]))
    zmap = np.zeros((4, 4))
    thr = max(CT.COLOUR_STEP_MIN_LAB, 0.001)
    CT._emit_colour(out, 0, 1, 0.3, 0.0, 0.1,
                    anchors=[(1.0, 1.0), (1.0, 1.0)], labs=labs,
                    L_map=zmap, A_map=zmap, B_map=zmap,
                    z_col=z_col, thr_dE=thr)
    assert out and out[0][3] == "colour_smooth"
    #: SURFACE: tiny roughness/activity differences -> neither
    #: texture_boundary nor fold_step
    out = []
    z_srf = np.zeros((2, C.READOUT_DIMS["SURFACE"]))
    CT._emit_surface(out, 0, 1, 0.3, 0.0, 0.1, z_srf,
                     rough=np.array([0.10, 0.101]),
                     act=np.array([0.30, 0.301]),
                     near_th=np.array([0.0, 0.0]),
                     near_coh=np.array([1.0, 1.0]),
                     thr_rgh=max(CT.SURFACE_ROUGH_STEP_MIN, 0.001),
                     thr_acd=max(CT.SURFACE_ACT_STEP_MIN, 0.001))
    assert out and out[0][3] in ("shading_continuity",
                                 "texture_consistent")
    #: contrast_step carries split dL / d_chroma and a chroma share
    out = []
    labs2 = np.array([[50.0, 10.0, 10.0], [50.0, 30.0, 10.0]])
    CT._emit_colour(out, 0, 1, 0.3, 0.0, 0.1,
                    anchors=[(1.0, 1.0), (1.0, 1.0)], labs=labs2,
                    L_map=zmap, A_map=zmap, B_map=zmap,
                    z_col=z_col, thr_dE=CT.COLOUR_STEP_MIN_LAB)
    assert out and out[0][3] == "contrast_step"
    ex = dict(out[0][6])
    assert ex["d_l"] == pytest.approx(0.0, abs=1e-9)
    assert ex["d_chroma"] > 15.0
    assert ex["chroma_share"] > 0.99


def test_roughness_floor_and_count_one_isotropy_shrink():
    place = _place(x=10.0, y=10.0)
    grey = np.full((20, 20), 100.0)
    zero = np.zeros((20, 20))
    rng = np.random.default_rng(0)
    act = rng.uniform(0.0, 2e-5, size=(20, 20))       # tiny noisy activity
    node = SimpleNamespace(x=10.0, y=10.0, theta=0.0, coh=1.0,
                           activity=0.5)
    r = PM._readouts_for(
        place=place, grey=grey, grad_mag=zero, L=zero, A=zero, B=zero,
        act_map=act, g=SimpleNamespace(sigs={}), gids=[1, 2], nodes=[node],
        graph_pts=np.array([[10.0, 10.0], [11.0, 10.0]]),
        dense_pts=np.array([[10.0, 10.0]]), support_r=2.0)
    assert r.surface[24] < 0.01                        # was ~0.5 / 50
    #: count = 1 node: strength shrunk by 1/(1+3) -> isotropy = 0.75
    assert r.surface[25] == pytest.approx(0.75, abs=1e-9)


def test_opponent_deadband_and_part_offset_survival():
    #: near-zero opponent values -> neutral 0.5, not a hard sign mismatch
    a = {"d_opponent_a": 0.3, "d_opponent_b": 0.2}
    b = {"d_opponent_a": -0.3, "d_opponent_b": -0.2}
    assert COR._extra_agreement(a, b) == pytest.approx(0.5)
    big_a = {"d_opponent_a": 5.0, "d_opponent_b": 5.0}
    big_b = {"d_opponent_a": -5.0, "d_opponent_b": -5.0}
    assert COR._extra_agreement(big_a, big_b) == 0.0
    #: part_offset at gap_n = 5 survives W_MIN thanks to exp(-gap_n / 4)
    z = np.zeros((2, C.READOUT_DIMS["STRUCTURE"]))
    z[:] = 0.5
    out = []
    CT._emit_structure(out, 0, 1, 5.0, 0.0, 0.4,
                       rs=np.array([0.3, 0.6]),
                       thetas=np.array([0.0, 2.0]),
                       z_str=z, kernel_mode="per_dim")
    assert out and out[0][3] == "part_offset"
    assert out[0][0] >= CT.W_MIN
    assert out[0][0] == pytest.approx(math.exp(-5.0 / 4.0), rel=0.05)


def test_chamfer_distance_per_dim_kernel_and_legacy_selectable():
    rng = np.random.default_rng(3)
    q = rng.normal(size=(3, sum(C.READOUT_DIMS.values())))
    c = q.copy()
    per = RT.chamfer_distance(q, c, kernel_mode="per_dim")
    leg = RT.chamfer_distance(q, c, kernel_mode="legacy")
    assert per == pytest.approx(0.0, abs=1e-9)
    assert leg == pytest.approx(0.0, abs=1e-9)
    c_near = q + 0.05
    assert RT.chamfer_distance(q, c_near, kernel_mode="per_dim") > 0.0
    c_far = q.copy()
    c_far[:, 0] += 50.0                    # one outlier dim only
    per_far = RT.chamfer_distance(q, c_far, kernel_mode="per_dim")
    leg_far = RT.chamfer_distance(q, c_far, kernel_mode="legacy")
    assert per_far < leg_far               # per-dim is bounded
    with pytest.raises(ValueError, match="kernel_mode"):
        RT.chamfer_distance(q, c, kernel_mode="bogus")
