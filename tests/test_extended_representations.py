"""[Part 4 extended representations] append-only readout extensions:

- BOUNDARY 39 -> 58: chroma-only axial hist8 + log(E_chroma/E_lum) +
  weighted isophote-curvature moments + orientation entropy +
  2nd-harmonic tensor energy + signed normal polarity + normal
  textural phase (lag-1 autocorrelation + Gabor lambda=4/8).
- COLOUR 57 -> 60: inner-outer dL*, dchroma, chroma_share.
- STRUCTURE 7 -> 29: contour-tangent hist 3x4 + opponent (o1/o2)
  contour hists 4+4 + annulus valid fraction + annulus energy.

Old slots must stay bit-identical (append-only); gated/modular so the
extensions can be ablated on FIT splits.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import contracts.contracts as C
import channels_placemap.placemap as PM
from channels_placemap.placemap_readouts import _boundary_extended, _gabor_wavelengths, _readouts_for, _structure_extended


def _fields(h=41, w=41):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    grey = np.exp(-((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (2 * 6.0 ** 2))
    gy, gx = np.gradient(grey)
    gyy, gyx = np.gradient(gy)
    gxy, gxx = np.gradient(gx)
    A = 30.0 * np.tanh((xx - w / 2) / 3.0)
    B = 10.0 * np.tanh((yy - h / 2) / 3.0)
    gya, gxa = np.gradient(A)
    gyb, gxb = np.gradient(B)
    chroma = (gxa, gya, gxb, gyb)
    hess = (gxx, 0.5 * (gxy + gyx), gyy)
    return grey, gx, gy, chroma, hess, A, B


def _readout(with_ext=True):
    from types import SimpleNamespace
    grey, gx, gy, chroma, hess, A, B = _fields()
    place = C.Place('p', 'v', 'o', 'sample', (20.0, 20.0), (20.0, 20.0),
                    40.0, 0.0, 0.0, 0.0, 0.0, 3, 8)
    flat = np.zeros_like(grey)
    kw = dict(place=place, grey=grey, grad_mag=np.hypot(gx, gy),
              L=grey * 100.0, A=A, B=B, act_map=flat,
              g=SimpleNamespace(sigs={}), gids=[], nodes=[],
              graph_pts=np.empty((0, 2)), dense_pts=np.empty((0, 2)),
              support_r=10.0, gx=gx, gy=gy)
    if with_ext:
        kw.update(chroma_grad=chroma, hess=hess)
    return _readouts_for(**kw)


def test_append_only_old_slots_bit_identical():
    plain = _readout(with_ext=False)
    ext = _readout(with_ext=True)
    assert len(ext.boundary) == C.READOUT_DIMS["BOUNDARY"] == 58
    assert len(ext.colour) == C.READOUT_DIMS["COLOUR"] == 61  # [1D.5a]
    assert len(ext.structure) == C.READOUT_DIMS["STRUCTURE"] == 29
    assert ext.boundary[:39] == plain.boundary[:39]
    assert ext.colour[:48] == plain.colour[:48]
    assert ext.colour[51:57] == plain.colour[51:57]
    # [48:51] carved out: [Commit C/F12] the pooled chroma triple
    # reads chroma_grad, passed only on the ext path in this
    # synthetic (plain path has none -> (0,0,0) sentinel).  The
    # nearest-DenseNode estimator was deleted; pooled is the sole
    # path on fresh and tracked builds alike.
    assert ext.surface == plain.surface
    assert ext.structure[:7] == plain.structure[:7]
    # extended slots are live (not all zero on this scene)
    assert any(v != 0.0 for v in ext.boundary[39:47])
    assert all(np.isfinite(ext.boundary[39:]))
    assert all(np.isfinite(ext.colour[57:]))
    assert all(np.isfinite(ext.structure[7:]))


def test_chroma_only_vs_lum_only_edge():
    h = w = 31
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    # luminance-only edge: chroma fields zero
    grey = 1.0 / (1.0 + np.exp(-(xx - 15) / 1.5))
    gy, gx = np.gradient(grey)
    zero = np.zeros_like(grey)
    lum = _boundary_extended(gx, gy, grey, 15.0, 15.0, 10.0, 0.0,
                                chroma_grad=(zero, zero, zero, zero),
                                hess=None)
    # chroma-only edge: luminance flat, opponent o1 steps
    flat_grey = np.full_like(grey, 0.5)
    A = 40.0 / (1.0 + np.exp(-(xx - 15) / 1.5))
    gya, gxa = np.gradient(A)
    chr_ = _boundary_extended(zero, zero, flat_grey, 15.0, 15.0, 10.0,
                                 0.0, chroma_grad=(gxa, gya, zero, zero),
                                 hess=None)
    assert chr_[8] > lum[8] + 2.0          # log(E_chroma/E_lum) separates
    assert chr_[0:8].sum() == pytest.approx(1.0)
    assert lum[8] < -2.0


def test_curvature_circle_vs_straight_edge():
    grey, gx, gy, chroma, hess, A, B = _fields()
    circ = _boundary_extended(gx, gy, grey, 20.0, 20.0, 10.0, 0.0,
                                 chroma_grad=chroma, hess=hess)
    yy, xx = np.mgrid[0:41, 0:41].astype(np.float64)
    line = 1.0 / (1.0 + np.exp(-(xx - 20) / 1.5))
    gy2, gx2 = np.gradient(line)
    gyy, gyx = np.gradient(gy2)
    gxy, gxx = np.gradient(gx2)
    straight = _boundary_extended(gx2, gy2, line, 20.0, 20.0, 10.0, 0.0,
                                     chroma_grad=chroma,
                                     hess=(gxx, 0.5 * (gxy + gyx), gyy))
    # slots 9..12: mean|k|, std k, frac|k|>2, signed imbalance
    assert circ[9] > 0.5
    assert straight[9] < 0.2
    assert abs(circ[12]) > 0.5
    assert abs(straight[12]) < 0.5


def test_texture_phase_stripes_vs_ramp():
    h = w = 41
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    stripes = 0.5 + 0.5 * np.sin(2 * np.pi * xx / 8.0)
    gy, gx = np.gradient(stripes)
    out = _boundary_extended(gx, gy, stripes, 20.0, 20.0, 10.0, 0.0)
    # slots 16..18: lag-1 autocorr, Gabor lambda=4, lambda=8
    assert out[18] > 0.4
    assert out[18] > out[17]
    ramp = xx / 40.0
    gy2, gx2 = np.gradient(ramp)
    out2 = _boundary_extended(gx2, gy2, ramp, 20.0, 20.0, 10.0, 0.0)
    assert np.all(np.abs(out2[16:19]) < 0.05)


def test_chroma_share_material_vs_shadow():
    """Inner-outer (centre-surround) identity at readout scale: a
    material disk (chroma contrast, flat L) must give chroma_share
    near 1; a shadow disk (L contrast, flat chroma) near 0."""
    from types import SimpleNamespace
    h = w = 81
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    disk = (xx - 40) ** 2 + (yy - 40) ** 2 <= 18 ** 2
    place = C.Place('p', 'v', 'o', 'sample', (40.0, 40.0), (40.0, 40.0),
                    240.0, 0.0, 0.0, 0.0, 0.0, 3, 8)
    flat = np.zeros((h, w))

    def readout(L, A, B):
        return _readouts_for(
            place=place, grey=L / 100.0, grad_mag=flat, L=L, A=A, B=B,
            act_map=flat, g=SimpleNamespace(sigs={}), gids=[], nodes=[],
            graph_pts=np.empty((0, 2)), dense_pts=np.empty((0, 2)),
            support_r=30.0)

    mat = readout(np.full((h, w), 50.0),
                  np.where(disk, 40.0, 0.0), np.zeros((h, w)))
    shad = readout(np.where(disk, 80.0, 40.0),
                   np.zeros((h, w)), np.zeros((h, w)))
    # slots 57/58/59: dL (outer-inner, /100), dAB (/100), chroma_share
    assert mat.colour[58] > shad.colour[58]
    assert abs(shad.colour[57]) > abs(mat.colour[57])
    assert mat.colour[59] > 0.6
    assert shad.colour[59] < 0.4


def test_structure_extended_histograms_sum_to_one():
    grey, gx, gy, chroma, hess, A, B = _fields()
    loc = np.array([[20.0, 20.0], [24.0, 20.0], [16.0, 22.0], [20.0, 26.0]])
    radii = np.linalg.norm(loc - [20.0, 20.0], axis=1)
    out = _structure_extended(loc, radii, 20.0, 20.0, 10.0, 0.0,
                                 gx, gy, chroma, np.hypot(gx, gy), 1.0,
                                 grey.shape)
    assert out.shape == (22,)
    for ri in range(3):
        s = out[ri * 4:(ri + 1) * 4].sum()
        assert s == pytest.approx(1.0) or s == 0.0
    assert out[12:16].sum() == pytest.approx(1.0) or out[12:16].sum() == 0.0
    assert 0.0 < out[20] <= 1.0       # annulus valid fraction


# ---------------------------------------------- [1D.1] BOUNDARY fixes
def test_boundary_extended_coverage_abstention():
    # disk mostly off-frame (corner place): the module abstains
    # (all zeros) instead of measuring the image border.
    grey, gx, gy, chroma, hess, _A, _B = _fields()
    out = _boundary_extended(gx, gy, grey, 1.0, 1.0, 10.0, 0.0,
                                chroma_grad=chroma, hess=hess)
    assert np.all(out == 0.0)


def test_boundary_extended_valid_col_gates_chroma_slots():
    # valid_col all-False: chroma hist + log ratio abstain (zeros)
    # while luminance slots still compute.  Pre-[1D.1] there was no
    # validity input and the chroma hist was populated regardless.
    h = w = 31
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    grey = 1.0 / (1.0 + np.exp(-(xx - 15) / 1.5))
    gy, gx = np.gradient(grey)
    A = 40.0 / (1.0 + np.exp(-(xx - 15) / 1.5))
    gya, gxa = np.gradient(A)
    zero = np.zeros_like(grey)
    none_valid = np.zeros((h, w), dtype=bool)
    out = _boundary_extended(gx, gy, grey, 15.0, 15.0, 10.0, 0.0,
                                chroma_grad=(gxa, gya, zero, zero),
                                valid_col=none_valid)
    assert np.all(out[0:9] == 0.0)
    # luminance structure still measured (entropy slot populated)
    assert out[13] > 0.0


def test_boundary_extended_log_ratio_scale_invariant():
    # [1D.1] out[8] is a density log-ratio: scaling all gradient
    # fields must not move it (above the noise floor).  The old
    # absolute 1e-12 floor saturated the ratio at tiny energies.
    # [Commit F/F9] deliberate update: the ratio now ALSO carries
    # calibrated ABSOLUTE energy floors (both-sides-below -> abstain
    # 0.0), so the 1e-4 scaling (energy x1e-8, deep in the noise
    # floor) abstains by design; the invariance is pinned at 0.1x
    # scaling (base e_lum ~6e-3 -> scaled ~6e-5, above the floor).
    grey, gx, gy, chroma, hess, _A, _B = _fields()
    small = tuple(f * 0.1 for f in chroma)
    o_small = _boundary_extended(gx * 0.1, gy * 0.1, grey,
                                    20.0, 20.0, 10.0, 0.0,
                                    chroma_grad=small, hess=None)
    o_big = _boundary_extended(gx, gy, grey, 20.0, 20.0, 10.0, 0.0,
                                  chroma_grad=chroma, hess=None)
    assert o_small[8] == pytest.approx(o_big[8], abs=1e-6)


def test_boundary_extended_gabor_tied_to_support():
    # [1D.1] Gabor wavelengths scale with support_r: period-16
    # stripes under r=20 land in slot 18 (lambda = 0.8r = 16).
    # Fixed lambda=8 pre-fix could not see them.
    h = w = 61
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    stripes = 0.5 + 0.5 * np.sin(2 * np.pi * xx / 16.0)
    gy, gx = np.gradient(stripes)
    out = _boundary_extended(gx, gy, stripes, 30.0, 30.0, 20.0, 0.0)
    assert out[18] > 0.4
    assert out[18] > out[17]


# ---------------------------------------------- [1D.2] COLOUR fixes
def _centre_surround_readout(L, A, B, valid=None, valid_col=None):
    from types import SimpleNamespace
    h = w = 81
    flat = np.zeros((h, w))
    place = C.Place('p', 'v', 'o', 'sample', (40.0, 40.0), (40.0, 40.0),
                    240.0, 0.0, 0.0, 0.0, 0.0, 3, 8)
    return _readouts_for(
        place=place, grey=L / 100.0, grad_mag=flat, L=L, A=A, B=B,
        act_map=flat, g=SimpleNamespace(sigs={}), gids=[], nodes=[],
        graph_pts=np.empty((0, 2)), dense_pts=np.empty((0, 2)),
        support_r=30.0, valid=valid, valid_col=valid_col)


def test_colour_dab_is_vector_norm_hue_rotation_counts():
    # [1D.2] inner (A=40,B=0), outer (A=0,B=40): chroma MAGNITUDE is
    # 40 everywhere, so the old |mean(hypot) diff| gave dAB ~ 0.
    # The vector norm ||(0,40)-(40,0)|| = 56.6 must show up.
    h = w = 81
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    disk = (xx - 40) ** 2 + (yy - 40) ** 2 <= 18 ** 2
    L = np.full((h, w), 50.0)
    A = np.where(disk, 40.0, 0.0)
    B = np.where(disk, 0.0, 40.0)
    r = _centre_surround_readout(L, A, B)
    # vector norm 56.6/100 ideal; ring-1 sites sit on the disk edge
    # (bilinear bleed) -> ~0.28 realised, still >> the old
    # hypot-mean value (~0.06).
    assert r.colour[58] > 0.2
    assert r.colour[59] > 0.9          # pure material layout


def test_colour_centre_surround_gated_by_valid_col():
    # [1D.2] valid_col False over the inner disk: inner ring has no
    # valid sites -> slots 57..59 abstain (0.0) despite a strong
    # material contrast being present in the fields.
    h = w = 81
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    disk = (xx - 40) ** 2 + (yy - 40) ** 2 <= 18 ** 2
    L = np.full((h, w), 50.0)
    A = np.where(disk, 40.0, 0.0)
    B = np.zeros((h, w))
    vc = np.ones((h, w), dtype=bool)
    vc[disk] = False
    r = _centre_surround_readout(L, A, B, valid_col=vc)
    assert r.colour[57] == 0.0 and r.colour[58] == 0.0 and r.colour[59] == 0.0


# ---------------------------------------------- [1D.3] STRUCTURE fixes
def test_structure_extended_ring_landmark_floor():
    # [1D.3] ring 0 has only 2 landmarks -> abstains (zeros);
    # ring 1 has 5 -> histogram populated.  Pre-fix any nonzero
    # energy populated ring 0.
    grey, gx, gy, chroma, _h, _A, _B = _fields()
    loc = np.array([[22.0, 20.0], [18.0, 20.0],                     # ring 0
                    [25.0, 20.0], [15.0, 20.0], [20.0, 25.0],
                    [20.0, 15.0], [23.5, 23.5]])                    # ring 1
    radii = np.linalg.norm(loc - [20.0, 20.0], axis=1)
    out = _structure_extended(loc, radii, 20.0, 20.0, 10.0, 0.0,
                                 gx, gy, chroma, np.hypot(gx, gy), 1.0,
                                 grey.shape)
    assert out[0:4].sum() == 0.0
    assert out[4:8].sum() == pytest.approx(1.0)


def test_structure_extended_valid_col_gates_chroma_hists():
    # [1D.3] valid_col all-False -> opponent hists abstain even
    # though chroma gradients are strong at the landmarks.
    grey, gx, gy, chroma, _h, _A, _B = _fields()
    loc = np.array([[24.0, 20.0], [16.0, 20.0], [20.0, 24.0],
                    [20.0, 16.0], [23.0, 23.0]])
    radii = np.linalg.norm(loc - [20.0, 20.0], axis=1)
    vc = np.zeros(grey.shape, dtype=bool)
    out = _structure_extended(loc, radii, 20.0, 20.0, 10.0, 0.0,
                                 gx, gy, chroma, np.hypot(gx, gy), 1.0,
                                 grey.shape, valid_col=vc)
    assert np.all(out[12:20] == 0.0)


def test_structure_extended_annulus_valid_fraction_counts_valid():
    # [1D.3] out[20] = fraction of in-frame annulus pixels that are
    # VALID (left half invalid here -> ~0.5), not merely in-frame
    # (pre-fix value 1.0).
    grey, gx, gy, chroma, _h, _A, _B = _fields()
    valid = np.ones(grey.shape, dtype=bool)
    valid[:, :20] = False
    out = _structure_extended(None, None, 20.0, 20.0, 10.0, 0.0,
                                 gx, gy, chroma, np.hypot(gx, gy), 1.0,
                                 grey.shape, valid=valid)
    yy, xx = np.mgrid[0:41, 0:41]
    rho = np.hypot(xx - 20.0, yy - 20.0)
    ann = (rho > (2.0 / 3.0) * 10.0) & (rho <= 10.0)
    expect = float(valid[ann].mean())
    assert out[20] == pytest.approx(expect)
    assert out[20] < 0.6


def test_extended_slot_scale_floors():
    # [1D.4] every bounded extended slot carries its physical floor
    # and the effective scale respects it.  Regression: STRUCTURE
    # annulus-valid slot shipped at 0.20 < the 0.25 [0,1] floor.
    fl = C.READOUT_SCALE_FLOORS
    for slot in range(39, 47):
        assert fl["BOUNDARY"][slot] == pytest.approx(0.10)
    assert fl["BOUNDARY"][50] == pytest.approx(0.25)
    assert fl["BOUNDARY"][54] == pytest.approx(0.50)
    assert fl["COLOUR"][59] == pytest.approx(0.25)
    for slot in range(7, 27):
        assert fl["STRUCTURE"][slot] == pytest.approx(0.10)
    assert fl["STRUCTURE"][27] == pytest.approx(0.25)
    # effective scales respect floors everywhere (application below
    # the dict definition must have raised the 0.20 placeholder)
    assert C.READOUT_SCALES["STRUCTURE"][27] == pytest.approx(0.25)
    for ch, slots in fl.items():
        for slot, floor in slots.items():
            assert C.READOUT_SCALES[ch][slot] >= floor - 1e-12, (ch, slot)


def test_colour_edge_sided_contrast_slot60():
    # [1D.5a] a lateral Lab edge THROUGH the anchor (left A=0,
    # right A=40, flat L): centre-surround slots 57..59 see ~no
    # contrast (inner and outer rings both straddle the edge
    # symmetrically), but the edge-sided contrast across the
    # dominant gradient normal (x-axis here) must fire.
    from types import SimpleNamespace
    h = w = 81
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    flat = np.zeros((h, w))
    place = C.Place('p', 'v', 'o', 'sample', (40.0, 40.0), (40.0, 40.0),
                    240.0, 0.0, 0.0, 0.0, 0.0, 3, 8)
    L = np.full((h, w), 50.0)
    A = np.where(xx > 40, 40.0, 0.0)
    B = np.zeros((h, w))
    grey = 1.0 / (1.0 + np.exp(-(xx - 40) / 1.5))
    gy, gx = np.gradient(grey)
    r = _readouts_for(
        place=place, grey=grey, grad_mag=np.hypot(gx, gy), L=L, A=A, B=B,
        act_map=flat, g=SimpleNamespace(sigs={}), gids=[], nodes=[],
        graph_pts=np.empty((0, 2)), dense_pts=np.empty((0, 2)),
        support_r=30.0, gx=gx, gy=gy)
    assert len(r.colour) == 61
    assert r.colour[60] > 0.2
    # flat control: no gradient -> incoherent tensor -> abstain 0.0
    r0 = _readouts_for(
        place=place, grey=np.full((h, w), 0.5), grad_mag=flat, L=L,
        A=A, B=B, act_map=flat, g=SimpleNamespace(sigs={}), gids=[],
        nodes=[], graph_pts=np.empty((0, 2)), dense_pts=np.empty((0, 2)),
        support_r=30.0, gx=np.zeros((h, w)), gy=np.zeros((h, w)))
    assert r0.colour[60] == 0.0


def test_structure_annulus_valid_fraction_through_readouts_for():
    # [S2.2-1] STRUCTURE[27] must reflect the 2-D valid map threaded
    # through _readouts_for (a 1-D landmark mask once shadowed the
    # `valid` parameter, silently forcing the bounds-only fallback),
    # and its denominator is the FULL geometric annulus (off-frame
    # truncation lowers coverage; no in-frame-only mean).
    from types import SimpleNamespace
    h = w = 81
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    flat = np.zeros((h, w))
    grey = 1.0 / (1.0 + np.exp(-(xx - 40) / 1.5))
    gy, gx = np.gradient(grey)

    def _ro(anchor, valid):
        place = C.Place('p', 'v', 'o', 'sample', anchor, anchor,
                        240.0, 0.0, 0.0, 0.0, 0.0, 3, 8)
        return _readouts_for(
            place=place, grey=grey, grad_mag=np.hypot(gx, gy),
            L=grey * 100.0, A=flat, B=flat, act_map=flat,
            g=SimpleNamespace(sigs={}), gids=[], nodes=[],
            graph_pts=np.empty((0, 2)), dense_pts=np.empty((0, 2)),
            support_r=30.0, gx=gx, gy=gy, valid=valid)

    # (a) shadowed half-annulus inside frame: coverage ~= 0.5, NOT 1.0
    # (pre-fix bounds fallback reported in_frame/annulus == 1.0 here)
    shadow = xx <= 40.0
    r = _ro((40.0, 40.0), shadow)
    assert 0.35 < r.structure[27] < 0.65, r.structure[27]
    # fully valid interior annulus: exact coverage 1.0
    r_full = _ro((40.0, 40.0), np.ones((h, w), dtype=bool))
    assert r_full.structure[27] == 1.0
    # (b) corner place, all-valid: off-frame annulus pixels count
    # against coverage (in-frame-only mean would flatter this to 1.0)
    r_corner = _ro((3.0, 3.0), np.ones((h, w), dtype=bool))
    assert 0.05 < r_corner.structure[27] < 0.6, r_corner.structure[27]


def test_gabor_wavelengths_scale_below_r10():
    # [S2.2-5] wavelengths tie to support_r smoothly below r=10
    # (Nyquist floor 2px only); the former 4/8px floors pinned both
    # at fixed periods for all r<=10.  r=10/r=20 values unchanged.
    assert _gabor_wavelengths(10.0) == (4.0, 8.0)
    assert _gabor_wavelengths(20.0) == (8.0, 16.0)
    _l6 = _gabor_wavelengths(6.0)
    _l12 = _gabor_wavelengths(12.0)
    assert _l6 == pytest.approx((2.4, 4.8))
    assert _l12 == pytest.approx((4.8, 9.6))
    assert _gabor_wavelengths(6.0)[1] < _gabor_wavelengths(12.0)[1]
    assert _gabor_wavelengths(2.0) == (2.0, 2.0)  # Nyquist floor


def test_boundary_log_ratio_matched_logopp_units():
    # [S2.2-6] out[8] compares log-opponent gradient energy to
    # log-luminance gradient energy in the SAME dimensionless
    # units (v3 vec[17] formulation): equal energies -> ratio ~0,
    # pure chroma -> +clip, pure lum -> -clip.  The legacy Lab/100
    # energy carried an arbitrary 1e-4 factor (log-offset -9.2).
    h = w = 41
    grey = np.zeros((h, w))
    zeros = np.zeros((h, w))
    chroma_none = (zeros, zeros, zeros, zeros)

    def _run(lum, lo):
        gx = np.full((h, w), lum)
        logopp = tuple(np.full((h, w), lo) for _ in range(4))
        return _boundary_extended(
            gx, gx.copy(), grey, 20.0, 20.0, 10.0, 0.0,
            chroma_grad=chroma_none, logopp_grad=logopp)[8]

    # e_lum = 2*0.1^2 = 0.02; e_chr = 4*(0.1/sqrt(2))^2 = 0.02 -> 0
    assert abs(_run(0.1, 0.1 / np.sqrt(2.0))) < 0.05
    # pure chroma / pure luminance saturate to opposite clips
    assert _run(0.0, 0.2) > 3.0
    assert _run(0.2, 0.0) < -3.0


def test_colour_slot60_isoluminant_edge_fires():
    # [S2.2-7] slot 60's split normal comes from the pooled Di
    # Zenzo tensor (lum + log-opponent chroma): a pure isoluminant
    # red|blue edge (zero luminance gradient) must still orient
    # the split and report the Lab vector contrast.  The former
    # luminance-only tensor abstained (trace ~ 0) on such edges.
    from types import SimpleNamespace
    h = w = 81
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    flat = np.zeros((h, w))
    place = C.Place('p', 'v', 'o', 'sample', (40.0, 40.0), (40.0, 40.0),
                    240.0, 0.0, 0.0, 0.0, 0.0, 3, 8)
    L = np.full((h, w), 50.0)                    # isoluminant: L const
    A = np.where(xx > 40, 40.0, -40.0)           # pure chroma step
    B = np.zeros((h, w))
    grey = np.full((h, w), 0.5)
    gyA, gxA = np.gradient(A)
    gyB, gxB = np.gradient(B)
    r = _readouts_for(
        place=place, grey=grey, grad_mag=flat, L=L, A=A, B=B,
        act_map=flat, g=SimpleNamespace(sigs={}), gids=[], nodes=[],
        graph_pts=np.empty((0, 2)), dense_pts=np.empty((0, 2)),
        support_r=30.0, gx=flat, gy=flat,
        chroma_grad=(gxA, gyA, gxB, gyB),
        logopp_grad=(gxA, gyA, gxB, gyB))
    assert len(r.colour) == 61
    assert r.colour[60] > 0.2, r.colour[60]
    # flat control through the same fields still abstains
    r0 = _readouts_for(
        place=place, grey=grey, grad_mag=flat, L=L,
        A=np.zeros((h, w)), B=B, act_map=flat,
        g=SimpleNamespace(sigs={}), gids=[], nodes=[],
        graph_pts=np.empty((0, 2)), dense_pts=np.empty((0, 2)),
        support_r=30.0, gx=flat, gy=flat,
        chroma_grad=(flat, flat, flat, flat),
        logopp_grad=(flat, flat, flat, flat))
    assert r0.colour[60] == 0.0


def test_colour_slot60_lab_fallback_scaled():
    # [S2.2-16] slot 60's Di Zenzo tensor fallback (Lab A/B gradients
    # when logopp_grad is absent) must be rescaled by 1/100 into the
    # Lab/100 convention: unscaled Lab gradients (~100x log-opponent
    # scale) swamped the log-luminance term by ~1000x and rotated
    # the split normal onto any strong chroma-gradient direction,
    # measuring contrast across the wrong axis.
    from types import SimpleNamespace
    h = w = 81
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    flat = np.zeros((h, w))
    place = C.Place('p', 'v', 'o', 'sample', (40.0, 40.0), (40.0, 40.0),
                    240.0, 0.0, 0.0, 0.0, 0.0, 3, 8)
    # luminance ramp with normal along x (log-gradients threaded)
    L = 20.0 + 60.0 / (1.0 + np.exp(-(xx - 40.0) / 3.0))
    gyL, gxL = np.gradient(np.log(np.maximum(L, 1e-6)))
    B = np.where(xx > 40, 20.0, -20.0)          # contrast ACROSS x
    A = np.where((yy >= 38) & (yy <= 40), 25.0, 0.0)  # strong y-gradients
    grey = L / 100.0
    gyA, gxA = np.gradient(A)
    gyB, gxB = np.gradient(B)
    r = _readouts_for(
        place=place, grey=grey, grad_mag=flat, L=L, A=A, B=B,
        act_map=flat, g=SimpleNamespace(sigs={}), gids=[], nodes=[],
        graph_pts=np.empty((0, 2)), dense_pts=np.empty((0, 2)),
        support_r=30.0, gx=gxL, gy=gyL,
        chroma_grad=(gxA, gyA, gxB, gyB),
        logopp_grad=None)
    # split follows the luminance normal (x): ||d(A,B)||/100 ~= 0.4;
    # unscaled, the A-stripe y-gradients rotate the normal to y and
    # the readout collapses to ~0.04.
    assert r.colour[60] > 0.2, r.colour[60]


def test_colour_axial_triple_fires_zero_gabor():
    # [S2.2-5] COLOUR[48:51] (nearest dense chroma-edge axial triple,
    # rotated into the place frame) is the (0,0,0) absent sentinel in
    # every zero-Gabor tracked map because tracked views carry no
    # DenseNodes -- 100% zero on 13/13 X-ray z4 tags while live in
    # full builds.  With an empty dense bank the triple now falls
    # back to the pooled Di Zenzo tensor of the Lab-opponent
    # gradients (bank convention: edge-tangent aligned, verified
    # against full builds, median axial dot +0.67 on matched places).
    from types import SimpleNamespace
    h = w = 81
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    flat = np.zeros((h, w))
    place = C.Place('p', 'v', 'o', 'sample', (40.0, 40.0), (40.0, 40.0),
                    240.0, 0.0, 0.0, 0.0, 0.0, 3, 8)
    L = np.full((h, w), 50.0)
    A = np.where(xx > 40, 40.0, -40.0)           # vertical chroma edge
    B = np.zeros((h, w))
    grey = np.full((h, w), 0.5)
    gyA, gxA = np.gradient(A)
    gyB, gxB = np.gradient(B)
    r = _readouts_for(
        place=place, grey=grey, grad_mag=flat, L=L, A=A, B=B,
        act_map=flat, g=SimpleNamespace(sigs={}), gids=[], nodes=[],
        graph_pts=np.empty((0, 2)), dense_pts=np.empty((0, 2)),
        support_r=30.0, gx=flat, gy=flat,
        chroma_grad=(gxA, gyA, gxB, gyB),
        logopp_grad=(gxA, gyA, gxB, gyB))
    # tangent along y => axial angle pi/2 => (cos pi, sin pi) = (-1, 0)
    assert r.colour[48] < -0.5, r.colour[48:51]
    assert abs(r.colour[49]) < 0.2, r.colour[48:51]
    assert r.colour[50] > 0.5, r.colour[48:51]
    # flat control: no chroma gradient energy -> absent sentinel
    r0 = _readouts_for(
        place=place, grey=grey, grad_mag=flat, L=L,
        A=np.zeros((h, w)), B=B, act_map=flat,
        g=SimpleNamespace(sigs={}), gids=[], nodes=[],
        graph_pts=np.empty((0, 2)), dense_pts=np.empty((0, 2)),
        support_r=30.0, gx=flat, gy=flat,
        chroma_grad=(flat, flat, flat, flat),
        logopp_grad=(flat, flat, flat, flat))
    assert list(r0.colour[48:51]) == [0.0, 0.0, 0.0]
    # [Commit C/F12] dense bank present: the pooled estimator is
    # now the SOLE path -- the nearest-node triple (old legacy:
    # (cos 0.6, sin 0.6, 0.4) from chroma=(0.3, 0.4)) is gone; the
    # same vertical chroma edge pools to (-1, 0, ~1) as above.
    node = SimpleNamespace(x=40.0, y=40.0, chroma=(0.3, 0.4),
                           theta=0.0, coh=0.0)
    r1 = _readouts_for(
        place=place, grey=grey, grad_mag=flat, L=L, A=A, B=B,
        act_map=flat, g=SimpleNamespace(sigs={}), gids=[],
        nodes=[node], graph_pts=np.empty((0, 2)),
        dense_pts=np.array([[40.0, 40.0]]),
        support_r=30.0, gx=flat, gy=flat,
        chroma_grad=(gxA, gyA, gxB, gyB),
        logopp_grad=(gxA, gyA, gxB, gyB))
    assert r1.colour[48] < -0.5 and abs(r1.colour[49]) < 0.2, r1.colour[48:51]
    assert r1.colour[50] > 0.5, r1.colour[48:51]


def test_pooled_chroma_orientation_gates_invalid_sites():
    # [S2.2-17] the zero-Gabor COLOUR[48:51] fallback pools only over
    # valid sites (bilinear valid_col >= 0.5, the audit-8 landmark
    # rule): a chroma edge inside invalid (clipped/shadow) territory
    # abstains with the (0,0,0) sentinel instead of reporting an
    # orientation measured on unmeasurable pixels.  valid_col=None
    # keeps the legacy ungated pooling.
    from types import SimpleNamespace
    h = w = 81
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    flat = np.zeros((h, w))
    place = C.Place('p', 'v', 'o', 'sample', (40.0, 40.0), (40.0, 40.0),
                    240.0, 0.0, 0.0, 0.0, 0.0, 3, 8)
    L = np.full((h, w), 50.0)
    A = np.where(xx > 40, 40.0, -40.0)
    B = np.zeros((h, w))
    grey = np.full((h, w), 0.5)
    gyA, gxA = np.gradient(A)
    gyB, gxB = np.gradient(B)

    def _run(vc):
        kw = dict(place=place, grey=grey, grad_mag=flat, L=L, A=A, B=B,
                  act_map=flat, g=SimpleNamespace(sigs={}), gids=[],
                  nodes=[], graph_pts=np.empty((0, 2)),
                  dense_pts=np.empty((0, 2)), support_r=30.0,
                  gx=flat, gy=flat, chroma_grad=(gxA, gyA, gxB, gyB),
                  logopp_grad=(gxA, gyA, gxB, gyB))
        if vc is not None:
            kw["valid_col"] = vc
        return _readouts_for(**kw)

    assert list(_run(None).colour[48:51]) != [0.0, 0.0, 0.0]      # legacy
    assert list(_run(np.ones((h, w), bool)).colour[48:51]) != [0.0, 0.0, 0.0]
    assert list(_run(np.zeros((h, w), bool)).colour[48:51]) == [0.0, 0.0, 0.0]


def test_structure_lum_hist_gates_by_valid():
    # [S2.2-8] luminance tangent landmarks gate by `valid` just as
    # opponent hists gate by valid_col: shadow-half landmarks
    # (gx tangents) must not enter the bins; only the valid half
    # (gy tangents -> bin 0) counts.  Pre-fix both halves voted.
    h = w = 81
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    gx = np.where(xx < 40, 1.0, 0.0)
    gy = np.where(xx >= 40, 1.0, 0.0)
    valid = xx >= 40
    pts = []
    for _y in (24.0, 32.0, 40.0, 48.0, 56.0):
        for _x in (24.0, 32.0, 40.0, 48.0, 56.0):
            pts.append((_x, _y))
    loc = np.array(pts)
    radii = np.linalg.norm(loc - np.array([40.0, 40.0]), axis=1)
    out = _structure_extended(
        loc, radii, 40.0, 40.0, 24.0, 0.0, gx, gy, None, None, 240.0,
        (h, w), valid=valid)
    hist_all = out[0:12].reshape(3, 4).sum(axis=0)
    # valid half: gy tangents -> tang~0 -> bin 0 dominates;
    # shadow half (bin 2) must be ~absent
    assert hist_all[0] > 0.6, hist_all
    assert hist_all[2] < 0.05, hist_all
