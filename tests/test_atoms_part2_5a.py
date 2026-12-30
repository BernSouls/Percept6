"""Learned Atoms Part 2.5a: FIT artifacts, raw-curve gates, split
hygiene, invariance gate (sim_inv), and Arm B vs Arm A floor.

All synthetic (no video decoding): hand-built V3Blocks for unit
gates, a seeded smooth-texture image for the numeric invariance
gate (0.5x linear exposure, 30deg rotation, dir_valid anchors) and
the Arm B (L_c^raw) vs Arm A (v2 calibration) TPR@1%FPR comparison.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
from scipy import ndimage

import mechanisms.learned_atoms.fit_artifacts as FA
import mechanisms.learned_atoms.tracks as tracks
import mechanisms.learned_atoms.v3_basis as V3
import mechanisms.channels_placemap.placemap as PM
from mechanisms.channels_placemap.placemap_readouts import smoothed_grey_grad
from mechanisms.channels_placemap.placemap_v2_precompute import _rgb_to_lab, _view_precompute
from mechanisms.similarity_scoring.calibration import fit_evidence
from mechanisms.contracts.contracts import Place
from mechanisms.channels_placemap.continuity import dim_agreement
from mechanisms.fixed_features.filters import linear_grey, srgb_to_linear

R = 24.0
SZ = 224


# ------------------------------------------------------------- synthetic
def _lin_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x,
                    1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def _make_img(seed=7):
    r = np.random.default_rng(seed)
    chans = []
    for _ in range(3):
        f = ndimage.gaussian_filter(r.standard_normal((SZ, SZ)), 3.5)
        chans.append(0.52 + 0.13 * (f / f.std()))
    img = np.stack(chans, -1)
    img[36:84, 70:150] = [0.72, 0.34, 0.34]
    img[130:176, 36:104] = [0.30, 0.55, 0.78]
    yy, xx = np.mgrid[0:SZ, 0:SZ]
    img[((xx - 160) ** 2 + (yy - 164) ** 2) < 30 ** 2] = [0.78, 0.68, 0.30]
    return np.clip(img, 0.22, 0.82)


def _u8(imgf):
    return np.round(np.clip(imgf, 0, 1) * 255).astype(np.uint8)


def _precompute(imgf):
    u8 = _u8(imgf)
    grey, _s, _x, _y, grad_mag = smoothed_grey_grad(u8, R)
    pre = _view_precompute(grey, u8, R)
    L, A, B = _rgb_to_lab(u8)
    return pre, grey, grad_mag, L, A, B, u8


def _rotate(imgf, deg):
    th = np.deg2rad(deg)
    c = np.array([(SZ - 1) / 2.0, (SZ - 1) / 2.0])  # (y, x)
    co, si = np.cos(th), np.sin(th)
    M = np.array([[co, si], [-si, co]])             # in (y, x) coords
    Minv = M.T
    off = c - Minv @ c
    out = np.stack([ndimage.affine_transform(
        imgf[..., k], Minv, offset=off, order=3, mode="nearest")
        for k in range(3)], -1)
    return out, M, c


def _fwd_anchor(a, M, c):
    v = np.array([a[1], a[0]]) - c
    w = M @ v + c
    return (float(w[1]), float(w[0]))


def _dir_valid_anchors(pre):
    out = []
    for y in range(32, SZ - 32, 5):
        for x in range(32, SZ - 32, 5):
            b = V3.extract_forms(pre, (float(x), float(y)), R)[
                "BOUNDARY-full"]
            if b.dir_valid and b.coherence > 0.3:
                out.append((float(x), float(y)))
    return out


def _block(form, vec, mask=None, dir_valid=True):
    dim = V3.FORM_DIMS[form]
    if mask is None:
        mask = (True,) * dim
    return V3.V3Block(vec=tuple(float(v) for v in vec), valid=any(mask),
                      valid_mask=tuple(mask), dir_valid=dir_valid,
                      coherence=0.5)


_FIXTURE = {}


def _fixture():
    if not _FIXTURE:
        img = _make_img()
        pre, grey, gm, L, A, B, u8 = _precompute(img)
        anchors = _dir_valid_anchors(pre)
        _FIXTURE.update(img=img, pre=pre, grey=grey, grad_mag=gm, L=L,
                        A=A, B=B, u8=u8, anchors=anchors)
    return _FIXTURE


# ------------------------------------------------------------ unit gates
def test_compute_globals_mean_spread_and_floor():
    b1 = _block("COLOUR", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])  # [1D.5] 8 dims
    b2 = _block("COLOUR", [3.0, 2.0, 5.0, 4.0, 7.0, 6.0, 8.0, 8.0],
                mask=(True, True, False, True, True, True, True, True))
    mean, spread = FA.compute_globals({"COLOUR": [b1, b2]})
    assert mean["COLOUR"] == (2.0, 2.0, 3.0, 4.0, 6.0, 6.0, 7.5, 8.0)
    assert spread["COLOUR"][0] == pytest.approx(np.sqrt(2.0))
    # constant dims are floored relative to |mean|
    assert spread["COLOUR"][1] == pytest.approx(1e-3 * 3.0)
    # unseen form: documented neutral fallback
    assert mean["SURFACE"] == (0.0,) * 12  # [1D.5]
    assert spread["SURFACE"] == (1.0,) * 12
    with pytest.raises(ValueError):
        FA.compute_globals({}, patch_mask=1)


def test_raw_distance_mask_overlap_and_value():
    a = _block("COLOUR", [0.0] * 8)  # [1D.5] 8 dims
    b = _block("COLOUR", [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    g = (1.0,) * 8
    # bounded kernel: mean(1 - exp(-dz2/Tk)), Tk=1 -> 2 dims at dz2=1
    want = 2.0 * (1.0 - np.exp(-1.0)) / 8.0
    assert FA.raw_distance(a, b, g, 3) == pytest.approx(want)
    assert FA.raw_distance(a, a, g, 3) == 0.0
    # one catastrophically wrong dim caps at 1/ndims (bounded kernel)
    far = _block("COLOUR", [100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert FA.raw_distance(a, far, g, 3) == pytest.approx(1.0 / 8.0)
    # overlap below min_dims abstains
    c = _block("COLOUR", [1.0] * 8, mask=(True, True, False, False,
                                          False, False, False, False))
    assert FA.raw_distance(a, c, g, 3) is None
    assert FA.raw_distance(a, c, g, 2) == pytest.approx(
        1.0 - np.exp(-1.0))
    with pytest.raises(ValueError):
        FA.raw_distance(a, b, (1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0), 3)


def test_fit_kernel_temperature_bisection():
    rows = [[1.0, 2.0]] * 50 + [[0.5, 1.5]] * 50
    Tk = FA.fit_kernel_temperature(rows)
    got = float(np.mean([np.mean(np.exp(-np.array(r) / Tk)) for r in rows]))
    assert got == pytest.approx(np.exp(-1.0), abs=1e-9)
    assert FA.fit_kernel_temperature([]) == 1.0
    assert FA.fit_kernel_temperature([[0.0, 0.0]]) == 1.0


def test_fit_temperature_bisection():
    ds = [1.0] * 50 + [2.0] * 50
    T = FA.fit_temperature(ds)
    got = float(np.mean(np.exp(-np.array(ds) / T)))
    assert got == pytest.approx(np.exp(-1.0), abs=1e-9)
    assert FA.fit_temperature([]) == 1.0
    assert FA.fit_temperature([0.0, 0.0]) == 1.0


def _objs(n, tag):
    return [("%s:%d" % (tag, i), "%s:%d" % (tag, i)) for i in range(n)]


def test_fit_form_curve_gate_and_neutral_abstain():
    T = 1.0
    dp = lambda n: list(np.linspace(0.05, 0.20, n))
    dn = lambda n: list(np.linspace(1.5, 2.5, n))
    short_p = FA.fit_form_curve("COLOUR", dp(199), _objs(199, "s"),
                                dn(300), _objs(300, "t"), T)
    assert short_p is None                       # <200 positives
    short_n = FA.fit_form_curve("COLOUR", dp(300), _objs(300, "s"),
                                dn(199), _objs(199, "t"), T)
    assert short_n is None                       # <200 negatives
    curve = FA.fit_form_curve("COLOUR", dp(250), _objs(250, "s"),
                              dn(250), _objs(250, "t"), T)
    assert curve is not None
    assert curve.chance == 0.0                   # frozen zero-signal
    assert float(curve.score(FA.sim_cal(0.1, T))) > float(
        curve.score(FA.sim_cal(2.0, T)))
    # single distinct object -> calibrator neutral -> abstain
    same = [("one:1", "one:1")] * 250
    assert FA.fit_form_curve("COLOUR", dp(250), same,
                             dn(250), same, T) is None
    # abstained (None) distances do not count toward the gate
    mixed = FA.fit_form_curve("COLOUR", dp(200) + [None] * 60,
                              _objs(260, "s"), dn(250),
                              _objs(250, "t"), T)
    assert mixed is not None and int(sum(mixed.n_same)) == 200


# ------------------------------------------------------------ split guards
def _pair(session, group, pid=1):
    return tracks.PairRecord(
        session_id=session, instance_group=group, point_id=pid,
        frame_a=0, frame_b=8, x_a=10.0, y_a=10.0, x_b=12.0, y_b=10.0,
        radius=22.0, is_grid=False, kind="harris",
        channels=("BOUNDARY",), step_fb_err=0.1,
        affine_keyframe_fb_err=0.2, geometric_change=True,
        photometric_change=False, photo_delta=0.0,
        use_for_identity=group is not None, use_for_view_spread=True)


def test_split_isolation_and_unlabelled_guards():
    metas = [("s1", "catA"), ("s2", "catA"), ("s3", "catB"),
             ("s4", "catC"), ("lab", None)]
    sm = tracks.assign_splits(metas, smoke_sessions=("s4",))
    assert sm["s1"] == sm["s2"]                  # group never spans
    assert sm["lab"] == "fit"                    # unlabelled fit-only
    assert sm["s4"] != "test"                    # smoke never test
    ok = [_pair("s1", "catA"), _pair("s2", "catA", 2)]
    tracks.assert_split_hygiene(ok, sm, smoke_sessions=("s4",))
    with pytest.raises(AssertionError):
        tracks.assert_split_hygiene([_pair("lab", None)], {"lab": "dev"})
    base = _pair("lab", None)
    bad = tracks.PairRecord(**{**base.__dict__,
                               "use_for_identity": True})
    with pytest.raises(AssertionError):
        tracks.assert_split_hygiene([bad], {"lab": "fit"})
    with pytest.raises(AssertionError):
        tracks.assert_split_hygiene([_pair("s4", "catC")], {"s4": "test"},
                                    smoke_sessions=("s4",))
    split_span = [_pair("s1", "catA"), _pair("s3", "catA", 2)]
    with pytest.raises(AssertionError):
        tracks.assert_split_hygiene(split_span,
                                    {"s1": "fit", "s3": "dev"})


def test_artifact_roundtrip_and_guards(tmp_path):
    art = FA.AtomsFit(
        basis_version=V3.BASIS_VERSION, mode="raw-only",
        global_mean={f: (0.0,) * V3.FORM_DIMS[f] for f in FA.FORMS},
        global_spread={f: (1.0,) * V3.FORM_DIMS[f] for f in FA.FORMS},
                    temperature_v3={f: 1.5 for f in FA.FORMS},
        kernel_temperature={f: 0.7 for f in FA.FORMS},
        min_dims=dict(V3.MIN_DIMS),
        curves_raw={f: None for f in FA.FORMS},
        split_map={"s1": "fit"})
    p = tmp_path / "fit.json"
    art.save(p)
    back = FA.AtomsFit.load(p)
    assert back.global_spread == art.global_spread
    assert back.temperature_v3 == art.temperature_v3
    assert back.kernel_temperature == art.kernel_temperature
    assert back.curves_raw == art.curves_raw
    blank = {f: _block(f, [0.0] * V3.FORM_DIMS[f]) for f in FA.FORMS}
    #: [1C.1] un-curved forms fall back to neutral 0.0 (valid score,
    #: not abstention); distance abstention still returns None.
    assert art.score("COLOUR", blank, blank) == 0.0
    assert art.score2("COLOUR", blank, blank) == (0.0, 0.0)
    assert art.similarity_inv("COLOUR", blank, blank) == 1.0
    with pytest.raises(ValueError):
        art.score("COLOUR", blank, blank, fg_mask=1)
    with pytest.raises(ValueError):
        FA.AtomsFit(basis_version=V3.BASIS_VERSION, mode="raw-only",
                    global_mean=art.global_mean,
                    global_spread={f: (0.0,) * V3.FORM_DIMS[f]
                                   for f in FA.FORMS},
                    temperature_v3=art.temperature_v3,
                    kernel_temperature=art.kernel_temperature,
                    min_dims=art.min_dims, curves_raw=art.curves_raw)


# --------------------------------------------------------- invariance gate
def test_invariance_gate_exposure_and_rotation():
    fx = _fixture()
    cands = fx["anchors"]
    assert len(cands) >= 64, len(cands)
    anchors = cands[:: max(1, len(cands) // 64)][:64]
    pre, grey = fx["pre"], fx["grey"]
    blocks = [V3.extract_forms(pre, a, R) for a in anchors]
    by_form = {f: [b[f] for b in blocks] for f in FA.FORMS}
    mean, spread = FA.compute_globals(by_form)
    n = len(anchors)
    temps, kts = {}, {}
    for f in FA.FORMS:
        dzs, ds = [], []
        for i in range(n):
            j = (i + 17) % n
            z = FA.dz2_vector(blocks[i][f], blocks[j][f], spread[f],
                              V3.MIN_DIMS[f])
            if z is not None:
                dzs.append(z)
        kts[f] = FA.fit_kernel_temperature(dzs)
        ds = [FA.kernel_distance(z, kts[f]) for z in dzs]
        temps[f] = FA.fit_temperature(ds)
    art = FA.AtomsFit(basis_version=V3.BASIS_VERSION, mode="raw-only",
                      global_mean=mean, global_spread=spread,
                      temperature_v3=temps, kernel_temperature=kts,
                      min_dims=dict(V3.MIN_DIMS),
                      curves_raw={f: None for f in FA.FORMS})
    # 0.5x exposure in LINEAR light (sensor photons halved)
    grey_e = grey * 0.5
    rgb_e = _lin_to_srgb(srgb_to_linear(np.clip(fx["img"], 0, 1)) * 0.5)
    pre_e = _view_precompute(grey_e, rgb_e, R)
    # [S2.2-3] per-dim exposure invariance on COLOUR centre-surround
    # dims directly (not only the aggregate sim above): vec[6] (dAB,
    # per-ring _denom units) and vec[7] (log-luminance contrast)
    # must not move under 0.5x linear exposure.  Raw-dL* vec[7]
    # scaled ~s^(1/3) and failed this by O(1) absolute.
    _v6, _v6e, _v7, _v7e = [], [], [], []
    for _a in anchors:
        _b0 = V3.extract_forms(pre, _a, R)["COLOUR"]
        _b1 = V3.extract_forms(pre_e, _a, R)["COLOUR"]
        if (_b0.valid and _b1.valid and _b0.valid_mask[6]
                and _b1.valid_mask[6] and _b0.valid_mask[7]
                and _b1.valid_mask[7]):
            _v6.append(_b0.vec[6]); _v6e.append(_b1.vec[6])
            _v7.append(_b0.vec[7]); _v7e.append(_b1.vec[7])
    assert len(_v6) >= 20, len(_v6)
    _v6 = np.array(_v6); _v6e = np.array(_v6e)
    _v7 = np.array(_v7); _v7e = np.array(_v7e)
    assert float(np.median(np.abs(_v7e - _v7))) < 0.02, (
        "COLOUR vec[7] exposure drift %g" % float(
            np.median(np.abs(_v7e - _v7))))
    assert float(np.median(np.abs(_v6e - _v6))) < (
        0.02 * (1.0 + float(np.median(np.abs(_v6))))), (
        "COLOUR vec[6] exposure drift %g" % float(
            np.median(np.abs(_v6e - _v6))))
    # 30deg rotation (spline), anchors mapped forward
    img_r, M, c = _rotate(fx["img"], 30.0)
    pre_r = _precompute(img_r)[0]
    anchors_r = [_fwd_anchor(a, M, c) for a in anchors]

    breakdown = []
    for label, pre2, anch2 in (("exposure0.5", pre_e, anchors),
                               ("rot30", pre_r, anchors_r)):
        for f in FA.FORMS:
            sims, ds = [], []
            for a0, a1, b0 in zip(anchors, anch2, blocks):
                b1 = V3.extract_forms(pre2, a1, R)[f]
                d = FA.raw_distance(b0[f], b1, spread[f], V3.MIN_DIMS[f],
                                    kts[f])
                if d is not None:
                    ds.append(d)
                    sims.append(FA.sim_inv(d, temps[f]))
            med = float(np.median(sims)) if sims else 0.0
            breakdown.append("%s/%s n=%d med_d=%.5f T=%.3f med_sim=%.3f"
                             % (label, f, len(sims),
                                float(np.median(ds)) if ds else -1,
                                temps[f], med))
            assert len(sims) >= 20, (label, f, len(sims))
            # [Part 2B1] LAYOUT-ax aligns to the luminance-only pooled
            # angle (chroma can no longer rotate it); on near-isotropic
            # synthetic texture that estimate is noisier than the old
            # mixed-tensor angle, costing ~0.04 median sim at rot30.
            # Pin ax at 0.90, everything else at the original 0.95.
            _thr = 0.90 if f == "LAYOUT-ax" else 0.95
            assert med >= _thr, "%s form %s median sim_inv %.3f\n%s" % (
                label, f, med, "\n".join(breakdown))
    print("\n".join(breakdown))


# [Part 3] Arm A (placemap v2 readouts) deleted with the v2
# descriptor; its floor-comparison test went with it.  Arm B (atoms
# v3 basis) is the surviving descriptor.

def test_flat_patch_colour_pair_level_abstain():
    # [Audit C5] a flat patch is a valid single measurement, but a
    # PAIR of achromatic patches abstains (distance ~0 to every
    # flat patch); achromatic-vs-chromatic is scored as mismatch.
    flat = np.full((SZ, SZ, 3), 0.45)
    orange = np.full((SZ, SZ, 3), 0.45)
    orange[76:148, 76:148] = [0.72, 0.34, 0.34]   # neutral frame, orange centre
    # [Part 2B3] frame-level constancy: a FRAME-filling orange would
    # be (wrongly, but by-design) read as illuminant; the realistic
    # case is a chromatic patch in a neutral scene.
    bf = V3.extract_forms(_precompute(flat)[0], (112.0, 112.0),
                          R)["COLOUR"]
    bo = V3.extract_forms(_precompute(orange)[0], (112.0, 112.0),
                          R)["COLOUR"]
    assert bf.valid is True and bf.chroma_mean < V3.COLOUR_CHROMA_FLOOR
    assert bo.chroma_mean >= V3.COLOUR_CHROMA_FLOOR
    assert FA.dz2_vector(bf, bf, [1.0] * V3.FORM_DIMS["COLOUR"], 4) is None
    assert FA.dz2_vector(bf, bo, [1.0] * V3.FORM_DIMS["COLOUR"], 4) is not None


def test_textured_patch_layout_valid_small_radius():
    # [Audit B2] a textured 128px patch at radius 8 keeps a valid
    # LAYOUT block (valid-disk-pixel coverage, not 8x64 cells which
    # a 201px disk can never fill).  [Audit C7] the anchor must also
    # have a coherent pooled orientation, so scan deterministically
    # for one and assert existence (pre-C2 NO anchor qualified).
    img = _make_img()
    pre = _precompute(img)[0]
    found = None
    for y in range(40, 190, 10):
        for x in range(40, 190, 10):
            b = V3.extract_forms(pre, (float(x), float(y)),
                                 8.0)["LAYOUT-pol"]
            if b.valid:
                found = b
                break
        if found is not None:
            break
    assert found is not None and found.valid is True



def test_boundary_collapsed_survives_partial_occlusion():
    # [1A.3] outer ring mostly out of frame -> full histogram gated,
    # but the collapsed per-ring mean must stay valid and score.
    img = _make_img()
    pre = _precompute(img)[0]
    printable = V3.extract_forms(pre, (8.0, 8.0), 20.0)
    coll = printable["BOUNDARY-collapsed"]
    assert coll.valid_mask[0] is True            # inner ring measured
    dz2 = FA.dz2_vector(coll, coll,
                        np.ones(V3.FORM_DIMS["BOUNDARY-collapsed"]),
                        V3.MIN_DIMS["BOUNDARY-collapsed"])
    assert dz2 is not None and len(dz2) >= 1

def test_blob_layout_abstains_low_coherence():
    # [Audit C7 + Part 1.1] a radially symmetric blob has ~0 pooled
    # coherence: LAYOUT-pol must abstain (no aligning sectors to a
    # meaningless axis), while LAYOUT-ax - the designed fallback -
    # stays VALID on its rotation-invariant centre-outer dim with
    # all orientation-aligned sector dims masked off.  (0920e13
    # gated ax on the same _dir_ok as pol, starving the fallback.)
    yy, xx = np.mgrid[0:SZ, 0:SZ]
    r2 = (xx - 112.0) ** 2 + (yy - 112.0) ** 2
    blob = np.stack([0.3 + 0.45 * np.exp(-r2 / (2 * 18.0 ** 2))] * 3, -1)
    pre = _precompute(np.clip(blob, 0, 1))[0]
    forms = V3.extract_forms(pre, (112.0, 112.0), 24.0)
    pol, ax = forms["LAYOUT-pol"], forms["LAYOUT-ax"]
    assert pol.valid is False
    assert ax.valid is True
    assert ax.valid_mask[:16] == (False,) * 16     # sectors masked [1D.5]
    assert ax.valid_mask[16] is True               # centre-outer kept
    assert V3.select_layout_form(pol, pol) == "LAYOUT-ax"
    #: [1A.3 + 1D.5] the fallback must actually SCORE: pairwise
    #: distance is non-None (MIN_DIMS["LAYOUT-ax"] == 1), not merely
    #: block.valid.  Identical blocks -> dz2 == [0, 0] (centre-outer
    #: + log-contrast dims).
    dz2 = FA.dz2_vector(ax, ax, np.ones(V3.FORM_DIMS["LAYOUT-ax"]),
                        V3.MIN_DIMS["LAYOUT-ax"])
    assert dz2 is not None and len(dz2) == 2 and dz2[0] == pytest.approx(0.0)


def test_old_artifact_schema_raises(tmp_path):
    # [Audit C4] pre-bump artifacts (v1 schema / missing kernel
    # temperatures / old basis) fail loud on load, never silently.
    import json as _json
    art = FA.AtomsFit(
        basis_version=V3.BASIS_VERSION, mode="raw-only",
        global_mean={f: (0.0,) * V3.FORM_DIMS[f] for f in FA.FORMS},
        global_spread={f: (1.0,) * V3.FORM_DIMS[f] for f in FA.FORMS},
        temperature_v3={f: 1.5 for f in FA.FORMS},
        kernel_temperature={f: 0.7 for f in FA.FORMS},
        min_dims=dict(V3.MIN_DIMS),
        curves_raw={f: None for f in FA.FORMS})
    p = tmp_path / "fit.json"
    art.save(p)
    good = _json.loads(p.read_text())
    assert FA.AtomsFit.from_dict(good).kernel_temperature["COLOUR"] == 0.7
    old_schema = dict(good, schema="atoms-fit-v1")
    with pytest.raises(ValueError):
        FA.AtomsFit.from_dict(old_schema)
    no_kt = dict(good)
    del no_kt["kernel_temperature"]
    with pytest.raises(ValueError):
        FA.AtomsFit.from_dict(no_kt)
    old_basis = dict(good, basis_version="v3")
    with pytest.raises(ValueError):
        FA.AtomsFit.from_dict(old_basis)
