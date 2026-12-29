"""Learned Atoms Part 1 (spec v11.0): STRUCTURAL tests only.

Golden v2 bit-identity against tests/fixtures/v2_golden.json
(captured at a19237e before the o1_s/o2_s exposure), the six v3
form contracts, and the Part-1 invariants (no cv2 in
matching/atoms/, v3 basis behind learned_atoms=False).
"""
import base64
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest

from matching.atoms import learned_atoms
from matching.atoms import v3_basis as V3
from matching.m70 import placemap as PM
from matching.m70.contracts import Place

FIXTURE = Path(__file__).parent / "fixtures" / "v2_golden.json"
SR = 6.0


def _hash(arr):
    return hashlib.sha256(
        np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
        .tobytes()).hexdigest()


def _golden():
    return json.loads(FIXTURE.read_text())


def _golden_image(g):
    return np.frombuffer(base64.b64decode(g["image_b64"]), np.uint8) \
        .reshape(g["image_shape"])


def _precompute(img, support_r=SR):
    grey, _s, _x, _y, grad_mag = PM.smoothed_grey_grad(img, support_r)
    return PM._view_precompute(grey, img, support_r), grey, grad_mag


# ---------------------------------------------------------- 1 golden v2
def test_golden_v2_bit_identity():
    g = _golden()
    img = _golden_image(g)
    pre, grey, grad_mag = _precompute(img, g["support_r"])
    # Part-1 exposure: the smoothed opponent planes are present now.
    assert pre["o1_s"].shape == img.shape[:2]
    assert pre["o2_s"].shape == img.shape[:2]
    # ... and every pre-exposure key is bit-identical to the golden.
    for key, want in g["precompute"].items():
        if key == "surface_maps":
            assert [_hash(m) for m in pre[key]] == want, key
        elif key == "sigma":
            assert float(pre[key]) == want, key
        else:
            assert _hash(pre[key]) == want["sha256"], key
    L, A, B = PM._rgb_to_lab(img)
    for entry in g["readouts"]:
        x, y = entry["anchor"]
        place = Place(place_id="gold", view_id="gold:0", object_id="obj",
                      landmark="sample", anchor=(x, y),
                      centroid=(40.0, 48.0), extent=40.0,
                      frame_angle=entry["frame_angle"], r_norm=0.5,
                      theta=1.0, curvature_norm=0.0, n_rings=2,
                      n_sectors=8)
        r = PM._readouts_v2_for(place=place, grey=grey,
                                grad_mag=grad_mag, L=L, A=A, B=B,
                                support_r=g["support_r"], rgb=img,
                                view_precomputed=pre)
        for name in ("boundary", "colour", "surface", "structure"):
            assert _hash(getattr(r, name)) == entry[name]["sha256"], name


# ------------------------------------------------------- contract shape
def test_form_contracts_and_radii():
    assert learned_atoms is False          # invariant: disabled default
    assert V3.FORM_DIMS == {
        "BOUNDARY-full": 17, "BOUNDARY-collapsed": 2, "COLOUR": 6,
        "SURFACE": 10, "LAYOUT-pol": 17, "LAYOUT-ax": 9}
    assert V3.MIN_DIMS == {
        "BOUNDARY-full": 9, "BOUNDARY-collapsed": 2, "COLOUR": 3,
        "SURFACE": 5, "LAYOUT-pol": 9, "LAYOUT-ax": 5}
    assert V3.radii_for_shape((96, 80)) == (2, 3, 5)
    assert V3.radii_for_shape((512, 512)) == (16, 23, 32)
    g = _golden()
    pre, _grey, _gm = _precompute(_golden_image(g))
    forms = V3.extract_forms(pre, (30.0, 22.0), SR)
    assert set(forms) == set(V3.FORM_DIMS)
    for key, blk in forms.items():
        assert len(blk.vec) == V3.FORM_DIMS[key], key
        assert blk.basis_version == V3.BASIS_VERSION, key
        assert 0 <= blk.valid_dims <= V3.FORM_DIMS[key], key
        assert 0.0 <= blk.coherence <= 1.0, key
        assert all(np.isfinite(blk.vec)), key


def _uniform_precompute():
    grey = np.full((64, 64), 0.4)
    rgb = np.full((64, 64, 3), 128, np.uint8)
    return PM._view_precompute(grey, rgb, 8.0)


# ------------------------------------------- 2 collapsed raw magnitude
def test_boundary_collapsed_raw_mag_nonconstant():
    g = _golden()
    pre, _grey, _gm = _precompute(_golden_image(g))
    edge = V3.extract_form(pre, (30.0, 22.0), SR,
                           "BOUNDARY-collapsed")   # red-block edge
    flat = V3.extract_form(_uniform_precompute(), (32.0, 32.0), 8.0,
                           "BOUNDARY-collapsed")   # exactly flat patch
    assert len(edge.vec) == 2 and len(flat.vec) == 2
    # raw Di Zenzo magnitude means: strong on the edge, zero when flat
    assert edge.vec[0] > 0.02
    assert flat.vec == (0.0, 0.0)
    assert not np.allclose(edge.vec, flat.vec)


# ---------------------------------------------- 3 isoluminant validity
def test_isoluminant_boundary_valid():
    h = w = 96
    grey = np.full((h, w), 0.4)            # zero luminance gradient
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[:, :48] = (190, 60, 60)
    rgb[:, 48:] = (60, 130, 60)            # pure chroma step at x=48
    pre = PM._view_precompute(grey, rgb, 10.0)
    blk = V3.extract_form(pre, (48.0, 48.0), 10.0, "BOUNDARY-full")
    # validity comes from the TOTAL tensor trace (opponent gradients
    # carry it), so the isoluminant edge stays valid with strength.
    assert blk.valid is True
    assert blk.vec[16] > 0.05


# ------------------------------------------------------ 4 flat COLOUR
def test_flat_colour_valid():
    grey = np.full((64, 64), 0.4)
    rgb = np.full((64, 64, 3), 128, np.uint8)
    pre = PM._view_precompute(grey, rgb, 8.0)
    blk = V3.extract_form(pre, (32.0, 32.0), 8.0, "COLOUR")
    # [Audit C5] flat grey is a VALID single-patch measurement
    # (zero vector, chroma recorded); achromatic abstention is a
    # PAIR-level rule in dz2_vector (both sides achromatic), so
    # grey-vs-orange still counts as a mismatch.
    assert blk.valid is True
    assert blk.chroma_mean < V3.COLOUR_CHROMA_FLOOR
    assert max(abs(v) for v in blk.vec) < 0.05


# ------------------------------------------- 5 independent axial form
def _axial_precompute(amplitude):
    h = w = 96
    xx = np.arange(w, dtype=np.float64)[None, :].repeat(h, axis=0)
    logpat = -0.9 + amplitude * np.cos(2.0 * np.pi * (xx - 48.0) / 24.0)
    grey = np.exp(logpat)
    rgb = np.clip(np.round(grey * 255.0), 0, 255).astype(np.uint8)
    rgb = np.repeat(rgb[..., None], 3, axis=2)
    return PM._view_precompute(grey, rgb, 16.0)


def test_axial_contrast_independent_of_polarity():
    # pi-symmetric bands: half_diff ~ 0 (polarity undefined) yet the
    # folded axial contrast is strong -- computed from the RAW
    # zero-mean polar samples, never from normalised pol bins.
    pre = _axial_precompute(0.55)
    forms = V3.extract_forms(pre, (48.0, 48.0), 16.0)
    pol, ax = forms["LAYOUT-pol"], forms["LAYOUT-ax"]
    assert pol.polarity_valid is False
    assert ax.axial_valid is True and ax.valid is True
    assert np.linalg.norm(ax.vec) > 0.1
    # contrast scaling: half amplitude -> ~half c_ax, same normalised vec
    pre2 = _axial_precompute(0.275)
    ax2 = V3.extract_forms(pre2, (48.0, 48.0), 16.0)["LAYOUT-ax"]
    assert 1.6 < ax.contrast / ax2.contrast < 2.4
    assert np.allclose(ax.vec, ax2.vec, atol=0.05)


# --------------------------------------------- 6 two-sided selection
def _polarity_precompute():
    h = w = 96
    xx = np.arange(w, dtype=np.float64)[None, :].repeat(h, axis=0)
    logpat = -0.9 + 0.5 * np.tanh((48.0 - xx) / 6.0)   # bright left half
    grey = np.exp(logpat)
    rgb = np.clip(np.round(grey * 255.0), 0, 255).astype(np.uint8)
    rgb = np.repeat(rgb[..., None], 3, axis=2)
    return PM._view_precompute(grey, rgb, 16.0)


def test_two_sided_form_selection():
    g = _golden()
    pre, _grey, _gm = _precompute(_golden_image(g))
    edge_full = V3.extract_form(pre, (30.0, 22.0), SR, "BOUNDARY-full")
    flat_full = V3.extract_form(_uniform_precompute(), (32.0, 32.0), 8.0,
                                "BOUNDARY-full")
    assert edge_full.dir_valid is True
    assert flat_full.dir_valid is False
    assert V3.select_boundary_form(edge_full, edge_full) \
        == "BOUNDARY-full"
    assert V3.select_boundary_form(edge_full, flat_full) \
        == "BOUNDARY-collapsed"
    ax_pol = V3.extract_forms(_axial_precompute(0.55),
                              (48.0, 48.0), 16.0)["LAYOUT-pol"]
    pol_pol = V3.extract_forms(_polarity_precompute(),
                               (48.0, 48.0), 16.0)["LAYOUT-pol"]
    assert pol_pol.polarity_valid is True
    assert V3.select_layout_form(pol_pol, pol_pol) == "LAYOUT-pol"
    assert V3.select_layout_form(pol_pol, ax_pol) == "LAYOUT-ax"


# ------------------------------------------ 7 ang0 alignment invariance
def test_boundary_aligned_to_patch_ang0_invariance():
    # BOUNDARY-full bins are relative to the pooled inner-disk
    # orientation: a constant rotation of the whole gradient field
    # (gradient planes AND the ang0 plane, consistently) changes
    # nothing.  (2.5a audit: the reference now comes from the pooled
    # tensor, so shifting ONLY the ang0 plane is an inconsistent
    # input and legitimately changes the bins.)
    g = _golden()
    pre, _grey, _gm = _precompute(_golden_image(g))
    base = V3.extract_form(pre, (30.0, 22.0), SR, "BOUNDARY-full")
    d = 0.37
    co, si = float(np.cos(d)), float(np.sin(d))
    shifted = dict(pre)
    for xk, yk in (("gx_lg", "gy_lg"), ("gx_o1", "gy_o1"),
                   ("gx_o2", "gy_o2")):
        gx = np.asarray(pre[xk], dtype=np.float64)
        gy = np.asarray(pre[yk], dtype=np.float64)
        shifted[xk] = co * gx - si * gy
        shifted[yk] = si * gx + co * gy
    shifted["ang0"] = (np.asarray(pre["ang0"]) + d) % np.pi
    alt = V3.extract_form(shifted, (30.0, 22.0), SR, "BOUNDARY-full")
    assert np.allclose(base.vec, alt.vec, atol=1e-12)
    assert base.valid == alt.valid and base.dir_valid == alt.dir_valid


# ------------------------------------------- audit regressions (Phase A)
def test_layout_ax_sector_centered_on_ridge():
    # Anchor ON the bright ridge of vertical stripes: the ridge runs
    # along ang0+pi/2, so the centred axial sector 2 must dominate.
    # (Pre-fix quadrant split put the ridge on a bin boundary and
    # cancelled both quadrants toward zero.)
    h = w = 96
    xx = np.arange(w, dtype=np.float64)[None, :].repeat(h, axis=0)
    grey = np.exp(-0.9 + 0.55 * np.cos(2 * np.pi * (xx - 48.0) / 24.0))
    rgb = np.repeat(np.clip(np.round(grey * 255), 0, 255)
                    .astype(np.uint8)[..., None], 3, axis=2)
    pre = PM._view_precompute(grey, rgb, 16.0)
    ax = V3.extract_form(pre, (48.0, 48.0), 16.0, "LAYOUT-ax")
    assert ax.valid is True
    assert int(np.argmax(ax.vec[0:4])) == 2
    assert int(np.argmax(ax.vec[4:8])) == 2
    assert ax.vec[6] > 0.5          # along-ridge sector, outer ring
    assert ax.vec[4] < -0.5         # across-ridge hits troughs


def test_layout_separates_junctions():
    def junction(kind):
        img = np.full((96, 96), 0.15)
        if kind in ("plus", "T"):
            img[43:53, 20:76] = 0.85
        if kind == "plus":
            img[20:76, 43:53] = 0.85
        elif kind == "T":
            img[43:76, 43:53] = 0.85
        elif kind == "L":
            img[20:76, 43:53] = 0.85
            img[66:76, 43:76] = 0.85
        rgb = np.repeat(np.clip(img * 255, 0, 255)
                        .astype(np.uint8)[..., None], 3, axis=2)
        pre = PM._view_precompute(img, rgb, 16.0)
        return V3.extract_form(pre, (48.0, 48.0), 16.0, "LAYOUT-pol")

    vecs = {k: np.array(junction(k).vec) for k in ("plus", "T", "L")}
    for a in vecs:
        for b in vecs:
            if a < b:
                assert np.linalg.norm(vecs[a] - vecs[b]) > 1.0


def test_valid_mask_partial_clipping():
    # Left half black (invalid), right half grey.  Anchor deep in the
    # black: only a sliver of the disk is valid (<50% coverage), so
    # under the [Part 2B4] coverage floors every ring/disk dim is
    # masked (zeros, never normalized fragments) - superseding the
    # old any-coverage partial-honesty contract.
    h = w = 96
    grey = np.full((h, w), 0.5)
    grey[:, :48] = 0.0
    rgb = np.repeat((grey * 255).astype(np.uint8)[..., None], 3, axis=2)
    forms = _forms_of(grey, rgb, (40.0, 48.0), 12.0)
    col = forms["COLOUR"]
    assert col.valid_mask == (False,) * len(col.valid_mask)
    assert col.vec[0:2] == (0.0, 0.0)
    bf = forms["BOUNDARY-full"]
    assert bf.valid_mask[0:8] == (False,) * 8     # inner ring unmeasured
    assert bf.valid_mask[16] is False             # disk coverage < 50%


def test_empty_disk_no_fabrication():
    grey = np.zeros((64, 64))
    rgb = np.zeros((64, 64, 3), np.uint8)
    forms = _forms_of(grey, rgb, (32.0, 32.0), 8.0)
    bf = forms["BOUNDARY-full"]
    assert bf.valid is False
    assert bf.valid_mask == (False,) * 17
    assert all(v == 0.0 for v in bf.vec)
    sf = forms["SURFACE"]
    assert sf.valid is False and sf.dir_valid is False
    assert sf.valid_mask == (False,) * 10
    assert forms["COLOUR"].valid is False
    assert forms["COLOUR"].valid_mask == (False,) * 6


def test_polar_smooth_cached_per_precompute():
    g = _golden()
    pre, _grey, _gm = _precompute(_golden_image(g), support_r=6.0)
    V3.extract_form(pre, (30.0, 22.0), 12.0, "LAYOUT-pol")   # sigma 1.5
    cache = pre.get("_v3_smooth_cache", {})
    assert 1.5 in cache
    arr1 = cache[1.5]
    V3.extract_form(pre, (44.0, 30.0), 12.0, "LAYOUT-pol")
    assert cache[1.5] is arr1 and len(cache) == 1            # reused
    V3.extract_form(pre, (30.0, 22.0), 16.0, "LAYOUT-ax")
    assert 2.0 in cache and len(cache) == 2


def _forms_of(grey, rgb, anchor, radius):
    return V3.extract_forms(PM._view_precompute(grey, rgb, radius),
                            anchor, radius)


# ------------------------------------------------------- 8 no cv2 here
def test_zero_cv2_in_atoms_package():
    atoms_dir = Path(__file__).parent.parent / "matching" / "atoms"
    mouths = sorted(atoms_dir.glob("*.py"))
    assert mouths, "matching/atoms must contain the v3 basis module"
    for p in mouths:
        assert "cv2" not in p.read_text(), \
            f"{p.name} must not reference cv2 (scripts-only)"
