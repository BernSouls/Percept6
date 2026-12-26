"""[Build Z7d] enclosure normalisation, vectorised fusion, seed filter.

Covers the Z7c defects measured on xray_z7c sheets:
* pooled ``act_col`` fed raw into ``interior_field`` saturated the
  enclosure (~95% of frame at 1.0) and flooded the ownership gain;
* the per-pixel Python fusion loop (now vectorised, must match the
  scalar ``perception.ownership`` readers to < 1e-6);
* raw ``matched_anchors ∩ fg`` seeding locked onto blanket/blinds
  (now gated by ``filter_seed_points``: appearance + belief +
  core-interiority, with explicit abstention);
* regressions: two-part shadow test, near != figure.
"""
import numpy as np
import pytest

from perception.ownership import ownership_logodds, ownership_probability
from p6ext.consensus import compute_boundary_layers
from p6ext.figure import (_enclosure_map, _fuse_gain, build_figure,
                          filter_seed_points, seeds_from_points)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _textured_disc_scene(seed=3):
    """Textured grey background + smooth coloured central disc.

    The disc boundary is the only strong coherent edge; background
    texture is present but (after the field's noise floor) should
    not seal the exterior."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    h, w = 96, 128
    yy, xx = np.mgrid[0:h, 0:w]
    # blanket-like knit: horizontal luminance stripes (no chroma
    # signal) + smoothed noise
    base = 120.0 + 10.0 * np.sin(2 * np.pi * yy / 7.0)
    nz = gaussian_filter(rng.normal(0, 1.0, (h, w)), 1.2)
    nz *= 8.0 / max(float(nz.std()), 1e-9)
    img = np.stack([base + nz] * 3, axis=2)
    disc = (yy - 48) ** 2 + (xx - 64) ** 2 <= 18 ** 2
    dn = gaussian_filter(rng.normal(0, 1.0, (h, w)), 1.2)
    dn *= 3.0 / max(float(dn.std()), 1e-9)
    img[disc] = np.array([175.0, 70.0, 55.0]) + dn[disc][:, None]
    return np.clip(img, 0, 255), disc


def _scalar_fuse(enc, cons, par, weights):
    wm = dict(weights)
    out = np.zeros(enc.shape, np.float32)
    for idx in np.ndindex(enc.shape):
        cues = {"enclosure": float(enc[idx]),
                "consistency": float(cons[idx])}
        if par is not None:
            cues["parallax"] = float(par[idx])
        lo = ownership_logodds(cues, wm)
        out[idx] = ownership_probability(lo) if lo >= 0.0 \
            else 1.0 - ownership_probability(lo)
    return out


# ----------------------------------------------------------------------
# 1. pre-dilation exposure + normalised enclosure separation
# ----------------------------------------------------------------------
def test_pre_dilation_maps_exposed_and_pooled_unchanged():
    from scipy.ndimage import maximum_filter
    rng = np.random.default_rng(1)
    img = (rng.random((48, 64, 3)) * 255).astype(np.uint8)
    img[:, 32:] = [200, 80, 60]
    L = compute_boundary_layers(img)
    assert L.luminance_pre is not None and L.colour_pre is not None
    # pooled typing inputs are bit-identical to the Z7b ridge pooling
    assert np.array_equal(
        L.luminance, maximum_filter(L.luminance_pre, size=5, mode="reflect"))
    assert np.array_equal(
        L.colour, maximum_filter(L.colour_pre, size=5, mode="reflect"))
    assert L.luminance_pre.dtype == L.luminance.dtype
    # greyscale: colour abstains, luminance pre still exposed
    Lg = compute_boundary_layers(img[:, :, 0])
    assert Lg.colour is None and Lg.colour_pre is None
    assert Lg.luminance_pre is not None


def test_enclosure_normalised_not_saturated():
    img, disc = _textured_disc_scene()
    layers = compute_boundary_layers(img)
    seeds = seeds_from_points([(64.0, 48.0)], img.shape[:2], radius=3)
    F = build_figure(img, layers, seeds)
    assert F.abstain_reason is None
    enc = np.asarray(F.enclosure, float)
    yy, xx = np.mgrid[0:enc.shape[0], 0:enc.shape[1]]
    far = ((yy - 48) ** 2 + (xx - 64) ** 2 > 34 ** 2)
    contrast = float(enc[disc].mean() - enc[far & ~F.mask].mean())
    frac1 = float(np.mean(enc >= 1.0 - 1e-6))
    # sealed interior vs open exterior, with the ==1.0 mass bounded
    assert contrast > 0.25
    assert frac1 < 0.5
    assert float(np.percentile(enc, 50)) < 0.9
    # contributions audit agrees
    assert F.contributions["enclosure_contrast"] > 0.25
    assert F.contributions["enclosure_frac_at_1"] < 0.5


def test_enclosure_map_direct_contract():
    img, disc = _textured_disc_scene()
    layers = compute_boundary_layers(img)
    interior, signed = _enclosure_map(img, True, layers)
    assert interior.shape == img.shape[:2]
    assert float(interior[disc].mean()) > float(interior[~disc].mean()) + 0.2
    # signed is the affine read of interior
    assert np.allclose(signed, 2.0 * interior - 1.0, atol=1e-5)


# ----------------------------------------------------------------------
# 2. vectorised fusion equivalence + no background flood
# ----------------------------------------------------------------------
def test_fuse_gain_vectorised_matches_scalar_readers():
    rng = np.random.default_rng(7)
    enc = rng.uniform(-1.2, 1.2, (17, 23)).astype(np.float32)
    cons = rng.uniform(-1.2, 1.2, (17, 23)).astype(np.float32)
    par = rng.uniform(-1.0, 1.0, (17, 23)).astype(np.float32)
    w = (("enclosure", 1.0), ("consistency", 1.0), ("parallax", 0.7))
    for p in (par, None):
        got = _fuse_gain(enc, cons, p, w)
        ref = _scalar_fuse(enc, cons, p, w)
        assert float(np.abs(got - ref).max()) < 1e-6
    # extreme weights push |logodds| past the |z|>=60 saturation guard
    wbig = (("enclosure", 40.0), ("consistency", 40.0), ("parallax", 0.0))
    got = _fuse_gain(enc, cons, par, wbig)
    ref = _scalar_fuse(enc, cons, par, wbig)
    assert float(np.abs(got - ref).max()) < 1e-6


def test_fuse_gain_no_flood_when_consistency_negative():
    enc_pos = np.full((12, 12), 0.9, np.float32)     # saturated-ish cue
    cons_neg = np.full((12, 12), -1.0, np.float32)   # outside the figure
    out = _fuse_gain(enc_pos, cons_neg, None,
                     (("enclosure", 1.0), ("consistency", 1.0)))
    assert float(out.max()) <= 0.5 + 1e-6
    # strongly negative enclosure + consistency -> ~0, not pale pink
    out2 = _fuse_gain(np.full((4, 4), -1.0, np.float32),
                      np.full((4, 4), -1.0, np.float32), None,
                      (("enclosure", 1.0), ("consistency", 1.0)))
    assert float(out2.max()) < 0.01


def test_filter_seed_points_rejects_off_object_distractors():
    # on-object cluster: coherent, appearance-clean, belief-consistent
    obj = np.array([[20, 20], [23, 21], [21, 24], [24, 23], [22, 22],
                    [19, 23]], float)
    # blanket distractor: coherent cluster, matches its OWN bank
    # places (pair_cos high) but wrong appearance and outside belief
    dist = np.array([[80, 80], [83, 81], [81, 84], [84, 83], [82, 82],
                     [79, 83]], float)
    pts = np.vstack([obj, dist])
    pc = np.array([0.9] * 6 + [0.85] * 6)              # both match bank
    lab_obj = np.tile([100.0, 20.0, 10.0], (6, 1))
    lab_dist = np.tile([170.0, -25.0, -35.0], (6, 1))  # blue-grey blanket
    pl = np.vstack([lab_obj, lab_dist])
    belief = np.zeros((100, 100), bool)
    belief[10:35, 10:35] = True
    kept, info = filter_seed_points(
        pts, pc, pl, belief_mask=belief,
        belief_lab=np.array([100.0, 20.0, 10.0]))
    assert info["reason"] == "ok"
    assert len(kept) == 6
    assert set(map(tuple, kept.astype(int))) == set(map(tuple, obj.astype(int)))
    # with only the distractor present: belief appearance gate empties
    kept2, info2 = filter_seed_points(
        dist, pc[6:], pl[6:], belief_mask=belief,
        belief_lab=np.array([100.0, 20.0, 10.0]))
    assert len(kept2) == 0
    assert info2["reason"] in ("belief_lab_gate_empty",
                               "no_core_cluster")


def test_filter_seed_points_appearance_gate_and_abstentions():
    belief = np.zeros((100, 100), bool)
    belief[10:35, 10:35] = True
    proto = np.array([100.0, 20.0, 10.0])
    # cross-material proximity accidents: low pair cosine -> rejected
    pts = np.array([[15, 15], [18, 16], [16, 19], [59, 15], [62, 16]], float)
    pc = np.array([0.2, 0.25, 0.1, 0.9, 0.85])
    pl = np.tile(proto, (5, 1))
    kept, info = filter_seed_points(pts, pc, pl, belief_mask=belief,
                                    belief_lab=proto)
    assert len(kept) == 0          # survivors are isolated strays
    assert info["reason"] in ("no_core_cluster", "too_few_after_filter")
    # empty candidate set abstains cleanly
    kept3, info3 = filter_seed_points(np.zeros((0, 2)), None, None)
    assert len(kept3) == 0 and info3["reason"] == "empty_candidates"
    # cold start: dominant coherent cluster kept, strays dropped
    pts4 = np.vstack([np.array([[30, 30], [33, 31], [31, 34], [34, 33],
                                 [32, 32]], float),
                      np.array([[90, 90]], float)])
    kept4, info4 = filter_seed_points(pts4, np.full(6, 0.9), None)
    assert info4["reason"] == "ok" and len(kept4) == 5
    # cold start with two equal coherent clusters -> honest abstention
    pts5 = np.vstack([np.array([[20, 20], [23, 21], [21, 24], [24, 23],
                                 [22, 22]], float),
                      np.array([[80, 80], [83, 81], [81, 84], [84, 83],
                                 [82, 82]], float)])
    kept5, info5 = filter_seed_points(pts5, np.full(10, 0.9), None)
    assert len(kept5) == 0 and info5["reason"] == "no_dominant_cluster"


def test_filter_seed_points_enclosure_gate_stops_poisoned_belief():
    """Junk points that match the (poisoned) belief Lab prototype
    still die at the enclosure gate: they sit outside every sealed
    region (enc ~0), unlike legitimate interior seeds (enc >= 0.33
    measured on cat1/cat5)."""
    pts = np.array([[100, 6], [104, 8], [102, 10], [60, 60], [63, 61],
                    [61, 64]], float)
    pc = np.full(6, 0.9)
    # belief prototype == junk appearance: Lab gate alone would keep
    # the top cluster and reject the object cluster
    junk_lab = np.tile([150.0, -10.0, -20.0], (3, 1))
    obj_lab = np.tile([100.0, 20.0, 10.0], (3, 1))
    pl = np.vstack([junk_lab, obj_lab])
    penc = np.array([0.0, 0.02, 0.0, 0.95, 0.88, 1.0])
    belief = np.zeros((100, 128), bool)
    belief[0:14, 95:112] = True      # poisoned belief sits on the junk
    kept, info = filter_seed_points(
        pts, pc, pl, belief_mask=belief,
        belief_lab=np.array([150.0, -10.0, -20.0]),
        point_enc=penc, shape=(100, 128))
    # enclosure kills junk before Lab; object points then fail the
    # (poisoned) belief Lab gate -> clean abstention, never a junk pop
    assert len(kept) == 0
    assert info["n_enc_ok"] == 3
    assert info["reason"] in ("belief_lab_gate_empty", "no_core_cluster")
    # without belief: enclosure-supported object cluster survives alone
    kept2, info2 = filter_seed_points(pts, pc, pl, point_enc=penc,
                                      shape=(100, 128))
    assert info2["reason"] == "ok" and len(kept2) == 3


# ----------------------------------------------------------------------
# 3. regressions: shadow parts + near != figure
# ----------------------------------------------------------------------
def _vstep(left, right, h=48, w=64):
    img = np.empty((h, w, 3), float)
    img[:, :w // 2] = left
    img[:, w // 2:] = right
    return img


def test_shadow_two_part_regressions():
    # pure multiplicative shadow: both parts pass
    sh = compute_boundary_layers(_vstep((180, 150, 120), (90, 75, 60)))
    cen = sh.shadow[:, 30:34]
    assert float(np.median(cen)) > 0.5
    # hue/material change: fails part 1
    hu = compute_boundary_layers(_vstep((180, 150, 120), (90, 160, 190)))
    assert float(np.median(hu.shadow[:, 30:34])) < 0.2
    # textured dark material: fails part 2 (non-uniform attenuation)
    rng = np.random.default_rng(5)
    blk = rng.uniform(0.35, 1.65, (16, 11, 1)).repeat(3, 0).repeat(3, 1)
    tex = _vstep((180, 150, 120), (90, 75, 60))
    tex[:, 32:] *= blk[:48, :32]
    tx = compute_boundary_layers(np.clip(tex, 0, 255))
    assert float(np.median(tx.shadow[:, 30:34])) < 0.5


def test_near_not_figure_regression():
    img, disc = _textured_disc_scene()
    layers = compute_boundary_layers(img)
    seeds = seeds_from_points([(64.0, 48.0)], img.shape[:2], radius=3)
    near_post = np.full(img.shape[:2], -1.0)   # post "nearer" everywhere
    f_plain = build_figure(img, layers, seeds)
    f_order = build_figure(img, layers, seeds, depth_order=near_post)
    assert np.array_equal(f_plain.mask, f_order.mask)   # order never labels
    assert f_plain.available["parallax"] is False
    assert f_order.available["parallax"] is True
    # depth order feeds ONLY the gain fusion: a uniformly negative
    # order lowers ownership inside the figure without touching mask
    assert float(f_order.ownership[disc].mean()) \
        < float(f_plain.ownership[disc].mean())
    # greyscale inputs still build (enclosure via luminance path)
    grey = np.asarray(img, float).mean(axis=2)
    g_layers = compute_boundary_layers(grey)
    g_seeds = seeds_from_points([(64.0, 48.0)], grey.shape, radius=3)
    Fg = build_figure(grey, g_layers, g_seeds)
    assert Fg.enclosure is not None
