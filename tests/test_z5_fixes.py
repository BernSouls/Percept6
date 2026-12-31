"""Build Z5 gates: pinned support + coverage fill (placemap), additive
boundary cues / typed STRUCTURE enumeration+selection / local COLOUR
step threshold (continuity).

[Part 4] the Z5 bundle is the SOLE path: ``enable_z5_fixes`` and the
continuity opt-in params (``typed_structure``/``additive_first``/
``colour_step_mode``) are deleted; these tests assert the active
behaviour directly.  See docs/verification/xray_z5/findings.md.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
from PIL import Image

import fixed_features.frontend as frontend
from channels_placemap.continuity import _emit_boundary, _emit_structure, _select_structure_rows, build_channel_geometries
from contracts.contracts import Place, PlaceMap, PlaceReadouts
from channels_placemap.placemap import build_place_map
from orchestrator.runner import Stage1Runner

TWO_PI = 2.0 * np.pi


# --------------------------------------------------------------- flag
def test_z5_flag_removed():
    #: [Part 4] the opt-in flag is gone; passing it is a TypeError and
    #: the attribute no longer exists (sole-path bundle).
    with pytest.raises(TypeError):
        Stage1Runner([], enable_z5_fixes=True)
    assert not hasattr(Stage1Runner([]), "enable_z5_fixes")


# --------------------------------------------------------------- emitters
def _kinds(out):
    return [r[3] for r in out]


def _boundary_out():
    out = []
    z_bnd = np.zeros((2, 39))  # [Part 3] v1 width (was v2 17)
    _emit_boundary(out, 0, 1, 0.5, 0.0, 10.0, 0.0,
                   tang=np.zeros(2), coh=np.ones(2),
                   corner=np.zeros(2), junc=np.zeros(2),
                   curv=np.zeros(2), z_bnd=z_bnd,
                   term=np.zeros(2), t_junc=np.array([0.8, 0.0]),
                   border_own=np.array([0.6, -0.6]),
                   vertex_junc=np.zeros(2))  # [Part 3] curv_gate_border deleted
    return out


def test_amodal_swallowed_legacy_fires_additive():
    #: [Part 4] additive-first is the sole order: a collinear pair
    #: (tangents along the chord) with a T-junction + border
    #: ownership fires contour_collinear AND the additive amodal /
    #: border-ownership cues (legacy order returned from collinear
    #: before the amodal cue was ever evaluated).
    out = _boundary_out()
    kinds = _kinds(out)
    assert "contour_collinear" in kinds
    assert "amodal_link" in kinds
    assert "border_ownership" in kinds
    amodal = [r for r in out if r[3] == "amodal_link"][0]
    assert dict(amodal[6])["additive_cue"] == 1.0


def _structure_out(rs, thetas, gap_n, typed):
    out = []
    #: [Commit G2/F29] width-24 v2 fixture -> current 29-wide schema
    z = np.tile(np.linspace(0.1, 0.9, 29), (2, 1))
    #: [Commit F28] dist is EXTENT-NORMALIZED (rho = dist/gap_n is
    #: the support radius in object units); the former 50.0 (px-scale)
    #: made rho=25 and broke the enclosure test's radial fit.
    _emit_structure(out, 0, 1, gap_n, 0.0, 0.08,
                    np.asarray(rs, float), np.asarray(thetas, float), z,
                    mirror_alpha=0.0, typed=typed)
    return out


def test_containment_typed_suppresses_part_offset():
    rs, th = [0.10, 0.60], [0.0, 0.1]
    legacy = _kinds(_structure_out(rs, th, 2.0, typed=False))
    assert "containment" in legacy and "part_offset" in legacy
    z5 = _kinds(_structure_out(rs, th, 2.0, typed=True))
    assert "containment" in z5 and "part_offset" not in z5


def test_bilateral_typed_suppresses_part_offset():
    rs, th = [0.5, 0.5], [0.4, TWO_PI - 0.4]
    legacy = _kinds(_structure_out(rs, th, 1.0, typed=False))
    assert "bilateral_symmetry" in legacy and "part_offset" in legacy
    z5 = _kinds(_structure_out(rs, th, 1.0, typed=True))
    assert "bilateral_symmetry" in z5 and "part_offset" not in z5


def test_structure_selection_reserves_typed_kinds():
    rows = [(0.9 - 0.01 * k, 0, k + 1, "part_offset", 0.0, 0.6, ())
            for k in range(10)]
    rows.append((0.05, 0, 99, "containment", 0.0, 0.6, ()))
    legacy = _select_structure_rows(rows, 8, typed=False)
    assert all(r[3] != "containment" for r in legacy)
    z5 = _select_structure_rows(rows, 8, typed=True)
    assert any(r[3] == "containment" for r in z5)
    assert len(z5) == 8


# --------------------------------------------------------------- synthetic pm
def _save(img, name="img.png"):
    d = tempfile.mkdtemp(prefix="z5test_")
    p = os.path.join(d, name)
    Image.fromarray(img).save(p)
    return p


def _synthetic_pm(anchors, colours, centroid, extent=180.0, support=10.0):
    places, reads = [], []
    for i, (a, c) in enumerate(zip(anchors, colours)):
        pid = "p%03d" % i
        dx, dy = a[0] - centroid[0], a[1] - centroid[1]
        r = float(np.hypot(dx, dy) / extent)
        th = float(np.arctan2(dy, dx) % TWO_PI)
        places.append(Place(pid, "v", "o", "sample", tuple(map(float, a)),
                            tuple(map(float, centroid)), extent, 0.0, r, th,
                            0.0, 3, 8))
        st = tuple(0.05 * ((i + k) % 4) for k in range(29))
        #: [Part 3] v1 COLOUR: anchor Lab at [51:54] = (50, a*, b*);
        #: sector slots zero (was v2 inner/outer a*,b* + conf/abstain).
        #: [Commit F26] widths updated to the current schema
        #: (58/61/33/29; the stale 39/57/33/7 raised in
        #: descriptor_version_of_readouts -- pre-existing breakage).
        _col = [0.0] * 61
        _col[51], _col[52], _col[53] = 50.0, float(c[0]), float(c[1])
        reads.append(PlaceReadouts(pid, (0.0,) * 58,
                                   tuple(_col),
                                   (0.0,) * 33, st))
    return PlaceMap("v", "o", tuple(map(float, centroid)), extent, support,
                    tuple(places), tuple(reads))


def _two_cluster_pm(colour_b=(20.0, 0.0)):
    anchors, colours = [], []
    for k in range(15):
        anchors.append((20.0 + 7 * k, 70.0))
        colours.append((0.0, 0.0))
    for k in range(15):
        anchors.append((138.0 + 7 * k, 70.0))   # 20px gap after cluster A end
        colours.append(colour_b)
    return _synthetic_pm(anchors, colours, (128.0, 70.0))


def _colour_kinds(pm):
    #: [Commit F25] textured checker carrier: a flat carrier makes
    #: every synthetic place MAD-flat (both-flat pairs emit nothing),
    #  which would mask the COLOUR threshold behaviour under test.
    _yy, _xx = np.mgrid[0:140, 0:260]
    img = np.repeat((((( _xx // 8 + _yy // 8) % 2) * 130 + 60)
                     .astype(np.uint8))[:, :, None], 3, axis=2)
    view = frontend.load_view(_save(img))
    geoms = build_channel_geometries(pm, "", view_fields=view.fields)
    return [e.kind for e in geoms["COLOUR"].edges]


def test_colour_local_threshold_emits_steps():
    #: [Part 4] local threshold is the sole path (the view-global p75
    #: threshold equalled the cross-cluster dE and emitted nothing).
    pm = _two_cluster_pm()
    #: [Commit F26] local cap floored at COLOUR_STEP_MIN_LAB (8.0);
    #: the synthetic cross-cluster dE=20 still steps.
    assert _colour_kinds(pm).count("contrast_step") >= 1


def test_colour_local_threshold_uniform_view_stays_silent():
    pm = _two_cluster_pm(colour_b=(0.0, 0.0))
    assert _colour_kinds(pm).count("contrast_step") == 0


def test_colour_step_mode_validated():
    #: [Part 4] colour_step_mode param deleted (local is sole path).
    pm = _two_cluster_pm()
    img = np.full((140, 260, 3), 128, np.uint8)
    view = frontend.load_view(_save(img))
    with pytest.raises(TypeError):
        build_channel_geometries(pm, "", view_fields=view.fields,
                                 colour_step_mode="bogus")


# --------------------------------------------------------------- placemap pin
def _noise_image(seed=0, w=128, h=128):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_support_radius_pin_honored_and_validated():
    p = _save(_noise_image())
    view = frontend.load_view(p)
    pm = build_place_map(p, view_id="v", object_id="o",
                         view_input=view,  # [Part 3] v1 default (was descriptor_version="v2")
                         support_radius=7.0)
    assert pm.support_radius == 7.0
    with pytest.raises(ValueError):
        build_place_map(p, view_id="v", object_id="o",
                        view_input=view,  # [Part 3] v1 default (was descriptor_version="v2")
                        support_radius=0.0)
    with pytest.raises(ValueError):
        build_place_map(p, view_id="v", object_id="o",
                        view_input=view,  # [Part 3] v1 default (was descriptor_version="v2")
                        support_radius=-3.0)


# ------------------------------------------------- memory-verified coast
from types import SimpleNamespace as _NS


def _stub_pm(anchors, structs, support=28.0):
    #: [Build Z6] stub readouts carry all four channel attrs (the
    #: memory-attention snapshot reads COLOUR/SURFACE/BOUNDARY/
    #: STRUCTURE); the same vector serves every cue in these tests.
    places = [_NS(anchor=tuple(map(float, a)), place_id=f"p{i}")
              for i, a in enumerate(anchors)]
    readouts = [_NS(structure=tuple(map(float, s)),
                    colour=tuple(map(float, s)),
                    surface=tuple(map(float, s)),
                    boundary=tuple(map(float, s))) for s in structs]
    return _NS(places=places, readouts=readouts,
               support_radius=float(support))


def _freeze_ref(r, anch, structs, support=28.0):
    #: [Build Z6] seed the keyframe bank's frozen slot-0 anchor via
    #: the memory-attention module (replaces the Z5 _z5_ref tuple).
    from attention_memory.memory_attention import AttentionConfig, try_snapshot
    snap = try_snapshot(_stub_pm(anch, structs, support), True,
                        AttentionConfig())
    assert snap is not None
    # [Build Z7f] the runner's attn now carries the freeze floor +
    # 3-frame coherent warm-up; drive the (identical-prototype)
    # snapshot through the streak -- slot 0 still ends frozen, as
    # these Z5 mechanics tests require.
    _attn = r._get_attn()
    assert any(_attn.freeze_anchor(snap) for _ in range(3))


def _grid(cx=100.0, cy=100.0, nx=5, ny=4, step=10.0):
    return [(cx + (i - (nx - 1) / 2) * step,
             cy + (j - (ny - 1) / 2) * step)
            for j in range(ny) for i in range(nx)]


def _structs(seed, n, dim=24):
    rng = np.random.default_rng(seed)
    v = rng.normal(0, 1, (n, dim))
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    return [tuple(row) for row in v]


def _mem_runner(cand_pm, ref=True, gated=True):
    r = Stage1Runner([])
    r._pm = cand_pm
    r._z5_pm_gated = gated
    if ref and r._get_attn() is not None:
        anch = _grid()
        _freeze_ref(r, anch, _structs(7, len(anch)), 28.0)
    r.last_top_down_belief = None          # belief abstains -> coast
    r._z4_last_region = ((100.0, 100.0, 120.0), 0)
    r._z4_gate_calls = 4                   # age becomes 5 on the call
    r._z4_max_extent = 200.0
    r._z4_region_extent = 120.0
    return r


def test_mem_coast_holds_when_memory_matches():
    #: moving object pauses: current map still resembles the frozen
    #: seeded reference -> region held (no drift, no lattice).
    anch = _grid()
    r = _mem_runner( _stub_pm(anch, _structs(7, len(anch))))
    region, _fgm, _g = r._z4_motion_gate(None)
    assert region is not None
    assert abs(region[0] - 100.0) < 1e-6 and abs(region[1] - 100.0) < 1e-6
    assert r._z4_last_region is not None
    assert r._z5_obj["mem_score"] >= 0.66


def test_mem_coast_relaxes_on_false_lock():
    #: candidate map on an unrelated background patch (descriptors
    #: contradict the reference) -> relax immediately, region cleared.
    anch = _grid()
    r = _mem_runner( _stub_pm(anch, _structs(99, len(anch))))
    region, _fgm, _g = r._z4_motion_gate(None)
    assert region is None
    assert r._z4_last_region is None
    assert r._z5_obj.get("mem_relax") is True


def test_mem_proposal_rejected_on_false_lock():
    #: motion proposes a seed whose current map contradicts memory
    #: -> seed rejected, previous region kept (not overwritten).
    anch = _grid()
    r = _mem_runner( _stub_pm(anch, _structs(99, len(anch))))
    rng = np.random.default_rng(5)
    pts = [(float(100 + dx), float(100 + dy))
           for dx, dy in rng.normal(0, 3.0, (20, 2))]
    r.last_top_down_belief = _NS(active=True, expected_fg_points=pts)
    region, _fgm, _g = r._z4_motion_gate(None)
    assert region is not None
    assert abs(region[2] - 120.0) < 1e-6       # last region, not new seed
    assert r._z4_last_region[1] == 0           # stamp untouched
    assert r._z5_seed_pending is False
    assert r._z5_obj.get("mem_reject") is True


def test_mem_occlusion_relaxes_and_empty_abstains():
    #: object fully occluded: occluder descriptors at the remembered
    #: locations contradict memory -> honest relax.  An empty map
    #: abstains (score None) and the horizon-bounded coast holds.
    anch = _grid()
    occ = [tuple([0.0] * 23 + [1.0])] * len(anch)
    r = _mem_runner( _stub_pm(anch, occ))
    region, _fgm, _g = r._z4_motion_gate(None)
    assert region is None and r._z4_last_region is None
    r2 = _mem_runner( _stub_pm([], []))
    region2, _fgm2, _g2 = r2._z4_motion_gate(None)
    assert region2 is not None
    assert r2._z5_obj["mem_score"] is None


def test_mem_off_and_no_ref_abstain():
    #: [Part 4] memory verification is unconditional; without a
    #: bootstrapped reference (or on an ungated map) it abstains and
    #: the horizon-bounded coast still holds the region.
    anch = _grid()
    bad = _stub_pm(anch, _structs(99, len(anch)))
    r_nr = _mem_runner(bad, ref=False)
    region2, _f2, _g2 = r_nr._z4_motion_gate(None)
    assert region2 is not None and r_nr._z4_last_region is not None
    r_ug = _mem_runner(bad, gated=False)
    region3, _f3, _g3 = r_ug._z4_motion_gate(None)
    assert region3 is not None and r_ug._z4_last_region is not None


def test_mem_small_object_synthetic():
    #: non-cat synthetic scale: 12 places, support 15, off-centre --
    #: memory hold/relax semantics unchanged (no video overfitting).
    anch = _grid(cx=300.0, cy=200.0, nx=4, ny=3, step=25.0)
    r = Stage1Runner([])
    structs = _structs(3, len(anch))
    r._pm = _stub_pm(anch, structs, support=15.0)
    r._z5_pm_gated = True
    _freeze_ref(r, anch, structs, 15.0)
    r.last_top_down_belief = None
    r._z4_last_region = ((300.0, 200.0, 90.0), 0)
    r._z4_gate_calls = 4
    r._z4_max_extent = 150.0
    r._z4_region_extent = 90.0
    region, _f, _g = r._z4_motion_gate(None)
    assert region is not None
    r._pm = _stub_pm(anch, _structs(4, len(anch)), support=15.0)
    region2, _f2, _g2 = r._z4_motion_gate(None)
    assert region2 is None and r._z4_last_region is None


def test_coverage_fill_reaches_low_texture_region():
    rng = np.random.default_rng(1)
    img = np.full((128, 128, 3), 128, np.uint8)
    img[:, :56] = rng.integers(0, 256, size=(128, 56, 3), dtype=np.uint8)
    p = _save(img)
    view = frontend.load_view(p)
    pm_fill = build_place_map(p, view_id="v", object_id="o",
                              view_input=view)  # [Part 3] v1 default (was descriptor_version="v2")
    xs = np.array([pl.anchor[0] for pl in pm_fill.places])
    assert (xs > 72).sum() >= 3   # flat right region gets places only via fill
