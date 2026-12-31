"""Commit F pins: one-time ETH-80 FIT recalibration of scales+temps.

Estimator (original C4 fit, deleted fit_structure.py): per-slot
population SD pooled over ETH-80 FIT (folder 1 of categories 1..8;
base/090-022/warm at 128px, 24 views, 3600 places, current readout
definitions), floored at READOUT_SCALE_FLOORS; temperatures solved
(rng 0, 400 base-vs-rot90 pairs/object, feature dims) for mean
per-dim agreement exp(-1).  Protocol validation at fit time:
STRUCTURE fitted slots reproduced C4 literals within 5.5%, old
7-dim STRUCTURE temperature within 4.2%.  Keep/kill: same-object vs
cross-object agreement gap preserved-or-better in all 4 channels.

Also pins the continuity step-floor contract measured in F: a
uniform view emits ZERO step-kind edges (contrast_step /
texture_boundary / fold_step / surface_fold) -- the absolute
floors (COLOUR_STEP_MIN_LAB=8, SURFACE_ROUGH_STEP_MIN=0.10,
SURFACE_ACT_STEP_MIN=0.05) bind there; on textured views the
per-view p75 adaptive threshold dominates (measured cat1/3/5:
|dRough| med 0.18-0.24, |dAct| med 0.16-0.32 vs uniform medians
0.0095 / 0.0007).
"""
from __future__ import annotations

import numpy as np
import pytest

import contracts.contracts as C


def test_F_scales_refit_values():
    S = C.READOUT_SCALES
    # F11-deferred surface activity slot (was floor literal 0.25):
    assert S["SURFACE"][26] == pytest.approx(0.2733153610977179, rel=1e-9)
    # F14-stale boundary sectors (were fit pre-rescaling, ~4.6x low):
    assert S["BOUNDARY"][0] == pytest.approx(13.273838537465773, rel=1e-9)
    assert abs(S["BOUNDARY"][0] - 3.0225) > 1.0
    # [1D.4] hand-set placeholders replaced by measured SDs:
    assert S["BOUNDARY"][47] == pytest.approx(1.352043248717239, rel=1e-9)
    assert S["STRUCTURE"][28] == pytest.approx(6.99725059440936, rel=1e-9)
    assert S["STRUCTURE"][28] != 3.0
    assert S["STRUCTURE"][8] == pytest.approx(0.321381836593798, rel=1e-9)
    assert S["COLOUR"][60] == pytest.approx(0.15759701838998544, rel=1e-9)
    # floored slots stay at their physical floors:
    assert S["STRUCTURE"][27] == pytest.approx(0.25)
    assert S["BOUNDARY"][26] == pytest.approx(0.50)


def test_F_temperatures_refit_values():
    assert C.READOUT_TEMPERATURE["BOUNDARY"] == \
        pytest.approx(0.17905144484792646, rel=1e-9)  # [R4 refit]
    assert C.READOUT_TEMPERATURE["COLOUR"] == \
        pytest.approx(0.1546289687832384, rel=1e-9)
    assert C.READOUT_TEMPERATURE["SURFACE"] == \
        pytest.approx(0.2819568149177333, rel=1e-9)
    assert C.READOUT_TEMPERATURE["STRUCTURE"] == \
        pytest.approx(0.10430189379913782, rel=1e-9)


def test_F_scale_table_invariants():
    for ch, dim in C.READOUT_DIMS.items():
        vals = C.READOUT_SCALES[ch]
        assert len(vals) == dim
        assert all(np.isfinite(v) and v > 0 for v in vals)
        for slot, floor in C.READOUT_SCALE_FLOORS.get(ch, {}).items():
            assert vals[slot] >= floor - 1e-12, (ch, slot)
    # protocol-validation anchors: STRUCTURE C4 fitted literals are
    # inside the refit noise band (estimator reproduced, not replaced)
    assert C.READOUT_SCALES["STRUCTURE"][0] == \
        pytest.approx(0.13844090283475205, rel=0.01)
    assert C.READOUT_SCALES["STRUCTURE"][1] == \
        pytest.approx(0.6984584516640034, rel=0.01)


def test_F_uniform_view_emits_zero_step_edges(tmp_path):
    import cv2
    import channels_placemap.placemap as PM
    import channels_placemap.continuity as CT

    rng = np.random.default_rng(0)
    img = np.clip(128 + rng.normal(0, 2, (96, 128, 1)), 0, 255)
    img = np.repeat(img, 3, axis=2).astype(np.uint8)
    p = str(tmp_path / "uniform.png")
    cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    pm = PM.build_place_map(p, view_id="uniform:f", object_id="uniform")
    assert len(pm.places) > 0
    geoms = CT.build_channel_geometries(pm, p)
    step_kinds = {"contrast_step", "texture_boundary", "fold_step",
                  "surface_fold"}
    fired = [e.kind for g in geoms.values() for e in g.edges
             if e.kind in step_kinds]
    assert fired == []
