"""[Commit 1] X-ray truth pins for scripts/inspect_channels.py panels.

The BOUNDARY panel must draw all 3 rings at the production sector
centers (placemap_v2_precompute: ring i at RING_RADII[i]*R, sector j
at (j+0.5)*2pi/8), and the SURFACE panel must label the actual v1
slots (placemap_readouts: [0:24] sector dense activity, [24]
roughness, [25] isotropy, [26] mean activity, [27] mean coherence,
[28,29] canonical fold, [30:33] shading gradient) -- not the legacy
mislabeled DoG/contrast/aniso layout.
"""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SRC = (ROOT / "scripts" / "inspect_channels.py").read_text(encoding="utf-8")
READOUTS = (ROOT / "channels_placemap" / "placemap_readouts.py").read_text(
    encoding="utf-8")

from channels_placemap.placemap_v2_precompute import (  # noqa: E402
    RING_RADII, SECTOR_CENTERS)


def _panel_src(name):
    start = SRC.index(f"def {name}")
    nxt = SRC.find("\ndef ", start + 1)
    return SRC[start:] if nxt < 0 else SRC[start:nxt]


def test_production_geometry_is_3_rings_8_sectors_at_centers():
    assert len(RING_RADII) == 3
    assert len(SECTOR_CENTERS) == 8
    for j, c in enumerate(SECTOR_CENTERS):
        assert abs(c - (j + 0.5) * 2 * math.pi / 8) < 1e-12


def test_boundary_panel_draws_all_rings_at_sector_centers():
    body = _panel_src("panel_boundary")
    assert "len(RING_RADII)" in body          # iterates every ring
    assert "SECTOR_CENTERS[k]" in body        # production centers
    assert "0.35 * r" not in body             # legacy 2-ring radii gone
    assert "0.62 * r" not in body
    assert "k * math.pi / 8" not in body      # legacy 22.5deg spacing gone
    assert "(8, 16)" not in body              # legacy 2-ring cols gone


def test_surface_readout_slot_mapping_anchor():
    # production assignments the panel labels must mirror (n24 = 24)
    assert "surface[:n24] = _pool(act_map)" in READOUTS          # [0:24]
    assert "surface[n24] = float(np.clip(surface[:n24].std()" in READOUTS  # [24]
    assert "surface[n24 + 4] = c2 * sc2 + s2 * ss2" in READOUTS  # [28] fold
    assert "surface[n24 + 5] = -c2 * ss2 + s2 * sc2" in READOUTS  # [29] fold
    #: [Commit B/F14] scale source is the per-place _pm_scale
    #: (support_r / SUPPORT_FRAC), not view extent; [H6] the
    #: assignment subtracts the shade floor before scaling.
    assert "surface[n24 + 6] = (max(0.0, q - _shade_floor_eff) * _pm_scale" in READOUTS  # [30]


def test_surface_panel_labels_actual_v1_slots():
    body = _panel_src("panel_surface")
    for needle in ("S[:, 24]", "S[:, 25]", "S[:, 26]", "S[:, 27]",
                   "S[:, 28]", "S[:, 29]", "S[i, 30]", "[30:33]",
                   "atan2(S[i, 29], S[i, 28])",      # fold, canonical frame
                   "atan2(S[i, 32], S[i, 31])"):     # shading, directed frame
        assert needle in body, needle
    for stale in ("fine DoG [0]", "contrast [3] (log-lum std)", "patchiness",
                  "aniso [6]",
                  "S[:, 7:10]"):
        assert stale not in body, stale


def _load_inspect():
    spec = importlib.util.spec_from_file_location(
        "inspect_channels_under_test", ROOT / "scripts" / "inspect_channels.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_panels_render_on_synthetic_pm(tmp_path):
    ic = _load_inspect()
    rng = np.random.default_rng(0)
    pm = {"image": np.zeros((64, 64, 3), np.uint8),
          "anchors": np.array([[20.0, 20.0], [40.0, 40.0], [32.0, 48.0]]),
          "mats": {"BOUNDARY": rng.random((3, 58)),
                   "SURFACE": rng.random((3, 33))},
          "support": 10.0,
          "frame_angle": np.array([0.3, -0.2, 1.0]),
          "flags": {}}
    p1 = ic.panel_boundary(pm, {"BOUNDARY": []},
                           {"BOUNDARY": {}}, None, "syn", 1, str(tmp_path))
    p2 = ic.panel_surface(pm, {"SURFACE": []},
                          {"SURFACE": {}}, None, "syn", 1, str(tmp_path))
    assert Path(p1).exists() and Path(p2).exists()
