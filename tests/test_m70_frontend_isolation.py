"""Real pixel-to-correspondence smoke without ETH-80 or the old recognizer."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

import contracts._text as P
from contracts.contracts import CHANNELS
import channels_placemap.continuity as continuity
import fixed_features.frontend as frontend
import channels_placemap.placemap as placemap


def _image(path, *, size=80):
    image = Image.new("RGB", (80, 80), (18, 18, 18))
    draw = ImageDraw.Draw(image)
    draw.polygon([(14, 16), (61, 12), (68, 38), (55, 65), (20, 62)],
                 fill=(180, 81, 45))
    draw.rectangle((28, 24, 50, 47), fill=(45, 130, 160))
    draw.line((24, 54, 54, 59), fill=(225, 219, 139), width=2)
    image.resize((size, size), Image.Resampling.LANCZOS).save(path)


def test_image_to_segregated_structural_match_in_clean_process(tmp_path):
    path = tmp_path / "view.png"
    # Keep the cold-cache subprocess smoke small; C1 exercises 128px.
    _image(path, size=40)
    script = """
import sys
from importlib.abc import MetaPathFinder
class DenyLegacy(MetaPathFinder):
    def find_spec(self, fullname, *args):
        if (fullname.split('.')[0] in {'eth80_frontend', 'derived_lenses', 'sensory_floor',
                                      'action', 'consolidator', 'memory', 'learning',
                                      'work', 'Topology', '_bootstrap',
                                      'matching', 'p6ext', 'graph',
                                      'mechanisms', 'core', 'lenses', 'perception',
                                      'parameters', 'dynamics'}
                or fullname == 'orchestration.pipeline'):
            raise AssertionError(f'legacy dependency on pre-cutover path: {fullname}')

sys.meta_path.insert(0, DenyLegacy())
from contracts.contracts import CHANNELS
from similarity_scoring.recognition import ViewConfig, build_view, match_views
from fixed_features.frontend import load_view

pixel_path = sys.argv[1]
raw = load_view(pixel_path)
assert raw.graph.sigs and raw.graph.subgraph.anchor_of_node
assert raw.graph.node_positions and raw.fields.dense.nodes
assert all(sig[0] != 'DENSE_FIELD' for sig in raw.graph.sigs.values())
view = build_view(pixel_path, view_id='example', object_id='shape',
                  config=ViewConfig(edge_graph_mode='knn'))
assert tuple(view.channels) == CHANNELS
assert all(ch.place_ids == view.places.place_ids for ch in view.channels.values())
edge_kinds = {tuple(sorted({e.kind for e in ch.edges})) for ch in view.channels.values()}
assert len(edge_kinds) == len(CHANNELS), edge_kinds
result = match_views(view, view)
assert len(result['alignment'].pairs) >= 8
assert set(result['scores']['by_channel']) == set(CHANNELS)
assert all(s > 0 for s in result['scores']['by_channel'].values())
"""
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run([sys.executable, "-c", script, str(path)], cwd=root,
                         env={**os.environ, "PERCEPT_GRAPH_CACHE": str(tmp_path / "graphs")},
                         capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr


def test_constancy_is_stored_and_used_by_colour_edges(tmp_path, monkeypatch):
    from types import SimpleNamespace

    path = tmp_path / "colour.png"
    _image(path)
    with Image.open(path) as im:
        pixels = np.asarray(im)
    anchors = {i: (float(12 + i % 11 * 5), float(12 + i // 11 * 5)) for i in range(121)}
    graph = SimpleNamespace(subgraph=SimpleNamespace(anchor_of_node=anchors),
                            sigs={}, node_positions={})
    view = frontend.ViewInput(frontend.ViewFields(pixels, SimpleNamespace(nodes=(), maps={})), graph)
    monkeypatch.setattr(frontend, "load_view", lambda path: view)
    monkeypatch.setattr(frontend, "load_fields", lambda path: view.fields)
    raw = placemap.build_place_map(path, view_id="v", object_id="o", target=24)
    corrected = placemap.build_place_map(path, view_id="v", object_id="o", target=24,
                                          colour_constancy="grey_world")
    assert raw.places == corrected.places
    assert any(a.colour != b.colour for a, b in zip(raw.readouts, corrected.readouts))
    for a, b in zip(raw.readouts, corrected.readouts):
        assert a.boundary == b.boundary and a.surface == b.surface and a.structure == b.structure
    restored = type(corrected).from_dict(corrected.to_dict())
    assert restored == corrected
    original = continuity._emit_colour
    expected = placemap.colour_fields(pixels, "grey_world")
    calls = []

    def check(*args, **kwargs):
        for actual, plane in zip(args[8:11], expected):
            np.testing.assert_array_equal(actual, plane)
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(continuity, "_emit_colour", check)
    continuity.build_channel_geometries(restored, path)
    assert calls


def test_dense_frontend_uses_linear_opponents_and_reflected_borders(monkeypatch):
    import fixed_features.filters as filters
    import fixed_features.local_difference as local_difference
    import scipy.ndimage

    mid_red = np.asarray([[[128, 0, 0]]], dtype=np.uint8)
    encoded = filters.opponent_channels(mid_red, linear_chroma=False)
    linear = filters.opponent_channels(mid_red)
    np.testing.assert_array_equal(encoded[..., 0], linear[..., 0])
    assert linear[0, 0, 1] == pytest.approx(float(filters.srgb_to_linear(np.array(128 / 255))))
    assert linear[0, 0, 1] < encoded[0, 0, 1]

    filter_ = scipy.ndimage.gaussian_filter
    modes = []

    def record(*args, **kwargs):
        modes.append(kwargs.get("mode"))
        return filter_(*args, **kwargs)

    monkeypatch.setattr(scipy.ndimage, "gaussian_filter", record)
    pixels = np.full((24, 24, 3), 30, dtype=np.uint8)
    pixels[6:18, 7:16] = (128, 24, 10)
    field = local_difference.dense_field(pixels, scales=(0,))
    assert modes and set(modes) == {"reflect"}
    assert field.maps and all(np.all(np.isfinite(a)) for a in field.maps.values())


def test_dense_cache_keys_only_dense_settings(tmp_path, monkeypatch):
    import fixed_features.local_difference as dense

    path = tmp_path / "source.png"
    _image(path)
    calls = []
    monkeypatch.setattr(dense, "dense_field", lambda rgb: calls.append(rgb) or object())
    before = frontend.load_fields(path)
    monkeypatch.setattr(P, "FE_PLACE_LAYER", not P.FE_PLACE_LAYER)
    assert frontend.load_fields(path) is before
    monkeypatch.setattr(P, "LUM_ADAPT_A", P.LUM_ADAPT_A + 0.01)
    assert frontend.load_fields(path) is not before
    monkeypatch.setattr(P, "GREY_FORM", "lstar")
    frontend.load_fields(path)
    assert len(calls) == 3


def test_grey_world_keeps_linear_channel_ratios_at_highlights():
    """[Build F3 / #3] Grey-world gains are applied in LINEAR light with
    per-pixel saturation clipping -- NOT a global peak rescale.

    The previous pin expected `gain_adjusted / peak` (a global rescale),
    which multiplied every unclipped pixel by 1/peak and shifted a*, b*
    exposure-dependently -- the exact behaviour audit #3 and
    `test_border_illuminant_does_not_rescale_global_peak` rule out.
    The audited contract: channel ratios are preserved up to the
    per-pixel clip at 1.0 (sensor saturation), so a pixel below the
    clip matches the gains-only Lab exactly, and clipped channels sit
    exactly at the saturated value.
    """
    from fixed_features.filters import srgb_to_linear

    # A mostly red field gives blue and green gains > 1 at the white highlight.
    rgb = np.full((4, 4, 3), (230, 70, 45), dtype=np.uint8)
    rgb[0, 0] = (255, 255, 255)
    rgb[0, 1] = (238, 225, 210)
    lin = srgb_to_linear(rgb.astype(float) / 255)
    means = lin.mean(axis=(0, 1))
    gains = means.mean() / means
    gain_adjusted = lin * gains
    peak = gain_adjusted.max()
    assert peak > 1 and np.sum(gain_adjusted > 1) >= 2
    clipped = np.clip(gain_adjusted, 0.0, 1.0)
    encoded = np.where(clipped <= 0.0031308, 12.92 * clipped,
                       1.055 * clipped ** (1 / 2.4) - 0.055)
    expected = placemap._rgb_to_lab(encoded * 255)
    np.testing.assert_allclose(placemap._rgb_to_lab(rgb, grey_world=True), expected,
                               atol=1e-10)
