"""Real pixel-to-correspondence smoke without ETH-80 or the old recognizer."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

import parameters as P
from matching.m70 import CHANNELS, continuity, frontend, placemap


def _image(path):
    image = Image.new("RGB", (80, 80), (18, 18, 18))
    draw = ImageDraw.Draw(image)
    draw.polygon([(14, 16), (61, 12), (68, 38), (55, 65), (20, 62)],
                 fill=(180, 81, 45))
    draw.rectangle((28, 24, 50, 47), fill=(45, 130, 160))
    draw.line((24, 54, 54, 59), fill=(225, 219, 139), width=2)
    image.save(path)


def test_image_to_segregated_structural_match_in_clean_process(tmp_path):
    path = tmp_path / "view.png"
    _image(path)
    script = """
import sys
from importlib.abc import MetaPathFinder
import parameters as P
P.MATCH_M70_ENABLED = True
# Old join flags deliberately on: M70 must not touch either module.
P.PLACEMENT_DENSE_JOIN = True
P.PLACEMENT_DENSE_FIELD = True

class DenyLegacy(MetaPathFinder):
    def find_spec(self, fullname, *args):
        if (fullname.split('.')[0] in {'consolidator', 'memory', 'learning', 'work', 'Topology'}
                or fullname == 'orchestration.pipeline'
                or (fullname.startswith('matching.') and
                    not fullname.startswith('matching.m70') and
                    fullname not in {'matching.core_digests', 'matching.placement_cache'})):
            raise AssertionError(f'legacy dependency on M70 path: {fullname}')

sys.meta_path.insert(0, DenyLegacy())
from matching.m70 import CHANNELS
from matching.m70.recognition import ViewConfig, build_view, match_views
from matching.m70.frontend import load_view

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
                         env={**os.environ, "PLACEMENT_GRAPH_CACHE": str(tmp_path / "graphs")},
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr


def test_constancy_is_stored_and_used_by_colour_edges(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(P, "MATCH_M70_ENABLED", True)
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


def test_disabled_frontend_refuses_before_file_io(monkeypatch):
    monkeypatch.setattr(P, "MATCH_M70_ENABLED", False)
    with pytest.raises(RuntimeError, match="M70 is disabled"):
        frontend.load_view("nonexistent.png")


def test_dense_frontend_uses_linear_opponents_and_reflected_borders(monkeypatch):
    from perception import filters, local_difference
    import scipy.ndimage

    mid_red = np.asarray([[[128, 0, 0]]], dtype=np.uint8)
    encoded = filters.opponent_channels(mid_red)
    linear = filters.opponent_channels(mid_red, linear_chroma=True)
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
    field = local_difference.dense_field(pixels, scales=(0,), border_mode="reflect",
                                         linear_chroma=True)
    assert modes and set(modes) == {"reflect"}
    assert field.maps and all(np.all(np.isfinite(a)) for a in field.maps.values())
