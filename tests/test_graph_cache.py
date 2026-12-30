"""Content, settings, and source identity for the graph writer cache."""

import numpy as np

import mechanisms.contracts._text as P
import mechanisms.fixed_features.cache as cache
from mechanisms.fixed_features.build import ImageGraph


def test_graph_cache_reuses_identical_pixels_and_invalidates_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    builds = []

    def build(image, name):
        builds.append(image.copy())
        return ImageGraph(name, None, {}, {})

    monkeypatch.setattr(cache, "build_graph", build)
    pixels = np.zeros((4, 5, 3), dtype=np.uint8)
    first = cache.get_or_build(pixels)
    assert cache.get_or_build(pixels.copy()) is first
    cache._read_or_build.cache_clear()
    assert cache.get_or_build(pixels).name == first.name
    assert len(builds) == 1  # disk hit, not just the in-process cache

    key = cache.key_for(pixels)
    assert key != cache.key_for(pixels.reshape(5, 4, 3))
    assert key != cache.key_for(pixels.astype(np.int8))
    pixels[0, 0, 0] = 1
    assert cache.get_or_build(pixels).name != first.name
    monkeypatch.setattr(P, "FE_PLACE_LAYER", not P.FE_PLACE_LAYER)
    cache.get_or_build(pixels)
    assert len(builds) == 3


def test_graph_source_identity_ignores_matching_code(tmp_path):
    graph = tmp_path / "graph"
    graph.mkdir()
    writer = graph / "build.py"
    writer.write_bytes(b"v = 1\n")
    base = cache.frontend_source_digest(tmp_path)
    (tmp_path / "matching").mkdir()
    (tmp_path / "matching" / "reader.py").write_text("v = 9\n")
    assert cache.frontend_source_digest(tmp_path) == base
    writer.write_bytes(b"v = 1\r\n")
    assert cache.frontend_source_digest(tmp_path) == base
    writer.write_bytes(b"v = 2\n")
    assert cache.frontend_source_digest(tmp_path) != base


def test_graph_cache_normalizes_strided_pixels(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    strided = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)[::-2, ::2]
    contiguous = np.ascontiguousarray(strided)
    assert not strided.flags.c_contiguous
    assert cache.key_for(strided) == cache.key_for(contiguous)
    builds = []

    def build(image, name):
        assert image.flags.c_contiguous
        np.testing.assert_array_equal(image, contiguous)
        builds.append(name)
        return ImageGraph(name, None, {}, {})

    monkeypatch.setattr(cache, "build_graph", build)
    assert cache.get_or_build(strided) is cache.get_or_build(contiguous)
    assert len(builds) == 1
