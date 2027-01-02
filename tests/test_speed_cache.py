"""Speedup Step 4 parity: disk layer cache.

Cached results must be bit-identical to recomputation, and key
changes (input / config / defining-code edits) must miss.
"""
import os

import numpy as np

from consensus.consensus import ConsensusConfig, compute_boundary_layers
from consensus.layer_cache import (load_arrays, load_npy, load_pickle,
                                   make_key, save_arrays, save_npy,
                                   save_pickle)


def _frame(rng, shape=(96, 128)):
    img = (rng.rand(*shape, 3) * 255).astype(np.uint8)
    # add structure so layers are non-trivial
    img[20:60, 30:90] = rng.randint(0, 255, (40, 60, 3)).astype(np.uint8)
    flow = rng.randn(*shape, 2).astype(np.float64)
    return img, flow


def test_layers_cache_hit_identical(tmp_path, monkeypatch):
    monkeypatch.setenv("PERCEPT6_LAYER_CACHE_DIR", str(tmp_path))
    rng = np.random.RandomState(0)
    img, flow = _frame(rng)
    a = compute_boundary_layers(img, flow=flow, flow_bwd=flow)
    files1 = sorted(os.listdir(tmp_path))
    assert files1, "first compute must populate the cache"
    b = compute_boundary_layers(img, flow=flow, flow_bwd=flow)
    for name in ("cause", "strength", "luminance", "colour", "texture",
                 "motion", "shadow", "cause_raw"):
        va, vb = getattr(a, name), getattr(b, name)
        if va is None:
            assert vb is None, name
        else:
            assert np.array_equal(np.asarray(va), np.asarray(vb)), name
    assert a.available == b.available


def test_layers_cache_miss_on_input_change(tmp_path, monkeypatch):
    monkeypatch.setenv("PERCEPT6_LAYER_CACHE_DIR", str(tmp_path))
    rng = np.random.RandomState(1)
    img, flow = _frame(rng)
    compute_boundary_layers(img, flow=flow)
    n1 = len(os.listdir(tmp_path))
    img2 = img.copy()
    img2[10, 10] = (255 - img2[10, 10].astype(int)).astype(np.uint8)
    compute_boundary_layers(img2, flow=flow)
    assert len(os.listdir(tmp_path)) > n1


def test_layers_cache_miss_on_cfg_change(tmp_path, monkeypatch):
    monkeypatch.setenv("PERCEPT6_LAYER_CACHE_DIR", str(tmp_path))
    rng = np.random.RandomState(2)
    img, flow = _frame(rng)
    compute_boundary_layers(img, flow=flow)
    n1 = len(os.listdir(tmp_path))
    cfg = ConsensusConfig()
    object.__setattr__(cfg, "texture_sigma", 9.9) \
        if hasattr(cfg, "__dataclass_params__") else None
    try:
        cfg.texture_sigma = 9.9
    except Exception:
        pass
    compute_boundary_layers(img, flow=flow, cfg=cfg)
    assert len(os.listdir(tmp_path)) > n1


def test_small_frames_bypass_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PERCEPT6_LAYER_CACHE_DIR", str(tmp_path))
    rng = np.random.RandomState(3)
    img = (rng.rand(24, 32, 3) * 255).astype(np.uint8)  # 768 px < 4096
    compute_boundary_layers(img)
    assert not os.path.exists(str(tmp_path)) or \
        len(os.listdir(tmp_path)) == 0


def test_cache_roundtrips_and_code_tag_invalidation(tmp_path, monkeypatch):
    monkeypatch.setenv("PERCEPT6_LAYER_CACHE_DIR", str(tmp_path))
    arr = np.arange(12, dtype=np.float64).reshape(3, 4)
    save_pickle("t", "k1", {"a": arr})
    assert np.array_equal(load_pickle("t", "k1")["a"], arr)
    save_arrays("t", "k2", {"flow": arr, "flow_bwd": arr * 2})
    got = load_arrays("t", "k2", ("flow", "flow_bwd"))
    assert np.array_equal(got["flow_bwd"], arr * 2)
    save_npy("t", "k3", arr)
    assert np.array_equal(load_npy("t", "k3"), arr)
    # missing entries are soft misses, never exceptions
    from consensus.layer_cache import _MISS
    assert load_pickle("t", "absent") is _MISS
    assert load_arrays("t", "absent", ("x",)) is None
    assert load_npy("t", "absent") is None
    # defining-code tag: editing the file changes the key
    code = tmp_path / "mod.py"
    code.write_text("x = 1\n")
    k1 = make_key("t", [b"data"], files=[str(code)])
    code.write_text("x = 2  # changed\n")
    k2 = make_key("t", [b"data"], files=[str(code)])
    assert k1 != k2
    assert make_key("t", [b"data"], files=[str(code)]) == k2
