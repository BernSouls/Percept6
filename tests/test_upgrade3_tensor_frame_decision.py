"""Upgrade #3 decision pins: the pooled-tensor frame candidate was
evaluated (docs/tensor_frame_eval.md) and DROPPED -- fewer jumps
pooled by <=1% (noise) but video TPR regressed, failing the
pre-registered keep rule.  The shipped radial/polarity blend is
the only frame; the tensor modes must not silently exist."""
import pytest

import channels_placemap.placemap as PM
from channels_placemap.placemap_readouts import _directed_frame


def test_tensor_frame_modes_do_not_exist():
    with pytest.raises(ValueError, match="unknown frame_mode"):
        PM.build_place_map("nonexistent.png", view_id="u3:0",
                           object_id="u3", frame_mode="tensor")
    with pytest.raises(ValueError, match="unknown frame_mode"):
        PM.build_place_map("nonexistent.png", view_id="u3:0",
                           object_id="u3", frame_mode="tensor_pol")


def test_shipped_frame_has_no_tensor_slot():
    import inspect
    params = inspect.signature(_directed_frame).parameters
    assert "tensor_phi" not in params and "tensor_conf" not in params
    # the shipped blend itself still behaves (radial fallback at
    # zero coherence; polarity wins near the centroid when coherent)
    import math
    assert _directed_frame(10.0, 0.0, 0.0, 0.0, r_norm=1.0,
                           polarity=math.pi / 2, coherence=0.0) == 0.0
    near = _directed_frame(1.0, 0.0, 0.0, 0.0, r_norm=0.0,
                           polarity=math.pi / 2, coherence=1.0)
    assert abs(near - math.pi / 2) < 1e-9
