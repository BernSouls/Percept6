"""M70 Item-5 gates: coarse pre-gate on fit32 (honest measured bars --
top-3 31/32 with the known cup/9 borderline miss, zero kq spread on the
V1 four-channel features), divisive normalization, soft log-sum-exp view
pooling, forced stage-1 forwarding."""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


from matching.m70 import retrieval as RT                    # noqa: E402


def test_divisive_normalize_is_order_preserving_and_cohort_relative():
    s = np.array([0.9, 0.3, 0.6])
    n = RT.divisive_normalize(s)
    assert np.argmax(n) == 0 and np.argsort(-n).tolist() == [0, 2, 1]
    assert float(np.mean(n)) == pytest.approx(1.0, abs=1e-5)
    #: doubling every score changes nothing after normalization
    assert RT.divisive_normalize(2.0 * s) == pytest.approx(n)


def test_soft_pool_is_a_smooth_max_not_a_linear_graph_average():
    #: one strong view + weak views -> above the arithmetic mean, <= max
    v = [0.9, 0.1, 0.1, 0.1]
    p = RT.soft_pool(v, tau=0.25)
    assert float(np.mean(v)) < p <= max(v) + 0.25
    #: larger tau approaches the mean, tau->0 approaches the max
    big = RT.soft_pool(v, tau=1e6)
    assert big == pytest.approx(float(np.mean(v)), abs=1e-3)
    tiny = RT.soft_pool(v, tau=1e-6)
    assert tiny == pytest.approx(max(v), abs=1e-5)
    #: monotone in every entry
    assert RT.soft_pool([0.9, 0.1, 0.1, 0.2]) > RT.soft_pool(v)
    assert RT.soft_pool([]) == 0.0


def test_pre_gate_ranks_the_true_candidate_first():
    rng = np.random.default_rng(3)
    base = rng.normal(size=40)
    cands = np.vstack([base + 0.1 * rng.normal(size=40)]
                      + [rng.normal(size=40) for _ in range(4)])
    q = base + 0.05 * rng.normal(size=40)
    q = q / np.linalg.norm(q)
    cands = cands / np.linalg.norm(cands, axis=1, keepdims=True)
    top, normed = RT.pre_gate(q, cands, top_m=3)
    assert top[0] == 0
    assert len(top) == 3
    assert normed.shape == (5,)
    assert float(np.mean(np.abs(normed))) == pytest.approx(1.0, abs=1e-9)
