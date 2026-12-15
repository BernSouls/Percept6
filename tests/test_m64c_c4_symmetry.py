"""M64-C / C4 guard test — lock in the symmetry invariants that PASS.

C4 found NO verified defects; these tests lock in the invariants that must not
regress:
  1. DETERMINISM: building the same image twice gives an identical graph
     (node count, edge count, and node-signature hash all equal).
  2. MIRROR POLARITY PRESERVATION: a left-right mirror preserves ON/OFF
     polarity exactly (biologically correct: mirror is a spatial flip, not a
     luminance inversion).

These are the two exact invariants C4 verified.  The intended non-equivariances
(chirality canonicalization, absolute place frames, nonlinear colour
constancy) are NOT asserted here — they are documented in
Topology/M64C_SYMMETRY.md and Topology/M64_C_REGISTER.md.

Fast: one object (apple/1), two graph builds (~60 s).
"""
import os
os.environ.setdefault("MATPLOTLIB_AGG", "1")
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "work" / "tools")]

import numpy as np
from PIL import Image
import pytest

import m64_c4_symmetry as C
import m58_labels as LB


def _image(obj):
    path = LB.image_path("data/ETH-80-master", obj, view="000-000")
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _graph(obj):
    img = _image(obj)
    return C._build(img, "guard_%s" % obj)


def test_c4_determinism_same_twice():
    """Building the same image twice yields an identical graph."""
    if not Path("data/ETH-80-master").exists():
        pytest.skip("ETH-80 corpus is not present in this checkout")
    g1 = _graph("apple/1")
    g2 = _graph("apple/1")
    assert len(g1.sigs) == len(g2.sigs)
    assert len(g1.subgraph.edges) == len(g2.subgraph.edges)
    assert C._graph_hash(g1) == C._graph_hash(g2)


def test_c4_mirror_preserves_polarity():
    """A left-right mirror preserves ON/OFF polarity exactly."""
    if not Path("data/ETH-80-master").exists():
        pytest.skip("ETH-80 corpus is not present in this checkout")
    img = _image("apple/1")
    g_base = C._build(img, "guard_base")
    g_mir = C._build(C._mirror(img), "guard_mir")
    base_pol = C._slot_values(g_base, "Polarity", "signed")
    mir_pol = C._slot_values(g_mir, "Polarity", "signed")
    # polarity must be present and preserved exactly under mirror
    assert base_pol, "base graph has no Polarity nodes"
    from collections import Counter

    bh = Counter(round(v, 3) for v in base_pol)
    rh = Counter(round(v, 3) for v in mir_pol)
    tot = sum(rh) or 1
    residual = sum(abs(bh.get(k, 0) - rh.get(k, 0)) for k in set(bh) | set(rh)) / tot
    assert residual == 0.0, "mirror polarity residual %.4f != 0" % residual
