"""M58 / PART 2b -- F4: the oriented chromatic energy must reach the NODE, not just the mask.

Measured on apple1/000-000 before the fix: a chromatic plane is the maximum of the oriented
quadrature energy in **46.4%** of (theta, band, y, x) cells (by/lum mean energy ratio 0.94), so the
chromatic work was being computed -- but every node's own `theta`, `coh` and `energy` came from
`theta_marg` built on the LUMINANCE tensor alone.  A node that exists only because of an isoluminant
colour edge therefore reported the luminance orientation of its neighbourhood, which for such an
edge is typically unoriented.

The fix keeps the chromatic tensor as its own measurement and attaches `DenseNode.chroma =
(theta_c, coh_c)` to every node, read exactly as the luminance pair.  It is a SEPARATE registered
class (`DENSE_FIELD_CHROMA`), not two more columns of `DENSE_FIELD`: that vector's arity is a
contract with every stored field and cached graph, and widening it would silently reinterpret them.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import registries as R  # noqa: E402


def test_dense_field_arity_is_unchanged():
    """The contract that caught my first attempt: a stored field is seven columns, still."""
    assert len(R.POPULATION_SLOTS["DENSE_FIELD"]) == 7
    assert R.CONSTITUTIONAL_RANGES["DENSE_FIELD"] == (6.0, 8.0, 8.0, 8.0, 8.0, 8.0, 6.0)


def test_chroma_class_is_registered_separately():
    assert len(R.POPULATION_SLOTS["DENSE_FIELD_CHROMA"]) == 2
    assert len(R.POPULATION_AXES["DENSE_FIELD_CHROMA"]) == 2
    names = [s.name for s in R.POPULATION_SLOTS["DENSE_FIELD_CHROMA"]]
    assert names == ["theta_c", "coh_c"]
