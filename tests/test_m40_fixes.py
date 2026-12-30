"""[M40] Part 1: the six fixes, each pinned by a test that goes RED if the fix is reverted.

The tests read the SHIPPED modules and, where a real cell is needed, the committed M39 records
(`data/placement_records_m39.npz` / `..._m39q.npz`) rather than a fixture -- a record is what the
door actually reads, and the view-selection defect is a defect about which RECORD the matcher is
handed.

    item 1  recognise() hands the matcher the BAG DOOR's best view, not view 0
    item 2  the object descriptor's population follows PLACEMENT_DENSE_FIELD
    item 3  a directed relation stored only in reverse earns no forward credit
    item 4  b* gets its own bin edges, in a separate file, behind a flag
    item 5  the SHAPE group reads its registered spans and its own column weights
    item 6  the small ones: coherence kept, the KP doc, the fragment arity
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]



# --------------------------------------------------------------------------- shared fixtures


# --------------------------------------------------------------------------- item 1


# --------------------------------------------------------------------------- item 2


# --------------------------------------------------------------------------- item 3


# --------------------------------------------------------------------------- item 4


# --------------------------------------------------------------------------- item 5


# --------------------------------------------------------------------------- item 6
def test_6_axial_features_keeps_coherence() -> None:
    """RED on revert: `X[:, 2:]` dropped the coherence column, the one an axial read needs."""
    from mechanisms.fixed_features.local_difference import _axial_features
    rng = np.random.default_rng(20261118)
    M = rng.random((5, 7))
    idx = np.arange(5)
    out = _axial_features(M, idx)
    assert out.shape == (5, 8), out.shape
    assert np.allclose(out[:, 0], np.cos(2.0 * M[:, 0]))
    assert np.allclose(out[:, 1], np.sin(2.0 * M[:, 0]))
    assert np.allclose(out[:, 2], M[:, 1]), "coherence is not carried"
    assert np.allclose(out[:, 3:], M[:, 2:])




# --------------------------------------------------------------------------- 3b's rule
