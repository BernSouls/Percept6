"""M60 / PART 7 — `DenseNode.chroma` is WIRED, and the flag off is byte-identical.

THE DEFECT: `DENSE_FIELD_CHROMA` has been fully registered since M58/F4 -- two slot specs, two
population axes, a constitutional range and a circular cycle -- and `DenseNode.chroma` carries
(theta_c, coh_c) on every node that measured it.  **Nothing in the tree ever emitted one.**  A
registered class with no emitter cannot be scored, cannot be calibrated and cannot be
accounted for; it is the same defect PART 2c found in `Onset`, and it is what the directive
names as "wire DenseNode.chroma".

THE FIX, and what it is NOT:
  * the reading travels WITH its node, in a parallel map keyed by the node id -- the SAME
    places, ONE node, both readings;
  * it is NOT a second node: minting one would double every place's node mass and charge the
    same physical content twice, which is exactly the dedupe rule the contour work established;
  * it is NOT in `values`: DENSE_FIELD's arity is a contract and every stored field has seven
    columns.

Every "flag off" test here fails on a build that emits unconditionally.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_the_class_is_registered_with_the_kernel_it_will_be_compared_by():
    from core.registries import (POPULATION_SLOTS, POPULATION_AXES,
                                 CONSTITUTIONAL_RANGES, CIRCULAR_CYCLE_LENGTHS,
                                 DENSE_FIELD_CHROMA_CLASS)
    assert len(POPULATION_SLOTS[DENSE_FIELD_CHROMA_CLASS]) == 2
    assert len(POPULATION_AXES[DENSE_FIELD_CHROMA_CLASS]) == 2
    assert DENSE_FIELD_CHROMA_CLASS in CONSTITUTIONAL_RANGES
    assert DENSE_FIELD_CHROMA_CLASS in CIRCULAR_CYCLE_LENGTHS
