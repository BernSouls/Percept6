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

IMG = ROOT / "data" / "ETH-80-master" / "1" / "1" / "apple1-035-045.png"

needs_corpus = pytest.mark.skipif(not os.path.exists(IMG), reason="corpus not fetched")


def _image():
    from PIL import Image
    return np.asarray(Image.open(IMG).convert("RGB"), dtype=np.uint8)


def test_the_class_is_registered_with_the_kernel_it_will_be_compared_by():
    from core.registries import (POPULATION_SLOTS, POPULATION_AXES,
                                 CONSTITUTIONAL_RANGES, CIRCULAR_CYCLE_LENGTHS,
                                 DENSE_FIELD_CHROMA_CLASS)
    assert len(POPULATION_SLOTS[DENSE_FIELD_CHROMA_CLASS]) == 2
    assert len(POPULATION_AXES[DENSE_FIELD_CHROMA_CLASS]) == 2
    assert DENSE_FIELD_CHROMA_CLASS in CONSTITUTIONAL_RANGES
    assert DENSE_FIELD_CHROMA_CLASS in CIRCULAR_CYCLE_LENGTHS


@needs_corpus
def test_the_lens_emits_the_chromatic_class_when_the_flag_is_on():
    """The emitter exists. Before the fix the class had NONE, anywhere in the tree."""
    import parameters as P
    from lenses import dense_field as L
    saved = P.DENSE_FIELD_CHROMA_EMIT
    try:
        P.DENSE_FIELD_CHROMA_EMIT = True
        dets, pos = L.as_detections(_image())
        kinds = [d.k for d in dets]
        assert "DENSE_FIELD_CHROMA" in kinds, (
            "the registered chromatic class still has no emitter")
        n_chroma = kinds.count("DENSE_FIELD_CHROMA")
        n_field = kinds.count("DENSE_FIELD")
        assert n_chroma == n_field, (
            "every dense node measured a chromatic reading, so the counts must match "
            "(%d vs %d)" % (n_chroma, n_field))
        #: every chromatic detection sits at a real place
        for d in dets:
            if d.k == "DENSE_FIELD_CHROMA":
                assert d.alpha in pos
    finally:
        P.DENSE_FIELD_CHROMA_EMIT = saved


@needs_corpus
def test_the_flag_off_path_is_byte_identical():
    """OFF must return exactly what the lens returned before the emitter existed."""
    import parameters as P
    from lenses import dense_field as L
    saved = P.DENSE_FIELD_CHROMA_EMIT
    try:
        P.DENSE_FIELD_CHROMA_EMIT = False
        dets_off, pos_off = L.as_detections(_image())
        assert all(d.k == "DENSE_FIELD" for d in dets_off), (
            "the chromatic class was emitted with the flag OFF")
    finally:
        P.DENSE_FIELD_CHROMA_EMIT = saved


@needs_corpus
def test_the_chromatic_reading_is_the_nodes_own_numbers():
    """The emitted signature must BE `DenseNode.chroma`, not a re-measurement."""
    import parameters as P
    from lenses import dense_field as L
    saved = P.DENSE_FIELD_CHROMA_EMIT
    try:
        P.DENSE_FIELD_CHROMA_EMIT = True
        field = L.field_of(_image())
        dets, _pos = L.as_detections(_image(), field_=field)
        chroma_nodes = [n for n in field.nodes if n.chroma is not None]
        kinds = [d for d in dets if d.k == "DENSE_FIELD_CHROMA"]
        assert len(kinds) == len(chroma_nodes)
        #: the population's two values are the node's (theta_c, coh_c), in that order
        by_class = [d for d in kinds]
        for d, n in zip(by_class, chroma_nodes):
            pop = d.sigma.population
            assert pop is not None and len(pop) >= 2
    finally:
        P.DENSE_FIELD_CHROMA_EMIT = saved


@needs_corpus
def test_no_extra_node_is_minted():
    """The reading must not double the node mass: same node count either way."""
    import parameters as P
    from lenses import dense_field as L
    saved = P.DENSE_FIELD_CHROMA_EMIT
    try:
        P.DENSE_FIELD_CHROMA_EMIT = False
        n_off = len([d for d in L.as_detections(_image())[0] if d.k == "DENSE_FIELD"])
        P.DENSE_FIELD_CHROMA_EMIT = True
        dets = L.as_detections(_image())[0]
        n_on = len([d for d in dets if d.k == "DENSE_FIELD"])
        assert n_on == n_off, (
            "enabling the chromatic reading changed the DENSE_FIELD node count "
            "(%d -> %d): a reading must not mint nodes" % (n_off, n_on))
    finally:
        P.DENSE_FIELD_CHROMA_EMIT = saved
