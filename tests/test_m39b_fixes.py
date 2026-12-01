"""M39B -- the design pass: item 2 (an unmeasured axis abstains), item 5 (cache keys), item 6.

Item 1's tests live in `tests/test_m39_dense.py` beside the mechanism they guard; the dense join's
new parameters are exercised here because they are new surface.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pytest


# --------------------------------------------------------------------------- item 2
def _axes():
    from core.population import PopAxis
    return (PopAxis(name="a", n_bins=4, weight=1.0),
            PopAxis(name="b", n_bins=4, weight=1.0))


FLAT = [0.25, 0.25, 0.25, 0.25]
BUMP = [0.7, 0.3, 0.0, 0.0]
OTHER = [0.0, 0.3, 0.7, 0.0]


def test_2_a_self_comparison_is_one_whenever_one_axis_is_informative() -> None:
    """RED on the M38 rule: a flat axis was averaged in as 0.0, so a node did not match itself."""
    from core.population import population_similarity, population_similarity_measured
    axes = _axes()
    for pop in ((BUMP, BUMP), (FLAT, BUMP), (FLAT, FLAT), (OTHER, BUMP)):
        assert population_similarity(pop, pop, axes) is None if pop == (FLAT, FLAT) else \
            population_similarity(pop, pop, axes) == 1.0, pop
    # coverage: an axis flat on one side is excluded AND counted
    sim, cov = population_similarity_measured((FLAT, BUMP), (BUMP, BUMP), axes)
    assert sim == 1.0 and cov == 0.5


def test_2_an_all_flat_population_is_undefined_not_zero_and_not_one() -> None:
    from core.population import aligned_population_similarity, population_similarity
    axes = _axes()
    assert population_similarity((FLAT, FLAT), (FLAT, FLAT), axes) is None
    assert aligned_population_similarity((FLAT, FLAT), (FLAT, FLAT), axes) is None
    # a layout mismatch is NOT a missing reading: it is "not comparable" and stays 0.0
    assert population_similarity((FLAT, FLAT), (FLAT,), axes) == 0.0


def test_2_the_scalar_and_both_vector_forms_agree_on_every_case() -> None:
    """The three implementations of one kernel: scalar, the P block, the prune matrix."""
    from core.population import population_similarity
    from matching.joint_mcs import graded_matrix
    from matching.signature_matrix import population_similarity_block

    pops = [(BUMP, BUMP), (OTHER, BUMP), (FLAT, BUMP), (FLAT, FLAT), (OTHER, OTHER)]
    blk = population_similarity_block(pops, pops, _axes())
    mat = graded_matrix([[np.asarray(v) for v in p] for p in pops],
                        [[np.asarray(v) for v in p] for p in pops], _axes())
    for i, pa in enumerate(pops):
        for j, pb in enumerate(pops):
            s = population_similarity(pa, pb, _axes())
            b, g = float(blk[i, j]), float(mat[i, j])
            if s is None:
                assert math.isnan(b) and math.isnan(g), (i, j, b, g)
            else:
                assert abs(b - s) < 1e-12 and abs(g - s) < 1e-12, (i, j, s, b, g)


def test_2_the_bins_block_is_where_an_unmeasured_population_goes() -> None:
    """The matrix is the node-weight matrix, so a NaN there would be a zero weight.

    A signature whose population has no informative axis is not a population-block member: it is
    keyed to the BINS block, which is exactly what the scalar similarity falls back to.
    """
    from matching.signature_matrix import _block_key
    import core.types as T

    axes = _axes()
    flat = T.TypedSignature(kind="CANONICAL", type_tag="t", hash_value=1,
                            class_="C", relation="r", quantized=(0.0, 0.5, 0.5, 0.0),
                            population=(tuple(FLAT), tuple(FLAT)))
    bump = T.TypedSignature(kind="CANONICAL", type_tag="t", hash_value=2,
                            class_="C", relation="r", quantized=(0.0, 0.5, 0.5, 0.0),
                            population=(tuple(BUMP), tuple(BUMP)))
    assert _block_key(bump, lambda c: axes)[0] == "P"
    assert _block_key(flat, lambda c: axes)[0] == "G"


def test_2_every_caller_handles_undefined() -> None:
    """The list of callers and what each does with `None` (documented, not assumed).

    * `core.types._population_skipping_absent`      -> None -> the next branch (bins)
    * `core.types._similarity_gaussian` strict      -> None -> the aligned branch, then bins
    * `core.types._similarity_gaussian` aligned     -> None -> skipped (`is not None and > 0`)
    * `core.types._similarity_linear` (both)        -> same as the Gaussian branches
    * `core.schema` edge population                 -> `_base is None` -> the bins path
    * `matching.joint_mcs.graded_matrix`            -> NaN   -> `argpartition(-S)` sorts it last
    * `matching.signature_matrix` P block           -> unreachable (see the key test above)
    """
    import inspect
    import core.types as T
    src = inspect.getsource(T)
    assert src.count("if _strict is not None:") == 2
    assert src.count("if _aligned is not None and _aligned > 0.0:") == 2
    assert "if _without_absent is not None:" in src
    import core.schema as S
    ssrc = inspect.getsource(S)
    assert "_base = population_similarity(" in ssrc
    assert "if _base is not None:" in ssrc


# --------------------------------------------------------------------------- item 1 parameters
def test_1_the_two_dense_join_parameters_are_declared_and_read() -> None:
    import parameters as P
    from matching import placement_join as PJ
    assert str(P.PLACEMENT_DENSE_OWNER_PLACES).lower() in ("all", "payload")
    #: [M44 / 1] `anchor` is the third and now the declared correspondence: candidates are the
    #: dense nodes of the anchor's partner place and of that partner's immediate neighbours.  The
    #: other two are kept and still selectable, because the M39/M40 arms are what the pinned tables
    #: in Topology/M44_REPORT.md compare against.
    assert str(P.PLACEMENT_DENSE_CORRESPONDENCE).lower() in ("anchor", "content", "geometry")
    assert str(P.PLACEMENT_DENSE_CORRESPONDENCE).lower() == "anchor", "the M44 default"
    # the default is the declared one, not a literal re-typed in the signature
    default = inspect_default = PJ.dense_wiring_credit.__defaults__
    assert None in default, "correspondence must default to the declared parameter"


def test_1_the_front_end_registers_both_switches() -> None:
    import eth80_frontend as F
    assert "PLACEMENT_DENSE_OWNER_PLACES" in F._FRONTEND_SWITCHES
    assert "PLACEMENT_DENSE_CORRESPONDENCE" in F._FRONTEND_SWITCHES


# --------------------------------------------------------------------------- item 5 (cache keys)
def test_5_every_named_switch_moves_the_graph_cache_key() -> None:
    """RED on the shipped tree for `INTERIOR_CHROMA_BARRIER`.

    Measured on `apple1-000-000`: flipping `INTERIOR_CHROMA_BARRIER` moved the graph from 917 nodes /
    3,260 edges to 940 / 3,371 -- and `key_for` did not move at all, because the flag was declared
    in no place the graph cache reads.  It keyed the interior FIELD cache only.
    """
    import numpy as np
    import parameters as P
    from matching.placement_cache import key_for

    img = np.zeros((16, 16, 3), dtype=np.uint8)
    img[4:12, 4:12] = 180
    flips = [("KP_NOISE_FLOOR_K", 6.0, 3.0),
             ("KP_ANISOTROPY_RATIO", True, False),
             ("INTERIOR_CHROMA_BARRIER", True, False),
             ("INTERIOR_EDGE_ABS_MIN", 0.0019607843, 3.0 / 255.0),
             ("TURN_AMBIGUOUS_DEG", 5.0, 12.0),
             ("GREY_FORM", "linear", "lstar")]
    base = key_for(img)
    for name, a, b in flips:
        old = getattr(P, name)
        assert old == a, (name, old, a)
        setattr(P, name, b)
        moved = key_for(img)
        setattr(P, name, old)
        assert moved != base, "%s does not key the graph cache" % name
    assert key_for(img) == base


def test_5_the_graded_population_flag_is_keyed() -> None:
    import numpy as np
    import parameters as P
    from matching.placement_cache import key_for

    img = np.zeros((16, 16, 3), dtype=np.uint8)
    img[4:12, 4:12] = 180
    base = key_for(img)
    P.PLACEMENT_GRADED_POPULATIONS = not bool(P.PLACEMENT_GRADED_POPULATIONS)
    moved = key_for(img)
    P.PLACEMENT_GRADED_POPULATIONS = not bool(P.PLACEMENT_GRADED_POPULATIONS)
    assert moved != base
    assert key_for(img) == base


# --------------------------------------------------------------------------- item 6a
def test_6a_the_blob_scale_is_the_detection_scale() -> None:
    """The LoG is NOT touched; only the stored scale is checked against the loop's."""
    import numpy as np
    import inspect
    from lenses import keypoints as K

    src = inspect.getsource(K.detect)
    assert "gaussian_laplace(g, float(sigma)" in src, "the LoG must stay on the raw grey"
    yy, xx = np.mgrid[0:96, 0:96]
    blob = np.exp(-(((yy - 48) ** 2 + (xx - 48) ** 2) / (2 * 7.0 ** 2)))
    img = np.dstack([(blob * 255).astype(np.uint8)] * 3)
    pts = [p for p in K.detect(img) if p.kind == "blob"]
    assert pts, "the synthetic blob did not fire"
    sigmas = {float(p.scale) for p in pts}
    #: the four scales the loop runs (`KP_SIGMAS`): the stored scale must be one of THEM, not a
    #: rounded or re-derived value -- that is the whole check, and the LoG above is untouched.
    allowed = {float(x) for x in getattr(K, "KP_SIGMAS", (1.0, 1.6, 2.5, 4.0))}
    assert sigmas and sigmas <= allowed, (sigmas, allowed)


# --------------------------------------------------------------------------- item 6b / 6c
def test_6b_the_turn_band_is_read_by_its_consumer() -> None:
    import inspect
    from perception import surface_fragments as S
    src = inspect.getsource(S.t_junction_order)
    assert 'diag["sites_ambiguous"]' in src and 'unambiguous' in src


def test_6c_the_grey_switch_defaults_to_linear_and_is_not_run() -> None:
    import numpy as np
    import parameters as P
    from perception.filters import linear_grey
    assert str(P.GREY_FORM) == "linear"
    a = np.array([[[255, 0, 0]]], dtype=np.uint8)
    lin = float(linear_grey(a).ravel()[0])
    assert abs(lin - 0.2126) < 1e-3
    P.GREY_FORM = "lstar"
    try:
        lstar = float(linear_grey(a).ravel()[0])
    finally:
        P.GREY_FORM = "linear"
    assert abs(lstar - 0.5323) < 1e-3 and lstar != lin


# --------------------------------------------------------------------------- item 7 / the read
def test_7_the_runner_can_analyse_what_it_wrote() -> None:
    """The entry point must be the LAST statement, or `--analyse` dies on its own output.

    `analyse()` was defined below `if __name__ == "__main__":`, so a run that had just spent 1 h 48
    min producing cells died with `NameError: name 'analyse' is not defined` when it was asked to
    read them.  A module's main block may only be last if everything it calls is already defined.
    """
    import ast
    import os

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "Topology", "m39b_read.py")
    tree = ast.parse(open(path).read())
    guards = [i for i, n in enumerate(tree.body)
              if isinstance(n, ast.If) and "__main__" in ast.dump(n.test)]
    assert len(guards) == 1, "exactly one main block"
    assert guards[0] == len(tree.body) - 1, "the main block must be the last top-level statement"
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert {"analyse", "run", "score_cell", "per_query"} <= names
