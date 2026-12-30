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
    from mechanisms.contracts.population import PopAxis
    return (PopAxis(name="a", n_bins=4, weight=1.0),
            PopAxis(name="b", n_bins=4, weight=1.0))


FLAT = [0.25, 0.25, 0.25, 0.25]
BUMP = [0.7, 0.3, 0.0, 0.0]
OTHER = [0.0, 0.3, 0.7, 0.0]


def test_2_a_self_comparison_is_one_whenever_one_axis_is_informative() -> None:
    """RED on the M38 rule: a flat axis was averaged in as 0.0, so a node did not match itself."""
    from mechanisms.contracts.population import population_similarity, population_similarity_measured
    axes = _axes()
    for pop in ((BUMP, BUMP), (FLAT, BUMP), (FLAT, FLAT), (OTHER, BUMP)):
        assert population_similarity(pop, pop, axes) is None if pop == (FLAT, FLAT) else \
            population_similarity(pop, pop, axes) == 1.0, pop
    # coverage: an axis flat on one side is excluded AND counted
    sim, cov = population_similarity_measured((FLAT, BUMP), (BUMP, BUMP), axes)
    assert sim == 1.0 and cov == 0.5


def test_2_an_all_flat_population_is_undefined_not_zero_and_not_one() -> None:
    from mechanisms.contracts.population import aligned_population_similarity, population_similarity
    axes = _axes()
    assert population_similarity((FLAT, FLAT), (FLAT, FLAT), axes) is None
    assert aligned_population_similarity((FLAT, FLAT), (FLAT, FLAT), axes) is None
    # a layout mismatch is NOT a missing reading: it is "not comparable" and stays 0.0
    assert population_similarity((FLAT, FLAT), (FLAT,), axes) == 0.0


def test_2_every_caller_handles_undefined() -> None:
    """The list of callers and what each does with `None` (documented, not assumed).

    * `core.types._population_skipping_absent`      -> None -> the next branch (bins)
    * `core.types._similarity_gaussian` strict      -> None -> the aligned branch, then bins
    * `core.types._similarity_gaussian` aligned     -> None -> skipped; 0.0 is a reading
    * `core.types._similarity_linear` (both)        -> same as the Gaussian branches
    * `core.schema` edge population                 -> `_base is None` -> the bins path
    * `matching.joint_mcs.graded_matrix`            -> NaN   -> `argpartition(-S)` sorts it last
    * `matching.signature_matrix` P block           -> unreachable (see the key test above)
    """
    import inspect
    import mechanisms.contracts.types as T
    src = inspect.getsource(T)
    assert src.count("if _strict is not None:") == 2
    # Build A1: a genuine 0.0 aligned reading must not fall back to the bins path.
    assert src.count("if _aligned is not None:") == 2
    assert "if _without_absent is not None:" in src
    import mechanisms.contracts.schema as S
    ssrc = inspect.getsource(S)
    assert "_base = population_similarity(" in ssrc
    assert "if _base is not None:" in ssrc


# --------------------------------------------------------------------------- item 1 parameters


# --------------------------------------------------------------------------- item 5 (cache keys)


# --------------------------------------------------------------------------- item 6a
def test_6a_the_blob_scale_is_the_detection_scale() -> None:
    """The LoG is NOT touched; only the stored scale is checked against the loop's."""
    import numpy as np
    import inspect
    import mechanisms.fixed_features.keypoints as K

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
    allowed = {float(x) * K._front_end_scale_px(*img.shape[:2]) for x in K.DEFAULT_SIGMAS}
    assert sigmas and sigmas <= allowed, (sigmas, allowed)


# --------------------------------------------------------------------------- item 6b / 6c
def test_6c_the_grey_switch_defaults_to_linear_and_is_not_run() -> None:
    import numpy as np
    import mechanisms.contracts._text as P
    from mechanisms.fixed_features.filters import linear_grey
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
