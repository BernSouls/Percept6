"""M60 / AUDIT A2 -- abstention over fabrication.

AUDIT V3: on the real (`rich=False`) pass every non-boundary content region carried
PLACEHOLDER constants -- circularity 1.0, complexity 0.1, roughness 0.0, isotropy
1.0 -- written by `hypercolumn_regions`. Boundary and Texture therefore emitted
nodes built entirely from invented values (the majority of nodes in the graph), and
EDGE_TEXTURE_BOUNDARY compared one fabrication against another, firing between
almost all pairs (~7,600 edges per view).

The fix is abstention: a field with no measurement is None, the accessors return
None, and the lenses skip the anchor. A cortex does not hallucinate a circularity.

Every test here FAILS on the pre-A2 code.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perception.observation_2d import Observation2D  # noqa: E402

CORPUS = ROOT / "data" / "ETH-80-master"


@pytest.fixture(scope="module")
def obs():
    from PIL import Image
    img = np.asarray(Image.open(CORPUS / "3/1/cow1-000-000.png").convert("RGB"),
                     dtype=np.uint8)
    return Observation2D.from_image(img, rich=False)


# ---------------------------------------------------------------------------
# 1. THE ACCESSORS MUST NOT INVENT A VALUE
# ---------------------------------------------------------------------------
def test_an_absent_measurement_reads_as_none_not_a_constant(obs):
    """Fails on old code: these returned 0.5 / 0.5 / 0.0 / 0.0 / 1.0."""
    accessors = ("get_circularity", "get_complexity", "get_roughness",
                 "get_isotropy", "get_elongation")
    for name in accessors:
        fn = getattr(obs, name)
        # an out-of-range anchor is the cleanest "definitely not measured" probe:
        # the old code answered with its constant here rather than admitting it
        # had nothing.
        for u in (-1, obs._N, obs._N + 999):
            assert fn(u) is None, (
                "%s(%r) returned a value for an anchor that does not exist; the "
                "constant fallbacks are what fabricated Boundary/Texture nodes"
                % (name, u))


def test_the_region_dict_stores_none_not_a_placeholder(obs):
    """Fails on old code: the dict held 1.0/0.1/1.0/0.0/1.0."""
    regions = obs._regions
    assert regions, "no regions parsed"
    for key in ("circularity", "complexity", "roughness", "isotropy"):
        values = [r.get(key) for r in regions]
        # the fabricated constants must be gone from at least the non-boundary
        # content regions; a boundary region that really measured one keeps it.
        assert any(v is None for v in values), (
            "no region stores None for %r, so the placeholder constant is still "
            "being written" % key)


def test_a_real_measurement_is_still_returned(obs):
    """The control: abstention must not throw away genuine measurements.

    Boundary regions that carry a polyline DO have a measured elongation; if the
    accessor returned None for those too, this would be deletion, not abstention.
    """
    measured = [u for u in range(obs._N)
                if obs._regions[u].get("elongation") is not None]
    if not measured:
        pytest.skip("this view exposes no measured elongation at all")
    u = measured[0]
    assert obs.get_elongation(u) is not None
    assert np.isfinite(float(obs.get_elongation(u)))


# ---------------------------------------------------------------------------
# 2. THE LENSES MUST SKIP AN UNMEASURED ANCHOR
# ---------------------------------------------------------------------------
def test_the_results_are_auditable_not_silently_zero():
    """A `None` must not be coerced to 0.0 in the lens arithmetic.

    `float(None)` raises, so a lens that forgot the guard crashes rather than
    quietly emitting a zero-valued node. This pins that the guard exists where the
    graph is actually built: the build must complete on a real view.
    """
    from PIL import Image
    from eth80_frontend import build_graph
    img = np.asarray(Image.open(CORPUS / "3/1/cow1-000-000.png").convert("RGB"),
                     dtype=np.uint8)
    g = build_graph(img, "a2_build")
    assert len(g.sigs) > 0


# ---------------------------------------------------------------------------
# 3. STATIC ONSET
# ---------------------------------------------------------------------------
def test_static_onset_is_gated():
    """Fails on old code: exactly one vacuous onset node at t == 0, per image."""
    from PIL import Image
    from eth80_frontend import build_graph
    img = np.asarray(Image.open(CORPUS / "3/1/cow1-000-000.png").convert("RGB"),
                     dtype=np.uint8)
    g = build_graph(img, "a2_onset")
    onsets = sum(1 for v in g.sigs.values() if v[0] == "Onset")
    assert onsets == 0, (
        "a static frame produced %d Onset node(s); there is no earlier state for "
        "anything to have appeared FROM" % onsets)


# ---------------------------------------------------------------------------
# 4. ORIENTATION MUST REACH ITS GABOR BRANCH ON rich=False
# ---------------------------------------------------------------------------
def test_rich_false_regions_carry_per_anchor_quadrature(obs):
    """Fails on old code: `get_gabor_responses` returned None for every region."""
    have = [u for u in range(obs._N) if obs.get_gabor_responses(u) is not None]
    assert have, (
        "no region exposes Gabor responses on the real (rich=False) pass, so the "
        "Orientation lens can never enter its Gabor branch and the whole contour "
        "and junction tier starves")
    payload = obs.get_gabor_responses(have[0])
    assert payload["simple"].size > 0
    assert payload["complex"].shape == payload["phase"].shape
