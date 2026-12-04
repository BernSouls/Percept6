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

CORPUS = os.path.join(ROOT, "data", "ETH-80-master")
IMG = os.path.join(CORPUS, "1", "1", "apple1-000-000.png")


def _field(path=IMG):
    from PIL import Image
    from perception import local_difference as LD
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return LD.dense_field(img)


def test_dense_field_arity_is_unchanged():
    """The contract that caught my first attempt: a stored field is seven columns, still."""
    assert len(R.POPULATION_SLOTS["DENSE_FIELD"]) == 7
    assert R.CONSTITUTIONAL_RANGES["DENSE_FIELD"] == (6.0, 8.0, 8.0, 8.0, 8.0, 8.0, 6.0)


def test_chroma_class_is_registered_separately():
    assert len(R.POPULATION_SLOTS["DENSE_FIELD_CHROMA"]) == 2
    assert len(R.POPULATION_AXES["DENSE_FIELD_CHROMA"]) == 2
    names = [s.name for s in R.POPULATION_SLOTS["DENSE_FIELD_CHROMA"]]
    assert names == ["theta_c", "coh_c"]


def test_every_node_carries_a_chromatic_reading():
    if not os.path.exists(IMG):
        pytest.skip("corpus not fetched")
    f = _field()
    assert f.nodes
    for n in f.nodes:
        assert n.chroma is not None
        th, coh = n.chroma
        assert 0.0 <= th < np.pi + 1e-9
        assert 0.0 <= coh <= 1.0


def test_the_chromatic_reading_is_not_the_luminance_reading():
    """If `coh_c` were a copy of `coh` the fix would be a stub; it is a different measurement."""
    if not os.path.exists(IMG):
        pytest.skip("corpus not fetched")
    f = _field()
    coh = np.array([n.values[1] for n in f.nodes])
    coh_c = np.array([n.chroma[1] for n in f.nodes])
    assert coh_c.std() > 0.05, "the chromatic coherence must vary over the frame"
    #: correlated, as two readings of the same edges should be, but not identical
    assert 0.3 < float(np.corrcoef(coh, coh_c)[0, 1]) < 0.999
    assert abs(float(coh_c.mean()) - float(coh.mean())) > 0.01


def test_chromatic_bank_off_is_the_pre_fix_path_exactly():
    import parameters as P
    from perception import local_difference as LD
    if not os.path.exists(IMG):
        pytest.skip("corpus not fetched")
    old = P.CHROMATIC_ORIENTED_BANK
    try:
        P.CHROMATIC_ORIENTED_BANK = False
        from PIL import Image
        img = np.asarray(Image.open(IMG).convert("RGB"), dtype=np.uint8)
        f = LD.dense_field(img)
        assert all(n.chroma is None for n in f.nodes)
        assert len(f.nodes[0].values) == 7
    finally:
        P.CHROMATIC_ORIENTED_BANK = old


def test_chromatic_energy_is_comparable_to_luminance():
    """The number the fix is justified by: the bank is not 255x dead, it is the same order."""
    if not os.path.exists(IMG):
        pytest.skip("corpus not fetched")
    from PIL import Image
    from perception import local_difference as LD
    from perception.filters import GaborBank, compute_responses
    img = np.asarray(Image.open(IMG).convert("RGB"), dtype=np.uint8)
    planes = LD._planes(img)
    h, w = img.shape[:2]
    bank = GaborBank.build_default(LD._front_end_scale(h, w))
    lum = LD._norm_planes_lum(planes["lum"])
    el = np.abs(compute_responses(bank, lum)["complex"])
    er = np.abs(compute_responses(bank, np.asarray(planes["rg"], dtype=np.float32))["complex"])
    eb = np.abs(compute_responses(bank, np.asarray(planes["by"], dtype=np.float32))["complex"])
    chroma = np.maximum(er, eb)
    dom = float((chroma > el).mean())
    assert 0.2 < dom < 0.8, "chromatic-dominant share measured 46.4%% pre-fix, got %.3f" % dom
    assert float(chroma.mean()) / float(el.mean()) > 0.5
