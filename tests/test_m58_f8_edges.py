"""M58 / PART 2d -- F8: a dead edge family, a cap that was the answer instead of a budget, and a
node class that never emits.

THREE SEPARATE DEFECTS, all measured before being touched.

1. THE CHANNEL CAP WAS A SILENT MAJORITY-DISCARD.  `MAX_CANDIDATES_PER_CHANNEL` was a flat 2000.
   Candidates offered per channel on six images (one per class, view 000-000):
       TEXTURE_BOUNDARY_EDGE   413 6369 8152 8491 9265 9712     <- p95 9712
       BORDER_OWNERSHIP_EDGE   556 2977 3682 4302 5142 5791     <- p95 5791
   It tripped on 5 of 6 images in the first channel and 4 of 6 in the second, and the edges laid
   down on apple1/000-000 were EXACTLY 2000 + 2000: the cap was the number, not the scene.  6,051
   real boundary candidates were dropped on that one image.  `parameters/_text.py` already said
   what the constant should be -- "the measured 95th percentile of that category's pre-merge
   candidate volume" -- so it is now that measurement.  Cost, same process, apple1/000-000:
       cap 2000 -> 23.1 s,  4,960 edges, 507 MB peak
       cap 9712 -> 21.3 s, 10,856 edges, 723 MB peak
   No time cost, +216 MB, 119% more edges.  Truncated, not optimised.

2. A DEAD EDGE FAMILY.  `_run_part_containment` builds "RegionShape -> the CurveComplex it
   encloses".  CurveComplex is in `skipped_lenses` on all six measured images; nothing emits it.
   The call could only ever walk every detection and find no container -- and it made
   `BINDER_COMPLETE_POSITION_MAP` look load-bearing when flipping it changes nothing.

3. A NODE CLASS THAT NEVER EMITS.  `SURFACE_FRAGMENT` has a slot table, a quantiser, a registered
   population and a lens module, and emits zero nodes on every image checked.  Retired and
   isolated (R2): the code stays, the wiring is asserted absent.
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CORPUS = os.path.join(ROOT, "data", "ETH-80-master")
IMG = os.path.join(CORPUS, "1", "1", "apple1-000-000.png")


# ---------------------------------------------------------------- 1. the cap
def test_the_cap_is_the_measured_p95_not_a_round_number():
    from orchestration.binder import Binder
    assert Binder.MAX_CANDIDATES_PER_CHANNEL == 9712
    #: and the reason, with both numbers, is where a reader will find it
    src = open(os.path.join(ROOT, "orchestration", "binder.py")).read()
    i = src.index("MAX_CANDIDATES_PER_CHANNEL = 9712")
    block = src[max(0, i - 2600):i]
    assert "SILENT MAJORITY-DISCARD" in block
    assert "9712" in block and "5791" in block
    assert "6,051" in block


def test_the_cap_does_not_trip_on_a_real_image():
    """A cap that binds on ordinary content is a representation limit wearing a safety label."""
    if not os.path.exists(IMG):
        pytest.skip("corpus not fetched")
    import numpy as np
    from PIL import Image
    from eth80_frontend import build_graph
    img = np.asarray(Image.open(IMG).convert("RGB"), dtype=np.uint8)
    g = build_graph(img, "f8test_cap")
    assert not dict(g.binder_diag.get("candidate_cap_hits", {})), \
        "the cap still binds on apple1/000-000: %r" % (dict(g.binder_diag["candidate_cap_hits"]),)
    #: and more edges than the old cap's 2000+2000 arithmetic could ever allow
    assert len(g.subgraph.edges) > 6000


# ------------------------------------------------- 2. the dead edge family
def test_the_containment_pass_is_not_called():
    src = open(os.path.join(ROOT, "orchestration", "binder.py")).read()
    code = "\n".join(l.split("#", 1)[0] for l in src.splitlines())
    assert "self._run_part_containment(" not in code, \
        "the containment pass is called again but CurveComplex is never emitted"


def test_curve_complex_is_emitted_since_the_audit():
    """[M60 / AUDIT A2 — INVERTED] This test used to assert the DEFECT.

    Its old body asserted that `CurveComplex` was never emitted and always sat in
    `skipped_lenses`, and it described that as "the premise of (2), measured: the only
    thing containment could contain does not exist". The premise was true only because
    the front end was starving: `rich=False` never wrote per-anchor quadrature, the
    Orientation lens therefore never entered its Gabor branch, and Contour / Junction /
    CurveComplex had nothing to build from. A2 fixed that.

    Keeping the old assertion would mean the suite REQUIRES the bug. So the test now
    asserts the repaired behaviour instead, and it fails if the repair is reverted --
    which is the same guard pointing the right way.
    """
    if not os.path.exists(IMG):
        pytest.skip("corpus not fetched")
    import numpy as np
    from PIL import Image
    from eth80_frontend import build_graph
    img = np.asarray(Image.open(IMG).convert("RGB"), dtype=np.uint8)
    g = build_graph(img, "f8test_cc")
    emitted = sum(1 for v in g.sigs.values() if v[0] == "CurveComplex")
    assert emitted > 0, (
        "CurveComplex emitted nothing; the rich=False quadrature (A2) or the "
        "orientation family (PART 2b) has been reverted")
    # the point the original test was making still holds where it was pointing:
    # whatever containment runs on, it is no longer starved for lack of a producer.
    assert not any("CurveComplex:RAN_EMPTY" in str(s) for s in g.skipped_lenses), (
        "CurveComplex ran on non-empty input and still produced nothing")


# --------------------------------------------- 3. the retired node class
def test_surface_fragment_lens_is_not_wired():
    """Retired means NOT IMPORTED by the live chain, asserted rather than assumed."""
    targets = [os.path.join(ROOT, "eth80_frontend.py"),
               os.path.join(ROOT, "perception", "observation_2d.py")]
    for f in targets:
        if os.path.exists(f):
            assert "surface_fragment_lens" not in open(f).read(), "%s imports it" % f
    lens_dir = os.path.join(ROOT, "lenses")
    for name in sorted(os.listdir(lens_dir)):
        if not name.endswith(".py") or name == "surface_fragment_lens.py":
            continue
        body = open(os.path.join(lens_dir, name)).read()
        assert "surface_fragment_lens" not in body, "lenses/%s imports it" % name


def test_surface_fragment_emits_nothing_and_the_docstring_says_so():
    if not os.path.exists(IMG):
        pytest.skip("corpus not fetched")
    import numpy as np
    from PIL import Image
    from eth80_frontend import build_graph
    img = np.asarray(Image.open(IMG).convert("RGB"), dtype=np.uint8)
    g = build_graph(img, "f8test_sf")
    assert not any(v[0] == "SURFACE_FRAGMENT" for v in g.sigs.values())
    doc = open(os.path.join(ROOT, "lenses", "surface_fragment_lens.py")).read()[:1200]
    assert "RETIRED, NOT WIRED" in doc
    assert "zero nodes" in doc
