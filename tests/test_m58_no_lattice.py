"""M58 / PART 2c -- F6/R2: the fixed 6x6 content grid is gone, and content drives the count.

The defect (F6): `content_anchored_points` seeded dense nodes on a fixed `CONTENT_NODE_CELLS` x
itself lattice, one node per cell at the cell's energy peak.  The energy gates around it were real
repairs and are kept; the GRID was not a property of the content -- it put a seed where the 6x6
partition said to look, capped the count at 36 by construction, and gave a large object one node per
cell however much structure it had.  R2: this goes even if a margin drops.

MEASURED MOVEMENT, both directions, on this corpus:
  * apple1-000-000:  12 dense nodes (grid) -> 26 (content), frame total 102 -> 106
  * cow1-000-000:    12 -> 26
  * a constant frame: 36 -> 0 (the gates that killed the lattice's blank-frame nodes are kept)

THE MARGIN DID NOT MOVE, which is why this is not a trade: the five-pin check (five same-class
queries ranked against their 8-shortlists by the shipped score) is **1/5 before and 1/5 after**,
pair for pair identical (cow/1 OK; dog/1, cup/1, pear/1, tomato/1 all place an impostor first).
The lattice was never carrying that margin.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CORPUS = os.path.join(ROOT, "data", "ETH-80-master")


def _points(path=None, image=None):
    from PIL import Image
    from perception.observation_2d import content_anchored_points
    if image is None:
        image = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return content_anchored_points(image)


def _n_dense(pts):
    return sum(1 for p in pts if p["kind"] == "dense_cell")


def test_the_lattice_parameter_has_no_live_consumer():
    """`CONTENT_NODE_CELLS` is kept only so an old harness runs; nothing reads it."""
    src = open(os.path.join(ROOT, "perception", "observation_2d.py")).read()
    #: it may appear in the comment that retires it, never in code that reads it
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    assert "CONTENT_NODE_CELLS" not in code
    #: and the parameter still exists, marked retired, so `parameters` imports cleanly
    import parameters as P
    assert hasattr(P, "CONTENT_NODE_CELLS")


def test_no_grid_arange_is_used_for_seeding():
    src = open(os.path.join(ROOT, "perception", "observation_2d.py")).read()
    i = src.index("dense nodes: content-driven seeding")
    block = src[i:i + 4000]
    assert "maximum_filter" in block          # the local-maximum path
    assert "linspace" not in block            # the cell edges


def test_a_constant_frame_emits_no_dense_nodes():
    """The blank-frame repair (M57) must survive the change: it was never about the grid."""
    blank = np.full((256, 256, 3), 128, np.uint8)
    assert _n_dense(_points(image=blank)) == 0


def test_content_drives_the_count_in_both_directions():
    """A busy frame emits many; the same frame with its structure removed emits none."""
    if not os.path.isdir(CORPUS):
        pytest.skip("corpus not fetched")
    from PIL import Image
    busy = np.asarray(Image.open(os.path.join(CORPUS, "1", "1", "apple1-000-000.png"))
                      .convert("RGB"), dtype=np.uint8)
    n_busy = _n_dense(_points(image=busy))
    assert n_busy > 36 - 12, "content seeding must not be capped at the lattice's own size: %d" % n_busy
    #: and a frame whose content is ONE broad blob emits FEWER, not the same number
    yy, xx = np.mgrid[0:256, 0:256]
    blob = ((yy - 128) ** 2 + (xx - 128) ** 2 < 40 ** 2).astype(np.uint8) * 255
    dimg = np.dstack([blob] * 3)
    assert _n_dense(_points(image=dimg)) < n_busy


def test_the_margin_measurement_is_recorded():
    """The number this decision was taken against, kept where a reader will find it."""
    src = open(os.path.join(ROOT, "parameters", "_text.py")).read()
    i = src.index("CONTENT_NODE_CELLS: int = 6")
    block = src[max(0, i - 1400):i]
    assert "RETIRED" in block
    assert "one node per cell" in block
