"""M57 / PART 3 -- NO NODE ON THE SHIPPED PATH SITS ON A REGULAR GRID.

The V1 retinotopic lattice is deleted.  This test asserts the CONSEQUENCE rather than the
absence of a symbol: a ladder of frame-shaped and frame-scaled synthetic objects is run through
the shipped observation path, and the nodes it produces are checked for the two signatures of a
grid --

  * a fixed number of nodes at fixed fractions of the frame (the lattice produced exactly
    `density^2` cells, all at `(i + 0.5) * size / density`), and
  * the same node POSITIONS at every frame size (scaled), which is what "a 16x16 sheet of the
    frame" means.

A content-anchored front end fails both: its node count follows the content (an object of a
different size has a different number of keypoints and a different dense tier) and its positions
are the content's own sub-pixel positions, which do not land on the lattice's cell centres.

It also asserts the POSITIVE half of Part 3: the content nodes still carry the populations the
lattice's cells used to carry -- colour, texture and boundary -- so removing the grid removed the
grid, not the content.

On the old code every assertion here is false: 256 of the 293 nodes were lattice cells, at exact
lattice positions, and the populations were measured on them.
"""
from __future__ import annotations

import numpy as np
import pytest

import parameters as P


def _frame(size: int, seed: int = 0) -> np.ndarray:
    """A shaded, textured object on a background: content with a scale of its own."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 0.25, dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(yy - size / 2.0, xx - size / 2.0)
    m = r < 0.30 * size
    tex = 0.5 + 0.25 * np.sin(2 * np.pi * xx / max(4.0, size / 32.0)) * \
        np.sin(2 * np.pi * yy / max(4.0, size / 32.0))
    img[m, 0] = np.clip(tex[m], 0, 1)
    img[m, 1] = np.clip(tex[m] * 0.8, 0, 1)
    img[m, 2] = 0.30
    img += 0.01 * rng.random(img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


def test_the_lattice_and_its_constants_are_gone():
    import perception.contour_structure as CS
    assert not hasattr(CS, "V1RetinotopicLattice")
    assert not hasattr(P, "RETINOTOPIC_GRID_DENSITY")
    assert not hasattr(P, "RETINOTOPIC_RF_OVERLAP")


def test_no_node_sits_on_the_lattice_at_any_frame_size():
    from perception.observation_2d import Observation2D
    for size in (128, 192):
        obs = Observation2D.from_image(_frame(size), rich=False)
        cents = np.array([r["centroid"] for r in obs._regions], dtype=np.float64)
        assert len(cents) > 20
        # a 16x16 lattice puts every node at (i + 0.5) * size / 16 on BOTH axes
        stride = size / 16.0
        on_both = np.abs(((cents / stride) % 1.0) - 0.5).max(axis=1) < 1e-3
        assert int(on_both.sum()) == 0, (
            f"{size}px: {int(on_both.sum())} of {len(cents)} nodes sit on a lattice cell centre")
        # and the node count is not the lattice's constant
        assert len(cents) != 256


def test_the_node_count_follows_the_content_not_the_frame():
    from perception.observation_2d import Observation2D
    a = Observation2D.from_image(_frame(128), rich=False)
    b = Observation2D.from_image(_frame(256), rich=False)
    # the same object at twice the size.  The LATTICE gave exactly 256 NON-BOUNDARY nodes at
    # every frame size; the content gives a number that follows the object.
    na = sum(1 for r in a._regions if not r.get("is_boundary"))
    nb = sum(1 for r in b._regions if not r.get("is_boundary"))
    assert na != 256 and nb != 256, (na, nb)
    assert na != nb, (na, nb)


def test_the_content_nodes_still_carry_colour_texture_and_boundary():
    from perception.observation_2d import Observation2D
    obs = Observation2D.from_image(_frame(160), rich=True)
    kinds = {r.get("content_kind") for r in obs._regions}
    assert "keypoint" in kinds and "dense_cell" in kinds, kinds
    n_texture = sum(1 for r in obs._regions if r.get("b4_sig") is not None)
    n_colour = sum(1 for r in obs._regions if r.get("b4_sig") is not None
                   or r.get("opponent_retinex") is not None)
    n_boundary = sum(1 for r in obs._regions if r.get("is_boundary"))
    assert n_texture > 0.5 * obs._N, (n_texture, obs._N)
    assert n_colour > 0.5 * obs._N
    assert n_boundary > 0, "no boundary node at all"
    # every node has a measured window and none of them is the old constant box on every node
    sizes = {(r["content_window"][1] - r["content_window"][0])
             for r in obs._regions if r.get("content_window")}
    assert len(sizes) > 1
