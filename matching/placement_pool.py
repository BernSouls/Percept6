"""THE POOLED SIGNATURE IN THE MATCHER -- the seed entry point (M48 / Step 3).

The M47 pooling work could not move a single score: `perception/pooling.py` and the registered
`PLACE_POOL` class were reachable only from tests.  This module is the wire.

WHAT IT DOES.  Every stage of `placement_matcher.rescore_rows` skips a cell of value 0 (`> 0.0` in
the configuration descriptor, in the colour term, in the candidate cap and in the LLR blend), so the
kernel's zeros are a CANDIDATE MASK the matcher can never look past: a place pair the orientation
and scale kernel did not see cannot be matched, however well its appearance agrees.  With
`PLACEMENT_POOL_SEED` on, this module computes a gated pooled signature per place -- contrast and
absolute channels, mean and spread, orientation, coherence, energy, at the place's own scale
(`perception/pooling.py`) -- and asks, for every ZERO cell, whether the two places' population
readings agree.  If they do (chance-corrected overlap above a floor), the cell is opened at a small
positive value.  That is the seed: it can CREATE a candidate, it cannot by itself make one win.

WHY A SMALL VALUE AND NOT A SCORE.  The cell then runs through the rest of the matcher -- the
candidate cap, the context, the LLR blend -- exactly like a kernel cell.  The seed's value is
`alpha * similarity`, small enough to rank behind every kernel cell, so what it buys is admission,
not credit.  The mission's rule is that a pooled channel never adds score mass: it adds a candidate
to the population the alignment is allowed to use, and the score it eventually earns is the score
the LLR assigns to that pair.

THE COMPARISON is `core.population.population_overlap_matrix` -- the matrix form of
`population_similarity_measured`: centred cosine per axis against the uniform null, flat axes
excluded on either side, weighted mean over the axes both sides measured.  Never an argmax count,
never an uncentred cosine.

FLAGS.  `PLACEMENT_POOL_SEED` (parameters/_text.py, default OFF), `PLACEMENT_POOL_SEED_FLOOR`
(the overlap a cell must clear to be opened), `PLACEMENT_POOL_SEED_ALPHA` (the value it is opened
at, as a fraction of the row's smallest positive kernel similarity).  This module's bytes are in
the bundle's `CODE_MODULES`, so turning the flag on cannot inherit an old frozen digest.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import parameters as P

#: The pooled signature's own registered class (core/registries.py).
CLASS = "PLACE_POOL"

#: Counters for the caller's `stats` dict -- the demo reads these.
STATS: Dict[str, int] = {}


def _count(key: str, n: int = 1) -> None:
    STATS[key] = int(STATS.get(key, 0)) + int(n)


def reset_stats() -> None:
    STATS.clear()


def place_populations(side: Any, image: Any,
                      interior: Optional[np.ndarray] = None
                      ) -> Dict[int, Tuple[Tuple[float, ...], ...]]:
    """A population reading for every place on one side, keyed by node id.

    Each place is pooled at ITS OWN scale: `side.spacing_by_node` carries the nearest-neighbour
    spacing of that place (built with the side), and the record's own `sigma` is used when the side
    carries one.  A side whose place list and node list disagree is not guessed at -- the caller
    gets nothing for it and the counter says so.
    """
    from perception import pooling as PL

    #: [M48 / Step 3] `side.places` is the anchor list and is NOT index-aligned with `side.nodes`;
    #: `place_of_node` is the map the side now carries.  Without it a whole side came back empty
    #: (measured: `seed_unmapped_sides` 1 on the first pinned pair, zero cells opened).
    mapping = dict(getattr(side, "place_of_node", {}) or {})
    if not mapping:
        _count("seed_unmapped_sides")
        return {}
    spacing = getattr(side, "spacing_by_node", {}) or {}
    fallback = float(getattr(side, "spacing_median", float("nan")))
    if not np.isfinite(fallback) or fallback <= 0.0:
        fallback = 4.0
    planes = PL._to_grey(image)
    out: Dict[int, Tuple[Tuple[float, ...], ...]] = {}
    for node in sorted(mapping):
        xy = mapping[node]
        scale = float(spacing.get(int(node), fallback) or fallback)
        if not np.isfinite(scale) or scale <= 0.0:
            scale = fallback
        #: [M51 / STEP 2] the combined place signature: MAX over scales when the flag is on,
        #: the M48 mean otherwise.  One line, one switch, and the seed reads whichever the stored
        #: side carries -- the two paths cannot diverge because this is the only producer.
        combine = ("max" if (bool(getattr(P, "PLACEMENT_POOL_COMBINED", False))
                             and bool(getattr(P, "PLACEMENT_POOL_MAXPOOL", True))) else "mean")
        sig = PL.pooled_signature(planes, {"x": float(xy[0]), "y": float(xy[1]),
                                           "scale": scale}, interior=interior,
                                  combine=combine)
        if sig:
            out[int(node)] = tuple(tuple(float(x) for x in ax) for ax in sig["population"])
    _count("seed_places", len(out))
    return out


def side_pool(side: Any, image: Any, interior: Optional[np.ndarray] = None
              ) -> Tuple[Dict[int, Tuple[Tuple[float, ...], ...]], Dict[int, float]]:
    """(population per node, coverage per node) -- what a Side carries from build time (Step 2b)."""
    from perception import pooling as PL

    mapping = dict(getattr(side, "place_of_node", {}) or {})
    if not mapping:
        _count("seed_unmapped_sides")
        return {}, {}
    spacing = getattr(side, "spacing_by_node", {}) or {}
    fallback = float(getattr(side, "spacing_median", float("nan")))
    if not np.isfinite(fallback) or fallback <= 0.0:
        fallback = 4.0
    planes = PL._to_grey(image)
    pops: Dict[int, Tuple[Tuple[float, ...], ...]] = {}
    covers: Dict[int, float] = {}
    for node in sorted(mapping):
        xy = mapping[node]
        scale = float(spacing.get(int(node), fallback) or fallback)
        if not np.isfinite(scale) or scale <= 0.0:
            scale = fallback
        sig = PL.pooled_signature(planes, {"x": float(xy[0]), "y": float(xy[1]), "scale": scale},
                                  interior=interior)
        if sig:
            pops[int(node)] = tuple(tuple(float(x) for x in ax) for ax in sig["population"])
            covers[int(node)] = float(sig.get("cover", 1.0))
    _count("seed_places", len(pops))
    return pops, covers


def seed_cells(rows: List[Dict[int, float]], nodes_a: Sequence[int], nodes_b: Sequence[int],
               side_a: Any, side_b: Any, images: Optional[Sequence[Any]],
               stats: Optional[Dict[str, Any]] = None) -> int:
    """Open zero cells whose pooled readings agree.  Returns the number of cells created.

    Mutates `rows` in place: `rows[i][j] = alpha * similarity` for every column `j` that was absent
    (or zero) and clears the floor.  Ordering inside the row is left to the candidate cap, which
    re-sorts it.
    """
    from core.population import population_overlap_matrix
    from core.registries import POPULATION_AXES
    import parameters as P

    reset_stats()
    if images is None or len(images) != 2:
        _count("seed_skipped_no_images")
        return 0
    #: [M48 / Step 2b] the side carries its pooled reading from build time; a side built before the
    #: field existed (or with the flag off) is pooled here, identically, so the two paths agree.
    pop_a = dict(getattr(side_a, "pool", {}) or {})
    pop_b = dict(getattr(side_b, "pool", {}) or {})
    if not pop_a:
        pop_a = place_populations(side_a, images[0])
        _count("seed_pooled_live_a")
    if not pop_b:
        pop_b = place_populations(side_b, images[1])
        _count("seed_pooled_live_b")
    if not pop_a or not pop_b:
        _count("seed_skipped_unmapped")
        return 0
    axes = POPULATION_AXES[CLASS]
    ka = [int(u) for u in nodes_a if int(u) in pop_a]
    kb = [int(v) for v in nodes_b if int(v) in pop_b]
    if not ka or not kb:
        _count("seed_skipped_unmapped")
        return 0
    mat = population_overlap_matrix([pop_a[u] for u in ka], [pop_b[v] for v in kb], axes)
    floor = float(getattr(P, "PLACEMENT_POOL_SEED_FLOOR", 0.60))
    alpha = float(getattr(P, "PLACEMENT_POOL_SEED_ALPHA", 0.05))
    top = max(1, int(getattr(P, "PLACEMENT_POOL_SEED_TOP", 1)))
    #: [M48 / Step 3] THE FLOOR IS RELATIVE TO THIS PAIR.  Measured on a real same-object pair, the
    #: pooled overlap of ALL place pairs has median 0.688 and mean 0.678, so an absolute floor of
    #: 0.60 opens 70 % of a 2.7-million-cell rectangle.  A fixed constant cannot be selective on a
    #: quantity whose whole distribution sits high; a quantile can.  The seed opens a cell only when
    #: the two places agree better than `Q` per cent of the pairs in this very comparison, and never
    #: below `FLOOR` -- a relative gate with an absolute backstop, stated before it was run.
    q = float(getattr(P, "PLACEMENT_POOL_SEED_Q", 99.0))
    if q > 0.0 and mat.size > 1:
        floor = max(floor, float(np.percentile(mat, min(99.9, q))))
    _count("seed_pairs", int(mat.size))
    #: only the places whose NODE is in this rectangle
    ia_of = {int(u): i for i, u in enumerate(ka)}
    j_of = {int(v): j for j, v in enumerate(kb)}
    created = 0
    for i, u in enumerate(nodes_a):
        ia = ia_of.get(int(u))
        if ia is None:
            continue
        row = rows[i]
        live = [float(v) for v in row.values() if float(v) > 0.0]
        #: the seed is a FRACTION of the row's own smallest kernel value, so it can never outrank
        #: a kernel cell -- admission, not credit.
        base = (min(live) if live else 1.0)
        cols = [j_of[int(v)] for v in kb]
        sims = mat[ia, cols]
        #: a cell the kernel already opened is not a seed
        kernel_pos = [float(row.get(int(kb[j]), 0.0)) > 0.0 for j in cols]
        order = np.argsort(-sims)
        taken = 0
        for jj in order:
            if taken >= top:
                break
            if kernel_pos[jj] or sims[jj] < floor:
                continue
            row[int(kb[jj])] = float(alpha) * base * float(max(0.0, min(1.0, sims[jj])))
            taken += 1
            created += 1
    _count("seed_cells_created", created)
    if stats is not None:
        for k, v in STATS.items():
            stats[k] = int(v)
    return created
