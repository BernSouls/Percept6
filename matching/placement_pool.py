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

#: [M52 / STEP 2] The real combined place signature (33 axes, 5 components).
PLACE_SIG_CLASS = "PLACE_SIG"

#: [M54 / FIX-1, FIX-2, CLOSE-A] Final 7/33 licensed mask under M54_repaired_plus_FIX2
#: (40 objects, k=1 stored 000-000; rule: sc_AUC > 0.55 AND CI_lo > 0.50, 200 shuffles, 2000-resample
#: query-clustered bootstrap; 3 licensed at n=40 + 4 borderline licensed at n=80):
#:   idx 2  (a) DENSE_FIELD.energy   (sc_40=0.5975, 95%CI=[0.51,0.72], shuf=0.5012)
#:   idx 3  (a) DENSE_FIELD.lum      (sc_80=0.5737, 95%CI=[0.52,0.66], shuf=0.4986)
#:   idx 4  (a) DENSE_FIELD.rg       (sc_40=0.6533, 95%CI=[0.56,0.76], shuf=0.5008)
#:   idx 8  (b) PLACE_POOL.rg_con    (sc_80=0.6285, 95%CI=[0.57,0.73], shuf=0.4981)
#:   idx 9  (b) PLACE_POOL.by_con    (sc_80=0.6183, 95%CI=[0.62,0.77], shuf=0.5025)
#:   idx 17 (c) SURFACE_PATCH.hue    (sc_40=0.6231, 95%CI=[0.54,0.76], shuf=0.5011)
#:   idx 30 (e) JUNCTION.ref_theta   (sc_80=0.5796, 95%CI=[0.52,0.65], shuf=0.4983)
PLACE_SIG_MATCHED_MASK: Tuple[bool, ...] = (
    # (a) DENSE CONTENT (0..6) -- idx 2, 3, 4 licensed
    False, False, True, True, True, False, False,
    # (b) CONTEXT (7..14) -- idx 8, 9 licensed
    False, True, True, False, False, False, False, False,
    # (c) SURFACE (15..21) -- idx 17 licensed
    False, False, True, False, False, False, False,
    # (d) CURVE COMPLEX (22..28) -- 0/7 licensed
    False, False, False, False, False, False, False,
    # (e) RELATIONS (29..32) -- idx 30 licensed
    False, True, False, False,
)

#: Curve-complex and junction axis names projected into PLACE_SIG.
_CC_AXIS_NAMES = ("n_contours", "n_junctions", "extent", "closure",
                  "shape0", "arc_curv9", "arc_curv17")
_REL_AXIS_NAMES = ("degree", "ref_theta", "topo", "spread")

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


def _flat_axis(n_bins: int) -> Tuple[float, ...]:
    v = 1.0 / float(n_bins)
    return tuple(v for _ in range(n_bins))


def _flat_axes(axes) -> Tuple[Tuple[float, ...], ...]:
    return tuple(_flat_axis(int(a.n_bins)) for a in axes)


def _axis_indices_by_name(cls_name: str, names: Sequence[str]) -> Tuple[int, ...]:
    from core.registries import POPULATION_AXES
    idx = {a.name: i for i, a in enumerate(POPULATION_AXES[cls_name])}
    return tuple(int(idx[n]) for n in names)


def _extract_graph_anchors(graph: Any, cls_name: str
                           ) -> List[Tuple[float, float, Tuple[Tuple[float, ...], ...]]]:
    """Collect (x, y, population) for all nodes of `cls_name` in `graph`."""
    if graph is None:
        return []
    sigs = getattr(graph, "sigs", None) or {}
    sub = getattr(graph, "subgraph", None)
    anchor_map = getattr(sub, "anchor_of_node", None) or {}
    out: List[Tuple[float, float, Tuple[Tuple[float, ...], ...]]] = []
    for nid, entry in sigs.items():
        if not isinstance(entry, tuple) or len(entry) < 2:
            continue
        ts = entry[1]
        if getattr(ts, "class_", None) != cls_name:
            continue
        pop = getattr(ts, "population", None)
        if not pop:
            continue
        anc = anchor_map.get(nid)
        if anc is None:
            continue
        out.append((float(anc[0]), float(anc[1]),
                    tuple(tuple(float(x) for x in ax) for ax in pop)))
    return out


def _extract_graph_membership(graph: Any, cls_name: str
                              ) -> Dict[int, Tuple[Tuple[float, ...], ...]]:
    """[M52 / C3] Map member node_id -> population of the `cls_name` node it belongs to via
    graph.subgraph.edges (direct incident membership, no nearest-neighbour fallback)."""
    if graph is None:
        return {}
    sigs = getattr(graph, "sigs", None) or {}
    sub = getattr(graph, "subgraph", None)
    if sub is None:
        return {}
    cls_pops: Dict[int, Tuple[Tuple[float, ...], ...]] = {}
    for nid, entry in sigs.items():
        if not isinstance(entry, tuple) or len(entry) < 2:
            continue
        ts = entry[1]
        if getattr(ts, "class_", None) != cls_name:
            continue
        pop = getattr(ts, "population", None)
        if pop:
            cls_pops[int(nid)] = tuple(tuple(float(x) for x in ax) for ax in pop)
    if not cls_pops:
        return {}
    member_of: Dict[int, Tuple[Tuple[float, ...], ...]] = {}
    for cid, pop in cls_pops.items():
        member_of[cid] = pop
    edges = getattr(sub, "edges", None) or ()
    for e in edges:
        if isinstance(e, tuple) and len(e) >= 2:
            u, v = int(e[0]), int(e[1])
        else:
            u = int(getattr(e, "src", getattr(e, "u", -1)))
            v = int(getattr(e, "dst", getattr(e, "v", -1)))
        if u in cls_pops and v not in member_of:
            member_of[v] = cls_pops[u]
        elif v in cls_pops and u not in member_of:
            member_of[u] = cls_pops[v]
    return member_of


def _nearest_pop(xy: Tuple[float, float],
                 items: List[Tuple[float, float, Tuple[Tuple[float, ...], ...]]],
                 max_dist: float) -> Optional[Tuple[Tuple[float, ...], ...]]:
    if not items:
        return None
    x, y = float(xy[0]), float(xy[1])
    best_d2 = float(max_dist) * float(max_dist)
    best_pop = None
    for ix, iy, pop in items:
        d2 = (ix - x) * (ix - x) + (iy - y) * (iy - y)
        if d2 <= best_d2:
            best_d2 = d2
            best_pop = pop
    return best_pop


def _dense_content_for_place(xy: Tuple[float, float], radius: float,
                             df_xy: np.ndarray, df_pops: List[Tuple[Tuple[float, ...], ...]],
                             df_weights: np.ndarray, df_axes) -> Tuple[Tuple[float, ...], ...]:
    """(a) MAX-pooled population over owned dense nodes, weighted by interior field."""
    if len(df_pops) == 0:
        return _flat_axes(df_axes)
    d2 = (df_xy[:, 0] - float(xy[0])) ** 2 + (df_xy[:, 1] - float(xy[1])) ** 2
    sel = np.where((d2 <= float(radius) ** 2) & (df_weights > 1e-3))[0]
    if sel.size == 0:
        return _flat_axes(df_axes)
    out = []
    for k, ax in enumerate(df_axes):
        acc = np.zeros(int(ax.n_bins), dtype=np.float64)
        for idx in sel:
            w = float(df_weights[idx])
            v = np.asarray(df_pops[int(idx)][k], dtype=np.float64) * w
            acc = np.maximum(acc, v)
        s = float(acc.sum())
        if s > 1e-9:
            acc /= s
            out.append(tuple(float(x) for x in acc))
        else:
            out.append(_flat_axis(int(ax.n_bins)))
    return tuple(out)


def place_sig_for_side(side: Any, image: Any, graph: Any = None,
                       interior: Optional[np.ndarray] = None
                       ) -> Tuple[Dict[int, Tuple[Tuple[float, ...], ...]], Dict[int, float]]:
    """[M52 / STEP 2, C3] Build the 33-axis PLACE_SIG for every place on `side`.

    Combines 5 components per place, each abstaining (flat uniform population) when unmeasured:
      (a) DENSE CONTENT (7 axes): max-pooled over owned dense nodes, weighted by interior field;
      (b) CONTEXT (8 axes): surround-Weber contrast + absolute level from perception/pooling.py;
      (c) SURFACE MATERIAL (7 axes): nearest owning SURFACE_PATCH from graph.sigs;
      (d) CURVE-COMPLEX MEMBERSHIP (7 axes): by default (PLACEMENT_PLACE_SIG_MEMBERSHIP=False)
          uses nearest-neighbour ATTRIBUTION to CURVE_COMPLEX anchors (declared C3 substitution
          because place_nodes are sparse anchors); when PLACEMENT_PLACE_SIG_MEMBERSHIP=True uses
          direct graph-edge membership via _extract_graph_membership (abstains if not a member);
      (e) RELATIONS (4 axes): by default uses nearest-neighbour ATTRIBUTION to JUNCTION anchors
          (declared C3 substitution); when PLACEMENT_PLACE_SIG_MEMBERSHIP=True uses direct
          graph-edge membership via _extract_graph_membership (abstains if not a member).
    """
    from core import population as POP
    from core.registries import POPULATION_AXES, POPULATION_SLOTS
    from perception import local_difference as LD
    from perception import pooling as PL

    mapping = dict(getattr(side, "place_of_node", {}) or {})
    if not mapping:
        _count("seed_unmapped_sides")
        return {}, {}
    spacing = getattr(side, "spacing_by_node", {}) or {}
    fallback = float(getattr(side, "spacing_median", float("nan")))
    if not np.isfinite(fallback) or fallback <= 0.0:
        fallback = 4.0

    use_gated = bool(getattr(P, "PLACEMENT_PLACE_SIG_GATED", True))
    use_maxpool = bool(getattr(P, "PLACEMENT_PLACE_SIG_MAXPOOL", True))
    use_surface = bool(getattr(P, "PLACEMENT_PLACE_SIG_SURFACE", True))
    use_curve = bool(getattr(P, "PLACEMENT_PLACE_SIG_CURVE", True))
    use_rel = bool(getattr(P, "PLACEMENT_PLACE_SIG_RELATIONS", True))
    use_membership = bool(getattr(P, "PLACEMENT_PLACE_SIG_MEMBERSHIP", False))

    planes = PL._to_grey(image)
    h, w = np.asarray(image).shape[:2]

    # Interior field (computed once per image when gating is enabled and not supplied)
    if interior is None and use_gated:
        from perception.interior_field import interior_field_for
        res = interior_field_for(None, luminance=image)
        if isinstance(res, dict) and "interior" in res:
            interior = np.asarray(res["interior"], dtype=np.float32)

    # (a) Dense field extracted once per image
    df_axes = POPULATION_AXES["DENSE_FIELD"]
    df_slots = POPULATION_SLOTS["DENSE_FIELD"]
    df = LD.dense_field(image)
    df_xy = (np.asarray([[n.x, n.y] for n in df.nodes], dtype=np.float64)
             if df.nodes else np.zeros((0, 2), dtype=np.float64))
    df_pops: List[Tuple[Tuple[float, ...], ...]] = []
    df_weights = np.ones(len(df.nodes), dtype=np.float64)
    for i, dn in enumerate(df.nodes):
        pop = tuple(
            POP.soft_bump_from_value(float(dn.values[k]), float(df_slots[k].lo),
                                     float(df_slots[k].hi), df_axes[k])
            for k in range(len(df_axes))
        )
        df_pops.append(pop)
        if interior is not None:
            yi = max(0, min(h - 1, int(round(dn.y))))
            xi = max(0, min(w - 1, int(round(dn.x))))
            df_weights[i] = float(max(0.0, interior[yi, xi]))

    # (c), (d), (e) Graph-level anchors for SURFACE_PATCH, CURVE_COMPLEX, JUNCTION
    surf_axes = POPULATION_AXES["SURFACE_PATCH"]
    cc_idx = _axis_indices_by_name("CURVE_COMPLEX", _CC_AXIS_NAMES)
    cc_axes = tuple(POPULATION_AXES["CURVE_COMPLEX"][i] for i in cc_idx)
    rel_idx = _axis_indices_by_name("JUNCTION", _REL_AXIS_NAMES)
    rel_axes = tuple(POPULATION_AXES["JUNCTION"][i] for i in rel_idx)
    ctx_axes = POPULATION_AXES["PLACE_POOL"]

    surf_items = _extract_graph_anchors(graph, "SURFACE_PATCH") if use_surface else []
    cc_items = _extract_graph_anchors(graph, "CURVE_COMPLEX") if (use_curve and not use_membership) else []
    rel_items = _extract_graph_anchors(graph, "JUNCTION") if (use_rel and not use_membership) else []
    cc_members = _extract_graph_membership(graph, "CURVE_COMPLEX") if (use_curve and use_membership) else {}
    rel_members = _extract_graph_membership(graph, "JUNCTION") if (use_rel and use_membership) else {}

    combine = "max" if use_maxpool else "mean"
    pops: Dict[int, Tuple[Tuple[float, ...], ...]] = {}
    covers: Dict[int, float] = {}
    for node in sorted(mapping):
        xy = mapping[node]
        scale = float(spacing.get(int(node), fallback) or fallback)
        if not np.isfinite(scale) or scale <= 0.0:
            scale = fallback

        # (a) DENSE CONTENT
        df_part = _dense_content_for_place(xy, max(6.0, 1.5 * scale),
                                           df_xy, df_pops, df_weights, df_axes)

        # (b) CONTEXT
        sig = PL.pooled_signature(planes, {"x": float(xy[0]), "y": float(xy[1]), "scale": scale},
                                  interior=(interior if use_gated else None), combine=combine)
        if sig and sig.get("population"):
            ctx_part = tuple(tuple(float(x) for x in ax) for ax in sig["population"])
            cov = float(sig.get("cover", 1.0))
        else:
            ctx_part = _flat_axes(ctx_axes)
            cov = 0.0

        # (c) SURFACE MATERIAL
        sp = _nearest_pop(xy, surf_items, max(24.0, 4.0 * scale)) if use_surface else None
        surf_part = sp if (sp is not None and len(sp) == len(surf_axes)) else _flat_axes(surf_axes)

        # (d) CURVE COMPLEX
        if use_curve:
            cp = (cc_members.get(int(node)) if use_membership
                  else _nearest_pop(xy, cc_items, max(24.0, 4.0 * scale)))
        else:
            cp = None
        if cp is not None:
            cc_part = tuple(cp[i] for i in cc_idx)
        else:
            cc_part = _flat_axes(cc_axes)

        # (e) RELATIONS
        if use_rel:
            rp = (rel_members.get(int(node)) if use_membership
                  else _nearest_pop(xy, rel_items, max(16.0, 2.5 * scale)))
        else:
            rp = None
        if rp is not None:
            rel_part = tuple(rp[i] for i in rel_idx)
        else:
            rel_part = _flat_axes(rel_axes)

        pops[int(node)] = df_part + ctx_part + surf_part + cc_part + rel_part
        covers[int(node)] = cov

    _count("place_sig_places", len(pops))
    return pops, covers


def place_sig_bag(pops: Dict[int, Tuple[Tuple[float, ...], ...]]
                  ) -> Tuple[Tuple[float, ...], ...]:
    """Door-compatible soft population sum over all PLACE_SIG readings in a view."""
    from core.registries import POPULATION_AXES
    axes = POPULATION_AXES[PLACE_SIG_CLASS]
    if not pops:
        return _flat_axes(axes)
    out = []
    for k, ax in enumerate(axes):
        acc = np.zeros(int(ax.n_bins), dtype=np.float64)
        for p in pops.values():
            if k < len(p) and len(p[k]) == int(ax.n_bins):
                acc += np.asarray(p[k], dtype=np.float64)
        s = float(acc.sum())
        if s > 0.0:
            acc /= s
            out.append(tuple(float(x) for x in acc))
        else:
            out.append(_flat_axis(int(ax.n_bins)))
    return tuple(out)


def side_pool(side: Any, image: Any, interior: Optional[np.ndarray] = None,
              graph: Any = None
              ) -> Tuple[Dict[int, Tuple[Tuple[float, ...], ...]], Dict[int, float]]:
    """(population per node, coverage per node) -- what a Side carries from build time (Step 2b)."""
    if bool(getattr(P, "PLACEMENT_PLACE_SIG", False)):
        return place_sig_for_side(side, image, graph=graph, interior=interior)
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
    use_place_sig = bool(getattr(P, "PLACEMENT_PLACE_SIG", False))
    pop_a = dict(getattr(side_a, "pool", {}) or {})
    pop_b = dict(getattr(side_b, "pool", {}) or {})
    if not pop_a:
        if use_place_sig:
            pop_a, _ = place_sig_for_side(side_a, images[0])
        else:
            pop_a = place_populations(side_a, images[0])
        _count("seed_pooled_live_a")
    if not pop_b:
        if use_place_sig:
            pop_b, _ = place_sig_for_side(side_b, images[1])
        else:
            pop_b = place_populations(side_b, images[1])
        _count("seed_pooled_live_b")
    if not pop_a or not pop_b:
        _count("seed_skipped_unmapped")
        return 0
    if use_place_sig:
        full_axes = POPULATION_AXES[PLACE_SIG_CLASS]
        keep_idx = [i for i, keep in enumerate(PLACE_SIG_MATCHED_MASK) if keep]
        axes = tuple(full_axes[i] for i in keep_idx)
        ka = [int(u) for u in nodes_a if int(u) in pop_a]
        kb = [int(v) for v in nodes_b if int(v) in pop_b]
        if not ka or not kb:
            _count("seed_skipped_unmapped")
            return 0
        mat = population_overlap_matrix(
            [tuple(pop_a[u][i] for i in keep_idx) for u in ka],
            [tuple(pop_b[v][i] for i in keep_idx) for v in kb],
            axes,
        )
    else:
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
    if use_place_sig:
        #: [M54 / ITEM-2] NULL-REFERENCED EVIDENCE GATE (replaces the rank quota).
        #: Open a cell ONLY when its chance-corrected overlap exceeds the pair's own null median
        #: by Z * max(1.4826 * MAD, 0.05) AND clears the absolute backstop `floor`.
        #: Zero openings on a pair with no genuine agreement is correct behaviour.
        z_gate = float(getattr(P, "PLACEMENT_POOL_SEED_Z", 3.0))
        if mat.size > 1 and z_gate > 0.0:
            null_med = float(np.median(mat))
            null_mad = float(np.median(np.abs(mat - null_med)))
            null_sig = max(1.4826 * null_mad, 0.05)
            floor = max(floor, null_med + z_gate * null_sig)
    else:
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
