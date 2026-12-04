"""M57 MEASUREMENT HARNESS -- the before/after bench for the four matcher repairs.

WHY A SEPARATE HARNESS.  One (query, candidate) matcher score costs ~33 s on this tree
(60 M `node_sim` calls through `global_consistency_alignment`), and the full k=1 read is
80 queries x 8 shortlist cells ~= 640 pairs ~= 5.8 h.  An ablation that rebuilds that for
every arm is therefore impossible inside one session, and a scorer that reads a cached
`Alignment` would hide exactly the re-ranking the repairs are supposed to move.

TWO CACHES, BOTH KEYED BY A DIGEST OF THE CODE THAT PRODUCED THEM.

  * the GRAPH cache: the shipped `.cache/graphcache` (content hash + front-end switch +
    source digest), reached through `matching.placement_frontend.cell`.
  * the ALIGNMENT cache: `matching.alignment`'s own `_alignment_memo`, keyed by the two
    places-only views and the matcher flags in the digest.  It already exists for M45 and
    is reused here -- one pair's search runs once per (arm, query, candidate).

Because both keys fold a SOURCE DIGEST, a code repair produces a new key and therefore a
new measurement, not a served stale one.  That is the property that makes an after-fix
reading trustworthy.

ARMS.  Every arm is a dict of parameter overrides applied AFTER `placement_frontend`'s
matcher recipe, so an arm differs from the shipped configuration in exactly the keys it
names.  `baseline` is the shipped configuration with no overrides.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "ETH-80-master"
CLASS_DIR = {"apple": "1", "car": "2", "cow": "3", "cup": "4",
             "dog": "5", "horse": "6", "pear": "7", "tomato": "8"}
CLASSES = tuple(CLASS_DIR)

#: The six queries the mission names for the after-fix autopsy.
AUTOPSY_QUERIES = ("pear/2", "pear/3", "dog/5", "tomato/1", "tomato/2", "car/10")

SCORE_CACHE_DIR = ROOT / ".cache" / "m57_scores"
SHORTLIST_JSON = ROOT / "Topology" / "m54_k1_door_shortlists.json"


# --------------------------------------------------------------------------------------------
# corpus helpers
# --------------------------------------------------------------------------------------------
def stored_view_path(obj: str, view: str = "000-000") -> str:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from topo_paths import stored_view
    return stored_view(obj, view)


def query_path(obj: str, view: str = "090-022") -> str:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from topo_paths import query_path as _qp
    return _qp(obj, view)


def all_objects() -> List[str]:
    return [f"{c}/{i}" for c in CLASSES for i in range(1, 11)]


def shortlists() -> Dict[str, Dict[str, Any]]:
    """The shipped bag door's S=8 shortlists, exactly as M54 wrote them."""
    with open(SHORTLIST_JSON) as fh:
        d = json.load(fh)
    return {str(r["query"]): r for r in d["rows"]}


# --------------------------------------------------------------------------------------------
# arms
# --------------------------------------------------------------------------------------------
#: The two configurations under test, named value by value (never "whatever the default is",
#: because the default is one of the things a repair may flip).
HISTORICAL = {
    "CHROMATIC_BANK_RESCALE": True,               # /255 again -> chromatic bank 255x too small
    "BINDER_REGIONSHAPE_TEXTURE_BOUNDARY": False,  # RegionShape symmetry read as texture richness
    "TEXTURE_BOUNDARY_GABOR": False,              # texture boundary measured on opponent colour
    "PLACEMENT_FRAME_KEYPOINT_SIGMA": "largest",
}
REPAIRED = {
    "CHROMATIC_BANK_RESCALE": False,
    "BINDER_REGIONSHAPE_TEXTURE_BOUNDARY": True,
    "TEXTURE_BOUNDARY_GABOR": True,
    "PLACEMENT_FRAME_KEYPOINT_SIGMA": "matched",
}

#: name -> parameter overrides.  One repair at a time, from HISTORICAL.
ARMS: Dict[str, Dict[str, Any]] = {
    "m57_historical": dict(HISTORICAL),
    "m57_repaired": dict(REPAIRED),
    "fix_chroma": dict(HISTORICAL, CHROMATIC_BANK_RESCALE=False),
    "fix_binder": dict(HISTORICAL, BINDER_REGIONSHAPE_TEXTURE_BOUNDARY=True),
    "fix_texture": dict(HISTORICAL, TEXTURE_BOUNDARY_GABOR=True),
    "fix_sigma_finest": dict(HISTORICAL, PLACEMENT_FRAME_KEYPOINT_SIGMA="smallest"),
    "fix_sigma_matched": dict(HISTORICAL, PLACEMENT_FRAME_KEYPOINT_SIGMA="matched"),
    #: the repairs that do not touch the frame, together (the frame is measured separately)
    "fix_non_frame": dict(HISTORICAL, CHROMATIC_BANK_RESCALE=False,
                          BINDER_REGIONSHAPE_TEXTURE_BOUNDARY=True,
                          TEXTURE_BOUNDARY_GABOR=True),
}


def arm_params(arm: str) -> Dict[str, Any]:
    """The graph-keyed subset of an arm's overrides (used to report what a graph was built under)."""
    return {k: ARMS[arm][k] for k in ARMS[arm] if k != "MATCH_OBJECTIVE"}


def apply_arm(arm: str) -> Dict[str, Any]:
    """Apply one arm to `parameters`, return the previous values (for restore).

    The BUILD path is cleared first, because `parameters` is a PROCESS-GLOBAL module: any cell
    built earlier in this process applied the default recipe, and a repair flag that the recipe
    re-applies would otherwise be silently overwritten -- an arm would then be measured as the
    baseline it is supposed to differ from.  `cell()` applies the recipe itself, so clearing it
    here is also what a cold process sees.
    """
    import parameters as P
    from matching import placement_frontend as FE
    from matching.placement_bundle import shipped_weight
    #: [M57 / PART C] the BASE configuration, applied HERE and not inside `cell()` (which now
    #: refuses to re-apply it), then the arm's own keys on top.  Without this line the base was
    #: "whatever the last arm left", which is not a configuration.
    FE.apply_recipe()
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)
    for k, v in (("PLACEMENT_POOL_SEED", False), ("PLACEMENT_PLACE_SIG", False),
                 ("PLACEMENT_DENSE_FIELD", False), ("PLACEMENT_DENSE_JOIN", False),
                 ("PLACEMENT_DOOR_DENSE_WIRING", False)):
        # the M54/M55 read's own baseline: no place-signature admission, no dense layer, no
        # dense wiring.  Pinned so an arm differs from that baseline only where it says.
        setattr(P, k, v)
    prev: Dict[str, Any] = {}
    for k, v in ARMS[arm].items():
        prev[k] = getattr(P, k, None)
        setattr(P, k, v)
    return prev


def _cook_graph(arm: str, path: str):
    """Build/load ONE image's graph under `arm`: (image, graph, side).

    The disk cache key folds the front-end switch digest, so an arm that moves a switch gets its
    own entry; nothing is served across a flag the graph depends on.
    """
    from matching import placement_frontend as FE
    prev = _cook(arm)
    try:
        return FE.cell(path, "corepair")
    finally:
        restore(prev)


def _cook(arm: str):
    """`apply_arm` + the arm's switches, in the ORDER that makes the arm actually apply.

    [M57 / PART C -- WHY THE HARNESS WAS INSENSITIVE.  MEASURED, NOT GUESSED.]  This function used
    to call `apply_recipe()` AFTER `apply_arm()` and then re-set the arm's keys -- but
    `PLACEMENT_FRAME_KEYPOINT_SIGMA` is one of `RECIPE`'s own keys (value "matched"), so the
    recipe put the shipped value BACK over any arm that named another one, and the re-set loop
    above it had already run.  The result: every arm was measured with sigma = "matched".  Probe
    on pear/2 000-000 (`work/topology/m57_bench.py::apply_arm`):

        arm "m57_historical"  -> P.PLACEMENT_FRAME_KEYPOINT_SIGMA == "matched"   (asked for
                                 "largest"), DENSE_IN_PLACE digest d66007b54c1e6f5c, 389 vectors
        arm "fix_sigma_matched" -> identical digest, identical 389 vectors

    i.e. the three "sigma rules" in the place-term arms were ONE rule measured three times, which
    is why a before/after AUC came out identical to every digit.  The order is now: recipe first
    (it is the BASE configuration), then the arm's overrides on top -- which is what the module's
    own docstring already claimed ("an arm differs from the shipped configuration in exactly the
    keys it names").  `apply_arm` is left as it was, because callers that do not rebuild a graph
    rely on it; `_cook` no longer re-applies the recipe after it.
    """
    from matching import placement_frontend as FE
    prev = apply_arm(arm)
    import parameters as P
    for k, v in ARMS[arm].items():
        setattr(P, k, v)          # the arm's keys WIN, which is the module's stated contract
    FE._CELLS.clear()
    return prev


REPAIR_FLAGS = ("CHROMATIC_BANK_RESCALE", "BINDER_REGIONSHAPE_TEXTURE_BOUNDARY",
                "TEXTURE_BOUNDARY_GABOR", "PLACEMENT_FRAME_KEYPOINT_SIGMA")


def restore(prev: Dict[str, Any]) -> None:
    import parameters as P
    for k, v in prev.items():
        if v is None:
            if hasattr(P, k):
                delattr(P, k)
        else:
            setattr(P, k, v)


def arm_digest(arm: str) -> str:
    """A digest of the arm AND of the code and switches that produced the score.

    The front-end source digest is folded in on purpose: a repair that changes a lens changes
    the digests of every cached row, so no measurement can be served across a code change.
    """
    import eth80_frontend as F
    h = hashlib.sha256()
    h.update(str(sorted(ARMS[arm].items())).encode())
    h.update(str(sorted((k, str(v)) for k, v in _frontend_digest_items())).encode())
    try:
        h.update(str(F.frontend_source_digest()).encode())
    except Exception:
        h.update(b"no-source-digest")
    return h.hexdigest()[:16]


def _frontend_digest_items() -> List[Tuple[str, Any]]:
    import eth80_frontend as F
    import parameters as P
    out = []
    for name in getattr(F, "_FRONTEND_SWITCHES", ()) or ():
        out.append((name, getattr(P, name, None)))
    return out


# --------------------------------------------------------------------------------------------
# scoring with an on-disk cache
# --------------------------------------------------------------------------------------------
def _cache_path(arm: str, qpath: str, cpath: str) -> Path:
    import hashlib
    h = hashlib.sha256()
    for v in (arm_digest(arm), qpath, cpath):
        h.update(str(v).encode())
    return SCORE_CACHE_DIR / h.hexdigest()[:32] / "row.pkl"


def score_pair(arm: str, qpath: str, cpath: str, details: bool = False,
               use_cache: bool = False) -> Any:
    """The shipped matcher's score (and optionally its full result) for one pair.

    `use_cache` is opt-in: a measurement that must see the effect of a repair always recomputes
    (`matching.alignment` keys its own memo on the flags and the source digest, so a recompute is
    only "cheap" when neither moved).  Cached rows are for the full-gallery read, where the same
    (arm, query, candidate) triple is read more than once.
    """
    if not use_cache:
        got = _pair_details(arm, qpath, cpath)
        return got if details else float(got["score"])
    p = _cache_path(arm, qpath, cpath)
    if p.exists():
        with p.open("rb") as fh:
            got = pickle.load(fh)
        return got if details else float(got["score"])
    got = _pair_details(arm, qpath, cpath)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as fh:
        pickle.dump(got, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return got if details else float(got["score"])


#: The M55/M54 CLOSE-C reading flags: the matcher is called directly on the places-only views
#: (`joint_mcs`), exactly as `Topology/m54_close_c_localise.py` and `Topology/m55_matcher_autopsy.py`
#: do.  The front-end EVIDENCE term is not read by that path, so it is off here; every graph and
#: graph-cache setting is untouched.
READING_FLAGS = {"PLACEMENT_SCORE_EVIDENCE": False, "PLACEMENT_MATCHER_STRICT": False}


def _pair_details(arm: str, qpath: Any, cpath: Any, light: bool = False) -> Dict[str, Any]:
    """One pair.  `qpath`/`cpath` may be file paths or already-built `ImageGraph` cells."""
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    from matching.placement_bundle import shipped_weight

    prev = _cook(arm)
    try:
        weight = float(shipped_weight())
        def _cell(x):
            if isinstance(x, str):
                return FE.cell(x, "corepair")
            return x[0], x[1], None
        q_img, q, _ = _cell(qpath)
        r_img, r, _ = _cell(cpath)
        flags = FE.matcher_flags(weight)
        old = {k: getattr(P, k) for k in flags}
        for k, v in flags.items():
            setattr(P, k, v)
        for k, v in READING_FLAGS.items():
            old.setdefault(k, getattr(P, k))
            setattr(P, k, v)
        try:
            from matching import placement_matcher as PM
            PM._SIDE_CACHE.clear()
            wiring = None
            _want = str(getattr(P, "MATCH_OBJECTIVE", "pooled_dice")) == "chance_corrected"
            qj = getattr(PJ.places_only(q.subgraph), "pre_join", None) or q.subgraph
            rj = getattr(PJ.places_only(r.subgraph), "pre_join", None) or r.subgraph
            if _want and PJ.field_on() and PJ.join_on():
                wiring = (qj, rj)
            c = joint_mcs(PJ.places_only(q.subgraph), PJ.places_only(r.subgraph),
                          q.sigs, r.sigs, placement_images=(q_img, r_img), dense_wiring=wiring)
        finally:
            for k, v in old.items():
                setattr(P, k, v)
        rec = {
            "score": float(c.score_shipped),
            "n_mapped": len(getattr(c, "mapping", {}) or {}),
            "node_credit": float(getattr(c, "node_credit", 0.0)),
            "edge_credit": float(getattr(c, "edge_credit", 0.0)),
            "node_term": float(getattr(c, "node_term", 0.0)),
            "edge_term": float(getattr(c, "edge_term", 0.0)),
            "denominator": float(getattr(c, "denominator", 0.0)),
        }
        sr = getattr(c, "scorer_record", None)
        if isinstance(sr, dict):
            rec["scorer_record"] = sr
            if isinstance(sr.get("terms"), dict):
                rec["terms"] = dict(sr["terms"])
            if isinstance(sr.get("place"), dict):
                rec["place"] = {k: sr["place"].get(k) for k in
                                ("n_places_matched", "n_places_with_content", "mass", "credit")}
        import numpy as _np
        ga = PJ.places_only(q.subgraph)
        gb = PJ.places_only(r.subgraph)
        rec["nA"] = int(len(ga.nodes))
        rec["nB"] = int(len(gb.nodes))
        return rec
    finally:
        restore(prev)


# --------------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------------
def rank_auc(ranks: Sequence[int], pool: int) -> float:
    import numpy as np
    return float(np.mean([(pool - r) / (pool - 1.0) for r in ranks]))


def bootstrap_ci(vals: Sequence[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    import numpy as np
    a = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    b = a[idx].mean(axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
