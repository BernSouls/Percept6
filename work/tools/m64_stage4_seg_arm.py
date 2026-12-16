"""M64 Stage 4 (4.2 / 4.3) -- the ONE settled arm: 4-channel segregated scoring.

`Phase 2R ON + MATERIAL_CLIQUE_KNN_K=6 + MATCH_SEGREGATED_CHANNELS=True` over the JOINED
graph (dense field + dense join), equal channel priors (1,1,1,1), gamma 0, eta 0, cohort
off, colour-lab off, DENSE_FIELD on -- exactly the `seg_default` arm of the Stage 4.1 DEV
gate (`Topology/m64_stage4_dev41_summary.json`: single-view DEV AUC 0.8958, top-1 0.7708,
against shipped_k6 0.8819 / phase2r_k6 0.8681 already recorded there).

The Stage 4 scope directive (reviewer): the legacy OFF-flag (`shipped_k6`, Phase 2R OFF) and
the monolithic `phase2r_k6` baselines are NOT re-run in Stage 4.2 / 4.3; the recorded repo
numbers are the comparison.  This module exists so that the multi-view and CONFIRM tools run
the single arm with ONE process configuration and per-worker image caches:

  * `configure(frozen)` sets every parameter ONCE per worker process;
  * `pack(path, tag)` loads the cell (`placement_frontend.cell`), the joined graph, the
    four channel subgraphs (`channel_graphs.channel_subgraphs`) and the cross-channel
    bridge (`channel_graphs.bridge_for`) and MEMOISES them per worker keyed by the image
    path while the cell memo still holds that exact graph object (the memo self-heals when
    the cell memo is flushed);
  * `view_record(qpack, cpack, nulls, raw_nulls)` runs the arithmetic of
    `channel_graphs.score_channel_pair` on the cached packs (same partition, same per-channel
    `align_channel_symmetric`, same `bridge_kappa`, same `fused_pair_score`).

The per-view record is BIT-IDENTICAL to the Stage 4.1 `seg_default` arm: verified against the
one multi-view smoke row committed at a54ddac (4 views, 15-digit equality).
"""
from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in os.sys.path:
    os.sys.path.insert(0, str(ROOT))
if str(ROOT / "work" / "tools") not in os.sys.path:
    os.sys.path.insert(0, str(ROOT / "work" / "tools"))

FROZEN_PATH = ROOT / "Topology" / "m64_stage4_frozen.json"
CORPUS = ROOT / "data" / "ETH-80-master"
CLIQUE_K = 6

#: THE STAGE 4 CONFIG (written down before CONFIRM; `frozen()` reads the file when present)
FROZEN_DEFAULT: Dict[str, Any] = {
    "MATCH_SEGREGATED_CHANNELS": True,
    "MATCH_CHANNEL_DENSE_FIELD": True,
    "MATCH_CHANNEL_COLOUR_LAB": False,
    "MATCH_CHANNEL_BINDING": False,
    "MATCH_CHANNEL_BINDING_WEIGHT": 0.0,
    "MATCH_COHORT_CONTRAST": False,
    "MATCH_CHANNEL_GAMMA": 0.0,
    "MATCH_CHANNEL_WEIGHTS": "1,1,1,1",
    "MATCH_MULTIVIEW": True,
    "MATERIAL_CLIQUE_KNN_K": CLIQUE_K,
}

#: per-worker cell memo size: a batch of 4 pairs over 2 workers touches <= 2 pairs per
#: worker = <= 10 cells (1 query + 4 views each); 16 leaves headroom without ever flushing
#: inside a batch (10 cells is ~0.7 GB retained, safe for 2 workers in 3.9 GB).
CELLS_MAX = 16

#: per-worker image-pack memo cap (same bound as the cell memo)
PACK_MAX = 16


def frozen() -> Dict[str, Any]:
    """The frozen switches: the written file when present (Stage 4 freeze), else default."""
    if FROZEN_PATH.is_file():
        d = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
        if isinstance(d, dict) and d.get("frozen"):
            return dict(d["frozen"])
    return dict(FROZEN_DEFAULT)


def require_frozen_file() -> Dict[str, Any]:
    """CONFIRM requires the WRITTEN freeze (the freeze must precede CONFIRM)."""
    if not FROZEN_PATH.is_file():
        raise FileNotFoundError(
            "the written Stage 4 freeze is required before CONFIRM: %s" % FROZEN_PATH)
    d = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    if not isinstance(d, dict) or not d.get("frozen"):
        raise ValueError("freeze file carries no `frozen` block: %s" % FROZEN_PATH)
    return dict(d["frozen"])


# ---------------------------------------------------------------------------------------------
# one-time process configuration
# ---------------------------------------------------------------------------------------------
_CONFIGURED: Dict[str, Any] = {}


def configure(fr: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Set the single settled arm ONCE per process (idempotent)."""
    import parameters as P
    from matching import placement_frontend as FE
    from matching.placement_bundle import shipped_weight

    f = dict(fr) if fr is not None else frozen()
    P.PLACEMENT_NODE_COLOUR = True
    P.PLACEMENT_NODE_COLOUR_LAM_L = 0.0
    P.CHROMATIC_OPPONENT_COLOR_CONSTANCY = True
    P.POLARITY_RICH_FIELD_UNIFIED = True
    P.EDGE_SURFACE_GROUPING_POST_TIER3 = True
    P.RECURRENT_GROUPING_ENABLED = False
    P.RECURRENT_GROUPING_STEPS = 4
    P.PLACEMENT_DENSE_FIELD = True
    P.PLACEMENT_DENSE_JOIN = True
    P.MATERIAL_CLIQUE_KNN_K = int(f.get("MATERIAL_CLIQUE_KNN_K", CLIQUE_K))
    P.MATCH_OBJECTIVE = "chance_corrected"
    P.MATCH_CORRESPONDENCE = True
    P.MATCH_CORRESPONDENCE_CHARGE = "off"
    P.PLACEMENT_SCORE_EVIDENCE = True
    P.PLACEMENT_SCORE_WEIGHT = 0.0
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)
    #: NOTE: matcher_flags sets PLACEMENT_SCORE_WEIGHT = the shipped weight (0.375) LAST; it
    #: must stay there -- zeroing it changes the front-end switch digest and every graph
    #: cache entry misses.
    FE.apply_recipe()
    P.MATCH_SEGREGATED_CHANNELS = bool(f.get("MATCH_SEGREGATED_CHANNELS", True))
    P.MATCH_CHANNEL_DENSE_FIELD = bool(f.get("MATCH_CHANNEL_DENSE_FIELD", True))
    P.MATCH_CHANNEL_COLOUR_LAB = bool(f.get("MATCH_CHANNEL_COLOUR_LAB", False))
    P.MATCH_CHANNEL_BINDING = bool(f.get("MATCH_CHANNEL_BINDING", False))
    P.MATCH_CHANNEL_BINDING_WEIGHT = float(f.get("MATCH_CHANNEL_BINDING_WEIGHT", 0.0))
    P.MATCH_COHORT_CONTRAST = bool(f.get("MATCH_COHORT_CONTRAST", False))
    P.MATCH_CHANNEL_GAMMA = float(f.get("MATCH_CHANNEL_GAMMA", 0.0))
    P.MATCH_CHANNEL_WEIGHTS = str(f.get("MATCH_CHANNEL_WEIGHTS", "1,1,1,1"))
    P.MATCH_MULTIVIEW = bool(f.get("MATCH_MULTIVIEW", True))
    P.MATCH_CHANNEL_NEG_DELTA = 0.08
    P.MATCH_CHANNEL_KNN_K = 12
    P.MATCH_CHANNEL_KNN_RADIUS_SCALES = 4.0
    P.MATCH_CHANNEL_BUDGET_DIVIDE = False
    P.MATCH_CHANNEL_MIN_PAIR_EVALS = 10000
    FE._CELLS_MAX = CELLS_MAX
    _CONFIGURED["frozen"] = f
    return f


def configured() -> bool:
    return bool(_CONFIGURED)


# ---------------------------------------------------------------------------------------------
# per-worker image pack (cell + joined graph + channel subgraphs + bridge), memoised
# ---------------------------------------------------------------------------------------------
_PACKS: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()


def clear_packs() -> None:
    _PACKS.clear()


def pack(path: str, tag: str = "m64-s4") -> Dict[str, Any]:
    """(image, joined graph, sigs, channel subgraphs, bridge) for one image, memoised.

    The memo is keyed by the image path and validated against the cell memo: when the cell
    memo has been flushed (`FE.clear_cells`) the entry is rebuilt, so a pack never keeps an
    orphaned graph alive across a flush.
    """
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    import matching.channel_graphs as CG

    ent = _PACKS.get(path)
    if ent is not None:
        cell_ent = FE._CELLS.get(path)
        if cell_ent is not None and cell_ent[1] is ent["graph"]:
            _PACKS.move_to_end(path)
            return ent
        _PACKS.pop(path, None)
    t0 = time.perf_counter()
    img, g, side = FE.cell(path, tag)
    t_cell = time.perf_counter() - t0
    #: the JOINED graph is what the channel partition reads (dense_wiring in the gate)
    joined = getattr(PJ.places_only(g.subgraph), "pre_join", None) or g.subgraph
    t0 = time.perf_counter()
    channels = CG.channel_subgraphs(joined, g.sigs, image=img)
    bridge = CG.bridge_for(joined, g.sigs)
    t_sub = time.perf_counter() - t0
    ent = {"path": path, "img": img, "graph": g, "joined": joined, "sigs": g.sigs,
           "channels": channels, "bridge": bridge, "t_cell": t_cell, "t_sub": t_sub}
    _PACKS[path] = ent
    while len(_PACKS) > PACK_MAX:
        _PACKS.popitem(last=False)
    return ent


def view_record(qp: Mapping[str, Any], cp: Mapping[str, Any], *,
                nulls: Optional[Mapping[str, float]] = None,
                raw_nulls: Optional[Mapping[str, float]] = None) -> Dict[str, Any]:
    """The `channel_graphs.score_channel_pair` record for one (query, stored view) pair,
    computed on the cached packs (same arithmetic, same order)."""
    import matching.channel_graphs as CG

    ca, cb = qp["channels"], cp["channels"]
    sigs_a, sigs_b = qp["sigs"], cp["sigs"]
    img_a, img_b = qp["img"], cp["img"]
    present = CG.channel_presence(ca, cb)
    n_present = sum(1 for ch in CG.CHANNELS if present[ch]["present"])
    div = (n_present if (n_present > 1 and bool(CG._flag("MATCH_CHANNEL_BUDGET_DIVIDE", False)))
           else 1)
    t0 = time.perf_counter()
    results: Dict[str, Any] = {}
    for ch in CG.CHANNELS:
        results[ch] = CG.align_channel_symmetric(ca[ch], cb[ch], sigs_a, sigs_b, ch,
                                                 images=(img_a, img_b), budget_div=div)
    t_align = time.perf_counter() - t0
    merged: Dict[int, int] = {}
    for ch in CG.CHANNELS:
        for u, v in (results[ch].get("mapping") or {}).items():
            merged[int(u)] = int(v)
    bind_rec = CG.bridge_kappa(merged, qp["bridge"], qp["joined"],
                               cp["bridge"], cp["joined"])
    fused = CG.fused_pair_score(results, ca, cb, nulls=nulls, raw_nulls=raw_nulls,
                                bind=bind_rec)
    return {"fused": fused, "channels": results, "bridge": bind_rec,
            "presence": present, "t_align": round(t_align, 3),
            "t_partition": round(float(qp["t_sub"]), 3)}


def slim_view(rec: Mapping[str, Any], raw_nulls: Optional[Mapping[str, float]] = None
              ) -> Dict[str, Any]:
    """The storable view record (no per-channel mappings), same slim shape as the gate."""
    from matching import channel_graphs as CG

    fused = dict(rec.get("fused") or {})
    out_ch: Dict[str, Any] = {}
    for ch in CG.CHANNELS:
        r = (rec.get("channels") or {}).get(ch) or {}
        out_ch[ch] = {k: r.get(k) for k in
                      ("score", "preclip", "n_a", "n_b", "n_mapped", "direction",
                       "budget_exhausted", "rounds_used", "node_coverage", "edge_coverage",
                       "empty", "present")}
    br = rec.get("bridge") or None
    bridge = None
    if br is not None:
        bridge = {"kappa": br.get("kappa"), "mass": br.get("mass"),
                  "credit": br.get("credit"), "n_checkable": br.get("n_checkable")}
    if raw_nulls is not None and "raw_nulls" not in fused:
        fused["raw_nulls"] = dict(raw_nulls)
    return {"fused": fused, "channels": out_ch, "bridge": bridge,
            "presence": rec.get("presence"), "t_align": rec.get("t_align")}


def image_path(obj: str, view: str) -> str:
    import m58_labels as LB
    return LB.image_path(str(CORPUS), obj, view=view)


# ---------------------------------------------------------------------------------------------
# metrics (identical to the Stage 4.1 gate)
# ---------------------------------------------------------------------------------------------
def wauc(pairs: Sequence[Mapping[str, Any]], get) -> Optional[float]:
    lab = [1 if r["is_truth"] else 0 for r in pairs]
    if sum(lab) == 0 or sum(lab) == len(lab):
        return None
    vals = []
    for r in pairs:
        v = get(r)
        if v is None:
            return None
        vals.append(float(v))
    srt = sorted(range(len(pairs)), key=lambda i: vals[i])
    ranks: Dict[int, float] = {}
    i = 0
    while i < len(srt):
        j = i
        while j < len(srt) and vals[srt[j]] == vals[srt[i]]:
            j += 1
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[srt[k]] = avg
        i = j
    n1 = sum(lab)
    n0 = len(lab) - n1
    rsum = sum(ranks[i] for i in range(len(pairs)) if lab[i])
    return (rsum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def top1(pairs: Sequence[Mapping[str, Any]], get) -> Optional[int]:
    vals = [get(r) for r in pairs]
    if any(v is None for v in vals):
        return None
    mx = max(vals)
    return 1 if any(r["is_truth"] and v == mx for r, v in zip(pairs, vals)) else 0


def gap(pairs: Sequence[Mapping[str, Any]], get) -> Optional[float]:
    t = [get(r) for r in pairs if r["is_truth"]]
    i = [get(r) for r in pairs if not r["is_truth"]]
    if not t or not i or any(v is None for v in t + i):
        return None
    return float(max(t) - max(i))


def group_summary(rows: Sequence[Mapping[str, Any]], get, n_impostors: int = 3
                  ) -> Dict[str, Any]:
    by_q: Dict[str, List[Mapping[str, Any]]] = {}
    for r in rows:
        by_q.setdefault(r["query"], []).append(r)
    aucs, t1s, gaps = [], [], []
    for g in by_q.values():
        if len(g) != 1 + n_impostors:
            continue
        a = wauc(g, get)
        if a is not None:
            aucs.append(a)
        t = top1(g, get)
        if t is not None:
            t1s.append(t)
        gp = gap(g, get)
        if gp is not None:
            gaps.append(gp)
    return {"auc": (sum(aucs) / len(aucs)) if aucs else None,
            "auc_per_query": aucs,
            "top1": (sum(t1s) / len(t1s)) if t1s else None,
            "top1_n": int(sum(t1s)), "n_queries": len(aucs),
            "gap_mean": (sum(gaps) / len(gaps)) if gaps else None}


def view_get(view: str, section: str = "seg"):
    """Get one stored view's fused score (section "seg") or a per-channel score."""
    def get(r):
        for v in r.get("views") or []:
            if v["stored_view"] == view:
                return ((v.get(section) or {}).get("fused") or {}).get("score")
        return None
    return get


def bestof_get(views: Sequence[str], section: str = "seg"):
    """POST-FUSION best-of-k: max over the listed views of the FUSED view score."""
    def get(r):
        vals = []
        for v in r.get("views") or []:
            if v["stored_view"] not in views:
                continue
            s = ((v.get(section) or {}).get("fused") or {}).get("score")
            if s is not None:
                vals.append(float(s))
        return max(vals) if vals else None
    return get


def chan_get(view: str, ch: str, key: str):
    def get(r):
        for v in r.get("views") or []:
            if v["stored_view"] == view:
                seg = v.get("seg") or {}
                if key == "score":
                    return ((seg.get("channels") or {}).get(ch) or {}).get("score")
                if key == "utility":
                    return ((seg.get("fused") or {}).get("utilities") or {}).get(ch)
                if key == "preclip":
                    return ((seg.get("channels") or {}).get(ch) or {}).get("preclip")
        return None
    return get


def chosen_counts(rows: Sequence[Mapping[str, Any]], views: Sequence[str]
                  ) -> Dict[str, int]:
    out: Dict[str, int] = {v: 0 for v in views}
    for r in rows:
        best_v, best_s = None, None
        for v in r.get("views") or []:
            if v["stored_view"] not in views:
                continue
            s = ((v.get("seg") or {}).get("fused") or {}).get("score")
            if s is not None and (best_s is None or float(s) > best_s):
                best_v, best_s = v["stored_view"], float(s)
        if best_v is not None:
            out[best_v] = out.get(best_v, 0) + 1
    return out


def truth_impostor_per_view(rows: Sequence[Mapping[str, Any]], views: Sequence[str]
                            ) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for vw in views:
        get = view_get(vw)
        tt = [float(get(r)) for r in rows if r["is_truth"] and get(r) is not None]
        ii = [float(get(r)) for r in rows if (not r["is_truth"]) and get(r) is not None]
        out[vw] = {"truth_mean": (sum(tt) / len(tt)) if tt else None,
                   "imp_mean": (sum(ii) / len(ii)) if ii else None,
                   "gap": ((sum(tt) / len(tt)) - (sum(ii) / len(ii))) if tt and ii else None}
    return out


def per_channel_view(rows: Sequence[Mapping[str, Any]], views: Sequence[str],
                     channels: Sequence[str]) -> Dict[str, Any]:
    """Finding-4 breakdown: standalone AUC + utility AUC + gap + budget-exhausted rate per
    channel per stored view."""
    out: Dict[str, Any] = {}
    for ch in channels:
        out[ch] = {}
        for vw in views:
            sa = group_summary(rows, chan_get(vw, ch, "score"))
            ut = group_summary(rows, chan_get(vw, ch, "utility"))
            ex = 0
            n = 0
            for r in rows:
                for v in r.get("views") or []:
                    if v["stored_view"] == vw:
                        c = ((v.get("seg") or {}).get("channels") or {}).get(ch) or {}
                        n += 1
                        if c.get("budget_exhausted"):
                            ex += 1
            out[ch][vw] = {"standalone": sa, "utility": ut,
                           "budget_exhausted_rate": (ex / n) if n else None}
    return out


def per_channel_bestof(rows: Sequence[Mapping[str, Any]], views: Sequence[str],
                       channels: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for ch in channels:
        def get_best(r, c=ch):
            vals = []
            for v in r.get("views") or []:
                if v["stored_view"] not in views:
                    continue
                s = (((v.get("seg") or {}).get("channels") or {}).get(c) or {}).get("score")
                if s is not None:
                    vals.append(float(s))
            return max(vals) if vals else None
        out[ch] = group_summary(rows, get_best)
    return out
