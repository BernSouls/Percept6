"""M66 / STAGE 6 -- the ZERO-LEAKAGE FIT TOOL (fit32 ONLY).

Learns `matching/feature_evidence_s6.json` (tolerances + weights, Layer 1) from the FIT32
pool ONLY, plus the 16 Leave-One-Object-Out profiles the DEV gate needs for its
`FIT32 ∩ DEV-impostor` candidates, and a machine-checkable leakage manifest
(`Topology/m66_s6_fit_manifest.json`).

PROTOCOL (Topology/M66_S6_PLAN.md §0):
  * FIT32  = the 32 non-query, non-reserved objects (`feature_evidence.FIT32_OBJECT_IDS`).
  * res16  (m58_null_reserved reference_objects) and conf16 (m64_stage4_confirm queries)
    are NEVER fixtures; dev16 is NEVER a fit pool.  The tool REFUSES to run if any
    planned query or candidate object falls outside FIT32.
  * The confirm artifact is opened ONLY for the mandatory leakage AUDIT (pair ids --
    never a stored score, never a label used in fitting).
  * Fixtures are built from the FIT objects' OWN images: query view 066-063 against the
    three Stage-4 stored labels (N=090-045, M=090-090, F=045-000) for the truth pair and
    for 3 FIT-only shortlist impostors per query (32 x 4 x 3 = 384 pairs).

WHAT IS LEARNED (stored as COMPACT scalars -- one float per tau/weight entry -- with
the aggregate provenance summarised once in `provenance.entry_summary` and the
manifest; the per-entry dicts of the first profile were ~15 MB of re-parsed bloat):
  * tau (broad class, per channel; pattern key, per channel): `select_tau` on cell
    DEVIANCES of ALIGNED same-class node pairs only -- kept mapping cells with
    grid > 0, plus the per-row best same-class grid > 0 cell for rows the matcher
    left unmatched; grid == 0 cells (deviance clamp 26.28) are NEVER sampled (M66
    audit fix 1).  Positives come from truth pairs, negatives from impostor pairs;
    anti-collapse rule and [0.5, 3.0] band included (A6).  Base tau is 1.0 (the
    kernel's own scale: similarity(cell_deviance, 1.0) == cell).
  * w_node[channel][pattern_key] (min support MIN_NODE_PATTERN_SUPPORT) AND
    w_node[channel][class], w_edge[channel][et], w_motif[channel][key]:
    `estimate_weight` -- a THREE-way Wilson gate (M66 audit fix 2): Wilson LCB beats
    chance -> exp(LLR) in clamps [0.05, 3.0]; Wilson UCB below chance (significant
    impostor skew, enough support) -> exp(LLR) < 1 floored at 0.05; anything else
    (ubiquitous non-discriminative classes, sparse keys) -> NEUTRAL 1.0, so neither
    a ubiquitous class nor an unseen motif can drag `edge_weight` to ~0.06.  Counts
    mirror `channel_score`'s own S6 credit gates exactly (kept = matched with cc > 0;
    chargeable preserved edges; both sides' motif keys).  w_place / w_continuity are
    neutral by absence (not fitted; declared in provenance).
  * Alignments are measured with ALL Stage 6 switches OFF (the frozen Stage-5 settled
    arm): the counts describe the pre-profile pipeline the profile then reweights.

LOO: for each of the 16 `DEV_IMPOSTOR_OVERLAP` objects a profile is refit with every
fixture pair TOUCHING that object removed (query side or candidate side), manifest
`loo: true` + the remaining overlap declared.  The DEV harness routes a pair whose
candidate is in the overlap to that candidate's LOO profile; every other pair reads
the full profile (whose candidates are, by construction, never in FIT32).

Fragments are cached per pair under `work/cache/m66_s6_fit/` (NOT in git; the whole
`work/cache/` tree is gitignored) and the run is resumable: re-running `fit` skips
completed pairs.  Every 16 completed rows the tool writes and PUSHES a small status
checkpoint (`Topology/m66_s6_fit_progress.json`) so a multi-hour run leaves a pushed
trail without any binary entering git (M66 audit fix 3).

Usage:
  python work/tools/m66_s6_fit.py fit     [--workers 2] [--limit N]
  python work/tools/m66_s6_fit.py audit                   # leakage audit only, no fit
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "work" / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import m64_stage4_seg_arm as SA          # noqa: E402
import m65_s5_dev as S5                  # noqa: E402

FE_OUT = ROOT / "matching" / "feature_evidence_s6.json"
LOO_DIR = ROOT / "matching" / "feature_evidence_s6_loo"
MANIFEST_OUT = ROOT / "Topology" / "m66_s6_fit_manifest.json"
ROWS_DIR = ROOT / "work" / "cache" / "m66_s6_fit" / "rows"

DEV_OBJS: Tuple[str, ...] = ("apple/1", "apple/2", "car/1", "car/2", "cow/1", "cow/2",
                             "cup/1", "cup/2", "dog/1", "dog/2", "horse/1", "horse/2",
                             "pear/1", "pear/2", "tomato/1", "tomato/2")
BINS = ("N", "M", "F")
BIN_STORED = {"N": "090-045", "M": "090-090", "F": "045-000"}
QUERY_VIEW = "066-063"
N_IMPOSTORS = 3
#: Per (pair, channel, class) cap on same-class deviance rows kept for `select_tau`.
#: Deterministic (sorted-node order), plenty for separation means, keeps the fragment
#: cache small enough to hold in memory across the 16 LOO re-aggregations.
TAU_CAP_PER_CLASS = 400
#: [M66 audit fix 2a] a node PATTERN must recur at least this many times across kept
#: nodes (truth + impostor) before it earns a learned w_node entry.  Ultra-rare
#: patterns stay unseen -> neutral 1.0 instead of becoming significance noise.
MIN_NODE_PATTERN_SUPPORT = 10
CG_CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
#: Small pushed checkpoint for multi-hour runs (M66 audit fix 3): the row fragments
#: live in gitignored work/cache; this JSON is what actually reaches the remote.
PROGRESS_OUT = ROOT / "Topology" / "m66_s6_fit_progress.json"


def _fit_pool() -> Tuple[str, ...]:
    from matching.feature_evidence import FIT32_OBJECT_IDS
    return tuple(sorted(FIT32_OBJECT_IDS))


def dev_overlap_audit() -> List[str]:
    from matching.feature_evidence import DEV_IMPOSTOR_OVERLAP
    return sorted(DEV_IMPOSTOR_OVERLAP)


# ----------------------------------------------------------------------------------
# plans + leakage audit
# ----------------------------------------------------------------------------------
def impostors_for(q: str, fit: Tuple[str, ...]) -> List[str]:
    """3 FIT-only impostors for query q: door shortlist first (the DEV gate's own
    rule), then same-class FIT objects, then the rest of FIT32 -- deterministic and
    guaranteed to stay inside the fit pool."""
    import m58_labels as LB
    out: List[str] = []
    try:
        short = list(LB.shortlist(q, 8))
    except Exception:
        short = []
    cls = q.split("/")[0]
    same = [o for o in fit if o.startswith(cls + "/") and o != q]
    rest = [o for o in fit if not o.startswith(cls + "/")]
    for src in (short, same, rest):
        for c in src:
            if c != q and c in fit and c not in out:
                out.append(c)
            if len(out) >= N_IMPOSTORS:
                return out
    raise RuntimeError("query %s has fewer than %d FIT impostors" % (q, N_IMPOSTORS))


def fit_plan() -> List[Dict[str, Any]]:
    fit = _fit_pool()
    out: List[Dict[str, Any]] = []
    for q in fit:
        imps = impostors_for(q, fit)
        for b in BINS:
            label = BIN_STORED[b]
            for c in [q] + imps:
                out.append({"query": q, "cand": c, "bin": b, "query_view": QUERY_VIEW,
                            "stored_label": label, "is_truth": c == q})
    return out


def plan_digest(rows: List[Dict[str, Any]]) -> str:
    keys = ("query", "cand", "bin", "query_view", "stored_label", "is_truth")
    return hashlib.sha256(json.dumps([[r[k] for k in keys] for r in rows],
                                     sort_keys=True).encode()).hexdigest()


def confirm_impostor_audit() -> Dict[str, Any]:
    """Mandatory leakage audit (M66 plan §0): WHICH FIT32 objects appear as shortlist
    impostors in the CONFIRM plan.  Reads pair ids ONLY -- never a stored score."""
    path = ROOT / "Topology" / "m64_stage4_confirm.json"
    data = json.loads(path.read_text())
    fit = set(_fit_pool())
    conf_queries = {str(r.get("query", "")) for r in data.get("rows", [])
                    if r.get("is_truth")}
    impostors = {str(r.get("cand", "")) for r in data.get("rows", [])
                 if not r.get("is_truth")}
    overlap = sorted(fit & impostors)
    return {
        "confirm_artifact": "Topology/m64_stage4_confirm.json",
        "read": "pair ids only (query/cand/is_truth -- no scores)",
        "confirm_queries": sorted(conf_queries),
        "fit32_in_confirm_impostors": overlap,
        "n_fit32_in_confirm_impostors": len(overlap),
        "fit32_untouched_by_confirm": sorted(fit - impostors - conf_queries),
    }


def _res16_ids() -> set:
    reserved = json.loads((ROOT / "Topology" / "m58_null_reserved.json").read_text())
    return set(reserved.get("reference_objects") or [])


def assert_fit_only(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Plan-level refusal: any query/cand outside FIT32 aborts before an image opens."""
    fit = set(_fit_pool())
    planned = {r["query"] for r in rows} | {r["cand"] for r in rows}
    bad = sorted(planned - fit)
    if bad:
        raise SystemExit("REFUSED: fit plan touches objects outside FIT32: %s" % bad)
    hits_res = sorted(planned & _res16_ids())
    hits_dev = sorted(planned & set(DEV_OBJS))
    if hits_res or hits_dev:
        raise SystemExit("REFUSED: fit plan touches res16=%s dev16=%s"
                         % (hits_res, hits_dev))
    conf = confirm_impostor_audit()
    return {"n_rows": len(rows), "fit_objects": sorted(fit),
            "res16_overlap": [], "dev16_overlap": [],
            "conf16_query_overlap": sorted(planned & set(conf["confirm_queries"])),
            "note": "confirm shortlist impostor ids are AUDITED below, never fitted"}


# ----------------------------------------------------------------------------------
# per-pair stats
# ----------------------------------------------------------------------------------
def _node_chance(ka: List[str], kb: List[str]) -> Dict[str, float]:
    import matching.objective as OBJ
    try:
        return dict(OBJ.node_null_levels(ka, kb))
    except KeyError:
        return {str(k): 1.0 for k in sorted(set(ka) & set(kb))}


class _MotifRecorder:
    """Dummy profile for `CG._s6_edge_weight`: records motif keys, returns 1.0."""

    def __init__(self):
        self.keys: Tuple[str, ...] = ()

    def edge_weight(self, channel, et, ep, motif_keys):
        self.keys = tuple(motif_keys)
        return 1.0


def _aligned_tau_cells(grid: Any, ka: List[str], kb: List[str],
                       kept: Dict[int, int], ia: Dict[int, int], ib: Dict[int, int],
                       jj_by_cls: Dict[str, List[int]]
                       ) -> Dict[str, List[Tuple[int, int]]]:
    """[M66 audit fix 1] class -> sampled (i, j) cells for `select_tau`.

    ONLY aligned/matched cells: kept mapping cells with the same class on both ends
    and `grid > 0`, plus for every A-row the matcher left unmatched that row's best
    same-class cell when it is `> 0`.  `grid == 0` cells (deviance clamp 26.28) are
    never returned.  Pure function -- unit-pinned by
    `tests/test_m66_fit_sampling.py`.
    """
    out: Dict[str, List[Tuple[int, int]]] = {}
    for u, v in sorted(kept.items()):
        if u not in ia or v not in ib:
            continue
        i, j = ia[u], ib[v]
        if ka[i] != kb[j] or float(grid[i, j]) <= 0.0:
            continue
        out.setdefault(ka[i], []).append((i, j))
    matched_i = {i for cells in out.values() for i, _ in cells}
    for i in range(len(ka)):
        if i in matched_i:
            continue
        best_j, best_g = None, 0.0
        for j in jj_by_cls.get(ka[i], ()):
            g = float(grid[i, j])
            if g > best_g:
                best_j, best_g = j, g
        if best_j is not None and best_g > 0.0:
            out.setdefault(ka[i], []).append((i, best_j))
    return out


def pair_stats(row: Dict[str, Any]) -> Dict[str, Any]:
    """One fixture pair -> tau rows (npz payload) + count tallies + local id tables.

    Runs the FROZEN Stage-5 arm with every Stage 6 switch OFF (forced below, so the
    provenance claim is true regardless of ambient env): the counts describe the
    pre-profile pipeline the learned profile then reweights.

    [M66 audit fix 1] tau rows are sampled ONLY from aligned/matched cells -- kept
    mapping cells with grid > 0 on both ends of the same class, plus the per-row best
    same-class cell for rows the matcher left unmatched.  The old Cartesian
    |A_c| x |B_c| dump fed the ~97% grid == 0 cells (deviance clamp 26.28) into
    select_tau's lists and drowned the true viewpoint variation.
    """
    import numpy as np
    import parameters as P
    import matching.channel_graphs as CG
    import matching.objective as OBJ
    from core.types import UNDIRECTED_EDGE_TYPES
    from matching.feature_evidence import cell_deviance, pattern_key

    if not SA.configured():
        S5.configure_s5()
    #: every Stage 6 switch OFF at count time (M66 audit: provenance truthfulness)
    P.MATCH_S6_FEATURE_EVIDENCE = False
    P.MATCH_S6_FEATURE_PROFILE = ""
    P.MATCH_S6_SWAP_COUNTER = False
    P.MATCH_S6_SWAP_BUDGET_SHARE = 0.0
    P.MATCH_S6_COHORT_LIVE = False
    P.MATCH_S6_COHORT_RAW_EVIDENCE = False
    P.MATCH_S6_PRUNE = False

    qp = SA.pack(SA.image_path(row["query"], row["query_view"]))
    cp = SA.pack(SA.image_path(row["cand"], row["stored_label"]))
    sigs_a, sigs_b = qp["sigs"], cp["sigs"]
    img_a, img_b = qp["img"], cp["img"]

    tau_ch: List[str] = []
    tau_cls: List[int] = []
    tau_pa: List[int] = []
    tau_pb: List[int] = []
    tau_dev: List[float] = []
    class_table: Dict[str, int] = {}          # "channel|class" -> local id
    pat_table: Dict[str, int] = {}            # pattern key -> local id

    def _cls_id(ch: str, name: str) -> int:
        return class_table.setdefault("%s|%s" % (ch, name), len(class_table))

    def _pat_id(pk: str) -> int:
        return pat_table.setdefault(pk, len(pat_table))

    counts: Dict[str, Any] = {"is_truth": bool(row["is_truth"]),
                              "query": row["query"], "cand": row["cand"],
                              "bin": row["bin"], "channels": {}}
    rec = _MotifRecorder()

    for ch in CG.CHANNELS:
        sub_a = qp["channels"][ch]
        sub_b = cp["channels"][ch]
        na = sorted(int(n) for n in sub_a.nodes)
        nb = sorted(int(n) for n in sub_b.nodes)
        ch_counts: Dict[str, Any] = {
            "n_kept": 0, "node_by_class": {}, "node_by_pattern": {},
            "edge_total": 0, "edge_by_type": {},
            "motif_total": 0, "motif_by_key": {},
        }
        if not na or not nb:
            counts["channels"][ch] = ch_counts
            continue
        ka = [str((sigs_a.get(n) or (None,))[0]) for n in na]
        kb = [str((sigs_b.get(n) or (None,))[0]) for n in nb]
        grid = CG._node_grid(sub_a, sub_b, na, nb, sigs_a, sigs_b, ch,
                             images=(img_a, img_b))
        chance = _node_chance(ka, kb)
        cc = OBJ.corrected_grid(grid, ka, kb, chance)

        #: B-side rows by class -- input to the aligned tau sampler that runs just
        #: after the alignment block (M66 audit fix 1 replaced the old Cartesian dump)
        jj_by_cls: Dict[str, List[int]] = {}
        for j, k in enumerate(kb):
            jj_by_cls.setdefault(k, []).append(j)

        # ---- alignment (Stage-5 arm, S6 off) + the score's own credit gates
        align = CG.align_channel_symmetric(sub_a, sub_b, sigs_a, sigs_b, ch,
                                           images=(img_a, img_b),
                                           node_chance=dict(chance))
        mapping = {int(u): int(v) for u, v in (align.get("mapping") or {}).items()}
        ia = {n: i for i, n in enumerate(na)}
        ib = {n: j for j, n in enumerate(nb)}
        kept: Dict[int, int] = {}
        for u, v in sorted(mapping.items()):
            if u in ia and v in ib and float(cc[ia[u], ib[v]]) > 0.0:
                kept[u] = v
                name = ka[ia[u]]
                ch_counts["n_kept"] += 1
                ch_counts["node_by_class"][name] = \
                    ch_counts["node_by_class"].get(name, 0) + 1
                #: [M66 audit fix 2a] pattern-level node tally (pattern_key) over the
                #: SAME kept-node population as the broad class tally; aggregate()
                #: fits w_node on both levels (plan: pattern keys before broad keys).
                pname = pattern_key((sigs_a.get(u) or (None, None))[1])
                ch_counts["node_by_pattern"][pname] = \
                    ch_counts["node_by_pattern"].get(pname, 0) + 1

        # ---- tau rows: ONLY aligned/matched cells (M66 audit fix 1).  The old
        # Cartesian |A_c|x|B_c| dump fed ~97% grid==0 cells (deviance clamp 26.28)
        # into select_tau and drowned true viewpoint variation.  Samples: kept
        # mapping cells (same class, grid>0) plus, for A-rows the matcher left
        # unmatched, that row's best same-class cell when it is >0.  grid==0 is
        # NEVER sampled.  Labels stay pair-level (aggregate reads is_truth from the
        # plan): truth pairs contribute positives, impostor pairs negatives.
        kept_cells = _aligned_tau_cells(grid, ka, kb, kept, ia, ib, jj_by_cls)
        for k in sorted(kept_cells):
            cells = kept_cells[k]
            if len(cells) > TAU_CAP_PER_CLASS:
                step = max(1, len(cells) // TAU_CAP_PER_CLASS)
                cells = cells[::step][:TAU_CAP_PER_CLASS]
            cid = _cls_id(ch, k)
            for i, j in cells:
                tau_ch.append(ch)
                tau_cls.append(cid)
                tau_pa.append(_pat_id(
                    pattern_key((sigs_a.get(na[i]) or (None, None))[1])))
                tau_pb.append(_pat_id(
                    pattern_key((sigs_b.get(nb[j]) or (None, None))[1])))
                tau_dev.append(cell_deviance(float(grid[i, j])))

        # ---- preserved chargeable edges + motif occurrences (channel_score S6 gates)
        from matching.objective import _edge_type_key, chargeable_types
        edge_chance = OBJ.edge_chance_levels(sub_a, sub_b)
        charge = chargeable_types(edge_chance)
        b_und = {(min(x, y), max(x, y), et) for x, y, et in sub_b.edges
                 if et in UNDIRECTED_EDGE_TYPES}
        b_dir = {(x, y, et) for x, y, et in sub_b.edges
                 if et not in UNDIRECTED_EDGE_TYPES}
        for x, y, et in sub_a.edges:
            if _edge_type_key(et) not in charge:
                continue
            u, v = kept.get(int(x)), kept.get(int(y))
            if u is None or v is None:
                continue
            target = ((min(u, v), max(u, v), et) if et in UNDIRECTED_EDGE_TYPES
                      else (u, v, et))
            present = (target in b_und if et in UNDIRECTED_EDGE_TYPES
                       else target in b_dir)
            if not present:
                continue
            et_key = str(getattr(et, "name", et))
            ch_counts["edge_total"] += 1
            ch_counts["edge_by_type"][et_key] = \
                ch_counts["edge_by_type"].get(et_key, 0) + 1
            # motif occurrences from BOTH sides (each side's keys feed the score's
            # geometric mean through `edge_weight`)
            for g, sx, sy, sg in ((sub_a, int(x), int(y), sigs_a),
                                  (sub_b, int(target[0]), int(target[1]), sigs_b)):
                rec.keys = ()
                CG._s6_edge_weight(rec, ch, g, sx, sy, et, sg)
                for mk in rec.keys:
                    ch_counts["motif_total"] += 1
                    ch_counts["motif_by_key"][mk] = \
                        ch_counts["motif_by_key"].get(mk, 0) + 1
        counts["channels"][ch] = ch_counts

    counts["class_table"] = class_table
    counts["pat_table"] = pat_table
    return {"tau": {"ch": tau_ch, "cls": tau_cls, "pa": tau_pa, "pb": tau_pb,
                    "dev": tau_dev},
            "counts": counts}


def _row_key(row: Dict[str, Any]) -> str:
    return "%s__%s__%s" % (row["query"].replace("/", "_"),
                           row["cand"].replace("/", "_"), row["bin"])


def _task(row: Dict[str, Any]) -> Dict[str, Any]:
    from matching.feature_evidence import code_digest
    t0 = time.perf_counter()
    key = _row_key(row)
    npz_path = ROWS_DIR / (key + ".npz")
    js_path = ROWS_DIR / (key + ".counts.json")
    digest = code_digest()
    if npz_path.exists() and js_path.exists():
        #: [M66 Step 0] cache is keyed by the code/profile/null digest: a
        #: fragment written under anything else is STALE and not reusable.
        try:
            stored = json.loads(js_path.read_text(encoding="utf-8")).get("code_digest")
        except Exception:
            stored = None
        if stored == digest:
            return {"key": key, "cached": True, "pair_s": 0.0}
        print("  stale fragment %s (digest %s != current %s): recomputing"
              % (key, stored, digest), flush=True)
    try:
        out = pair_stats(row)
        out["counts"]["code_digest"] = digest
        import numpy as np
        tmp_npz = Path(str(npz_path) + ".tmp")
        with open(tmp_npz, "wb") as fh:
            np.savez_compressed(
                fh,
                ch=np.array(out["tau"]["ch"], dtype="U16"),
                cls=np.array(out["tau"]["cls"], dtype=np.int32),
                pa=np.array(out["tau"]["pa"], dtype=np.int32),
                pb=np.array(out["tau"]["pb"], dtype=np.int32),
                dev=np.array(out["tau"]["dev"], dtype=np.float32),
            )
        os.replace(tmp_npz, npz_path)
        tmp_js = Path(str(js_path) + ".tmp")
        tmp_js.write_text(json.dumps(out["counts"]))
        os.replace(tmp_js, js_path)
        return {"key": key, "cached": False,
                "pair_s": round(time.perf_counter() - t0, 2)}
    except Exception as exc:                       # reported; row stays resumable
        return {"key": key, "error": "%s: %s" % (type(exc).__name__, exc),
                "pair_s": round(time.perf_counter() - t0, 2)}


# ----------------------------------------------------------------------------------
# aggregation -> profiles
# ----------------------------------------------------------------------------------
def _load_all(rows: List[Dict[str, Any]]):
    """Flat tau table with per-pair row ranges + counts, in plan order."""
    import numpy as np
    from matching.feature_evidence import code_digest
    chunks = {k: [] for k in ("ch", "cls", "pa", "pb", "dev")}
    pair_meta: List[Dict[str, Any]] = []
    counts: Dict[str, Dict[str, Any]] = {}
    class_of: Dict[str, Dict[str, int]] = {}
    pat_of: Dict[str, Dict[str, int]] = {}
    missing = []
    for row in rows:
        key = _row_key(row)
        npz_path = ROWS_DIR / (key + ".npz")
        js_path = ROWS_DIR / (key + ".counts.json")
        if not (npz_path.exists() and js_path.exists()):
            missing.append(key)
            continue
        start = sum(len(c) for c in chunks["dev"])
        with np.load(npz_path, allow_pickle=False) as z:
            n = int(len(z["dev"]))
            for k in ("ch", "cls", "pa", "pb", "dev"):
                chunks[k].append(z[k])
        doc = json.loads(js_path.read_text())
        stored = doc.pop("code_digest", None)
        if stored != code_digest():
            raise SystemExit(
                "REFUSED: fragment %s keyed to digest %s != current %s "
                "(code/profile/null changed; clear %s and re-run fit)"
                % (key, stored, code_digest(), ROWS_DIR))
        class_of[key] = doc.pop("class_table", {})
        pat_of[key] = doc.pop("pat_table", {})
        pair_meta.append({"key": key, "query": row["query"], "cand": row["cand"],
                          "is_truth": bool(row["is_truth"]), "start": start,
                          "end": start + n})
        counts[key] = doc
    arrays = {k: (np.concatenate(v) if v else np.zeros(0, dtype=np.float32))
              for k, v in chunks.items()}
    return arrays, pair_meta, counts, class_of, pat_of, missing


def _entry_tau(pos: List[float], neg: List[float]) -> Dict[str, Any]:
    from matching.feature_evidence import select_tau
    out = select_tau(pos, neg, base_tau=1.0)
    out["n_pos"] = len(pos)
    out["n_neg"] = len(neg)
    return out


def _validate(profile: Dict[str, Any]) -> None:
    from matching.feature_evidence import FeatureEvidenceProfile
    FeatureEvidenceProfile.from_dict(profile)


def aggregate(rows: List[Dict[str, Any]], manifest_base: Dict[str, Any],
              exclude: Optional[str] = None) -> Dict[str, Any]:
    """Fragments -> one validated profile.  `exclude` drops every fixture pair
    TOUCHING that object (query or candidate side) before any count/distance is read
    -- the Leave-One-Object-Out rule."""
    import numpy as np
    from matching.feature_evidence import (estimate_weight, TAU_MIN_SEP,
                                           TAU_CHANCE_MARGIN, TAU_POS_KEEP,
                                           TAU_IMPOSTOR_CEILING, TAU_WIDEN_MIN_GAIN)

    arrays, pair_meta, counts, class_of, pat_of, missing = _load_all(rows)
    if missing:
        raise SystemExit("REFUSED: %d fixture rows missing (run `fit` to completion): %s"
                         % (len(missing), missing[:5]))
    keep_pairs = [m for m in pair_meta
                  if not (exclude is not None
                          and (m["query"] == exclude or m["cand"] == exclude))]
    if not keep_pairs:
        raise SystemExit("REFUSED: no fixture pairs left after excluding %r" % exclude)

    # -------- tau: per channel, broad class + either-endpoint pattern groups
    glob_cls: Dict[Tuple[str, str], int] = {}
    glob_pat: Dict[str, int] = {}
    for m in keep_pairs:
        for kk in class_of[m["key"]]:
            ch_, name = kk.split("|", 1)
            glob_cls.setdefault((ch_, name), len(glob_cls))
        for pk in pat_of[m["key"]]:
            glob_pat.setdefault(pk, len(glob_pat))
    glob_cls_name = {v: k[1] for k, v in glob_cls.items()}
    glob_pat_name = {v: k for k, v in glob_pat.items()}

    # per-pair local id remap (ids are per-pair; global ids are rebuilt here)
    g_ch: List[str] = []
    g_cls: List[int] = []
    g_pa: List[int] = []
    g_pb: List[int] = []
    g_dev: List[float] = []
    g_truth: List[bool] = []
    for m in keep_pairs:
        n = m["end"] - m["start"]
        if n == 0:
            continue
        sl = slice(m["start"], m["end"])
        kt, pt = class_of[m["key"]], pat_of[m["key"]]
        c_map = np.zeros(max(kt.values()) + 1 if kt else 1, dtype=np.int64)
        for kk, lv in kt.items():
            ch_, name = kk.split("|", 1)
            c_map[lv] = glob_cls[(ch_, name)]
        p_map = np.zeros(max(pt.values()) + 1 if pt else 1, dtype=np.int64)
        for pk, lv in pt.items():
            p_map[lv] = glob_pat[pk]
        g_ch.extend(str(x) for x in arrays["ch"][sl])
        g_cls.extend(c_map[arrays["cls"][sl]].tolist())
        g_pa.extend(p_map[arrays["pa"][sl]].tolist())
        g_pb.extend(p_map[arrays["pb"][sl]].tolist())
        g_dev.extend(float(x) for x in arrays["dev"][sl])
        g_truth.extend([m["is_truth"]] * n)

    broad_groups: Dict[Tuple[str, str], List[Tuple[bool, float]]] = {}
    pat_groups: Dict[Tuple[str, str], List[Tuple[bool, float]]] = {}
    for idx in range(len(g_dev)):
        truth, dev = g_truth[idx], g_dev[idx]
        broad_groups.setdefault((g_ch[idx], glob_cls_name[g_cls[idx]]), []) \
            .append((truth, dev))
        pk_a, pk_b = g_pa[idx], g_pb[idx]
        pat_groups.setdefault((g_ch[idx], glob_pat_name[pk_a]), []) \
            .append((truth, dev))
        if pk_b != pk_a:
            pat_groups.setdefault((g_ch[idx], glob_pat_name[pk_b]), []) \
                .append((truth, dev))

    sim_broad: Dict[str, Dict[str, Any]] = {}
    sim_pat: Dict[str, Dict[str, Any]] = {}
    #: [M66 compact-profile fix] per-entry provenance dicts (~15 MB of llr/mean/
    #: reason fields, re-parsed on every full<->LOO switch) are collapsed to ONE
    #: float per entry; the aggregate story moves into `entry_summary` below.
    tau_values: Dict[str, int] = {}
    tau_reasons: Dict[str, int] = {}

    def _store_tau(container: Dict[str, Dict[str, Any]], ch_: str, key: str,
                   pos: List[float], neg: List[float]) -> None:
        out = _entry_tau(pos, neg)
        tk = repr(float(out["tau"]))
        tau_values[tk] = tau_values.get(tk, 0) + 1
        rk = str(out["reason"])
        tau_reasons[rk] = tau_reasons.get(rk, 0) + 1
        container.setdefault(ch_, {})[key] = float(out["tau"])

    for (ch_, name), vals in sorted(broad_groups.items()):
        pos = [d for t, d in vals if t]
        neg = [d for t, d in vals if not t]
        if pos and neg:
            _store_tau(sim_broad, ch_, name, pos, neg)
    for (ch_, pk), vals in sorted(pat_groups.items()):
        pos = [d for t, d in vals if t]
        neg = [d for t, d in vals if not t]
        if pos and neg:
            _store_tau(sim_pat, ch_, pk, pos, neg)

    # -------- weights: counts over the kept pairs.
    # w_place / w_continuity are declared NEUTRAL BY ABSENCE (M66 audit fix 2b): the
    # fixture counts edge TYPES (edge_by_type), not per-relation geometry keys, and
    # `edge_weight` skips keys the profile never saw -- an unlearned family therefore
    # contributes nothing (neutral) instead of a 0.05 default dragging the geometric
    # mean.  Fitting them is a declared follow-up, never a silent floor.
    keep_keys = {m["key"] for m in keep_pairs}
    truth_keys = {m["key"] for m in keep_pairs if m["is_truth"]}
    neg_keys = keep_keys - truth_keys
    w_node: Dict[str, Dict[str, Any]] = {}
    w_edge: Dict[str, Dict[str, Any]] = {}
    w_motif: Dict[str, Dict[str, Any]] = {}
    weight_regimes: Dict[str, Dict[str, int]] = {"w_node": {}, "w_edge": {},
                                                 "w_motif": {}}

    def _store_weight(family: str, container: Dict[str, Dict[str, Any]],
                      ch_: str, key: str, res: Dict[str, Any]) -> None:
        #: [M66 compact-profile fix] one float per entry; the regime histogram
        #: (positive / neutral / negative counts) keeps the audit story.
        reg = str(res.get("regime", "neutral"))
        weight_regimes[family][reg] = weight_regimes[family].get(reg, 0) + 1
        container.setdefault(ch_, {})[key] = float(res["weight"])

    def _tally(keys, ch_, field, total_field):
        tot = sum(counts[k]["channels"][ch_][total_field] for k in keys)
        acc: Dict[str, int] = {}
        for k in keys:
            for kk, v in counts[k]["channels"][ch_][field].items():
                acc[kk] = acc.get(kk, 0) + v
        return acc, tot

    for ch_ in CG_CHANNELS:
        node_pos, n_pos = _tally(truth_keys, ch_, "node_by_class", "n_kept")
        node_neg, n_neg = _tally(neg_keys, ch_, "node_by_class", "n_kept")
        for c in sorted(set(node_pos) | set(node_neg)):
            _store_weight("w_node", w_node, ch_, c,
                          estimate_weight(node_pos.get(c, 0), node_neg.get(c, 0),
                                          n_pos, n_neg))
        #: [M66 audit fix 2a] PATTERN-level w_node (plan: pattern keys resolve before
        #: broad class keys in node_weight).  Same kept-node denominators as the class
        #: level; keys below the declared support stay unlearned -> neutral 1.0.
        pat_pos, pat_n_pos = _tally(truth_keys, ch_, "node_by_pattern", "n_kept")
        pat_neg, pat_n_neg = _tally(neg_keys, ch_, "node_by_pattern", "n_kept")
        for p in sorted(set(pat_pos) | set(pat_neg)):
            if pat_pos.get(p, 0) + pat_neg.get(p, 0) < MIN_NODE_PATTERN_SUPPORT:
                continue
            _store_weight("w_node", w_node, ch_, p,
                          estimate_weight(pat_pos.get(p, 0), pat_neg.get(p, 0),
                                          pat_n_pos, pat_n_neg))
        e_pos, e_pt = _tally(truth_keys, ch_, "edge_by_type", "edge_total")
        e_neg, e_nt = _tally(neg_keys, ch_, "edge_by_type", "edge_total")
        for et in sorted(set(e_pos) | set(e_neg)):
            _store_weight("w_edge", w_edge, ch_, et,
                          estimate_weight(e_pos.get(et, 0), e_neg.get(et, 0),
                                          e_pt, e_nt))
        m_pos, m_pt = _tally(truth_keys, ch_, "motif_by_key", "motif_total")
        m_neg, m_nt = _tally(neg_keys, ch_, "motif_by_key", "motif_total")
        for mk in sorted(set(m_pos) | set(m_neg)):
            _store_weight("w_motif", w_motif, ch_, mk,
                          estimate_weight(m_pos.get(mk, 0), m_neg.get(mk, 0),
                                          m_pt, m_nt))

    fit_ids_local = sorted({m["query"] for m in keep_pairs}
                           | {m["cand"] for m in keep_pairs})
    manifest = dict(manifest_base)
    manifest["query_objects"] = sorted({m["query"] for m in keep_pairs})
    manifest["cand_objects"] = sorted({m["cand"] for m in keep_pairs})
    profile = {
        "schema": "m66-feature-evidence-v1",
        "learned_on": "fit32",
        "fit_object_ids": fit_ids_local,
        "fit_manifest": manifest,
        "similarity": {"broad": sim_broad, "patterns": sim_pat},
        "weights": {"w_node": w_node, "w_edge": w_edge, "w_motif": w_motif},
        "provenance": {
            "fixture_plan_digest": plan_digest(rows),
            "n_pairs": len(keep_pairs),
            "n_pairs_truth": sum(1 for m in keep_pairs if m["is_truth"]),
            "excluded_object": exclude,
            "tau_cap_per_class": TAU_CAP_PER_CLASS,
            "tau_sampling": "aligned kept cells (same class, grid>0) + per-row best "
                            "same-class grid>0 for unmatched rows; grid==0 cells "
                            "never sampled (M66 audit fix 1)",
            "base_tau": 1.0,
            "w_clamps": [0.05, 3.0],
            "tau_band": [0.5, 3.0],
            "weight_gate": "three-way Wilson (M66 audit fix 2): LCB beats chance -> "
                           "exp(LLR) in clamps; UCB below chance -> exp(LLR) < 1 "
                           "(floored); otherwise neutral 1.0",
            "min_node_pattern_support": MIN_NODE_PATTERN_SUPPORT,
            "w_place_w_continuity": "neutral by absence, not fitted (M66 audit fix 2b)",
            "alignment_arm": "stage5-settled, all MATCH_S6_* OFF at count time",
            #: [M66 compact-profile fix] one float per entry; the per-entry llr/mean/
            #: reason dicts are summarised here instead of stored ~47k times.
            "entry_format": "compact scalar (tau / weight floats)",
            "entry_summary": {
                "tau_values": dict(sorted(tau_values.items(),
                                          key=lambda kv: float(kv[0]))),
                "tau_reasons": dict(sorted(tau_reasons.items())),
                "weight_regimes": {f: dict(sorted(r.items()))
                                   for f, r in sorted(weight_regimes.items())},
                "n_broad": sum(len(v) for v in sim_broad.values()),
                "n_patterns": sum(len(v) for v in sim_pat.values()),
                "n_weights": {f: sum(len(v) for v in w.values())
                              for f, w in (("w_node", w_node), ("w_edge", w_edge),
                                           ("w_motif", w_motif))},
                "tau_gates": {"min_sep": TAU_MIN_SEP,
                              "chance_margin": TAU_CHANCE_MARGIN,
                              "pos_keep": TAU_POS_KEEP,
                              "impostor_ceiling": TAU_IMPOSTOR_CEILING,
                              "widen_min_gain": TAU_WIDEN_MIN_GAIN},
            },
        },
    }
    _validate(profile)
    return profile


def build_profiles(rows: List[Dict[str, Any]],
                   manifest_base: Dict[str, Any]) -> Dict[str, Any]:
    full = aggregate(rows, manifest_base, exclude=None)
    loo: Dict[str, Any] = {}
    for h in dev_overlap_audit():
        man = dict(manifest_base)
        man["loo"] = True
        man["dev_impostor_overlap"] = sorted(set(dev_overlap_audit()) - {h})
        prof = aggregate(rows, man, exclude=h)
        _validate(prof)
        loo[h] = prof
    return {"full": full, "loo": loo}


# ----------------------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------------------
def cmd_audit(_args: argparse.Namespace) -> int:
    fit = _fit_pool()
    print("FIT32 (%d): %s" % (len(fit), ", ".join(fit)))
    print("DEV-impostor overlap / LOO (%d): %s"
          % (len(dev_overlap_audit()), ", ".join(dev_overlap_audit())))
    audit = confirm_impostor_audit()
    print("confirm-impostor audit: %d/32 FIT objects appear as CONFIRM shortlist "
          "impostors (ids only, no scores read)"
          % audit["n_fit32_in_confirm_impostors"])
    print("  %s" % ", ".join(audit["fit32_in_confirm_impostors"]))
    print("  untouched by confirm: %s"
          % ", ".join(audit["fit32_untouched_by_confirm"]))
    return 0


_LAST_CHECKPOINT_DONE: int | None = None


def _checkpoint(done: int, total: int, t_start: float, digest: str) -> None:
    """[M66 audit fix 3] push a small JSON progress checkpoint every batch.

    Row fragments (npz + counts JSON) stay in gitignored work/cache; ONLY this
    status file reaches origin, so a multi-hour run leaves a pushed trail without
    bloating git with binaries.  Best-effort: any git failure is reported and the
    fit continues.
    """
    import subprocess
    #: done = ACTUAL fragment count on disk (correct under --limit and resume alike;
    #: the naive len(rows)-len(todo)+i formula counted untouched rows as done)
    done = len(list(ROWS_DIR.glob("*.npz")))
    global _LAST_CHECKPOINT_DONE
    if done == _LAST_CHECKPOINT_DONE:
        return                       # cached replay / no new fragments: never spam
    _LAST_CHECKPOINT_DONE = done
    payload = {
        "schema": "m66-s6-fit-progress-v1",
        "plan_digest": digest,
        "rows_done": int(done),
        "rows_total": int(total),
        "elapsed_s": round(time.time() - t_start, 1),
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "fragments (npz + counts JSON) live in gitignored work/cache; this "
                "checkpoint is the pushed status only (M66 audit fix 3)",
    }
    tmp = PROGRESS_OUT.with_suffix(PROGRESS_OUT.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n",
                   encoding="utf-8")
    os.replace(tmp, PROGRESS_OUT)
    try:
        rel = str(PROGRESS_OUT.relative_to(ROOT))
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                                cwd=ROOT, capture_output=True, text=True,
                                timeout=30).stdout.strip()
        subprocess.run(["git", "add", rel], cwd=ROOT, check=True, timeout=30)
        #: path-scoped commit: ONLY the checkpoint enters the commit, even if other
        #: paths happen to be staged in the index when the fit fires
        subprocess.run(["git", "commit", "-m",
                        "M66 fit progress: %d/%d rows (checkpoint)" % (done, total),
                        "--", rel],
                       cwd=ROOT, check=True, timeout=30)
        if branch and branch != "HEAD":
            subprocess.run(["git", "push", "origin", branch],
                           cwd=ROOT, check=True, timeout=60)
        print("  checkpoint pushed: %s (%d/%d)" % (rel, done, total), flush=True)
    except Exception as exc:                                # never abort the fit
        print("  checkpoint git push failed (fit continues): %s" % exc, flush=True)


def cmd_fit(args: argparse.Namespace) -> int:
    rows = fit_plan()
    guard = assert_fit_only(rows)
    print("fit plan: %d rows over %d FIT objects (digest %s)"
          % (guard["n_rows"], len(guard["fit_objects"]), plan_digest(rows)[:16]))
    ROWS_DIR.mkdir(parents=True, exist_ok=True)
    todo = rows[:int(args.limit)] if args.limit else rows
    results: List[Dict[str, Any]] = []
    t_start = time.time()
    digest = plan_digest(rows)
    if args.workers > 1:
        import concurrent.futures as cf
        import multiprocessing as mp
        with cf.ProcessPoolExecutor(max_workers=int(args.workers),
                                    mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(_task, r) for r in todo]
            for i, fut in enumerate(cf.as_completed(futs), 1):
                res = fut.result()
                results.append(res)
                if res.get("error"):
                    print("  ERROR %s: %s" % (res["key"], res["error"]))
                if i % 8 == 0 or i == len(todo):
                    print("  %d/%d rows (%.0fs elapsed)"
                          % (i, len(todo), time.time() - t_start))
                if i % 16 == 0 or i == len(todo):
                    _checkpoint((len(rows) - len(todo)) + i, len(rows),
                                t_start, digest)
    else:
        for i, r in enumerate(todo, 1):
            res = _task(r)
            results.append(res)
            if res.get("error"):
                print("  ERROR %s: %s" % (res["key"], res["error"]))
            if i % 4 == 0 or i == len(todo):
                print("  %d/%d rows (%.0fs elapsed)"
                      % (i, len(todo), time.time() - t_start))
            if i % 16 == 0 or i == len(todo):
                _checkpoint((len(rows) - len(todo)) + i, len(rows),
                            t_start, digest)
    errors = [r for r in results if r.get("error")]
    if errors:
        print("REFUSED: %d rows failed; re-run `fit` (resume skips completed pairs)"
              % len(errors))
        return 1
    if args.limit:
        print("--limit set: fragments partial, profile build skipped")
        return 0

    print("aggregating %d fragments ..." % len(rows))
    manifest_base = {
        "res16_used_for_fit": False,
        "conf16_used_for_fit": False,
        "dev_impostor_overlap": [],
        "loo": False,
        "touched_split": "fit",
        "fixture": "FIT query view 066-063 x stored labels 090-045/090-090/045-000, "
                   "FIT-only shortlist impostors (3 per query)",
        "confirm_audit": confirm_impostor_audit(),
        "dev_impostor_overlap_declared": dev_overlap_audit(),
    }
    out = build_profiles(rows, manifest_base)
    FE_OUT.write_text(json.dumps(out["full"], indent=1, sort_keys=True))
    print("wrote %s (broad taus %d, pattern taus %d, w_node keys %d, w_edge %d, "
          "w_motif %d)"
          % (FE_OUT.relative_to(ROOT),
             sum(len(v) for v in out["full"]["similarity"]["broad"].values()),
             sum(len(v) for v in out["full"]["similarity"]["patterns"].values()),
             sum(len(v) for v in out["full"]["weights"]["w_node"].values()),
             sum(len(v) for v in out["full"]["weights"]["w_edge"].values()),
             sum(len(v) for v in out["full"]["weights"]["w_motif"].values())))
    LOO_DIR.mkdir(parents=True, exist_ok=True)
    for h, prof in sorted(out["loo"].items()):
        p = LOO_DIR / (h.replace("/", "_") + ".json")
        p.write_text(json.dumps(prof, indent=1, sort_keys=True))
    print("wrote %d LOO profiles under %s"
          % (len(out["loo"]), LOO_DIR.relative_to(ROOT)))

    manifest = {
        "schema": "m66-s6-fit-manifest-v1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "profile": str(FE_OUT.relative_to(ROOT)),
        "loo_profiles": {h: str((LOO_DIR / (h.replace("/", "_") + ".json"))
                                .relative_to(ROOT)) for h in sorted(out["loo"])},
        "fit_plan_digest": plan_digest(rows),
        "fit_objects": sorted(_fit_pool()),
        "query_objects": sorted({r["query"] for r in rows}),
        "cand_objects": sorted({r["cand"] for r in rows}),
        "res16_used_for_fit": False,
        "conf16_used_for_fit": False,
        "dev16_used_for_fit": False,
        "touched_split": "fit",
        "dev_impostor_overlap": dev_overlap_audit(),
        "loo_required_for": dev_overlap_audit(),
        "confirm_audit": confirm_impostor_audit(),
        "guard": guard,
        "n_fixture_pairs": len(rows),
        #: [M66 compact-profile fix] the aggregate provenance story lives in the
        #: profile (`provenance.entry_summary`) and is mirrored here for readers
        #: that only open the manifest.
        "entry_format": out["full"]["provenance"].get("entry_format"),
        "entry_summary": out["full"]["provenance"].get("entry_summary"),
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print("wrote %s" % MANIFEST_OUT.relative_to(ROOT))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_fit = sub.add_parser("fit", help="build fixtures, learn profile + LOO profiles")
    p_fit.add_argument("--workers", type=int, default=1)
    p_fit.add_argument("--limit", type=int, default=0,
                       help="only the first N rows (smoke timing)")
    p_fit.set_defaults(fn=cmd_fit)
    p_aud = sub.add_parser("audit", help="print the leakage audit only")
    p_aud.set_defaults(fn=cmd_audit)
    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
