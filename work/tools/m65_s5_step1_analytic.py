"""M65 / STAGE 5 Step 1 -- the LABEL-FREE analytic evaluation on the saved Stage 4 rows.

ZERO aligner replay, ZERO null change: every number here is computed from the per-channel
records the Stage 4 DEV gate (`Topology/m64_stage4_dev41.json`, 192 rows) and the Stage 4
multi-view tool (`Topology/m64_stage4_multiview_dev42.json`, 64 pairs x 4 views) already
wrote down.  The re-fusion goes through the SHIPPING functions (`channel_graphs.fused_pair_score`
and `channel_fusion.cohort_score`), so what is measured here is exactly what the flags will do.

WHAT IS EVALUATED
  * baseline reconstruction proof: rebuilding every stored fused score from its stored channel
    rows with the Stage 4 defaults must be bit-identical to the stored score (max abs diff);
  * Step 1.1 -- per-pair channel reliability `MATCH_S5_CHANNEL_RELIABILITY` (alpha, floor):
    `rel_c = max(floor, positive_evidence(score_c, null_c) ** alpha)` for present channels;
    every present channel used to vote at 1.0 regardless of how degenerate its alignment was;
  * Step 1.2 -- cohort gate thresholds (`MATCH_COHORT_SIGNAL_GATE`, `MATCH_COHORT_SHRINK_FLOOR`)
    tuned on the DEV utility distribution ONLY, re-scored through `channel_fusion.cohort_score`;
  * the two combined, on DEV single-view AND on the 4 stored views + best-of-4 (post-fusion max).

Usage:
  python work/tools/m65_s5_step1_analytic.py                # full report -> Topology/m65_s5_step1_analytic.json
  python work/tools/m65_s5_step1_analytic.py --out /tmp/x.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "work" / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEV_PATH = ROOT / "Topology" / "m64_stage4_dev41.json"
MV_PATH = ROOT / "Topology" / "m64_stage4_multiview_dev42.json"
OUT = ROOT / "Topology" / "m65_s5_step1_analytic.json"
BINS = ("N", "M", "F")
STORED_VIEWS = ("000-000", "045-000", "066-117", "066-243")
CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
N_IMPOSTORS = 3


# ---------------------------------------------------------------------------------------------
# metrics (identical to the Stage 4 gate / multi-view tool)
# ---------------------------------------------------------------------------------------------
def _wauc(pairs: Sequence[Mapping[str, Any]], get) -> Optional[float]:
    lab = [1 if r["is_truth"] else 0 for r in pairs]
    if sum(lab) == 0 or sum(lab) == len(lab):
        return None
    vals = [float(get(r)) for r in pairs]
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
    return (rsum - n1 * (n1 + 1) / 2) / (n1 * n0)


def _top1(pairs: Sequence[Mapping[str, Any]], get) -> int:
    vals = [float(get(r)) for r in pairs]
    mx = max(vals)
    return 1 if any(r["is_truth"] and v == mx for r, v in zip(pairs, vals)) else 0


def _gap(pairs: Sequence[Mapping[str, Any]], get) -> float:
    t = [float(get(r)) for r in pairs if r["is_truth"]]
    i = [float(get(r)) for r in pairs if not r["is_truth"]]
    return max(t) - max(i)


def _group_summary(rows: Sequence[Mapping[str, Any]], get,
                   key: str = "query") -> Dict[str, Any]:
    by_q: Dict[str, List[Mapping[str, Any]]] = {}
    for r in rows:
        by_q.setdefault(r[key], []).append(r)
    aucs, t1s, gaps = [], [], []
    for g in by_q.values():
        if len(g) != 1 + N_IMPOSTORS:
            continue
        a = _wauc(g, get)
        if a is not None:
            aucs.append(a)
        t1s.append(_top1(g, get))
        gaps.append(_gap(g, get))
    return {"auc": (sum(aucs) / len(aucs)) if aucs else None,
            "top1": (sum(t1s) / len(t1s)) if t1s else None,
            "gap_mean": (sum(gaps) / len(gaps)) if gaps else None,
            "n_queries": len(aucs)}


def _dev_summary(rows: Sequence[Mapping[str, Any]], get) -> Dict[str, Any]:
    by_b: Dict[str, List[Mapping[str, Any]]] = {}
    for r in rows:
        by_b.setdefault(r["bin"], []).append(r)
    out: Dict[str, Any] = {}
    for b in BINS:
        out[b] = _group_summary(by_b.get(b, []), get, key="query")
    aucs = [out[b]["auc"] for b in BINS if out[b]["auc"] is not None]
    t1s = [out[b]["top1"] for b in BINS if out[b]["top1"] is not None]
    out["overall"] = {"auc": (sum(aucs) / len(aucs)) if aucs else None,
                      "top1": (sum(t1s) / len(t1s)) if t1s else None,
                      "n_bins": len(aucs)}
    return out


# ---------------------------------------------------------------------------------------------
# reconstruction of `fused_pair_score` inputs from stored slim rows
# ---------------------------------------------------------------------------------------------
def _chan_inputs(seg: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """The minimal channel record `fused_pair_score` reads: n_a/n_b/score/preclip.

    The slim stored record carries `present: None` (the slim key list copies it from the
    alignment record, which sets it only on the empty path); `fused_pair_score` defaults
    `present` to `n_a > 0 and n_b > 0`, which is the Stage 3/4 presence rule.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for ch in CHANNELS:
        c = (seg.get("channels") or {}).get(ch) or {}
        out[ch] = {"n_a": int(c.get("n_a", 0) or 0), "n_b": int(c.get("n_b", 0) or 0),
                   "score": c.get("score"), "preclip": c.get("preclip")}
    return out


def _refuse(seg: Mapping[str, Any], *, rel_on: bool, alpha: float, floor: float
            ) -> Dict[str, Any]:
    """Re-fuse one stored seg record through the SHIPPING `fused_pair_score`."""
    import parameters as P
    from matching import channel_graphs as CG

    f = seg.get("fused") or {}
    old = (P.MATCH_S5_CHANNEL_RELIABILITY, P.MATCH_S5_CHANNEL_RELIABILITY_ALPHA,
           P.MATCH_S5_CHANNEL_RELIABILITY_FLOOR)
    try:
        P.MATCH_S5_CHANNEL_RELIABILITY = bool(rel_on)
        P.MATCH_S5_CHANNEL_RELIABILITY_ALPHA = float(alpha)
        P.MATCH_S5_CHANNEL_RELIABILITY_FLOOR = float(floor)
        out = CG.fused_pair_score(
            _chan_inputs(seg), nulls=dict(f.get("nulls") or {}),
            raw_nulls=dict((seg.get("raw_nulls") or f.get("raw_nulls") or {})))
    finally:
        P.MATCH_S5_CHANNEL_RELIABILITY = old[0]
        P.MATCH_S5_CHANNEL_RELIABILITY_ALPHA = old[1]
        P.MATCH_S5_CHANNEL_RELIABILITY_FLOOR = old[2]
    return out


# ---------------------------------------------------------------------------------------------
# Step 1.2 cohort gate: cohort_score over each (query, bin) or query cohort
# ---------------------------------------------------------------------------------------------
def _cohort_rescore(rows: Sequence[Mapping[str, Any]],
                    get_seg, *, signal_gate: float, shrink_floor: float,
                    key_fields: Tuple[str, ...]) -> Dict[Tuple, float]:
    from matching import channel_fusion as CF

    groups: Dict[Tuple, List[Mapping[str, Any]]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in key_fields), []).append(r)
    out: Dict[Tuple, float] = {}
    for gkey, group in groups.items():
        gallery = []
        for r in group:
            f = (get_seg(r).get("fused") or {})
            gallery.append({
                "utilities": dict(f.get("utilities") or {}),
                "reliabilities": dict(f.get("reliabilities") or {}),
                "contradiction_factor": float(f.get("contradiction_factor", 1.0)),
                "binding_factor": float(f.get("binding_factor", 1.0)),
            })
        res = CF.cohort_score(gallery, {c: 1.0 for c in CHANNELS},
                              signal_gate=float(signal_gate),
                              shrink_floor=float(shrink_floor))
        for r, s in zip(group, res["scores"]):
            out[_row_id(r)] = float(s["score"])
    return out


def _row_id(r: Mapping[str, Any],
            key_fields: Tuple[str, ...] = ("query", "cand", "bin")) -> Tuple:
    return tuple(r.get(k) for k in key_fields)


def _cohort_weights_diag(rows: Sequence[Mapping[str, Any]], get_seg
                         ) -> Dict[str, Any]:
    """The DEV utility distribution the gate is tuned on (label-free: no is_truth read)."""
    from matching import channel_fusion as CF

    by_qb: Dict[Tuple[str, str], List[Mapping[str, Any]]] = {}
    for r in rows:
        by_qb.setdefault((r["query"], r["bin"]), []).append(r)
    max_utils: List[float] = []
    entry_utils: List[float] = []
    shut = {g: 0 for g in (0.25, 0.20, 0.15, 0.10, 0.075, 0.05)}
    n_groups = 0
    for _qb, group in sorted(by_qb.items()):
        n_groups += 1
        gallery = [{"utilities": dict((get_seg(r).get("fused") or {}).get("utilities") or {}),
                    "reliabilities": dict((get_seg(r).get("fused") or {}).get("reliabilities") or {})}
                   for r in group]
        #: cohort_weights gates EACH channel on `max(utility over the cohort) >= gate`; a group
        #: is "shut" for a channel when that channel's cohort max is below the gate (the gate
        #: then sets sigma=0 and the channel collapses to the normalized prior weight).
        ch_max = {c: max((float(g["utilities"].get(c, 0.0)) for g in gallery
                          if float(g["reliabilities"].get(c, 0.0)) > 0.0), default=0.0)
                  for c in CHANNELS}
        max_utils.append(max(ch_max.values()) if ch_max else 0.0)
        for g in gallery:
            for c in CHANNELS:
                if float(g["reliabilities"].get(c, 0.0)) > 0.0:
                    entry_utils.append(float(g["utilities"].get(c, 0.0)))
        for gth in shut:
            if max(ch_max.values(), default=0.0) < gth:
                shut[gth] += 1

    def _q(xs: List[float], p: float) -> Optional[float]:
        if not xs:
            return None
        s = sorted(xs)
        k = (len(s) - 1) * p
        lo = int(math.floor(k))
        hi = int(math.ceil(k))
        return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)

    return {"n_groups": n_groups,
            "group_max_utility": {"median": _q(max_utils, 0.5), "p25": _q(max_utils, 0.25),
                                  "p75": _q(max_utils, 0.75), "min": min(max_utils) if max_utils else None,
                                  "max": max(max_utils) if max_utils else None},
            "entry_utility": {"median": _q(entry_utils, 0.5), "p25": _q(entry_utils, 0.25),
                              "p75": _q(entry_utils, 0.75), "n": len(entry_utils)},
            "gate_shut_groups": {("gate_%.3f" % g): shut[g] for g in sorted(shut, reverse=True)}}


# ---------------------------------------------------------------------------------------------
# the evaluation driver
# ---------------------------------------------------------------------------------------------
def evaluate(dev_rows: Sequence[Mapping[str, Any]], mv_rows: Sequence[Mapping[str, Any]],
             *, rel_on: bool, alpha: float, floor: float,
             cohort: bool, signal_gate: float, shrink_floor: float) -> Dict[str, Any]:
    """DEV single-view + MV per-view + MV best-of-4 metrics under one switch setting."""
    # ---- DEV: one re-fuse per row
    dev_refused: List[Dict[str, Any]] = []
    for r in dev_rows:
        seg = r["seg"]
        out = _refuse(seg, rel_on=rel_on, alpha=alpha, floor=floor)
        dev_refused.append({"query": r["query"], "cand": r["cand"], "bin": r["bin"],
                            "is_truth": bool(r["is_truth"]), "score": float(out["score"]),
                            "fused_refused": out})
    if cohort:
        cr = _cohort_rescore(dev_refused, lambda r: {"fused": r["fused_refused"]},
                             signal_gate=signal_gate, shrink_floor=shrink_floor,
                             key_fields=("query", "bin"))
        for r in dev_refused:
            r["cohort_score"] = cr[_row_id(r)]
        dev_get = lambda r: r["cohort_score"]
    else:
        dev_get = lambda r: r["score"]
    dev_sum = _dev_summary(dev_refused, dev_get)

    # ---- MV: one re-fuse per (row, view)
    mv_refused: List[Dict[str, Any]] = []
    for r in mv_rows:
        views_out: Dict[str, Dict[str, Any]] = {}
        for v in r.get("views") or []:
            out = _refuse(v["seg"], rel_on=rel_on, alpha=alpha, floor=floor)
            views_out[v["stored_view"]] = {"score": float(out["score"]), "seg": v["seg"]}
        rec = {"query": r["query"], "cand": r["cand"], "is_truth": bool(r["is_truth"]),
               "views": views_out}
        if cohort:
            # per stored view, cohort = the 4 candidates of this query
            cr_by_view: Dict[str, Dict[Tuple, float]] = {}
            for vw in STORED_VIEWS:
                cr_by_view[vw] = _cohort_rescore_mv(mv_rows, vw,
                                                    rel_on=rel_on, alpha=alpha, floor=floor,
                                                    signal_gate=signal_gate,
                                                    shrink_floor=shrink_floor)
            for vw, vseg in views_out.items():
                vseg["cohort_score"] = cr_by_view[vw][_row_id(r, ("query", "cand"))]
        mv_refused.append(rec)
    per_view: Dict[str, Any] = {}
    for vw in STORED_VIEWS:
        if cohort:
            get = lambda r, vw=vw: ((r["views"].get(vw) or {}).get("cohort_score"))
        else:
            get = lambda r, vw=vw: ((r["views"].get(vw) or {}).get("score"))
        per_view[vw] = _group_summary(mv_refused, get, key="query")
    key = "cohort_score" if cohort else "score"
    best4_get = lambda r: max(float((r["views"].get(vw) or {}).get(key))
                              for vw in STORED_VIEWS
                              if (r["views"].get(vw) or {}).get(key) is not None)
    best_of_4 = _group_summary(mv_refused, best4_get, key="query")
    return {"dev": dev_sum, "mv": {"per_view": per_view, "best_of_4": best_of_4}}


def _cohort_rescore_mv(mv_rows: Sequence[Mapping[str, Any]], vw: str, *,
                       rel_on: bool, alpha: float, floor: float,
                       signal_gate: float, shrink_floor: float) -> Dict[Tuple, float]:
    """Cohort re-score of one stored view, from its freshly re-fused `fused` records."""
    from matching import channel_fusion as CF

    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for r in mv_rows:
        groups.setdefault(r["query"], []).append(r)
    out: Dict[Tuple, float] = {}
    for _q, group in groups.items():
        gallery = []
        for r in group:
            v = next((vv for vv in (r.get("views") or []) if vv["stored_view"] == vw), None)
            if v is None:
                continue
            f = _refuse(v["seg"], rel_on=rel_on, alpha=alpha, floor=floor)
            gallery.append({"utilities": dict(f.get("utilities") or {}),
                            "reliabilities": dict(f.get("reliabilities") or {}),
                            "contradiction_factor": float(f.get("contradiction_factor", 1.0)),
                            "binding_factor": float(f.get("binding_factor", 1.0)),
                            "_rid": (r["query"], r["cand"])})
        res = CF.cohort_score(gallery, {c: 1.0 for c in CHANNELS},
                              signal_gate=float(signal_gate),
                              shrink_floor=float(shrink_floor))
        for g, s in zip(gallery, res["scores"]):
            out[g["_rid"]] = float(s["score"])
    return out


def _standalone_dev(dev_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for ch in CHANNELS:
        out[ch] = _dev_summary(dev_rows,
                               lambda r, ch=ch: ((r["seg"]["channels"].get(ch) or {}).get("score")))
    return out


def _reconstruction_diff(dev_rows, mv_rows) -> Dict[str, Any]:
    """Max abs diff between the stored fused score and the analytic rebuild with switches OFF."""
    diffs_dev = []
    for r in dev_rows:
        got = float(_refuse(r["seg"], rel_on=False, alpha=0.5, floor=0.05)["score"])
        diffs_dev.append(abs(got - float(r["seg"]["fused"]["score"])))
    diffs_mv = []
    for r in mv_rows:
        for v in r.get("views") or []:
            got = float(_refuse(v["seg"], rel_on=False, alpha=0.5, floor=0.05)["score"])
            diffs_mv.append(abs(got - float(v["seg"]["fused"]["score"])))
    return {"dev_rows": len(diffs_dev), "dev_max_abs_diff": max(diffs_dev) if diffs_dev else None,
            "mv_views": len(diffs_mv), "mv_max_abs_diff": max(diffs_mv) if diffs_mv else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-sweep", action="store_true")
    a = ap.parse_args()

    import parameters as P
    from matching import channel_graphs as CG

    # the Stage 4 settled arm, as a process configuration (for the fusion constants)
    import m64_stage4_seg_arm as SA
    SA.configure()

    dev_rows = json.loads(DEV_PATH.read_text(encoding="utf-8"))["rows"]
    mv_rows = json.loads(MV_PATH.read_text(encoding="utf-8"))["rows"]
    dev_ok = [r for r in dev_rows if "seg" in r and "error" not in r]
    mv_ok = [r for r in mv_rows if "error" not in r and len(r.get("views") or []) == 4]

    report: Dict[str, Any] = {
        "schema": "m65-s5-step1-analytic-v1",
        "sources": {"dev": str(DEV_PATH.relative_to(ROOT)),
                    "multiview": str(MV_PATH.relative_to(ROOT))},
        "n_dev_rows": len(dev_ok), "n_mv_rows": len(mv_ok),
    }

    report["reconstruction"] = _reconstruction_diff(dev_ok, mv_ok)

    # ---- baseline (Stage 4 frozen, switches OFF)
    base = evaluate(dev_ok, mv_ok, rel_on=False, alpha=0.5, floor=0.05,
                    cohort=False, signal_gate=0.25, shrink_floor=0.20)
    base["standalone_dev"] = _standalone_dev(dev_ok)
    report["baseline"] = base

    # ---- Step 1.1: reliability, default chosen constants and the sweep
    chosen = {"alpha": float(P.MATCH_S5_CHANNEL_RELIABILITY_ALPHA),
              "floor": float(P.MATCH_S5_CHANNEL_RELIABILITY_FLOOR)}
    report["step1_reliability"] = {
        "chosen": chosen,
        "dev_mv": evaluate(dev_ok, mv_ok, rel_on=True, alpha=chosen["alpha"],
                           floor=chosen["floor"], cohort=False,
                           signal_gate=0.25, shrink_floor=0.20),
    }
    if not a.no_sweep:
        sweep: Dict[str, Any] = {}
        for alpha in (0.25, 0.5, 1.0, 2.0):
            for floor in (0.05, 0.10, 0.20):
                res = evaluate(dev_ok, mv_ok, rel_on=True, alpha=alpha, floor=floor,
                               cohort=False, signal_gate=0.25, shrink_floor=0.20)
                sweep["alpha_%.2f_floor_%.2f" % (alpha, floor)] = {
                    "dev_auc": res["dev"]["overall"]["auc"],
                    "dev_top1": res["dev"]["overall"]["top1"],
                    "mv_best4_auc": res["mv"]["best_of_4"]["auc"],
                    "mv_best4_top1": res["mv"]["best_of_4"]["top1"],
                    "mv_views_auc": {vw: res["mv"]["per_view"][vw]["auc"]
                                     for vw in STORED_VIEWS},
                }
        report["step1_reliability"]["sweep"] = sweep

    # ---- Step 1.2: cohort gate, on the DEV utility distribution ONLY
    report["cohort_gate"] = {"utility_distribution_dev": _cohort_weights_diag(
        dev_ok, lambda r: r["seg"])}
    if not a.no_sweep:
        from matching import channel_fusion as CF

        cg_sweep: Dict[str, Any] = {}
        old_gate = (P.MATCH_COHORT_SIGNAL_GATE, P.MATCH_COHORT_SHRINK_FLOOR)
        try:
            for gate in (0.25, 0.20, 0.15, 0.10, 0.075, 0.05):
                for floor in (0.20, 0.10, 0.05):
                    P.MATCH_COHORT_SIGNAL_GATE = float(gate)
                    P.MATCH_COHORT_SHRINK_FLOOR = float(floor)
                    res = evaluate(dev_ok, mv_ok, rel_on=False, alpha=0.5, floor=0.05,
                                   cohort=True, signal_gate=gate, shrink_floor=floor)
                    cg_sweep["gate_%.3f_floor_%.2f" % (gate, floor)] = {
                        "dev_auc": res["dev"]["overall"]["auc"],
                        "dev_top1": res["dev"]["overall"]["top1"],
                        "mv_best4_auc": res["mv"]["best_of_4"]["auc"],
                        "mv_best4_top1": res["mv"]["best_of_4"]["top1"],
                    }
        finally:
            P.MATCH_COHORT_SIGNAL_GATE, P.MATCH_COHORT_SHRINK_FLOOR = old_gate
        report["cohort_gate"]["sweep"] = cg_sweep
        report["cohort_gate"]["shipped_thresholds"] = {"signal_gate": 0.25,
                                                       "shrink_floor": 0.20}

    # ---- combined (reliability chosen + cohort gate at the shipped thresholds)
    report["combined"] = evaluate(dev_ok, mv_ok, rel_on=True, alpha=chosen["alpha"],
                                  floor=chosen["floor"], cohort=True,
                                  signal_gate=0.25, shrink_floor=0.20)

    out_path = Path(a.out)
    out_path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "reconstruction": report["reconstruction"],
        "baseline_dev": report["baseline"]["dev"]["overall"],
        "baseline_mv_best4": report["baseline"]["mv"]["best_of_4"],
        "step1_dev": report["step1_reliability"]["dev_mv"]["dev"]["overall"],
        "step1_mv_best4": report["step1_reliability"]["dev_mv"]["mv"]["best_of_4"],
        "combined_dev": report["combined"]["dev"]["overall"],
        "combined_mv_best4": report["combined"]["mv"]["best_of_4"],
        "written": str(out_path),
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
