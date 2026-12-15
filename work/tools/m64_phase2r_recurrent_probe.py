"""M64 Phase 2R recurrent-settling probe (64 paired DEV rows, resumable).

Compares the shipped default one-presentation graph against four recurrent
presentations while holding the Phase 2R frontend and M62 matcher settings
fixed. Uses 16 DEV objects and pairs truth + one deterministic shortlist
impostor in two cyclically balanced N/M/F bins per query (64 pair rows total).
It never reads CONFIRM or fits any calibration on DEV.

Run chunks (each row is atomically checkpointed):
  python work/tools/m64_phase2r_recurrent_probe.py --arm one --batch-size 8
  python work/tools/m64_phase2r_recurrent_probe.py --arm one --batch-size 8 --resume
  python work/tools/m64_phase2r_recurrent_probe.py --arm four --batch-size 8

The two arms are separate output files so each completed chunk can be
committed and pushed before continuing. The graph cache is switch-keyed, so
one-step and four-step graphs cannot collide.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Topology"), str(ROOT / "work" / "tools")]
import guard
guard.activate()
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P
import m58_labels as LB
from matching import placement_frontend as FE
from matching import placement_join as PJ
from matching import joint_mcs as J

DEV_OBJECTS = ["apple/1", "apple/2", "car/1", "car/2", "cow/1", "cow/2",
               "cup/1", "cup/2", "dog/1", "dog/2", "horse/1", "horse/2",
               "pear/1", "pear/2", "tomato/1", "tomato/2"]
SOURCE = ROOT / "Topology" / "m63_staged_dev.json"
OUTS = {"one": ROOT / "Topology" / "m64_phase2r_recurrent_probe_one.json",
        "four": ROOT / "Topology" / "m64_phase2r_recurrent_probe_four.json"}


def _pair_plan() -> List[Dict[str, Any]]:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    by_q_bin: Dict[tuple, List[dict]] = defaultdict(list)
    for r in data["rows"]:
        if r.get("query") in DEV_OBJECTS:
            by_q_bin[(r["query"], r["bin"])].append(r)
    plan = []
    bin_pairs = (("N", "M"), ("M", "F"), ("F", "N"))
    for qi, q in enumerate(DEV_OBJECTS):
        for b in bin_pairs[qi % len(bin_pairs)]:
            candidates = sorted(by_q_bin[(q, b)], key=lambda r: (not r["is_truth"], r["cand"]))
            truths = [r for r in candidates if r["is_truth"]]
            impostors = [r for r in candidates if not r["is_truth"]]
            if not candidates or not impostors:
                raise RuntimeError("expected a candidate and an impostor for %s/%s" % (q, b))
            # Some staged shortlists omit identity truth (45/48 query-bin groups do
            # include it). Add the query object's own stored view so every DEV object
            # has a valid positive in the probe gallery, using that bin's stored label.
            truth = truths[0] if truths else dict(candidates[0], cand=q, is_truth=True)
            for r in (truth, impostors[0]):
                plan.append({k: r[k] for k in ("query", "cand", "bin", "query_view",
                                                "stored_label", "is_truth")})
    if len(plan) != 64:
        raise RuntimeError("expected 64 stratified DEV pairs, got %d" % len(plan))
    return plan


def _configure(arm: str) -> None:
    P.PLACEMENT_NODE_COLOUR = True
    P.PLACEMENT_NODE_COLOUR_LAM_L = 0.0
    P.CHROMATIC_OPPONENT_COLOR_CONSTANCY = True
    P.POLARITY_RICH_FIELD_UNIFIED = True
    P.EDGE_SURFACE_GROUPING_POST_TIER3 = True
    P.RECURRENT_GROUPING_ENABLED = arm == "four"
    P.RECURRENT_GROUPING_STEPS = 4
    P.MATCH_CORRESPONDENCE = True
    P.MATCH_CORRESPONDENCE_CHARGE = "off"
    P.PLACEMENT_SCORE_EVIDENCE = True
    P.PLACEMENT_SCORE_WEIGHT = 0.0
    P.MATERIAL_CLIQUE_KNN_K = 0
    from matching.placement_bundle import shipped_weight
    for key, value in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, key, value)
    FE.apply_recipe()


def _score(row: Dict[str, Any]) -> Dict[str, Any]:
    qp = LB.image_path(str(ROOT / "data" / "ETH-80-master"), row["query"],
                       view=row["query_view"])
    cp = LB.image_path(str(ROOT / "data" / "ETH-80-master"), row["cand"],
                       view=row["stored_label"])
    t0 = time.perf_counter()
    qimg, qg, _ = FE.cell(qp, "m64-rg-probe")
    cimg, cg, _ = FE.cell(cp, "m64-rg-probe")
    graph_seconds = time.perf_counter() - t0
    a, b = PJ.places_only(qg.subgraph), PJ.places_only(cg.subgraph)
    wiring = None
    if PJ.join_on():
        qj = getattr(a, "pre_join", None) or qg.subgraph
        cj = getattr(b, "pre_join", None) or cg.subgraph
        wiring = (qj, cj)
    t0 = time.perf_counter()
    result = J.joint_mcs(a, b, qg.sigs, cg.sigs,
                         placement_images=(qimg, cimg), dense_wiring=wiring)
    align_seconds = time.perf_counter() - t0
    return {"score": float(result.score_shipped),
            "n_mapped": len(result.mapping),
            "graph_or_cache_s": round(graph_seconds, 4),
            "alignment_s": round(align_seconds, 4),
            "total_s": round(graph_seconds + align_seconds, 4)}


def _atomic_write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run(arm: str, batch_size: int, resume: bool) -> int:
    plan = _pair_plan()
    out = OUTS[arm]
    rows: List[dict] = []
    done = set()
    if resume:
        if not out.exists():
            raise FileNotFoundError("--resume requested but no checkpoint exists: %s" % out)
        prev = json.loads(out.read_text(encoding="utf-8"))
        if prev.get("plan_digest") != __import__("hashlib").sha256(
                json.dumps(plan, sort_keys=True).encode()).hexdigest():
            raise ValueError("checkpoint pair plan has changed")
        rows = list(prev.get("rows", []))
        done = {(r["query"], r["cand"], r["bin"])
                for r in rows if "error" not in r and r.get("score") is not None}
    elif out.exists():
        raise FileExistsError("output exists; use --resume or remove it explicitly: %s" % out)

    _configure(arm)
    plan_digest = __import__("hashlib").sha256(
        json.dumps(plan, sort_keys=True).encode()).hexdigest()
    remaining = [r for r in plan if (r["query"], r["cand"], r["bin"]) not in done]
    batch = remaining[:batch_size]
    print("Phase2R recurrent probe arm=%s steps=%d, batch=%d, remaining=%d/64" %
          (arm, 4 if arm == "four" else 1, len(batch), len(remaining)), flush=True)
    t_batch = time.perf_counter()
    for r in batch:
        rec = dict(r)
        try:
            rec.update(_score(r))
        except Exception as exc:
            rec["error"] = "%s: %s" % (type(exc).__name__, exc)
        rows.append(rec)
        payload = {"schema": "m64-phase2r-recurrent-probe-v1", "arm": arm,
                   "n_steps": 4 if arm == "four" else 1,
                   "plan_digest": plan_digest, "total_pairs": len(plan),
                   "completed_pairs": len(rows), "rows": rows,
                   "phase2r": {"PLACEMENT_NODE_COLOUR": True,
                               "PLACEMENT_NODE_COLOUR_LAM_L": 0.0,
                               "CHROMATIC_OPPONENT_COLOR_CONSTANCY": True,
                               "POLARITY_RICH_FIELD_UNIFIED": True,
                               "EDGE_SURFACE_GROUPING_POST_TIER3": True},
                   "checkpoint_seconds": round(time.perf_counter() - t_batch, 2)}
        _atomic_write(out, payload)
        print("  %d/%d %s %s/%s %s score=%s total=%.2fs" %
              (len(rows), len(plan), r["query"], r["cand"], r["bin"], arm,
               rec.get("score", "ERROR"), rec.get("total_s", 0.0)), flush=True)

    print("checkpoint saved: %s (%d rows)" % (out, len(rows)), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=("one", "four"), required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch-size must be positive")
    return run(args.arm, args.batch_size, args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
