"""M63-B / STAGE D -- D3: each Stage 2 arm ONE AT A TIME, paired.

For each arm (D14, D18, D21, D23), turns the arm's flag(s) ON and runs the DEV pairs
through the frontend + scorer, capturing:
  - node counts per lens class (graph structure, before/after the arm)
  - graph hash
  - the paired scoring delta vs the baseline (arm OFF) rows

One pass per pair: build the graph with the arm ON (record node counts + hash), then score
via joint_mcs (replicating the harness's score_pair), so node counts and score come from the
SAME graph. Resumable, atomic writes, chunked (--start/--end).

Arms and their flags (from parameters/_text.py + M63_RULE.md):
  D14:  ORIENTATION_ELONG_ABSENT_EMIT
  D18:  CHROMATIC_OPPONENT_LINEARIZED + CHROMATIC_COMBINED_SIMPLE_RETAINED
  D21:  GRAPH_STAGE6_RELATIONS + DENSE_FIELD_CHROMA_EMIT  (recurrent grouping inert at n_steps=1)
  D23:  CHROMATIC_WINNER_SYMMETRIC
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Topology"))
import guard
guard.activate()
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P  # noqa: E402
import m58_labels as LB  # noqa: E402
import eth80_frontend as EF  # noqa: E402
from matching import placement_frontend as FE  # noqa: E402
from matching import placement_join as PJ  # noqa: E402
from matching import joint_mcs as J  # noqa: E402

CORPUS = ROOT / "data" / "ETH-80-master"
BASELINE = ROOT / "Topology" / "m63_staged_dev.json"
DEV_SUBSET = ["apple/1", "apple/2", "car/1", "car/2", "cow/1", "cow/2", "cup/1", "cup/2",
              "dog/1", "dog/2", "horse/1", "horse/2", "pear/1", "pear/2", "tomato/1", "tomato/2"]
BINS = [("N", "090-045"), ("M", "090-090"), ("F", "045-000")]
QUERY_VIEW = "066-063"
N_CAND = 8

ARMS = {
    "D14": {"ORIENTATION_ELONG_ABSENT_EMIT": True},
    "D18": {"CHROMATIC_OPPONENT_LINEARIZED": True, "CHROMATIC_COMBINED_SIMPLE_RETAINED": True},
    "D21": {"GRAPH_STAGE6_RELATIONS": True, "DENSE_FIELD_CHROMA_EMIT": True},
    "D23": {"CHROMATIC_WINNER_SYMMETRIC": True},
}


def _free_mem_mb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def _atomic_write(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _node_counts(g) -> dict:
    counts = {}
    for nid, (lens_type, _sig) in g.sigs.items():
        cls = lens_type or "unknown"
        counts[cls] = counts.get(cls, 0) + 1
    return dict(sorted(counts.items()))


def _graph_hash(g) -> str:
    h = hashlib.sha256()
    sigs = sorted(str(nid) + ":" + str(lt) for nid, (lt, _s) in g.sigs.items())
    for s in sigs:
        h.update(s.encode())
    sub = getattr(g, "subgraph", None)
    edges = []
    if sub is not None:
        for e in getattr(sub, "edges", []) or []:
            edges.append((str(getattr(e, "parent", "")), str(getattr(e, "child", "")),
                          str(getattr(e, "edge_type", "")),
                          "%.6f" % float(getattr(e, "weight", 0.0))))
    for e in sorted(edges):
        h.update("|".join(e).encode())
    return h.hexdigest()


def _apply_arm(flags: dict) -> dict:
    saved = {}
    for n, v in flags.items():
        saved[n] = getattr(P, n, None)
        setattr(P, n, v)
    return saved


def _restore_arm(saved: dict) -> None:
    for n, v in saved.items():
        try:
            setattr(P, n, v)
        except Exception:
            pass


def _apply_harness_flags() -> dict:
    """Apply the SAME flags M62Harness._apply_flags sets (matcher=on, charge=off), so the
    D3 scores are commensurable with the baseline rows. Returns the saved state."""
    saved = {n: getattr(P, n, None) for n in
             ("MATCH_CORRESPONDENCE", "MATCH_CORRESPONDENCE_CHARGE",
              "PLACEMENT_SCORE_EVIDENCE", "PLACEMENT_SCORE_WEIGHT", "MATERIAL_CLIQUE_KNN_K")}
    P.MATCH_CORRESPONDENCE = True
    P.MATCH_CORRESPONDENCE_CHARGE = "off"
    P.PLACEMENT_SCORE_EVIDENCE = True
    P.PLACEMENT_SCORE_WEIGHT = 0.0
    P.MATERIAL_CLIQUE_KNN_K = 0
    try:
        from matching.placement_bundle import shipped_weight
        fl = FE.matcher_flags(float(shipped_weight()))
        for k, v in fl.items():
            setattr(P, k, v)
            saved[k] = v
    except Exception:
        pass
    return saved


def _restore_harness_flags(saved: dict) -> None:
    for n, v in saved.items():
        try:
            setattr(P, n, v)
        except Exception:
            pass


def _score_pair_arm(qpath: str, cpath: str, score: bool = True, query_only: bool = False) -> dict:
    """Replicate M62Harness.score_pair but capture node counts per class + hash.

    With score=False, skips the joint_mcs scoring (graph build only).
    With query_only=True, builds ONLY the query graph (the candidate is irrelevant for
    node counts -- the query graph depends on the query image alone). Fast mode for the
    node-counts-per-class measurement over the 16 distinct DEV query graphs.

    When score=True, applies the harness flags (MATCH_CORRESPONDENCE etc.) so the score
    is commensurable with the baseline rows (matcher=on, charge=off)."""
    FE.apply_recipe()
    FE.clear_cells()
    qimg, qg, _ = FE.cell(qpath, "m63d3")
    rec = {
        "n_nodes": len(qg.sigs),
        "node_counts": _node_counts(qg),
        "graph_hash": _graph_hash(qg),
    }
    if query_only:
        return rec
    if score:
        hf = _apply_harness_flags()
        try:
            cimg, cg, _ = FE.cell(cpath, "m63d3")
            a, b = PJ.places_only(qg.subgraph), PJ.places_only(cg.subgraph)
            wiring = None
            if PJ.join_on():
                qj = getattr(PJ.places_only(qg.subgraph), "pre_join", None) or qg.subgraph
            cj = getattr(PJ.places_only(cg.subgraph), "pre_join", None) or cg.subgraph
            wiring = (qj, cj)
            res = J.joint_mcs(a, b, qg.sigs, cg.sigs,
                              placement_images=(qimg, cimg), dense_wiring=wiring)
            rec["score"] = float(res.score_shipped)
        finally:
            _restore_harness_flags(hf)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS) + ["BASELINE"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=384)
    ap.add_argument("--nodecounts-only", action="store_true",
                    help="graph build only (no joint_mcs scoring) -- fast mode for node counts")
    ap.add_argument("--query-graph-only", action="store_true",
                    help="build ONLY the query graph (candidate-independent): measures node "
                         "counts on the 16 distinct DEV query graphs, not 384 pairs")
    args = ap.parse_args()
    arm = args.arm
    if arm == "BASELINE":
        flags = {}
    else:
        flags = ARMS[arm]

    # build the work list.
    # --query-graph-only: the 16 distinct DEV query graphs (one per object). The query
    #   graph depends on the query image alone (view 066-063, same for all 3 bins x 8
    #   candidates of an object), so node counts are candidate-independent: 16 graphs,
    #   not 384 pairs. This is the [M63-B D3 reduction] -- stated, not silent.
    if args.query_graph_only:
        pairs = []
        for q in DEV_SUBSET:
            cands = LB.shortlist(q, N_CAND)
            c = cands[0] if cands else "%s/1" % q
            pairs.append({"query": q, "cand": c, "bin": "N",
                          "query_view": QUERY_VIEW, "stored_label": "090-045",
                          "is_truth": LB.object_of(q) == LB.object_of(c)})
    else:
        pairs = []
        for q in DEV_SUBSET:
            for name, label in BINS:
                cands = LB.shortlist(q, N_CAND)
                for c in cands:
                    pairs.append({"query": q, "cand": c, "bin": name,
                                  "query_view": QUERY_VIEW, "stored_label": label,
                                  "is_truth": LB.object_of(q) == LB.object_of(c)})
    chunk = pairs[args.start:args.end]
    out_path = ROOT / "Topology" / ("m63_staged_d3_%s.json" % arm)
    print("M63-B Stage D D3: arm %s, %s = %d entries" %
          (arm, "query-graph-only (16 graphs)" if args.query_graph_only else "chunk [%d:%d]" % (args.start, args.end), len(chunk)), flush=True)
    print("  flags ON: %s" % sorted(flags), flush=True)
    print("  free memory before: %.0f MB" % _free_mem_mb(), flush=True)

    # load baseline rows (arm OFF) for pairing
    base_rows = {}
    if BASELINE.exists():
        for r in json.load(open(BASELINE)).get("rows", []):
            base_rows[(r["query"], r["cand"], r["bin"])] = r

    rows = []
    done_keys = set()
    if out_path.exists():
        try:
            for r in json.load(open(out_path)).get("rows", []):
                if "error" not in (r.get("rec") or {}):
                    rk = r["query"] if args.query_graph_only else (r["query"], r["cand"], r["bin"])
                    done_keys.add(rk)
                    rows.append(r)
            if done_keys:
                print("  RESUME: %d entries already done, skipping" % len(done_keys), flush=True)
        except Exception as e:
            print("  (could not read previous: %s)" % e, flush=True)

    t0 = time.time()
    n_done = 0
    for i, p in enumerate(chunk, 1):
        key = p["query"] if args.query_graph_only else (p["query"], p["cand"], p["bin"])
        if key in done_keys:
            continue
        qp = LB.image_path(CORPUS, p["query"], view=p["query_view"])
        cp = LB.image_path(CORPUS, p["cand"], view=p["stored_label"])
        saved = _apply_arm(flags)
        try:
            rec = _score_pair_arm(qp, cp, score=not args.nodecounts_only,
                                  query_only=args.query_graph_only)
        except Exception as e:
            rec = {"error": "%s: %s" % (type(e).__name__, e)}
        finally:
            _restore_arm(saved)
        row = {k: p[k] for k in ("query", "cand", "bin", "query_view", "stored_label", "is_truth")}
        row["rec"] = rec
        brow = base_rows.get(key)
        if brow and not args.nodecounts_only:
            b = brow.get("baseline") or {}
            row["baseline_score"] = b.get("score_off", b.get("score"))
        rows.append(row)
        n_done += 1
        if n_done % 32 == 0 or n_done == len(chunk):
            print("  [%d/%d] %-9s %-3s  %.0f s  n_nodes=%s%s" % (
                n_done, len(chunk), p["query"], p["bin"], time.time() - t0,
                rec.get("n_nodes"),
                ("  score=%.4f" % rec["score"]) if "score" in rec else ""), flush=True)
            _atomic_write(out_path, {"arm": arm, "flags": flags, "rows": rows,
                                     "nodecounts_only": args.nodecounts_only,
                                     "sec": round(time.time() - t0, 1)})

    elapsed = time.time() - t0
    _atomic_write(out_path, {"arm": arm, "flags": flags, "rows": rows,
                             "sec": round(elapsed, 1)})
    print("  arm %s chunk complete: %d pairs in %.0f s (%.1f s/pair)" % (arm, n_done, elapsed, elapsed / max(n_done, 1)), flush=True)
    print("  free memory after: %.0f MB" % _free_mem_mb(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
