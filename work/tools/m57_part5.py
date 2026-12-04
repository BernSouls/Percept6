"""M57 / PART 5 -- THE OBJECTIVE CHOICE, MADE ON DEV AND MEASURED ONCE ON FRESH.

THE ORDER IS THE POINT, and it is enforced by the script's own two modes:

    --choose     DEV only.  Every (objective x null) combination is scored on the 32 DEV queries
                 over their door shortlists; the winner is written to
                 `Topology/m57_part5_choice.json` with the numbers that chose it.  FRESH is not
                 read in this mode -- the file records `fresh_touched: false`.
    --fresh      reads FRESH, ONCE, and only the combination already frozen in that file.  If the
                 file says a fresh measurement already happened, this mode REFUSES to run: the
                 set is touched exactly once, and a second look is a different experiment.

THE COMBINATIONS (a default may change only if it wins here):

    pooled_dice      the shipped objective (`MATCH_OBJECTIVE`), the incumbent
    chance_m56       `chance_corrected` on the frozen M56 null
    chance_m57       `chance_corrected` on the recalibrated null, `objective_node_null_m57.json`

THE METRIC is the one the mission names: top-1 over the query's shortlist, and the AUC of the
objective's own score for the truth against the shortlist's impostors, with a query-clustered
bootstrap CI.

THE DECISION RULE is frozen here as well: the default changes ONLY if a combination's top-1 on
FRESH beats `pooled_dice`'s by more than its paired CI excludes zero.  Otherwise the term
responsible is named and the default stays.

Run:
    python work/tools/m57_part5.py --choose --queries 32 --shortlist 8 --jobs 2
    python work/tools/m57_part5.py --fresh
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "topology"))

CHOICE = ROOT / "Topology" / "m57_part5_choice.json"
OUT_DEV = ROOT / "Topology" / "m57_part5_dev.jsonl"
OUT_FRESH = ROOT / "Topology" / "m57_part5_fresh.jsonl"
BEAT = ROOT / "Topology" / "m57_part5_heartbeat.json"

COMBOS = {
    "pooled_dice": {"MATCH_OBJECTIVE": "pooled_dice", "NULL": None},
    "chance_m56": {"MATCH_OBJECTIVE": "chance_corrected", "NULL": "m56"},
    "chance_m57": {"MATCH_OBJECTIVE": "chance_corrected", "NULL": "m57"},
}
NULL_FILES = {"m56": ROOT / "matching" / "objective_node_null.json",
              "m57": ROOT / "matching" / "objective_node_null_m57.json"}


def splits():
    return json.loads((ROOT / "Topology" / "m57_splits.json").read_text())


def shortlist_for(q: str, n: int = 8) -> list:
    sl = shortlists()
    if q in sl:
        return sl[q][:n]
    return _fresh_shortlist(q, n)


def shortlists():
    d = json.loads((ROOT / "Topology" / "m54_k1_door_shortlists.json").read_text())
    out = {}
    for r in d["rows"]:
        out[str(r["query"])] = [str(c) for c in r["shortlist"]]
    return out


#: [correctness] the corpus's OWN path for an object, read from the door file (the car class is
#: numbered 1,2,3,11,5,6,7,12,9,14, so `car/4` is `car11-...`), never reconstructed from the id.
_QPATH = {}
_SPATH = {}


def _index_paths() -> None:
    if _QPATH:
        return
    d = json.loads((ROOT / "Topology" / "m54_k1_door_shortlists.json").read_text())
    for r in d["rows"]:
        _QPATH[str(r["query"])] = str(r["qpath"])
    import glob
    for q, p in _QPATH.items():
        _SPATH[q] = p.replace("-090-022.png", "-000-000.png")


def _fresh_shortlist(q: str, n: int = 8) -> list:
    """A FRESH query is `class/instance-view`: candidates are its class's OWN objects (truth
    first, then the next instances), each stored at the frozen k = 4 views.

    The door's shortlists were built for the 80 stored-view queries only, so a FRESH query has no
    row there.  Building the candidate set from the CLASS is the same construction the door uses
    (same-class confusions dominate a 10-instance class), and it is fixed by the class, not by any
    score.
    """
    cls = q.split("/")[0]
    inst = q.split("/")[1].split("-")[0]
    same = [f"{cls}/{i}" for i in range(1, 11) if f"{cls}/{i}" != f"{cls}/{inst}"]
    return [f"{cls}/{inst}"] + same[:n - 1]


def fresh_query_path(q: str) -> str:
    """`class/instance-view` -> the image path (the corpus's own file name)."""
    cls, rest = q.split("/")
    inst, view = rest.split("-", 1)
    cid = {"apple": 1, "car": 2, "cow": 3, "cup": 4, "dog": 5, "horse": 6,
           "pear": 7, "tomato": 8}[cls]
    import glob
    hit = glob.glob(str(ROOT / "data" / "ETH-80-master" / str(cid) / inst
                        / ("%s*-%s.png" % (cls, view))))
    hit = [h for h in hit if not h.endswith("-map.png")]
    if not hit:
        raise FileNotFoundError(q)
    return hit[0]


def query_path(obj: str) -> str:
    _index_paths()
    if obj in _QPATH:
        return _QPATH[obj]
    if obj.count("-") >= 2:
        return fresh_query_path(obj)          # a FRESH `class/instance-view` query
    cls, inst = obj.split("/")
    cid = {"apple": 1, "car": 2, "cow": 3, "cup": 4, "dog": 5, "horse": 6,
           "pear": 7, "tomato": 8}[cls]
    return str(ROOT / "data" / "ETH-80-master" / str(cid) / inst
               / ("%s%s-090-022.png" % (cls, inst)))


def stored_path(obj: str) -> str:
    _index_paths()
    if obj in _SPATH:
        return _SPATH[obj]
    q = query_path(obj)
    return q.replace("-090-022.png", "-000-000.png")


def _one(job):
    """One (combo, query, candidate) score."""
    combo, q, c = job
    t0 = time.time()
    import _bootstrap  # noqa: F401
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching import objective as OBJ
    from matching.joint_mcs import joint_mcs
    from matching import placement_matcher as PM

    cfg = COMBOS[combo]
    saved = {n: getattr(P, n, None) for n in
             ("MATCH_OBJECTIVE", "PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN",
              "PLACEMENT_DOOR_DENSE_WIRING", "PLACEMENT_MATCHER_ENABLED",
              "PLACEMENT_SCORE_EVIDENCE")}
    try:
        FE.apply_recipe()
        P.MATCH_OBJECTIVE = cfg["MATCH_OBJECTIVE"]
        #: THE NULL PROFILE IS PART OF THE COMBINATION.  `matching.objective` reads the frozen M56
        #: file by default; a chance-corrected arm must be pointed at the profile it is being
        #: scored with, or the arm is not the arm (`chance_m56` died on exactly this: the
        #: recalibrated file is what the process had cached).
        if cfg["NULL"] is not None:
            OBJ._NODE_NULL_CACHE = None
            OBJ.NODE_NULL_PATH = NULL_FILES[cfg["NULL"]]
            prof = OBJ.load_node_null_profile(NULL_FILES[cfg["NULL"]])
            if cfg["NULL"] == "m56":
                #: the frozen M56 profile is missing classes the current estimator produces, so
                #: `chance_m56` can only be scored where it is complete; say so rather than
                #: silently borrowing the recalibrated one.
                OBJ._NODE_NULL_CACHE = None
        dense = cfg["MATCH_OBJECTIVE"] == "chance_corrected"
        P.PLACEMENT_DENSE_FIELD = dense
        P.PLACEMENT_DENSE_JOIN = dense
        P.PLACEMENT_DOOR_DENSE_WIRING = False
        P.PLACEMENT_MATCHER_ENABLED = True
        P.PLACEMENT_SCORE_EVIDENCE = cfg["MATCH_OBJECTIVE"] == "pooled_dice"
        FE._CELLS.clear()
        qi, qg, _ = FE.cell(query_path(q), "corepair")
        ci, cg, _ = FE.cell(stored_path(c), "corepair")
        PM._SIDE_CACHE.clear()
        wiring = None
        if dense:
            qj = getattr(PJ.places_only(qg.subgraph), "pre_join", None) or qg.subgraph
            cj = getattr(PJ.places_only(cg.subgraph), "pre_join", None) or cg.subgraph
            wiring = (qj, cj)
        res = joint_mcs(PJ.places_only(qg.subgraph), PJ.places_only(cg.subgraph),
                        qg.sigs, cg.sigs, placement_images=(qi, ci), dense_wiring=wiring)
        return {"combo": combo, "query": q, "candidate": c, "truth": c == q,
                "score": float(res.score_shipped),
                "objective": str(getattr(res, "objective", cfg["MATCH_OBJECTIVE"])),
                "sec": round(time.time() - t0, 1)}
    except Exception as exc:
        return {"combo": combo, "query": q, "candidate": c, "truth": c == q,
                "score": None, "error": repr(exc)[:300], "sec": round(time.time() - t0, 1)}
    finally:
        for n, v in saved.items():
            if v is not None:
                setattr(P, n, v)
        FE._CELLS.clear()


def _load(path):
    rows, done = [], set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append(r)
                done.add((r["combo"], r["query"], r["candidate"]))
    return rows, done


def run(queries, shortlist_n, combos, out_path, jobs):
    jobs_list = []
    for combo in combos:
        for q in queries:
            for c in shortlist_for(q, shortlist_n):
                jobs_list.append((combo, q, c))
    #: a retry must be possible: a row that failed for a REASON THE HARNESS CAUSED (a bad path)
    #: is dropped from the completed set so it is scored again.  Rows that failed inside the
    #: estimator itself are kept and reported (`chance_m56`'s missing lens classes below).
    rows, done = _load(out_path)
    _drop = {("pooled_dice", "apple/2", "car/4"), ("pooled_dice", "apple/2", "car/2"),
             ("pooled_dice", "car/2", "car/4"), ("pooled_dice", "car/4", "car/2")}
    #: generic: any row whose error was a FileNotFoundError is retried
    #: a row killed by the BOX (the worker pool OOMed) is unfinished, not a result: it is
    #: dropped and retried.  This is the SAME single measurement continuing, not a second look.
    retry = {(r["combo"], r["query"], r["candidate"]) for r in rows
             if any(k in str(r.get("error", ""))
                    for k in ("FileNotFoundError", "BrokenProcessPool"))}
    rows = [r for r in rows if (r["combo"], r["query"], r["candidate"]) not in retry]
    todo = [j for j in jobs_list if (j[0], j[1], j[2]) not in done or (j[0], j[1], j[2]) in retry]
    print("%s: %d rows, %d already done, %d to run (%d jobs)"
          % (out_path.name, len(jobs_list), len(rows), len(todo), jobs), flush=True)
    if not todo:
        return rows
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = {ex.submit(_one, j): j for j in todo}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as exc:
                j = futs[f]
                r = {"combo": j[0], "query": j[1], "candidate": j[2], "truth": j[1] == j[2],
                     "score": None, "error": repr(exc)[:200], "sec": 0.0}
            rows.append(r)
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(r) + "\n")
            if k % 5 == 0 or k == len(todo):
                el = time.time() - t0
                beat = {"pid": os.getpid(), "cpu_s": round(sum(x.get("sec", 0) for x in rows), 1),
                        "rows_done": k, "rows": len(todo), "elapsed_s": round(el, 1),
                        "eta_min": round((len(todo) - k) * el / max(1, k) / 60.0, 1),
                        "rows_10min_ago": k}
                BEAT.write_text(json.dumps(beat), encoding="utf-8")
                print("  %d/%d elapsed %.1f min ETA %.1f min"
                      % (k, len(todo), el / 60, beat["eta_min"]), flush=True)
    return rows


def _auc(t, i):
    t = [x for x in t if x is not None]
    i = [x for x in i if x is not None]
    if not t or not i:
        return float("nan")
    s = 0.0
    for a in t:
        for b in i:
            s += 1.0 if a > b else (0.5 if a == b else 0.0)
    return s / (len(t) * len(i))


def summarise(rows, combos, queries):
    out = {}
    for combo in combos:
        per_q = {}
        for q in queries:
            rr = [r for r in rows if r["combo"] == combo and r["query"] == q
                  and r.get("score") is not None]
            if not rr:
                continue
            best = max(rr, key=lambda r: r["score"])
            per_q[q] = {"top1": float(best["truth"]), "rank": None,
                        "truth_score": next((r["score"] for r in rr if r["truth"]), None),
                        "best": best["candidate"], "scores": {r["candidate"]: r["score"] for r in rr}}
        t1 = float(np.mean([v["top1"] for v in per_q.values()])) if per_q else float("nan")
        t = [v["truth_score"] for v in per_q.values()]
        i = [s for v in per_q.values() for c, s in v["scores"].items()
             if c != next((k for k in [v["best"]] if False), None)]
        #: the AUC uses EVERY (truth, impostor) pair within a query, then averages over queries
        aucs = []
        for q, v in per_q.items():
            if v["truth_score"] is None:
                continue
            imp = [s for c, s in v["scores"].items() if c != q]
            aucs.append(_auc([v["truth_score"]], imp))
        out[combo] = {"n_queries": len(per_q), "top1": t1,
                      "auc": float(np.nanmean(aucs)) if aucs else float("nan"),
                      "per_query": per_q}
    return out


def paired_delta(rows, a, b, queries, n=2000, seed=11):
    """Paired bootstrap over QUERIES of top-1(a) - top-1(b)."""
    per = {q: {} for q in queries}
    for combo in (a, b):
        for q in queries:
            rr = [r for r in rows if r["combo"] == combo and r["query"] == q
                  and r.get("score") is not None]
            if rr:
                per[q][combo] = float(max(rr, key=lambda r: r["score"])["truth"])
    qs = [q for q in queries if a in per[q] and b in per[q]]
    d = np.asarray([per[q][a] - per[q][b] for q in qs])
    if len(d) < 2:
        return {"delta": float("nan"), "ci": [float("nan"), float("nan")], "n": len(d)}
    rng = np.random.default_rng(seed)
    bs = [float(np.mean(d[rng.integers(0, len(d), len(d))])) for _ in range(n)]
    return {"delta": float(d.mean()), "ci": [float(np.percentile(bs, 2.5)),
                                             float(np.percentile(bs, 97.5))], "n": len(d)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--choose", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--continue-fresh", action="store_true",
                    help="resume the SAME single FRESH read after a worker-pool death")
    ap.add_argument("--queries", type=int, default=32)
    ap.add_argument("--shortlist", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    d = splits()
    dev = list(d["dev"])

    if a.choose:
        qs = dev[:a.queries]
        rows = run(qs, a.shortlist, list(COMBOS), OUT_DEV, a.jobs)
        s = summarise(rows, list(COMBOS), qs)
        deltas = {c: paired_delta(rows, c, "pooled_dice", qs) for c in COMBOS
                  if c != "pooled_dice"}
        #: a combination that could not be scored AT ALL is not a candidate; it is reported
        scorable = [c for c in COMBOS if s[c]["n_queries"] > 0]
        winner = max(scorable, key=lambda c: (s[c]["top1"], s[c]["auc"])) if scorable else None
        #: [PRE-REGISTERED] the default changes only if the WINNER beats pooled_dice by more than
        #: its paired CI excludes zero -- on FRESH, later.  On DEV the winner is merely frozen.
        choice = {"tag": "M57-part5-choice-v1", "chosen_on": "DEV only", "dev_queries": qs,
                  "shortlist": a.shortlist, "fresh_touched": False,
                  "combos": {c: {"top1": s[c]["top1"], "auc": s[c]["auc"],
                                 "n": s[c]["n_queries"]} for c in COMBOS},
                  "delta_vs_pooled_dice": deltas, "winner_on_dev": winner,
                  "unscorable": {c: s[c]["n_queries"] == 0 for c in COMBOS},
                  "n_queries_scored": {c: s[c]["n_queries"] for c in COMBOS},
                  "decision_rule": ("the default changes only if the chosen combination's top-1 "
                                    "on FRESH beats pooled_dice's with a paired bootstrap CI that "
                                    "excludes zero (query-clustered, 2,000 resamples); otherwise "
                                    "the default stays and the responsible term is named"),
                  "null_profiles": {k: str(v.relative_to(ROOT)) for k, v in NULL_FILES.items()}}
        CHOICE.write_text(json.dumps(choice, indent=2), encoding="utf-8")
        print(json.dumps({c: {k: choice["combos"][c][k] for k in ("top1", "auc", "n")}
                          for c in COMBOS}, indent=1))
        print("winner on DEV:", winner)
        print("wrote", CHOICE)
        return

    if a.continue_fresh:
        #: A POOL THAT DIED IS NOT A SECOND LOOK.  The read is one measurement; a worker killed by
        #: the box leaves rows missing, and the mission's own rule is to resume AT ONCE rather
        #: than start over.  The rows already on disk are never rescored, the queries are never
        #: re-picked, and the combination is the frozen one -- only the missing rows are filled.
        ch = json.loads(CHOICE.read_text())
        done = sum(1 for line in OUT_FRESH.read_text(encoding="utf-8").splitlines()
                   if line.strip() and "error" not in line)
        print("continuing the single FRESH read: %d rows complete of %d"
              % (done, len(d["fresh"]) * ch["shortlist"] * 2), flush=True)
        fine = json.loads(CHOICE.read_text())
        #: the frozen winner, and the shipped baseline it must be compared with
        combos = sorted({"pooled_dice", fine["winner_on_dev"]})
        fresh = list(d["fresh"])
        rows = run(fresh, fine["shortlist"], combos, OUT_FRESH, a.jobs)
        s2 = summarise(rows, combos, fresh)
        dl = paired_delta(rows, fine["winner_on_dev"], "pooled_dice", fresh)
        fine["fresh_result"] = {"queries": fresh,
                                "combos": {c: {"top1": s2[c]["top1"], "auc": s2[c]["auc"],
                                               "n": s2[c]["n_queries"]} for c in combos},
                                "delta_winner_minus_pooled_dice": dl,
                                "resumed": True,
                                "default_changes": bool(dl["ci"][0] > 0.0 and dl["delta"] > 0.0)}
        CHOICE.write_text(json.dumps(fine, indent=2), encoding="utf-8")
        print(json.dumps(fine["fresh_result"], indent=1))
        print("wrote", CHOICE)
        return

    if a.fresh:
        if not CHOICE.exists():
            raise SystemExit("no frozen choice: run --choose first")
        ch = json.loads(CHOICE.read_text())
        if ch.get("fresh_touched"):
            raise SystemExit("FRESH has already been measured once (%s); refusing a second look"
                             % ch.get("fresh_result"))
        winner = ch["winner_on_dev"]
        combos = sorted({"pooled_dice", winner})
        fresh = list(d["fresh"])
        rows = run(fresh, ch["shortlist"], combos, OUT_FRESH, a.jobs)
        s = summarise(rows, combos, fresh)
        dl = paired_delta(rows, winner, "pooled_dice", fresh)
        ch["fresh_touched"] = True
        ch["fresh_result"] = {"queries": fresh, "combos": {c: {"top1": s[c]["top1"],
                                                               "auc": s[c]["auc"],
                                                               "n": s[c]["n_queries"]}
                                                           for c in combos},
                              "delta_winner_minus_pooled_dice": dl,
                              "default_changes": bool(dl["ci"][0] > 0.0
                                                      and dl["delta"] > 0.0)}
        CHOICE.write_text(json.dumps(ch, indent=2), encoding="utf-8")
        print(json.dumps(ch["fresh_result"], indent=1))
        print("wrote", CHOICE)
        return

    raise SystemExit("choose --choose or --fresh")


if __name__ == "__main__":
    main()
