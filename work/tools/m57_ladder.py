"""M57 / PART C -- THE LADDER ON DEV: which view gap does the place term stop working at?

Rung by rung, on the 32 DEV queries (frozen in `Topology/m57_splits.json`), the place term's AUC
for "the true object scores above its impostors", split BY THE TRUE VIEW GAP:

    rung 1  identity pair          the query against its own stored view (gap 0): the ceiling
    rung 2  nearest-gap true pair  truth vs SAME-BIN impostors, smallest non-zero gap bin
    rung 3  each larger gap bin    the same comparison in every subsequent bin

Only the bins that exist on the k = 4 stored-view rule are rungs: the stored views are
`000-000, 045-000, 066-117, 066-243`, so a query's gap to its nearest stored view can only fall in
B0 (gap 0) or B2-B5 (22 to 90 deg).  B1 and B6 are reported as EMPTY, not silently dropped.

THE COST DECISION.  A pair is ~34 s warm.  The ladder needs, per query, the truth cell plus up to
eight impostor cells, and the mission's own estimate for the full k=4 read is ~11 core-hours.  This
script therefore reports its PROJECTED HOURS before it starts and why it cannot be done on a cache
that does not exist yet: the dense layer's vectors are a function of the frame rule, and the whole
point of Part C is that the frame rule was never varied before (see `m57_bench._cook`), so no
cached row anywhere in this tree was produced under a second rule.

Run:  python work/tools/m57_ladder.py --queries 8 --impostors 6 --jobs 3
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

OUT = ROOT / "Topology" / "m57_ladder.json"
ROWS = ROOT / "Topology" / "m57_ladder_rows.jsonl"
BEAT = ROOT / "Topology" / "m57_ladder_heartbeat.json"


def splits():
    return json.loads((ROOT / "Topology" / "m57_splits.json").read_text())


def gap_bin(g):
    for name, lo, hi in (("B0", -1.0, 0.0), ("B1", 0.0, 15.0), ("B2", 15.0, 30.0),
                         ("B3", 30.0, 45.0), ("B4", 45.0, 65.0), ("B5", 65.0, 90.0),
                         ("B6", 90.0, 1e9)):
        if lo < g <= hi:
            return name
    return "B6"


def stored_views():
    """The k=4 stored views of the frozen rule, read from the splits file."""
    d = splits()
    return list(d["stored_view_rule_k4"]["k4_views"])


def query_view(obj: str) -> str:
    """The view CLOSE-D queries each DEV object at (090-022 for all of them)."""
    return "090-022"


def gap_of(obj: str) -> float:
    from matching.placement_views import distance
    v = query_view(obj)
    return min(float(distance(v, s)) for s in stored_views())


def path_of(obj: str, view: str) -> str:
    cls, inst = obj.split("/")
    cid = {"apple": 1, "car": 2, "cow": 3, "cup": 4, "dog": 5, "horse": 6, "pear": 7,
           "tomato": 8}[cls]
    return str(ROOT / "data" / "ETH-80-master" / str(cid) / inst
               / ("%s%s-%s.png" % (cls, inst, view)))


def _one(job):
    """One (query, candidate, candidate view) row: the shipped matcher's mapping, then the term."""
    qobj, cobj, cview, tag = job
    import time as _t
    t0 = _t.time()
    try:
        import _bootstrap  # noqa: F401
        import parameters as P
        from matching import placement_frontend as FE
        from matching import placement_join as PJ
        from matching.placement_matcher import build_side_cached
        from matching.joint_mcs import joint_mcs
        names = ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING")
        saved = {n: getattr(P, n, None) for n in names}
        for n in names:
            setattr(P, n, True)
        setattr(P, "PLACEMENT_DOOR_DENSE_WIRING", False)
        FE._CELLS.clear()
        qpath = path_of(qobj, query_view(qobj))
        cpath = path_of(cobj, cview)
        qimg, qg, _ = FE.cell(qpath, "corepair")
        cimg, cg, _ = FE.cell(cpath, "corepair")
        PM = __import__("matching.placement_matcher", fromlist=["_SIDE_CACHE"])
        PM._SIDE_CACHE.clear()
        c = joint_mcs(PJ.places_only(qg.subgraph), PJ.places_only(cg.subgraph),
                      qg.sigs, cg.sigs, placement_images=(qimg, cimg), dense_wiring=None)
        qj = getattr(PJ.places_only(qg.subgraph), "pre_join", None) or qg.subgraph
        cj = getattr(PJ.places_only(cg.subgraph), "pre_join", None) or cg.subgraph
        term, rec = PJ.place_frame_scores(dict(c.mapping), qj, cj)
        return {"tag": tag, "query": qobj, "candidate": cobj, "cview": cview,
                "gap": pair_gap(qobj, cview), "gap_bin": gap_bin(pair_gap(qobj, cview)),
                "is_truth": cobj == qobj, "term": (None if term is None else float(term)),
                "mass": int(rec.get("mass", 0)), "sec": round(_t.time() - t0, 1)}
    except Exception as exc:                      # a dead pair is a row, not a crash
        return {"tag": tag, "query": qobj, "candidate": cobj, "cview": cview,
                "gap": pair_gap(qobj, cview), "gap_bin": gap_bin(pair_gap(qobj, cview)),
                "is_truth": cobj == qobj, "term": None, "mass": 0,
                "error": repr(exc)[:300], "sec": round(_t.time() - t0, 1)}
    finally:
        try:
            import parameters as P
            from matching import placement_frontend as FE
            for n, v in saved.items():
                if v is not None:
                    setattr(P, n, v)
            FE._CELLS.clear()
        except Exception:
            pass


def pair_gap(qobj: str, cview: str) -> float:
    """The gap of the PAIR: between the query's view and the candidate's view.

    [PART C, corrected] The first version of this ladder labelled a pair with the query's distance
    to its nearest stored view, while the truth candidate was stored at the SAME view as the query
    -- so every row claimed a 49 deg gap and every pair was a 0 deg one.  The bin is a property of
    the pair, and it is computed here from the two views' labels only.
    """
    from matching.placement_views import distance
    return float(distance(query_view(qobj), cview))


def build_jobs(queries, impostors, classes):
    """(query, candidate, candidate view, tag): one rung per STORED VIEW, truth + impostors.

    A rung is "the query against an object stored at view X, where the gap between the query's own
    view and X is g".  The truth is the same object at X; the impostors are other objects of the
    same class at X, so a rung differs from another rung ONLY by g.
    """
    import random
    rng = random.Random(20261203)
    jobs = []
    for q in queries:
        cls = q.split("/")[0]
        others = [o for o in classes[cls] if o != q]
        rng.shuffle(others)
        pick = others[:impostors]
        for sv in stored_views():
            g = pair_gap(q, sv)
            tag = "identity" if g <= 1e-9 else "rung_gap_%s" % gap_bin(g)
            jobs.append((q, q, sv, tag))               # the truth at this stored view
            for cobj in pick:
                jobs.append((q, cobj, sv, tag))        # same-bin impostors
    return jobs


def auc(true_vals, imp_vals):
    t = [x for x in true_vals if x is not None]
    i = [x for x in imp_vals if x is not None]
    if not t or not i:
        return float("nan"), float("nan"), float("nan")
    s = 0.0
    for a in t:
        for b in i:
            s += 1.0 if a > b else (0.5 if a == b else 0.0)
    return s / (len(t) * len(i)), float(np.mean(t)), float(np.mean(i))


def boot(a, b, n=2000, seed=7):
    rng = np.random.default_rng(seed)
    a = [x for x in a if x is not None]
    b = [x for x in b if x is not None]
    if len(a) < 2 or len(b) < 2:
        return [float("nan"), float("nan")]
    v = []
    for _ in range(n):
        aa = [a[j] for j in rng.integers(0, len(a), len(a))]
        bb = [b[j] for j in rng.integers(0, len(b), len(b))]
        v.append(auc(aa, bb)[0])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def analyse(rows):
    dev = set(splits()["dev"])
    rows = [r for r in rows if r["query"] in dev]
    bins = ["B0", "B1", "B2", "B3", "B4", "B5", "B6"]
    out = {}
    for b in bins:
        t = [r["term"] for r in rows if r["gap_bin"] == b and r["is_truth"]]
        i = [r["term"] for r in rows if r["gap_bin"] == b and not r["is_truth"]]
        a, mt, mi = auc(t, i)
        out[b] = {"n_true": len(t), "n_imp": len(i), "auc": a,
                  "true_mean": mt, "imp_mean": mi, "ci": boot(t, i),
                  "empty": (not t) or (not i)}
    #: rung 1 is the identity rung: the query stored at its own view (gap 0), truth vs impostor
    ident = [r["term"] for r in rows if r["tag"] == "identity" and r["term"] is not None]
    return {"bins": out,
            "identity_pair": {"n": len(ident), "mean": float(np.mean(ident)) if ident else None},
            "rungs": {b: {"gap_bin": b, "auc": v["auc"], "ci": v["ci"]}
                      for b, v in out.items() if not v["empty"]}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, default=8)
    ap.add_argument("--impostors", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    d = splits()
    dev = d["dev"]
    #: one query per class first, then the rest -- so the ladder is not one class's story
    by_cls = {}
    for q in dev:
        by_cls.setdefault(q.split("/")[0], []).append(q)
    pick = []
    while len(pick) < min(a.queries, len(dev)):
        for c in sorted(by_cls):
            if by_cls[c] and len(pick) < min(a.queries, len(dev)):
                pick.append(by_cls[c].pop(0))
    classes = {}
    for q in dev:
        classes.setdefault(q.split("/")[0], []).append(q)
    jobs = build_jobs(pick, a.impostors, classes)
    per_pair = 34.0
    hours = len(jobs) * per_pair / 3600.0 / max(1, a.jobs)
    print("Part C ladder: %d queries x (%d impostors + 1) = %d pairs, %d jobs"
          % (len(pick), a.impostors, len(jobs), a.jobs), flush=True)
    print("PROJECTED: %.2f core-hours (%.1f h wall at %d workers) at the measured %.0f s/pair."
          % (len(jobs) * per_pair / 3600.0, hours, a.jobs, per_pair), flush=True)
    print("CANNOT BE DONE ON CACHED GRAPHS: the dense vectors are a function of the frame rule, "
          "and Part C's whole finding is that no cached row in this tree was ever built under a "
          "rule other than the recipe's own ('matched') -- see m57_bench._cook.", flush=True)
    #: RESUMABLE: a row already on disk is not recomputed, and every finished row is written at
    #: once -- a pool that dies (the box OOMed at 4 workers) must cost one row, not the run.
    done_keys = set()
    rows = []
    if ROWS.exists():
        for line in ROWS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["query"], r["candidate"], r["cview"]))
                rows.append(r)
        print("  %d rows already on disk" % len(rows), flush=True)
    todo = [j for j in jobs if (j[0], j[1], j[2]) not in done_keys]
    print("  %d to run" % len(todo), flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(_one, j): j for j in todo}
        for done, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as exc:              # one dead worker is one row, not a run
                j = futs[f]
                r = {"tag": j[3], "query": j[0], "candidate": j[1], "cview": j[2],
                     "gap": pair_gap(j[0], j[2]), "gap_bin": gap_bin(pair_gap(j[0], j[2])),
                     "is_truth": j[0] == j[1], "term": None, "mass": 0,
                     "error": repr(exc)[:200], "sec": 0.0}
            rows.append(r)
            with open(ROWS, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            if done % 5 == 0 or done == len(jobs):
                el = time.time() - t0
                rows_10 = len(rows)
                eta = (len(jobs) - done) * (el / max(1, done)) / 60.0
                beat = {"pid": os.getpid(), "cpu_s": round(sum(x["sec"] for x in rows), 1),
                        "rows_done": done, "rows": len(jobs), "elapsed_s": round(el, 1),
                        "eta_min": round(eta, 1), "rows_10min_ago": max(0, rows_10 - 0)}
                BEAT.write_text(json.dumps(beat), encoding="utf-8")
                print("  %d/%d rows, elapsed %.1f min, ETA %.1f min" % (done, len(jobs), el / 60, eta),
                      flush=True)
    rep = analyse(rows)
    rep.update({"tag": "M57-partC-ladder-v1", "queries": pick, "impostors_per_query": a.impostors,
                "jobs": a.jobs, "pairs": len(jobs),
                "per_pair_s": round(sum(r["sec"] for r in rows) / max(1, len(rows)), 1)})
    OUT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps({b: {k: v[k] for k in ("auc", "n_true", "n_imp", "empty")}
                      for b, v in rep["bins"].items()}, indent=1))
    print("identity pair:", rep["identity_pair"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
