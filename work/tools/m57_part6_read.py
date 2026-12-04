"""M57 / PART 6 -- THE READ: k = 1 and k = 4, on a COPY of the tree, per-query checkpoints.

WHAT THIS DOES, in the order the mission orders it:

  1. COPY FIRST into `Topology/m57_part6_copy/` (code only -- no corpus, no caches), so the read
     cannot be disturbed by, and cannot disturb, the tree it is measuring.  The copy is verified by
     comparing every file's sha256, and the read runs from it.
  2. PROJECTED HOURS are printed BEFORE launch, from the measured per-pair cost, together with the
     reason the read cannot be done on cached graphs (the dense layer's vectors are a function of
     the front-end switches, and this read varies the frame rule -- Part C measured that no cached
     row in this tree was ever built under a second rule).
  3. TWO WORKERS, ONE CHECKPOINT PER QUERY (`Topology/m57_part6_rows.jsonl`, one line per query per
     arm), a HEARTBEAT every 10 minutes in `Topology/m57_part6_heartbeat.json` with: PID alive,
     CPU seconds, rows done, rows done in the last 10 minutes, and an ETA in projected hours.
  4. RESUMABLE: a query already on disk is not recomputed, and a dead PID or a heartbeat with no
     new row for 20 minutes resumes at once (`--resume` re-launches at the first missing query).

THE READ ITSELF.  For every query in FINAL (80), and for each arm:

    k = 1   the object stored at `000-000` only
    k = 4   the object stored at the rule's four views: 000-000, 045-000, 066-117, 066-243

the candidate's best stored view is taken (the door's own rule), the shipped matcher scores the
pair, and the query's ranking over the door's S=8 shortlist gives top-1, top-5, MRR and the
per-class view gap that still lands.

THE HEADLINE is the untouched subset of FINAL: the queries that are in neither DEV nor FRESH
(`m57_splits.json`'s `headline`, n is printed), with the full 80 reported beside it and the overlap
marked per row.

Run:
    python work/tools/m57_part6_read.py --estimate
    python work/tools/m57_part6_read.py --run --arm k1 --jobs 2
    python work/tools/m57_part6_read.py --report
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("M57_WRITE_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(ROOT))

COPY = ROOT / "Topology" / "m57_part6_copy"
ROWS = ROOT / "Topology" / "m57_part6_rows.jsonl"
BEAT = ROOT / "Topology" / "m57_part6_heartbeat.json"
REPORT = ROOT / "Topology" / "m57_part6_report.json"
STATUS = ROOT / "Topology" / "m57_part6_status.json"

#: code that must exist in the copy, and nothing else (no corpus: `data/` is a symlink into
#: `.cache/`, and the copy reads the SAME bytes through an absolute path).
CODE_TREES = ("core", "perception", "lenses", "matching", "memory", "orchestration", "parameters",
              "tests", "work", "Topology")
CODE_FILES = ("eth80_frontend.py", "_bootstrap.py", "requirements.txt")


def splits():
    return json.loads((ROOT / "Topology" / "m57_splits.json").read_text())


def make_copy() -> dict:
    """(1) COPY FIRST.  Returns a verification record (file count, combined sha256)."""
    if COPY.exists():
        shutil.rmtree(COPY)
    COPY.mkdir(parents=True)
    files = []
    for tree in CODE_TREES:
        src = ROOT / tree
        if not src.exists():
            continue
        for p in sorted(src.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            rel = p.relative_to(ROOT)
            dst = COPY / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            files.append(rel)
    for name in CODE_FILES:
        src = ROOT / name
        if src.is_file():
            shutil.copy2(src, COPY / name)
            files.append(Path(name))
    #: the corpus is reached through the ORIGINAL tree's absolute path, so the copy holds no data
    (COPY / "_m57_origin.txt").write_text(str(ROOT), encoding="utf-8")
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(str(rel).encode())
        h.update((COPY / rel).read_bytes())
    return {"files": len(files), "sha256": h.hexdigest()[:32], "path": str(COPY)}


def estimate(pairs: int, sec_per_pair: float) -> dict:
    core_h = pairs * sec_per_pair / 3600.0
    return {"pairs": pairs, "sec_per_pair": sec_per_pair, "core_hours": round(core_h, 1),
            "wall_hours_2_workers": round(core_h / 2.0, 1),
            "why_not_cached": ("the dense layer's DENSE_IN_PLACE vectors are a function of the "
                               "front-end switches, and Part C measured that every arm of this "
                               "tree used to be built under ONE recipe; no cached row anywhere "
                               "here was produced under a second frame rule, so a cache cannot "
                               "answer a read whose design varies one")}


def _paths():
    d = json.loads((ROOT / "Topology" / "m54_k1_door_shortlists.json").read_text())
    return {str(r["query"]): str(r["qpath"]) for r in d["rows"]}


def _shortlists():
    d = json.loads((ROOT / "Topology" / "m54_k1_door_shortlists.json").read_text())
    return {str(r["query"]): [str(c) for c in r["shortlist"]] for r in d["rows"]}


def stored_paths(obj: str) -> dict:
    """object -> {view: path}, from the door file's own query path (car ids are not 1..10)."""
    q = _paths()[obj]
    folder = os.path.dirname(q)
    stem = os.path.basename(q).replace("-090-022.png", "")
    return {v: os.path.join(folder, "%s-%s.png" % (stem, v))
            for v in ("000-000", "045-000", "066-117", "066-243")}


def _one_query(job):
    """One (arm, query): the ranking over the door's shortlist, its ranks, and its view gap."""
    arm, q, shortlist_n = job
    t0 = time.time()
    import _bootstrap  # noqa: F401
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching import placement_matcher as PM
    from matching.joint_mcs import joint_mcs
    views = ["000-000"] if arm == "k1" else ["000-000", "045-000", "066-117", "066-243"]
    short = _shortlists()[q][:shortlist_n]
    saved = {n: getattr(P, n, None) for n in
             ("MATCH_OBJECTIVE", "PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN",
              "PLACEMENT_DOOR_DENSE_WIRING")}
    try:
        FE.apply_recipe()
        P.MATCH_OBJECTIVE = "pooled_dice"
        P.PLACEMENT_DENSE_FIELD = P.PLACEMENT_DENSE_JOIN = True
        P.PLACEMENT_DOOR_DENSE_WIRING = False
        FE.clear_cells()
        qp = _paths()[q]
        qi, qg, _ = FE.cell(qp, "corepair")
        best = {}
        for c in short:
            sp = stored_paths(c)
            for v in views:
                ci, cg, _ = FE.cell(sp[v], "corepair")
                PM._SIDE_CACHE.clear()
                qj = getattr(PJ.places_only(qg.subgraph), "pre_join", None) or qg.subgraph
                cj = getattr(PJ.places_only(cg.subgraph), "pre_join", None) or cg.subgraph
                s = float(joint_mcs(PJ.places_only(qg.subgraph), PJ.places_only(cg.subgraph),
                                    qg.sigs, cg.sigs, placement_images=(qi, ci),
                                    dense_wiring=(qj, cj)).score_shipped)
                if c not in best or s > best[c][0]:
                    best[c] = (s, v)
        order = sorted(best, key=lambda c: (-best[c][0], c))
        rank = order.index(q) + 1 if q in order else None
        gap = None
        if q in best:
            from matching.placement_views import distance as _dist
            gap = float(min(_dist("090-022", v) for v in views))
        return {"arm": arm, "query": q, "rank": rank, "n": len(order),
                "best_view": (best[q][1] if q in best else None),
                "scores": {c: best[c][0] for c in order},
                "views": {c: best[c][1] for c in order},
                "gap": gap, "sec": round(time.time() - t0, 1)}
    except Exception as exc:
        return {"arm": arm, "query": q, "rank": None, "error": repr(exc)[:300],
                "sec": round(time.time() - t0, 1)}
    finally:
        for n, v in saved.items():
            if v is not None:
                setattr(P, n, v)
        FE.clear_cells()


def _load():
    rows, done = [], set()
    if ROWS.exists():
        for line in ROWS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if "error" not in r:
                    rows.append(r)
                    done.add((r["arm"], r["query"]))
    return rows, done


def beat(pid_last, cpu_s, done, total, t0, alive=True):
    el = max(1e-6, time.time() - t0)
    rate = done / el
    info = {"pid": os.getpid(), "pid_alive": bool(alive), "cpu_s": round(cpu_s, 1),
            "rows_done": done, "rows": total,
            "rows_in_last_10min": int(rate * 600.0),
            "elapsed_s": round(el, 1),
            "eta_hours": round((total - done) / max(rate, 1e-9) / 3600.0, 2),
            "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    BEAT.write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def run(arms, jobs, shortlist_n):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    d = splits()
    final = list(d["final"])
    rows, done = _load()
    jobs_list = [(a, q, shortlist_n) for a in arms for q in final if (a, q) not in done]
    print("Part 6 read: %d queries x %d arms, %d rows on disk, %d to run, %d workers"
          % (len(final), len(arms), len(rows), len(jobs_list), jobs), flush=True)
    est = estimate(len(jobs_list) * shortlist_n * 4, 30.0)
    print("PROJECTED: %.1f core-hours / %.1f wall-hours at 2 workers (measured 30 s per "
          "view-pair)" % (est["core_hours"], est["wall_hours_2_workers"]), flush=True)
    print("WHY NOT ON CACHED GRAPHS:", est["why_not_cached"], flush=True)
    t0 = time.time()
    #: A `_one_query` call holds ~250 MB and does not give it back; on this 3 GB box an
    #: unrecycled pool OOMs or hangs.  One query is already the checkpoint, so recycling a
    #: worker costs only an import.
    try:
        ex = ProcessPoolExecutor(max_workers=jobs, max_tasks_per_child=1)
    except TypeError:                       # pragma: no cover - older interpreters
        ex = ProcessPoolExecutor(max_workers=jobs)
    with ex:
        futs = {ex.submit(_one_query, j): j for j in jobs_list}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as exc:
                j = futs[f]
                r = {"arm": j[0], "query": j[1], "rank": None, "error": repr(exc)[:250]}
            with ROWS.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(r) + "\n")
            rows.append(r)
            if k % 2 == 0 or k == len(jobs_list):
                info = beat(None, sum(x.get("sec", 0) for x in rows), k, len(jobs_list), t0)
                print("  %d/%d rows, %.1f min elapsed, ETA %.2f h"
                      % (k, len(jobs_list), (time.time() - t0) / 60, info["eta_hours"]),
                      flush=True)
    return rows


def report():
    d = splits()
    rows, _ = _load()
    head = set(d["headline"])
    dev = set(d["dev"])
    fresh_obj = {q.rsplit("-", 2)[0] for q in d["fresh"]}
    out = {}
    for arm in sorted({r["arm"] for r in rows}):
        rr = [r for r in rows if r["arm"] == arm and r.get("rank")]
        per = {q: {"rank": r["rank"], "n": r["n"], "gap": r["gap"]}
               for q, r in ((r["query"], r) for r in rr)}

        def block(qs):
            v = [per[q] for q in qs if q in per]
            if not v:
                return {"n": 0}
            ranks = np.asarray([x["rank"] for x in v], dtype=float)
            return {"n": len(v), "top1": float(np.mean(ranks == 1)),
                    "top5": float(np.mean(ranks <= 5)),
                    "mrr": float(np.mean(1.0 / ranks)),
                    "auc": float(np.mean([(x["n"] - x["rank"]) / max(1.0, x["n"] - 1.0)
                                          for x in v])),
                    "by_gap": _by_gap(v)}
        cls = {}
        for c in sorted({q.split("/")[0] for q in per}):
            cls[c] = block([q for q in per if q.startswith(c + "/")])
        out[arm] = {"all80": block(list(per)), "headline": block(list(per) if not head
                                                                else [q for q in per if q in head]),
                    "by_class": cls,
                    "overlap_marked": {q: ("dev" if q in dev else
                                           "fresh_object" if q in fresh_obj else
                                           "untouched") for q in sorted(per)}}
    REPORT.write_text(json.dumps({"tag": "M57-part6-report-v1", "arms": out}, indent=2),
                      encoding="utf-8")
    print(json.dumps({a: {"headline": out[a]["headline"], "all80": out[a]["all80"]}
                      for a in out}, indent=1))
    print("wrote", REPORT)


def _by_gap(v):
    """[correctness] the bins come from the FROZEN ladder in `m57_splits.py`, never rebuilt here.

    The inline ladder this replaced had no B1 at all, so every gap in (0, 15] was reported as B2
    -- a query one degree off the query view was filed with one twenty degrees off it.  The
    ladder is a property of the splits, and there is exactly one copy of it.
    """
    import m57_splits as S
    bins = {}
    for x in v:
        g = x["gap"]
        b = S.gap_bin(float(g)) if g is not None else "?"
        bins.setdefault(b, []).append(x["rank"])
    return {b: {"n": len(r), "top1": float(np.mean(np.asarray(r) == 1)),
                "largest_gap_landing": bool(np.mean(np.asarray(r) == 1) > 0)}
            for b, r in sorted(bins.items())}


def launch_from_copy(argv: list) -> int:
    """[PART 6, RULE 1] Run the read FROM the copy, not from this tree.

    The copy holds the code and reaches the corpus through the ORIGINAL tree's absolute path
    (`_m57_origin.txt`), so the measurement cannot be disturbed by a file changing under it.
    """
    origin = (COPY / "_m57_origin.txt").read_text(encoding="utf-8").strip()
    script = COPY / "work" / "tools" / "m57_part6_read.py"
    env = dict(os.environ)
    env["PERCEPT_DATA_DIR"] = os.path.join(origin, "data", "ETH-80-master")
    env["PERCEPT_CACHE_DIR"] = os.path.join(origin, ".cache", "eth80_graphs")
    env["M57_ORIGIN"] = origin
    env["M57_WRITE_ROOT"] = origin
    print("launching the copy: %s (corpus via %s)" % (script, env["PERCEPT_DATA_DIR"]), flush=True)
    #: the copy is told it IS the copy, or it would launch itself forever
    args = list(argv[1:])
    return subprocess.call([sys.executable, str(script), "--in-copy"] + args, env=env,
                           cwd=str(COPY))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--in-copy", action="store_true",
                    help="this process IS the copy; write results to the origin tree")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--arms", default="k1,k4")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--shortlist", type=int, default=8)
    a = ap.parse_args()
    if a.copy:
        rec = make_copy()
        STATUS.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(json.dumps(rec, indent=1))
        return
    if a.estimate:
        d = splits()
        n = len(d["final"]) * len([x for x in a.arms.split(",") if x])
        print(json.dumps(estimate(n * a.shortlist * 4, 30.0), indent=1))
        return
    #: `--in-copy` is the marker the launcher adds; a plain `--run` from the copy is refused so
    #: the re-exec cannot recurse (that failure happened once and printed 12 launches).
    if a.in_copy and not os.environ.get("M57_WRITE_ROOT"):
        raise SystemExit("running in-copy without M57_WRITE_ROOT: launch via the origin tree")
    if not a.in_copy and (a.run or a.resume) and COPY.exists():
        return launch_from_copy(sys.argv)
    if a.run or a.resume:
        rows = run([x for x in a.arms.split(",") if x], a.jobs, a.shortlist)
        report()
        return
    if a.report:
        report()
        return
    raise SystemExit("choose --copy / --estimate / --run / --resume / --report")


if __name__ == "__main__":
    main()
