"""M57 / PART 4, step 1 -- THE PLACE TERM ON THE OLD 32 QUERIES, WITH A HEARTBEAT.

This is `m57_place_auc.py` with two additions and no change to what it measures:

  * `--heartbeat` writes `Topology/m57_place_auc_heartbeat.json` every `--every` pairs: PID
    alive, CPU seconds, rows done, rows done in the last 10 minutes, and an ETA in projected
    hours.  It also appends the same line to `--log`, so a run that dies can be read afterwards.
  * `--jobs N` runs N pairs in PARALLEL PROCESSES (spawn, `max_tasks_per_child=1`), because a
    pair is CPU-bound and the shipped graph build costs ~3 s warm / 25 s cold per frame.  Each
    worker re-uses the on-disk graph cache, so the cost is the matcher, not the front end.

MEASURED COST (this machine): a warm pair 34 s, a cold pair 53 s; 4-row chunks per query with
one frame shared inside the chunk.  The old 32 queries put the truth in `--limit 10`, so the
default `--limit` here is 10 and the record set is the door's own shortlists.

Run:
  .venv/bin/python work/topology/m57_place_auc_bg.py --limit 10 --jobs 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "topology"))

OUT = ROOT / "Topology" / "m57_place_auc.jsonl"
BEAT = ROOT / "Topology" / "m57_place_auc_heartbeat.json"
LOG = ROOT / "Topology" / "m57_place_auc.log"


def _one(args):
    """One (rule, query, candidate) row, in a worker process."""
    rule, q, c = args
    import m57_bench as B
    import m57_place_auc as A
    arm = "m57_historical" if rule == "largest" else "fix_sigma_matched"
    if rule == "smallest":
        arm = "fix_sigma_finest"
    t0 = time.time()
    try:
        got = A._mapping_and_place(arm, B.query_path(q), B.stored_view_path(c))
    except Exception as exc:                      # a dead pair is a row, not a crash
        got = {"score": None, "n_mapped": 0, "place_term": None, "place_mass": 0,
               "n_places_with_content": 0, "n_dense_pairs": 0, "error": repr(exc)[:200]}
    got.update({"rule": rule, "arm": arm, "query": q, "candidate": c,
                "is_truth": c == q, "elapsed_s": round(time.time() - t0, 1)})
    return got


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", default="matched")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--queries", default="")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--every", type=float, default=60.0)
    a = ap.parse_args()

    import m57_bench as B
    short = B.shortlists()
    qs = [q for q in a.queries.split(",") if q] or (
        list(B.AUTOPSY_QUERIES) + [q for q in sorted(short) if q not in B.AUTOPSY_QUERIES])
    qs = qs[:a.limit]

    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("place_term") is not None:
                    done.add((r.get("rule"), r["query"], r["candidate"]))
    tasks = []
    for rule in [r for r in a.rules.split(",") if r]:
        for q in qs:
            cands = [c for c in short[q]["shortlist"] if c != q]
            if q in short[q]["shortlist"]:
                cands.append(q)                   # the truth is scored wherever it sits
            for c in cands:
                if (rule, q, c) not in done:
                    tasks.append((rule, q, c))
    print(f"todo {len(tasks)} pairs on {len(qs)} queries, {a.jobs} workers", flush=True)
    if not tasks:
        _summarise()
        return

    t_start = time.time()
    n_done = 0
    marks = []                                    # (time, rows)
    with OUT.open("a", encoding="utf-8") as fh, LOG.open("a", encoding="utf-8") as lg:
        def beat(force=False):
            now = time.time()
            if not force and (now - getattr(beat, "_last", 0.0)) < a.every:
                return
            beat._last = now
            marks.append((now, n_done))
            recent = [n for (t, n) in marks if now - t <= 600.0]
            win = (n_done - recent[0]) if len(recent) > 1 else n_done
            rate = win / 600.0 if len(recent) > 1 else (n_done / max(1e-9, now - t_start))
            eta_h = (len(tasks) - n_done) / rate / 3600.0 if rate > 0 else float("inf")
            try:
                with open("/proc/self/stat") as ph:
                    f = ph.read().split()
                cpu = (int(f[13]) + int(f[14])) / os.sysconf("SC_CLK_TCK")
            except Exception:
                cpu = None
            rec = {"pid": os.getpid(), "alive": True, "cpu_s": cpu,
                   "rows_done": n_done, "rows_total": len(tasks),
                   "rows_last_10min": win, "elapsed_s": round(now - t_start, 1),
                   "eta_hours": round(eta_h, 3), "updated": time.strftime("%H:%M:%S")}
            BEAT.write_text(json.dumps(rec), encoding="utf-8")
            lg.write(json.dumps(rec) + "\n")
            lg.flush()
            print(f"  [{rec['updated']}] {n_done}/{len(tasks)} "
                  f"({win}/10min) eta {eta_h:.2f}h cpu {cpu:.0f}s", flush=True)

        if a.jobs <= 1:
            for t in tasks:
                got = _one(t)
                fh.write(json.dumps(got) + "\n")
                fh.flush()
                n_done += 1
                print(f"  {got['query']:9s} x {got['candidate']:9s} "
                      f"place={'None' if got['place_term'] is None else format(got['place_term'], '.4f')} "
                      f"({got['elapsed_s']}s)", flush=True)
                beat()
        else:
            import multiprocessing as mp
            ctx = mp.get_context("spawn")
            with ctx.Pool(a.jobs, maxtasksperchild=1) as pool:
                for got in pool.imap_unordered(_one, tasks):
                    fh.write(json.dumps(got) + "\n")
                    fh.flush()
                    n_done += 1
                    print(f"  {got['query']:9s} x {got['candidate']:9s} "
                          f"place={'None' if got['place_term'] is None else format(got['place_term'], '.4f')} "
                          f"({got['elapsed_s']}s)", flush=True)
                    beat()
        beat(force=True)
    _summarise()


def _summarise() -> None:
    import numpy as np
    rows = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_rule = {}
    for r in rows:
        by_rule.setdefault(r["rule"], {}).setdefault(r["query"], {})[r["candidate"]] = r
    print("\n== place-term AUC (P(term_truth > term_impostor), ties count 1/2)")
    summary = {}
    for rule, per_q in sorted(by_rule.items()):
        aucs, detail = [], []
        for q, cands in sorted(per_q.items()):
            tr = cands.get(q)
            if tr is None or tr["place_term"] is None:
                continue
            wins, n = 0.0, 0
            for c, row in cands.items():
                if c == q or row["place_term"] is None:
                    continue
                n += 1
                d = tr["place_term"] - row["place_term"]
                wins += 1.0 if d > 0 else (0.5 if d == 0 else 0.0)
            if n:
                aucs.append(wins / n)
                detail.append({"query": q, "auc": wins / n, "n_impostors": n,
                               "truth_place": tr["place_term"]})
        if not aucs:
            continue
        rng = np.random.default_rng(42)
        arr = np.asarray(aucs)
        bs = arr[rng.integers(0, len(arr), size=(2000, len(arr)))].mean(axis=1)
        summary[rule] = {"n_queries": len(aucs), "auc": float(arr.mean()),
                         "ci95": [float(np.percentile(bs, 2.5)),
                                  float(np.percentile(bs, 97.5))],
                         "per_query": detail}
        print(f"  {rule:9s} n={len(aucs):2d} AUC={arr.mean():.4f} "
              f"CI95 [{np.percentile(bs, 2.5):.4f}, {np.percentile(bs, 97.5):.4f}]")
    p = ROOT / "Topology" / "m57_place_auc_summary.json"
    p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
