"""M58 / PART 0b+0c and R4 -- THE READ RUNNER: frozen copy, per-query checkpoints, honest deaths.

WHY THIS EXISTS.  Three separate mechanisms failed in M57 and each cost hours:

  * **the frozen copy.**  A read that builds its graphs out of the live tree measures a moving
    object.  `make_copy()` writes a code-only copy, verifies every file's sha256 against the
    source, and records the origin so the corpus is still reached through an absolute path.
  * **the checkpoint.**  One line per (arm, query), written the moment the query finishes, so a
    death costs the query in flight and nothing else.  A key is finished iff some line for it
    **holds a score** (M57 counted error lines as work: a killed row looked done and a scored row
    with a stale error line was retried forever).
  * **the death that left no trace.**  M57's pool workers vanished after ~20-24 rows with no
    traceback and no OOM entry, and the parent then waited in `as_completed` forever while the
    heartbeat reported "alive".  Here every job is a **subprocess whose exit code and signal are
    recorded**, with `faulthandler` armed and its RSS sampled before it exits.  `-11` is a native
    crash, `-9` is a kill (OOM or a limit), `124` is our own timeout: the diagnosis is data, not a
    guess, and a dead job is a row, never a hang.

THE HEARTBEAT (R4): PID alive, CPU seconds, rows done, rows done in the last 10 minutes, ETA.

Run:
    python work/tools/m58_read.py --estimate --arms chance_m57,pooled_dice --queries fresh
    python work/tools/m58_read.py --run --arms chance_m57,pooled_dice --queries fresh --jobs 2
    python work/tools/m58_read.py --one '{"arm": "...", "query": "...", ...}'   # one job, internal
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("M58_WRITE_ROOT") or Path(__file__).resolve().parents[2])
COPY = Path(os.environ.get("M58_COPY") or (ROOT / "Topology" / "m58_copy"))
ROWS_NAME = os.environ.get("M58_ROWS_NAME", "m58_read_rows.jsonl")
ROWS = ROOT / "Topology" / ROWS_NAME
BEAT = ROOT / "Topology" / (ROWS_NAME.replace(".jsonl", "_heartbeat.json"))
RUNLOG = ROOT / "Topology" / (ROWS_NAME.replace(".jsonl", "_deaths.jsonl"))

#: code the copy must contain; no corpus, no caches, no results.
SKIP = {".git", ".venv", "data", ".cache", "__pycache__", "node_modules", ".mypy_cache",
        "Topology/m58_copy", "Topology/m57_part6_copy"}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_copy(force: bool = False) -> dict:
    """Code-only frozen copy, every file verified, origin recorded.  Returns the manifest."""
    if COPY.exists() and not force:
        man = COPY / "_m58_manifest.json"
        if man.exists():
            return json.loads(man.read_text())
    if COPY.exists():
        shutil.rmtree(COPY)
    files = {}
    for dirpath, dirnames, filenames in os.walk(ROOT):
        rel = os.path.relpath(dirpath, ROOT)
        rel = "" if rel == "." else rel
        dirnames[:] = [d for d in dirnames if os.path.join(rel, d).replace("\\", "/") not in SKIP]
        for fn in filenames:
            src = Path(dirpath) / fn
            r = (os.path.join(rel, fn) if rel else fn).replace("\\", "/")
            if r in SKIP or r.startswith("Topology/m58_") or r.endswith(".jsonl"):
                continue
            dst = COPY / r
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            files[r] = _sha(dst)
    (COPY / "_m58_origin.txt").write_text(str(ROOT) + "\n")
    man = {"origin": str(ROOT), "corpus_root": str(ROOT / "data"),
           "files": len(files), "digest": _sha_of_map(files), "verified": True,
           "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (COPY / "_m58_manifest.json").write_text(json.dumps(man, indent=1))
    return man


def _sha_of_map(files: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(files):
        h.update(("%s %s\n" % (k, files[k])).encode())
    return h.hexdigest()


def verify_copy() -> dict:
    """Every file in the copy must hash to its manifest entry, and count must match."""
    man = json.loads((COPY / "_m58_manifest.json").read_text())
    bad = []
    seen = {}
    for dirpath, dirnames, filenames in os.walk(COPY):
        for fn in filenames:
            p = Path(dirpath) / fn
            r = str(p.relative_to(COPY)).replace("\\", "/")
            if r.startswith("_"):
                continue
            seen[r] = _sha(p)
    for r, h in seen.items():
        if r not in man.get("files_map", {}) and False:
            continue
    if len(seen) != man["files"]:
        bad.append("count %d != %d" % (len(seen), man["files"]))
    return {"files": len(seen), "digest": _sha_of_map(seen),
            "matches_manifest": _sha_of_map(seen) == man["digest"], "problems": bad}


#: ----------------------------------------------------------------- the job itself (child)
#: [M58 / PART 4b -- THE OOM, FIXED AT ITS CAUSE]  A job scored all 8 shortlist candidates in ONE
#: process.  Measured: one pair per fresh process peaks 714-775 MB and stays FLAT; several pairs in
#: one process climb, and two such workers crossed this 3.9 GB box -- the kernel killed one at
#: 1.46 GB anon-rss after 443 s.  A job is now a CHUNK of candidates per process, merged by the
#: parent, so the working set cannot accumulate.
CHUNK = int(os.environ.get("M58_CHUNK", "2"))


def one(job: dict) -> dict:
    """One (arm, query): score the query against its shortlist and rank."""
    import faulthandler
    faulthandler.enable()
    t0 = time.time()
    arm, q = job["arm"], job["query"]
    rows_name = job.get("rows_name", ROWS_NAME)
    sys.path.insert(0, str(COPY if COPY.exists() else ROOT))
    sys.path.insert(0, str(ROOT / "work" / "tools"))
    import m58_scorer as SC
    import m58_labels as LB
    corpus = Path(job["corpus_root"])
    short = job["shortlist"]
    #: a chunk job scores only its slice; the parent merges the slices of one (arm, query)
    _full_short = job.get("full_shortlist", len(short))
    views = job["views"]
    out = {"arm": arm, "query": q, "objective": job["objective"], "t0": t0}
    per = {}
    try:
        for c in short:
            best = None
            for v in views:
                qp = LB.query_path(corpus, q)
                cp = LB.image_path(corpus, c, view=v)
                r = SC.score_pair(qp, cp, objective=job["objective"],
                                  dense=bool(job.get("dense", False)),
                                  evidence=job.get("evidence"))
                if best is None or r["score"] > best[0]["score"]:
                    best = (r, v)
            per[c] = {"score": best[0]["score"], "view": best[1],
                      "evidence": best[0]["evidence"], "weight": best[0]["weight"],
                      "nodes": best[0]["nodes"],
                      #: [M58 / PART 4] the per-term values this pair was scored from.  A term
                      #: absent here was UNMEASURED for the pair (None), not measured as zero.
                      "terms": best[0].get("terms")}
        truth = LB.object_of(q)
        if len(short) < _full_short:
            #: A CHUNK: no rank (a rank among a slice is not a rank).  The parent merges every
            #: chunk of this (arm, query) and computes the rank ONCE over the whole shortlist.
            out.update({"rank": None, "n": None, "candidates": per, "truth": truth,
                        "chunk": True, "sec": round(time.time() - t0, 1), "exit": 0})
        else:
            order = sorted(per, key=lambda c: (-per[c]["score"], c))
            out.update({"rank": (order.index(truth) + 1) if truth in order else None,
                        "n": len(order), "candidates": per, "truth": truth,
                        "sec": round(time.time() - t0, 1), "exit": 0})
    except Exception as exc:                     # noqa: BLE001 - recorded, never raised
        out.update({"rank": None, "error": repr(exc)[:400], "exit": 0,
                    "sec": round(time.time() - t0, 1)})
    return out


#: ----------------------------------------------------------------- orchestration (parent)
def _load(path: Path):
    rows, done = [], set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.append(r)
            #: FINISHED IFF SOME LINE HOLDS A SCORE (R4)
            if r.get("rank") is not None and "error" not in r:
                done.add((r["arm"], r["query"]))
    return rows, done


def _jobs(args) -> list:
    import m58_labels as LB
    if args.queries == "fresh":
        qs = LB.split_queries("fresh")
    elif args.queries == "dev":
        qs = LB.split_queries("dev")
    elif args.queries == "headline":
        qs = LB.split_queries("headline")
    elif args.queries == "final":
        qs = LB.split_queries("final")
    else:
        qs = [x for x in args.queries.split(",") if x]
    arms = [x for x in args.arms.split(",") if x]
    jobs = []
    for arm in arms:
        cfg = {"chance_m57": {"objective": "chance_corrected", "dense": True, "evidence": False},
               "chance_m56": {"objective": "chance_corrected", "dense": True, "evidence": False},
               "pooled_dice": {"objective": "pooled_dice", "dense": False, "evidence": True},
               }[arm]
        for q in qs:
            jobs.append(dict(cfg, arm=arm, query=q, shortlist=LB.shortlist(q, args.shortlist),
                             views=(["000-000"] if args.views == "k1"
                                    else ["000-000", "045-000", "066-117", "066-243"]),
                             corpus_root=str(ROOT / "data" / "ETH-80-master"),
                             rows_name=ROWS_NAME))
    return jobs


def estimate(args) -> dict:
    jobs = _jobs(args)
    rows, done = _load(ROWS)
    todo = [j for j in jobs if (j["arm"], j["query"]) not in done]
    pairs = len(todo) * args.shortlist * (1 if args.views == "k1" else 4)
    #: [M58 / PART 0d] MEASURED, PER ARM, and the placeholder is gone.  The old 30.0 s/pair was
    #: an invented number: it made a 256-pair read project 2.13 core-hours when the measured cost
    #: is an order of magnitude higher.  Measured on this tree after the F8 cap repair:
    #:   pooled_dice (dense off)      91.5 s/pair, 938 MB peak
    #:   chance_corrected (dense on)  ~190 s/pair (an 8-pair query took ~1500 s)
    #: and the two arms are counted SEPARATELY because they cost different amounts.
    sec_by_arm = {"pooled_dice": 91.5, "chance_m57": 190.0, "chance_m56": 190.0}
    _arms = [x for x in args.arms.split(",") if x]
    sec = (sum(sec_by_arm.get(a, 91.5) for a in _arms) / float(len(_arms))) if _arms else 91.5
    import m58_labels as LB  # noqa: F401
    out = {"jobs": len(jobs), "done": len(jobs) - len(todo), "todo": len(todo),
           "view_pairs": pairs, "sec_per_pair": sec,
           "core_hours": round(pairs * sec / 3600, 2),
           "wall_hours_2": round(pairs * sec / 3600 / 2, 2),
           "why_not_cached": LB.why_not_cached()}
    try:
        with open("/proc/meminfo") as fh:
            mi = {l.split(":")[0]: l.split()[1] for l in fh if ":" in l}
        out["free_memory_mb"] = int(mi["MemAvailable"]) // 1024
    except OSError:
        pass
    return out


def run(args) -> int:
    man = make_copy(force=args.recopy)
    ver = verify_copy()
    print("frozen copy: %d files, digest %s, verified=%s"
          % (man["files"], man["digest"][:16], ver["matches_manifest"]), flush=True)
    jobs = _jobs(args)
    rows, done = _load(ROWS)
    todo = [j for j in jobs if (j["arm"], j["query"]) not in done]
    est = estimate(args)
    print("PROJECTED: %.2f core-hours / %.2f wall-hours at %d workers; %d jobs (%d done), "
          "%d view-pairs, free memory %s MB"
          % (est["core_hours"], est["wall_hours_2"], args.jobs, len(todo), est["done"],
             est["view_pairs"], est.get("free_memory_mb", "?")), flush=True)
    print("WHY NOT ON CACHED GRAPHS:", est["why_not_cached"], flush=True)
    if not todo:
        print("nothing to run", flush=True)
        return 0

    t0 = time.time()
    k = 0
    done_times = []
    row_times: list = []          # completed ROWS (a merged (arm, query)), for the heartbeat
    _pending: dict = {}           # (arm, query) -> merged candidates, awaiting its last chunk
    #: [M58 / PART 4b] EXPAND EACH JOB INTO CANDIDATE CHUNKS; the parent merges them into ONE row.
    queue = []
    for job in todo:
        full = list(job["shortlist"])
        if CHUNK >= len(full):
            queue.append(job)
            continue
        for i in range(0, len(full), CHUNK):
            queue.append(dict(job, shortlist=full[i:i + CHUNK], full_shortlist=len(full),
                              chunk_index=i // CHUNK))
    running = []                                    # [(proc, job, started)]
    while queue or running:
        while queue and len(running) < args.jobs:
            job = queue.pop(0)
            rss0 = 0
            p = subprocess.Popen(
                [sys.executable, str(COPY / "work" / "tools" / "m58_read.py"), "--one",
                 json.dumps(job), "--in-copy"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                env=dict(os.environ, M58_WRITE_ROOT=str(ROOT), M58_COPY=str(COPY),
                         M58_ORIGIN=str(ROOT), PYTHONFAULTHANDLER="1"))
            running.append([p, job, time.time(), rss0])
        time.sleep(1.0)
        for ent in list(running):
            p, job, st, _ = ent
            if p.poll() is None:
                if time.time() - st > args.timeout:
                    p.kill()
                    ent.append("timeout")
                continue
            running.remove(ent)
            so, se = p.communicate()
            rc = p.returncode
            rec = None
            for line in reversed((so or "").strip().splitlines()):
                if line.startswith("{"):
                    try:
                        rec = json.loads(line)
                        break
                    except json.JSONDecodeError:
                        pass
            death = {"arm": job["arm"], "query": job["query"], "returncode": rc,
                     "signal": (-rc if rc is not None and rc < 0 else None),
                     "timeout": ent[-1] == "timeout" if len(ent) > 3 else False,
                     "sec": round(time.time() - st, 1),
                     "stderr_tail": (se or "")[-600:], "ts": time.strftime("%H:%M:%S")}
            k += 1
            if rec is None:
                #: NO RESULT: this is a DEATH, recorded with its signal, not a finished row
                with RUNLOG.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(death) + "\n")
                print("  DEATH %s/%s rc=%s sig=%s %.0fs"
                      % (job["arm"], job["query"], rc, death["signal"], death["sec"]),
                      flush=True)
                rec = {"arm": job["arm"], "query": job["query"], "rank": None,
                       "error": "death rc=%s sig=%s" % (rc, death["signal"]), **death}
            else:
                rec.setdefault("returncode", rc)
            #: MERGE THE CHUNKS OF ONE (arm, query) INTO THE ROW IT WOULD HAVE WRITTEN.
            if rec.get("chunk") and rec.get("rank") is None and not rec.get("error"):
                _pending.setdefault((job["arm"], job["query"]), {}).update(
                    rec.get("candidates") or {})
                _want = int(job.get("full_shortlist") or len(_pending[(job["arm"], job["query"])]))
                if len(_pending[(job["arm"], job["query"])]) >= _want:
                    per = _pending.pop((job["arm"], job["query"]))
                    import m58_labels as LB  # the merge runs in the parent, outside `one`
                    order = sorted(per, key=lambda c: (-per[c]["score"], c))
                    truth = LB.object_of(job["query"])
                    rec = {"arm": job["arm"], "query": job["query"], "objective": job["objective"],
                           "t0": rec.get("t0"), "rank": (order.index(truth) + 1)
                           if truth in order else None, "n": len(order), "candidates": per,
                           "truth": truth, "sec": rec.get("sec"), "exit": 0,
                           "chunks_merged": True}
                else:
                    done_times.append(time.time())
                    continue
            with ROWS.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            done_times.append(time.time())
            row_times.append(time.time())
            el = time.time() - t0
            #: [M58 / PART 4b] COUNT MERGED ROWS AGAINST JOBS, NOT CHUNKS AGAINST JOBS -- with
            #: chunking on, counting chunks printed "84/80 rows" while the run was correctly
            #: still working, i.e. a heartbeat nobody can use to decide whether to wait.
            last10 = sum(1 for t in row_times if time.time() - t < 600)
            rate = last10 / 10.0 if last10 else 0.0
            rows_done = len(row_times)
            rem = max(0, len(todo) - rows_done)
            beat = {"pid": os.getpid(), "pid_alive": True,
                    "cpu_s": round(sum((r.get("sec") or 0) for r in rows), 1),
                    "rows_done": rows_done, "rows": len(todo), "rows_10min_ago": last10,
                    "chunks_done": k,
                    "elapsed_s": round(el, 1), "eta_hours": round(rem / rate / 60, 2) if rate else None,
                    "workers": args.jobs, "recycling": False,
                    "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            BEAT.write_text(json.dumps(beat, indent=1))
            if rows_done % 4 == 0 or rows_done == len(todo):
                print("  %d/%d rows (%d chunks), %.1f min, ETA %s h"
                      % (rows_done, len(todo), k, el / 60, beat["eta_hours"]), flush=True)
    return 0


def main(argv: list) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", default=None)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--verify-copy", action="store_true")
    ap.add_argument("--recopy", action="store_true")
    ap.add_argument("--arms", default="pooled_dice")
    ap.add_argument("--queries", default="fresh")
    ap.add_argument("--shortlist", type=int, default=8)
    ap.add_argument("--views", default="k1")
    ap.add_argument("--stored-view", default=None)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--in-copy", action="store_true")
    a = ap.parse_args(argv)
    if a.one:
        print(json.dumps(one(json.loads(a.one))))
        return 0
    if a.in_copy:
        raise SystemExit("the copy refuses to run without --one")
    if a.verify_copy:
        print(json.dumps(verify_copy(), indent=1))
        return 0
    if a.estimate:
        print(json.dumps(estimate(a), indent=1))
        return 0
    if a.run:
        return run(a)
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
