"""Resumable k=1 place_record builder for M54 CLOSE-C & CLOSE-D (M54_repaired_plus_FIX2).

Builds 80 stored (000-000) + 80 query (090-022) colour_rings place_records into
.cache/m54_k1_records/{cls}_{inst}_{view}.pkl, 100% resumable, 2 workers.
"""
from __future__ import annotations

import glob
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

DATA = os.path.join(ROOT, "data", "ETH-80-master")
OUT_DIR = os.path.join(ROOT, ".cache", "m54_k1_records")
CLASSES = [(1, "apple"), (2, "car"), (3, "cow"), (4, "cup"),
           (5, "dog"), (6, "horse"), (7, "pear"), (8, "tomato")]


def _find_view(cid: int, inst: int, view: str) -> str:
    cands = [p for p in glob.glob(os.path.join(DATA, str(cid), str(inst), f"*-{view}.png"))
             if not p.endswith("-map.png")]
    if not cands:
        raise FileNotFoundError(f"{cid}/{inst}/{view}")
    return cands[0]


def _build_one(job):
    cls, inst, view, path, out_path = job
    from matching import placement_frontend as PF
    t0 = time.time()
    rec = PF.place_record(path, content="colour_rings")
    rec["obj"] = f"{cls}/{inst}"
    rec["view"] = view
    rec["path"] = path
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(rec, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_path)
    return f"{cls}/{inst}|{view}", len(rec.get("places", [])), time.time() - t0


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    jobs = []
    for view in ("000-000", "090-022"):
        for cid, cls in CLASSES:
            for inst in range(1, 11):
                out_path = os.path.join(OUT_DIR, f"{cls}_{inst}_{view}.pkl")
                if not os.path.exists(out_path):
                    jobs.append((cls, inst, view, _find_view(cid, inst, view), out_path))

    total = 160
    done0 = total - len(jobs)
    proj_min = (len(jobs) * 16.0 / 2.0) / 60.0
    print(f"M54 k=1 record builder: {done0}/{total} cached, {len(jobs)} to build "
          f"(workers=2, projected ~{proj_min:.1f} min / {proj_min/60:.2f} h)", flush=True)
    if not jobs:
        print("All 160 records ready!", flush=True)
        return

    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_build_one, j) for j in jobs]
        for fut in as_completed(futs):
            key, n_pl, dt = fut.result()
            done += 1
            if done % 10 == 0 or done == len(jobs):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-6)
                rem_min = (len(jobs) - done) / max(rate, 1e-6) / 60.0
                print(f"  [{done0 + done}/{total}] {key} ({n_pl} places, {dt:.1f}s) | "
                      f"elapsed={elapsed/60:.1f}m rem~{rem_min:.1f}m", flush=True)
    print(f"DONE: 160/160 records in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
