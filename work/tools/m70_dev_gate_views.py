"""[M70 / audit 2E] realistic multi-angle DEV pre-gate recall.

The first DEV gate (Topology/m70_dev_gate.json) queried only view 090-022
against a 2-view library.  Item 7 actually runs query view 066-063 (m65
protocol) against the 4 STORED_VIEWS library, and m61_r2_views_dev uses a
per-object query view (066-063/066-153/035-045/035-135).  This measures the
honest pre-gate ceiling on DEV for both query sets, using the shipped
default path (fit32-frozen constants, stage-2 chamfer at 64 candidates,
all-query-places, temperature-weighted features).

Writes Topology/m70_dev_gate_views.json.  DEV only -- never CONFIRM.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import numpy as np                                               # noqa: E402

import parameters as P                                           # noqa: E402
P.MATCH_M70_ENABLED = True

import m58_labels as LB                                          # noqa: E402
import m70_cache as MC                                           # noqa: E402
from matching.m70 import retrieval as RT                         # noqa: E402

CORPUS = str(ROOT / "data" / "ETH-80-master")
STORED_VIEWS = ("000-000", "045-000", "066-117", "066-243")
M65_QUERY = "066-063"


def dev16() -> list:
    src = (ROOT / "work" / "tools" / "m64_phase2r_recurrent_probe.py").read_text()
    m = re.search(r"DEV_OBJECTS = \[(.*?)\]", src, re.S)
    return json.loads("[" + m.group(1).replace("'", '"') + "]")


def rank_object(top: np.ndarray, objs: list, truth: str) -> int:
    """1-based rank of the truth object (best stored view) in best-first top."""
    for r, j in enumerate(top, 1):
        if objs[int(j) % len(objs)] == truth:
            return r
    return None


def run(queries: list, cand_pms: list, objs: list) -> dict:
    ranks = {}
    t0 = time.time()
    for obj, view in queries:
        qpm = MC.load_map(LB.image_path(CORPUS, obj, view=view),
                          "%s:%s" % (obj, view), obj)
        top, scores = RT.coarse_gate(qpm, cand_pms, top_m=3)
        assert scores.shape == (len(cand_pms),)        # [audit 2B] alignment
        ranks["%s@%s" % (obj, view)] = rank_object(top, objs, obj)
    vals = [v for v in ranks.values() if v is not None]
    return {
        "ranks": ranks,
        "n": len(queries),
        "top3": sum(v <= 3 for v in vals),
        "top1": sum(v == 1 for v in vals),
        "p50": float(np.median(vals)) if vals else None,
        "mean": float(np.mean(vals)) if vals else None,
        "misses": sorted(k for k, v in ranks.items() if v is None or v > 3),
        "seconds": round(time.time() - t0, 1),
    }


def main() -> int:
    dev = dev16()
    #: realistic Item-7 stored library: 4 STORED_VIEWS x dev16 = 64 cands
    stored = {v: [] for v in STORED_VIEWS}
    for obj in dev:
        for view in STORED_VIEWS:
            stored[view].append(MC.load_map(
                LB.image_path(CORPUS, obj, view=view), "%s:%s" % (obj, view), obj))
    cand_pms = [p for v in STORED_VIEWS for p in stored[v]]
    assert len(cand_pms) == 64

    m65_queries = [(obj, M65_QUERY) for obj in dev]
    out = {
        "protocol": ("dev16 x 4 STORED_VIEWS (000-000,045-000,066-117,066-243) "
                     "= 64 candidates; shipped default coarse_gate "
                     "(fit32-frozen constants, stage-2 only at 64 cands, "
                     "kq=None all places, temperature-weighted features)"),
        "stored_views": list(STORED_VIEWS),
        "m65_protocol_query": run(m65_queries, cand_pms, dev),
    }
    #: m61 per-object multi-angle query views
    m61 = json.load(open(ROOT / "Topology" / "m61_r2_views_dev.json"))
    seen, m61_queries = set(), []
    for row in m61["rows"]:
        key = (row["query"], row["query_view"])
        if row["query"] in set(dev) and key not in seen:
            m61_queries.append(key)
            seen.add(key)
    out["m61_multiview_query"] = run(m61_queries, cand_pms, dev)

    dst = ROOT / "Topology" / "m70_dev_gate_views.json"
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2))
    os.replace(tmp, dst)
    for k in ("m65_protocol_query", "m61_multiview_query"):
        r = out[k]
        print("%s: top3 %d/%d top1 %d p50=%s mean=%.2f misses=%s (%.0fs)"
              % (k, r["top3"], r["n"], r["top1"], r["p50"], r["mean"],
                 r["misses"], r["seconds"]), flush=True)
    print("wrote", dst, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
