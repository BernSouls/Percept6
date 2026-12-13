"""M64-A A5/D14: instrument `_el is None` hits on the 16 real DEV query graphs.

D14 (ORIENTATION_ELONG_ABSENT_EMIT) only matters if `obs.get_elongation(u)`
returns None for some node that reaches the orientation-gabor peak code. If the
count is zero on the 16 real DEV query graphs, the arm is dead code: the flag
never fires, so D14 is NOT-A-BUG and the flag should be marked dead.

Method: monkeypatch Observation_2D.get_elongation to count None returns, then
build the 16 DEV query graphs through the SAME path the harness uses
(FE.cell -> placement_cache.get_or_build), so the orientation extraction that
produces the peaks actually runs. The counter records every None return, which
is the exact condition the D14 branch tests.
"""

import json
import os
import sys
import time

sys.path.insert(0, "/home/user/Percept6")
sys.path.insert(0, "/home/user/Percept6/Topology")

import guard  # noqa: E402

guard.activate()
sys.path.insert(0, "/home/user/Percept6/work/tools")

from work.tools import m62_harness as _MH  # noqa: E402  (import for path setup)
from m64_a1_retime import DEV_OBJS, CORPUS  # noqa: E402
import m58_labels as LB  # noqa: E402

QUERY_VIEW = LB.QUERY_VIEW

import perception.observation_2d as OB2  # noqa: E402
from matching import placement_frontend as FE  # noqa: E402


def main():
    none_count = 0
    calls = 0
    d14_site_calls = 0
    d14_site_none = 0
    orig = OB2.Observation2D.get_elongation

    def counting(self, u):
        nonlocal none_count, calls, d14_site_calls, d14_site_none
        calls += 1
        #: only the D14 branch (lenses/base.py _run_orientation_gabor) matters;
        #: tag calls made from that function by checking the caller's frame.
        import sys as _sys
        is_d14 = False
        try:
            fr = _sys._getframe(1)
            for _ in range(3):
                if fr.f_code.co_name == "_run_orientation_gabor":
                    is_d14 = True
                    break
                fr = fr.f_back
                if fr is None:
                    break
        except Exception:
            pass
        if is_d14:
            d14_site_calls += 1
        r = orig(self, u)
        if r is None:
            none_count += 1
            if is_d14:
                d14_site_none += 1
        return r

    OB2.Observation2D.get_elongation = counting

    #: force a FRESH graph build so the orientation extraction actually runs;
    #: a warm disk cache would skip it and report zero calls.
    os.environ["PLACEMENT_GRAPH_CACHE"] = "/tmp/m64_a14_fresh_cache"
    import matching.placement_cache as GC
    GC.CACHE_DIR = "/tmp/m64_a14_fresh_cache"
    os.makedirs(GC.CACHE_DIR, exist_ok=True)
    FE.clear_cells()

    FE.apply_recipe()
    per_obj = []
    try:
        for obj in DEV_OBJS:
            qpath = LB.image_path(CORPUS, obj, view=QUERY_VIEW)
            t0 = time.time()
            _img, qg, _side = FE.cell(qpath, "m64a14")
            n_nodes = len(getattr(qg, "entity_indices", []) or [])
            per_obj.append({"query": obj, "n_entity": n_nodes,
                            "sec": round(time.time() - t0, 1)})
            print("  %-9s nodes=%-5d %.1fs" % (obj, n_nodes, time.time() - t0),
                  flush=True)
    finally:
        OB2.Observation2D.get_elongation = orig
        try:
            FE.clear_cells()
        except Exception:
            pass

    out = {
        "d14_elong_none_hits_total": none_count,
        "d14_site_calls": d14_site_calls,
        "d14_site_none_hits": d14_site_none,
        "get_elongation_calls_total": calls,
        "per_object": per_obj,
        "n_objects": len(per_obj),
        "verdict": "NOT-A-BUG" if d14_site_none == 0
                   else "FIRES (%d hits at D14 site) -- arm is live" % d14_site_none,
    }
    path = "/home/user/Percept6/Topology/m64_a5_d14_instrument.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print("\nD14 site `_el is None` hits: %d over %d D14-site get_elongation calls"
          " (total calls %d, total None %d)"
          % (d14_site_none, d14_site_calls, calls, none_count))
    print("VERDICT:", out["verdict"])


if __name__ == "__main__":
    main()
