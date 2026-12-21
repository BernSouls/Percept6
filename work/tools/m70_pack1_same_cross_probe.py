"""[M70 Pack 1 / M3] same>cross gate probe over all 7 GATE_OBJECTS.

Measures exactly what
``tests/test_m70_correspondence.py::test_same_beats_cross_on_fit_objects``
asserts: same-object (000-000 vs 090-022) combined_score must beat the
cross-object partner, for the 7 fit objects.  Run it against any checkout
of ``matching/m70/correspondence.py`` (the M3 diagnosis swaps in the
pristine ``051539f`` and the frozen ``v2.3-baseline`` ``a6f1429``
versions, then restores) and writes/prints a JSON record.

Usage:
  python work/tools/m70_pack1_same_cross_probe.py <out.json> [label]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import parameters as P                                            # noqa: E402
P.MATCH_M70_ENABLED = True

import m58_labels as LB                                           # noqa: E402
import m70_cache as MC                                            # noqa: E402
from matching.m70 import correspondence as CP                     # noqa: E402
from matching.m70 import placemap as PM                           # noqa: E402
from matching.m70.continuity import build_channel_geometries      # noqa: E402

CORPUS = str(ROOT / "data" / "ETH-80-master")
GATE_OBJECTS = ("apple/3", "cup/3", "dog/3", "horse/3", "pear/4",
                "tomato/3", "tomato/4")
CROSS_PARTNER = {"apple/3": "tomato/3", "cup/3": "dog/3", "dog/3": "cup/3",
                 "horse/3": "pear/4", "pear/4": "horse/3",
                 "tomato/3": "apple/3", "tomato/4": "pear/4"}


def main() -> int:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        ROOT / "work" / "cache" / "m70" / "pack1_probe_current.json"
    label = sys.argv[2] if len(sys.argv) > 2 else "current"
    t_build = time.time()
    maps, geoms = {}, {}
    for obj in GATE_OBJECTS:
        for view in ("000-000", "090-022"):
            path = LB.image_path(CORPUS, obj, view=view)
            key = "%s:%s" % (obj, view)
            try:                            # warm work/cache/m70 first
                pm, gm = MC.load_geoms(path, key, obj)
            except Exception:
                pm = PM.build_place_map(path, view_id=key, object_id=obj)
                gm = build_channel_geometries(pm, path)
            maps[key], geoms[key] = pm, gm
            print("loaded", key, flush=True)
    build_s = round(time.time() - t_build, 1)
    rows = {}
    for obj in GATE_OBJECTS:
        stored, query = "%s:000-000" % obj, "%s:090-022" % obj
        cross_obj = CROSS_PARTNER[obj]
        cross_q = "%s:090-022" % cross_obj
        rec = {"cross_obj": cross_obj}
        for tag, ka, kb in (("same", stored, query),
                            ("cross", stored, cross_q)):
            t0 = time.perf_counter()
            res = CP.match_pair(maps[ka], maps[kb],
                                geoms_a=geoms[ka], geoms_b=geoms[kb])
            rec[tag] = float(res["alignment"].combined_score)
            rec["%s_n" % tag] = int(res["n_matched"])
            rec["%s_s" % tag] = round(time.perf_counter() - t0, 3)
        rec["margin"] = rec["same"] - rec["cross"]
        rec["passes_same_gt_cross"] = bool(rec["same"] > rec["cross"])
        rec["passes_strict_0p01"] = bool(rec["margin"] > 0.01)
        rec["passes_cross_below_0p75"] = bool(rec["cross"] < 0.75)
        rows[obj] = rec
        print("%-9s same=%.6f cross=%.6f margin=%+.6f"
              % (obj, rec["same"], rec["cross"], rec["margin"]), flush=True)
    margins = [r["margin"] for r in rows.values()]
    out = {
        "label": label,
        "correspondence_head": _head(),
        "build_s": build_s,
        "rows": rows,
        "n_objects": len(rows),
        "same_gt_cross_all": all(r["passes_same_gt_cross"]
                                 for r in rows.values()),
        "strict_hits": sum(r["passes_strict_0p01"] for r in rows.values()),
        "mean_margin": sum(margins) / len(margins),
        "median_pair_s": sorted(
            [r["same_s"] for r in rows.values()]
            + [r["cross_s"] for r in rows.values()])[len(rows)],
        "test_gates": {"same_gt_cross_all": True, "strict_hits_ge": 6,
                       "mean_margin_gt": 0.02, "cross_lt": 0.75,
                       "median_pair_s_le": 2.0},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("wrote", out_path, flush=True)
    print("SUMMARY %s same_gt_cross_all=%s strict_hits=%d/7 "
          "mean_margin=%.6f"
          % (label, out["same_gt_cross_all"], out["strict_hits"],
             out["mean_margin"]), flush=True)
    return 0


def _head() -> str:
    import subprocess
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD",
             "--", "matching/m70/correspondence.py"],
            cwd=str(ROOT), text=True).strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
