#!/usr/bin/env python3
"""Read-only M70 v2.2 slot-occupancy audit.

Reports, per channel and per readout slot, the fraction of Places with a
non-zero value (occupancy) plus mean/std/min/max.  Never writes caches or
result JSONs and never reads CONFIRM.

With ETH-80 present at data/ETH-80-master (a real corpus directory), builds
PlaceMaps for the first objects/views and prints the report.  Without it,
the script exits with a clear message; tests call :func:`slot_report` on
synthetic maps.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np                                                # noqa: E402

CORPUS = ROOT / "data" / "ETH-80-master"
VIEWS = ("090-022", "000-000")


def slot_report(pms: Sequence[Any]) -> Dict[str, Any]:
    """Per-channel per-slot occupancy report over a sequence of PlaceMaps."""
    from matching.m70 import CHANNELS
    from matching.m70.contracts import READOUT_DIMS
    mats = {ch: [] for ch in CHANNELS}
    for pm in pms:
        for r in pm.readouts:
            for ch in CHANNELS:
                mats[ch].append(getattr(r, ch.lower()))
    out: Dict[str, Any] = {"n_places": len(mats[CHANNELS[0]]),
                           "n_views": len(pms), "channels": {}}
    for ch in CHANNELS:
        dim = READOUT_DIMS[ch]
        arr = (np.asarray(mats[ch], dtype=np.float64)
               if mats[ch] else np.zeros((0, dim)))
        slots: List[Dict[str, float]] = []
        for k in range(dim):
            col = arr[:, k] if arr.size else np.zeros(0)
            occ = float(np.mean(np.abs(col) > 1e-12)) if col.size else 0.0
            slots.append({
                "slot": k, "occupancy": occ,
                "mean": float(col.mean()) if col.size else 0.0,
                "std": float(col.std()) if col.size else 0.0,
                "min": float(col.min()) if col.size else 0.0,
                "max": float(col.max()) if col.size else 0.0,
                "constant": bool(col.size and float(np.ptp(col)) <= 1e-12),
            })
        out["channels"][ch] = {"dim": dim, "slots": slots}
    return out


def _corpus_objects(corpus: Path, limit: int) -> List[str]:
    manifest = ROOT / "Topology" / "m66_s6_fit_manifest.json"
    if manifest.is_file():
        try:
            objs = json.loads(manifest.read_text())["fit_objects"]
            return list(objs)[:max(int(limit), 0)]
        except Exception:
            pass
    found: List[str] = []
    for cls_dir in sorted(corpus.iterdir()) if corpus.is_dir() else []:
        if not cls_dir.is_dir():
            continue
        for inst in sorted(cls_dir.iterdir()):
            if inst.is_dir():
                found.append("%s/%s" % (cls_dir.name, inst.name))
            if len(found) >= limit:
                return found
    return found[:max(int(limit), 0)]


def main(argv: Sequence[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--limit-objects", type=int, default=4)
    ap.add_argument("--limit-views", type=int, default=2)
    ap.add_argument("--json", default=None,
                    help="optional output JSON path (default: stdout only)")
    args = ap.parse_args(list(argv))
    corpus = Path(args.corpus)
    if not (corpus / "1" / "3").is_dir():
        print("ETH-80 corpus not available at %s -- nothing to audit."
              % corpus)
        return 0
    import parameters as P
    if not bool(getattr(P, "MATCH_M70_ENABLED", False)):
        print("MATCH_M70_ENABLED is False -- set it to 1 for this audit.")
        return 2
    sys.path.insert(0, str(ROOT / "work" / "tools"))
    import m58_labels as LB
    from matching.m70 import placemap as PM
    objs = _corpus_objects(corpus, args.limit_objects)
    views = VIEWS[:max(int(args.limit_views), 1)]
    pms = []
    for obj in objs:
        for view in views:
            try:
                path = LB.image_path(str(corpus), obj, view=view)
            except FileNotFoundError:
                continue
            pms.append(PM.build_place_map(path,
                                          view_id="%s:%s" % (obj, view),
                                          object_id=obj))
    rep = slot_report(pms)
    for ch, block in rep["channels"].items():
        print("== %s (dim %d) ==" % (ch, block["dim"]))
        for s in block["slots"]:
            flag = " CONST" if s["constant"] else ""
            print("  %2d occ=%.3f mean=%+.4f sd=%.4f%s"
                  % (s["slot"], s["occupancy"], s["mean"], s["std"], flag))
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=1),
                                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
