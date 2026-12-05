"""M60 PART 2b link 2 -- WHERE do the Orientation detections die?

D_raw comes from the settle loop. surround_suppress() thins it. The binder then
keeps what it links. This records all three counts for one view so the cut is
attributed to a stage instead of guessed.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import orchestration.pipeline as pl  # noqa: E402
from eth80_frontend import build_graph  # noqa: E402

REC = []
_orig_ss = pl.surround_suppress


def patched(dets, anchor_positions, modality, extraction_scale):
    out = _orig_ss(dets, anchor_positions, modality, extraction_scale)
    before = collections.Counter(d.k for d in dets)
    after = collections.Counter(d.k for d in out)
    REC.append({"stage": "surround_suppress",
                "Orientation_before": before.get("Orientation", 0),
                "Orientation_after": after.get("Orientation", 0),
                "total_before": len(dets), "total_after": len(out),
                "radius": pl.P.KAPPA_SURROUND_SUPPRESS * extraction_scale,
                "theta": pl.P.THETA_SURROUND_SUPPRESS})
    return out


pl.surround_suppress = patched


def main() -> int:
    p = ROOT / "data/ETH-80-master/3/1/cow1-000-000.png"
    g = build_graph(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8), "l2")
    print(json.dumps({"surround_suppress_calls": REC,
                      "v1_kept_Orientation": (g.det_counts or {}).get(
                          "v1_kept", {}).get("Orientation"),
                      "graph_Orientation": sum(
                          1 for v in g.sigs.values() if v[0] == "Orientation")},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
