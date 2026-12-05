"""M60 PART 2b/2c -- WHY does the Orientation lens emit on only 1 of 8 views?

Runs the orientation step path on each DEV class view and records every gate that
can empty it, so the answer is measured rather than guessed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import lenses.base as LB  # noqa: E402
from eth80_frontend import build_graph  # noqa: E402

REC = []
_orig_gabor = LB.LensExecutor._run_orientation_gabor


def patched_gabor(self, S_t, obs, anchor_positions):
    out = _orig_gabor(self, S_t, obs, anchor_positions)
    REC.append({"branch": "gabor", "n_in": len(list(S_t.entity_indices)),
                "n_out": len(out)})
    return out


LB.LensExecutor._run_orientation_gabor = patched_gabor


def main() -> int:
    rows = []
    for cls in "12345678":
        p = next((ROOT / "data/ETH-80-master" / cls / "1").glob("*-000-000.png"))
        g = build_graph(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8), "p2c")
        cls_counts = {}
        for v in g.sigs.values():
            cls_counts[v[0]] = cls_counts.get(v[0], 0) + 1
        rows.append({"class": cls, "view": p.name,
                     "Orientation": cls_counts.get("Orientation", 0),
                     "OrientationPol": cls_counts.get("OrientationPol", 0),
                     "Contour": cls_counts.get("Contour", 0),
                     "Junction": cls_counts.get("Junction", 0),
                     "CurveComplex": cls_counts.get("CurveComplex", 0),
                     "skipped": list(g.skipped_lenses or [])})
        print(json.dumps(rows[-1]), flush=True)
    print("\nORIENTATION BRANCH RECORDS:", json.dumps(REC[:20], indent=1))
    (ROOT / "work" / "p2c_orientation.json").write_text(
        json.dumps({"rows": rows, "branch_records": REC}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
