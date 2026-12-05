"""M60 PART 2b/2c -- trace the Orientation detections from emission to the graph.

The gabor branch emits ~1700 Orientation detections on every DEV view, yet the
finished graph holds 0 on 7 of 8 views. This records, per class view, the class
histogram of what the lens RETURNS and what survives into the graph, plus the
one gate that filters them in between.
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

import lenses.base as LB  # noqa: E402
from eth80_frontend import build_graph  # noqa: E402

REC = []
_orig_g = LB.LensExecutor._run_orientation_gabor


def patched_gabor(self, S_t, obs, anchor_positions):
    out = _orig_g(self, S_t, obs, anchor_positions)
    hist = collections.Counter(getattr(d.sigma, "class_", None) for d in out)
    qlen = collections.Counter(len(d.sigma.quantized) for d in out)
    REC.append({"branch": "gabor", "n_out": len(out),
                "class_hist": dict(hist), "quantized_len_hist": dict(qlen)})
    return out


LB.LensExecutor._run_orientation_gabor = patched_gabor

REC_SEG = []
_orig_run_all = LB.LensExecutor.run_all


def main() -> int:
    rows = []
    for cls in "12345678":
        p = next((ROOT / "data/ETH-80-master" / cls / "1").glob("*-000-000.png"))
        REC.clear()
        g = build_graph(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8), "p2c2")
        c = collections.Counter(v[0] for v in g.sigs.values())
        rows.append({"class": cls, "view": p.name,
                     "graph_Orientation": c.get("Orientation", 0),
                     "lens_returns": REC[0] if REC else None})
        print(json.dumps(rows[-1]), flush=True)
    (ROOT / "work" / "p2c_orientation2.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
