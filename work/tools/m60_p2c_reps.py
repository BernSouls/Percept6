"""M60 PART 2b -- is orientation_representatives() still empty after the fix?"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import lenses.v2 as V2  # noqa: E402
from eth80_frontend import build_graph  # noqa: E402

CAP = []
_orig = V2.ContourLens.step


def patched(self, *a, **k):
    out = _orig(self, *a, **k)
    dets = a[5] if len(a) > 5 else (k.get("dets") or {})
    rate = V2.orientation_representatives(dets or {})
    CAP.append({
        "families": {kk: len((dets or {}).get(kk, []) or []) for kk in
                     ("Orientation", "OrientationPol")},
        "family_classes": [getattr(d.sigma, "class_", None)
                           for d in ((dets or {}).get("Orientation") or [])],
        "qlen": [len(d.sigma.quantized)
                 for d in ((dets or {}).get("Orientation") or [])],
        "n_reps": len(rate),
        "n_contour_out": len(out),
    })
    return out


V2.ContourLens.step = patched


def main() -> int:
    p = ROOT / "data/ETH-80-master/3/1/cow1-000-000.png"
    build_graph(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8), "p2cx")
    print(json.dumps({"family_classes": V2._ORIENTATION_FAMILY_CLASSES, "steps": CAP}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
