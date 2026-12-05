"""M60 PART 2b -- where does the time go now that segments feed Contour/Junction?"""
from __future__ import annotations

import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eth80_frontend import build_graph  # noqa: E402


def main() -> int:
    p = str(ROOT / "data/ETH-80-master/4/1/cup1-000-000.png")
    img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
    pr = cProfile.Profile()
    t0 = time.time()
    pr.enable()
    g = build_graph(img, "p2bprof")
    pr.disable()
    el = time.time() - t0
    print("elapsed %.1f s  nodes=%d" % (el, len(g.sigs)), flush=True)
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(25)
    print(s.getvalue()[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
