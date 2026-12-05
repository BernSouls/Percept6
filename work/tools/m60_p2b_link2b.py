"""M60 PART 2b link 2 -- v1_raw vs the lens return."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eth80_frontend import build_graph

p = ROOT / "data/ETH-80-master/3/1/cow1-000-000.png"
g = build_graph(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8), "l2b")
dc = g.det_counts or {}
print(json.dumps({"v1_raw": dc.get("v1_raw"), "v1_kept_Orientation": dc.get("v1_kept", {}).get("Orientation")}, indent=1))
