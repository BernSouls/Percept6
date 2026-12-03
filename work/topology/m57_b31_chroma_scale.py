"""M57 / B3.1 -- THE CHROMATIC CHANNEL SCALING, MEASURED.

The claim to test: `perception/observation_2d.py` divided the opponent planes by 255 a SECOND
time, although `perception.filters.opponent_channels` already returns them on [0, 1]
(`r - g` and `b - 0.5(r+g)` on an encoded image in [0, 1], so both lie in [-1, 1] and typically
in [-0.5, 0.5]).  A second division makes every chromatic response 255x smaller than the
luminance response it is compared with, so the chromatic oriented bank can contribute almost
nothing (`complex_ = max(complex_, rg_c)` can never fire) and the chromatic channels' Gabor
energy is three orders of magnitude below the luminance channel's.

MEASUREMENT.  For every one of a fixed 12-image sample, build the same Gabor bank twice -- once on
the adapted luminance plane and once on each opponent plane -- and report the energy ratio
sum(|response|) of rg and by against lum.  Then report the `CHROMATIC_ORIENTED_BANK` winning
fraction, which is what actually decides whether the chromatic bank contributes.

Run:  .venv/bin/python work/topology/m57_b31_chroma_scale.py [--write]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from topo_paths import query_path  # noqa: E402
import topo_paths as _tp  # noqa: E402

from perception.filters import luminance_adapt, opponent_channels
from perception.filters import GaborBank, compute_responses


def _load(path: str) -> np.ndarray:
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return a


def channel_energies(rgb: np.ndarray, divide: float) -> dict:
    opp = opponent_channels(rgb)
    lum = luminance_adapt(opp[..., 0])
    h, w = lum.shape
    from perception.observation_2d import _front_end_scale
    scale = _front_end_scale(h, w)
    bank = GaborBank.build_default(scale)
    lum_r = compute_responses(bank, lum)
    rg_r = compute_responses(bank, np.asarray(opp[..., 1], dtype=np.float32) / divide)
    by_r = compute_responses(bank, np.asarray(opp[..., 2], dtype=np.float32) / divide)
    e_lum = float(np.abs(lum_r["complex"]).sum())
    e_rg = float(np.abs(rg_r["complex"]).sum())
    e_by = float(np.abs(by_r["complex"]).sum())
    # the share of pixels where the chromatic magnitude beats the luminance magnitude
    win_rg = float((rg_r["complex"] > lum_r["complex"]).mean())
    win_by = float((by_r["complex"] > lum_r["complex"]).mean())
    return {"lum": e_lum, "rg": e_rg, "by": e_by,
            "rg_over_lum": e_rg / max(e_lum, 1e-12),
            "by_over_lum": e_by / max(e_lum, 1e-12),
            "win_rg": win_rg, "win_by": win_by}


def _sample():
    from topo_paths import query_path  # local import; keeps this script standalone
    keys = ("apple/1", "car/3", "cow/5", "cup/2", "dog/7", "horse/4",
            "pear/2", "tomato/1", "pear/3", "car/10", "dog/5", "tomato/6")
    return [(k, query_path(k)) for k in keys]


def main() -> None:
    rows = []
    for key, p in _sample():
        rgb = _load(str(p))
        before = channel_energies(rgb, 255.0)      # the historical /255
        after = channel_energies(rgb, 1.0)         # the repaired read
        rows.append({"image": key, "before_255": before, "after_repair": after})
        print(f"{key:10s} before rg/lum={before['rg_over_lum']:.3e} by/lum={before['by_over_lum']:.3e} "
              f"| after rg/lum={after['rg_over_lum']:.3f} by/lum={after['by_over_lum']:.3f} "
              f"| win_rg {before['win_rg']:.4f}->{after['win_rg']:.4f}", flush=True)
    import statistics as st
    b_rg = st.median([r["before_255"]["rg_over_lum"] for r in rows])
    a_rg = st.median([r["after_repair"]["rg_over_lum"] for r in rows])
    b_by = st.median([r["before_255"]["by_over_lum"] for r in rows])
    a_by = st.median([r["after_repair"]["by_over_lum"] for r in rows])
    b_w = st.median([r["before_255"]["win_rg"] for r in rows])
    a_w = st.median([r["after_repair"]["win_rg"] for r in rows])
    print(f"\nMEDIAN rg/lum {b_rg:.3e} -> {a_rg:.3f}  (x{a_rg / max(b_rg,1e-30):.0f})")
    print(f"MEDIAN by/lum {b_by:.3e} -> {a_by:.3f}  (x{a_by / max(b_by,1e-30):.0f})")
    print(f"MEDIAN chromatic win share {b_w:.6f} -> {a_w:.4f}")
    out = {"sample": rows,
           "median": {"before_rg_over_lum": b_rg, "after_rg_over_lum": a_rg,
                      "before_by_over_lum": b_by, "after_by_over_lum": a_by,
                      "before_win": b_w, "after_win": a_w},
           "acceptance": "rg/by Gabor energy within 10x of luminance after the repair"}
    out["passes_10x"] = bool(0.1 <= a_rg <= 10.0 and 0.1 <= a_by <= 10.0)
    if "--write" in sys.argv:
        path = ROOT / "Topology" / "m57_b31_chroma_scale.json"
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {path}")
    print("PASSES 10x:", out["passes_10x"])


if __name__ == "__main__":
    main()
