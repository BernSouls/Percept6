"""[F3 audit] Ablate F2/F3 toggles on white via the live runner.

Monkeypatches figure.figure.FigureConfig with a subclass applying
toggle overrides (the runner imports it at call time), and/or
contracts._text params for F2. Reports mask_frac at white targets.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import contracts._text as P
import figure.figure as FF
import inspect_channels as IC

REAL_CFG = FF.FigureConfig


def patched(over):
    class CfgPatched(REAL_CFG):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            for k, v in over.items():
                object.__setattr__(self, k, v)
    return CfgPatched


def run_white(over_cfg, over_p, label):
    FF.FigureConfig = patched(over_cfg) if over_cfg else REAL_CFG
    saved = {}
    for k, v in over_p.items():
        saved[k] = getattr(P, k, None)
        setattr(P, k, v)
    # interior_field module cache keyed by fingerprint: param
    # changes alter the fingerprint, but the _CACHE may still hold
    # entries under old keys -- keys differ, so safe.
    try:
        frames = IC.load_frames(
            str(ROOT / "zds_32c2f85789855cc883a8483279c75f99.mp4"))
        caps, _v, _r = IC.run_capture(
            "white", frames, [15, 30], f"/tmp/f3abl_{label}")
    finally:
        FF.FigureConfig = REAL_CFG
        for k, v in saved.items():
            if v is None:
                if hasattr(P, k):
                    delattr(P, k)
            else:
                setattr(P, k, v)
    out = {}
    for t in (15, 30):
        fr = caps[t].get("figure_region")
        out[t] = None if fr is None else float(np.asarray(fr["mask"]).mean())
    print(f"{label:24s} white t15={out[15]} t30={out[30]}", flush=True)
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    F3LEG = dict(proto_eroded=False, depth_nb_4conn=False,
                 depth_reset_grounded=False, dispute_border_cap=7.0,
                 dispute_wall_gate=False)
    F2OFF = dict(INTERIOR_FLOOR_LOCAL=0.0, INTERIOR_DS_PCTILE=100.0,
                 INTERIOR_TEXRIDGE_CHROMA=False)
    variants = {
        "allnew": ({}, {}),
        "f3legacy": (F3LEG, {}),
        "f2off": ({}, F2OFF),
        "walloff": (dict(dispute_wall_gate=False), {}),
        "depthoff": (dict(depth_nb_4conn=False,
                          depth_reset_grounded=False), {}),
        "protoff": (dict(proto_eroded=False), {}),
        "border7": (dict(dispute_border_cap=7.0), {}),
    }
    if which == "all":
        for label in ("allnew", "f3legacy", "f2off", "walloff",
                      "depthoff", "protoff", "border7"):
            oc, op = variants[label]
            run_white(oc, op, label)
    else:
        oc, op = variants[which]
        run_white(oc, op, which)
