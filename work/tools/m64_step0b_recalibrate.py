"""M64 / STEP 0B -- one resumable chunk of the M58 node-null recalibration (Phase 2R, 1-step).

The calibration itself lives in `Topology/m58_calibrate_null.py` (seeded 36-pair plan over the
16 reserved reference objects, atomic checkpoint every `--batch-size` pairs, `--resume` guarded by
plan/flag/kernel digests).  This driver exists so every invocation is ONE bounded chunk (default
8 pairs) that can be followed by a commit; it also skips the work when the stored profile already
carries the current digest for that view.

  python work/tools/m64_step0b_recalibrate.py --view places --pairs 8
  python work/tools/m64_step0b_recalibrate.py --view joined --pairs 8
  python work/tools/m64_step0b_recalibrate.py --view joined --verify   # full-plan reproduction
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CAL = ROOT / "Topology" / "m58_calibrate_null.py"
OUT = {"places": ROOT / "matching" / "objective_node_null_m58.json",
       "joined": ROOT / "matching" / "objective_node_null_m58_joined.json"}


def _progress(view: str) -> Path:
    return ROOT / "Topology" / "results" / ("m58_null_progress_%s_phase2r.json" % view)


def _current_digests(view: str):
    """(flag_digest, kernel_digest) under the exact switches the calibrator sets for `view`."""
    import parameters as P
    from matching import placement_frontend as FE
    from Topology import m58_calibrate_null as C
    dense = view == "joined"
    P.PLACEMENT_DENSE_FIELD = dense
    P.PLACEMENT_DENSE_JOIN = dense
    P.PLACEMENT_DOOR_DENSE_WIRING = False
    P.MATCH_OBJECTIVE = "pooled_dice"
    P.PLACEMENT_MATCHER_ENABLED = False
    P.PLACEMENT_SCORE_EVIDENCE = False
    P.PLACEMENT_NODE_COLOUR = True
    P.PLACEMENT_NODE_COLOUR_LAM_L = 0.0
    P.CHROMATIC_OPPONENT_COLOR_CONSTANCY = True
    P.POLARITY_RICH_FIELD_UNIFIED = True
    P.EDGE_SURFACE_GROUPING_POST_TIER3 = True
    P.RECURRENT_GROUPING_ENABLED = False
    FE.apply_recipe()
    return C.flag_digest(), C.kernel_digest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", choices=("places", "joined"), required=True)
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()

    flag = ["--phase2r"] + (["--dense"] if a.view == "joined" else [])
    if a.verify:
        cmd = [sys.executable, str(CAL), *flag, "--verify", "--batch-size", "8"]
        print("RUN", " ".join(cmd), flush=True)
        return subprocess.run(cmd, cwd=str(ROOT)).returncode

    prog = _progress(a.view)
    if not prog.exists():
        fd, kd = _current_digests(a.view)
        out = OUT[a.view]
        if out.exists():
            prof = json.loads(out.read_text(encoding="utf-8"))
            if prof.get("flag_digest") == fd and prof.get("kernel_digest") == kd:
                print("FRESH: %s already matches digest %s" % (out.name, fd[:12]), flush=True)
                return 0
    cmd = [sys.executable, str(CAL), *flag, "--batch-size", str(a.pairs),
           "--max-pairs", str(a.pairs)]
    if prog.exists():
        cmd.append("--resume")
    print("RUN", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(ROOT))
    if r.returncode != 0:
        return r.returncode
    if prog.exists():
        st = json.loads(prog.read_text(encoding="utf-8"))
        print("PROGRESS %d/36 pairs" % len(st.get("pairs", [])), flush=True)
    elif OUT[a.view].exists():
        print("WRITTEN", OUT[a.view].name, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
