"""M61 / STEP 5 -- does the correspondence layer now AFFECT the result?

Before the fix: 2979 rows seen, 2020 abstained (68%), seed changed, final score
0.4008778757913257 == the flag-off score exactly.

After the fix the mask reaches the refinement AND the prune, so the abstention can survive to
the scored mapping. Measured here on the same pinned pair, in a FRESH PROCESS per arm.
"""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
Q = 'data/ETH-80-master/1/1/apple1-035-045.png'
R = 'data/ETH-80-master/1/1/apple1-022-000.png'
CODE = '''import sys; sys.path.insert(0, %r)
import parameters as P
from matching import placement_frontend as FE, alignment as AL
FE.apply_recipe(); P.MATCH_CORRESPONDENCE = %r
AL.reset_correspondence_stats()
s = FE.pair_score(%r, %r)
print(repr((float(s), AL.correspondence_stats())))'''
out = {"pair": [Q, R], "arms": {}}
for on in (False, True):
    o = subprocess.run([sys.executable, "-c", CODE % (str(ROOT), on, Q, R)],
                       capture_output=True, text=True, cwd=str(ROOT))
    if o.returncode != 0:
        print("FAILED", on, o.stderr[-800:]); raise SystemExit(1)
    score, stats = eval(o.stdout.strip().splitlines()[-1])
    out["arms"]["on" if on else "off"] = {"score": score, "stats": stats}
    print("  %-3s score %.16f  stats %s" % ("ON" if on else "OFF", score, stats), flush=True)
a, b = out["arms"]["off"]["score"], out["arms"]["on"]["score"]
out["delta"] = b - a
out["moved"] = (b != a)
print("\n  delta %.6g  moved=%s" % (out["delta"], out["moved"]))
(ROOT/"Topology"/"m61_step5_probe.json").write_text(json.dumps(out, indent=1))
print("wrote Topology/m61_step5_probe.json")
