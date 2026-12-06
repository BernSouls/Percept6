"""M61 / STEP 5b -- does an abstaining row stay in the mapping at ZERO CREDIT, or is it DELETED?

`matching/correspondence.py` docstring, verbatim: "A row that abstains leaves its nodes in the
mapping at ZERO credit, so their placement still votes; it does not delete them and it does not
rescale anything."

The STEP 5 fix zeroes the abstaining ROW of the grid.  If the aligner then drops those nodes
from the mapping, the fix has changed semantics (deletion) instead of restoring credit.  This
measures the mapping SIZE and the abstained-node SURVIVAL in both arms.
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
rec = {}
_orig_a, _orig_s = AL._assign, AL._assign_sparse
def _wrap_a(matrix, *a, **k):
    m = _orig_a(matrix, *a, **k); rec.setdefault("assign", []).append(len(m)); return m
def _wrap_s(matrix, *a, **k):
    m = _orig_s(matrix, *a, **k); rec.setdefault("sparse", []).append(len(m)); return m
AL._assign, AL._assign_sparse = _wrap_a, _wrap_s
AL.reset_correspondence_stats()
s = FE.pair_score(%r, %r)
print(repr((float(s), dict(rec), AL.correspondence_stats())))'''
out = {"pair": [Q, R]}
for on in (False, True):
    o = subprocess.run([sys.executable, "-c", CODE % (str(ROOT), on, Q, R)],
                       capture_output=True, text=True, cwd=str(ROOT))
    if o.returncode != 0:
        print("FAILED", on, o.stderr[-900:]); raise SystemExit(1)
    score, rec, stats = eval(o.stdout.strip().splitlines()[-1])
    out["on" if on else "off"] = {"score": score, "mapping_sizes": rec, "stats": stats}
    print("  %-3s score %.16f sizes %s" % ("ON" if on else "OFF", score, rec), flush=True)
a, b = out["off"], out["on"]
print("\n  final mapping size  OFF=%s  ON=%s" % (a["mapping_sizes"].get("sparse", a["mapping_sizes"].get("assign")),
                                                  b["mapping_sizes"].get("sparse", b["mapping_sizes"].get("assign"))))
(ROOT/"Topology"/"m61_step5_nodes.json").write_text(json.dumps(out, indent=1))
print("wrote Topology/m61_step5_nodes.json")
