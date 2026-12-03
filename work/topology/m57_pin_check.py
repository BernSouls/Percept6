"""Reproduce the M55 pinned pair (pear/2 truth vs impostor) before trusting any arm.

M55 read `pear/2 (090-022) x pear/2 (000-000)` = 0.2908222593407983 and
`pear/2 (090-022) x pear/10 (000-000)` = 0.3269665984490881 under the M54 repaired defaults.
If the `m57_historical` arm does not reproduce them, the harness is not measuring the shipped
matcher and no after-fix number from it would mean anything.
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "work" / "topology"))
import m57_bench as B

PINS = (("pear/2", "pear/2", 0.2908222593407983), ("pear/2", "pear/10", 0.3269665984490881))

def main():
    for arm in ("m57_historical",):
        for q, c, want in PINS:
            t = time.time()
            got = B.score_pair(arm, B.query_path(q), B.stored_view_path(c))
            ok = abs(got - want) < 1e-12
            print(f"{arm:16s} {q} x {c:9s} got={got:.16f} want={want:.16f} {'MATCH' if ok else 'DIFF'} ({time.time()-t:.1f}s)", flush=True)
            if not ok:
                print(f"   delta = {got - want:+.6e}")
if __name__ == "__main__":
    main()
