"""M54 CLOSE-B — 13 audit cells under final config (M54_repaired_plus_FIX2, 7-axis mask).

apple/10 query 090-022 vs 13 stored 000-000 candidates.
PLACE_SIG OFF vs ON (PLACEMENT_PLACE_SIG=True, PLACEMENT_POOL_SEED=True, PLACEMENT_POOL_SEED_Z=3.0).
NOTE: PLACE_SIG's seed admission is REFUTED (F6(b)); delta=0.000000 with seed=[0,0] is INERTNESS,
NOT a neutral pass.
"""
from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from matching.placement_pool import PLACE_SIG_MATCHED_MASK
from Topology.m52_c1_pins_and_ablation import _audit_13_pairs, _score_pair, _mapping_diff

ROWS_JSONL = os.path.join(ROOT, "Topology", "m54_close_b_rows.jsonl")


def main() -> None:
    t0 = time.time()
    n_lic = sum(1 for x in PLACE_SIG_MATCHED_MASK if x)
    lic_idx = [i for i, x in enumerate(PLACE_SIG_MATCHED_MASK) if x]
    print("=" * 84)
    print(f"M54 CLOSE-B — 13 AUDIT CELLS (baseline=M54_repaired_plus_FIX2, mask={n_lic}/33: {lic_idx})")
    print("NOTE: PLACE_SIG seed admission is REFUTED (F6(b)); zero delta = INERTNESS, NOT a pass.")
    print("=" * 84)

    done = {}
    if os.path.exists(ROWS_JSONL):
        with open(ROWS_JSONL) as fh:
            for line in fh:
                if line.strip():
                    d = json.loads(line)
                    done[d["pair"]] = d

    rows = []
    for name, pa, pb, kind in _audit_13_pairs():
        if name in done:
            row = done[name]
            rows.append(row)
            print(
                f"  {row['pair']:30s} [{row['kind']:11s}] | OFF={row['off']:.6f} ON={row['on']:.6f} "
                f"d={row['delta']:+.6f} | seed=[{row['seed_a2b']},{row['seed_b2a']}] chg={row['n_changed']} (cached)",
                flush=True,
            )
            continue
        r_off = _score_pair(pa, pb, {})
        r_on = _score_pair(pa, pb, {"PLACEMENT_PLACE_SIG": True, "PLACEMENT_POOL_SEED": True})
        d = r_on["score"] - r_off["score"]
        chg = _mapping_diff(r_off["mapping"], r_on["mapping"])
        s_a2b = r_on.get("a2b", r_on.get("seed_a2b", 0))
        s_b2a = r_on.get("b2a", r_on.get("seed_b2a", 0))
        row = {
            "pair": name,
            "kind": kind,
            "off": r_off["score"],
            "on": r_on["score"],
            "delta": d,
            "seed_a2b": s_a2b,
            "seed_b2a": s_b2a,
            "n_changed": chg,
        }
        rows.append(row)
        with open(ROWS_JSONL, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(
            f"  {name:30s} [{kind:11s}] | OFF={r_off['score']:.6f} ON={r_on['score']:.6f} "
            f"d={d:+.6f} | seed=[{s_a2b},{s_b2a}] chg={chg}",
            flush=True,
        )

    t_off = next(r["off"] for r in rows if r["kind"] == "same-object")
    t_on = next(r["on"] for r in rows if r["kind"] == "same-object")
    false_rows = [r for r in rows if r["kind"] != "same-object"]
    f_off = sum(r["off"] for r in false_rows) / len(false_rows)
    f_on = sum(r["on"] for r in false_rows) / len(false_rows)
    m_off = t_off - f_off
    m_on = t_on - f_on
    max_abs_d = max(abs(r["delta"]) for r in rows)
    total_seeds = sum(r["seed_a2b"] + r["seed_b2a"] for r in rows)
    status = "INERT (seed=[0,0], delta=0.000000; PLACE_SIG F6(b) OFF)" if (total_seeds == 0 and max_abs_d == 0.0) else "ACTIVE"

    print("-" * 84)
    print(f"  Baseline : M54_repaired_plus_FIX2 (mask={n_lic}/33)")
    print(f"  Truth    : OFF={t_off:.6f} -> ON={t_on:.6f} (d={t_on - t_off:+.6f})")
    print(f"  False mn : OFF={f_off:.6f} -> ON={f_on:.6f} (d={f_on - f_off:+.6f})")
    print(f"  Margin   : OFF={m_off:+.6f} -> ON={m_on:+.6f} (d={m_on - m_off:+.6f})")
    print(f"  Seeds    : total={total_seeds}, max|delta|={max_abs_d:.6f}")
    print(f"  Verdict  : {status}")
    print(f"  Elapsed  : {time.time() - t0:.1f}s")

    out = {
        "baseline": "M54_repaired_plus_FIX2",
        "mask_indices": lic_idx,
        "rows": rows,
        "truth_off": t_off,
        "truth_on": t_on,
        "false_mean_off": f_off,
        "false_mean_on": f_on,
        "margin_off": m_off,
        "margin_on": m_on,
        "total_seeds": total_seeds,
        "max_abs_delta": max_abs_d,
        "status": status,
    }
    out_path = os.path.join(ROOT, "Topology", "m54_close_b_results.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
