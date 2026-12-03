"""Place-term AUC from the stored rows, under both weightings, with a query-clustered CI.

Two estimators, both on the SAME rows:

  equal      the per-query AUC averaged over queries (what `m57_place_auc_bg.py --summary`
             reports);
  mass       the term's own combination -- `sum(mass_p * score_p) / sum(mass_p)` -- compares two
             objects whose place masses differ, so the DOCUMENTED term is the mass-weighted one,
             and the pairwise AUC below is computed on the mass-normalised credit
             (term * mass / mass_ref), i.e. on the total credit the term actually accumulates.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ROWS = ROOT / "Topology" / "m57_place_auc.jsonl"


def main() -> None:
    rows = [json.loads(l) for l in ROWS.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_q = {}
    for r in rows:
        by_q.setdefault(r["query"], {})[r["candidate"]] = r
    equal, massw, per_q = [], [], []
    for q, cands in sorted(by_q.items()):
        tr = cands.get(q)
        if tr is None or tr.get("place_term") is None:
            continue
        w = n = 0.0
        wm = nm = 0.0
        for c, row in cands.items():
            if c == q or row.get("place_term") is None:
                continue
            n += 1
            d = tr["place_term"] - row["place_term"]
            w += 1.0 if d > 0 else (0.5 if d == 0 else 0.0)
            nm += 1
            dm = (tr["place_term"] * tr.get("place_mass", 1)) - (row["place_term"]
                                                                 * row.get("place_mass", 1))
            wm += 1.0 if dm > 0 else (0.5 if dm == 0 else 0.0)
        if n:
            equal.append(w / n)
            massw.append(wm / nm)
            per_q.append((q, w / n, wm / nm, tr["place_term"], tr.get("place_mass")))
    for name, arr in (("equal", equal), ("mass", massw)):
        a = np.asarray(arr)
        rng = np.random.default_rng(42)
        bs = a[rng.integers(0, len(a), size=(4000, len(a)))].mean(axis=1)
        print(f"{name:6s} n={len(a)} AUC={a.mean():.4f} "
              f"CI95 [{np.percentile(bs, 2.5):.4f}, {np.percentile(bs, 97.5):.4f}]")
    print("\nper query: q, auc_equal, auc_mass, truth_term, truth_mass")
    for row in per_q:
        print("  %-9s %.3f %.3f %.4f %s" % row)


if __name__ == "__main__":
    main()
