"""M61 / STEP 4a -- per-kind AUC of the edge term, BEFORE any clique limiting.

For each edge kind, the credit that kind alone contributes to a pair is computed over the SAME
alignment the shipped score used (the DEV rows' mappings are not stored, so the aligner is run
once per pair and the mapping is then charged kind by kind -- one alignment, many charges, the
same commensurability rule STEP 5b used).

Reported per kind: the kind's share of the pair's edge credit and its within-query AUC on the DEV
gallery.  A kind whose AUC is at chance is mass that dilutes the kinds that carry identity; a kind
with high AUC is carrying identity.  Kinds are NEVER dropped for this -- it decides the 4c role
rule, which is written before it is applied.
"""
from __future__ import annotations

import json, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"


def main() -> int:
    sys.path.insert(0, str(ROOT / "Topology"))
    import guard
    import m58_labels as LB
    #: `guard.activate()` rebuilds sys.path and drops work/tools -- import harness modules first
    import m61_report as R
    guard.activate()
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching import joint_mcs as J

    dev_q = [q for q in LB.split_queries("dev")]
    print("per-kind AUC: %d queries x 8 candidates = %d pairs, ONE alignment each" %
          (len(dev_q), len(dev_q) * 8))
    print("  projected %.1f h at 40 s/pair", flush=True)
    rows, t0 = [], time.time()
    for qi, q in enumerate(dev_q, 1):
        qp = LB.image_path(CORPUS, q, view=LB.QUERY_VIEW)
        truth = LB.object_of(q)
        for c in LB.shortlist(q, 8):
            cp = LB.image_path(CORPUS, c, view="000-000")
            FE.apply_recipe()
            FE.clear_cells()
            qi_img, qg, _ = FE.cell(qp, "m22pair")
            ci_img, cg, _ = FE.cell(cp, "m22pair")
            a = PJ.places_only(qg.subgraph)
            b = PJ.places_only(cg.subgraph)
            res = J.joint_mcs(a, b, qg.sigs, cg.sigs, placement_images=(qi_img, ci_img))
            m = dict(res.mapping)
            #: charge the mapping KIND BY KIND with the same kernel the score uses
            by_kind = defaultdict(float)
            rev = {v: k for k, v in m.items()}
            for x, y, et in a.edges:
                u, v = m.get(x), m.get(y)
                if u is None or v is None:
                    continue
                credit = J.edge_pair_credit(a, b, x, y, u, v, et)
                if credit is not None:
                    by_kind[str(et)] += float(credit)
            rows.append({"query": q, "cand": c, "is_truth": c == truth,
                         "score": float(res.score_shipped),
                         "total_credit": float(sum(by_kind.values())),
                         "kinds": dict(by_kind),
                         "n_mapped": len(m)})
            FE.clear_cells()
        print("  [%d/%d] %s  %.0f s" % (qi, len(dev_q), q, time.time() - t0), flush=True)

    kinds = sorted({k for r in rows for k in r["kinds"]})
    report = {}
    for k in kinds:
        for r in rows:
            r.setdefault("_k", {})[k] = float(r["kinds"].get(k, 0.0))
        rep = R.summarise([{"query": r["query"], "cand": r["cand"], "is_truth": r["is_truth"],
                            "charge": {"variants": {"v": r["kinds"].get(k, 0.0)}}}
                           for r in rows], lambda rr: rr["charge"]["variants"]["v"], label=k)
        cred = sum(r["kinds"].get(k, 0.0) for r in rows)
        tot = sum(r["total_credit"] for r in rows)
        report[k] = {"auc_within": rep["auc_within"], "top1": rep["top1_rankable"],
                     "share_of_credit": (cred / tot) if tot else 0.0, "n_pairs_with": sum(
                         1 for r in rows if r["kinds"].get(k))}
    out = {"rows": rows, "per_kind": report, "sec": round(time.time() - t0, 1),
           "note": "mass: pre-4a. One alignment per pair, charged kind by kind."}
    (ROOT / "Topology" / "m61_step4a_kindauc.json").write_text(json.dumps(out, indent=1))
    print("\nper-kind (share of edge credit, within-query AUC):")
    for k, v in sorted(report.items(), key=lambda kv: -kv[1]["share_of_credit"]):
        print("  %-38s share %5.1f%%  AUC %s  pairs %d"
              % (k, 100 * v["share_of_credit"],
                 "-" if v["auc_within"] is None else "%.4f" % v["auc_within"],
                 v["n_pairs_with"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
