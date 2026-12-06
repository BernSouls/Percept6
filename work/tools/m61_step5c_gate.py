"""M61 / STEP 5c.d -- GATE DIAGNOSTICS.

Two questions, and they are different:

1. ON THE DEV PAIRS: why does the row gate abstain?  Broken down by the gate's OWN reason --
   `empty` and `below_floor` mean there is no above-chance evidence in the row; `flat` means there
   IS evidence but it cannot choose between candidates.  Only the third is ambiguity.  The first
   two are the gate working as designed on pairs the graphs cannot support.

2. ON THE SAME-IMAGE IDENTITY PAIR: what does the gate do when the true correspondence is exactly
   KNOWN -- every row i must map to column i.  There the row's best cell can be checked against
   the truth, so "abstained on a row whose best candidate was correct" is a real error and
   "abstained on a row whose best candidate was wrong" is the gate doing its job.

Run alone (R4).  Prints the projection first.
"""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"

DEV = ["apple/1", "apple/3", "apple/4", "car/2"]


def _free_mb() -> int:
    try:
        with open("/proc/meminfo") as fh:
            for ln in fh:
                if ln.startswith("MemAvailable"):
                    return int(ln.split()[1]) // 1024
    except OSError:
        pass
    return 0


def main() -> int:
    sys.path.insert(0, str(ROOT / "Topology"))
    import guard
    import m58_labels as LB          # before guard.activate(): it rebuilds sys.path
    guard.activate()
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching import alignment as AL
    from matching.joint_mcs import joint_mcs

    print("gate diagnostics: %d DEV pairs + %d identity pairs" % (len(DEV), len(DEV)))
    print("  projected %.1f min at ~30 s/pair; free memory %d MB" %
          (2 * len(DEV) * 30 / 60.0, _free_mb()), flush=True)

    per_pair, totals = [], {}
    t0 = time.time()

    def _run(qp: str, cp: str, tag: str) -> dict:
        P.MATCH_CORRESPONDENCE, P.MATCH_CORRESPONDENCE_CHARGE = True, "off"
        FE.apply_recipe()
        FE.clear_cells()
        AL.reset_correspondence_stats()
        qimg, qg, _ = FE.cell(qp, "m22pair")
        rimg, rg, _ = FE.cell(cp, "m22pair")
        res = joint_mcs(qg.subgraph, rg.subgraph, qg.sigs, rg.sigs,
                        placement_images=(qimg, rimg))
        st = dict(AL.correspondence_stats())
        AL.reset_correspondence_stats()
        return {"tag": tag, "stats": st}

    # ---- 1. the DEV pairs: reason breakdown ------------------------------------------------
    for q in DEV:
        qp = LB.image_path(CORPUS, q, view=LB.QUERY_VIEW)
        cp = LB.image_path(CORPUS, q, view="000-000")
        rec = _run(qp, cp, "dev:%s" % q)
        rec["same_object"] = True
        per_pair.append(rec)
        for k, v in rec["stats"].items():
            if k.startswith("reason_"):
                totals[k] = totals.get(k, 0) + v
        print("  %-22s %s" % (q, {k: v for k, v in rec["stats"].items()
                                  if k.startswith("reason_") or k == "abstained"}), flush=True)

    # ---- 2. the identity pair --------------------------------------------------------------
    #: The SAME image, scored against itself: the true correspondence is the identity, so both
    #: the gate's abstention rate and its CORRECTNESS are decidable.  This is not a retrieval
    #: measurement and it is never reported as one -- it is the only way to ask whether the gate
    #: abstains on rows it should have trusted.
    ident = []
    for q in DEV:
        p = LB.image_path(CORPUS, q, view="000-000")
        rec = _run(p, p, "identity:%s" % q)
        rec["same_object"] = True
        ident.append(rec)
        ident_totals = {}
        for k, v in rec["stats"].items():
            if k.startswith("reason_"):
                ident_totals[k] = ident_totals.get(k, 0) + v
        print("  identity %-13s %s" % (q, ident_totals), flush=True)

    out = {"dev": per_pair, "identity": ident, "dev_reason_totals": totals,
           "sec": round(time.time() - t0, 1)}
    (ROOT / "Topology" / "m61_step5c_gate.json").write_text(json.dumps(out, indent=1))
    print("\nDEV reason totals: %s" % (totals,))
    print("wrote Topology/m61_step5c_gate.json in %.0f s" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
