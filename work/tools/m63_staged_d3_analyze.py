"""M63-B / STAGE D -- D3 analysis: node counts per class before/after each arm.

Reads the 5 D3 arm files (BASELINE + D14/D18/D21/D23, query-graph-only, 16 distinct
DEV query graphs) and produces the node-counts-per-class comparison + the structural
delta vs BASELINE. Also states which arms move the kernel (require null recalibration).
"""
from __future__ import annotations
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARMS = ["BASELINE", "D14", "D18", "D21", "D23"]


def main() -> int:
    data = {}
    for a in ARMS:
        p = ROOT / "Topology" / ("m63_staged_d3_%s.json" % a)
        data[a] = json.load(open(p))["rows"]

    queries = [r["query"] for r in data["BASELINE"]]
    for a in ARMS:
        assert [r["query"] for r in data[a]] == queries, "query mismatch for %s" % a

    # per-class totals per arm
    classes = set()
    for a in ARMS:
        for r in data[a]:
            classes.update(r["rec"]["node_counts"].keys())
    classes = sorted(classes)
    totals = {a: {c: 0 for c in classes} for a in ARMS}
    for a in ARMS:
        for r in data[a]:
            for c, n in r["rec"]["node_counts"].items():
                totals[a][c] += n

    # per-query totals
    n_nodes_total = {a: sum(r["rec"]["n_nodes"] for r in data[a]) for a in ARMS}

    # structural delta vs BASELINE (per class)
    delta = {}
    for c in classes:
        delta[c] = {a: totals[a][c] - totals["BASELINE"][c] for a in ARMS if a != "BASELINE"}

    # which arms move the kernel (any class delta != 0)
    moves_kernel = {}
    for a in ["D14", "D18", "D21", "D23"]:
        moves_kernel[a] = any(v != 0 for v in delta_vals.values()) if (delta_vals := {c: totals[a][c] - totals["BASELINE"][c] for c in classes}) else False

    artifact = {
        "stage": "D-D3-nodecounts",
        "n_queries": len(queries),
        "clustering": "16 distinct DEV query graphs (query-graph-only; candidate-independent)",
        "n_nodes_total_per_arm": n_nodes_total,
        "node_counts_per_class_totals": {a: totals[a] for a in ARMS},
        "structural_delta_vs_baseline": delta,
        "moves_kernel": moves_kernel,
        "null_recalibration": {
            a: ("REQUIRED if shipped ON -- structural change" if moves_kernel[a]
                else "not required -- node structure unchanged (value-only change)")
            for a in ["D14", "D18", "D21", "D23"]},
    }
    out = ROOT / "Topology" / "m63_staged_d3_nodecounts.json"
    out.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")

    print("D3 node counts per class (totals over %d queries)" % len(queries))
    print("%-16s" % "class", "".join("%11s" % a for a in ARMS))
    for c in classes:
        print("%-16s" % c, "".join("%11d" % totals[a][c] for a in ARMS))
    print()
    print("n_nodes total:", n_nodes_total)
    print()
    print("moves kernel:", moves_kernel)
    for a in ["D14", "D18", "D21", "D23"]:
        print("  %s: %s" % (a, artifact["null_recalibration"][a]))
    print("\nArtifact written to", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
