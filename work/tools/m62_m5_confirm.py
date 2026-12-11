"""M62 / M5 -- ONE CONFIRMATION READ on the CONFIRM pool.

32 CONFIRM objects x 3 bins (N/M/F) x 8 candidates = 768 pairs, on the STRATIFIED view plan
(Topology/m61_r2_views_confirm.json -- 8 distinct never-scored query views, M3). The FINAL CONFIG
is the one M4 ships: place wired (M62Harness) + the clique decision (K=6 if M4 ships it, else OFF).

The clique K is a CLI argument so the final config is set AFTER M4's ship/retire decision:
  --clique-k 0   baseline (clique OFF)
  --clique-k 6   clique K=6 distance-ranked (if M4 ships)

Output: Topology/m62_m5_confirm.json, written incrementally per 20 pairs so a kill loses only the
in-flight chunk. Each row carries the full config stamp.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "work" / "tools"))
CORPUS = ROOT / "data" / "ETH-80-master"
N_CAND = 8


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clique-k", type=int, default=0,
                    help="MATERIAL_CLIQUE_KNN_K for the final config (0=OFF, 6=ship if M4 ships)")
    ap.add_argument("--out", default="m62_m5_confirm.json")
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "Topology"))
    import guard
    guard.activate()
    sys.path.insert(0, str(ROOT / "work" / "tools"))
    import m58_labels as LB
    from m62_harness import M62Harness, config_block
    import parameters as P

    #: the stratified CONFIRM view plan (8 distinct query views, M3)
    plan = json.load(open(str(ROOT / "Topology" / "m61_r2_views_confirm.json")))
    #: (query, bin) -> (query_view, stored_label)
    vmap = {(r["query"], r["bin"]): (r["query_view"], r["stored_label"]) for r in plan["rows"]}
    split = json.load(open(str(ROOT / "Topology" / "m61_split.json")))
    objs = sorted(k for k, v in split["split"].items() if v == "confirm")

    pairs = []
    for q in objs:
        for name in ("N", "M", "F"):
            qv, label = vmap[(q, name)]
            for c in LB.shortlist(q, N_CAND):
                pairs.append({"query": q, "cand": c, "bin": name,
                              "query_view": qv, "stored_label": label,
                              "is_truth": LB.object_of(q) == LB.object_of(c)})
    print("M5 CONFIRM: %d pairs (32 objects x 3 bins x 8), clique K=%d, place wired"
          % (len(pairs), args.clique_k), flush=True)
    print("  projected ~14 h; chunks written every 20 pairs", flush=True)

    #: [D5] clique K is a harness-owned flag (snapshotted + restored), not a bare P mutation.
    #: [RESUMABLE] skip pairs already completed in a previous (killed) run.
    out_path = ROOT / "Topology" / args.out
    done_keys = set()
    prev_rows = []
    if out_path.exists():
        try:
            prev = json.load(open(out_path))
            for r in prev.get("rows", []):
                if "baseline" in r and "error" not in (r.get("baseline") or {}):
                    done_keys.add((r["query"], r["cand"], r["bin"]))
                    prev_rows.append(r)
            if done_keys:
                print("  RESUME: %d pairs already done, skipping them" % len(done_keys), flush=True)
        except Exception as e:
            print("  (could not read previous output: %s; starting fresh)" % e, flush=True)

    t0 = time.time()
    #: [D5] MERGE the prior valid rows so a resumed run does not wipe finished pairs.
    rows = list(prev_rows)
    for i, p in enumerate(pairs, 1):
        key = (p["query"], p["cand"], p["bin"])
        if key in done_keys:
            continue
        qp = LB.image_path(CORPUS, p["query"], view=p["query_view"])
        cp = LB.image_path(CORPUS, p["cand"], view=p["stored_label"])
        tb = time.time()
        # [D3] charge="off": the primary `score` is the UNCHARGED baseline; the objective still
        # records all four variants whenever abstentions exist. clique_k is harness-owned.
        h = M62Harness(matcher="on", charge="off", clique_k=args.clique_k)
        rec = h.score_pair(qp, cp)
        t = time.time() - tb
        row = {k: p[k] for k in ("query", "cand", "bin", "query_view", "stored_label", "is_truth")}
        row["baseline"] = rec
        row["t_s"] = round(t, 1)
        rows.append(row)
        if i % 20 == 0 or i == len(pairs):
            print("  [%d/%d] %-9s %-3s %5.0f s  score=%s"
                  % (i, len(pairs), p["query"], p["bin"], time.time() - t0,
                     rec.get("score_off")), flush=True)
            json.dump({"rows": rows, "sec": round(time.time() - t0, 1),
                       "clique_k": args.clique_k,
                       "config": config_block("on", "exclude", True, {})},
                      open(str(ROOT / "Topology" / args.out), "w"), indent=1)

    json.dump({"rows": rows, "sec": round(time.time() - t0, 1),
               "clique_k": args.clique_k,
               "config": config_block("on", "exclude", True, {}),
               "note": "M5 CONFIRM confirmation read: 768 pairs, stratified plan, final config"},
              open(str(ROOT / "Topology" / args.out), "w"), indent=1)
    print("\nwrote Topology/%s (%.0f s)" % (args.out, time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
