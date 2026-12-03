"""M56 Part A: score fixed diagnostics plus 20 stratified CLOSE-D queries.

The six M54 matcher-rank failures and six old-arm top-1 controls retain the same fixed truth vs
impostor comparison. A second, seeded sample contains ten old-arm-correct and ten old-arm-wrong
CLOSE-D queries; each is reranked over its full M54 shortlist. Every new-objective candidate score
is emitted with node_query, node_stored, edge, and place terms to JSONL and stdout.

Run after ``Topology/m56_calibrate_null.py`` has written the frozen null profile.
"""
from __future__ import annotations

import gc
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

M54_CLOSE_C = ROOT / "Topology" / "m54_close_c_localise_results.json"
M54_SHORTLISTS = ROOT / "Topology" / "m54_k1_door_shortlists.json"
M54_SCORES = ROOT / "Topology" / "m54_read_k1_scores.jsonl"
OUT_JSON = ROOT / "Topology" / "m56_objective_rank_table.json"
OUT_MD = ROOT / "Topology" / "m56_objective_rank_table.md"
OUT_ROWS = ROOT / "Topology" / "m56_objective_score_terms.jsonl"
HEARTBEAT = ROOT / "Topology" / "m56_objective_compare_heartbeat.jsonl"
CLASS_DIR = {
    "apple": "1", "car": "2", "cow": "3", "cup": "4",
    "dog": "5", "horse": "6", "pear": "7", "tomato": "8",
}
FAILURES = ("pear/2", "pear/3", "dog/5", "tomato/1", "tomato/2", "car/2")
CONTROLS = ("apple/10", "car/6", "cow/9", "cup/1", "dog/3", "horse/2")
RANDOM_SEED = 20261204
RANDOM_QUERY_N = 10


def stored_zero_path(key: str) -> str:
    cls, inst = key.split("/", 1)
    root = ROOT / "data" / "ETH-80-master" / CLASS_DIR[cls] / inst
    paths = sorted(root.glob("*-000-000.png"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one stored 000-000 image for {key}, found {paths}")
    return str(paths[0])


def _old_data() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, str]]:
    close_c = json.loads(M54_CLOSE_C.read_text(encoding="utf-8"))
    failures = {str(r["query"]): r for r in close_c["rows"]
                if r.get("stage_lost") == "MATCHER_RANK"}
    if set(failures) != set(FAILURES):
        raise RuntimeError(f"M54 failure set differs from the registered six: {sorted(failures)}")
    short_data = json.loads(M54_SHORTLISTS.read_text(encoding="utf-8"))
    short_by_q = {str(r["query"]): r for r in short_data["rows"]}
    read_by_q: Dict[str, Dict[str, Any]] = {}
    with M54_SCORES.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if row.get("arm") == "REPAIRED":
                    read_by_q[str(row["query"])] = row
    return failures, read_by_q, {q: str(r["qpath"]) for q, r in short_by_q.items()}


def _fixed_cases(failures: Dict[str, Any], read_by_q: Dict[str, Any],
                 query_paths: Dict[str, str]) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for q in FAILURES:
        if q not in query_paths:
            raise RuntimeError(f"no CLOSE-D query path for failure {q}")
        old = failures[q]
        impostor = str(old["matcher_winner"])
        cases.append({
            "group": "old_failure", "query": q, "impostor": impostor,
            "old_truth": float(old["truth_matcher_score"]),
            "old_impostor": float(old["matcher_winner_score"]),
            "qpath": query_paths[q], "truth_path": stored_zero_path(q),
            "impostor_path": stored_zero_path(impostor),
            "old_source": "M54 CLOSE-C localization; pooled winner",
        })
    for q in CONTROLS:
        if q not in read_by_q or q not in query_paths:
            raise RuntimeError(f"old-pass control {q} has no completed CLOSE-D REPAIRED row")
        scores = {str(k): float(v) for k, v in read_by_q[q]["scores"].items()}
        if q not in scores:
            raise RuntimeError(f"control truth {q} is absent from its M54 S=8 shortlist")
        impostor, score = max(((k, v) for k, v in scores.items() if k != q),
                              key=lambda kv: (kv[1], kv[0]))
        if scores[q] <= score:
            raise RuntimeError(f"registered pass control {q} is not old-arm top-1")
        cases.append({
            "group": "old_pass_control", "query": q, "impostor": impostor,
            "old_truth": scores[q], "old_impostor": score,
            "qpath": query_paths[q], "truth_path": stored_zero_path(q),
            "impostor_path": stored_zero_path(impostor),
            "old_source": "M54 CLOSE-D REPAIRED S=8 scores; strongest pooled impostor",
        })
    return cases


def _random_queries(read_by_q: Dict[str, Any], query_paths: Dict[str, str],
                    fixed_queries: set) -> Tuple[List[Dict[str, Any]], List[str]]:
    old_correct: List[Dict[str, Any]] = []
    old_wrong: List[Dict[str, Any]] = []
    no_truth_in_shortlist: List[str] = []
    for q, row in sorted(read_by_q.items()):
        if q in fixed_queries or q not in query_paths:
            continue
        scores = {str(k): float(v) for k, v in row["scores"].items()}
        if q not in scores:
            # This query was lost before the matcher stage: there is no truth candidate to rerank.
            # Record it as an exclusion rather than pretending an eight-impostor list is a rank.
            no_truth_in_shortlist.append(q)
            continue
        if len(scores) != 8:
            raise RuntimeError(f"CLOSE-D row {q} must contain truth and 7 impostors; got {len(scores)}")
        truth = scores[q]
        strongest = max((v for k, v in scores.items() if k != q), default=float("-inf"))
        entry = {"query": q, "qpath": query_paths[q], "old_scores": scores,
                 "old_truth": truth, "old_top1": truth > strongest,
                 "old_margin": truth - strongest,
                 "candidates": sorted(scores)}
        (old_correct if entry["old_top1"] else old_wrong).append(entry)
    if len(old_correct) < RANDOM_QUERY_N or len(old_wrong) < RANDOM_QUERY_N:
        raise RuntimeError(f"not enough CLOSE-D queries in each old-arm stratum: "
                           f"correct={len(old_correct)}, wrong={len(old_wrong)}")
    rng = random.Random(RANDOM_SEED)
    chosen = rng.sample(old_correct, RANDOM_QUERY_N) + rng.sample(old_wrong, RANDOM_QUERY_N)
    chosen.sort(key=lambda r: (not r["old_top1"], r["query"]))
    for i, row in enumerate(chosen, 1):
        row["sample_seed"] = RANDOM_SEED
        row["sample_index"] = i
        row["group"] = "random_old_correct" if row["old_top1"] else "random_old_wrong"
    return chosen, sorted(no_truth_in_shortlist)


def _heartbeat(done: int, total: int, last_id: str) -> None:
    row = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
           "rows": int(done), "total_rows": int(total), "last_measurement_id": last_id}
    with HEARTBEAT.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
        fh.flush()


def _load_existing() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not OUT_ROWS.exists():
        return out
    with OUT_ROWS.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
                out[str(row["measurement_id"])] = row
            except (json.JSONDecodeError, KeyError):
                # A killed process can leave only the final line incomplete.
                continue
    return out


def _score_one(measurement_id: str, section: str, query: str, candidate: str,
               qpath: str, cpath: str) -> Dict[str, Any]:
    from matching import placement_frontend as FE
    result = FE.pair_details(qpath, cpath, weight=0.5)
    record = result.scorer_record
    if not isinstance(record, dict) or record.get("objective") != "chance_corrected":
        raise RuntimeError(f"pair {query} x {candidate} has no calibrated objective record")
    terms = record.get("terms", {})
    required = ("node_query", "node_stored", "edge", "place")
    missing = [key for key in required if key not in terms]
    if missing:
        raise RuntimeError(f"pair {query} x {candidate} lacks printed terms: {missing}")
    return {
        "measurement_id": measurement_id, "section": section,
        "query": query, "candidate": candidate,
        "score": float(result.score_shipped),
        "terms": {k: (None if terms[k] is None else float(terms[k])) for k in required},
        "measured_terms": list(record.get("measured_terms", ())),
        "n_mapped": int(record["node"]["n_mapped"]),
        "n_dropped_at_chance": int(record["node"]["n_dropped_at_chance"]),
        "node_null": dict(record["node"]["chance"]),
        "edge_mass_a": int(record["edge"]["mass_a"]),
        "edge_mass_b": int(record["edge"]["mass_b"]),
        "place_mass": (None if record.get("place") is None
                       else int(record["place"].get("mass", 0))),
    }


def _print_score(row: Dict[str, Any], done: int, total: int) -> None:
    t = row["terms"]
    fmt = lambda x: "NA" if x is None else f"{float(x):.6f}"
    print(f"[{done:03d}/{total:03d}] {row['section']:7s} query={row['query']:9s} "
          f"candidate={row['candidate']:9s} score={row['score']:.6f} "
          f"node_query={fmt(t['node_query'])} node_stored={fmt(t['node_stored'])} "
          f"edge={fmt(t['edge'])} place={fmt(t['place'])} "
          f"mapped={row['n_mapped']} dropped_at_null={row['n_dropped_at_chance']}",
          flush=True)


def _rank(values: Dict[str, float], truth: str) -> int:
    order = sorted(values, key=lambda k: (-values[k], k))
    return order.index(truth) + 1


def _term_pair(rows: Dict[str, Dict[str, Any]], q: str, first: str, second: str) -> Tuple[Any, Any]:
    return rows[f"fixed:{q}:truth"], rows[f"fixed:{q}:impostor"]


def main() -> int:
    from matching import placement_frontend as FE
    import parameters as P

    if not (ROOT / "matching" / "objective_node_null.json").is_file():
        raise RuntimeError("missing frozen null profile; run Topology/m56_calibrate_null.py first")
    failures, read_by_q, query_paths = _old_data()
    fixed = _fixed_cases(failures, read_by_q, query_paths)
    random_queries, random_excluded_no_truth = _random_queries(
        read_by_q, query_paths, set(FAILURES) | set(CONTROLS))
    tasks: List[Tuple[str, str, str, str, str, str]] = []
    for case in fixed:
        for role, gallery_key in (("truth", case["query"]), ("impostor", case["impostor"])):
            tasks.append((f"fixed:{case['query']}:{role}", "fixed", case["query"], gallery_key,
                          case["qpath"], stored_zero_path(gallery_key)))
    for query in random_queries:
        for candidate in query["candidates"]:
            tasks.append((f"random:{query['query']}:{candidate}", "random", query["query"],
                          candidate, query["qpath"], stored_zero_path(candidate)))
    total = len(tasks)
    results = _load_existing()
    done = 0
    old_state = {name: getattr(P, name, None) for name in
                 ("MATCH_OBJECTIVE", "PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN",
                  "PLACEMENT_DOOR_DENSE_WIRING")}
    try:
        P.MATCH_OBJECTIVE = "chance_corrected"
        P.PLACEMENT_DENSE_FIELD = True
        P.PLACEMENT_DENSE_JOIN = True
        P.PLACEMENT_DOOR_DENSE_WIRING = False
        with OUT_ROWS.open("a", encoding="utf-8") as fh:
            active_query: Optional[str] = None
            for task in tasks:
                measurement_id, section, query, candidate, qpath, cpath = task
                if query != active_query:
                    # Keep the query and up to three recent gallery cells hot across its candidate
                    # list. `placement_frontend.cell` enforces a four-cell bound and clears the
                    # side cache on eviction, so this reuses the expensive dense field/join without
                    # allowing memory to grow with the full comparison suite.
                    FE.clear_cells()
                    gc.collect()
                    active_query = query
                if measurement_id not in results:
                    row = _score_one(measurement_id, section, query, candidate, qpath, cpath)
                    results[measurement_id] = row
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
                    fh.flush()
                    done += 1
                    _print_score(row, len(results), total)
                    _heartbeat(len(results), total, measurement_id)
                else:
                    done += 1
    finally:
        for name, value in old_state.items():
            if value is None:
                try:
                    delattr(P, name)
                except AttributeError:
                    pass
            else:
                setattr(P, name, value)
        FE.clear_cells()
        gc.collect()

    fixed_out = []
    for case in fixed:
        q = case["query"]
        truth_row = results[f"fixed:{q}:truth"]
        imp_row = results[f"fixed:{q}:impostor"]
        new_wins = truth_row["score"] > imp_row["score"]
        row = {k: v for k, v in case.items() if not k.endswith("_path")}
        row.update({
            "old_truth_wins": bool(case["old_truth"] > case["old_impostor"]),
            "old_margin": float(case["old_truth"] - case["old_impostor"]),
            "new_truth": truth_row["score"], "new_impostor": imp_row["score"],
            "new_truth_wins": bool(new_wins),
            "new_margin": float(truth_row["score"] - imp_row["score"]),
            "new_truth_terms": truth_row["terms"],
            "new_impostor_terms": imp_row["terms"],
        })
        fixed_out.append(row)
        print(f"FIXED SUMMARY {q:9s}: old={'truth' if row['old_truth_wins'] else 'impostor'} "
              f"new={'truth' if new_wins else 'impostor'} margin={row['new_margin']:+.6f}",
              flush=True)

    random_out = []
    for query in random_queries:
        q = query["query"]
        scores = {candidate: float(results[f"random:{q}:{candidate}"]["score"])
                  for candidate in query["candidates"]}
        terms = {candidate: results[f"random:{q}:{candidate}"]["terms"]
                 for candidate in query["candidates"]}
        rank = _rank(scores, q)
        winner = sorted(scores, key=lambda k: (-scores[k], k))[0]
        random_margin = float(scores[q] - max(v for k, v in scores.items() if k != q))
        random_out.append({
            "query": q, "group": query["group"], "old_top1": bool(query["old_top1"]),
            "old_margin": float(query["old_margin"]), "old_scores": query["old_scores"],
            "new_top1": bool(random_margin > 0.0), "new_rank": rank, "new_winner": winner,
            "new_margin": random_margin,
            "new_scores": scores, "new_terms": terms,
            "qpath": query["qpath"], "sample_seed": RANDOM_SEED,
        })
        print(f"RANDOM SUMMARY {query['group']:18s} {q:9s}: old={'correct' if query['old_top1'] else 'wrong'} "
              f"new_top1={'truth' if random_out[-1]['new_top1'] else 'not-truth'} "
              f"rank={rank} winner={winner} margin={random_out[-1]['new_margin']:+.6f}",
              flush=True)

    old_fixed_wins = sum(bool(r["old_truth_wins"]) for r in fixed_out)
    new_fixed_wins = sum(bool(r["new_truth_wins"]) for r in fixed_out)
    old_random_wins = sum(bool(r["old_top1"]) for r in random_out)
    new_random_wins = sum(bool(r["new_top1"]) for r in random_out)
    old_total = old_fixed_wins + old_random_wins
    new_total = new_fixed_wins + new_random_wins
    payload = {
        "baseline": "M54 repaired plus FIX2, MATCH_OBJECTIVE=pooled_dice",
        "new_objective": "M56 chance_corrected with frozen unrelated-aligner null",
        "random_seed": RANDOM_SEED,
        "random_query_selection": "10 old-arm correct + 10 old-arm wrong from CLOSE-D REPAIRED; "
                                  "exclude the fixed six failures and six controls; require truth "
                                  "to be present in the eight-item M54 shortlist",
        "random_query_exclusions_truth_not_in_shortlist": random_excluded_no_truth,
        "top1_tie_rule": "score ties are not wins; displayed ranks break ties lexicographically",
        "fixed_comparison_scope": "six historical matcher-rank failures plus six old-arm controls; "
                                 "truth versus one preregistered impostor each",
        "random_comparison_scope": "full 8-candidate M54 shortlist per query",
        "comparison_rows": fixed_out,
        "random_queries": random_out,
        "summary": {
            "fixed_n": len(fixed_out), "fixed_old_truth_wins": old_fixed_wins,
            "fixed_new_truth_wins": new_fixed_wins,
            "random_n": len(random_out), "random_old_top1": old_random_wins,
            "random_new_top1": new_random_wins,
            "combined_n": len(fixed_out) + len(random_out),
            "combined_old_truth_wins": old_total, "combined_new_truth_wins": new_total,
            "strict_new_win": bool(new_total > old_total),
            "default_recommendation": ("chance_corrected" if new_total > old_total
                                       else "pooled_dice"),
        },
        "score_terms_jsonl": str(OUT_ROWS.relative_to(ROOT)),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# M56 Part A: calibrated objective comparison",
        "",
        "The first 12 rows repeat the fixed truth-versus-impostor diagnostic. The next 20 are a "
        "seeded, stratified sample of CLOSE-D REPAIRED queries (10 pooled-arm top-1 correct, 10 "
        "wrong), reranked across each full eight-item M54 shortlist. Detailed score terms for every "
        "candidate pair are printed during scoring and persisted in `m56_objective_score_terms.jsonl`.",
        "",
        "## Fixed six failures / six controls",
        "",
        "| Group | Query | Impostor | Old winner | New winner | New margin | Truth terms (query/stored/edge/place) | Impostor terms (query/stored/edge/place) |",
        "|---|---|---|:---:|:---:|---:|---|---|",
    ]
    for r in fixed_out:
        fmt = lambda t: ", ".join("NA" if t[k] is None else f"{t[k]:.4f}"
                                  for k in ("node_query", "node_stored", "edge", "place"))
        lines.append(f"| {r['group']} | {r['query']} | {r['impostor']} | "
                     f"{'truth' if r['old_truth_wins'] else 'impostor'} | "
                     f"{'truth' if r['new_truth_wins'] else 'impostor'} | {r['new_margin']:+.6f} | "
                     f"{fmt(r['new_truth_terms'])} | {fmt(r['new_impostor_terms'])} |")
    lines += ["", "## Twenty random CLOSE-D queries", "",
              "| Stratum | Query | Old top-1 | New rank | New winner | New truth margin |",
              "|---|---|:---:|---:|---|---:|"]
    for r in random_out:
        lines.append(f"| {r['group']} | {r['query']} | {'correct' if r['old_top1'] else 'wrong'} | "
                     f"{r['new_rank']} | {r['new_winner']} | {r['new_margin']:+.6f} |")
    lines += ["", "## Default decision", "",
              f"On the combined 32-query set, the old arm wins {old_total}/{len(fixed_out) + len(random_out)} "
              f"and the calibrated objective wins {new_total}/{len(fixed_out) + len(random_out)}. "
              f"The only permitted default by the strict-win rule is **{payload['summary']['default_recommendation']}**.",
              "", "Every individual comparison and its four terms are in `m56_objective_score_terms.jsonl`.",
              ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"FINAL old={old_total}/{len(fixed_out)+len(random_out)} new={new_total}/"
          f"{len(fixed_out)+len(random_out)} recommendation={payload['summary']['default_recommendation']}",
          flush=True)
    print(f"wrote {OUT_MD}, {OUT_JSON}, {OUT_ROWS}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
