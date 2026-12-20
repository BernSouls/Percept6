"""Compare several m70_dev_eval*.json arms in one table.

usage:
  python work/tools/m70_compare_arms.py\
      Topology/m70_dev_eval.json\
      Topology/m70_dev_eval_vsim.json\
      [--baseline Topology/m70_dev_eval.json]\
      [--out Topology/m70_arms.md]

Refuses arms that are not comparable: each must record alloff.off_refuses
== True, feature_source, dev16, stored_views, and identical suite query
keys.  ``delta_vs_gate`` / ``delta_vs_baseline`` are object-level paired
bootstraps (2000 resamples) over the per-query within-top3 AUC of the
primary scorer (``llr_soft`` when present, else the first non-gate scorer).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import numpy as np                                                # noqa: E402

PRIMARY = "llr_soft"


def _parse(argv):
    paths, baseline, out = [], None, None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--baseline" and i + 1 < len(argv):
            baseline = argv[i + 1]
            i += 2
            continue
        if a == "--out" and i + 1 < len(argv):
            out = argv[i + 1]
            i += 2
            continue
        if a.startswith("--"):
            i += 1
            continue
        paths.append(a)
        i += 1
    if len(paths) < 1:
        raise SystemExit("usage: m70_compare_arms.py eval1.json [eval2.json "
                         "...] [--baseline path] [--out path]")
    return paths, baseline, out


def _paired_ci(a, b, n_resample=2000, seed=20261217):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0 or a.size != b.size:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_resample, a.size))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"delta": round(float(a.mean() - b.mean()), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "n": int(a.size)}


def validate_arms(arms):
    """Raise ValueError if arms are missing provenance or not comparable."""
    if not arms:
        raise ValueError("no arms")
    ref = None
    for name, doc in arms:
        off = doc.get("alloff") or {}
        if off.get("off_refuses") is not True:
            raise ValueError("arm %s: alloff.off_refuses is not True"
                             % name)
        if "feature_source" not in doc:
            raise ValueError("arm %s: feature_source not recorded" % name)
        for k in ("dev16", "stored_views", "suites"):
            if k not in doc:
                raise ValueError("arm %s: missing provenance field %r"
                                 % (name, k))
        suites = doc["suites"]
        if not isinstance(suites, dict) or not suites:
            raise ValueError("arm %s: empty suites" % name)
        for sname, sdoc in suites.items():
            if not (sdoc or {}).get("query_keys"):
                raise ValueError("arm %s suite %r: query_keys missing"
                                 % (name, sname))
        sig = {
            "dev16": list(doc["dev16"]),
            "stored_views": list(doc["stored_views"]),
            "suites": {s: sorted(sd["query_keys"])
                       for s, sd in suites.items()},
        }
        if ref is None:
            ref = (name, sig)
        elif sig != ref[1]:
            raise ValueError("arm %s provenance differs from arm %s"
                             % (name, ref[0]))
    return True


def primary_for(doc):
    suites = doc["suites"]
    for sdoc in suites.values():
        pq = sdoc.get("per_query") or {}
        for rec in pq.values():
            if PRIMARY in rec:
                return PRIMARY
            cands = [k for k in rec if k != "gate"]
            if cands:
                return cands[0]
    return PRIMARY


def _w3_series(sdoc, scorer):
    pq = sdoc.get("per_query") or {}
    keys = sorted(pq)
    vals, ok = [], True
    for k in keys:
        rec = pq[k].get(scorer)
        if rec is None or rec.get("w3") is None:
            ok = False
            break
        vals.append(float(rec["w3"]))
    return vals if ok else None


def build_rows(arms, baseline=None):
    """Return (rows, primary_name, baseline_name)."""
    validate_arms(arms)
    base_idx = None
    if baseline is not None:
        base_name = Path(baseline).stem
        for i, (name, _d) in enumerate(arms):
            if name == base_name:
                base_idx = i
                break
        if base_idx is None:
            raise ValueError("--baseline %r is not among the arms" % baseline)
    rows = []
    for i, (name, doc) in enumerate(arms):
        primary = primary_for(doc)
        for sname in sorted(doc["suites"]):
            sd = doc["suites"][sname]
            dg = None
            w3 = _w3_series(sd, primary)
            w3g = _w3_series(sd, "gate")
            if w3 is not None and w3g is not None:
                dg = _paired_ci(w3, w3g)
            db = None
            if base_idx is not None and base_idx != i:
                bdoc = arms[base_idx][1]
                bsd = bdoc["suites"].get(sname) or {}
                bprim = primary_for(bdoc)
                w3b = _w3_series(bsd, bprim)
                if w3 is not None and w3b is not None and \
                        len(w3) == len(w3b):
                    db = _paired_ci(w3, w3b)
            rt = sd.get("runtime") or {}
            st = sd.get("scorers_table") or {}
            prim_st = st.get(primary) or {}
            cg_st = st.get("coarse_gate") or st.get("gate") or {}
            rows.append({
                "arm": name, "suite": sname, "primary": primary,
                "top1": sd.get("top1"), "top3": sd.get("top3"),
                "class_top1": prim_st.get("class_top1",
                                          sd.get("class_top1")),
                "w3_auc": sd.get("within_top3_auc"),
                "full_auc": sd.get("auc_full_reference"),
                "coarse_gate_top1": cg_st.get("top1"),
                "coarse_gate_w3_auc": cg_st.get("within_top3_auc"),
                "delta_vs_gate": dg["delta"] if dg else None,
                "delta_vs_baseline": db["delta"] if db else None,
                "delta_vs_gate_ci95": dg.get("ci95") if dg else None,
                "delta_vs_baseline_ci95": db.get("ci95") if db else None,
                "mean_vote_conflict": sd.get("mean_vote_conflict"),
                "mean_co_present_frac": sd.get("mean_co_present_frac"),
                "mean_matched_pair_count": sd.get(
                    "mean_matched_pair_count"),
                "mean_coverage": sd.get("mean_coverage"),
                "mean_assignment_efficiency": sd.get(
                    "mean_assignment_efficiency"),
                "mean_in_gate_frac": sd.get("mean_in_gate_frac"),
                "runtime_s": rt.get("total_s"),
            })
    return rows


def _fmt(v, spec="%.4f"):
    return "-" if v is None else (spec % v if isinstance(v, (int, float))
                                  else str(v))


def _fmt_ci(ci):
    """[v2.2] 'lo,hi' rendering of a 95% CI pair; '-' when absent."""
    if not ci or len(ci) != 2:
        return "-"
    return "%+.4f,%+.4f" % (float(ci[0]), float(ci[1]))


def to_markdown(rows):
    hdr = ("| arm | suite | top1 | top3 | w3_auc | full_auc | "
           "delta_vs_gate | delta_vs_gate_ci95 | delta_vs_baseline | "
           "delta_vs_baseline_ci95 | mean_vote_conflict | "
           "mean_co_present_frac | runtime_s | class_top1 | "
           "coarse_gate_top1 | coarse_gate_w3_auc | mean_matched_pair_count | "
           "mean_coverage | mean_assignment_efficiency | mean_in_gate_frac |")
    sep = "|" + "---|" * 20
    lines = [hdr, sep]
    for r in rows:
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | "
            "%s | %s | %s | %s | %s | %s | %s | %s |"
            % (r["arm"], r["suite"], _fmt(r["top1"], "%d"),
               _fmt(r["top3"], "%d"), _fmt(r["w3_auc"]),
               _fmt(r["full_auc"]),
               _fmt(r["delta_vs_gate"], "%+.4f"),
               _fmt_ci(r.get("delta_vs_gate_ci95")),
               _fmt(r["delta_vs_baseline"], "%+.4f"),
               _fmt_ci(r.get("delta_vs_baseline_ci95")),
               _fmt(r["mean_vote_conflict"]),
               _fmt(r["mean_co_present_frac"]),
               _fmt(r["runtime_s"], "%.1f"),
               _fmt(r.get("class_top1"), "%d"),
               _fmt(r.get("coarse_gate_top1"), "%d"),
               _fmt(r.get("coarse_gate_w3_auc")),
               _fmt(r.get("mean_matched_pair_count")),
               _fmt(r.get("mean_coverage")),
               _fmt(r.get("mean_assignment_efficiency")),
               _fmt(r.get("mean_in_gate_frac"))))
    return "\n".join(lines) + "\n"


def main() -> int:
    paths, baseline, out = _parse(sys.argv[1:])
    arms = []
    for p in paths:
        path = Path(p)
        if not path.is_absolute():
            path = Path.cwd() / path
        doc = json.loads(path.read_text())
        arms.append((path.stem, doc))
    try:
        rows = build_rows(arms, baseline=baseline)
    except ValueError as e:
        raise SystemExit("compare_arms: %s" % (e,))
    md = to_markdown(rows)
    print(md)
    print("note: table scores use the primary calibrated scorer (llr_soft); "
          "for raw vsim_combined vs gate read each arm's scorers_table / "
          "deltas_vs_gate directly.")
    if out:
        op = Path(out)
        if not op.is_absolute():
            op = ROOT / op
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(md, encoding="utf-8")
        print("wrote", op, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
