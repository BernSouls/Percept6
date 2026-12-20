"""[M70 audit] DEV diagnostic -- cached match_pair scores, one table.

Caches the 384 (32 queries x 3 gate-selected objects x 4 stored views)
match_pair raw score dicts to work/cache/m70/diag/ once, then (re)builds
every comparison from cache alone:

  * coarse gate alone            (is matching + LLR beating the gate?)
  * raw match_pair scores        (node / edge / combined / per-channel)
  * Item-6 LLR curves            (node, edge, node+edge fused -- GEOM
                                  excluded from fused, kept as its own row)
  * pooling                      (soft_pool tau=0.25 vs max vs mean)
  * every top-1 miss             (truth vs winner: gate, raw, LLR)

Metrics per row: top-1, within_top3_auc (AUC among the gate-selected
objects -- the honest number; full AUC at gate_top_m=3 has a 0.9333
random baseline and is reported only as reference), misses.

usage:
  python work/tools/m70_dev_diag.py            # build cache + analyse
  python work/tools/m70_dev_diag.py --analyse  # from cache only

Writes Topology/m70_dev_diag.json.  DEV only (m65 + m61) -- never CONFIRM.
No tuning: measurement only.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import numpy as np                                                # noqa: E402

import parameters as P                                            # noqa: E402
P.MATCH_M70_ENABLED = True

import m58_labels as LB                                           # noqa: E402
import m70_cache as MC                                            # noqa: E402
import m70_dev_eval as DE                                         # noqa: E402
from m70_dev_eval import (CORPUS, M65_QUERY, STORED_VIEWS,        # noqa: E402
                          dev16, query_sets)
import m70_llr_fit as FIT                                         # noqa: E402
from matching.m70 import CHANNELS, calibration as CAL             # noqa: E402
from matching.m70 import correspondence as CP                     # noqa: E402
from matching.m70 import digests as MG                            # noqa: E402
from matching.m70 import retrieval as RT                          # noqa: E402

DEFAULT_CACHE_DIR = ROOT / "work" / "cache" / "m70" / "diag"
DEFAULT_PROFILE = ROOT / "Topology" / "m70_llr_profile.json"
DEFAULT_OUT = ROOT / "Topology" / "m70_dev_diag.json"
CACHE_DIR = DEFAULT_CACHE_DIR
PROFILE = DEFAULT_PROFILE
OUT = DEFAULT_OUT
#: [v2 Batch1] ablation config / vsim / feature source (set by _configure)
CFG = dict(FIT.ABLATION_DEFAULTS)
VSIM = None
FEATURE_SOURCE = "raw_node_topology"
CACHE_V = 3


def _configure(argv):
    """Parse ablation flags + --llr-profile + --out; hash non-default cache
    dirs and validate vsim mode/profile pairing."""
    global CFG, VSIM, FEATURE_SOURCE, PROFILE, OUT, CACHE_DIR
    CFG = FIT.parse_ablation(argv)
    if CFG["vsim_mode"] != "fixed" and not CFG["vsim_profile"]:
        raise SystemExit("--vsim-mode %s requires --vsim-profile <path>"
                         % CFG["vsim_mode"])
    if CFG.get("vsim_profile"):
        vp = Path(CFG["vsim_profile"])
        CFG["vsim_profile"] = str(vp if vp.is_absolute() else ROOT / vp)
    for i, a in enumerate(argv):
        if a == "--llr-profile" and i + 1 < len(argv):
            p = Path(argv[i + 1])
            PROFILE = p if p.is_absolute() else ROOT / p
    OUT = FIT.parse_out(argv, default=DEFAULT_OUT)
    VSIM = FIT.load_vsim(CFG)
    FEATURE_SOURCE = DE.active_feature_source(VSIM, CFG["vsim_mode"])
    is_default = (json.loads(FIT.ablation_key(CFG, CFG.get("vsim_profile")))
                  == {k: bool(v) if k == "vsim_profile" else v
                      for k, v in FIT.ABLATION_DEFAULTS.items()})
    if is_default:
        CACHE_DIR = DEFAULT_CACHE_DIR
    else:
        import hashlib
        key = (FIT.ablation_key(CFG, CFG.get("vsim_profile"))
               + "|" + FEATURE_SOURCE)
        h = hashlib.sha1(key.encode()).hexdigest()[:10]
        CACHE_DIR = (ROOT / "work" / "cache" / "m70"
                     / ("diag_%s" % h))
    print("diag: profile=%s feature_source=%s cache=%s ablation=%s"
          % (PROFILE, FEATURE_SOURCE, CACHE_DIR.name,
             json.dumps(CFG, sort_keys=True)), flush=True)
GEOM = CAL.GEOM_CHANNEL
RANDOM = {"top1_in_top3": 1.0 / 3.0, "within_top3_auc": 0.5,
          "auc_full_at_gate3": 0.9333, "top1_full": 5.33 / 16.0}


def _slug(obj, view):
    return "%s_%s" % (obj.replace("/", "_"), view)


def cand_specs(dev):
    """[M7] explicit (object, stored_view) spec per candidate slot.

    cand_pms is built view-major (for v in STORED_VIEWS for o in dev), so
    slot j maps to specs[j] -- replacing the fragile dev[j % len(dev)] and
    vi*n+index(o) arithmetic.
    """
    return [(o, sv) for sv in STORED_VIEWS for o in dev]


# ----------------------------------------------------------------- cache build
def build_cache():
    dev = dev16()
    n_obj = len(dev)
    stored = {v: [] for v in STORED_VIEWS}
    for o in dev:
        for v in STORED_VIEWS:
            stored[v].append(MC.load_map(
                LB.image_path(CORPUS, o, view=v), "%s:%s" % (o, v), o))
    cand_pms = [p for v in STORED_VIEWS for p in stored[v]]
    assert len(cand_pms) == 64
    specs = cand_specs(dev)
    assert all(pm.object_id == o and pm.view_id == "%s:%s" % (o, sv)
               for pm, (o, sv) in zip(cand_pms, specs))   #: [M7 identity]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t_build = 0.0
    for suite, queries in query_sets(dev).items():
        for obj, view in queries:
            cpath = CACHE_DIR / (_slug(obj, view) + ".json")
            code_digest = MG.m70_code_digest()
            if cpath.exists():
                try:
                    old_payload = json.loads(cpath.read_text())
                    #: [v2 Batch1] cache is reusable ONLY when the full
                    #: m70_code_digest matches and the cache version is 3;
                    #: old-code scores are never silently reused.
                    if (old_payload.get("cache_v") == CACHE_V
                            and old_payload.get("code_digest") == code_digest
                            and old_payload.get("feature_source")
                            == FEATURE_SOURCE):
                        continue
                except Exception:
                    pass
            t0 = time.time()
            qkey = "%s@%s" % (obj, view)
            qpm = FIT.load_map(LB.image_path(CORPUS, obj, view=view), qkey,
                               obj, CFG)
            top, gscores = RT.coarse_gate(qpm, cand_pms, top_m=len(cand_pms))
            gate_order, seen = [], set()
            for j in top:
                o = specs[int(j)][0]                    #: [M7] explicit
                if o not in seen:
                    gate_order.append(o)
                    seen.add(o)
            for o in dev:
                if o not in seen:
                    gate_order.append(o)
            selected = gate_order[:3]
            _, ga = FIT.load_geoms(LB.image_path(CORPUS, obj, view=view),
                                   qkey, obj, CFG)
            pairs = {}
            for o in selected:
                for sv in STORED_VIEWS:
                    cp = FIT.load_map(LB.image_path(CORPUS, o, view=sv),
                                      "%s:%s" % (o, sv), o, CFG)
                    _, gb = FIT.load_geoms(LB.image_path(CORPUS, o, view=sv),
                                           "%s:%s" % (o, sv), o, CFG)
                    kw = FIT.match_cfg(CFG, VSIM)
                    res = CP.match_pair(qpm, cp, geoms_a=ga, geoms_b=gb,
                                        **kw)
                    #: [P0-6] ablation variants on the SAME pair:
                    #: (b) geometry+typed-first selection (real re-run --
                    #: the chosen pairs differ), (c) coverage reported
                    #: separately -- DERIVED from the shipped scores, not
                    #: re-run: separate-mode by_channel = blended (no
                    #: *coverage), so combined_sep = combined_mult /
                    #: coverage (the STRUCT_FLOOR damp factor cancels;
                    #: coverage > 0 whenever pairs is non-empty).  Saves
                    #: a third of the match_pair runtime.
                    res_b = CP.match_pair(qpm, cp, geoms_a=ga, geoms_b=gb,
                                          selection="geom_first", **kw)
                    sc0 = res["scores"]
                    cov0 = float(sc0["coverage"])
                    if cov0 > 0.0:
                        cov_sep = {
                            "combined": float(sc0["combined"]) / cov0,
                            "by_channel": {ch: float(v) / cov0 for ch, v
                                           in sc0["by_channel"].items()},
                            "coverage": cov0,
                            "coverage_mode": "separate",
                            "derived": "multiply scores / coverage",
                        }
                    else:                       #: empty pairs: both are 0
                        cov_sep = {"combined": 0.0,
                                   "by_channel": {ch: 0.0
                                                  for ch in sc0["by_channel"]},
                                   "coverage": 0.0,
                                   "coverage_mode": "separate",
                                   "derived": "coverage=0"}
                    pairs["%s|%s" % (o, sv)] = {
                        "scores": sc0,
                        "alt": {"geom_first": res_b["scores"],
                                "cov_sep": cov_sep},
                        "global_scale": list(res["global_scale"]),
                        "seconds": round(float(res["seconds"]), 3)}
            payload = {"cache_v": CACHE_V, "code_digest": code_digest,
                       "feature_source": FEATURE_SOURCE,
                       "suite": suite, "query": [obj, view],
                       "gate": [float(x) for x in gscores],
                       "gate_order": gate_order, "selected": selected,
                       "pairs": pairs}
            tmp = cpath.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, default=float))
            os.replace(tmp, cpath)
            t_build += time.time() - t0
            print("  cached %s (%.0fs)" % (qkey, time.time() - t0), flush=True)
    print("cache build: %.0fs total; files=%d" % (t_build,
          len(list(CACHE_DIR.glob('*.json')))), flush=True)


def load_query_cache(cpath, code_digest, feature_source=None):
    """Load one cached diag query JSON and REFUSE it unless cache_v, the
    full m70_code_digest and the feature_source match exactly."""
    rec = json.loads(Path(cpath).read_text())
    if feature_source is None:
        feature_source = FEATURE_SOURCE
    if (rec.get("cache_v") != CACHE_V
            or rec.get("code_digest") != code_digest
            or rec.get("feature_source") != feature_source):
        raise SystemExit(
            "diag cache %s is stale (cache_v/code_digest/feature_source "
            "mismatch) -- rerun m70_dev_diag.py without --analyse"
            % (cpath,))
    return rec


def load_suite(suite, dev):
    rows = []
    code_digest = MG.m70_code_digest()
    for obj, view in query_sets(dev)[suite]:
        cpath = CACHE_DIR / (_slug(obj, view) + ".json")
        rows.append(load_query_cache(cpath, code_digest))
    return rows


# ------------------------------------------------------------------- scorers
def _llr(key, v, curves):
    return curves[key].score(v)


def _feat(s, rel, ch):
    """Node/edge feature for LLR scoring: vsim outputs when vsim is active,
    otherwise the raw fixed-kernel values."""
    if (CFG["vsim_mode"] != "fixed" and "vsim_node_mod" in s
            and "vsim_edge" in s):
        return float(s["vsim_node_mod" if rel == "node" else "vsim_edge"][ch])
    return float(s["node" if rel == "node" else "topology"][ch])


def scorer_functions(curves):
    """name -> (object_scores, pool_label) for one query's cached pairs."""
    def views_of(rec, o):
        return [rec["pairs"]["%s|%s" % (o, sv)] for sv in STORED_VIEWS]

    def raw_view(p, kind, ch=None):
        s = p["scores"]
        if kind == "combined":
            return float(s["combined"])
        if kind == "node":
            return float(np.mean([s["node"][c] for c in CHANNELS]))
        if kind == "edge":
            return float(np.mean([s["topology"][c] for c in CHANNELS]))
        if kind == "bych":
            return float(s["by_channel"][ch])
        raise KeyError(kind)

    def llr_view(p, kind, ch=None):
        s = p["scores"]
        sx, sy = p["global_scale"]
        if kind == "node":
            return float(np.mean([_llr(CAL.curve_key(c, "node"),
                                       _feat(s, "node", c), curves)
                                  for c in CHANNELS]))
        if kind == "edge":
            return float(np.mean([_llr(CAL.curve_key(c, "edge"),
                                       _feat(s, "edge", c), curves)
                                  for c in CHANNELS]))
        if kind == "fused":                       # GEOM excluded
            return float(np.mean(
                [_llr(CAL.curve_key(c, "node"), _feat(s, "node", c), curves)
                 + _llr(CAL.curve_key(c, "edge"), _feat(s, "edge", c), curves)
                 for c in CHANNELS]))
        if kind == "ch":
            return (_llr(CAL.curve_key(ch, "node"), _feat(s, "node", ch),
                         curves)
                    + _llr(CAL.curve_key(ch, "edge"), _feat(s, "edge", ch),
                           curves))
        if kind == "geom":
            #: [GEOM polarity] raw diagnostic; v2.3 profiles omit the curve
            g = 1.0 - min(1.0, abs(np.log(sx / sy)) / np.log(2.0))
            kg = CAL.curve_key(GEOM, "geom")
            if kg not in curves:
                return float(g)
            return _llr(kg, g, curves)
        raise KeyError(kind)

    def make(pool, fn):
        def score(rec, o):
            vals = [fn(p) for p in views_of(rec, o)]
            if pool == "soft":
                #: [M12] soft-max LOG-SUM-EXP pooling (tau-temperature),
                #: NOT a statistical summed LLR
                return float(RT.soft_pool(vals))
            if pool == "max":
                return float(np.max(vals))
            if pool == "mean":
                return float(np.mean(vals))
            if pool == "sum":
                #: [M12] unnormalised sum over the4 stored views (labeled)
                return float(np.sum(vals))
            raise KeyError(pool)
        return score

    def alt_raw(which):
        def view(p):
            return float(p["alt"][which]["combined"])
        return view

    def gate_score(rec, o):
        specs = cand_specs(dev_cache)                   #: [M7] explicit
        idxs = [specs.index((o, sv)) for sv in STORED_VIEWS]
        return float(max(rec["gate"][i] for i in idxs))

    out = {"gate": gate_score}
    for name, (kind, ch) in {
            "raw_combined": ("combined", None),
            "raw_node": ("node", None),
            "raw_edge": ("edge", None),
            "llr_node": ("l-node", None),
            "llr_edge": ("l-edge", None),
            "llr_fused": ("l-fused", None),
            "llr_geom": ("l-geom", None),
    }.items():
        if kind.startswith("l-"):
            out[name] = make("soft", lambda p, k=kind: llr_view(p, k[2:]))
        else:
            out[name] = make("soft", lambda p, k=kind: raw_view(p, k))
    for c in CHANNELS:
        out["raw_ch:%s" % c] = make(
            "soft", lambda p, cc=c: raw_view(p, "bych", cc))
        out["llr_ch:%s" % c] = make(
            "soft", lambda p, cc=c: llr_view(p, "ch", cc))
    out["llr_fused_max"] = make("max", lambda p: llr_view(p, "fused"))
    out["llr_fused_mean"] = make("mean", lambda p: llr_view(p, "fused"))
    out["llr_fused_sum"] = make("sum", lambda p: llr_view(p, "fused"))
    #: [M12] explicit soft-max LSE label (same scorer as the legacy key)
    out["llr_fused_soft_lse"] = out["llr_fused"]
    #: [P0-6] ablation rows: raw combined under variants (b) and (c)
    out["ablate_geom_first"] = make("soft", alt_raw("geom_first"))
    out["ablate_cov_sep"] = make("soft", alt_raw("cov_sep"))
    return out


dev_cache = []


# ------------------------------------------------------------------- metrics
def metrics_for(score_fn, rec, dev):
    sel = rec["selected"]
    truth = rec["query"][0]
    scores = {o: score_fn(rec, o) for o in sel}
    ordered = sorted(scores, key=lambda k: -scores[k])
    top1 = 1 if (truth in ordered and ordered[0] == truth) else 0
    if truth in scores:
        t = scores[truth]
        imps = [scores[o] for o in sel if o != truth]
        w3 = float(np.mean([(t > x) + 0.5 * (t == x) for x in imps])) \
            if imps else None
        rank = ordered.index(truth) + 1
    else:
        w3, rank = None, None
    # full AUC (reference only): selected scored; the rest floor below, in
    # gate order -- same scheme as m70_dev_eval (random baseline 0.9333)
    floor = (min(scores.values()) - 1.0) if scores else 0.0
    final = dict(scores)
    for i, o in enumerate(rec["gate_order"]):
        if o not in final:
            final[o] = floor - 0.001 * (i + 1)
    t = final.get(truth)
    if t is None:
        full = None
    else:
        imps = [final[o] for o in final if o != truth]
        full = float(np.mean([(t > x) + 0.5 * (t == x) for x in imps]))
    return {"top1": top1, "rank": rank, "within_top3_auc": w3,
            "auc_full_reference": full, "scores": scores}


def suite_rows(score_fn, rows):
    per = [metrics_for(score_fn, r, dev_cache) for r in rows]
    w3 = [m["within_top3_auc"] for m in per if m["within_top3_auc"] is not None]
    full = [m["auc_full_reference"] for m in per
            if m["auc_full_reference"] is not None]
    misses = [rows[i]["query"][0] + "@" + rows[i]["query"][1]
              for i, m in enumerate(per) if m["top1"] == 0]
    return {"top1": sum(m["top1"] for m in per), "n": len(per),
            "within_top3_auc": round(float(np.mean(w3)), 4) if w3 else None,
            "auc_full_reference": round(float(np.mean(full)), 4)
            if full else None,
            "misses": misses}


def miss_detail(rec, scorers, curves):
    """Every top-1 miss under the shipped fused-LLR scorer."""
    truth = rec["query"][0]
    m = metrics_for(scorers["llr_fused_soft_lse"], rec, dev_cache)
    if m["top1"] == 1:
        return None
    sel = rec["selected"]
    ordered = sorted(sel, key=lambda o: -m["scores"][o])
    winner = ordered[0]
    specs = cand_specs(dev_cache)                       #: [M7] explicit

    def gate_rank(o):
        best = max(rec["gate"][specs.index((o, sv))]
                   for sv in STORED_VIEWS)
        allr = sorted((max(rec["gate"][specs.index((o2, sv))]
                           for sv in STORED_VIEWS)
                       for o2 in dev_cache), reverse=True)
        return allr.index(best) + 1, round(best, 4)

    def raw(o, kind, ch=None):
        vals = []
        for sv in STORED_VIEWS:
            p = rec["pairs"]["%s|%s" % (o, sv)]
            s = p["scores"]
            if kind == "combined":
                vals.append(float(s["combined"]))
            elif kind == "bych":
                vals.append(float(s["by_channel"][ch]))
        return round(float(RT.soft_pool(vals)), 4)

    def llr(o, kind, ch=None):
        vals = []
        for sv in STORED_VIEWS:
            p = rec["pairs"]["%s|%s" % (o, sv)]
            s = p["scores"]
            if kind == "fused":
                vals.append(float(np.mean(
                    [_llr(CAL.curve_key(c, "node"), _feat(s, "node", c),
                          curves)
                     + _llr(CAL.curve_key(c, "edge"), _feat(s, "edge", c),
                            curves)
                     for c in CHANNELS])))
            elif kind == "ch":
                vals.append(_llr(CAL.curve_key(ch, "node"),
                                 _feat(s, "node", ch), curves)
                            + _llr(CAL.curve_key(ch, "edge"),
                                   _feat(s, "edge", ch), curves))
        return round(float(RT.soft_pool(vals)), 4)

    def block(o):
        gr, gs = gate_rank(o)
        return {"object": o, "gate_rank": gr, "gate_score": gs,
                "raw_combined": raw(o, "combined"),
                "raw_by_channel": {c: raw(o, "bych", c) for c in CHANNELS},
                "llr_fused": llr(o, "fused"),
                "llr_by_channel": {c: llr(o, "ch", c) for c in CHANNELS}}

    return {"query": "%s@%s" % tuple(rec["query"]), "truth_rank": m["rank"],
            "truth": block(truth), "winner": block(winner)}


# ---------------------------------------------------------------------- main
def main() -> int:
    global dev_cache
    _configure(sys.argv[1:])
    dev_cache = dev16()
    if "--analyse" not in sys.argv:
        build_cache()
    curves, prof_extra = CAL.load_profile(PROFILE)
    DE.check_profile_source(prof_extra, VSIM, CFG["vsim_mode"])
    rows_by_suite = {s: load_suite(s, dev_cache)
                     for s in ("m65_protocol_query", "m61_multiview_query")}
    scorers = scorer_functions(curves)
    names = ["gate", "raw_combined", "raw_node", "raw_edge",
             "llr_node", "llr_edge", "llr_fused", "llr_geom"] + \
            ["raw_ch:%s" % c for c in CHANNELS] + \
            ["llr_ch:%s" % c for c in CHANNELS] + \
            ["llr_fused_max", "llr_fused_mean", "llr_fused_sum",
             "llr_fused_soft_lse", "ablate_geom_first", "ablate_cov_sep"]

    table = {n: {s: suite_rows(scorers[n], rows_by_suite[s])
                for s in rows_by_suite}
             for n in names}

    #: [P0-6] round-object (apple/tomato) impact subset -- the classes the
    #: blend/coverage variants were expected to move
    round_rows = {s: [r for r in rows_by_suite[s]
                      if r["query"][0].split("/")[0] in ("apple", "tomato")]
                  for s in rows_by_suite}
    round_names = ["gate", "raw_combined", "ablate_geom_first",
                   "ablate_cov_sep", "llr_fused_soft_lse"]
    round_table = {n: {s: suite_rows(scorers[n], round_rows[s])
                       for s in round_rows}
                   for n in round_names}
    details = []
    for rows in rows_by_suite.values():
        for r in rows:
            d = miss_detail(r, scorers, curves)
            if d:
                details.append(d)

    # ---- print one clean comparison table ----
    print()
    print("M70 DEV diagnostic (m65 + m61, %d queries, gate_top_m=3)"
          % sum(len(r) for r in rows_by_suite.values()))
    print("random baselines: top1 %.2f/16 | within_top3_auc %.3f | "
          "full_auc@gate3 %.4f" % (RANDOM["top1_full"],
                                   RANDOM["within_top3_auc"],
                                   RANDOM["auc_full_at_gate3"]))
    hdr = "%-16s | %s | %s | %s" % ("scorer",
                                    "m65 top1 w3auc  full",
                                    "m61 top1 w3auc  full", "misses")
    print(hdr)
    print("-" * len(hdr))
    for n in names:
        a, b = table[n]["m65_protocol_query"], table[n]["m61_multiview_query"]
        print("%-16s | %2d/16 %.3f %.4f | %2d/16 %.3f %.4f | %s"
              % (n, a["top1"], a["within_top3_auc"] or 0.0,
                 a["auc_full_reference"] or 0.0,
                 b["top1"], b["within_top3_auc"] or 0.0,
                 b["auc_full_reference"] or 0.0,
                 ",".join(sorted(set(a["misses"] + b["misses"]))) or "-"))
    print()
    print("round-object subset (apple/tomato queries):")
    for n in round_names:
        a, b = (round_table[n]["m65_protocol_query"],
                round_table[n]["m61_multiview_query"])
        print("  %-18s | m65 %d/%d w3=%.3f | m61 %d/%d w3=%.3f"
              % (n, a["top1"], a["n"], a["within_top3_auc"] or 0.0,
                 b["top1"], b["n"], b["within_top3_auc"] or 0.0))
    print()
    print("top-1 misses under llr_fused_soft_lse (%d):" % len(details))
    for d in details:
        print("  %s  rank=%s" % (d["query"], d["truth_rank"]))
        for tag in ("truth", "winner"):
            x = d[tag]
            print("    %-6s gate#%d(%.3f) raw_comb=%.4f llr_fused=%+.4f "
                  "llr/ch=%s raw/ch=%s"
                  % (tag, x["gate_rank"], x["gate_score"],
                     x["raw_combined"], x["llr_fused"],
                     {c: round(v, 3) for c, v in x["llr_by_channel"].items()},
                     {c: round(v, 3) for c, v in x["raw_by_channel"].items()}))

    payload = {"schema": "m70-dev-diag-v3",
               "ablation_cfg": dict(CFG),
               "feature_source": FEATURE_SOURCE,
               "llr_profile": str(PROFILE),
               "code_digest": MG.m70_code_digest(),
               "protocol": ("dev16 x 4 STORED_VIEWS; gate selects top-3 "
                            "objects; cached match_pair raw scores "
                            "(work/cache/m70/diag, cache_v2 = P0-4 rescored "
                            "+ P0-6 alt variants) scored by every variant"),
               "random_baselines": RANDOM,
               "note": ("full_auc_reference at gate_top_m=3 has random "
                        "baseline 0.9333 (13 unscored objects rank below "
                        "the 3 survivors) -- headline metrics are top-1 and "
                        "within_top3_auc"),
               "pool_relabel": ("llr_fused_soft_lse = soft-max log-sum-exp "
                                "view pooling (tau temperature); "
                                "llr_fused_sum = unnormalised sum over the 4 "
                                "stored views; llr_fused_mean = arithmetic "
                                "mean [M12: mean/sum/soft reported "
                                "side-by-side, soft_pool is NOT a "
                                "statistical summed LLR]"),
               "ablation": {"ablate_geom_first": "[P0-6b] geometry+typed-"
                            "edges-first selection, readout tie-break only",
                            "ablate_cov_sep": "[P0-6c] coverage reported "
                            "separately, never multiplied into similarity"},
               "suites": table, "round_objects": round_table,
               "miss_detail": details,
               "n_cached_queries": sum(len(r) for r in rows_by_suite.values()),
               "n_pairs": sum(len(r) * 12 for r in rows_by_suite.values())}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, OUT)
    print("\nwrote", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
