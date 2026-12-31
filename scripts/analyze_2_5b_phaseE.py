#!/usr/bin/env python3
"""[Phase E] 2.5b hardening analysis on the --full artifact:

  * Wilson 95% CIs for TPR@1%FPR (raw distances, production-gated
    lists) per form x split, plus rec-cluster bootstrap CIs
    (pairs sharing a positive/negative record are not independent;
    Wilson alone is anti-conservative -- both reported, bootstrap
    is the headline).
  * Abstention breakdown by cause per form x split:
    block_invalid / achromatic_pair / mask_overlap_lt_min_dims /
    scored (replicating dz2_vector's gates on the selected form).
  * BOUNDARY-collapsed d~0 diagnosis: negative/positive distance
    mass at exactly 0 / <1e-6 / <1e-3, quantiles, and the raw
    (mean_mag_inner, mean_mag_outer) vectors of near-zero pairs.
  * sim_cal vs sim_inv parity + dspace behaviour read from the
    --full report variants (verification, no recomputation).

Reads atoms_mining/atoms_fit_full.{json,report.json} (build via
build_atoms_fit.py --full after mine_atom_tracks.py).  Writes
docs/verification/xray_2_5b/phaseE_analysis.json and prints tables.
tier_agreement is NOT wired (report-only, unchanged).

[Phase 3.3] bootstrap honesty fix.  The legacy "cluster" bootstrap
resampled POSITIVE recs only, with the 1%-quantile threshold fixed
at its full-sample value, and rec ids were bare per-stem indices
(colliding across stems in the fit split).  Worse, in dev/test
every scored rec contributes exactly one pos per form
(n_pos_clusters == n_pos_scored), so it was exactly i.i.d.  Now:
rec keys are stem-prefixed; Option A = legacy method (pos-only
resample, fixed thr) kept for continuity as tpr_boot95_A_legacy;
Option B = real rec-cluster bootstrap (headline
tpr_cluster_boot95): recs resampled JOINTLY over their pos+neg
distances with the threshold recomputed per replicate.  A
stem-level bootstrap is reported infeasible (dev/test have one
stem, fit has two).  The diagnostic also carries the exact
FP-budget threshold rule (production tpr_at_fpr semantics:
FP <= 1% * n_neg) next to the interpolated-quantile rule -- at
n_neg=33 the budget is 0 FP while the quantile rule admits 1
(FPR 0.0303), which reconciles TEST BOUNDARY-collapsed
0.78125 (report) vs 0.8125 (quantile rule).
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "build_atoms_fit", ROOT / "scripts" / "build_atoms_fit.py")
BAF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BAF)
import learned_atoms.fit_artifacts as FA
import learned_atoms.v3_basis as V3

# [Phase 3.3] endpoint-cache compat: /tmp/atoms_endpoints_cache
# pickles predate the Phase-2 cutover and name the V3 block class
# via matching.atoms.v3_basis.  Alias that module path to the
# moved class (same class object; one-time bridge, no repo shim).
import types as _types_sa
for _pkg in ("matching", "matching.atoms"):
    if _pkg not in sys.modules:
        _stub = _types_sa.ModuleType(_pkg)
        _stub.__path__ = []
        sys.modules[_pkg] = _stub
if "matching.atoms.v3_basis" not in sys.modules:
    _alias_v3 = _types_sa.ModuleType("matching.atoms.v3_basis")
    _alias_v3.__dict__.update(vars(V3))
    sys.modules["matching.atoms.v3_basis"] = _alias_v3

MINING = ROOT / "atoms_mining"
OUT = ROOT / "docs" / "verification" / "xray_2_5b" / "phaseE_analysis.json"
SPLIT_MAP = {"cat3": "fit", "cat1": "fit", "cat5": "dev", "white": "test"}
VIDEOS = {"cat1": ROOT / "cat1.mov", "cat3": ROOT / "cat3.mov",
          "cat5": ROOT / "cat5.mov",
          "white": ROOT / "zds_32c2f85789855cc883a8483279c75f99.mp4"}
CACHE = "/tmp/atoms_endpoints_cache"
SEED = 20261223


def wilson(k, n, z=1.959964):
    if n == 0:
        return (None, None)
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(max(0.0, cen - half)), float(min(1.0, cen + half)))


def classify_abstain(artifact, form, fa, fb):
    """Replicate dz2_vector gates for the selected form's blocks."""
    blk_a = fa.get(form) if hasattr(fa, "get") else None
    blk_b = fb.get(form) if hasattr(fb, "get") else None
    if blk_a is None or blk_b is None:
        return "block_missing"
    if not (blk_a.valid and blk_b.valid):
        return "block_invalid"
    if (blk_a.chroma_mean < V3.COLOUR_CHROMA_FLOOR
            and blk_b.chroma_mean < V3.COLOUR_CHROMA_FLOOR):
        return "achromatic_pair"
    both = sum(1 for x, y in zip(blk_a.valid_mask, blk_b.valid_mask)
               if x and y)
    if both < int(V3.MIN_DIMS[form]):
        return "mask_overlap_lt_min_dims"
    return "scored"


def _group_flat(vals, recs):
    """(unique keys, values grouped by key, key index per entry)."""
    vals = np.asarray(vals, float)
    recs = np.asarray(recs, dtype=object)
    uniq, inv = np.unique(recs, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    return uniq, vals[order], inv[order]


def _boot_ci(boots):
    if not boots:
        return None
    return [float(np.quantile(boots, 0.025)),
            float(np.quantile(boots, 0.975))]


def _draw_counts(rng, n):
    return np.bincount(rng.integers(0, n, size=n), minlength=n)


def exact_budget_stats(pos, neg, fpr=0.01):
    """Production tpr_at_fpr semantics in distance space: largest
    threshold with FP <= fpr * n_neg (strict <), returned as
    (thr, tpr, fpr_actual, fp_budget).  At small n_neg the budget
    is 0 FP -- the interpolated-quantile rule silently admits
    1 FP instead (FPR 0.0303 at n_neg=33)."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    max_fp = int(fpr * len(neg))
    thr = float(np.sort(neg)[max_fp])
    return (thr, float((pos < thr).mean()),
            float((neg < thr).mean()), int(max_fp))


def boot_tpr_option_a(pos, pos_rec, thr, rng, n_boot=1000):
    """[Phase 3.3 Option A, legacy] resample POSITIVE rec-clusters
    only; threshold fixed at the full-sample quantile.  Negative
    (threshold) uncertainty is ignored -- anti-conservative."""
    uniq, flat, inv = _group_flat(pos, pos_rec)
    if not len(uniq):
        return None
    boots = []
    for _ in range(n_boot):
        samp = np.repeat(flat, _draw_counts(rng, len(uniq))[inv])
        if len(samp):
            boots.append(float((samp < thr).mean()))
    return _boot_ci(boots)


def boot_tpr_option_b(pos, pos_rec, neg, neg_rec, rng, n_boot=1000):
    """[Phase 3.3 Option B, headline] real rec-cluster bootstrap:
    resample recs JOINTLY over pos+neg (pairs share the rec key),
    recompute the 1%-quantile threshold per replicate."""
    p_uniq, p_flat, p_inv = _group_flat(pos, pos_rec)
    n_uniq, n_flat, n_inv = _group_flat(neg, neg_rec)
    keys = sorted(set(p_uniq.tolist()) | set(n_uniq.tolist()))
    if not keys:
        return None
    kmap = {k: j for j, k in enumerate(keys)}
    p_grp = np.asarray([kmap[k] for k in p_uniq], int)[p_inv]
    n_grp = np.asarray([kmap[k] for k in n_uniq], int)[n_inv]
    boots = []
    for _ in range(n_boot):
        cnt = _draw_counts(rng, len(keys))
        neg_b = np.repeat(n_flat, cnt[n_grp])
        if not len(neg_b):
            continue
        thr_b = float(np.quantile(neg_b, 0.01))
        pos_b = np.repeat(p_flat, cnt[p_grp])
        if len(pos_b):
            boots.append(float((pos_b < thr_b).mean()))
    return _boot_ci(boots)


def _bc_ratio(vec, mask):
    """Contrast-normalized magnitude ratio (inner-outer)/(inner+outer)
    for one BOUNDARY-collapsed endpoint; None unless both rings are
    valid and the magnitude sum is positive."""
    if not (mask[0] and mask[1]):
        return None
    mi, mo = float(vec[0]), float(vec[1])
    den = mi + mo
    if den <= 0.0:
        return None
    return (mi - mo) / den


def _bc_metrics(pos, pos_rec, neg, neg_rec, rng):
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    base = {"n_pos": int(len(pos)), "n_neg": int(len(neg))}
    if not len(pos) or not len(neg):
        return base
    thr = float(np.quantile(neg, 0.01))
    thr_ex, tpr_ex, fpr_ex, max_fp = exact_budget_stats(pos, neg)
    base.update({
        "thr_at_1pct_fpr": thr,
        "tpr_at_1pct_fpr": float((pos < thr).mean()),
        "fpr_at_1pct_fpr": float((neg < thr).mean()),
        "tpr_exact_budget": tpr_ex,
        "fpr_exact_budget": fpr_ex,
        "fp_budget": int(max_fp),
        "tpr_cluster_boot95_option_b": boot_tpr_option_b(
            pos, pos_rec, neg, neg_rec, rng),
    })
    return base


def _boundary_collapsed_diagnostic(artifact, bc_cap, out, rng):
    """[3.3(c)] BOUNDARY-collapsed on DEV (test secondary): baseline
    vs (a) contrast-normalized magnitude-ratio dim added vs
    (b) abstain when both endpoints' mags sit below the trace floor.
    Read-only over captured endpoint blocks; v3_basis untouched."""
    form = "BOUNDARY-collapsed"
    spread = tuple(artifact.global_spread[form])
    tdim = float(artifact.kernel_temperature[form])
    min_dims = int(artifact.min_dims[form])
    fitted = artifact.curves_raw.get(form) is not None
    trace_floor = float(V3.TRACE_FLOOR)
    # FIT ratio spread, mirroring compute_globals (valid blocks only,
    # ddof=1 std with the relative floor).
    rats = []
    for lab in ("pos", "neg"):
        for row in bc_cap["fit"][lab]:
            for vec, msk, okk in ((row[1], row[2], row[3]),
                                  (row[4], row[5], row[6])):
                if okk:
                    r = _bc_ratio(vec, msk)
                    if r is not None:
                        rats.append(r)
    rats = np.asarray(rats, float)
    if len(rats) > 1:
        g3 = max(float(rats.std(ddof=1)),
                 FA.SPREAD_FLOOR_REL * (1.0 + abs(float(rats.mean()))),
                 1e-12)
    else:
        g3 = 1.0

    def dist_a(row):
        _rec, va, ma, _oka, vb, mb, _okb, _d = row
        dz2 = []
        for j in (0, 1):
            if ma[j] and mb[j]:
                dz2.append(((float(va[j]) - float(vb[j])) / spread[j]) ** 2)
        ra, rb = _bc_ratio(va, ma), _bc_ratio(vb, mb)
        if ra is not None and rb is not None:
            dz2.append(((ra - rb) / g3) ** 2)
        if len(dz2) < min_dims:
            return None
        return FA.kernel_distance(dz2, tdim)

    def dimless(vec, msk):
        vals = [float(vec[j]) for j in (0, 1) if msk[j]]
        return bool(vals) and all(v < trace_floor for v in vals)

    result = {
        "form": form,
        "trace_floor": trace_floor,
        "spread_baseline": [float(v) for v in spread],
        "kernel_temperature": tdim,
        "min_dims": min_dims,
        "curve_fitted": bool(fitted),
        "ratio_spread_g3_from_fit": g3,
        "n_fit_ratio_blocks": int(len(rats)),
        "option_a_def": ("3rd dim r=(mag_in-mag_out)/(mag_in+mag_out) per "
                         "endpoint (both rings valid, sum>0), dz2 term "
                         "((ra-rb)/g3)^2 with g3 the FIT std; kernel "
                         "temperature unchanged"),
        "option_b_def": ("abstain pair iff BOTH endpoints have all valid "
                         "ring mags < TRACE_FLOOR (pair rule, mirroring "
                         "the achromatic-pair abstention); either-side "
                         "counts reported for context"),
        "splits": {},
    }
    for split in ("dev", "test"):
        pos_rows = [r for r in bc_cap[split]["pos"]
                    if r[7] is not None and fitted]
        neg_rows = [r for r in bc_cap[split]["neg"]
                    if r[7] is not None and fitted]
        prod = out["forms"][split][form]
        chk = None
        if pos_rows and "tpr" in prod:
            chk = bool(abs(float(np.mean(
                [r[7] < prod["thr_at_1pct_fpr"] for r in pos_rows]))
                - prod["tpr"]) < 1e-12)
        a_pos = [(r[0], dist_a(r)) for r in pos_rows]
        a_neg = [(r[0], dist_a(r)) for r in neg_rows]
        a_pos = [(c, d) for c, d in a_pos if d is not None]
        a_neg = [(c, d) for c, d in a_neg if d is not None]
        b_pos = [r for r in pos_rows
                 if not (dimless(r[1], r[2]) and dimless(r[4], r[5]))]
        b_neg = [r for r in neg_rows
                 if not (dimless(r[1], r[2]) and dimless(r[4], r[5]))]
        mags = []
        for lab in ("pos", "neg"):
            for r in bc_cap[split][lab]:
                for vec, msk, okk in ((r[1], r[2], r[3]), (r[4], r[5], r[6])):
                    if okk:
                        mags += [float(vec[j]) for j in (0, 1) if msk[j]]
        mags = np.asarray(mags, float)
        attempted_pos = len(bc_cap[split]["pos"])
        attempted_neg = len(bc_cap[split]["neg"])
        result["splits"][split] = {
            "baseline_reproduces_production_tpr": chk,
            "baseline": _bc_metrics([r[7] for r in pos_rows],
                                    [r[0] for r in pos_rows],
                                    [r[7] for r in neg_rows],
                                    [r[0] for r in neg_rows], rng),
            "option_a_ratio_dim": _bc_metrics(
                [d for _c, d in a_pos], [c for c, _d in a_pos],
                [d for _c, d in a_neg], [c for c, _d in a_neg], rng),
            "option_a_dropped_pos": len(pos_rows) - len(a_pos),
            "option_a_dropped_neg": len(neg_rows) - len(a_neg),
            "option_b_trace_floor_abstain": _bc_metrics(
                [r[7] for r in b_pos],
                [r[0] for r in b_pos],
                [r[7] for r in b_neg],
                [r[0] for r in b_neg], rng),
            "option_b_abstained_pos": len(pos_rows) - len(b_pos),
            "option_b_abstained_neg": len(neg_rows) - len(b_neg),
            "option_b_either_side_pos": int(sum(
                1 for r in pos_rows
                if dimless(r[1], r[2]) or dimless(r[4], r[5]))),
            "option_b_either_side_neg": int(sum(
                1 for r in neg_rows
                if dimless(r[1], r[2]) or dimless(r[4], r[5]))),
            "attempted_collapsed_pairs": {"pos": attempted_pos,
                                          "neg": attempted_neg},
            "coverage_vs_attempted_baseline_pos":
                (len(pos_rows) / attempted_pos) if attempted_pos else None,
            "coverage_vs_attempted_option_b_pos":
                (len(b_pos) / attempted_pos) if attempted_pos else None,
            "coverage_vs_attempted_option_b_neg":
                (len(b_neg) / attempted_neg) if attempted_neg else None,
            "mag_quantiles_valid_blocks":
                ({str(q): float(np.quantile(mags, q))
                  for q in (0.01, 0.05, 0.25, 0.5)} if len(mags) else {}),
            "frac_valid_mags_below_trace_floor":
                float((mags < trace_floor).mean()) if len(mags) else None,
        }
    return result


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--boundary-diagnostic", action="store_true",
                    help="[3.3(c)] BOUNDARY-collapsed baseline vs "
                         "option-(a) ratio-dim vs option-(b) trace-floor "
                         "abstain diagnostic on DEV (read-only; does not "
                         "mutate v3_basis or summary defaults)")
    args = ap.parse_args(argv)
    artifact = FA.AtomsFit.load(str(MINING / "atoms_fit_full.json"))
    report = json.loads((MINING / "atoms_fit_full.report.json")
                        .read_text())
    assert report["split_map"] == SPLIT_MAP
    rng = np.random.default_rng(SEED)
    sessions, negs = {}, {}
    for stem in sorted(VIDEOS):
        recs = BAF._load_pairs(str(MINING), stem)
        negs[stem] = BAF._make_negatives(recs, rng)
        sessions[stem] = (recs, BAF._extract_session(
            str(VIDEOS[stem]), recs, cache_dir=CACHE))
    print("sessions extracted", file=sys.stderr)

    # Per (form, split): distance lists WITH rec ids + abstain causes.
    data = {}
    # [3.3(c)] BOUNDARY-collapsed block captures (diagnostic only).
    bc_cap = {sp: {"pos": [], "neg": []} for sp in ("dev", "test", "fit")}
    for split in ("dev", "test", "fit"):
        forms = {f: {"pos": [], "neg": [], "pos_rec": [], "neg_rec": [],
                     "abs_pos": {}, "abs_neg": {}}
                 for f in FA.FORMS}
        for stem in sorted(VIDEOS):
            if SPLIT_MAP[stem] != split:
                continue
            recs, sess = sessions[stem]
            for i, r in enumerate(recs):
                if not r.get("use_for_identity"):
                    continue
                for ch in (r.get("channels") or ()):
                    fa, fb = BAF._endpoints_of(sess, r, None, recs)
                    form, d = artifact.form_distance(ch, fa, fb)
                    if form == "BOUNDARY-collapsed":
                        ba, bb = fa[form], fb[form]
                        bc_cap[split]["pos"].append(
                            (f"{stem}:{i}", tuple(ba.vec), tuple(ba.valid_mask),
                             ba.valid, tuple(bb.vec), tuple(bb.valid_mask),
                             bb.valid, d))
                    if d is not None and artifact.curves_raw.get(form) is not None:
                        forms[form]["pos"].append(float(d))
                        forms[form]["pos_rec"].append(f"{stem}:{i}")
                    elif d is not None:
                        forms[form]["abs_pos"]["unfitted_curve_gate"] = \
                            forms[form]["abs_pos"].get("unfitted_curve_gate", 0) + 1
                    else:
                        c = classify_abstain(artifact, form, fa, fb)
                        forms[form]["abs_pos"][c] = \
                            forms[form]["abs_pos"].get(c, 0) + 1
                    j = negs[stem].get(i)
                    if j is not None:
                        fa2, fb2 = BAF._endpoints_of(sess, r, j, recs)
                        form2, d2 = artifact.form_distance(ch, fa2, fb2)
                        if form2 == "BOUNDARY-collapsed":
                            ba2, bb2 = fa2[form2], fb2[form2]
                            bc_cap[split]["neg"].append(
                                (f"{stem}:{i}", tuple(ba2.vec),
                                 tuple(ba2.valid_mask), ba2.valid,
                                 tuple(bb2.vec), tuple(bb2.valid_mask),
                                 bb2.valid, d2))
                        if d2 is not None and artifact.curves_raw.get(form2) is not None:
                            forms[form2]["neg"].append(float(d2))
                            forms[form2]["neg_rec"].append(f"{stem}:{i}")
                        elif d2 is not None:
                            forms[form2]["abs_neg"]["unfitted_curve_gate"] = \
                                forms[form2]["abs_neg"].get("unfitted_curve_gate", 0) + 1
                        else:
                            c = classify_abstain(artifact, form2, fa2, fb2)
                            forms[form2]["abs_neg"][c] = \
                                forms[form2]["abs_neg"].get(c, 0) + 1
        data[split] = forms

    out = {"split_map": SPLIT_MAP, "forms": {}}
    boot_rng = np.random.default_rng(7)
    for split, forms in data.items():
        out["forms"][split] = {}
        for form, fd in forms.items():
            pos = np.asarray(fd["pos"], float)
            neg = np.asarray(fd["neg"], float)
            entry = {
                "n_pos_scored": int(len(pos)), "n_neg_scored": int(len(neg)),
                "abstain_pos_causes": fd["abs_pos"],
                "abstain_neg_causes": fd["abs_neg"],
            }
            if len(pos) and len(neg):
                thr = float(np.quantile(neg, 0.01))
                tp = int((pos < thr).sum())
                fp = int((neg < thr).sum())
                entry["thr_at_1pct_fpr"] = thr
                entry["tpr"] = tp / len(pos)
                entry["fpr"] = fp / len(neg)
                entry["tpr_wilson95"] = wilson(tp, len(pos))
                entry["fpr_wilson95"] = wilson(fp, len(neg))
                # [Phase 3.3] exact FP-budget rule (production
                # tpr_at_fpr semantics): largest threshold with
                # FP <= 1% * n_neg, strict < in distance space.
                thr_ex, _tpr_ex, _fpr_ex, max_fp = exact_budget_stats(
                    pos, neg)
                entry["fp_budget"] = int(max_fp)
                entry["thr_exact_budget"] = thr_ex
                entry["tpr_exact_budget"] = _tpr_ex
                entry["fpr_exact_budget"] = _fpr_ex
                # [Phase 3.3] Option A (legacy pos-only, fixed thr)
                # vs Option B (joint rec-cluster, thr recomputed;
                # headline tpr_cluster_boot95).  Rec keys are
                # stem-prefixed (legacy collided across stems).
                entry["tpr_boot95_A_legacy"] = boot_tpr_option_a(
                    pos, fd["pos_rec"], thr, boot_rng)
                entry["tpr_cluster_boot95"] = boot_tpr_option_b(
                    pos, fd["pos_rec"], neg, fd["neg_rec"], boot_rng)
                entry["n_pos_clusters"] = int(
                    len(np.unique(fd["pos_rec"])))
                entry["n_neg_clusters"] = int(
                    len(np.unique(fd["neg_rec"])))
                entry["n_pos_clusters_legacy_collided"] = int(len(
                    {int(r.split(":")[1]) for r in fd["pos_rec"]}))
            out["forms"][split][form] = entry

    # d~0 diagnosis for BOUNDARY-collapsed (dev+test negatives)
    diag = {}
    for split in ("dev", "test"):
        fd = data[split]["BOUNDARY-collapsed"]
        neg = np.asarray(fd["neg"], float)
        pos = np.asarray(fd["pos"], float)
        if len(neg):
            diag[split] = {
                "neg_frac_d_eq_0": float((neg == 0).mean()),
                "neg_frac_d_lt_1e-6": float((neg < 1e-6).mean()),
                "neg_frac_d_lt_1e-3": float((neg < 1e-3).mean()),
                "neg_quantiles": {str(q): float(np.quantile(neg, q))
                                  for q in (0.01, 0.05, 0.25, 0.5)},
                "pos_frac_d_lt_1e-3": float((pos < 1e-3).mean()) if len(pos) else None,
                "pos_quantiles": {str(q): float(np.quantile(pos, q))
                                  for q in (0.01, 0.05, 0.25, 0.5)} if len(pos) else None,
            }
    out["boundary_collapsed_d0"] = diag

    # [Phase 3.3] Option A/B diagnostic: CI widths under the legacy
    # pos-only fixed-threshold bootstrap vs the real joint clustered
    # bootstrap, plus the quantile-vs-exact-budget threshold rules.
    # Stem-level resampling is infeasible here (dev/test: 1 stem,
    # fit: 2 stems) -- recs are the viable cluster unit.
    stems_per_split = {sp: sum(1 for st in VIDEOS
                               if SPLIT_MAP[st] == sp)
                       for sp in ("dev", "test", "fit")}
    ab = {"stems_per_split": stems_per_split,
          "stem_level_bootstrap":
              "infeasible (need >>4 stems; dev/test have 1, fit 2)",
          "forms": {}}
    for split, forms in out["forms"].items():
        ab["forms"][split] = {}
        for form, e in forms.items():
            if "tpr" not in e:
                continue
            ci_a, ci_b = e.get("tpr_boot95_A_legacy"), e.get(
                "tpr_cluster_boot95")
            w_a = (ci_a[1] - ci_a[0]) if ci_a else None
            w_b = (ci_b[1] - ci_b[0]) if ci_b else None
            ab["forms"][split][form] = {
                "n_pos": e["n_pos_scored"], "n_neg": e["n_neg_scored"],
                "n_pos_clusters": e["n_pos_clusters"],
                "n_neg_clusters": e["n_neg_clusters"],
                "n_pos_clusters_legacy_collided":
                    e["n_pos_clusters_legacy_collided"],
                "clusters_eq_scored":
                    bool(e["n_pos_clusters"] == e["n_pos_scored"]),
                "width_A_legacy": w_a, "width_B_clustered": w_b,
                "width_ratio_B_over_A":
                    (w_b / w_a) if (w_a and w_b is not None) else None,
                "tpr_quantile_rule": e["tpr"],
                "fpr_quantile_rule": e["fpr"],
                "tpr_exact_budget": e["tpr_exact_budget"],
                "fpr_exact_budget": e["fpr_exact_budget"],
                "fp_budget": e["fp_budget"],
            }
    out["option_ab_diagnostic"] = ab

    if args.boundary_diagnostic:
        out["boundary_collapsed_diagnostic"] = _boundary_collapsed_diagnostic(
            artifact, bc_cap, out, boot_rng)

    # variant parity straight from the --full report
    out["report_variants"] = report.get("variants", {})
    out["report_verdicts"] = report.get("verdicts", {})
    out["report_counts"] = report.get("counts", {})
    OUT.write_text(json.dumps(out, indent=1))
    print(f"WROTE {OUT}")

    for split in ("dev", "test"):
        print(f"== {split} ({'cat5' if split == 'dev' else 'white'}) ==")
        for form, e in out["forms"][split].items():
            if "tpr" in e:
                _bA = e.get("tpr_boot95_A_legacy")
                _bB = e.get("tpr_cluster_boot95")
                print(f"{form:22s} TPR={e['tpr']:.4f} "
                      f"(exactBudget {e['tpr_exact_budget']:.4f}@{e['fpr_exact_budget']:.4f}) "
                      f"Wilson[{e['tpr_wilson95'][0]:.3f},{e['tpr_wilson95'][1]:.3f}] "
                      f"bootB[{_bB[0]:.3f},{_bB[1]:.3f}] "
                      f"bootA[{_bA[0]:.3f},{_bA[1]:.3f}] "
                      f"n_pos={e['n_pos_scored']} n_neg={e['n_neg_scored']} "
                      f"abs_pos={e['abstain_pos_causes']} abs_neg={e['abstain_neg_causes']}")
            else:
                print(f"{form:22s} unscored n_pos={e['n_pos_scored']} "
                      f"abs={e['abstain_pos_causes']}")
    print("== BOUNDARY-collapsed d~0 ==")
    print(json.dumps(diag, indent=1))
    if args.boundary_diagnostic:
        print("== BOUNDARY-collapsed baseline vs (a) ratio-dim vs "
              "(b) trace-floor abstain ==")
        print(json.dumps(out["boundary_collapsed_diagnostic"], indent=1))


if __name__ == "__main__":
    main()
