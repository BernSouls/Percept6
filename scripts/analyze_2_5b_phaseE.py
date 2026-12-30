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
from matching.atoms import fit_artifacts as FA  # noqa: E402
from matching.atoms import v3_basis as V3  # noqa: E402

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


def main():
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
                    if d is not None and artifact.curves_raw.get(form) is not None:
                        forms[form]["pos"].append(float(d))
                        forms[form]["pos_rec"].append(i)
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
                        if d2 is not None and artifact.curves_raw.get(form2) is not None:
                            forms[form2]["neg"].append(float(d2))
                            forms[form2]["neg_rec"].append(i)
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
                # rec-cluster bootstrap for TPR (resample pos recs)
                recs_u = np.unique(fd["pos_rec"])
                by_rec = {r: pos[np.asarray(fd["pos_rec"]) == r]
                          for r in recs_u}
                boots = []
                for _ in range(400):
                    pick = boot_rng.choice(recs_u, size=len(recs_u),
                                           replace=True)
                    samp = np.concatenate([by_rec[r] for r in pick])
                    boots.append(float((samp < thr).mean()))
                entry["tpr_cluster_boot95"] = [
                    float(np.quantile(boots, 0.025)),
                    float(np.quantile(boots, 0.975))]
                entry["n_pos_clusters"] = int(len(recs_u))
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
                print(f"{form:22s} TPR={e['tpr']:.4f} "
                      f"Wilson[{e['tpr_wilson95'][0]:.3f},{e['tpr_wilson95'][1]:.3f}] "
                      f"boot[{e['tpr_cluster_boot95'][0]:.3f},{e['tpr_cluster_boot95'][1]:.3f}] "
                      f"n_pos={e['n_pos_scored']} n_neg={e['n_neg_scored']} "
                      f"abs_pos={e['abstain_pos_causes']} abs_neg={e['abstain_neg_causes']}")
            else:
                print(f"{form:22s} unscored n_pos={e['n_pos_scored']} "
                      f"abs={e['abstain_pos_causes']}")
    print("== BOUNDARY-collapsed d~0 ==")
    print(json.dumps(diag, indent=1))


if __name__ == "__main__":
    main()
