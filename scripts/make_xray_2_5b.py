"""[Part 2.5b] verification artifacts for docs/verification/xray_2_5b/:
raw-distance histograms, LLR calibration, ROC/coverage, FP/FN
thumbnails (all six forms, dev+test) + summary.json embedding the
--full report, artifact hash, and run1->run2 before/after table.

Mirrors build_atoms_fit.build() exactly (sorted stems, seed
20261223, _make_negatives order, warm endpoint cache) and reuses
production _split_form_lists so numbers match the report.
"""
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "build_atoms_fit", ROOT / "scripts" / "build_atoms_fit.py")
BAF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BAF)
from matching.atoms import fit_artifacts as FA  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MINING = ROOT / "atoms_mining"
OUT = ROOT / "docs" / "verification" / "xray_2_5b"
OUT.mkdir(parents=True, exist_ok=True)
VIDEOS = {"cat1": ROOT / "cat1.mov", "cat3": ROOT / "cat3.mov",
          "cat5": ROOT / "cat5.mov", "white": Path("/tmp/white.mp4")}
SPLIT_MAP = {"cat3": "fit", "cat1": "fit", "cat5": "dev", "white": "test"}
CACHE = "/tmp/atoms_endpoints_cache"

artifact = FA.AtomsFit.load(str(MINING / "atoms_fit_full.json"))
report = json.loads((MINING / "atoms_fit_full.report.json").read_text())
assert report["split_map"] == SPLIT_MAP, report["split_map"]

stems = sorted(VIDEOS)
rng = np.random.default_rng(20261223)
sessions, negs = {}, {}
for stem in stems:
    recs = BAF._load_pairs(str(MINING), stem)
    negs[stem] = BAF._make_negatives(recs, rng)
    sessions[stem] = (recs, BAF._extract_session(str(VIDEOS[stem]), recs,
                                                 cache_dir=CACHE))
print("sessions extracted (cache-warm expected)", file=sys.stderr)

lists = {}
detail = {}  # (form, split) -> list of (stem, rec_i, rec_j_or_None, d, label)
for split in ("dev", "test"):
    per_form, per_tot, per_chan, per_chan_tot = BAF._split_form_lists(
        artifact, stems, sessions, negs, SPLIT_MAP, split)
    lists[split] = (per_form, per_tot)
    for stem in stems:
        if SPLIT_MAP[stem] != split:
            continue
        recs, data = sessions[stem]
        for i, r in enumerate(recs):
            if not r.get("use_for_identity"):
                continue
            for ch in (r.get("channels") or ()):
                form, d = artifact.form_distance(
                    ch, *BAF._endpoints_of(data, r, None, recs))
                if d is not None and artifact.curves_raw.get(form):
                    detail.setdefault((form, split), []).append(
                        (stem, i, None, float(d), 1))
                j = negs[stem].get(i)
                if j is not None:
                    form2, d2 = artifact.form_distance(
                        ch, *BAF._endpoints_of(data, r, j, recs))
                    if d2 is not None and artifact.curves_raw.get(form2):
                        detail.setdefault((form2, split), []).append(
                            (stem, i, j, float(d2), 0))
print("detail lists built", file=sys.stderr)

FORMS = list(FA.FORMS)

# ---- 1. raw distance histograms -------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, f in zip(axes.ravel(), FORMS):
    for split, ls in (("dev", "-"), ("test", "--")):
        (dp, dn), _ = lists[split][0][f], lists[split][1]
        if dp:
            ax.hist(dp, bins=60, alpha=0.45, density=True, ls=ls,
                    color="tab:blue", label="%s pos" % split)
        if dn:
            ax.hist(dn, bins=60, alpha=0.45, density=True, ls=ls,
                    color="tab:orange", label="%s neg" % split)
    ax.set_title("%s  raw d (verdict %s)" % (f, report["verdicts"][f]))
    ax.set_xlabel("raw distance d"); ax.set_ylabel("density")
    ax.legend(fontsize=7)
fig.suptitle("Part 2.5b: raw form-distance distributions, dev (cat5) + test (white)")
fig.tight_layout(); fig.savefig(OUT / "hist_raw_distance.png", dpi=110)
plt.close(fig)

# ---- 2. LLR calibration ----------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, f in zip(axes.ravel(), FORMS):
    curve = artifact.curves_raw[f]
    edges = np.asarray(curve.edges, dtype=float)
    llr = np.asarray(curve.llr, dtype=float)
    T = float(artifact.temperature_v3[f])
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax.step(centers, llr, where="mid", color="tab:blue",
            label="fitted curve LLR (FIT)")
    dp = lists["dev"][0][f][0] + lists["test"][0][f][0]
    dn = lists["dev"][0][f][1] + lists["test"][0][f][1]
    if dp and dn:
        def _sim(darr):
            z = np.clip(np.asarray(darr, dtype=float) / T, -60.0, 60.0)
            return 1.0 / (1.0 + np.exp(z))
        sp = _sim(dp); sn = _sim(dn)
        idxp = np.clip(np.searchsorted(edges, sp, side="right") - 1,
                       0, len(centers) - 1)
        idxn = np.clip(np.searchsorted(edges, sn, side="right") - 1,
                       0, len(centers) - 1)
        emp, ctr = [], []
        for b in range(len(centers)):
            npb = int((idxp == b).sum()); nnb = int((idxn == b).sum())
            if npb + nnb >= 10:
                emp.append(np.log((npb + 0.5) / (len(dp) + 0.5))
                           - np.log((nnb + 0.5) / (len(dn) + 0.5)))
                ctr.append(centers[b])
        ax.plot(ctr, emp, "o", ms=4, color="tab:red",
                label="empirical LLR (dev+test pooled)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("%s LLR calibration" % f)
    ax.set_xlabel("sim_cal bin"); ax.set_ylabel("LLR")
    ax.legend(fontsize=7)
fig.suptitle("Part 2.5b: fitted LLR curve vs empirical held-out LLR")
fig.tight_layout(); fig.savefig(OUT / "llr_calibration.png", dpi=110)
plt.close(fig)

# ---- 3. ROC + coverage ------------------------------------------------
def roc(pos, neg):
    order = np.argsort(-np.concatenate([pos, neg]))
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])[order]
    tp = np.cumsum(y == 1) / max(len(pos), 1)
    fp = np.cumsum(y == 0) / max(len(neg), 1)
    return np.concatenate([[0], fp]), np.concatenate([[0], tp])

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, f in zip(axes.ravel(), FORMS):
    T = float(artifact.temperature_v3[f])
    for split, ls in (("dev", "-"), ("test", "--")):
        dp, dn = lists[split][0][f]
        if dp and dn:
            fp, tp = roc([-d / T for d in dp], [-d / T for d in dn])
            ax.plot(fp, tp, ls, label=split, lw=1.4)
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.axvline(0.01, color="gray", lw=0.8, ls=":")
    ax.plot([0.01], [0.5], "kx")
    ax.set_xlim(0, 0.2); ax.set_ylim(0, 1.02)
    ax.set_title("%s  raw ROC (x = 1%% FPR, - = 0.50 floor)  %s"
                 % (f, report["verdicts"][f]))
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize=8)
fig.suptitle("Part 2.5b: raw-score ROC per form (dev solid, test dashed)")
fig.tight_layout(); fig.savefig(OUT / "roc_raw.png", dpi=110)
plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 4.5))
x = np.arange(len(FORMS)); wdt = 0.35
for k, split in enumerate(("dev", "test")):
    covs, tots = [], []
    for f in FORMS:
        e = report["variants"][split][f]
        covs.append(e.get("coverage") or 0.0)
        tots.append(e.get("raw_tpr") or 0.0)
    ax.bar(x + (k - 0.5) * wdt, covs, wdt, label="%s coverage" % split)
    ax.bar(x + (k - 0.5) * wdt, tots, wdt, alpha=0.45,
           label="%s raw TPR@1%%FPR" % split)
ax.set_xticks(x); ax.set_xticklabels(FORMS, rotation=20)
ax.axhline(FA.REPORT_FLOOR_TPR, color="r", ls="--",
           label="reporting floor %.2f" % FA.REPORT_FLOOR_TPR)
ax.set_ylabel("fraction"); ax.legend(fontsize=8)
ax.set_title("Part 2.5b: coverage (solid) and raw TPR@1%FPR (translucent) per form")
fig.tight_layout(); fig.savefig(OUT / "coverage_tpr.png", dpi=110)
plt.close(fig)

# ---- 4. FP/FN thumbnails ----------------------------------------------
caps = {}
def frame(stem, idx):
    if stem not in caps:
        caps[stem] = cv2.VideoCapture(str(VIDEOS[stem]))
    cap = caps[stem]
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, fr = cap.read()
    return fr if ok else None

def crop(fr, x, y, r):
    if fr is None:
        return np.zeros((32, 32, 3), np.uint8)
    h, w = fr.shape[:2]; s = max(8, int(round(1.5 * r)))
    xi, yi = int(round(x)), int(round(y))
    x0, x1 = max(0, xi - s), min(w, xi + s)
    y0, y1 = max(0, yi - s), min(h, yi + s)
    return cv2.resize(fr[y0:y1, x0:x1], (64, 64))

cells = []
for f in FORMS:
    for kind in ("FN", "FP"):
        pool = []
        for split in ("dev", "test"):
            want = 1 if kind == "FN" else 0
            pool += [(d, st, i, j) for (st, i, j, d, lab)
                     in detail.get((f, split), []) if lab == want]
        pool.sort(reverse=(kind == "FN"))
        for d, st, i, j in pool[:2]:
            recs = sessions[st][0]
            r = recs[i]
            fa = frame(st, r["frame_a"])
            ca = crop(fa, r["x_a"], r["y_a"], float(r["radius"]))
            src = recs[j] if j is not None else r
            fb = frame(st, src["frame_b"] if j is not None else r["frame_b"])
            cb = crop(fb, src["x_b"], src["y_b"], float(r["radius"]))
            cells.append((f, kind, st, d, ca, cb))
for c in caps.values():
    c.release()

by_form = {}
for cell in cells:
    by_form.setdefault(cell[0], []).append(cell)
fig, axes = plt.subplots(len(FORMS), 8, figsize=(17, 13))
for fi, f in enumerate(FORMS):
    fc = by_form.get(f, [])
    fn = [c for c in fc if c[1] == "FN"][:2]
    fp = [c for c in fc if c[1] == "FP"][:2]
    seq = [("FN", c) for c in fn] + [("FP", c) for c in fp]
    for ci in range(8):
        ax = axes[fi, ci]
        if ci // 2 < len(seq):
            kind, (_, _, st, d, ca, cb) = seq[ci // 2]
            img = ca if ci % 2 == 0 else cb
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if ci % 2 == 0:
                ax.set_title("%s %s %s d=%.3f" % (kind, f, st, d),
                             fontsize=9)
            else:
                ax.set_title("B", fontsize=9)
        ax.axis("off")
fig.suptitle("Part 2.5b worst errors per form (A|B patch pairs): "
             "FN = largest-d positives, FP = smallest-d negatives")
fig.tight_layout(); fig.savefig(OUT / "fp_fn_thumbnails.png", dpi=110)
plt.close(fig)

# ---- 5. summary.json ----------------------------------------------------
sha = subprocess.check_output(["git", "rev-parse", "HEAD"],
                              cwd=str(ROOT)).decode().strip()
ahash = hashlib.sha256((MINING / "atoms_fit_full.json").read_bytes()).hexdigest()
before_after = {
    "note": ("run1: FIT=cat3 / DEV=cat1 / TEST=cat5+white (hash-assignment "
             "imbalance) vs run2/--full: FIT=cat1+cat3 / DEV=cat5 / "
             "TEST=white (balanced override).  Metric: raw (pre-curve) "
             "tie-broken TPR@1%FPR."),
    "forms": {},
}
RUN1 = {"BOUNDARY-full": (0.8009, 0.6761), "BOUNDARY-collapsed": (0.2410, 0.3432),
        "COLOUR": (0.5366, 0.7566), "SURFACE": (0.5435, 0.5045),
        "LAYOUT-pol": (0.9678, 0.9526), "LAYOUT-ax": (0.4323, 0.5721)}
for f in FORMS:
    rd = report["variants"]["dev"][f].get("raw_tpr")
    rt = report["variants"]["test"][f].get("raw_tpr")
    before_after["forms"][f] = {
        "run1_raw_dev": RUN1[f][0], "run2_raw_dev": rd,
        "run1_raw_test": RUN1[f][1], "run2_raw_test": rt,
        "verdict": report["verdicts"][f],
    }
summary = {
    "part": "2.5b",
    "git_sha": sha,
    "artifact": "atoms_mining/atoms_fit_full.json",
    "artifact_sha256": ahash,
    "mode": artifact.mode,
    "schema": FA.SCHEMA,
    "basis_version": artifact.basis_version,
    "report": report,
    "before_after_raw_tpr": before_after,
    "curve_variant_verdict": (
        "KEEP production sim_cal.  On both splits (run1 hash-assignment "
        "and run2 balanced) sim_cal and sim_inv give byte-identical "
        "tie-broken TPR@1%FPR (score-only == tie-broken == raw on every "
        "form after 2.5a curve work); dspace score-only collapses to "
        "0.0000 on every form/split (single-bin collapse), tie-broken "
        "recovers raw.  COLOUR run1 dev score-only dip (0.5236 vs raw "
        "0.5366) does not reproduce on the balanced split (0.7326 == raw)."),
    "tier_agreement": report["tier_agreement"],
    "files": ["hist_raw_distance.png", "llr_calibration.png", "roc_raw.png",
              "coverage_tpr.png", "fp_fn_thumbnails.png", "summary.json"],
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print("wrote artifacts to", OUT)
for p in sorted(OUT.iterdir()):
    print(p.name, p.stat().st_size)
