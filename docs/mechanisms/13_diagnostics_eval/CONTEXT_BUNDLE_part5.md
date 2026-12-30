### `scripts/make_xray_2_5b.py:1-298`

```python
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

```

### `scripts/make_xray_z8b.py:1-536`

```python
"""Build Z8b X-Ray renderer (committed generator): sheets (7-panel)
+ clips + stats from Z8b trace pkls into docs/verification/xray_z8b/.
Panel-2 cause colours match scripts/inspect_channels.py legend;
pre-pool share counts pixels at/above the active tau (not >0);
sheet titles carry the per-gate survival chain with explicit pool
math; the title encΔ and Panel-4 μin/μout are ONE definition
(mask-pixel means, production contrib enclosure_contrast) [Z7h R4];
Panel 4 renders the stored production enclosure map.

[Build Z8a.1 #5] reporting separation: motion-parallax
observability is counted from the per-frame cue_edges provenance
(seed_info.cue_edges["motion_parallax"] > 0) and reported
SEPARATELY from dord_figs (depth_order_present) and
frames_with_any_depth_order; the Z8a generator conflated all
three into "parallax_observable_frames" (collapsed values
0/11/16/8).  Actual kept seed points (seed_info.seed_points)
are drawn in red on every sheet, distinct from the uniform
150-place coverage web (white dots, Panel 7).  par_hard
counters (par_hard_px / par_frontier_vetoes / par_stripped_px)
are aggregated per clip when the trace generation recorded
them (Z8a.1+ traces; earlier traces report 0 with
frames_with_par_report=0)."""
import sys, os, json, pickle, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO); sys.path.insert(0, os.path.join(_REPO, 'scripts'))
import cv2; cv2.setNumThreads(1)
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from inspect_channels import load_frames
from p6ext.consensus import compute_boundary_layers
from p6ext.figure import _diffuse_enclosure, _enclosure_map
from collections import Counter

_ap = argparse.ArgumentParser()
_ap.add_argument('--trace-prefix', default='/tmp/z8b_trace_')
_ap.add_argument('--out', default=os.path.join(_REPO, 'docs/verification/xray_z8b'))
_ap.add_argument('--z7h-stats', default=os.path.join(_REPO, 'docs/verification/xray_z7h/stats.json'))
_args = _ap.parse_args()
OUT = _args.out
os.makedirs(OUT, exist_ok=True)
PATHS = {'cat1': 'cat1.mov', 'cat5': 'cat5.mov', 'cat3': 'cat3.mov',
         'white': 'zds_32c2f85789855cc883a8483279c75f99.mp4'}
SHEETS = {'cat1': [15,26,28,38,40,52,53,54], 'cat5': [51,236,239],
          'cat3': [100], 'white': [5,60,115]}
CLIPS = {'cat1': (12,58), 'cat5': (232,244), 'cat3': (90,100), 'white': (0,120)}
# [Build Z7g] colours match scripts/inspect_channels.py exactly:
# amber=luminance_only (1.0,0.65,0.17) cyan=colour_only (0,0.78,1.0)
# lime=texture_only (0.49,1.0,0.30) magenta=motion_only (1.0,0.30,1.0)
# white=multi_cue; shadow overlay is violet (distinct from white).
CAUSE_RGB = {0:(0,0,0), 1:(255,166,43), 2:(0,199,255), 3:(125,255,76),
             4:(255,77,255), 5:(255,255,255)}
LEGEND = ("legend: amber=luminance_only  cyan=colour_only  "
          "lime=texture_only  magenta=motion_only  white=multi_cue  "
          "violet=shadow(>0.5)")
try:
    z7g_stats = json.load(open(_args.z7h_stats))
except Exception:
    z7g_stats = {}

def flow_of(a, b):
    g0 = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY); g1 = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    return np.asarray(cv2.calcOpticalFlowFarneback(g0,g1,None,0.5,3,15,3,5,1.2,0), float)

def enc_stats(enc, mask):
    out = {'enc_p50': float(np.median(enc)), 'frac_at_1': float(np.mean(enc>=0.999)),
           'frac_ge_0.7': float(np.mean(enc>=0.7))}
    if mask is not None and mask.any() and (~mask).any():
        out['enc_contrast_in_minus_out'] = float(enc[mask].mean()-enc[~mask].mean())
        out['enc_mean_in_mask'] = float(enc[mask].mean())
        out['enc_mean_out_mask'] = float(enc[~mask].mean())
        out['frac_at_1_in_mask'] = float(np.mean(enc[mask]>=0.999))
        out['frac_at_1_out_mask'] = float(np.mean(enc[~mask]>=0.999))
        out['frac_ge_0.7_in_mask'] = float(np.mean(enc[mask]>=0.7))
        out['frac_ge_0.7_out_mask'] = float(np.mean(enc[~mask]>=0.7))
    else:
        out['enc_contrast_in_minus_out'] = None
        out['enc_mean_in_mask'] = None
        out['enc_mean_out_mask'] = None
        out['frac_at_1_in_mask'] = None
        out['frac_at_1_out_mask'] = out['frac_at_1']
        out['frac_ge_0.7_in_mask'] = None
        out['frac_ge_0.7_out_mask'] = out['frac_ge_0.7']
    at1 = enc>=0.999; H = enc.shape[0]
    out['at1_left_half_share'] = float(at1[:, :enc.shape[1]//2].sum()/max(at1.sum(),1))
    out['at1_top_half_share'] = float(at1[:H//2].sum()/max(at1.sum(),1))
    return out

def render(tag):
    d = pickle.load(open(f'{_args.trace_prefix}{tag}.pkl','rb'))
    frames = load_frames(PATHS[tag], stride=1, width=128)
    figs, places = d['figures'], d['places']
    stats = {}
    # freeze block
    fl = d['freeze_log']; ff = d['freeze_frame']
    stats[f'freeze_{tag}'] = {
        'freeze_frame': ff,
        'info_at_freeze': fl[ff]['info'] if ff is not None else None,
        'deferred_low_info_total': fl[max(fl)]['deferred'] if fl else 0,
        'bank_size_final': fl[max(fl)]['bank'] if fl else 0}
    # regime census
    acts = Counter(); reasons = Counter(); guarded = 0
    for v in d['verdicts'].values():
        acts[v['action']] += 1; reasons[v['reason']] += 1; guarded += int(v['regime_guarded'])
    stats[f'regime_{tag}'] = {'n_verdicts': len(d['verdicts']), 'actions': dict(acts),
                              'reasons': dict(reasons), 'n_regime_guarded': guarded,
                              'n_reason_regime_mismatch': reasons.get('regime_mismatch',0)}
    # [Build Z8a.1 #5] three SEPARATE counts (were collapsed):
    # motion-parallax observability from cue provenance, raster
    # presence (dord_figs), any-cue depth-order edges.
    def _mp_obs(_f):
        _ce = ((_f.get('seed_info') or {}).get('cue_edges', {}) or {})
        return int(_ce.get('motion_parallax', 0) or 0) > 0
    _n_mp = sum(1 for f in figs.values() if _mp_obs(f))
    _n_dord = sum(1 for f in figs.values() if f.get('depth_order_present'))
    _n_any = sum(1 for f in figs.values()
                 if any(((f.get('seed_info') or {}).get('cue_edges', {}) or {}).values()))
    stats[f'parallax_{tag}'] = {'motion_parallax_observable_frames': _n_mp,
                                'dord_figs': _n_dord,
                                'frames_with_any_depth_order': _n_any,
                                'total_frames': len(figs)}
    # [Build Z8a L2a] per-cue edge totals from seed_info provenance
    _ce = Counter()
    for _f in figs.values():
        for _k, _v in ((_f.get('seed_info') or {}).get('cue_edges', {}) or {}).items():
            _ce[_k] += int(_v)
    stats[f'cue_edges_{tag}'] = {'edge_totals': dict(_ce),
        'frames_with_any': sum(1 for _f in figs.values()
                               if any(((_f.get('seed_info') or {}).get('cue_edges', {}) or {}).values())),
        'frames': len(figs)}
    # sheets
    for t in SHEETS[tag]:
        f = figs.get(t)
        if f is None:
            print(f'  !! {tag} t{t} no figure'); continue
        img = frames[t]
        lay = compute_boundary_layers(img, flow=flow_of(frames[t-1], img) if t>0 else None)
        enc = f.get('enclosure')
        if enc is None:
            enc, _ = _enclosure_map(img, True, lay)
        enc = np.asarray(enc, float)
        mask = f['mask']; frac = float(mask.mean())
        pl = places.get(t)
        cap = float(np.mean(mask[pl[:,1].astype(int).clip(0,mask.shape[0]-1),
                                 pl[:,0].astype(int).clip(0,mask.shape[1]-1)])) if pl is not None and len(pl) else 0.0
        es = enc_stats(enc, mask if f['abstain_reason'] is None else None)
        si = f['seed_info'] or {}
        pooled = np.asarray(lay.colour, float) if getattr(lay,'colour',None) is not None else np.zeros(mask.shape)
        pre = np.asarray(lay.colour_pre, float) if getattr(lay,'colour_pre',None) is not None else np.zeros(mask.shape)
        # [Build Z7g] share at the ACTIVE threshold tau: fraction
        # of pooled-support pixels (colour >= tau) whose pre-pool
        # value also reaches tau.  (Z7f counted >0, which reads
        # ~1.00 everywhere because smoothed opponents are rarely
        # exactly zero.)
        _tau = 0.25
        supp = pooled >= _tau
        bleed = float(np.mean(pre[supp] >= _tau)) if supp.any() else 0.0
        cause = np.asarray(lay.cause)
        bimg = np.zeros((*mask.shape,3), np.uint8)
        for code, rgb in CAUSE_RGB.items():
            bimg[cause==code] = rgb
        sh = np.asarray(lay.shadow, float) if getattr(lay,'shadow',None) is not None else np.zeros(mask.shape)
        bimg = np.where((sh>0.5)[...,None], (bimg.astype(float)*0.4+np.array([176.,102.,255.])*0.6).astype(np.uint8), bimg)
        ncol = float(np.mean(cause==2)); multi = float(np.mean(cause==5))
        par_txt = 'present' if f.get('depth_order_present') else 'absent'
        _mp_txt = 'obs' if int(((si.get('cue_edges') or {}).get('motion_parallax', 0) or 0)) > 0 else 'abs'
        z7g = z7g_stats.get(f'{tag}_t{t:04d}')
        z7g_txt = f" | Z7h: frac={z7g['frac']:.3f} abst={z7g['abstain']}" if z7g else ''
        _sv = si.get('survival') or {}
        _pool = (_sv.get('fg_cold') + _sv.get('temporal_pool')) \
            if (_sv.get('fg_cold') is not None
                and _sv.get('temporal_pool') is not None) else 'n/a'
        _surv_txt = (f"surv matched={_sv.get('matched')} fg={_sv.get('fg_cold')} "
                     f"tmp={_sv.get('temporal_pool')} pool={_pool} app={_sv.get('n_app_ok')} "
                     f"enc={_sv.get('n_enc_ok')} lab={_sv.get('n_lab_ok')} "
                     f"clus={_sv.get('n_cluster_kept')} kept={_sv.get('kept')}"
                     f" empty_stage={si.get('empty_stage')}") if _sv else f"seeds={si.get('kept')}/{si.get('n_cand')} ({si.get('reason')})"
        d_txt = 'n/a' if es['enc_contrast_in_minus_out'] is None else f"{es['enc_contrast_in_minus_out']:.2f}"
        title = (f"{tag} t={t}: F seed_source={f['seed_source']} abstain={f['abstain_reason']} "
                 f"frac={frac:.3f} cap={cap:.3g} | encΔ(μin−μout)={d_txt} clip1={es['frac_at_1']:.2f} | dord={par_txt} mp={_mp_txt}{z7g_txt}\n"
                 f"{_surv_txt}")
        fig, axs = plt.subplots(1, 7, figsize=(15.5, 3.4))
        axs[0].imshow(img)
        _sp = si.get('seed_points') or []
        if _sp:
            _spa = np.asarray(_sp, float)
            axs[0].scatter(_spa[:,0], _spa[:,1], s=16, c='red', marker='x', linewidths=0.8)
        axs[0].set_title(f'RGB x=kept seeds ({len(_sp)})', fontsize=8)
        axs[1].imshow(bimg); axs[1].set_title(f"B pooled + shadow\nncol={ncol:.2f} multi={multi:.2f}", fontsize=8)
        p99 = np.percentile(pre, 99) if pre.size else 1.0
        axs[2].imshow(np.clip(pre/max(p99,1e-9),0,1), cmap='gray')
        axs[2].set_title(f"B colour_pre (display)\nshare@tau={bleed:.2f}", fontsize=8)
        axs[3].imshow(enc, cmap='inferno', vmin=0, vmax=1)
        _min = 'n/a' if es['enc_mean_in_mask'] is None else f"{es['enc_mean_in_mask']:.3f}"
        _mout = 'n/a' if es['enc_mean_out_mask'] is None else f"{es['enc_mean_out_mask']:.3f}"
        axs[3].set_title(f"enclosure\nμin={_min} μout={_mout} Δ=title encΔ", fontsize=8)
        axs[4].text(0.5,0.5, f"depth-order raster: {par_txt}\nmotion_parallax: {_mp_txt}", ha='center', va='center', fontsize=9)
        axs[4].set_title('real parallax raster', fontsize=8)
        ov = img.copy().astype(float)*0.45
        prob = np.asarray(f['prob'], float)
        ov[prob>0.5] = ov[prob>0.5]*0.4 + np.array([255,140,0])*0.6
        axs[5].imshow(ov.astype(np.uint8)); axs[5].set_title(f"F gain + contour\nsrc={f['seed_source']}", fontsize=8)
        ov2 = img.copy().astype(float)
        ov2[mask] = ov2[mask]*0.45 + np.array([0,180,180])*0.55
        axs[6].imshow(ov2.astype(np.uint8))
        if pl is not None and len(pl):
            axs[6].scatter(pl[:,0], pl[:,1], s=2, c='white')
        if _sp:
            _spa = np.asarray(_sp, float)
            axs[6].scatter(_spa[:,0], _spa[:,1], s=22, c='red', marker='x', linewidths=0.9)
        axs[6].set_title(f'mask+web+seeds x({len(_sp)})', fontsize=7)
        for ax in axs: ax.axis('off')
        fig.suptitle(title, fontsize=8.5)
        fig.text(0.5, 0.015, LEGEND, ha='center', fontsize=8, family='monospace')
        fig.tight_layout(rect=[0,0.05,1,0.88])
        sp = f'{OUT}/sheet_{tag}_t{t:04d}.png'
        fig.savefig(sp, dpi=100); plt.close(fig)
        stats[f'{tag}_t{t:04d}'] = {
            'seed_source': f['seed_source'], 'abstain': f['abstain_reason'],
            'frac': frac, 'capture': cap,
            'filter': {'kept': si.get('kept'), 'n_cand': si.get('n_cand'),
                       'n_enc_ok': si.get('n_enc_ok'), 'n_lab_ok': si.get('n_lab_ok'),
                       'n_app_ok': si.get('n_app_ok'), 'reason': si.get('reason')},
            'clip1_audit': es, 'dilation': {'tau': _tau, 'colour_bleed_frac_of_pooled_at_tau': bleed},
            'survival': si.get('survival'), 'empty_stage': si.get('empty_stage'),
            'parallax': {'depth_order_present': bool(f.get('depth_order_present')),
                         'motion_parallax_observable': bool(_mp_txt == 'obs')},
            'n_seed_points': len(_sp),
            # [Build Z8d Part 1 #5] per-sheet par_hard counters
            # (previously only clip-summed).
            'par_hard': {'par_hard_px': si.get('par_hard_px'),
                         'par_frontier_vetoes': si.get('par_frontier_vetoes'),
                         'par_stripped_px': si.get('par_stripped_px')},
            'border_app': si.get('border_app'),
            'n_border_app_rejected': si.get('n_border_app_rejected'),
            'border_stats': {'border_app': si.get('border_app'),
                             'n_border_app_rejected': si.get('n_border_app_rejected'),
                             'n_border_rejected': si.get('n_border_rejected')},
            'z7h_comparison': {'frac': z7g['frac'], 'abstain': z7g['abstain']} if z7g else None}
        if tag == 'white':
            _im = np.asarray(img).astype(int)
            _wall = (_im.min(axis=2) > 180) & ((_im.max(axis=2) - _im.min(axis=2)) < 25)
            if _wall.any():
                stats[f'{tag}_t{t:04d}']['white_wall'] = {
                    'wall_frac': float(_wall.mean()),
                    'ncol_wall': float(np.mean(cause[_wall] == 2)),
                    'multi_wall': float(np.mean(cause[_wall] == 5)),
                    'none_wall': float(np.mean(cause[_wall] == 0))}
        print(f'  sheet {tag} t{t}: src={f["seed_source"]} abst={f["abstain_reason"]} frac={frac:.3f} cap={cap:.3f}')
    # clip
    lo, hi = CLIPS[tag]
    h, w = frames[lo].shape[:2]
    vw = cv2.VideoWriter(f'{OUT}/clip_{tag}_F_t{lo}-{hi}.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 8, (w,h))
    src_c = Counter(); pop = 0; frs = []; caps = []; reasons = Counter(); empty_c = 0
    for t in range(lo, hi+1):
        f = figs.get(t)
        if f is None: continue
        fr = frames[t].copy().astype(float)
        prob = np.asarray(f['prob'], float)
        fr[prob>0.5] = fr[prob>0.5]*0.35 + np.array([255,140,0])*0.65
        m = f['mask']
        cont = m & ~cv2.erode(m.astype(np.uint8), np.ones((3,3),np.uint8)).astype(bool)
        fr[cont] = [0,220,220]
        fr = np.clip(fr, 0, 255).astype(np.uint8)
        lab = f"t={t} {f['seed_source']} " + (f"frac={float(m.mean()):.2f}" if f['abstain_reason'] is None else f"abstain={f['abstain_reason']}")
        cv2.putText(fr, lab, (6,16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,0), 1, cv2.LINE_AA)
        vw.write(cv2.cvtColor(np.clip(fr,0,255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        src_c[f['seed_source']] += 1
        r = (f['seed_info'] or {}).get('reason')
        reasons[r] += 1
        if r == 'empty_candidates': empty_c += 1
        if f['abstain_reason'] is None:
            pop += 1; frs.append(float(m.mean()))
            pl = places.get(t)
            if pl is not None and len(pl):
                caps.append(float(np.mean(m[pl[:,1].astype(int).clip(0,h-1), pl[:,0].astype(int).clip(0,w-1)])))
    vw.release()
    stats[f'clip_{tag}'] = {'range': [lo,hi], 'n_frames': hi-lo+1, 'popped': pop,
        'abstained': hi-lo+1-pop, 'seed_source_breakdown': dict(src_c),
        'filter_reasons': dict(reasons), 'empty_candidates': empty_c,
        'median_frac_popped': float(np.median(frs)) if frs else None,
        'median_capture_popped': float(np.median(caps)) if caps else None,
        'motion_parallax_observable_frames': sum(
            1 for t in range(lo,hi+1)
            if int((((figs.get(t,{}).get('seed_info') or {}).get('cue_edges', {}) or {}).get('motion_parallax', 0) or 0)) > 0),
        'dord_figs': sum(1 for t in range(lo,hi+1) if figs.get(t,{}).get('depth_order_present')),
        'par_hard': {
            'par_hard_px_total': sum(int((figs.get(t,{}).get('seed_info') or {}).get('par_hard_px', 0) or 0) for t in range(lo,hi+1)),
            'par_frontier_vetoes_total': sum(int((figs.get(t,{}).get('seed_info') or {}).get('par_frontier_vetoes', 0) or 0) for t in range(lo,hi+1)),
            'par_stripped_px_total': sum(int((figs.get(t,{}).get('seed_info') or {}).get('par_stripped_px', 0) or 0) for t in range(lo,hi+1)),
            'frames_with_par_report': sum(1 for t in range(lo,hi+1) if 'par_hard_px' in (figs.get(t,{}).get('seed_info') or {}))}}
    print(f'  clip {tag} t{lo}-{hi}: popped {pop}/{hi-lo+1} {dict(src_c)}')
    return stats

def render_parallax_strip():
    """[Build Z8a.1 #1] synthetic parallax honesty strip:
    (a) lateral two-plane pan + VERIFIED EgoObs -> parallel flow
    ABSTAINS yaw_translation_ambiguity, 0 edges (the Z8a shortcut
    is closed: ego fit alone cannot witness no-rotation);
    (b) same flow + independent gyro witness -> observable,
    near>far sign-correct (raster shown);
    (c) convergent radial two-plane flow -> observable sign-
    correct WITHOUT any gyro witness (FOE branch);
    (d) pure yaw -> ego PLANAR_2D, dorsal abstains (0 false edges)."""
    from matching.m70.contracts import Place, PlaceMap, PlaceReadouts
    from matching.m70.dorsal import MotionField, Flow, GlobalMotion, motion_parallax_order, tracked
    from p6ext.ego import EgoRegime, classify_ego_regime
    from p6ext.figure import build_figure, rasterize_depth_order, seeds_from_points
    rng = np.random.default_rng(7)
    near = np.c_[rng.uniform(30, 610, 30), rng.uniform(30, 450, 30)]
    far = np.c_[rng.uniform(30, 610, 30), rng.uniform(30, 450, 30)]
    prev = np.vstack([near, far]); cur = prev.copy()
    cur[:30] += [12., 0.]; cur[30:] += [4., 0.]
    cur += rng.normal(0, 0.08, cur.shape)
    obs = classify_ego_regime(prev, cur, np.ones(len(prev), bool), (640, 480), noise_px=0.35)
    ids = [f"p{i}" for i in range(60)]
    places = tuple(Place(i, "v", "o", "sample", tuple(map(float, a)), (320., 240.), 200., 0., 0., 0., 0., 3, 8) for i, a in zip(ids, prev))
    ro = tuple(PlaceReadouts(i, (0.,)*17, (0.,)*8, (0.,)*10, (0.,)*24) for i in ids)
    pm = PlaceMap("v", "o", (320., 240.), 200., 30., places, ro)
    disp = {ids[i]: tuple(cur[i]-prev[i]) for i in range(60)}
    field = tracked(pm, disp)
    fw0 = {p: 0.0 for p in ids}
    cue_verified = motion_parallax_order(pm, field, GlobalMotion((320., 240.)), obs, fg_weights=fw0)
    cue_gyro = motion_parallax_order(pm, field, GlobalMotion((320., 240.)), obs, fg_weights=fw0, gyro_omega=(0.0, 0.0))
    cue_bare = motion_parallax_order(pm, field, GlobalMotion((320., 240.)), EgoRegime.TRANSLATION_PARALLAX, fg_weights=fw0)
    def _sign(cue):
        ok = tot = 0
        for e in cue.ordinal_edges:
            i, j = int(e.near_id[1:]), int(e.far_id[1:]); tot += 1; ok += int(i < 30 and j >= 30)
        return ok, tot
    ok_g, tot_g = _sign(cue_gyro)
    dord = rasterize_depth_order(cue_gyro, pm.places, (480, 640), support_radius=30.) if cue_gyro.observable else None
    # (c) convergent radial two-plane flow about the centre
    cen = np.array([320., 240.])
    cur_r = prev.copy()
    cur_r[:30] = cen + 1.05 * (prev[:30] - cen)
    cur_r[30:] = cen + 1.015 * (prev[30:] - cen)
    cur_r += rng.normal(0, 0.08, cur_r.shape)
    field_r = tracked(pm, {ids[i]: tuple(cur_r[i]-prev[i]) for i in range(60)})
    cue_rad = motion_parallax_order(pm, field_r, GlobalMotion((320., 240.)), obs, fg_weights=fw0)
    ok_r, tot_r = _sign(cue_rad)
    dord_r = rasterize_depth_order(cue_rad, pm.places, (480, 640), support_radius=30.) if cue_rad.observable else None
    # (d) pure yaw
    th = 0.02; Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    prev_y = prev[:40].copy()
    cur_y = (prev_y-cen)@Rm.T + cen + np.array([2., 0.]) + rng.normal(0, 0.08, prev_y.shape)
    obs_y = classify_ego_regime(prev_y, cur_y, np.ones(40, bool), (640, 480), noise_px=0.35)
    ids_y = [f"p{i}" for i in range(40)]
    pm_y = PlaceMap("v", "o", (320., 240.), 200., 30., places[:40], ro[:40])
    field_y = tracked(pm_y, {ids_y[i]: tuple(cur_y[i]-prev_y[i]) for i in range(40)})
    cue_y = motion_parallax_order(pm_y, field_y, GlobalMotion((320., 240.)), obs_y, fg_weights={p: 0.0 for p in ids_y})
    fig, axs = plt.subplots(1, 4, figsize=(19, 5))
    axs[0].set_facecolor("black")
    for i, a in enumerate(prev):
        c = "red" if i < 30 else "cyan"
        axs[0].plot(a[0], a[1], "o", color=c, ms=4)
        axs[0].arrow(a[0], a[1], (cur[i,0]-prev[i,0])/3, 0, color=c, head_width=3)
    axs[0].set_xlim(0, 640); axs[0].set_ylim(480, 0); axs[0].axis("off")
    axs[0].set_title(f"(a) lateral pan flow\nverified EgoObs: {cue_verified.abstain_reason} edges={len(cue_verified.ordinal_edges)}\nbare label: {cue_bare.abstain_reason}", fontsize=9)
    axs[1].imshow(dord, cmap="RdBu_r", vmin=-1, vmax=1) if dord is not None else axs[1].imshow(np.zeros((480,640)))
    axs[1].axis("off"); axs[1].set_title(f"(b) + gyro witness: observable={cue_gyro.observable}\nedges={len(cue_gyro.ordinal_edges)} sign={ok_g}/{tot_g}", fontsize=9)
    axs[2].imshow(dord_r, cmap="RdBu_r", vmin=-1, vmax=1) if dord_r is not None else axs[2].imshow(np.zeros((480,640)))
    axs[2].axis("off"); axs[2].set_title(f"(c) convergent radial, no gyro: {cue_rad.abstain_reason}\nobs={cue_rad.observable} edges={len(cue_rad.ordinal_edges)} sign={ok_r}/{tot_r}", fontsize=9)
    axs[3].set_facecolor("black")
    for i, a in enumerate(prev_y):
        axs[3].plot(a[0], a[1], "o", color="yellow", ms=4)
        v = cur_y[i]-prev_y[i]; axs[3].arrow(a[0], a[1], v[0]/3, v[1]/3, color="yellow", head_width=3)
    axs[3].set_xlim(0, 640); axs[3].set_ylim(480, 0); axs[3].axis("off")
    axs[3].set_title(f"(d) pure yaw -> ego {obs_y.regime.name}\ndorsal: {cue_y.abstain_reason} edges={len(cue_y.ordinal_edges)}", fontsize=9)
    fig.suptitle("Z8a.1 synthetic parallax honesty: parallel shortcut OFF (gyro witness only), convergent FOE branch live, pure yaw abstains (near != figure)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = f"{OUT}/synthetic_parallax_strip.png"
    fig.savefig(out, dpi=110); plt.close(fig)
    print(f"  parallax strip -> {out} verified_abstain={cue_verified.abstain_reason} gyro_edges={len(cue_gyro.ordinal_edges)} sign={ok_g}/{tot_g} radial_obs={cue_rad.observable} sign_r={ok_r}/{tot_r}")
    return {"verified_obs_abstain": cue_verified.abstain_reason,
            "verified_obs_edges": len(cue_verified.ordinal_edges),
            "bare_label_abstain": cue_bare.abstain_reason,
            "gyro_observable": bool(cue_gyro.observable),
            "gyro_n_edges": len(cue_gyro.ordinal_edges),
            "gyro_sign_correct": ok_g, "gyro_sign_total": tot_g,
            "radial_observable": bool(cue_rad.observable),
            "radial_abstain": cue_rad.abstain_reason,
            "radial_n_edges": len(cue_rad.ordinal_edges),
            "radial_sign_correct": ok_r, "radial_sign_total": tot_r,
            "yaw_ego_regime": obs_y.regime.name, "yaw_dorsal_abstain": cue_y.abstain_reason,
            "yaw_edges": len(cue_y.ordinal_edges)}

def render_l3_strip():
    """[Build Z8a L3] clipped-white readout: COLOUR blind at the paw
    (COLOUR[7]=1) while luminance validity keeps BOUNDARY[16]>0.05
    at the rim and STRUCTURE nonzero."""
    import types as _t
    from matching.m70 import placemap as PM
    from matching.m70 import frontend as FE
    from perception.filters import linear_grey
    h, w = 192, 256
    rng = np.random.default_rng(11)
    img = np.full((h, w, 3), 128, dtype=np.uint8)
    img = np.clip(img.astype(float) + rng.normal(0, 6, (h, w, 1)), 0, 255).astype(np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    blob = (xx-128)**2 + (yy-96)**2 <= 30**2
    img[blob] = (255, 255, 255)
    anchors, sigs, nodes = {}, {}, []; u = 0
    for y in range(8, h-4, 8):
        for x in range(8, w-4, 8):
            anchors[u] = (float(x), float(y)); cls = "Corner" if (x+y) % 2 == 0 else "Blob"
            sigs[u] = (cls, _t.SimpleNamespace(class_=cls.upper()))
            nodes.append(_t.SimpleNamespace(x=float(x), y=float(y), activity=0.5, theta=0.2, coh=0.7, scale_index=0, chroma=(0.0, 0.0))); u += 1
    field = _t.SimpleNamespace(nodes=tuple(nodes), maps={})
    graph = _t.SimpleNamespace(subgraph=_t.SimpleNamespace(anchor_of_node=anchors), sigs=sigs, node_positions={})
    pm = PM.build_place_map("unused", view_id="s:0", object_id="o/1", view_input=FE.ViewInput(FE.ViewFields(img, field), graph), descriptor_version="v1")  # [Part 3] was "v2"
    reads = {r.place_id: r for r in pm.readouts}
    rim_b16 = 0.0; centre_col7 = None; struct_rim = 0.0
    for p in pm.places:
        d = float(np.hypot(p.anchor[0]-128, p.anchor[1]-96)); r = reads[p.place_id]
        if d <= 10 and centre_col7 is None: centre_col7 = float(r.colour[7])
        if 20 <= d <= 42:
            rim_b16 = max(rim_b16, float(r.boundary[16])); struct_rim = max(struct_rim, float(np.linalg.norm(r.structure)))
    pc = PM._view_precompute(linear_grey(img), img, 8.0)  # [S2.2-4] bright_uniform_border kwarg removed
    fig, axs = plt.subplots(1, 4, figsize=(16, 4))
    axs[0].imshow(img); axs[0].set_title("clipped white paw on mid-grey", fontsize=9)
    axs[1].imshow(pc["valid"].astype(float), cmap="gray", vmin=0, vmax=1); axs[1].set_title(f"valid (luminance) centre={bool(pc['valid'][96,128])}", fontsize=9)
    axs[2].imshow(pc["valid_col"].astype(float), cmap="gray", vmin=0, vmax=1); axs[2].set_title(f"valid_col centre={bool(pc['valid_col'][96,128])}", fontsize=9)
    axs[3].imshow(pc["mag"], cmap="inferno"); axs[3].set_title(f"DiZenzo mag (lum grads on)\nrim BOUNDARY[16] max={rim_b16:.3f}", fontsize=9)
    for ax in axs: ax.axis("off")
    fig.suptitle(f"Z8b L3 decoupling: COLOUR[7]={centre_col7} (blind) | rim BOUNDARY[16]={rim_b16:.3f} | STRUCTURE norm={struct_rim:.3f}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    out = f"{OUT}/synthetic_l3_strip.png"
    fig.savefig(out, dpi=110); plt.close(fig)
    print(f"  L3 strip -> {out} col7={centre_col7} rimB16={rim_b16:.3f}")
    return {"centre_valid": bool(pc["valid"][96, 128]), "centre_valid_col": bool(pc["valid_col"][96, 128]),
            "centre_COLOUR7": centre_col7, "rim_BOUNDARY16_max": rim_b16, "rim_STRUCTURE_max": struct_rim}

def render_enclosure_strip():
    """[Build Z7h] synthetic screened-Poisson probe strip: edge map
    (top) and production _diffuse_enclosure output (bottom) for the
    calibration scenes.  Numbers in stats['synthetic_enclosure_probe']
    are computed through the production path."""
    HH, WW = 96, 128
    yy, xx = np.mgrid[0:HH, 0:WW]
    rC = np.sqrt((xx - 64) ** 2 + (yy - 48) ** 2)
    def ring(cx, cy, rad, val=1.0, gap=None):
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        e = np.zeros((HH, WW)); m = np.abs(rr - rad) <= 1.5
        if gap is not None:
            ang = np.degrees(np.arctan2(yy - cy, xx - cx))
            m &= ~((ang > gap[0]) & (ang < gap[1]))
        e[m] = val
        return e
    scenes = {}
    scenes['empty'] = np.zeros((HH, WW))
    b = np.zeros((HH, WW)); b[48, 40:89] = 1.0; scenes['bar_h'] = b
    b = np.zeros((HH, WW)); b[24:73, 64] = 1.0; scenes['bar_v'] = b
    scenes['ring_r6'] = ring(64, 48, 6)
    scenes['ring_r15'] = ring(64, 48, 15)
    scenes['ring_r28'] = ring(64, 48, 28)
    scenes['offcenter_r15'] = ring(32, 32, 15)
    scenes['open_C_r15'] = ring(64, 48, 15, gap=(-30, 30))
    scenes['soft_ring_0.5'] = ring(64, 48, 15, val=0.5)
    scenes['soft_ring_0.25'] = ring(64, 48, 15, val=0.25)
    e = ring(64, 48, 15); e[32:35, 63:66] = 0.0; scenes['ring_gap_3px'] = e
    scenes['border_touch_r18'] = ring(18, 18, 18)
    rng = np.random.default_rng(0)
    e = np.zeros((HH, WW))
    for _ in range(40):
        y, x = rng.integers(4, 92), rng.integers(4, 124)
        ln = int(rng.integers(2, 7)); v = float(rng.uniform(0.15, 0.30))
        if rng.random() < 0.5: e[y, x:x + ln] = v
        else: e[y:y + ln, x] = v
    scenes['clutter_speckles'] = e
    names = list(scenes)
    stats = {}
    fig, axs = plt.subplots(2, len(names), figsize=(2.1 * len(names), 4.6))
    for j, name in enumerate(names):
        edge = scenes[name]
        enc = _diffuse_enclosure((HH, WW), edge)
        axs[0][j].imshow(edge, cmap='gray', vmin=0, vmax=1)
        axs[0][j].set_title(name, fontsize=8)
        axs[1][j].imshow(enc, cmap='inferno', vmin=0, vmax=1)
        s = {}
        if name == 'empty':
            s['max'] = float(enc.max()); lab = f"max={s['max']:.3f}"
        elif name in ('bar_h', 'bar_v'):
            beh = enc[(yy >= 68) & (xx >= 40) & (xx < 89) & (yy < 88)] if name == 'bar_h' \
                else enc[(xx >= 84) & (yy >= 24) & (yy < 73) & (xx < 124)]
            s['p95_all'] = float(np.percentile(enc, 95))
            s['behind_p95'] = float(np.percentile(beh, 95))
            s['behind_max'] = float(beh.max())
            lab = f"beh p95={s['behind_p95']:.3f}"
        elif name.startswith('ring_r'):
            rad = int(name[6:]); inn = enc[rC <= rad * 0.5]
            s['in_mean'] = float(inn.mean())
            s['plateau_spread_p95_p5'] = float(np.percentile(inn, 95) - np.percentile(inn, 5))
            s['out_max'] = float(enc[rC >= rad + 8].max())
            lab = f"in={s['in_mean']:.2f} spr={s['plateau_spread_p95_p5']:.2f}"
        elif name == 'offcenter_r15':
            ro = np.sqrt((xx - 32) ** 2 + (yy - 32) ** 2)
            inn = enc[ro <= 7]; out = enc[ro >= 23]
            s['in_mean'] = float(inn.mean())
            s['plateau_spread_p95_p5'] = float(np.percentile(inn, 95) - np.percentile(inn, 5))
            s['out_mean'] = float(out.mean()); s['out_p95'] = float(np.percentile(out, 95))
            lab = f"in={s['in_mean']:.2f} outμ={s['out_mean']:.3f}"
        elif name == 'open_C_r15':
            s['in_mean'] = float(enc[rC <= 5].mean()); lab = f"in={s['in_mean']:.2f} (closed 0.83)"
        elif name.startswith('soft_ring'):
            s['contrast_in_minus_out'] = float(enc[rC <= 7].mean() - enc[rC >= 23].mean())
            lab = f"contrast={s['contrast_in_minus_out']:.2f}"
        elif name == 'ring_gap_3px':
            s['in_mean'] = float(enc[rC <= 7].mean()); lab = f"in={s['in_mean']:.2f}"
        elif name == 'border_touch_r18':
            rb = np.sqrt((xx - 18) ** 2 + (yy - 18) ** 2)
            s['in_mean'] = float(enc[rb <= 8].mean()); lab = f"in={s['in_mean']:.2f}"
        elif name == 'clutter_speckles':
            s['mean'] = float(enc.mean()); s['p95'] = float(np.percentile(enc, 95)); s['max'] = float(enc.max())
            lab = f"mean={s['mean']:.3f} p95={s['p95']:.2f}"
        axs[1][j].set_title(lab, fontsize=8)
        stats[name] = s
    for ax in axs.ravel(): ax.axis('off')
    fig.suptitle('synthetic screened-Poisson enclosure probe [Z7h]: edge (top) -> enclosure (bottom); '
                 'no box shadows / wakes; plateaus flat', fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = f"{OUT}/synthetic_enclosure_strip.png"
    fig.savefig(out, dpi=100); plt.close(fig)
    print(f"  enclosure strip -> {out}")
    return stats

allstats = {}
for tag in ('cat1','cat5','cat3','white'):
    print(f'== {tag}')
    allstats.update(render(tag))
allstats['synthetic_parallax'] = render_parallax_strip()
allstats['synthetic_l3_decoupling'] = render_l3_strip()
allstats['synthetic_enclosure_probe'] = render_enclosure_strip()
json.dump(allstats, open(f'{OUT}/stats.json','w'), indent=1)
print('ALL RENDER DONE ->', OUT)

```

### `scripts/make_z8d_scoreboard.py:1-100`

```python
"""[Build Z8d] side-by-side scoreboard assembler.

Reads per-stage fig-direct eval JSONs (Z7h / Z8a-fixed / Z8a.1 /
Z8d-Part1 / Z8d-final) from /tmp and writes scoreboard.json +
stats block for docs/verification/xray_z8d/findings.md.

Reporting contract (Z8d step 3):
* risk-coverage: coverage = popped/masks; risk reported as
  popped IoU mean AND wrong-mask count (popped with IoU < 0.10)
  -- abstentions are never silently averaged into "wrong";
* whole-frame baseline: IoU of the all-ones mask vs GT (= GT
  fraction), the do-nothing reference every stage must beat;
* pre- vs post-freeze split at each stage's freeze frame;
* all_frames (abstain = IoU 0) vs popped_only aggregations kept
  separate -- never mixed.
"""
import json, os, pickle, sys

STAGES = [
    ("Z7h", "/tmp/iou_z7h_{tag}.json", "/tmp/z7h_trace_{tag}.pkl"),
    ("Z8a-fixed", "/tmp/iou_z8af_{tag}.json", "/tmp/z8af_trace_{tag}.pkl"),
    ("Z8a.1", "/tmp/iou_z8a1_{tag}.json", "/tmp/z8a1_trace_{tag}.pkl"),
    ("Z8d-Part1", "/tmp/iou_z8d1_{tag}.json", "/tmp/z8d1_trace_{tag}.pkl"),
    ("Z8d", "/tmp/iou_z8d_{tag}.json", "/tmp/z8d_trace_{tag}.pkl"),
]
TAGS = ["cat1", "cat5", "cat3", "white"]


def _freeze_frame(pkl):
    try:
        with open(pkl, "rb") as f:
            d = pickle.load(f)
        ff = d.get("freeze_frame")
        return int(ff) if ff is not None else None
    except Exception:
        return None


def _agg(rows):
    if not rows:
        return None
    popped = [r for r in rows if r["status"] == "popped"]
    wrong = [r for r in popped if r["iou"] < 0.10]
    return {
        "n": len(rows),
        "n_popped": len(popped),
        "coverage": len(popped) / len(rows),
        "iou_mean_all_frames": sum(r["iou"] for r in rows) / len(rows),
        "iou_median_all_frames": sorted(r["iou"] for r in rows)[len(rows) // 2]
        if len(rows) % 2 else 0.5 * (sorted(r["iou"] for r in rows)[len(rows) // 2 - 1]
                                     + sorted(r["iou"] for r in rows)[len(rows) // 2]),
        "iou_mean_popped_only": (sum(r["iou"] for r in popped) / len(popped)
                                 if popped else None),
        "n_wrong_masks_iou_lt_0.10": len(wrong),
        "whole_frame_baseline_iou_mean": sum(r["gt_frac"] for r in rows) / len(rows),
    }


def main(out_path):
    board = {}
    for tag in TAGS:
        board[tag] = {}
        for stage, jpat, ppat in STAGES:
            jp, pp = jpat.format(tag=tag), ppat.format(tag=tag)
            # Z8d-Part1 cat5 was re-evaluated after tier-C (z8d1b)
            alt = jp.replace("iou_z8d1_", "iou_z8d1b_")
            if stage == "Z8d-Part1" and os.path.exists(alt):
                jp = alt
            if stage == "Z8d-Part1" and tag == "cat5":
                pp = "/tmp/z8d1b_trace_cat5.pkl"
            if not os.path.exists(jp):
                continue
            rows = json.load(open(jp))["rows"]
            ff = _freeze_frame(pp)
            entry = _agg(rows)
            entry["freeze_frame"] = ff
            entry["rows"] = {int(r["t"]): r["iou"] for r in rows}
            if ff is not None:
                entry["pre_freeze_all_frames"] = _agg(
                    [r for r in rows if r["t"] < ff])
                entry["post_freeze_all_frames"] = _agg(
                    [r for r in rows if r["t"] >= ff])
            board[tag][stage] = entry
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(board, open(out_path, "w"), indent=1)
    # console table
    for tag in TAGS:
        print(f"== {tag}")
        for stage, e in board[tag].items():
            print(f"  {stage:10s} freeze={e['freeze_frame']} "
                  f"all={e['iou_mean_all_frames']:.3f} "
                  f"popOnly={e['iou_mean_popped_only']} "
                  f"cov={e['coverage']:.2f} wrong={e['n_wrong_masks_iou_lt_0.10']} "
                  f"wholeFrame={e['whole_frame_baseline_iou_mean']:.3f}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1
         else "docs/verification/xray_z8d/scoreboard.json")

```

### `scripts/make_z95_scoreboard.py:1-127`

```python
"""[Build Z9.5] scoreboard assembler against CORRECTED GT masks.

Same protocol as scripts/make_z9_scoreboard.py (risk-coverage,
whole-frame baseline, pre/post-freeze split, all_frames vs
popped_only -- never mixed), stages regenerated under Z9.5
production defaults with L10 OFF:

  Z9.5_unprompted             (border witness ON, production)
  Z9.5_prompted               (GT fg_mask prompt until slot-0
                               freeze, cap 60f -- separate rows)
  Z9.5_unprompted_borderOFF   (border witness ablated OFF)

Reads /tmp/z95_traces/iou_<stage>_<tag>.json (eval_figure_iou.py
--fig-iou) + trace pkls; writes
docs/verification/xray_z9_5/scoreboard.json and stats.json
(freeze_frame / crashes / frames_run / static_matched_total /
bank_size per tag x stage).  Z9 reference rows live in
docs/verification/xray_z9/scoreboard.json (read in findings).
"""
import json, os, pickle, sys

STAGES = [
    ("Z9.5_unprompted", "/tmp/z95_traces/iou_unp_{tag}.json", "/tmp/z95_traces/unp_{tag}.pkl"),
    ("Z9.5_prompted", "/tmp/z95_traces/iou_pro_{tag}.json", "/tmp/z95_traces/pro_{tag}.pkl"),
    ("Z9.5_unprompted_borderOFF", "/tmp/z95_traces/iou_boff_{tag}.json", "/tmp/z95_traces/boff_{tag}.pkl"),
]
TAGS = ["cat1", "cat5", "cat3", "white"]


def _freeze_frame(pkl):
    try:
        with open(pkl, "rb") as f:
            d = pickle.load(f)
        ff = d.get("freeze_frame")
        return int(ff) if ff is not None else None
    except Exception:
        return None


def _agg(rows):
    if not rows:
        return None
    popped = [r for r in rows if r["status"] == "popped"]
    wrong = [r for r in popped if r["iou"] < 0.10]
    med = sorted(r["iou"] for r in rows)
    n = len(med)
    median = med[n // 2] if n % 2 else 0.5 * (med[n // 2 - 1] + med[n // 2])
    return {
        "n": n, "n_popped": len(popped),
        "coverage": len(popped) / n,
        "iou_mean_all_frames": sum(r["iou"] for r in rows) / n,
        "iou_median_all_frames": median,
        "iou_mean_popped_only": (sum(r["iou"] for r in popped) / len(popped)
                                 if popped else None),
        "n_wrong_masks_iou_lt_0.10": len(wrong),
        "whole_frame_baseline_iou_mean": sum(r["gt_frac"] for r in rows) / n,
    }


def main(out_path):
    board = {}
    for tag in TAGS:
        board[tag] = {}
        for stage, jpat, ppat in STAGES:
            jp, pp = jpat.format(tag=tag), ppat.format(tag=tag)
            if not os.path.exists(jp):
                continue
            rows = json.load(open(jp))["rows"]
            ff = _freeze_frame(pp)
            entry = _agg(rows)
            entry["freeze_frame"] = ff
            entry["rows"] = {int(r["t"]): r["iou"] for r in rows}
            entry["status"] = {int(r["t"]): r["status"] for r in rows}
            if ff is not None:
                entry["pre_freeze_all_frames"] = _agg(
                    [r for r in rows if r["t"] < ff])
                entry["post_freeze_all_frames"] = _agg(
                    [r for r in rows if r["t"] >= ff])
            board[tag][stage] = entry
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(board, open(out_path, "w"), indent=1)
    # stats.json: per tag x stage trace counters (Z9 schema)
    stats = {}
    for tag in TAGS:
        stats[tag] = {}
        for stage, _jpat, ppat in STAGES:
            pp = ppat.format(tag=tag)
            if not os.path.exists(pp):
                continue
            try:
                with open(pp, "rb") as f:
                    d = pickle.load(f)
            except Exception:
                continue
            sm_total = 0
            for fig in (d.get("figures") or {}).values():
                si = fig.get("seed_info") or {}
                sm_total += int(si.get("static_matched", 0) or 0)
            stats[tag][stage] = {
                "freeze_frame": d.get("freeze_frame"),
                "crashes": d.get("crashes"),
                "frames_run": d.get("frames_run"),
                "static_matched_total": sm_total,
                "bank_size": len(d.get("bank") or []),
                "prompted": bool(d.get("prompted")),
                "border_witness": d.get("border_witness"),
                "l10_enabled": d.get("l10_enabled"),
            }
    stats_path = os.path.join(os.path.dirname(out_path), "stats.json")
    json.dump(stats, open(stats_path, "w"), indent=1)
    print(f"wrote {stats_path}")
    for tag in TAGS:
        print(f"== {tag}")
        for stage, e in board[tag].items():
            po = e["iou_mean_popped_only"]
            print(f"  {stage:24s} freeze={e['freeze_frame']} "
                  f"all={e['iou_mean_all_frames']:.3f} "
                  f"popOnly={po if po is None else round(po,3)} "
                  f"cov={e['coverage']:.2f} "
                  f"wrong={e['n_wrong_masks_iou_lt_0.10']} "
                  f"wholeFrame={e['whole_frame_baseline_iou_mean']:.3f}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1
         else "docs/verification/xray_z9_5/scoreboard.json")

```

### `scripts/make_z9_scoreboard.py:1-98`

```python
"""[Build Z9] scoreboard assembler against CORRECTED Part 1 masks.

Reads per-stage fig-direct eval JSONs (/tmp/z9_traces/iou_<stage>_
<tag>.json, produced by eval_figure_iou.py --fig-iou on regenerated
stage traces) + trace pkls for freeze frames, writes
docs/verification/xray_z9/scoreboard.json with risk-coverage
(coverage, wrong IoU<0.10), whole-frame baseline, pre/post-freeze
split, and all_frames vs popped_only aggregations -- never mixed.

Stages: Z7h (40a0fb8), Z8a-fixed (f1f4517), Z8a.1 (04ba97f),
Z8d_L10on (bdd356a archive; its trace harness hard-enabled the
L10 ego exclusion -- labeled L10=on per Z9 Part 0.1, production
default is off).  Prompted-enrollment runs (Z9 Part 3) are merged
under a separate "prompted_enroll_fgmask" stage key when their
eval JSONs exist (/tmp/z9_traces/iou_prompted_<tag>.json) --
unprompted and prompted rows are never mixed.
"""
import json, os, pickle, sys

STAGES = [
    ("Z7h", "/tmp/z9_traces/iou_z7h_{tag}.json", "/tmp/z9_traces/z7h_trace_{tag}.pkl"),
    ("Z8a-fixed", "/tmp/z9_traces/iou_z8af_{tag}.json", "/tmp/z9_traces/z8af_trace_{tag}.pkl"),
    ("Z8a.1", "/tmp/z9_traces/iou_z8a1_{tag}.json", "/tmp/z9_traces/z8a1_trace_{tag}.pkl"),
    ("Z8d_L10on", "/tmp/z9_traces/iou_z8d_{tag}.json", "/tmp/z9_traces/z8d_trace_{tag}.pkl"),
    ("Z9_unprompted", "/tmp/z9_traces/iou_z9_{tag}.json", "/tmp/z9_traces/z9_trace_{tag}.pkl"),
    ("prompted_enroll_fgmask", "/tmp/z9_traces/iou_prompted_{tag}.json", "/tmp/z9_traces/prompted_trace_{tag}.pkl"),
]
TAGS = ["cat1", "cat5", "cat3", "white"]


def _freeze_frame(pkl):
    try:
        with open(pkl, "rb") as f:
            d = pickle.load(f)
        ff = d.get("freeze_frame")
        return int(ff) if ff is not None else None
    except Exception:
        return None


def _agg(rows):
    if not rows:
        return None
    popped = [r for r in rows if r["status"] == "popped"]
    wrong = [r for r in popped if r["iou"] < 0.10]
    med = sorted(r["iou"] for r in rows)
    n = len(med)
    median = med[n // 2] if n % 2 else 0.5 * (med[n // 2 - 1] + med[n // 2])
    return {
        "n": n, "n_popped": len(popped),
        "coverage": len(popped) / n,
        "iou_mean_all_frames": sum(r["iou"] for r in rows) / n,
        "iou_median_all_frames": median,
        "iou_mean_popped_only": (sum(r["iou"] for r in popped) / len(popped)
                                 if popped else None),
        "n_wrong_masks_iou_lt_0.10": len(wrong),
        "whole_frame_baseline_iou_mean": sum(r["gt_frac"] for r in rows) / n,
    }


def main(out_path):
    board = {}
    for tag in TAGS:
        board[tag] = {}
        for stage, jpat, ppat in STAGES:
            jp, pp = jpat.format(tag=tag), ppat.format(tag=tag)
            if not os.path.exists(jp):
                continue
            rows = json.load(open(jp))["rows"]
            ff = _freeze_frame(pp)
            entry = _agg(rows)
            entry["freeze_frame"] = ff
            entry["rows"] = {int(r["t"]): r["iou"] for r in rows}
            entry["status"] = {int(r["t"]): r["status"] for r in rows}
            if ff is not None:
                entry["pre_freeze_all_frames"] = _agg(
                    [r for r in rows if r["t"] < ff])
                entry["post_freeze_all_frames"] = _agg(
                    [r for r in rows if r["t"] >= ff])
            board[tag][stage] = entry
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(board, open(out_path, "w"), indent=1)
    for tag in TAGS:
        print(f"== {tag}")
        for stage, e in board[tag].items():
            po = e["iou_mean_popped_only"]
            print(f"  {stage:24s} freeze={e['freeze_frame']} "
                  f"all={e['iou_mean_all_frames']:.3f} "
                  f"popOnly={po if po is None else round(po,3)} "
                  f"cov={e['coverage']:.2f} "
                  f"wrong={e['n_wrong_masks_iou_lt_0.10']} "
                  f"wholeFrame={e['whole_frame_baseline_iou_mean']:.3f}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1
         else "docs/verification/xray_z9/scoreboard.json")

```

### `scripts/mine_atom_tracks.py:1-399`

```python
#!/usr/bin/env python3
"""Mine LK track pairs for Percept6 Learned Atoms (Part 2).

The ONLY place cv2 (PyrLK) is used - strictly scripts-only,
single-threaded for determinism.  Detector + all schema/pairing
rules live in ``matching/atoms/`` (pure NumPy/SciPy); this script
is glue: decode frames, step LK chains frame-to-frame, and at
each keyframe hand detections + LK endpoints + patch photometric
deltas to ``tracks.SessionBuilder``.  Zero masks (enforced by the
library, fail-closed).

Usage:
    python scripts/mine_atom_tracks.py cat1.mov cat3.mov cat5.mov \
        --out atoms_mining --max-frames 300
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict

import numpy as np

import cv2  # scripts-only: never import from matching/atoms
cv2.setNumThreads(1)

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

from matching.atoms import detector, tracks  # noqa: E402

LK_WIN = (25, 25)
LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)

#: spec v11.0 dual FB gates: per-step chain max <= 1.0 px (the
#: builder's step_fb_err gate) AND direct keyframe->frame->
#: keyframe LK FB <= 1.5 px across the whole gap.  The direct
#: error is folded onto the step scale (direct * 1.0/1.5) so the
#: single schema field enforces both.  A direct track that LK
#: cannot measure at all (status=0, common on legitimately
#: deforming texture) folds NOTHING: absence of a measurement is
#: not a bad measurement, and the chained per-step FB remains
#: the fallback evidence.
KF_DIRECT_FB_MAX = 1.5
STEP_FB_MAX_LK = 1.0
_KF_FB_SCALE = STEP_FB_MAX_LK / KF_DIRECT_FB_MAX
_KF_FB_CAP = 3.0 * KF_DIRECT_FB_MAX


def _to_grey(frame_bgr: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return g.astype(np.float32) / 255.0


_OFFSET_CACHE: Dict = {}


def _disk_offsets(radius: float, stride: int = 2) -> np.ndarray:
    key = (float(radius), int(stride))
    if key not in _OFFSET_CACHE:
        r = int(np.ceil(radius))
        yy, xx = np.mgrid[-r:r + 1:stride, -r:r + 1:stride]
        m = (xx.astype(np.float64) ** 2 + yy.astype(np.float64) ** 2
             <= float(radius) ** 2)
        _OFFSET_CACHE[key] = np.column_stack(
            [xx[m].astype(int), yy[m].astype(int)])
    return _OFFSET_CACHE[key]


def _photo_deltas(log_a: np.ndarray, log_b: np.ndarray,
                  grey_a: np.ndarray, grey_b: np.ndarray,
                  anchor_pos: dict, incoming: dict,
                  radii: dict) -> Dict[int, float]:
    """Median |d log-lum| over each point's disk (both-valid pixels),
    comparing the PREVIOUS KEYFRAME patch at the anchor row position
    vs the CURRENT keyframe.  Two motion compensations are computed
    and the SMALLER median taken [Audit C9]: (a) global-affine warp
    of the current frame into the previous keyframe, both patches
    sampled at the anchor (accurate for camera motion, but a
    single global warp mis-aligns a moving foreground); (b) the
    current patch sampled at the point's own LK ENDPOINT (per-point
    motion, but edge-sensitive).  Genuine exposure/blur change
    raises BOTH medians, so the min stays sensitive to real
    photometric change while suppressing motion artifacts.

    MEDIAN, not mean: exposure/blur shifts move the whole disk,
    while a few-px endpoint error on high-frequency texture moves
    only edge pixels - the median responds to the former and is
    robust to the latter.  Shadow pixels (grey <= 0.01 in either
    frame) are excluded so log-noise in the dark cannot masquerade
    as photometric change."""
    h, w = log_a.shape
    out: Dict[int, float] = {}
    pids_all = [p for p in incoming if p in anchor_pos]
    if len(pids_all) >= 3:
        try:
            A = tracks.fit_affine_ls(
                np.array([anchor_pos[p] for p in pids_all],
                         dtype=np.float64),
                np.array([(incoming[p][0], incoming[p][1])
                          for p in pids_all], dtype=np.float64))
            log_bw = cv2.warpAffine(
                log_b, A.astype(np.float64), (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE)
            grey_bw = cv2.warpAffine(
                grey_b, A.astype(np.float64), (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE)
        except Exception:
            log_bw, grey_bw = log_b, grey_b
    else:
        log_bw, grey_bw = log_b, grey_b
    by_radius: Dict[float, list] = {}
    for pid, (ex, ey, _fb) in incoming.items():
        by_radius.setdefault(float(radii[pid]), []).append(pid)
    for radius, pids in by_radius.items():
        offs = _disk_offsets(radius)
        ox, oy = offs[:, 0][None, :], offs[:, 1][None, :]
        ax = np.array([anchor_pos[p][0] for p in pids])[:, None]
        ay = np.array([anchor_pos[p][1] for p in pids])[:, None]
        bx = np.array([incoming[p][0] for p in pids])[:, None]
        by = np.array([incoming[p][1] for p in pids])[:, None]
        xa, ya = np.round(ax).astype(int) + ox, np.round(ay).astype(int) + oy
        xb, yb = np.round(bx).astype(int) + ox, np.round(by).astype(int) + oy
        va = (xa >= 0) & (xa < w) & (ya >= 0) & (ya < h)
        both = va
        la = log_a[np.clip(ya, 0, h - 1), np.clip(xa, 0, w - 1)]
        lb = log_bw[np.clip(ya, 0, h - 1), np.clip(xa, 0, w - 1)]
        ga = grey_a[np.clip(ya, 0, h - 1), np.clip(xa, 0, w - 1)]
        gb = grey_bw[np.clip(ya, 0, h - 1), np.clip(xa, 0, w - 1)]
        ok = both & (ga > 0.01) & (gb > 0.01)
        diff = np.where(ok, np.abs(lb - la), np.nan)
        cnt = ok.sum(axis=1)
        with np.errstate(all="ignore"):
            med = np.nanmedian(diff, axis=1)
        # (b) endpoint-sampled comparison on the unwarped frame
        vb = (xb >= 0) & (xb < w) & (yb >= 0) & (yb < h)
        lb2 = log_b[np.clip(yb, 0, h - 1), np.clip(xb, 0, w - 1)]
        gb2 = grey_b[np.clip(yb, 0, h - 1), np.clip(xb, 0, w - 1)]
        ok2 = va & vb & (ga > 0.01) & (gb2 > 0.01)
        diff2 = np.where(ok2, np.abs(lb2 - la), np.nan)
        cnt2 = ok2.sum(axis=1)
        with np.errstate(all="ignore"):
            med2 = np.nanmedian(diff2, axis=1)
        for i, pid in enumerate(pids):
            cands = []
            if cnt[i] >= 8 and np.isfinite(med[i]):
                cands.append(float(med[i]))
            if cnt2[i] >= 8 and np.isfinite(med2[i]):
                cands.append(float(med2[i]))
            out[pid] = min(cands) if cands else 0.0
    return out


def _lk_step(prev_grey_u8: np.ndarray, grey_u8: np.ndarray,
             active: dict, chain_fb: dict):
    """One PyrLK step + backward check; updates active/chain_fb in place."""
    if not active:
        return
    pids = sorted(active)
    pts = np.array([active[p] for p in pids], dtype=np.float32).reshape(-1, 1, 2)
    nxt, status, _err = cv2.calcOpticalFlowPyrLK(
        prev_grey_u8, grey_u8, pts, None, winSize=LK_WIN, maxLevel=3,
        criteria=LK_CRITERIA)
    if nxt is None or status is None:
        active.clear()
        chain_fb.clear()
        return
    back, bstatus, _e2 = cv2.calcOpticalFlowPyrLK(
        grey_u8, prev_grey_u8, nxt, None, winSize=LK_WIN, maxLevel=3,
        criteria=LK_CRITERIA)
    if back is None or bstatus is None:
        active.clear()
        chain_fb.clear()
        return
    nxt2 = nxt.reshape(-1, 2).astype(np.float64)
    back2 = back.reshape(-1, 2).astype(np.float64) if back is not None \
        else np.full_like(nxt2, np.nan)
    fb = np.linalg.norm(back2 - pts.reshape(-1, 2).astype(np.float64),
                        axis=1)
    ok = (status.reshape(-1).astype(bool)
          & bstatus.reshape(-1).astype(bool) & np.isfinite(fb))
    new_active, new_fb = {}, {}
    for i, pid in enumerate(pids):
        if ok[i]:
            new_active[pid] = nxt2[i]
            new_fb[pid] = max(float(chain_fb.get(pid, 0.0)), float(fb[i]))
    active.clear()
    active.update(new_active)
    chain_fb.clear()
    chain_fb.update(new_fb)


def _direct_kf_fb(prev_kf_u8: np.ndarray, grey_u8: np.ndarray,
                  anchor_pos: dict, incoming: dict) -> Dict[int, float]:
    """Direct prev-keyframe -> current -> prev-keyframe LK FB errors
    (px) for the fed chains, seeded at their ANCHOR positions.
    Catches smooth multi-frame drift that the per-step FB max
    cannot see.  Only MEASURABLE tracks are reported: a failed
    direct track (expected on deforming texture even for perfect
    chains) is omitted so the caller folds nothing - the chained
    per-step FB remains the fallback evidence, not a cap penalty."""
    pids = sorted(incoming)
    if not pids:
        return {}
    pts0 = np.array([anchor_pos[p] for p in pids],
                    dtype=np.float32).reshape(-1, 1, 2)
    fwd, st, _e = cv2.calcOpticalFlowPyrLK(
        prev_kf_u8, grey_u8, pts0, None, winSize=LK_WIN, maxLevel=3,
        criteria=LK_CRITERIA)
    if fwd is None or st is None:
        return {}
    back, bst, _e2 = cv2.calcOpticalFlowPyrLK(
        grey_u8, prev_kf_u8, fwd, None, winSize=LK_WIN, maxLevel=3,
        criteria=LK_CRITERIA)
    if back is None or bst is None:
        return {}
    fb = np.linalg.norm(
        back.reshape(-1, 2).astype(np.float64)
        - pts0.reshape(-1, 2).astype(np.float64), axis=1)
    ok = (st.reshape(-1).astype(bool) & bst.reshape(-1).astype(bool)
          & np.isfinite(fb))
    return {p: float(min(fb[i], _KF_FB_CAP))
            for i, p in enumerate(pids) if ok[i]}


def mine_video(path: str, *, gap: int = 8, stride: int = 1,
               max_frames=None, max_points_per_tier: int = 700,
               grid_spacing_frac: float = 1.25,
               instance_group=None, labelled: bool = True,
               max_carried_streak: int = 3):
    session_id = os.path.splitext(os.path.basename(path))[0]
    group = (instance_group if instance_group is not None
             else (session_id if labelled else None))
    builder = tracks.SessionBuilder(session_id, group)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit("cannot open video %r" % path)
    active: dict = {}
    chain_fb: dict = {}
    anchor_pos: dict = {}
    radii: dict = {}
    carried_streak: dict = {}
    prev_grey_u8 = None
    prev_kf_log = None
    prev_kf_grey = None
    prev_kf_u8 = None
    frame_idx = -1
    proc_idx = -1
    n_keyframes = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if max_frames is not None and frame_idx >= int(max_frames):
                break
            if stride > 1 and frame_idx % stride:
                continue
            proc_idx += 1
            grey = _to_grey(frame)
            grey_u8 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            #: keyframes counted in PROCESSED frames: with stride>1
            #: the old frame_idx % gap test silently stretched the
            #: gap to lcm(gap, stride).
            is_kf = (proc_idx % max(1, gap) == 0)
            if prev_grey_u8 is not None and active:
                _lk_step(prev_grey_u8, grey_u8, active, chain_fb)
            prev_grey_u8 = grey_u8
            if not is_kf:
                continue
            n_keyframes += 1
            dets = detector.detect(
                grey, max_points_per_tier=max_points_per_tier,
                grid_spacing_frac=grid_spacing_frac)
            if n_keyframes == 1:
                rows = builder.add_keyframe(frame_idx, dets)
            else:
                incoming = {pid: (float(xy[0]), float(xy[1]),
                                  float(chain_fb.get(pid, 0.0)))
                            for pid, xy in active.items()
                            if pid in anchor_pos}
                direct_fb = _direct_kf_fb(prev_kf_u8, grey_u8,
                                          anchor_pos, incoming)
                incoming = {
                    pid: (x, y, max(
                        fb, direct_fb[pid] * _KF_FB_SCALE)
                        if pid in direct_fb else fb)
                    for pid, (x, y, fb) in incoming.items()}
                log_b = np.log(np.maximum(grey, 1e-3))
                pdeltas = _photo_deltas(prev_kf_log, log_b, prev_kf_grey,
                                        grey, anchor_pos, incoming, radii)
                rows = builder.add_keyframe(frame_idx, dets,
                                            incoming=incoming,
                                            photo_deltas=pdeltas)
            prev_kf_log = np.log(np.maximum(grey, 1e-3))
            prev_kf_grey = grey
            prev_kf_u8 = grey_u8
            active = {r.point_id: np.array([r.x, r.y], dtype=np.float64)
                      for r in rows}
            chain_fb = {r.point_id: 0.0 for r in rows}
            anchor_pos = {r.point_id: (float(r.x), float(r.y))
                          for r in rows}
            radii = {r.point_id: float(r.radius) for r in rows}
            carried_streak = {
                r.point_id: (carried_streak.get(r.point_id, 0) + 1
                             if r.carried else 0) for r in rows}
            # retire chains LK keeps alive but the detector has not
            # re-found for several keyframes (zombie bound)
            for pid in [p for p, s in carried_streak.items()
                        if s >= int(max_carried_streak)]:
                active.pop(pid, None)
                anchor_pos.pop(pid, None)
                radii.pop(pid, None)
                chain_fb.pop(pid, None)
            if n_keyframes % 10 == 0:
                print("  [%s] keyframe %d (frame %d): %d rows, "
                      "%d pairs so far" % (session_id, n_keyframes,
                                           frame_idx, len(builder.rows),
                                           len(builder.pairs)),
                      file=sys.stderr)
    finally:
        cap.release()
    rows, pairs = builder.finalize()
    return session_id, rows, pairs


def _write_jsonl(path: str, records) -> None:
    import dataclasses
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(dataclasses.asdict(rec)) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default="atoms_mining")
    ap.add_argument("--gap", type=int, default=8,
                    help="keyframe gap in frames")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--max-points-per-tier", type=int, default=700)
    ap.add_argument("--grid-spacing-frac", type=float, default=1.25)
    ap.add_argument("--max-carried-streak", type=int, default=3)
    ap.add_argument("--unlabelled", action="store_true",
                    help="instance_group=None (fit-view-spread only)")
    ap.add_argument("--group", action="append", default=[],
                    metavar="STEM=GROUP",
                    help="map a video stem to an instance_group "
                         "(repeatable; default: stem itself)")
    args = ap.parse_args(argv)
    group_map: Dict[str, str] = {}
    for item in args.group:
        if "=" not in item:
            ap.error("--group expects STEM=GROUP, got %r" % item)
        k, v = item.split("=", 1)
        group_map[k.strip()] = v.strip()
    os.makedirs(args.out, exist_ok=True)
    sessions, all_pairs = [], []
    for path in args.videos:
        stem = os.path.splitext(os.path.basename(path))[0]
        sid, rows, pairs = mine_video(
            path, gap=args.gap, stride=args.stride,
            max_frames=args.max_frames,
            max_points_per_tier=args.max_points_per_tier,
            grid_spacing_frac=args.grid_spacing_frac,
            instance_group=group_map.get(stem),
            labelled=not args.unlabelled,
            max_carried_streak=args.max_carried_streak)
        _write_jsonl(os.path.join(args.out, "%s_rows.jsonl" % sid), rows)
        _write_jsonl(os.path.join(args.out, "%s_pairs.jsonl" % sid), pairs)
        sessions.append(sid)
        all_pairs.extend(pairs)
        carried = sum(1 for r in rows if r.carried)
        print("%s: rows=%d (carried=%d, support=%d) pairs=%d"
              % (sid, len(rows), carried, tracks.support_count(rows),
                 len(pairs)))
    report = tracks.yield_report(all_pairs, sessions)
    print("\nper-session per-channel positives:")
    for s in sessions:
        print("  %-8s %s" % (s, {c: report.counts[(s, c)]
                                 for c in tracks.CHANNELS}))
    print("median positives/channel/session: %s" % report.medians)
    low = [c for c, v in report.medians.items() if v < 50]
    if low:
        print("WARNING: median < 50 for %s - yield below Part-2 "
              "smoke criterion" % ", ".join(low))
        return 2
    print("smoke criterion met (all channel medians >= 50)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

```

### `scripts/pc_eval_build_f.py:1-827`

```python
#!/usr/bin/env python3
"""Build F2 PC handoff runner: one atomic FIT-only v2 calibration + 2 fast
diagnostics + compact same-category smoke check.

This script is intentionally compact and disk-cached.  It does NOT run
multi-axis sweeps.  A non-time-limited PC run does exactly:

1. ONE atomic v2 FIT-only calibration on ``eth_1_1..eth_8_1`` (strictly
   disjoint from CONFIRM): fits ``READOUT_SCALES`` and
   ``READOUT_TEMPERATURE``, then fits weighted-PAVA ``LLR(coverage)`` and
   ``LLR(dustbin)`` at ``c_out = 0`` from same-category + cross-category FIT
   pairs and writes ``fit.json``.
2. Phase 3 Diagnostic #1 -- Motif ``|LLR|`` distribution fitted on FIT;
   recommends parking motifs if ``|LLR| ~ 0``.
3. Phase 3 Diagnostic #2 -- post-affine residual distribution on confirm
   same-object 000-000 -> 090-022 turns: quantifies plane vs smooth depth vs
   occlusion discontinuity residuals to size ``dorsal.orbit_depth`` / bounded
   local warp follow-up.
4. Compact same-category smoke check (``--per-category 3``): per-channel +
   combined correlation matrix (COLOUR<->SURFACE and BOUNDARY<->STRUCTURE
   decorrelation) and ``vote_conflict`` rate.

Example (from the repository root):

    python scripts/pc_eval_build_f.py --cache-dir pc_eval_build_f_cache \
        --size 128 --per-category 3

All image-derived views and geometries are cached under ``--cache-dir``;
repeated runs reuse them and reuse ``fit.json`` unless ``--refit``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matching.m70 import CHANNELS, contracts as CT                   # noqa: E402
from matching.m70 import calibration as CAL                          # noqa: E402
from matching.m70 import continuity as CON                           # noqa: E402
from matching.m70 import correspondence as COR                      # noqa: E402
from matching.m70 import diagnostics as DIAG                        # noqa: E402
from matching.m70 import evaluation as EV                           # noqa: E402
from matching.m70 import frontend                                   # noqa: E402
from matching.m70 import motifs as MO                               # noqa: E402
from matching.m70 import digests as DG                               # noqa: E402
from matching.m70 import placemap as PM                             # noqa: E402
from matching.m70.recognition import ViewGraph                      # noqa: E402

FIT_FOLDER = "1"
CONFIRM_FOLDERS = ("2", "3", "4", "5", "6", "7", "8", "9", "10")
DEFAULT_SIZE = 128


# --------------------------------------------------------------- utilities
def _sha1(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()


def _json_write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache-dir", default="pc_eval_build_f_cache",
                    help="disk cache directory for images, views and fit.json")
    ap.add_argument("--out", default=None,
                    help="results JSON (default: <cache-dir>/results.json)")
    ap.add_argument("--eth-path", default=None,
                    help="ETH-80 directory (default: ETH80_PATH/auto)")
    ap.add_argument("--size", type=int, default=DEFAULT_SIZE)
    ap.add_argument("--per-category", type=int, default=3,
                    help="confirm objects per category for smoke check "
                         "(default 3; must be >= 2)")
    ap.add_argument("--max-pairs", type=int, default=64,
                    help="deterministic cap on same-category smoke pairs")
    ap.add_argument("--refit", action="store_true",
                    help="refit FIT-only v2 calibration even if fit.json exists")
    return ap.parse_args(argv)


# ------------------------------------------------------- ETH-80 discovery
def _find_eth80(explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_dir():
            return p
        raise FileNotFoundError("--eth-path not found: %s" % explicit)
    p = EV.find_eth80()
    if p is None:
        raise FileNotFoundError(
            "ETH-80 not reachable; pass --eth-path or set ETH80_PATH")
    return Path(p)


def _category_folders(eth: Path, cat: str) -> List[Path]:
    d = eth / cat
    folders = [f for f in d.iterdir()
               if f.is_dir() and f.name.lower() != "maps"
               and any(f.glob("*.png"))]
    return sorted(folders, key=lambda p: int(p.name)
                  if p.name.isdigit() else 999)


def _split_selection(eth: Path, per_category: int
                     ) -> Tuple[Dict[str, Path], Dict[str, List[Path]]]:
    if per_category < 2:
        raise ValueError("--per-category must be >= 2")
    fit: Dict[str, Path] = {}
    confirm: Dict[str, List[Path]] = {}
    cats = sorted(c.name for c in eth.iterdir()
                  if c.is_dir() and _category_folders(eth, c.name))
    for cat in cats:
        folders = _category_folders(eth, cat)
        fit_folder = next((f for f in folders if f.name == FIT_FOLDER), None)
        if fit_folder is None:
            raise ValueError("missing FIT folder %s/%s" % (cat, FIT_FOLDER))
        fit["eth_%s_%s" % (cat, fit_folder.name)] = fit_folder
        picks = [f for f in folders if f.name in CONFIRM_FOLDERS]
        if len(picks) < per_category:
            raise ValueError("category %s has only %d confirm folders"
                             % (cat, len(picks)))
        confirm[cat] = picks[:per_category]
    return fit, confirm


# ------------------------------------------------------- image/view cache
def _variant_image(eth: Path, cat: str, folder: Path, variant: str,
                   size: int, cache_dir: Path) -> Tuple[Path, str]:
    label = "eth_%s_%s" % (cat, folder.name)
    img_dir = cache_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    path = img_dir / ("%s_%s_%dx%d.png" % (label, variant, size, size))
    if path.exists():
        return path, label
    files = sorted(folder.glob("*.png"))
    base_path = next((f for f in files if "-000-000" in f.name), files[0])
    rot_path = next((f for f in files if f.stem.endswith("-090-022")), None)
    with Image.open(base_path) as im:
        base = np.asarray(im.convert("RGB").resize((size, size)))
    if variant == "base":
        img = base
    elif variant == "rot90":
        if rot_path is not None:
            with Image.open(rot_path) as im:
                img = np.asarray(im.convert("RGB").resize((size, size)))
        else:
            img = np.ascontiguousarray(np.rot90(base, 1))
    elif variant == "warm":
        img = np.clip(base.astype(np.float64) * np.array([1.25, 1.02, 0.80]),
                      0, 255).astype(np.uint8)
    else:
        raise ValueError("unknown variant %r" % (variant,))
    Image.fromarray(img).save(path)
    return path, label


def _code_digests() -> Dict[str, str]:
    """[Build F3 / #9] live code provenance digests for cache keys.

    ``digests.provenance`` stamps settings + frontend + the artifact-kind
    code digest.  Cache entries keyed WITHOUT these (the old behaviour)
    were silently reused after perception/placemap/continuity edits --
    the exact stale-cache failure mode that makes a PC run lie.
    """
    try:
        return dict(DG.provenance(kind="code"))
    except Exception:
        return {"m70_code_digest": DG.m70_code_digest()}


def _places_cache_key(label: str, variant: str, size: int,
                      colour_constancy: Optional[str],
                      surface_lum_only: bool,
                      descriptor_version: str,
                      code_digests: Optional[Dict[str, str]] = None) -> str:
    return _sha1(dict(label=label, variant=variant, size=size,
                      colour_constancy=colour_constancy,
                      surface_lum_only=bool(surface_lum_only),
                      descriptor_version=descriptor_version,
                      code_digests=(code_digests
                                    if code_digests is not None
                                    else _code_digests())))


def load_or_build_places(cache_dir: Path, path: Path, label: str,
                         variant: str, *, size: int,
                         colour_constancy: Optional[str] = None,
                         surface_lum_only: bool = True,
                         descriptor_version: str = "v1") -> PM.PlaceMap:
    key = _places_cache_key(label, variant, size, colour_constancy,
                            surface_lum_only, descriptor_version)
    fp = cache_dir / "maps" / (key + ".json")
    if fp.exists():
        return CT.PlaceMap.from_dict(json.loads(fp.read_text("utf-8")))
    view = frontend.load_view(str(path))
    pm = PM.build_place_map(
        str(path), view_id="%s:%s" % (label, variant),
        object_id="obj/%s" % label, view_input=view,
        target=PM.PLACE_MIN, colour_constancy=colour_constancy,
        surface_lum_only=surface_lum_only,
        descriptor_version=descriptor_version)
    _json_write(fp, pm.to_dict())
    return pm


def load_or_build_view(cache_dir: Path, path: Path, label: str,
                       variant: str, *, size: int,
                       colour_constancy: Optional[str] = None,
                       surface_lum_only: bool = True,
                       descriptor_version: str = "v1") -> ViewGraph:
    pm = load_or_build_places(
        cache_dir, path, label, variant, size=size,
        colour_constancy=colour_constancy,
        surface_lum_only=surface_lum_only,
        descriptor_version=descriptor_version)
    scales = CT.readout_scales_for(descriptor_version)
    temps = CT.readout_temperature_for(descriptor_version)
    #: [Build F3 / #9] geoms key carries the edge-graph mode + descriptor
    #: version + code digests (was: scales/temps only -- stale geometries
    #: survived continuity/perception edits).
    key = _sha1(dict(label=label, variant=variant, size=size,
                     edge_graph_mode="hybrid",
                     colour_constancy=colour_constancy,
                     surface_lum_only=bool(surface_lum_only),
                     descriptor_version=descriptor_version,
                     scales=scales, temps=temps,
                     code_digests=_code_digests()))
    fp = cache_dir / "geoms" / (key + ".json")
    if fp.exists():
        raw = json.loads(fp.read_text("utf-8"))
        geoms = {ch: CT.ChannelGeometry.from_dict(raw["channels"][ch])
                 for ch in CHANNELS}
        return ViewGraph(pm, geoms)
    view = frontend.load_view(str(path))
    geoms = CON.build_channel_geometries(
        pm, str(path), edge_graph_mode="hybrid", view_fields=view.fields)
    _json_write(fp, {"channels": {ch: geoms[ch].to_dict()
                                  for ch in CHANNELS}})
    return ViewGraph(pm, geoms)


def _apply_fit(fit: Dict[str, Any]) -> CAL.CalibratedLLRProfile:
    scales = fit.get("scales", fit.get("READOUT_SCALES"))
    temps = fit.get("temps", fit.get("READOUT_TEMPERATURE"))
    for ch in CHANNELS:
        floors = CT.READOUT_SCALE_FLOORS.get(ch, {})
        vals = []
        for k, raw in enumerate(scales[ch]):
            vals.append(max(float(raw), float(floors.get(k, 0.0)), 1e-6))
        CT.READOUT_SCALES[ch] = tuple(vals)
        CT.READOUT_TEMPERATURE[ch] = float(temps[ch])
    cov = fit.get("coverage_llr")
    dust = fit.get("dustbin_llr")
    if not isinstance(cov, dict) or not isinstance(dust, dict):
        raise ValueError("fit.json missing PAVA coverage_llr/dustbin_llr")
    return CAL.CalibratedLLRProfile.from_dict(
        {"coverage": cov, "dustbin": dust})


# ------------------------------------------- 1. FIT-only v2 calibration
def _dim_agreement_mean(d2: np.ndarray, temp: float) -> float:
    return float(np.mean(np.exp(-d2 / max(temp, 1e-12))))


def _match_pair(ga: ViewGraph, gb: ViewGraph, *,
                   llr_profile=None) -> Optional[Dict[str, Any]]:
    try:
        return COR.match_pair(
            ga.places, gb.places, geoms_a=ga.channels, geoms_b=gb.channels,
            vote_mode="per_channel", llr_profile=llr_profile,
            c_out=(0.0 if llr_profile is not None else None))
    except COR.NoCorrespondence:
        return None


def calibrate_fit(eth: Path, cache_dir: Path, size: int,
                     fit: Dict[str, Path], refit: bool) -> Dict[str, Any]:
    fp = cache_dir / "fit.json"
    _fit_key = dict(size=int(size), code_digests=_code_digests())
    if fp.exists() and not refit:
        try:
            data = json.loads(fp.read_text("utf-8"))
            #: [Build F3 / #9] a stored fit is reusable ONLY for the same
            #: (size, code) key it was written under.
            if data.get("cache_key") != _fit_key:
                raise ValueError("fit.json cache_key mismatch")
            _apply_fit(data)
            print("[fit] loaded FIT-only v2 calibration from %s" % fp)
            return data
        except (ValueError, KeyError):
            print("[fit] stale/incomplete %s -> refitting" % fp)
    mats: Dict[Tuple[str, str], np.ndarray] = {}
    for label, folder in sorted(fit.items()):
        cat = label.split("_")[1]
        for vname in ("base", "rot90"):
            path, _ = _variant_image(eth, cat, folder, vname, size, cache_dir)
            pm = load_or_build_places(
                cache_dir, path, label, vname, size=size,
                descriptor_version="v1")
            mats[(label, vname)] = {
                ch: np.asarray([getattr(r, ch.lower())
                                for r in pm.readouts], dtype=np.float64)
                for ch in CHANNELS}
    labels = sorted(fit)
    scales: Dict[str, List[float]] = {}
    temps: Dict[str, float] = {}
    target = math.exp(-1.0)
    for ch in CHANNELS:
        dim = CT.READOUT_DIMS_V1[ch]
        all_vals = np.concatenate(
            [mats[(lb, v)][ch].reshape(-1, dim)
             for lb in labels for v in ("base", "rot90")], axis=0)
        std = np.std(all_vals, axis=0)
        floors = CT.READOUT_SCALE_FLOORS.get(ch, {})
        sc = np.asarray([max(float(std[k]), float(floors.get(k, 0.05)),
                            1e-6) for k in range(dim)], dtype=np.float64)
        scales[ch] = [float(v) for v in sc]
        cross_d2 = []
        for i, a in enumerate(labels):
            A = mats[(a, "base")][ch] / sc
            for b in labels[i + 1:]:
                B = mats[(b, "base")][ch] / sc
                d2 = (A[:, None, :] - B[None, :, :]) ** 2
                if d2.shape[0] * d2.shape[1] > 40000:
                    rng = np.random.default_rng(0)
                    ai = rng.integers(0, d2.shape[0], 200)
                    bi = rng.integers(0, d2.shape[1], 200)
                    d2 = d2[ai, bi]
                cross_d2.append(d2.reshape(-1, dim))
        d2_all = np.concatenate(cross_d2, axis=0)
        lo, hi = 1e-4, 1.0
        while _dim_agreement_mean(d2_all, hi) < target and hi < 1e4:
            hi *= 2.0
        if _dim_agreement_mean(d2_all, hi) < target:
            temps[ch] = float(hi)
        elif _dim_agreement_mean(d2_all, lo) > target:
            temps[ch] = float(lo)
        else:
            for _ in range(48):
                mid = math.sqrt(lo * hi)
                if _dim_agreement_mean(d2_all, mid) < target:
                    lo = mid
                else:
                    hi = mid
            temps[ch] = float(math.sqrt(lo * hi))
    base_fit = {"scales": scales, "temps": temps}
    # Apply scales/temps before building scored FIT geometries.
    for ch in CHANNELS:
        floors = CT.READOUT_SCALE_FLOORS.get(ch, {})
        CT.READOUT_SCALES[ch] = tuple(
            max(float(x), float(floors.get(k, 0.0)), 1e-6)
            for k, x in enumerate(scales[ch]))
        CT.READOUT_TEMPERATURE[ch] = float(temps[ch])

    # Build FIT views (base/rot90/warm) with the fitted scales/temps.
    views: Dict[Tuple[str, str], ViewGraph] = {}
    for label, folder in sorted(fit.items()):
        cat = label.split("_")[1]
        for vname in ("base", "rot90", "warm"):
            path, _ = _variant_image(eth, cat, folder, vname, size, cache_dir)
            views[(label, vname)] = load_or_build_view(
                cache_dir, path, label, vname, size=size,
                descriptor_version="v1")
    # Same-category FIT pairs = same FIT object across views; cross-object
    # FIT pairs = different FIT objects.  Never uses CONFIRM/EVAL.
    pair_specs: List[Tuple[str, str, str, str, bool]] = []
    for label in labels:
        pair_specs.append((label, "base", label, "rot90", True))
        pair_specs.append((label, "base", label, "warm", True))
        pair_specs.append((label, "rot90", label, "warm", True))
    #: [Build F3 / #9] symmetric cross-object pairing over ALL view
    #: combinations (was base-base only): the coverage/dustbin negative
    #: class must see rot90/warm view effects too.
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            for va in ("base", "rot90", "warm"):
                for vb in ("base", "rot90", "warm"):
                    pair_specs.append((a, va, b, vb, False))

    cov_vals: List[float] = []
    cov_labels: List[bool] = []
    cov_oa: List[str] = []
    cov_ob: List[str] = []
    q_vals: List[float] = []
    q_labels: List[bool] = []
    q_oa: List[str] = []
    q_ob: List[str] = []
    n_same = n_cross = 0
    for la, va, lb, vb, same in pair_specs:
        res = _match_pair(views[(la, va)], views[(lb, vb)])
        if res is None:
            continue
        scores = res["scores"]
        cov_vals.append(float(scores["coverage"]))
        cov_labels.append(bool(same))
        cov_oa.append(la)
        cov_ob.append(lb)
        if same:
            n_same += 1
        else:
            n_cross += 1
        #: [Build F3 / #9] dustbin LLR is fitted on ALL FEASIBLE candidate
        #: pairs (the assignment's candidate distribution), not only the
        #: Hungarian survivors (`pair_qualities`) -- fitting on survivors
        #: truncates the negative class at exactly the dustbin's job.
        _cand = res.get("candidate_qualities") or res.get("pair_qualities", ())
        for q in _cand:
            q_vals.append(float(q))
            q_labels.append(bool(same))
            q_oa.append(la)
            q_ob.append(lb)
    if not cov_vals or n_same == 0 or n_cross == 0:
        raise RuntimeError("FIT LLR calibration needs same and cross FIT pairs")
    coverage_curve = CAL.fit_coverage_llr(
        cov_vals, cov_labels, cov_oa, cov_ob)
    dustbin_curve = CAL.fit_dustbin_llr(
        q_vals, q_labels, q_oa, q_ob) if q_vals else CAL.LLRCurve.neutral(
            CAL.DUSTBIN_CHANNEL, CAL.DUSTBIN_RELATION)
    out = dict(
        cache_key=_fit_key,
        status="fit_only_calibrated_atomic_v2",
        fit_objects=labels,
        fit_folders=[str(fit[k]) for k in labels],
        fit_scope="eth_1_1..eth_8_1 (strictly disjoint from CONFIRM)",
        descriptor_dims=dict(CT.READOUT_DIMS_V1),
        scales=scales, temps=temps,
        READOUT_SCALES=scales, READOUT_TEMPERATURE=temps,
        c_out=0.0,
        coverage_llr=coverage_curve.as_dict(),
        dustbin_llr=dustbin_curve.as_dict(),
        calibration_pairs=dict(
            same_category_fit_pairs=n_same,
            cross_category_fit_pairs=n_cross,
            coverage_values=len(cov_vals),
            dustbin_candidate_values=len(q_vals),
            dustbin_statistic_source=("all feasible candidate pairs "
                                      "(candidate_qualities)"),
            same_category_definition=("same FIT object across base/rot90/warm "
                                      "views; FIT has one object/category"),
            cross_category_definition="different FIT objects/categories"),
        dustbin=dict(c_out=0.0, statistic="pair_quality in [0,1]",
                     cost="-LLR(pair_quality) at c_out=0; no uncalibrated "
                          "topology penalty"),
        coverage_hook="logit(base) + LLR(coverage) after fusion; no multiply/floor",
        provisional_on_same_category_lookalikes=True,
        same_category_caveat=(
            "FIT has one object per category: same-category pairs are same "
            "FIT-object view pairs (base<->rot90/warm), cross-category pairs "
            "are different FIT objects. Treat this first fit.json as "
            "provisional until recalibrated on multi-object same-category "
            "pairs (e.g. apple1 vs apple2)."),
        note="FIT-only (eth_*_1); no CONFIRM/EVAL outcomes used")
    _json_write(fp, out)
    print("[fit] wrote FIT-only atomic v2 calibration to %s (temps=%s)"
          % (fp, {k: round(v, 4) for k, v in temps.items()}))
    return out


# ----------------------------------- 2. Phase 3 Diagnostic #1: motifs
def _quantiles(vals: Sequence[float]) -> Dict[str, float]:
    a = np.asarray([float(v) for v in vals if np.isfinite(float(v))],
                   dtype=np.float64)
    if not a.size:
        return dict(n=0, median=0.0, p90=0.0, p95=0.0, max=0.0)
    return dict(n=int(a.size), median=float(np.median(a)),
                p90=float(np.percentile(a, 90)),
                p95=float(np.percentile(a, 95)),
                max=float(a.max()))


def motif_pair_llr(keys_by_view: Dict[Tuple[str, str], Any], *,
                   views: Sequence[str] = ("base", "rot90", "warm")
                   ) -> Dict[str, Any]:
    """Real motif LLR from FIT same-object vs different-object pairs.

    For every FIT pair compute motif-key Jaccard agreement in [0,1], then fit
    a calibrated PAVA LLR curve with ``calibration.fit_evidence``.  Generic
    motifs present in all objects give no same-vs-different separation, so
    the curve stays near zero (unlike a recurrence-weight log-odds proxy).
    """
    labels = sorted({lab for lab, _v in keys_by_view})
    specs: List[Tuple[str, str, str, str, bool]] = []
    for label in labels:
        present = [v for v in views if (label, v) in keys_by_view]
        for va, vb in combinations(present, 2):
            specs.append((label, va, label, vb, True))
    #: [Build F3 / #9] SYMMETRIC cross-object pairing: every ordered
    #: (va, vb) view combination across different objects (was base-base
    #: only, so the negative class never saw rot90/warm view effects).
    if all((lab, "base") in keys_by_view for lab in labels):
        for i, a in enumerate(labels):
            for b in labels[i + 1:]:
                for va in views:
                    for vb in views:
                        if (a, va) in keys_by_view and (b, vb) in keys_by_view:
                            specs.append((a, va, b, vb, False))
    vals: List[float] = []
    labs: List[bool] = []
    oa: List[str] = []
    ob: List[str] = []
    same_vals: List[float] = []
    diff_vals: List[float] = []
    for la, va, lb, vb, same in specs:
        ka = set(keys_by_view[(la, va)])
        kb = set(keys_by_view[(lb, vb)])
        union = ka | kb
        val = (len(ka & kb) / float(len(union))) if union else 0.0
        vals.append(float(val))
        labs.append(bool(same))
        oa.append(la)
        ob.append(lb)
        (same_vals if same else diff_vals).append(float(val))
    if not vals or not same_vals or not diff_vals:
        curve = CAL.LLRCurve.neutral("MOTIF", "pair_key_jaccard")
    else:
        curve = CAL.fit_evidence(vals, labs, oa, ob,
                                 "MOTIF", "pair_key_jaccard")
    q = _quantiles([abs(float(x)) for x in curve.llr])
    by_viewpair: Dict[str, Dict[str, Any]] = {}
    for (la, va, lb, vb, same), val in zip(specs, vals):
        bk = "%s:%s|%s" % (va, vb, "same" if same else "cross")
        by_viewpair.setdefault(bk, []).append(float(val))
    breakdown = {k: dict(n=len(v), mean=float(np.mean(v)))
                 for k, v in sorted(by_viewpair.items())}
    return dict(
        llr_curve=curve.as_dict(),
        abs_llr_distribution=q,
        n_same_pairs=int(len(same_vals)),
        n_cross_pairs=int(len(diff_vals)),
        jaccard_by_viewpair=breakdown,
        mean_motif_jaccard_same=(float(np.mean(same_vals))
                                 if same_vals else None),
        mean_motif_jaccard_cross=(float(np.mean(diff_vals))
                                  if diff_vals else None),
        n_pairs=int(len(vals)))


def diagnose_motif_llr(eth: Path, cache_dir: Path, size: int,
                       fit: Dict[str, Path],
                       fit_data: Dict[str, Any]) -> Dict[str, Any]:
    """Diagnostic #1: real FIT same-vs-different motif LLR distribution."""
    fit_views = []
    keys_by_view: Dict[Tuple[str, str], Any] = {}
    for label, folder in sorted(fit.items()):
        cat = label.split("_")[1]
        for vname in ("base", "rot90", "warm"):
            path, _ = _variant_image(eth, cat, folder, vname, size, cache_dir)
            vg = load_or_build_view(
                cache_dir, path, label, vname, size=size,
                descriptor_version="v1")
            fit_views.append((label, "%s:%s" % (label, vname),
                              vg.places, vg.channels))
            motifs = MO.extract_motifs(vg.places, vg.channels)
            keys_by_view[(label, vname)] = {m.key for m in motifs}
    model = MO.MotifModel.fit(fit_views, min_views=2)
    #: [Build F3 / #9] the LLR is over the keys the MotifModel actually
    #: carries (recurrence-weight > 0), not every extracted key --
    #: unfiltered keys include single-view flukes the model never uses.
    _live = {k for k, w in model.weights.items() if float(w) > 0.0}
    keys_by_view = {kk: (vv & _live) for kk, vv in keys_by_view.items()}
    stats = motif_pair_llr(keys_by_view)
    q = stats["abs_llr_distribution"]
    recommend_park = (q["n"] == 0 or q["p95"] <= 0.05
                      or q["max"] <= 0.10)
    return dict(
        diagnostic="phase3_motif_llr_on_FIT",
        source="MotifModel.fit + calibration.fit_evidence on FIT "
               "base/rot90/warm pairs",
        n_motif_keys=int(len(model.weights)),
        motif_pair_llr=stats,
        n_same_pairs=stats["n_same_pairs"],
        n_cross_pairs=stats["n_cross_pairs"],
        mean_motif_jaccard_same=stats["mean_motif_jaccard_same"],
        mean_motif_jaccard_cross=stats["mean_motif_jaccard_cross"],
        llr_curve=stats["llr_curve"],
        abs_llr_distribution=q,
        llr_definition=("calibration.fit_evidence PAVA LLR of FIT "
                        "same-object vs different-object motif key Jaccard"),
        recommend_park_motif=bool(recommend_park),
        interpretation=("|LLR| ~ 0: park motif wiring"
                        if recommend_park else
                        "non-trivial FIT same-vs-different motif |LLR|: "
                        "keep wiring"))


# --------------------------- 3. Phase 3 Diagnostic #2: residual distributions
def _smoke_views(cache_dir: Path, eth: Path,
                 confirm: Dict[str, List[Path]], size: int
                 ) -> Dict[Tuple[str, str], ViewGraph]:
    views: Dict[Tuple[str, str], ViewGraph] = {}
    for cat, folders in confirm.items():
        for folder in folders:
            label = "eth_%s_%s" % (cat, folder.name)
            for variant in ("base", "rot90"):
                path, _ = _variant_image(eth, cat, folder, variant, size,
                                         cache_dir)
                views[(label, variant)] = load_or_build_view(
                    cache_dir, path, label, variant, size=size,
                    descriptor_version="v1")
    return views


def _classify_residual(norm_vals: Sequence[float]) -> str:
    a = np.asarray(norm_vals, dtype=np.float64)
    if not a.size:
        return "unobservable"
    p90 = float(np.percentile(a, 90))
    mx = float(a.max())
    if p90 <= 0.02:
        return "plane"
    if p90 <= 0.10 and mx <= 0.25:
        return "smooth_depth"
    return "occlusion_discontinuity"


def diagnose_post_affine_residual(views: Dict[Tuple[str, str], ViewGraph],
                                  labels: Sequence[str], *,
                                  llr_profile=None) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Diagnostic #2 on confirm same-object base -> rot90 turns."""
    rows: List[Dict[str, Any]] = []
    all_norms: List[float] = []
    counts = {"plane": 0, "smooth_depth": 0, "occlusion_discontinuity": 0,
              "unobservable": 0}
    match_cache: List[Dict[str, Any]] = []
    for label in labels:
        if (label, "base") not in views or (label, "rot90") not in views:
            continue
        res = _match_pair(views[(label, "base")],
                             views[(label, "rot90")],
                             llr_profile=llr_profile)
        if res is None:
            counts["unobservable"] += 1
            continue
        rep = DIAG.post_affine_residual_report(
            views[(label, "base")].places, views[(label, "rot90")].places,
            res["alignment"], a_matrix=res.get("a_matrix"),
            translation=res.get("translation"),
            source_center=res.get("a_center"))
        if not rep.get("observable"):
            counts["unobservable"] += 1
            rows.append(dict(label=label, observable=False,
                             reason=rep.get("reason")))
            continue
        norms = [float(r["norm_normalized"]) for r in rep["pairs"]]
        all_norms.extend(norms)
        cls = _classify_residual(norms)
        counts[cls] += 1
        rows.append(dict(
            label=label, observable=True, residual_class=cls,
            n_pairs=int(rep["n_pairs"]),
            median_norm=float(rep["normalized"]["median"]),
            p90_norm=float(rep["normalized"]["p90"]),
            max_norm=float(rep["normalized"]["max"]),
            frac_gt_5pct=float(rep["normalized"]["frac_gt_threshold"])))
        match_cache.append(res)
    n_obs = sum(counts[k] for k in ("plane", "smooth_depth",
                                    "occlusion_discontinuity"))
    frac = {k: (float(counts[k]) / n_obs if n_obs else 0.0)
            for k in counts}
    rec = []
    if frac["smooth_depth"] > 0.20:
        rec.append("wire bounded local warp / smooth depth residual")
    if frac["occlusion_discontinuity"] > 0.10:
        rec.append("wire dorsal.orbit_depth for discontinuity residual")
    if not rec:
        rec.append("global affine adequate on FIT/CONFIRM turns; defer "
                   "orbit_depth / local warp")
    out = dict(
        diagnostic="phase3_post_affine_residual_distribution",
        scope="confirm same-object 000-000 -> 090-022 turns",
        n_pairs_observable=int(n_obs),
        class_counts=counts,
        class_fractions=frac,
        residual_norm_distribution=_quantiles(all_norms),
        per_pair=rows,
        recommendation=rec)
    return out, match_cache


# --------------------------- 4. compact same-category smoke check
def _sample_pairs(seq: Sequence[Any], cap: int) -> List[Any]:
    if cap <= 0 or len(seq) <= cap:
        return list(seq)
    idx = np.linspace(0, len(seq) - 1, int(cap)).astype(int)
    return [seq[int(i)] for i in idx]


def smoke_same_category(views: Dict[Tuple[str, str], ViewGraph],
                        confirm: Dict[str, List[Path]], *,
                        max_pairs: int,
                        llr_profile=None) -> Dict[str, Any]:
    labels = ["eth_%s_%s" % (cat, f.name)
              for cat, fs in confirm.items() for f in fs]
    specs: List[Tuple[str, str, str, str]] = []
    for cat, folders in confirm.items():
        cats_labels = ["eth_%s_%s" % (cat, f.name) for f in folders]
        for i, la in enumerate(cats_labels):
            for lb in cats_labels[i + 1:]:
                for va, vb in (("base", "base"), ("base", "rot90"),
                               ("rot90", "base"), ("rot90", "rot90")):
                    specs.append((la, va, lb, vb))
    specs = _sample_pairs(specs, max_pairs)
    names = list(CHANNELS) + ["COMBINED"]
    vecs: Dict[str, List[float]] = {n: [] for n in names}
    conflicts: List[float] = []
    n_ok = 0
    for la, va, lb, vb in specs:
        res = _match_pair(views[(la, va)], views[(lb, vb)],
                             llr_profile=llr_profile)
        if res is None:
            continue
        sc = res["scores"]
        for ch in CHANNELS:
            vecs[ch].append(float(sc["by_channel"][ch]))
        vecs["COMBINED"].append(float(sc["combined"]))
        #: [Build F3 / #9] vote_conflict is already a raw [0, 1] fraction
        #: (differing channels / all channels); average it RAW.
        conflicts.append(float(res.get("vote_conflict") or 0.0))
        n_ok += 1
    mat = np.zeros((len(names), len(names)), dtype=np.float64)
    for i in range(len(names)):
        for j in range(len(names)):
            a = np.asarray(vecs[names[i]], dtype=np.float64)
            b = np.asarray(vecs[names[j]], dtype=np.float64)
            if a.size >= 2 and float(np.std(a)) > 1e-12 and float(np.std(b)) > 1e-12:
                mat[i, j] = float(np.corrcoef(a, b)[0, 1])
            else:
                mat[i, j] = 1.0 if i == j else 0.0
    idx = {n: k for k, n in enumerate(names)}
    checks = {
        "COLOUR_vs_SURFACE_abs_corr": abs(float(mat[idx["COLOUR"], idx["SURFACE"]])),
        "BOUNDARY_vs_STRUCTURE_abs_corr": abs(float(mat[idx["BOUNDARY"], idx["STRUCTURE"]])),
        "COLOUR_vs_SURFACE_decorrelated": abs(float(mat[idx["COLOUR"], idx["SURFACE"]])) < 0.5,
        "BOUNDARY_vs_STRUCTURE_decorrelated": abs(float(mat[idx["BOUNDARY"], idx["STRUCTURE"]])) < 0.5,
    }
    return dict(
        smoke="same_category_confirm",
        per_category=int(len(next(iter(confirm.values())))) if confirm else 0,
        n_objects=len(labels),
        n_pairs_requested=len(specs),
        n_pairs_matched=n_ok,
        correlation_labels=names,
        correlation_matrix=np.round(mat, 4).tolist(),
        decorrelation_checks=checks,
        vote_conflict_rate=(float(np.mean(conflicts)) if conflicts else None),
        vote_conflict_median=(float(np.median(conflicts))
                              if conflicts else None),
        vote_conflict_count=int(sum(1 for c in conflicts if c > 0)),
        vote_conflict_sum=float(sum(conflicts)),
        llr_profile_applied=bool(llr_profile is not None),
        c_out=(0.0 if llr_profile is not None else 0.5))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    eth = _find_eth80(args.eth_path)
    cache_dir = Path(args.cache_dir)
    out_path = Path(args.out) if args.out else cache_dir / "results.json"
    fit, confirm = _split_selection(eth, args.per_category)
    print("[setup] ETH-80=%s FIT=%d confirm_categories=%d per_category=%d"
          % (eth, len(fit), len(confirm), args.per_category))

    fit_data = calibrate_fit(eth, cache_dir, args.size, fit, args.refit)
    profile = _apply_fit(fit_data)
    print("[fit] coverage LLR |knots|=%d dustbin LLR |knots|=%d c_out=0"
          % (len(fit_data["coverage_llr"]["llr"]),
             len(fit_data["dustbin_llr"]["llr"])))

    motif_diag = diagnose_motif_llr(eth, cache_dir, args.size, fit, fit_data)
    print("[diag1] motif |LLR| median=%.4f p95=%.4f max=%.4f park=%s"
          % (motif_diag["abs_llr_distribution"]["median"],
             motif_diag["abs_llr_distribution"]["p95"],
             motif_diag["abs_llr_distribution"]["max"],
             motif_diag["recommend_park_motif"]))

    views = _smoke_views(cache_dir, eth, confirm, args.size)
    confirm_labels = ["eth_%s_%s" % (cat, f.name)
                      for cat, fs in confirm.items() for f in fs]
    residual_diag, _ = diagnose_post_affine_residual(
        views, confirm_labels, llr_profile=profile)
    print("[diag2] post-affine residual classes=%s norm_median=%.4f "
          "norm_p90=%.4f"
          % (residual_diag["class_fractions"],
             residual_diag["residual_norm_distribution"]["median"],
             residual_diag["residual_norm_distribution"]["p90"]))

    smoke = smoke_same_category(views, confirm, max_pairs=args.max_pairs,
                                llr_profile=profile)
    print("[smoke] pairs=%d vote_conflict_rate=%s COLOUR-SURFACE=%.3f "
          "BOUNDARY-STRUCTURE=%.3f"
          % (smoke["n_pairs_matched"], smoke["vote_conflict_rate"],
             smoke["decorrelation_checks"]["COLOUR_vs_SURFACE_abs_corr"],
             smoke["decorrelation_checks"]["BOUNDARY_vs_STRUCTURE_abs_corr"]))

    out = dict(
        schema="pc_eval_build_f2_v1",
        engine=dict(descriptor_version="v1", dims=dict(CT.READOUT_DIMS_V1),
                    c_out_for_profile=0.0,
                    fit_path=str(cache_dir / "fit.json")),
        fit_calibration=fit_data,
        diagnostic_1_motif_llr=motif_diag,
        diagnostic_2_post_affine_residual=residual_diag,
        smoke_same_category=smoke)
    _json_write(out_path, out)
    print("[done] wrote %s" % out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

```
