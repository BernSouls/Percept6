# Verification artifacts map

**CURRENT → `xray_z7g/`** (4-wall enclosure without the midline
cliff, cumulative chroma drift bound + mean-neighbour step, 9x9
bilateral texture, magnitude-weighted BOUNDARY richness, neutral
chroma floor 0.02, cold re-acquisition outside the belief mask,
published temporal trim + >=3 cold corroboration, Z7f audit
bugs #1-#5 fixed, Z7g).
Everything below it is historical, kept verbatim as the record of
how each build actually behaved at its freeze point; do not
regenerate old folders.

## X-ray / channel folders (cat1/cat3/cat5 videos)

| Folder | What it is |
|---|---|
| `xray/` | Original X-Ray inspector output (pre-Z4): belief-transition compares, per-frame X-rays, `cat1_xray.mp4` / `cat5_xray.mp4` + stats JSON. |
| `xray_z4/` | Z4 tracked-map X-Ray run (Z4 channel geometry through the inspector), same compares + MP4s/stats. |
| `xray_channels/` | Z5 visual-layers **audit** (read-only): per-channel panels (BOUNDARY / COLOUR / SURFACE / STRUCTURE, t0-vs-tracked) for cat1/cat5 + `channel_stats.json`, `findings.md`, `index.html`. |
| `xray_z5/` | Z5-fix verification run: support pin, tracking persistence, typed STRUCTURE / additive-first / local COLOUR; compares + X-rays + MP4s/stats + `findings.md`. |
| `xray_z6/` | Z6 memory-verified attention run (`ae000d3`): channel panels with live AttentionVerdict, t26 cone + t19/t81 seeding defect fixes; compares + X-rays + `channel_stats.json` + `findings.md` + `index.html`. |
| `xray_z7a/` | Z7a: LK determinism lock (`cv2.setNumThreads(1)`), verify() fall-through fix, dense typed `B(x,y)` consensus panels (per-cause thumbnails beside the 150-place coverage web — two different objects), fresh deterministic traces. |
| `xray_z7b/` | Z7b (compact, ~5 MB): exact `activity_col`/`activity_lum` B upgrade (old Lab-grad B vs new B side-by-side sheets), object-level `F(x,y)` silhouette sheets + short clips, memory abstain-band offline overlap, cat1 t53 diagnosis, `stats.json` + `findings.md`. |
| `xray_z7c/` | Z7c (~7 MB): shadow-flagged B vs reused `interior_field` enclosure vs depth-order (or abstained) vs temporally-seeded F gain sheets for the exact Z7b defect frames (cat1 t28/t40/t52, cat5 t236/239, cat3 t100), re-rendered clips, `stats.json` + `findings.md` with reuse audit + guardrail lines. |
| `xray_z7g/` | **CURRENT.** Z7g (~4.4 MB): 4-wall `_chamfer_wall_excess` enclosure (no x=W/2 cliff; clip1 roughly halves again), cumulative chroma bound in `_drift_ok` + mean-neighbour adjacent step, bilateral 9x9 lstd with the edge-band hole removed, scale-floored outward probes (6/16px floors) + cropped per-ring filters, cold re-acquisition (`is_cold`, median pair_cos>=0.65, >=80% cold cluster escapes belief — white t115 partial, cap .27->.31), magnitude-weighted BOUNDARY richness (cat1 info 2.40 / cat5 2.30 at freeze still >1.8; cat3 t5 report-only 1.74 deferred), outer-ring `_colour_pair_valid`, abstained-row `_colour_prototype`, `note_ungated_frame` streak reset, neutral chroma denominator floor 0.02 (white wall ncol .43->.07 ablation), runner published `_vmask` trim + >=3-point cold corroboration + unconditional stale-map clear, eval eroded-core belief. Inspector clarity: Panel-2 legend matching `inspect_channels.py` (+violet shadow), `share@tau` caption fix, per-gate survival chain + `empty_stage` on every sheet, synthetic sideways-translation parallax strip (observable, near != figure; live still 0/526). Honest live outcomes: cat1 t53/t54 blanket masks persist but smaller (.56/.62 vs .63/.82 — seeds sit on the front cluster; reported, not tuned), cat5 fusion persists smaller (.50/.56), cat3 t90-100 clean abstention (freeze t20 report-only), white t5 pre-bank abstention (freeze t10; timing regression) with t60 tight mask and t115 partial head patch; white black tail tip / white paws remain the multi-albedo limit (gates not loosened); 15 sheets + 4 clips + parallax strip + `stats.json` + `findings.md`. |
| `xray_z7f/` | Z7f (~5 MB): audit Part A repairs (COLOUR v2 slots-:6 cosine + pair validity, asymmetric recall coverage, slot0 veto, corrected `_fuse_gain`/enclosure scale, bilinear border-zero, achroma shadow→0 + sqrt(5) pooling, raw-Lab normalisation, fg-only cold pool + origin LUT, temporal Lab validation, closing hygiene), Part B (stripped richness + 3-frame warm-up/prototype freeze guard; adjacent-step shading path + bilateral/multi-scale texture + ridge block), Part C adversarial tests (23). Live traces: cat1 freeze t43 but figure grows blanket/front cluster (frac .49–.84, **regression vs Z7e body masks — reported, not tuned**); cat5 sway recovery with larger perch/carpet fusion; cat3 t90–100 clean abstention (empty cold pool; freeze still arms t5 — honest negative); white validation cat clean early (cap .96@ t5) degrading to rear-half temporal carry (cap .27@ t115); parallax 0/526 observable; 15 sheets + 4 clips + `stats.json` + `findings.md`. |
| `xray_z7e/` | Z7e (~7 MB): live-runner read-only F (`enable_figure_gain`, raw maps + 150-place PlaceMap untouched) with per-cue regime contract (cross-regime holds on comparable cues, STRUCTURE guarded, veto/relax downgraded — no snapshot-flag flips), verified temporal F-mask persistence (prototype freeze, TTL decay 5, matched∩runner-fg cold pool), real `motion_parallax_order` depth-order raster (0/405 cat frames observable — honest abstention), `seed_source`/`abstain_reason` everywhere, clip1 in/out placement audit, cross-dataset `eval_figure_iou.py` (synthetic IoU med 0.999; SegTrackv2/Bonn masks not on this disk — exact PC commands in findings). Honest outcomes: cat1 bank freeze t41 (production abstains t0–40, temporal recovery at t53/t54), cat5 sway recovery t239 with perch/carpet fusion, cat3 t100 pops the blanket its memory armed on at t3 (enrollment bug propagated faithfully — reported, not tuned); 12 sheets + 2 clips + `stats.json` + `findings.md` (Q1 enclosure-contrast, Q2 enrollment-vs-F). |
| `xray_z7d/` | Z7d (~8 MB): normalised-barrier enclosure (saturation + gain-flood fix: `frac@1` 0.80→0.25–0.34, gain>0.5 outside mask = ≤3.6px fringe only), pre-dilation activity exposure (5×5 bleed 0.49–0.66 of pooled colour support), vectorised `_fuse_gain` (max diff 0.0), core-interior seed filter with enclosure gate (cat3 t100 clean abstention `enclosure_gate_empty`; cat1 t52/t53 abstain; t40/t54 pops; cat5 t51 head pop; t236 partial shelf fusion honest); 12 sheets + 2 clips + `stats.json` + `findings.md`. |

## Other data in this repo (NOT cat videos)

- `../dataset/` (repo root) — separate Bonn RGB-D **balloon** sample
  (timestamped RGB frames + `depth/`, `rgb.txt`, `groundtruth.txt`).
  It is not cat1/cat3/cat5 and must not be confused with the cat-video
  X-rays above.

## Root files of this folder

Per-build machine-readable results and human summaries from the
Build C–Z4 era (`c4-*.txt`, `d-*.txt`, `e0-*.txt`, `f-audit.md`,
`f-handoff.md`, and `{f..z2-cat,z3,z4}`-`results.json` /
`-summary.md` pairs), plus frozen pytest logs (`*-pytest.txt`).
These fed the stage-gate decisions of their era and are historical
records, not re-runnable descriptions of current code.
