# Verification artifacts map

**CURRENT → `xray_z7c/`** (reconciliation with `interior_field` /
`ownership` / `motion_parallax_order` / `matched_anchors`, two-part
shadow test, temporal F seeding, Z7c). Everything below it is
historical, kept verbatim as the record of how each build actually
behaved at its freeze point; do not regenerate old folders.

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
| `xray_z7c/` | **CURRENT.** Z7c (~7 MB): shadow-flagged B vs reused `interior_field` enclosure vs depth-order (or abstained) vs temporally-seeded F gain sheets for the exact Z7b defect frames (cat1 t28/t40/t52, cat5 t236/239, cat3 t100), re-rendered clips, `stats.json` + `findings.md` with reuse audit + guardrail lines. |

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
