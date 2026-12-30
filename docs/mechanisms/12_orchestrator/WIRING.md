# 12_orchestrator — Wiring Map

> Stage-1 audit doc, generated from live code at HEAD `0da90bd`. Verify every claim against the cited lines before relying on it.

## Owned Files & Entrypoints

| Path | Lines | Role / entrypoints |
|---|---|---|
| `mechanisms/orchestrator/runner.py` (Step 2: slices extracted to mechanisms/motion_ego_rigidity/tracking_view.py, ego_cohort.py, freeze_witnesses.py, provisional_seeds.py, attention_cfg.py; all re-exported) | 5386 | `Stage1Runner` :417, `TrackIDMap` :87 (method lines shifted after extraction — see bundle) |

Extracted modules (Step 2, re-exported from runner.py): tracking_view/ego_cohort → 06; freeze_witnesses/provisional_seeds/attention_cfg → 09. Stage1Runner/step_frame/ObjectModel2D remainder is this folder.

## Purpose & 3-State Semantics

**The sequential orchestrator**: one tracked part at a time; wires L0 ego → L1 tracked placemap → L2 Phase A/B tracking → L4↔L5 (`adapters.verify_anchor` + `Evidence` + `KeyframeController`). OPT-IN ONLY — "nothing in live code imports this module and every live default is unchanged" (module docstring).

- **YES/NO/CAN'T-TELL are per-subsystem and composing**: ego `unobservable` submits an empty observation (liveness handles it); depth-free frames make NO 3D claim ever (`require_frame` gating); `NoCorrespondence` from 08 is caught and routed, not crashed.
- ⚠ **Abstain collapses (orchestrator-specific)**:
  - B1 compromise (`tracked_view_input`): untracked anchors keep legacy frozen positions when `ego_sim` abstains (preserves 3 older F2 tests) — stale positions silently persist.
  - `_ego_similarity_2d` returns None on ANY exception (runner:589) — fit failure ≡ no-ego.
  - `step_frame` returns liveness reason string or None — None means "no reason", easily misread as success.
  - Provisional (pre-bank) seeds are labelled but flow into the same figure path — the label (`_stage_provisional`) is the ONLY marker preventing them from counting as verified evidence.

## Input Signals

| Name | Producer | Shape/dtype | Coord frame | Abstain encoding |
|---|---|---|---|---|
| image + prev/cur tracks + bg_mask + tracked_ids | caller harness | arrays | image px | empty/None per subsystem |
| depths (previous map's view) | 06/10 lifting | per-place z | previous view | gated by `_depths_view_id`, never self-consistency |
| stored objects | caller | ObjectModel2D list | n/a | n/a |

## Output Signals

| Name | Consumer(s) | Shape/dtype | Invariants |
|---|---|---|---|
| liveness reason / anchor acceptances | caller | str/None | smechanisms.contractsr applies model_prior + condition_confidence EXACTLY ONCE (pass-1 match_pair + one `_unified_channel_sum`) |
| split decisions (`_stage2_split` :5761) | part lifecycle | child parts | fires only after Persist(n=3) 'non_rigid' AND seam_test (runner:5464) |
| bank/keyframe state | 09 | snapshots | slot 0 never overwritten |

## Formulas, Thresholds & Constants

- Parallax: cumulative ego angle since last ACCEPTED anchor `atan2(cum_px, f)` with calibrated focal; legacy per-frame `atan2(|t|, med_z)` without (Build R notes :946+). `min_parallax_deg=2.0`, `accept_median_px=2.0`, `min_correspondences=4`, `sigma_px=1.0` (init defaults).
- Opt-in flags (all default OFF): `enable_stage2`, `enable_stage3`, `enable_ego_gate`, `enable_rigidity_2d`, `enable_video_depth_build`, `enable_top_down_feedback`, `allow_ordinal_depth_edges`, `trust_caller_pose`.
- Deleted-flag graveyard (Part 4): `enable_l7_full_guards`, `enable_cf_smoothing`, `enable_robust_belief_bbox`, `enable_local_ordinal`, `enable_ref2d_population`, `enable_motion_gated_places`, `enable_figure_gain`, `enable_persist_ego_exclusion`, `enable_anisotropic_kp`, `enable_instant_cut_set`, `enable_l9_static_readmit` — now UNCONDITIONAL sole paths. Passsing them is a TypeError, by design.

## Cross-Talk: Lateral & Top-Down

The orchestrator is the hub: it READS every folder and WRITES lifecycle decisions. Notable edges:

| Direction | Peer | Signal | Mode | Provenance | 1-round? | Circular risk? |
|---|---|---|---|---|---|---|
| TOP-DOWN | 06 | split verdicts → part lifecycle | WRITE | Persist log | confirmed (n=3) | belief seeds weights (06 table) |
| TOP-DOWN | 09 | motion proposals → memory verify | PROPOSE→VETO | verdict | yes | veto accepts on abstain |
| LATERAL | 03/04/05 | layers/enc_map/figure into freeze witnesses + gains | READ-ONLY | witness Nones | n/a | **0.5-abstain poisoning (Cleanup-5 fixed)** |
| BOTTOM-UP | caller | step_frame results | WRITE | liveness reason | n/a | none |

## Known Bugs, Legacy & Compromises

- **God-file (6083L)**: the primary Stage-2 split candidate. Slices already demarcated (06/09) but physically interleaved — method order in the file is NOT subsystem order.
- **B1 frozen-position compromise** (above) — untracked anchors stale when ego abstains.
- **Part-4 flag deletions**: any external caller passing deleted flags breaks loudly (intended).
- `seed_source` enum (`cold_anchors` default in figure) threads through here — audit provenance before trusting FG fractions.
- `_last_ego_T` stash discipline (set mid-frame, cleared at `step_frame` entry) — reading it next frame is a stale-ego bug (freeze witness docstring warns).

## Pin Tests & Standalone Audit Checklist

```bash
.venv/bin/python -m pytest tests/test_z7e_runner_persistence.py tests/test_phaseB_tracked_view.py -q
```

Check:
1. Deleted flags passed anywhere?
2. `_last_ego_T` read same-frame only?
3. Provisional seeds labelled & non-persistent?
4. Smechanisms.contractsr prior/confidence applied exactly once?
5. B1 frozen anchors expected in your scene?
6. Depth view-gating respected (no self-consistency)?
7. Split only after Persist+seam confirmation?

- **Effective gates in runner slices** (Step-0 expansion): freeze witnesses gate bank freeze (09 slice, runner.py:3175-3319); tracked_view_input stale prune (:289-529) and B2 colour gate mean|dRGB|≤20 (:422,:486) gate sidecar propagation. See CROSS_TALK_MATRIX §4.
