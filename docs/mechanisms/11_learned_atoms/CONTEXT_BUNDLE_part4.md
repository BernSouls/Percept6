### caller `scripts/build_atoms_fit.py:177-205` (references `extract_forms`)

```python
                break
            frame_idx += 1
            pts = wanted.pop(frame_idx, None)
            if pts is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            by_radius: Dict[float, List[Tuple[float, float]]] = {}
            for (x, y, rad) in pts:
                by_radius.setdefault(rad, []).append((x, y))
            for rad, xy_list in by_radius.items():
                grey, _s, _x, _y, _gm = smoothed_grey_grad(
                    rgb, rad)
                pre = _view_precompute(grey, rgb, rad)
                for (x, y) in xy_list:
                    forms = V3.extract_forms(pre, (x, y), rad)
                    key = data.key(frame_idx, x, y, rad)

                    data.endpoints[key] = (forms,)
    finally:
        cap.release()
    missing = sorted(wanted)
    if missing:
        raise SystemExit("video %r ended before frames %s"
                         % (video_path, missing[:5]))
    if _cache_file:
        import pickle as _pickle
        os.makedirs(cache_dir, exist_ok=True)
        with open(_cache_file, "wb") as _fh:
            _pickle.dump(data.endpoints, _fh)
```

### caller `scripts/diag_atoms_curves.py:1-17` (references `sim_cal`)

```python
#!/usr/bin/env python3
"""[Part 2.5b diagnostic (a)] Curve-variant comparison on ONE mined
corpus.  Variants: sim_cal (current) vs d-space (-d/T) vs sim_inv
(exp(-d/T)).  Per form x split (dev/test) prints raw TPR@1%FPR
(score-only on -d/T), post-curve score-only, post-curve tie-broken
(production score2 semantics), coverage.  FIT split only for curves;
globals/temps mirror build_atoms_fit.build() exactly.
"""
import sys, os, math
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, _HERE)

import numpy as np
import build_atoms_fit as BAF
import learned_atoms.fit_artifacts as FA
```

### caller `scripts/diag_atoms_curves.py:25-53` (references `select_form`)

```python
    dz_pos = {f: [] for f in FA.FORMS}
    dz_neg = {f: [] for f in FA.FORMS}
    o_pos = {f: [] for f in FA.FORMS}
    o_neg = {f: [] for f in FA.FORMS}
    tot = {f: [0, 0] for f in FA.FORMS}
    for stem in stems:
        if split_map[stem] != split:
            continue
        recs, data = sessions[stem]
        for i, r in enumerate(recs):
            if not r.get('use_for_identity'):
                continue
            for ch in (r.get('channels') or ()):
                fa, fb = BAF._endpoints_of(data, r, None, recs)
                form = FA.select_form(ch, fa, fb)
                z = FA.dz2_vector(fa[form], fb[form], spread[form],
                                  V3.MIN_DIMS[form])
                tot[form][0] += 1
                dz_pos[form].append(z)
                o_pos[form].append((BAF._obj(stem, r['point_id']),
                                    BAF._obj(stem, r['point_id'])))
                j = negs[stem].get(i)
                if j is not None:
                    fa2, fb2 = BAF._endpoints_of(data, r, j, recs)
                    form2 = FA.select_form(ch, fa2, fb2)
                    z2 = FA.dz2_vector(fa2[form2], fb2[form2],
                                       spread[form2], V3.MIN_DIMS[form2])
                    tot[form2][1] += 1
                    dz_neg[form2].append(z2)
```

### caller `scripts/diag_atoms_curves.py:54-82` (references `sim_inv`)

```python
                    o_neg[form2].append(
                        (BAF._obj(stem, r['point_id']),
                         BAF._obj(stem, recs[j]['point_id'])))
                else:
                    dz_neg[form].append(None)
                    o_neg[form].append((BAF._obj(stem, r['point_id']),
                                        BAF._obj(stem, r['point_id'])))
    return dz_pos, dz_neg, o_pos, o_neg, tot


def _xforms(T):
    return {
        'sim_cal': lambda d: FA.sim_cal(d, T),
        'dspace': lambda d: -float(d) / T,
        'sim_inv': lambda d: FA.sim_inv(d, T),
    }


def _fit_variant(form, d_pos, o_pos, d_neg, o_neg, xf):
    vp = [(xf(d), o) for d, o in zip(d_pos, o_pos)
          if d is not None and math.isfinite(float(d))]
    vn = [(xf(d), o) for d, o in zip(d_neg, o_neg)
          if d is not None and math.isfinite(float(d))]
    if len(vp) < FA.MIN_PAIRS_PER_CURVE or len(vn) < FA.MIN_PAIRS_PER_CURVE:
        return None
    curve = fit_evidence([v for v, _ in vp + vn],
                         [True] * len(vp) + [False] * len(vn),
                         [o for _, o in vp + vn], [o for _, o in vp + vn],
                         form, FA.RELATION_RAW)
```

### caller `scripts/eval_learned_atoms.py:1-16` (references `Part`)

```python
#!/usr/bin/env python3
"""[Part 6] Learned Atoms one-shot evaluation (scripts-only).

Arms (all on mined pair records, uniform/combo as noted):
  * A        - placemap v2 baseline, DELETED with the v2 descriptor
               in Part 3; reported SKIPPED (never fabricated).
  * B own    - raw distance through ``L_c^raw`` (production 2.5a),
               uniform channel mean.
  * B shared - raw distance through the shared (blend-coarse)
               curve: isolates distance vs curve effects.
  * C        - Parts/Arm C: ``sum_c w_c * rel_pair_c * E_c`` with
               the single FIT estimator weights from 2-fold
               instance_group OOF features; coarse-only is the
               PRIMARY arm, fine is logged alongside.
  * D        - Arm D non-stacking combiner: constellation LLR
               REPLACES the covered LAYOUT term (FIT-fitted
```

### caller `scripts/eval_learned_atoms.py:62-90` (references `CHANNELS`)

```python

import cv2  # scripts-only
cv2.setNumThreads(1)

import build_atoms_fit as BAF
import learned_atoms.constellations as CO
import learned_atoms.fit_artifacts as FA
import learned_atoms.kinds as KI
import learned_atoms.linking as LI
import learned_atoms.metric as ME
import learned_atoms.model as MO
import learned_atoms.parts as PA
import learned_atoms.vocab as VO

CHANNELS = PA.CHANNELS
ARMS = ("A", "B_own", "B_shared", "C_coarse", "C_fine", "D", "BAG")
HELDOUT_MIN_SESSIONS = 20
HELDOUT_MIN_INSTANCES = 18
HELDOUT_MIN_KINDS = 3
HELDOUT_MIN_NEGATIVES = 1000
POWERED_MIN_GROUPS = 8
POWERED_MIN_NEGATIVES = 1000
DEFAULT_IOU_MASK_DIR = "docs/verification/iou_masks"
OOF_RECORDS_PER_FOLD = 8000
ARM_D_FIT_RECORDS = 3000


# --------------------------------------------------------------------- utils
def _tpr_entry(pos, neg, postie, negtie, tot_p):
```

### caller `scripts/eval_learned_atoms.py:226-254` (references `FORMS`)

```python
        if key not in cache:
            p = root / ("%s_f%d.npy" % (session, int(frame)))
            cache[key] = np.load(str(p)) if p.exists() else None
        m = cache[key]
        if m is None or m.ndim < 2:
            continue
        xi = min(max(int(round(x)), 0), m.shape[1] - 1)
        yi = min(max(int(round(y)), 0), m.shape[0] - 1)
        vals.append(0.0 if float(m[yi, xi]) > 0 else 1.0)
    return float(np.mean(vals)) if vals else None


# --------------------------------------------------------------- OOF weights
def _gather_entries(sessions, stems, mining_dir):
    entries = {f: [] for f in FA.FORMS}
    for stem in stems:
        recs, data = sessions[stem]
        carr = BAF._carried_map(mining_dir, stem) \
            if os.path.isdir(mining_dir) else {}
        # [Stage6 deep bug] endpoint dedupe scope: `seen` is
        # per-stem (point_ids are not comparable across stems --
        # correct), but the gid/ident LABELS were first-record-wins:
        # a point whose first-seen pair-record was non-identity
        # stayed non-identity even when a later record of the same
        # point was identity-usable, silently dropping its group
        # from OOF fold grouping (order-dependent data loss).
        # Accumulate per kkey: gid = first non-None, ident =
        # any(use_for_identity) over records sharing the key.
        _acc = {}
```

### caller `scripts/make_xray_2_5b.py:25-53` (references `AtomsFit`)

```python
spec.loader.exec_module(BAF)
import learned_atoms.fit_artifacts as FA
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
```

### caller `scripts/make_xray_2_5b.py:67-95` (references `FORMS`)

```python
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
```

### caller `scripts/make_xray_2_5b.py:119-147` (references `sim_cal`)

```python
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
```

### caller `scripts/mine_atom_tracks.py:1-23` (references `SessionBuilder`)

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

```

### caller `scripts/mine_atom_tracks.py:86-114` (references `fit_affine_ls`)

```python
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
```

### caller `scripts/mine_atom_tracks.py:225-253` (references `SessionBuilder`)

```python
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
```

## Pin tests (index only — bodies live in tests/)

- `tests/dense_harness.py`: (helpers)
- `tests/test_atoms_eval_smoke.py`: `test_bg_context_fraction`, `test_bootstrap_and_ari_helpers`, `test_heldout_precheck_enforcement`, `test_smoke_eval_end_to_end`
- `tests/test_atoms_part1.py`: `test_axial_contrast_independent_of_polarity`, `test_boundary_aligned_to_patch_ang0_invariance`, `test_boundary_chroma_share_isoluminant`, `test_boundary_collapsed_raw_mag_nonconstant`, `test_colour_centre_surround_dims`, `test_empty_disk_no_fabrication`, `test_flat_colour_valid`, `test_form_contracts_and_radii`, `test_golden_precompute_bit_identity`, `test_isoluminant_boundary_valid`, `test_layout_ax_sector_centered_on_ridge`, `test_layout_logcontrast_and_polarity_dims`, `test_layout_separates_junctions`, `test_polar_smooth_cached_per_precompute`, `test_surface_band_ratios_present_and_gated`, `test_tier_agreement_blocks`, `test_two_sided_form_selection`, `test_valid_mask_partial_clipping`, `test_zero_cv2_in_atoms_package`
- `tests/test_atoms_part2.py`: `test_assign_splits_group_isolation_and_smoke`, `test_assign_splits_stable_under_group_addition`, `test_builder_rejects_unknown_pid_and_frame_reuse`, `test_carried_chains_excluded_from_consensus_voting`, `test_carried_excluded_from_support_and_pairs`, `test_clean_local_deformation_fires_geometric`, `test_detector_flat_image_grid_only`, `test_detector_rejects_3d_grey`, `test_detector_tiers_structure_determinism`, `test_fail_closed_mask_rejection`, `test_fit_affine_ls_matches_lstsq`, `test_flat_grid_chain_retires_after_bad_streak`, `test_grid_cell_corner_endpoint_claims_node_no_duplicate`, `test_grid_chain_keeps_lk_endpoint_not_lattice_node`, `test_high_fb_chains_excluded_from_consensus_voting`, `test_independent_affine_compensation_rejects_drift`, `test_interior_grid_pairs_via_global_consensus`, `test_isolated_point_gets_no_local_consensus`, `test_kf_err_evaluated_at_emitted_point`, `test_nonrigid_deformation_is_geometric`, `test_pan_jitter_08px_no_geometric_pairs`, `test_photometric_positives_colour_surface_only`, `test_pooled_noise_sigma_ignores_deformed_fits`, `test_redetect_requires_matching_kind`, `test_same_radius_matching_only`, `test_trackrow_schema_fields_exact`, `test_translated_clip_consecutive_noncarried_grid_rows`, `test_unlabelled_session_isolation`, `test_yield_reporting`, `test_zero_pairs_identical_frames_50`, `test_zero_pairs_pure_pan`
- `tests/test_atoms_part2_5a.py`: `test_artifact_roundtrip_and_guards`, `test_blob_layout_abstains_low_coherence`, `test_boundary_collapsed_survives_partial_occlusion`, `test_compute_globals_mean_spread_and_floor`, `test_fit_form_curve_gate_and_neutral_abstain`, `test_fit_kernel_temperature_bisection`, `test_fit_temperature_bisection`, `test_flat_patch_colour_pair_level_abstain`, `test_invariance_gate_exposure_and_rotation`, `test_old_artifact_schema_raises`, `test_raw_distance_mask_overlap_and_value`, `test_split_isolation_and_unlabelled_guards`, `test_textured_patch_layout_valid_small_radius`
- `tests/test_atoms_part2_5b.py`: `test_endpoint_cache_equivalence`, `test_full_mode_hygiene_fail_closed`, `test_full_mode_report_structure`, `test_variant_transforms_monotone_and_bounded`
- `tests/test_atoms_part3.py`: `test_1_continuity_at_threshold`, `test_2_mask_and_abstention_invariants`, `test_3_low_self_disc_wide_atom`, `test_4_coarse_parent_fallback`, `test_5_wide_atom_typical_member`, `test_6_monotonicity_and_nan_safety`, `test_crossfit_two_groups_and_c0_underpowered_label`, `test_instance_group_oof_isolation`, `test_mask_kwargs_rejected_and_basis_hard_reject`, `test_two_sided_form_selection`, `test_vocab_and_fit_roundtrip`, `test_vocab_fit_constraints_and_carried_exclusion`, `test_zero_cv2_in_atoms_package`
- `tests/test_atoms_part4.py`: `test_basis_mismatch_only_hard_reject`, `test_combo_weights_oof_excludes_starved_channels`, `test_model_scoring_and_3d_gate`, `test_part_assignments_and_carried_semantics`, `test_record_roundtrip_and_migration`, `test_rel_c_normalization_and_nms`, `test_shortlist_gates_fine_candidates`, `test_zero_cv2_in_package`
- `tests/test_atoms_part5.py`: `test_arm_d_combiner_fit`, `test_arm_d_non_stacking_replacement`, `test_constellation_attachment_and_coverage`, `test_constellation_collinear_turn_gated_zero`, `test_constellation_matching_and_isosceles_order`, `test_kind_dev_split_and_commit_bars`, `test_kind_merge_optimistic_with_exact_rollback`, `test_kind_retire_lowest_use_then_self_disc`, `test_kind_strict_gate_and_roundtrip`, `test_link_requires_five_matches_and_undo_exact`, `test_link_roundtrip`, `test_link_undo_lifo_and_roles`, `test_zero_cv2_in_package`
- `tests/test_atoms_stage0_live.py`: `test_basis_version_live_v7`, `test_form_dims_live`, `test_min_dims_live`, `test_no_cv2_in_package`, `test_package_disabled_by_default`, `test_radii_live`, `test_structure_deliberately_absent`, `test_tier_agreement_exists_report_only`
- `tests/test_audit_fixes_ii.py`: `test_adjusted_rand_index_basics`, `test_build_constellations_topk_shapes_coarse_key`, `test_carr_lookup_stem_keyed_and_flat`, `test_constellation_llr_missing_vertex_abstains`, `test_fit_blend_curve_length_mismatch_raises_valueerror`, `test_inner_oof_self_disc_populates_fold_vocab`, `test_kind_ari_entry_is_computed_not_hardcoded`, `test_linkstore_dedup_repeated_pairs`, `test_linkstore_membership_filter`, `test_match_constellations_requires_same_form`, `test_propose_merge_scores_validation_records_only`, `test_sigma_no_overlap_no_shrink_under_override`
- `tests/test_build_a1_contracts.py`: `test_absent_is_not_clamped_to_zero_in_texture_contrast`, `test_build_graph_mints_nodes_without_binder_edges`, `test_carrier_to_tangent_matches_gabor_bar_axis`, `test_contour_peak_slot_order_and_endpoint_clamping`, `test_curve_complex_template_hits_skip_absent_sequence_slots`, `test_junction_lens_absent_gaps_are_sentinel_and_none`, `test_keypoint_scale_is_normalized_by_frame_scale_under_2x_resize`, `test_population_distance_soft_bumps_are_not_uniform_for_small_axes`, `test_signed_curvature_sequence_on_circle_arc_recovers_one_over_radius`, `test_unknown_sentinel_does_not_collide_with_edge_containment_side_keys`, `test_wrapped_bin_distance_wraps_before_min`
- `tests/test_build_a3_edges_correspondence.py`: `test_a3_amodal_link_surface_fold_border_ownership_symmetry`, `test_a3_arc_with_20deg_tangents_emits_cocircular`, `test_a3_border_ownership_does_not_swallow_vertex_or_amodal_cues`, `test_a3_collinear_corner_junction_and_graded_single_flag`, `test_a3_default_is_hungarian_dustbin_occlusion`, `test_a3_figure_weight_modulates_edges_and_pair_score`, `test_a3_fit_block_sign_contract`, `test_a3_geometry_only_conf_is_rotation_tolerant_and_feature_independent`, `test_a3_local_consistency_beats_single_global_affine_on_piecewise_depth`, `test_a3_parallel_lines_emit_parallel_not_cocircular`, `test_a3_r_geom_drops_on_noisy_alignment_and_conf_is_independent`, `test_a3_sparse_long_range_edges_and_decoupled_geom_photo_fields`, `test_a3_structure_survives_90_degree_rotation`, `test_a3_t_junction_and_vertex_reach_place_flags_and_family`, `test_a3_termination_is_capped_and_part_offset_has_no_agr_gate`
- `tests/test_build_atoms_fit_smoke.py`: `test_build_atoms_fit_two_clip_smoke`, `test_make_negatives_restored_assignment`
- `tests/test_build_b1_variable_similarity.py`: `test_b1_conf_and_r_geom_do_not_depend_on_readout_weights`, `test_b1_fit_feature_and_edge_kind_sign_and_bounds`, `test_b1_structure_modulation_both_directions_and_support_shrink`
- `tests/test_build_b2_repetition_motifs_query.py`: `test_b2_motif_blend_raises_score_without_overwriting_raw_evidence`, `test_b2_query_weighting_uses_only_query_self_evidence`, `test_b2_repetition_sharing_does_not_inflate_ten_duplicates`, `test_b2_three_place_motif_recurrence_cross_channel_and_perturbation`
- `tests/test_build_c1_real_stability.py`: `test_graph_flags_reads_junction_sidecar_within_support`, `test_real_128_place_stability_and_scale_normalized_drift`, `test_real_scene_t_and_vertex_junction_signals`, `test_vertex_detector_emits_y_l_and_arrow_subtypes`
- `tests/test_build_c2_structure.py`: `test_canonical_readout_quarter_turn`, `test_explicit_query_weights_change_fusion_not_channel_scores`, `test_motif_score_counts_distinct_query_centers`, `test_structure_relations_coexist_and_cover_middle_gap`
- `tests/test_build_d_matching.py`: `test_evaluation_reports_abstentions_without_inventing_scores`, `test_motifs_require_the_correct_shared_pair`, `test_proposals_trim_one_channel_without_changing_evidence`
- `tests/test_build_f2_v2_invariants.py`: `test_border_gate_is_one_shared_cielab_rule`, `test_border_illuminant_beats_grey_world_and_clutter_abstains`, `test_border_illuminant_does_not_rescale_global_peak`, `test_pava_coverage_and_dustbin_llr_hooks`, `test_pc_motif_llr_is_real_same_vs_diff_fit_evidence`, `test_vote_mode_default_per_channel_and_vote_conflict`
- `tests/test_build_f3_audit_fixes.py`: `test_bent_beam_arc_not_beaten_by_s_bend`, `test_border_illuminant_abstains_on_black_border`, `test_bundle3d_accepts_v1_rejects_v2`, `test_color_constancy_linear_light_and_scale_unified`, `test_dense_field_luminance_orientation_is_chroma_free`, `test_extra_agreement_allowlist`, `test_f3b_proposal_matrix_ignores_masked_colour`, `test_f3b_vote_conflict_denominator_excludes_removed_colour`, `test_field_cache_key_uses_all_triple_components`, `test_motif_similarity_v1_and_fails_loud_on_mixed`, `test_pc_eval_motif_llr_symmetric_pairing`, `test_pc_eval_vote_conflict_raw_and_cache_keys`, `test_rgb_to_lab_scale_normalisation_is_unified`, `test_sample_lab_masks_invalid_pixels`, `test_selective_clip_thresholds_are_linear`, `test_surface_activity_is_pure_log_difference_no_floor`, `test_texture_barrier_absolute_floor`, `test_view_precompute_equivalence_and_speed`, `test_w_cross_has_no_w_th_factor`
- `tests/test_build_g_warp_orbit.py`: `test_binder_module_is_deleted_and_unimported`, `test_bounded_local_warp_deleted`, `test_build_graph_mints_without_binder_edges`, `test_folded_attribute_never_claims_a_position`, `test_match_pair_orbit_wiring_and_graceful_abstention`, `test_orbit_depth_abstains_on_degenerate_view_change`, `test_orbit_depth_abstains_on_rigidity_violation`, `test_orbit_depth_recovers_depth_on_v1`
- `tests/test_build_h.py`: `test_border_illuminant_applies_no_post_gain_clip`, `test_junction_grid_matches_bruteforce_including_borders`, `test_pose_known_invalid_views_fail_loudly_and_off_by_default`, `test_pose_known_orbit_still_abstains_on_degenerate_views`, `test_pose_known_restricts_candidates_upstream`, `test_query_weighting_prevents_corrupted_channel_dilution`
- `tests/test_build_i.py`: `test_bag_score_anchor_permutation_purity`, `test_canonical_frame_fusion_no_mixed_frames_overlap_inflation`, `test_chained_covariance_rotation_and_offdiagonals`, `test_depth_sign_resolved_by_depth_order_not_point_count`, `test_image_level_patch_permutation_bag_high_3d_rejects`, `test_orthographic_pose_det_plus_one_and_floors`, `test_place_bundle3d_separate_slots_and_summary`, `test_pose_known_llr_profile_no_out_of_band_leak`, `test_query_weights_agreement_scaled_all_collapse_abstains`, `test_query_weights_agreement_scaled_suppresses_babbling_channel`, `test_rigidity_split_hinged_two_part_splits`, `test_rigidity_split_rigid_object_no_split`, `test_verifier_rejects_descriptor_scrambled_correspondences`, `test_visibility_conditioned_dustbin_both_modes`
- `tests/test_build_j.py`: `test_channel_llr_curves_fit_dead_channel_flat`, `test_cloud_depth_order_edges_live_and_pose_transported`, `test_combo_weights_do_not_double_count_correlated_duplicate`, `test_condition_confidence_signed_llr_suppression`, `test_decide_channel_scales_all_channels_and_guard`, `test_llr_profile_roundtrip_and_legacy_backcompat`, `test_lm_refine_never_increases_robust_cost`, `test_part1a_coverage_cliff_flip_and_ablation`, `test_pipeline_unified_wiring_bypasses_knob`, `test_pose_floors_unchanged`, `test_ransac_recovers_at_matcher_noise_floor`, `test_ransac_recovers_pose_with_gross_outliers`, `test_stored_object_weights_enrollment_only_and_shrunk`, `test_unified_sum_formula_and_nonstacking`, `test_verify_accepts_correspondences_from_nonref_view`, `test_vsim_bad_dims_fail_loud`, `test_vsim_v1_bit_identical_and_roundtrip`, `test_vsim_v1_fit_and_eval`
- `tests/test_build_k.py`: `test_l3_mean_one_normalization_and_differentiation`, `test_l3_saturation_guard_and_counts_audit`, `test_l4_nonstacking_invariant_k3_modes`, `test_l4_reliability_only_and_smoothed_agreement`, `test_multiview_pool_parity_constants`, `test_smoothed_llr_monotone_bounded_and_ramped`, `test_smoothed_llr_zero_signal_neutral_and_legacy_default`
- `tests/test_build_l.py`: `test_chain_formation_type_hints_resolve`, `test_condition_confidence_finite_guards`, `test_decide_channel_scales_finite_filter`, `test_fit_channel_weights_default_mean_normalized`, `test_fit_combo_weights_bounded_lbfgsb`, `test_pose_known_diag_out_finite_and_efficient`, `test_query_self_weights_colour_view_guard`, `test_ring_order_cache_keys_link_order`, `test_run_query_single_pass_unified`, `test_unified_skips_coverage_multiply_and_modifiers`, `test_verify3d_planar_z0_recovers_and_depth_disambiguates`, `test_verify3d_rejects_nonfinite_cloud`, `test_verify3d_tilted_arbitrary_plane_recovers`
- `tests/test_build_m.py`: `test_camera_pose_validation`, `test_co3d_loader_dicts_and_gz`, `test_colmap_loader`, `test_end_to_end_synthetic_scene`, `test_filter_candidates_equivalence`, `test_frame_graph_band_and_determinism`, `test_fusion_gated_ranking_direction`, `test_fusion_helper_contract`, `test_hygiene_invariants`, `test_match_pair_pose_known_camera_pose_gate`, `test_normalize_scale_invariance`, `test_orbit_depth_equivalence_and_arbitrary_pose`, `test_resolve_camera_rejects_bad_inputs`, `test_tag_pose_equivalence_bundle3d`
- `tests/test_build_o.py`: `test_adapter_fit_view_pose_rotated_target`, `test_adapter_load_places_wires_geoms`, `test_chromatic_edge_opponent_signal_present`, `test_cohort_matrix_none_becomes_nan_rows_kept`, `test_colmap_txt_comments_blanks_nonmonotonic`, `test_colmap_txt_malformed_raises`, `test_fuse_chained_points_fallbacks`, `test_fuse_chained_points_information_form`, `test_mutual_feat_displacement_cap_rejects_far_identical`, `test_near_coherence_windowed_luminance`, `test_pooled_tensor_not_gated_by_flat_anchor_pixel`, `test_region_degenerate_fallback_keeps_matching_alive`, `test_region_mask_keeps_all_pairs_inside_disk`, `test_shading_continuity_abstains_on_zero_coherence`, `test_surface_edges_never_abstain`, `test_surface_step_floors_pinned_v1_only`, `test_tanh_enrollment_bounds_ordering_mean_one`, `test_tanh_enrollment_extreme_negative_gap_floored`, `test_verify3d_affine_tilt_candidates`, `test_verify3d_correct_and_empty_edges_never_reject`, `test_verify3d_gross_depth_inversion_rejected`, `test_view_precompute_surface_maps_masked_at_clipped_pixels`
- `tests/test_build_q.py`: `test_deformgraph_all_edges_cut_and_add_after_tear`, `test_deformgraph_single_node_and_no_edges`, `test_eth80_sequential_residual_cached`, `test_fg_mask_kwarg_rejected`, `test_fit_pose_empty_input_safe`, `test_fit_pose_lam_clamp_terminates`, `test_fit_pose_rank_deficient_subset_safe`, `test_fit_pose_singular_whitener_safe`, `test_high_parallax_180_novel_bin_still_reaches_l5`, `test_ortho_from_pose_convention`, `test_partgraph_permutation_null_below_true`, `test_repeated_rejections_trigger_reinit_and_clear_evidence`, `test_require_frame_contract_direct`, `test_runner_depth_frame_mismatch_no_crash`, `test_runner_ego_unobservable_abstains`, `test_runner_reinit_archives_evidence_and_clears_tracks`, `test_runner_static_inplane_no_l5_spam`, `test_scorer_non_stacking`, `test_seam_test_rank_deficient_subsets_safe`, `test_synthetic_sequential_deform_residual`, `test_tracked_map_geom_reuse_guard`, `test_trackidmap_inherit_and_reset`, `test_verify_anchor_allow3d_enforced`, `test_viewbins_ref_dist_zero_is_not_missing`
- `tests/test_build_r.py`: `test_abstention_observable_z_false`, `test_abstention_ortho_relief_exceeds_sigma`, `test_drop_part_observable_exactly_once`, `test_hinge_split_clean`, `test_part_hull_mask_lowers_structure_drift`, `test_residual_table_dense_vs_coarse`, `test_rigid_orbit_zero_false_splits`
- `tests/test_build_s.py`: `test_affine_scale_none_tilted_plane`, `test_drift_uses_anchor_predicted_residuals`, `test_estimator_recovers_twin_depth_order`, `test_fuse_chained_points_drops_sentinel_and_validates`, `test_global_scale_regions_independent`, `test_keyframe_track_id_snapshot`, `test_partgraph_calibrate_permutation_null`, `test_partgraph_dustbin_4_vs_6`, `test_partgraph_legs_vs_spokes`, `test_partgraph_polarity_abstains_isotropic_top`, `test_planar_twin_proper_and_involution`, `test_ptp_per_axis_ortho_scale`, `test_reference_cov_frozen_baseline_and_z_guard`, `test_reinit_clears_all_stage2_state`, `test_require_frame_rejects_stale_despite_consistency`, `test_reslice_child_prunes_and_fallback`, `test_score_uses_child_place_map`, `test_seam_band_margin_classification`, `test_stage3_non_stacking_and_abstention`, `test_stage3_top_unambiguous_only`, `test_verify_staged_recovers_proper_pose`, `test_verify_staged_twin_branch_never_mirror`
- `tests/test_build_t.py`: `test_lk_fb_filter_keeps_tracks_despite_patch_ssd`, `test_repeated_rejection_triggers_reinit`, `test_split_bg_moving_consensus_fallback`, `test_split_bg_static_consensus_preferred`, `test_stage3_scores_never_stack_into_evidence`, `test_track_gray_gain_invariance`, `test_verified_pose_det_positive`, `test_zero_crash_all_abstained_frames`
- `tests/test_build_u.py`: `test_border_texture_metric_separates_gradient_from_noise`, `test_featureless_border_refuses_dominant_promotion`, `test_legacy_caller_keeps_static_consensus`, `test_phaseb_steps_receive_observations`, `test_ring_cameras_proper_and_chiral`, `test_rq_decomposition_proper_rotation`, `test_slow_rotator_excluded_from_strict_witnesses`, `test_static_turntable_parallax_from_caller_pose`, `test_textured_border_still_promotes_dominant`
- `tests/test_build_v.py`: `test_articulated_hinge_stage3_end_to_end`, `test_causal_pair_selection`, `test_child_live_pose_and_per_part_parallax`, `test_deformgraph_metric_units_pairing`, `test_depth_order_dropped_past_80deg_nonplanar`, `test_enroll_stores_per_pin_covariance`, `test_epipolar_band_scale`, `test_grandchild_routing`, `test_meas_depth_uses_head_pid_vintage`, `test_mixed_baseline_pins_stay_rigid`, `test_perspective_relief_outlier_safe`, `test_phaseb_obs_lock_1to1`, `test_reslice_observable_places_nonempty`, `test_rotation_validation`, `test_score_never_stale_child_map`, `test_stage3_world_frame_unification`, `test_staged_accept_capped_with_outlier_pin`, `test_stale_map_guard_abstains`, `test_synth_map_b_centroid_unbiased`
- `tests/test_build_w.py`: `test_evidence_survives_reinit_totals`, `test_no_double_count_recycled_part_id`, `test_reinit_zero_stale_geometry`, `test_split_keyframe_skip_and_masked_frame`, `test_verify_staged_gt80_finite_det_guards`
- `tests/test_build_x.py`: `test_cov_ref_not_scaled_by_sigma`, `test_mask_place_map_helper_and_floor`, `test_phaseb_centered_depths_fall_back_to_ortho`, `test_refresh_2d_preserves_fg_mask_and_view_id`, `test_unobservable_hygiene_and_trust_bypass`
- `tests/test_build_y.py`: `test_build_inputs_weak_perspective_feed`, `test_drift_abstention_honoured_in_assemble`
- `tests/test_calibration_ties.py`: `test_assign_splits_size_balanced`, `test_atomsfit_un_curved_fallback_and_score2`, `test_llr_curve_score2_breaks_top_bin_ties`, `test_tpr_at_fpr_heavy_ties_fast_and_exact`, `test_tpr_at_fpr_lexicographic_tie_break`
- `tests/test_closed_loop_z3.py`: `test_ablate_top_down_ego_only`, `test_internal_video_depth_build`, `test_ref2d_grace_hysteresis`, `test_split_2d_registers_parts_and_stage3`, `test_top_down_decay_within_3_frames`, `test_top_down_suppression_restores_ego`
- `tests/test_commit3_support_decoupling.py`: `test_gate_support_count_recorded`, `test_gate_support_union_widens_region_past_mover`, `test_provisional_fg_minority_unions_enclosure_strong_rows`, `test_provisional_fg_sufficient_stays_fg_only`
- `tests/test_commitB_selection_masks_scale.py`: `test_F10F23_form_cues_from_readout_slot_with_dedup`, `test_F13_fold_step_normal_agree_only_when_coherent`, `test_F14_per_place_scale_not_view_extent`, `test_F16_curvature_soft_saturation_and_floor`, `test_F1_ranked_selection_prefers_landmarks_and_dead_block_gone`, `test_F20_surface_activity_masked_background`, `test_F22_amodal_requires_tangent_chord_alignment`, `test_F2F3_masked_smoothing_no_shadow_bleed_clip_keeps_gradients`, `test_F4_emit_colour_valid_col_guard_and_abstain`, `test_F5_mirror_candidates_radius_filter_before_truncation`, `test_F6_single_border_gate_verdict`, `test_F7_parallel_both_endpoints_and_cocircular_chord_required`, `test_F8_guards_rgb_push_sample`
- `tests/test_commitD_tracked_frames.py`: `test_F15_antipodal_midpoint_perpendicular_slerp`, `test_F15_directed_frame_continuous_in_coherence`, `test_F17_frame_prior_blends_and_provenance_reported`, `test_F17_objectness_excludes_dense_samples_on_cluttered_border`, `test_F24_border_gate_hysteresis_band`, `test_drift_cap_stales_teleporting_tracks`
- `tests/test_commitF_calibration.py`: `test_F_scale_table_invariants`, `test_F_scales_refit_values`, `test_F_temperatures_refit_values`, `test_F_uniform_view_emits_zero_step_edges`
- `tests/test_dorsal_seam_cut.py`: `test_hinge_link_overrides_seam_cut_for_that_pair_only`, `test_legacy_none_parity`, `test_seam_cut_stops_blind_merge_and_tags_provenance`, `test_seam_cut_validation`, `test_seam_keep_vote_cannot_create_or_remove_links`, `test_singleton_fragment_preserved_only_when_opted_in`, `test_spatial_singleton_fragment_tagged_under_preserve`
- `tests/test_extended_representations.py`: `test_append_only_old_slots_bit_identical`, `test_boundary_extended_coverage_abstention`, `test_boundary_extended_gabor_tied_to_support`, `test_boundary_extended_log_ratio_scale_invariant`, `test_boundary_extended_valid_col_gates_chroma_slots`, `test_boundary_log_ratio_matched_logopp_units`, `test_chroma_only_vs_lum_only_edge`, `test_chroma_share_material_vs_shadow`, `test_colour_axial_triple_fires_zero_gabor`, `test_colour_centre_surround_gated_by_valid_col`, `test_colour_dab_is_vector_norm_hue_rotation_counts`, `test_colour_edge_sided_contrast_slot60`, `test_colour_slot60_isoluminant_edge_fires`, `test_colour_slot60_lab_fallback_scaled`, `test_curvature_circle_vs_straight_edge`, `test_extended_slot_scale_floors`, `test_gabor_wavelengths_scale_below_r10`, `test_pooled_chroma_orientation_gates_invalid_sites`, `test_structure_annulus_valid_fraction_through_readouts_for`, `test_structure_extended_annulus_valid_fraction_counts_valid`, `test_structure_extended_histograms_sum_to_one`, `test_structure_extended_ring_landmark_floor`, `test_structure_extended_valid_col_gates_chroma_hists`, `test_structure_lum_hist_gates_by_valid`, `test_texture_phase_stripes_vs_ramp`
- `tests/test_h3c_provisional_coverage.py`: `test_minority_union_fires_against_uncapped_strong_count`
- `tests/test_i4_provisional_dedup.py`: `test_fallback_return_has_no_duplicates`, `test_minority_trigger_uses_unique_strong_count`
- `tests/test_l11_l13_l15a_flags.py`: `test_all_new_flags_default_false`, `test_aniso_param_laws_and_fallbacks`, `test_cut_by_labels_majority_tie_and_w_fallback`, `test_cut_by_labels_standalone`, `test_cut_by_labels_voteless_fallback_votes`, `test_deform_dim1_less_strain_no_false_tear_and_attenuation`, `test_deform_flags_off_bit_identical`, `test_keypoint_sidecar_and_runner_extraction`, `test_l11_aniso_params_reject_bool`, `test_l15a_site_a_lk_translation_and_t_plus_1`, `test_l15a_site_b_stage2_split_cut`, `test_memory_greedy_pairs_and_score_against_flags`, `test_refine_flags_off_identical_and_parallel_preference`
- `tests/test_l7_l8_l9_l15b_flags.py`: `test_all_new_flags_default_off`, `test_l15b_region_shape_shadow_attenuation`, `test_l15b_shadow_mean_accepts_array_points`, `test_l15b_surface_member_vertices_sampled`, `test_l15b_surface_shadow_attenuation`, `test_l7_age_once_per_call_and_permanence`, `test_l7_border_frac_veto_and_boundary`, `test_l7_enc_motion_or_rescue`, `test_l7_fg_motion_ego_compensation`, `test_l7_freeze_garbage_kwargs_never_raise`, `test_l7_frozen_guards_flagoff_freezes`, `test_l7_guard_parsers_reject_bool_and_inf`, `test_l7_hold_resets_veto_streak`, `test_l7_note_inert_when_flag_off`, `test_l7_periodic_reg_veto`, `test_l7_provisional_revocation_three_vetoes`, `test_l7_runner_freeze_helpers`, `test_l7_runner_tick_revokes_and_clears_z4_region`, `test_l7_static_tracks_do_not_rescue_low_enclosure`, `test_l7_step_frame_freeze_frame_not_aged`, `test_l8_build_place_map_descriptors_invariant`, `test_l8_interior_map_helper_contract`, `test_l8_nonfinite_interior_abstains`, `test_l8_place_figure_weight_cluttered`, `test_l8_reslice_child_passes_interior`, `test_l8_runner_info_floor`, `test_l8_step_frame_primary_build_passes_interior`, `test_l9_parts2d_live_resolution_in_motion_gate`, `test_l9_static_candidates_when_all_fg_lapsed`, `test_l9_static_readmit_blocked_unless_hold`, `test_l9_static_readmit_hold_admits_without_cold_effects`
- `tests/test_lenses_audit_fixes.py`: `test_anchor_polarity_clamps_to_declared_span`, `test_anchor_polarity_non_finite_split_abstains`, `test_chain_clip_bin_rejects_bool_and_degenerate_span`, `test_contour_tangent_hairpin_one_sided_fallback`, `test_contour_tangent_is_local_and_ring_aware`, `test_contour_tangent_malformed_ordinal_skipped`, `test_contour_tangent_ring_matches_travel_members`, `test_contourlens_fg_gate_drops_u_contradicted_edge`, `test_contourlens_fg_gate_drops_v_only_contradicted_edge`, `test_contourlens_fg_gate_measures_from_bo_anchor_position`, `test_endstopped_argmax_ignores_low_energy_channels`, `test_endstopped_flat_plateau_emits_nothing`, `test_illusory_strength_is_clamped_before_bin_and_population`, `test_junction_lens_rejects_two_slot_rows`, `test_keypoint_nms_matches_reference_algorithm`, `test_keypoint_nms_non_positive_scales_do_not_produce_nan`, `test_open_polyline_endpoints_do_not_pollute_curvature_histogram`, `test_ownership_contradiction_helper`, `test_region_shape_fold_population_uses_bin_centre`, `test_surface_degraded_fallback_abstains_flat_on_absent_slots`, `test_surface_flank_none_hue_abstains_on_both_paths`, `test_surface_full_pooled_unpopulated_colour_still_governs`, `test_surface_partial_pooled_falls_back_per_axis_to_colour`, `test_surface_partial_pooled_unpopulated_colour_agrees_with_bins`, `test_surface_pooled_material_overrides_colour_in_bins`
- `tests/test_m36_audit_fixes.py`: `test_anchor_bands_are_disjoint_and_the_lookups_missed`, `test_anchor_bytes_numpy_scalar_is_the_same_bytes`, `test_chain_and_region_anchors_resolve_through_their_producer`, `test_circularity_moves_with_shape`, `test_endstopped_claims_mask_low_energy_channels`, `test_filters_handle_grayscale_and_rgba_shapes`, `test_identical_population_scores_one`, `test_image_area_comes_from_the_frame_shape`, `test_keypoint_variances_are_the_two_axes`, `test_observation_and_dense_field_accept_grayscale`, `test_regularity_is_periodicity_not_brightness_or_smoothness`, `test_roughness_is_normalised_entropy_not_var_times_100`, `test_texture_contrast_is_not_a_two_valued_slot`, `test_texture_richness_guards_absent_and_nonfinite_slots`
- `tests/test_m38_b_fixes.py`: `test_an_isoluminant_boundary_is_a_wall`, `test_an_unmeasured_hue_is_a_flat_axis_not_bin_zero`, `test_the_field_reads_the_observation_colour`, `test_the_grey_is_bt709_on_linear_light`
- `tests/test_m38_f6_keypoints.py`: `test_a_blank_frame_emits_nothing`, `test_across_the_edge_is_tighter_than_along_it`, `test_the_floor_does_not_cost_a_real_image_a_keypoint`, `test_the_pair_is_two_numbers`, `test_the_variance_is_not_the_clip_and_has_more_than_one_value`
- `tests/test_m42_node_rule.py`: `test_the_rule_charges_the_candidate_through_its_weak_side`
- `tests/test_m57_content_windows.py`: `test_the_dense_tier_emits_nothing_where_there_is_no_content`, `test_the_nodes_carry_their_own_windows_and_kinds`, `test_the_observation_has_no_lattice_nodes_and_no_unmeasured_boundary`, `test_the_texture_population_is_weighted_to_the_node`, `test_the_window_is_measured_from_the_content`
- `tests/test_m57_endstop_strength.py`: `test_the_graded_strength_axis_separates_two_terminations_in_the_same_bin`, `test_the_strength_the_lens_reports_is_continuous`, `test_two_sharpnesses_give_different_endstopped_signatures`
- `tests/test_m57_no_lattice.py`: `test_no_node_sits_on_the_lattice_at_any_frame_size`, `test_the_content_nodes_still_carry_colour_texture_and_boundary`, `test_the_lattice_and_its_constants_are_gone`, `test_the_node_count_follows_the_content_not_the_frame`
- `tests/test_m57_polarity_split.py`: `test_the_on_and_off_halves_are_separated_and_reach_the_class`, `test_the_reading_is_taken_at_the_subpixel_position`, `test_the_two_sides_of_a_stripe_have_opposite_polarity`
- `tests/test_m57_scale_invariance.py`: `test_a_keypoint_is_found_at_the_same_relative_scale_at_every_size`, `test_the_endstopped_flank_length_scales_with_the_frame`, `test_the_sigma_ladder_is_the_same_ladder_in_object_units_at_every_size`
- `tests/test_m57_surface_hue.py`: `test_a_colour_step_and_a_luminance_step_of_the_same_contrast_are_different_hues`, `test_the_flank_reports_its_own_hue_and_the_hue_step`, `test_the_surface_hue_population_follows_the_measured_hue`
- `tests/test_m57_texture_colour_roles.py`: `test_colour_only_boundary_fires_the_colour_role_and_not_the_texture_role`, `test_texture_only_boundary_fires_the_texture_role_and_not_the_colour_role`, `test_the_two_roles_carry_their_own_class_and_unit_table`
- `tests/test_m60c_c4_abstain.py`: `test_a_real_turn_is_still_measured`, `test_an_empty_turn_is_absent_not_the_median_level`, `test_the_slot_count_is_unchanged`
- `tests/test_m60c_c5_curvecomplex.py`: `test_the_anchor_is_unwrapped_from_the_role_tuple`
- `tests/test_m63_d14_elongation_arm.py`: `test_unmeasured_elongation_preserves_peak_with_absent_slot`
- `tests/test_m63_d21_chromatic_winner.py`: `test_symmetric_mask_selects_correct_winner`
- `tests/test_m63_p0_chroma_wiring.py`: `test_chroma_credit_combined_with_luminance`
- `tests/test_m64_a5_d23.py`: `test_d23_max_is_associative_all_orderings`, `test_d23_max_is_associative_random`, `test_d23_winner_is_the_max`
- `tests/test_m64_phase2_2_chroma_polarity.py`: `test_polarity_uses_rich_summary_before_field`
- `tests/test_m70_audit_fixes.py`: `test_aniso_params_rejects_bool_components`, `test_batch3_bag_channel_weights`, `test_batch3_boundary_upgrades`, `test_batch3_build_place_map_hooks`, `test_batch3_continuity_and_correspondence_hooks`, `test_batch3_continuity_knn_and_missing_edges`, `test_batch3_retrieval_and_pooling`, `test_border_ownership_edge_emits_opposite_signs_only`, `test_calibration_profile_load_refuses_missing_stale_and_tampered_provenance`, `test_dense_field_cache_invalidates_same_path_rewrite`, `test_depth_frame_roundtrip_and_mixed_frame_rejection`, `test_epipolar_band_width_scales_to_map_b_pixels`, `test_estimate_orthographic_pose_tilted_planar_regression`, `test_estimate_orthographic_pose_vertical_plane_regression`, `test_extra_agreement_dtheta_wrap_and_signed_border_own`, `test_extract_motifs_frame_aligned_bearings`, `test_fit_evidence_drops_nonfinite_rows`, `test_item2_hungarian_c_out_validation_and_no_drop`, `test_item2_rel_holdout_guard`, `test_item4_continuity_knn_duplicate_anchors_zero_self_loops`, `test_item6_surface_lum_only_dark_background_guard`, `test_modulation_rejects_nonfinite_confidence`, `test_parallax_parallel_flow_admits_near_zero_negative_rho`, `test_place_bool_and_observable_depth_contract`, `test_place_bundles_falls_back_to_lifted_place_depth_and_rejects_conflicts`, `test_place_channel_scores_and_discrimination_run`, `test_refine_stable_ties_and_edge_denominators`, `test_reliability_rejects_nonfinite_auc`, `test_reliability_requires_every_channel`, `test_score_colour_query_weights_sliced_to_features`, `test_score_zero_agreement_edge_counts_evaluated`, `test_structure_mirror_sector_reflection_mapping`, `test_veto_weights_preserve_mean_and_all_veto_abstains`
- `tests/test_m70_continuity.py`: `test_kind_vocabularies_are_pairwise_disjoint`
- `tests/test_m70_correspondence.py`: `test_absolute_colour_shift_preserves_ranking`, `test_bearing_agreement_wraps_at_the_2pi_seam`, `test_coverage_penalty_caps_lucky_pairs`, `test_struct_floor_damps_the_collapse_but_not_a_mid_value`, `test_typed_edge_agreement_rules`
- `tests/test_m70_frontend_isolation.py`: `test_constancy_is_stored_and_used_by_colour_edges`, `test_dense_cache_keys_only_dense_settings`, `test_dense_frontend_uses_linear_opponents_and_reflected_borders`, `test_grey_world_keeps_linear_channel_ratios_at_highlights`, `test_image_to_segregated_structural_match_in_clean_process`
- `tests/test_m70_hygiene.py`: `test_agreement_matrices_match_scalar_kernel_both_modes`, `test_canonical_keys_are_pure_and_order_independent`, `test_m70_hot_path_never_imports_binder`, `test_median_nn_distance_and_effective_radius`, `test_relational_term_vectorized_matches_scalar_formula`, `test_size_ratio_absent_rules`, `test_symmetric_knn_filter_union_distance_and_identity`, `test_vote_conflict_is_none_for_non_per_channel_source_contract`
- `tests/test_m70_pack1.py`: `test_abstentions`, `test_affine_report_roundtrip_edge`, `test_affine_shear`, `test_affine_twist`, `test_bundle`, `test_capped_weights`, `test_contours`, `test_contracts`, `test_depths`, `test_distinct_objects`, `test_dorsal_fixes`, `test_ior_firewall_and_local_geometry`, `test_knob`, `test_projection`, `test_proposals_and_fallback`, `test_small_gallery`, `test_socket`, `test_stage1_metric`
- `tests/test_m70_stress_clutter.py`: `test_bundle_fixed_summary_and_frames`, `test_bundle_freshness_and_views`, `test_centroid_shift_miss_rate`, `test_common_fate_socket_cases`, `test_diagnostics_affine_differential`, `test_diagnostics_pre_gate_differential`, `test_extreme_aspect_ratio`, `test_heavy_clutter_centroid`, `test_illumination_gradient_and_occlusion`, `test_ior_distractor_loop_and_firewall`, `test_knob_adversarial_and_stack_guard`, `test_metrics_summary`, `test_outlier_depth_sensitivity_and_guard`, `test_query_cohort_scaling`, `test_query_view_imbalance_and_extremes`, `test_query_weight_fuzz_1000`, `test_robustness_determinism_and_speed`, `test_salience_targeted_fixes`, `test_speckle_does_not_steal_slots`
- `tests/test_m70_v2_synthetic.py`: `test_border_ownership_opposite_detections_cancel_to_zero`, `test_channel_similarity_and_modulation_are_bounded_and_monotone`, `test_coarse_gate_region_restricts_query_places`, `test_coarse_gate_ties_are_deterministic`, `test_continuity_emit_mode_validates_and_hard_is_default`, `test_edge_similarity_weights_and_co_present_signal`, `test_edge_terms_are_real_four_component_dict_not_composite_label`, `test_every_m70_module_is_covered_by_the_code_digest`, `test_explicit_vsim_mode_overrides_learned_static_profile_mode`, `test_fit_edge_parameters_loo_fold_does_not_leak_held_out_object`, `test_fit_edge_parameters_prefers_discriminative_term`, `test_fit_edge_parameters_zero_signal_and_low_support_uniform`, `test_fovea_region_isolates_frame_scale_and_summary`, `test_geometry_only_edge_weights_and_co_presence_are_selectable`, `test_geometry_only_weights_ignore_readout_swap_and_coupled_reacts`, `test_independent_per_channel_vote_unaffected_by_vetoing_channels`, `test_llr_curve_score_is_non_decreasing_on_dense_grid_synthetic`, `test_missing_edge_rows_do_not_poison_geometric_edge_terms`, `test_per_channel_voting_converges_to_one_shared_alignment`, `test_readouts_for_rejects_mismatched_nodes_and_dense_pts`, `test_refine_rollback_keeps_pairs_and_affine_in_sync`, `test_robust_affine_downweights_outliers_and_bounds_reject`, `test_signed_border_ownership_flips_with_figure_side`, `test_soft_edge_kind_compat_and_modes`, `test_structure_modulation_uses_tolerance_and_leaves_raw_node_intact`, `test_variable_similarity_is_bounded_and_shrinks_toward_uniform`, `test_variable_similarity_low_support_and_zero_signal_return_uniform`, `test_vote_conflict_metric_behaves_sensibly`, `test_vsim_outputs_exposed_separately_and_raw_node_untouched`
- `tests/test_m70_v2_v21_synthetic.py`: `test_bilateral_symmetry_fires_on_mirrored_points`, `test_chamfer_distance_per_dim_kernel_and_legacy_selectable`, `test_cocircular_curvature_sign_separates_c_and_s_curves`, `test_collinear_requires_both_endpoints_aligned`, `test_flat_patch_emits_no_spurious_boundary_edges`, `test_geometry_only_weight_corner_turn_keeps_half_weight_at_90deg`, `test_isophote_curvature_distinguishes_curved_contour_and_flat_ramp`, `test_opponent_deadband_and_part_offset_survival`, `test_roughness_floor_and_count_one_isotropy_shrink`, `test_single_outlier_dim_does_not_collapse_channel`, `test_uniform_tiny_noise_emits_zero_step_kinds`
- `tests/test_m70_v2_v21_upgrades_synthetic.py`: `test_bend_sign_zero_is_neutral_not_c_curve`, `test_coarse_colour_dims_are_written_for_low_frequency_stability`, `test_colour_anchor_lab_slice_excludes_coarse_dims`, `test_comb_geometric_mean_vetoes_one_collapsed_channel`, `test_edge_reciprocity_cue_is_soft_in_extra_agreement`, `test_frame_angle_blend_has_no_180_degree_jump_at_r_norm_012`, `test_junction_type_split_distinguishes_T_from_3d_vertices`
- `tests/test_m70_v2_v22_synthetic.py`: `test_bilateral_symmetry_accepts_mirror_and_rejects_point_reflection`, `test_channel_distinct_selection_priorities_and_jaccard_diagnostic`, `test_collinear_emitter_weight_matches_geometry_only_weight`, `test_curvature_is_gated_by_gradient_magnitude_floor`, `test_estimate_mirror_axis_prefers_vertical_on_wide_bilateral_shape`, `test_estimated_mirror_axis_reflects_principal_orientation`, `test_flags_use_saturated_presence_not_fraction_of_all_nodes`, `test_long_range_part_offset_survives_weight_floor_and_structure_bands`, `test_oriented_energy_histogram_bins_and_slots`, `test_sidecar_detections_feed_flags_in_readouts`, `test_sidecar_positions_are_read_without_touching_anchor_of_node`, `test_stale_sidecar_ids_without_signature_are_skipped`, `test_step_weights_use_strength_and_gap_not_endpoint_agreement`, `test_structure_slot3_is_local_landmark_density_not_local_extent`, `test_surface_shading_gradient_magnitude_and_directed_frame`, `test_termination_kind_is_in_disjoint_vocabulary_and_weight`, `test_v_shape_is_rejected_by_mutual_tangent_alignment`
- `tests/test_m70_wiring_smoke.py`: `test_adapter_foveated_center_and_channel_mask`, `test_dorsal_geometry_edge_schema_matches_repo`, `test_pack1_end_to_end_smoke`
- `tests/test_new_cues.py`: `test_build_2d`, `test_common_fate_pause_holds`, `test_ego_gate_unblocks_parallax_map_build`, `test_ego_regimes`, `test_form_cues_segregated`, `test_fusion_conflict_and_ablation`, `test_looming`, `test_occlusion_and_accretion`, `test_ordinal_pairs_populated_and_ablated`, `test_parallax_order_and_yaw_ambiguity`, `test_ref2d_refresh_on_overlap_drop`, `test_rigidity_2d`, `test_track_mask_and_split`
- `tests/test_p6ext.py`: `test_ego_static`, `test_lifecycle_and_liveness`, `test_polarity_separates_legs_from_spokes`, `test_pose_fit_recovers_rotation`, `test_rigid_vs_hinge`, `test_sparse_deformation_follows_translation`, `test_stage0b_recovers_known_slope`, `test_static_camera_moving_lid_reaches_l5`
- `tests/test_p6ext_audit_fixes.py`: `test_belief_uses_live_evidence_only`, `test_enclosure_colour_fallback_is_2d`, `test_greedy_assignment_nan_row_cannot_steal_place`, `test_greyscale_store_prototype_is_Lstar`, `test_greyscale_texture_on_Lstar_scale`, `test_par_hard_stripping_all_seeds_abstains`, `test_ref2d_population_frame1_stamps`, `test_refresh_2d_inherits_ids_and_reuses_gate`, `test_refresh_2d_stub_maps_without_places`, `test_reinit_clears_positions_and_freeze_state`, `test_scale_helpers_dark_uint8_and_float01_agree`, `test_split_transfers_founded_and_canon_epoch`, `test_static_matched_entry_popped_on_early_return`, `test_step_frame_nan_bg_row`, `test_step_frame_nan_fg_row_alignment`, `test_tracked_view_input_legacy_str_keys`, `test_tracked_view_input_live_prune_keeps_sidecars`, `test_tracked_view_input_moves_unanchored_sidecars`, `test_verify_undercued_slot0_cannot_veto`
- `tests/test_phaseB_tracked_view.py`: `test_active_anchors_region_only_proposers_guarded`, `test_b2_proposal_cap_never_exceeds_live`, `test_distant_sidecar_follows_ego_not_neighbour_drag`, `test_distant_sidecar_stale_when_ego_abstains`, `test_freeze_enc_contrast_excludes_border_abstain`, `test_no_proposal_when_ego_abstains`, `test_out_of_frame_measured_anchor_dropped_not_clipped`, `test_provisional_motion_seeds_pre_bank`, `test_still_part_proposed_by_colour_continuity`
- `tests/test_postH_fixup.py`: `test_adjacency_scale_relative_threshold`, `test_boundary_reserves_contours_not_termination`, `test_cocircular_chord_guard_rejects_parallel_tangents`, `test_cocircular_mutual_arc_with_cues_present`, `test_cocircular_sameside_arc_needs_curvature_corroboration`, `test_flat_solid_colour_step_fires_flat_noise_silent`, `test_pipeline_containment_candidates_below_045`, `test_pipeline_solid_flat_colour_halves_step`, `test_reserve_loop_respects_used_neighbours`, `test_structure_enclosure_below_045_emits_containment`, `test_structure_typed_reserves_skip_used_neighbour`
- `tests/test_provisional_starve_rescue.py`: `test_all_bg_tracks_rescued_by_enclosure`, `test_fg_enclosure_path_unchanged_when_sufficient`, `test_motion_branch_sufficient_unchanged`, `test_motion_enc_strong_subset_returned`, `test_motion_enc_weak_prefers_enclosure_rescue`, `test_no_enclosure_map_no_unranked_dump`
- `tests/test_remediationCfold_gate.py`: `test_flat_view_emits_zero_fold_edges`, `test_fold_emission_is_gated_far_below_raw_activity_rate`
- `tests/test_remediationF25_F28.py`: `test_colour_step_floor_is_documented_minimum`, `test_containment_requires_actual_enclosure`, `test_contour_recall_preserved_on_chart_and_cat1`, `test_corner_junction_cues_survive_selection_on_chart`, `test_flat_grey_noise_emits_zero_edges`, `test_geometric_pair_also_emits_corner_and_junction_cues`, `test_long_range_tag_only_on_genuinely_far_pairs`, `test_mirror_axis_abstains_on_circular_cloud`, `test_pooled_tensor_absolute_energy_floor`, `test_surface_local_cap_mirrors_colour`, `test_unique_neighbour_selection_and_reserves`
- `tests/test_remediationF9_validity.py`: `test_agr_all_invalid_rows_abstain_gap2`, `test_all_invalid_pair_no_photo_agreement_gap2`, `test_dim_agreement_below_coverage_floor_abstains`, `test_dim_agreement_disjoint_masks_abstain`, `test_dim_agreement_joint_dims_only`, `test_dim_agreement_legacy_bit_identical_without_masks`, `test_flat_noise_slots_abstain_e2e`, `test_readout_valid_masks_roundtrip_and_legacy`, `test_textured_slots_stay_alive_e2e`
- `tests/test_remediationR2_f21_serial.py`: `test_R2_chord_test_symmetric_no_orthogonal_false_fire`, `test_R2_continuity_dist_extent_gapn_support`, `test_R2_graph_flags_vec_denominator_vec_only`, `test_R2_place_figure_weight_uniform_clip_and_abstain`, `test_R2_placemap_serialization_roundtrip`, `test_R2_v2_zero_signed_emits_zero_vector`
- `tests/test_remediationR4_polish.py`: `test_boundary27_validity_gated_on_coherence`, `test_extended_slot12_invalid_when_meanabs_zero`, `test_soft_centres_align_with_hard_bins`, `test_structure_sym_requires_jointly_valid_slots`, `test_surface30_validity_gated_on_shade_presence`, `test_surface_lum_block_cleared_without_tensor`
- `tests/test_rw_fb_logratio_flags.py`: `test_companion_flags_do_not_force_enable_figure_gain`, `test_fb_occlusion_mask_abstains_on_bad_input`, `test_fb_occlusion_mask_consistent_flow_zero`, `test_fb_occlusion_mask_inconsistent_flow_barrier`, `test_log_ratio_surface_basic_and_decay`, `test_log_ratio_surface_gain_norm_and_abstain`, `test_log_ratio_surface_warp_uses_backward_flow`, `test_random_walker_abstains`, `test_random_walker_col_pre_and_grey`, `test_random_walker_fb_barrier_attenuates`, `test_random_walker_partial_overlap_pixels_are_free`, `test_random_walker_region_crop_zero_outside`, `test_random_walker_splits_at_step`, `test_runner_fb_only_records_metadata_no_rw_change`, `test_runner_flags_default_off_and_state`, `test_runner_log_ratio_only_maintains_state_no_figure`, `test_runner_reinit_resets_companion_state`, `test_runner_rw_flag_off_bit_identical_region`, `test_rw_prob_ownership_preserved_under_temporal_trim`
- `tests/test_speed_gabor.py`: `test_compute_responses_parity`, `test_conv2d_odd_even_and_dtypes`, `test_sliced_bank_lazy_prep`
- `tests/test_stage3_fixes.py`: `test_belief_lab_with_mask_still_gates`, `test_belief_lab_without_mask_does_not_gate`, `test_n5_provisional_union_uses_unique_fg_count`, `test_n6_f1_probe_gt_uses_source_index`, `test_n6_f1_probe_stride_matches_loader`
- `tests/test_stage6_fixes.py`: `test_apply_arm_d_fallback_on_fitted_scale`, `test_boot_universe_is_union_of_arms`, `test_build_constellations_dedupes_records`, `test_constellation_llr_any_missing_vertex_abstains`, `test_d_blend_never_negative_tight_atoms`, `test_fit_arm_d_ignores_uncovered_rows`, `test_gather_entries_ident_or_across_records`, `test_linking_rejected_proposal_leaves_no_trace`, `test_provisional_few_strong_falls_to_motion_last_resort`, `test_provisional_strong_subset_replaces_motion_set`, `test_rank_cost_penalty_clipped_at_documented_ratio`, `test_summary_excludes_categorical_defining_sig`
- `tests/test_stageE_contracts.py`: `test_e1_rank_cost_orders_by_gaussian_nll_not_proximity`, `test_e2_kernel_distance_bounded`, `test_e2_sigma_band_and_logdet_band`
- `tests/test_tracking_identity_commit2.py`: `test_bg_identity_kd_fallback_degrades_with_drift`, `test_bg_identity_persistent_ids_exact`, `test_lktracks_cap_raised_to_enrollment`, `test_runner_bg_ids_contract_and_glue`
- `tests/test_wiring_contracts.py`: `test_bundle_check_exits_zero`, `test_every_live_py_owned_exactly_once`, `test_fourteen_folders_with_wiring_and_bundles`, `test_global_maps_exist`, `test_matching_has_zero_cv2_imports`, `test_no_new_forbidden_cross_folder_imports`
- `tests/test_z4_flags.py`: `test_cf_smoothing_pulls_isolated_mover`, `test_local_ordinal_locality_gate`, `test_motion_gate_off_is_legacy_passthrough`, `test_motion_gate_region_and_disjoint_rejection`, `test_ref2d_population_admits_new_tracks_without_refresh`, `test_ref2d_population_retires_stale_tracks`, `test_robust_fg_keep_dominant_cluster`, `test_robust_fg_keep_small_or_connected`, `test_z4_flags_default_off`, `test_z4_flags_opt_in`
- `tests/test_z5_fixes.py`: `test_amodal_swallowed_legacy_fires_additive`, `test_bilateral_typed_suppresses_part_offset`, `test_colour_local_threshold_emits_steps`, `test_colour_local_threshold_uniform_view_stays_silent`, `test_colour_step_mode_validated`, `test_containment_typed_suppresses_part_offset`, `test_coverage_fill_reaches_low_texture_region`, `test_mem_coast_holds_when_memory_matches`, `test_mem_coast_relaxes_on_false_lock`, `test_mem_occlusion_relaxes_and_empty_abstains`, `test_mem_off_and_no_ref_abstain`, `test_mem_proposal_rejected_on_false_lock`, `test_mem_small_object_synthetic`, `test_structure_selection_reserves_typed_kinds`, `test_support_radius_pin_honored_and_validated`, `test_z5_flag_removed`
- `tests/test_z7b_figure.py`: `test_abstain_band_borderline_and_default_off`, `test_activity_col_isoluminant_centreline`, `test_brown_on_blue_silhouette_typed_at_centreline`, `test_figure_unites_moving_head_still_torso`, `test_flat_empty_honest_abstention_and_typed_errors`, `test_flat_field_all_none_and_motion_abstains`, `test_greyscale_figure_seals_step`, `test_interior_stripe_filled_in_f_preserved_in_b`, `test_parallax_seals_and_abstains_honestly`, `test_place_capture_and_bbox`, `test_same_colour_different_texture_separates`, `test_shadow_centreline_is_luminance_only`
- `tests/test_z7c_reconcile.py`: `test_abstain_band_borderline_z7c`, `test_act_col_brown_on_blue_and_isoluminant`, `test_depth_order_near_is_not_figure`, `test_interior_field_dense_act_col_barrier`, `test_moving_head_still_torso_united_stripe_in_f_not_b`, `test_noncat_object_and_empty_scene_abstention`, `test_parallax_unobservable_and_invalid_inputs_abstain`, `test_shadow_hue_change_fails_part1`, `test_shadow_pure_cast_shadow_passes_both_parts`, `test_shadow_specular_highlight_and_flat`, `test_shadow_textured_dark_material_fails_part2`
- `tests/test_z7d_enclosure_seeding.py`: `test_filter_seed_points_appearance_gate_and_abstentions`, `test_filter_seed_points_enclosure_gate_stops_poisoned_belief`, `test_filter_seed_points_rejects_off_object_distractors`, `test_fuse_gain_no_flood_when_consistency_negative`, `test_fuse_gain_vectorised_matches_scalar_reference`, `test_near_not_figure_regression`, `test_shadow_two_part_regressions`
- `tests/test_z7f_info_consistency.py`: `test_cold_pool_abstains_without_fg_identity`, `test_colour_v2_metadata_excluded_neutrals_abstain`, `test_default_cfg_bit_identical_and_near_not_figure`, `test_eval_harness_persistence_wiring`, `test_freeze_anchor_default_is_legacy`, `test_freeze_anchor_defers_low_info_then_freezes_structured`, `test_freeze_warmup_resets_on_lowinfo_and_proto_jump`, `test_fuse_gain_exterior_plateau_no_glow_interior_no_holes`, `test_grey_normalization_float_uint8_and_dark`, `test_interior_stripe_holefill_survives_in_F_typed_in_B`, `test_orientation_gate_seals_stripes_control_unites`, `test_origin_lut_cold_priority_and_ttl_reset`, `test_pooling_ridges_stay_distinct`, `test_recall_coverage_asymmetric_cross_regime`, `test_regressions_bundle_rasterize_fingerprint_persist`, `test_richness_archetype_ordering`, `test_sample_bilinear_outside_domain_zero`, `test_shading_step_unites_and_hue_step_seals`, `test_shading_trio_audit_criteria`, `test_shadow_achroma_zero_warm_coloured_high`, `test_single_ridge_enclosure_no_clip1_ring_contrast_kept`, `test_slot0_veto_never_emits_verified`, `test_z7e_ttl_decay_guard_untouched`
- `tests/test_z7g_fixes.py`: `test_bilateral9_no_edge_hole_and_seam_recall`, `test_boundary_magnitude_weighted_richness`, `test_cold_reacquisition_filter`, `test_colour_pair_valid_outer_ring`, `test_colour_prototype_and_ungated_streak_reset`, `test_cumulative_chroma_bound_and_mean_neighbour`, `test_neutral_chroma_floor`, `test_runner_corroboration_trim_and_stale_clear`, `test_runner_ungated_frame_resets_freeze_streak`, `test_scale_normalised_probes_2x_and_thin_limb`, `test_screened_poisson_enclosure_no_midline_cliff`, `test_sideways_translation_parallax_observable`
- `tests/test_z8a1_fixes.py`: `test_z8a1_1_gyro_witness_recovers_correct_edges`, `test_z8a1_1_parallel_flow_abstains_without_gyro_witness`, `test_z8a1_1_translate_plus_yaw_centred_near_never_inverts`, `test_z8a1_2_common_fate_not_gated_on_drift_valid`, `test_z8a1_3_place_matching_uses_cur_xy`, `test_z8a1_4_visibility_nan_clamps_zero_and_stays_finite`, `test_z8a1_4_visibility_never_reduces_positive_llr`, `test_z8a1_6_border_app_absent_without_modes`, `test_z8a1_6_border_app_abstains_subject_fills_frame`, `test_z8a1_6_border_app_applies_at_plurality_share`, `test_z8a1_6_border_app_fallback_keeps_all_matching_subject`, `test_z8a1_6_border_app_rejects_dominant_border_seeds`
- `tests/test_z8a_phase1.py`: `test_diffuse_enclosure_bounds_empty_and_ringed`, `test_l12_reinit_clears_witnesses`, `test_l12_score_softens_only_verified_object`, `test_l12_verify_caches_visibility_witness_post_twin`, `test_l14_fg_only_looming_not_drowned_by_background`, `test_l14_gate_cap_reads_tminus1_looming`, `test_l14_looming_subtracts_ego_exactly_once`, `test_l1_pan_sweep_observable_rate`, `test_l1_pure_yaw_abstains`, `test_l1_runner_bg_tracks_feed_parallax_static_set_only`, `test_l1_tilted_plane_preserves_planar_fallback`, `test_l1_two_plane_pan_abstains_without_gyro_witness`, `test_l2a_fuse_gain_gate_and_figure_mask_identity`, `test_l2a_resolved_dag_rasterizes_without_parallax`, `test_l3_clipped_white_paw_keeps_luminance_channels`, `test_sp_assemble_dirichlet_single_count`
- `tests/test_z8d_phase3.py`: `test_l10_abstains_when_witness_set_would_collapse`, `test_l10_excludes_persist_interior_from_ego_witnesses`, `test_l7_enc_deferral_resets_warmup_streak`, `test_l7_low_enc_contrast_defers_freeze`, `test_l7_runner_contrast_same_frame_and_cached`, `test_l7_unmeasured_or_disabled_never_defers`, `test_l9_static_matched_witness_never_resets_ttl`, `test_p1_border_modes_corners_counted_once`, `test_p1_corroboration_rejects_weak_cold_minority`, `test_p1_depth_order_never_alters_binary_mask`, `test_p1_guardrail_lines_untouched`, `test_p1_parallax_hard_025_seals_diagonal_boundary`, `test_p1_parallax_hard_025_seals_moving_disk`, `test_p1_raw_specialist_maps_never_mutated`, `test_p1_temporal_only_support_never_resets_ttl`, `test_p1_uncorroborated_drift_expires_at_ttl`, `test_p1_vis_zero_positive_llr_keeps_full_weight`
- `tests/test_z95_checkpoint1.py`: `test_f11_abstained_colour_rows_do_not_inflate_richness`, `test_f11_all_abstained_colour_term_zero`, `test_f14_cf_weights_keyed_by_track_id_bounded`, `test_f1_collision_nearest_wins_loser_unassigned`, `test_f1_far_tracks_never_claim_cat_places`, `test_f2_no_live_ids_legacy_update_only`, `test_f2_prune_floored_at_place_min`, `test_f2_replenished_added_dead_pruned`, `test_f4_hold_still_expands`, `test_f4_veto_relax_abstain_never_expand`, `test_f7_2d_only_valid_map_is_liveness`, `test_f7_reinit_clears_session_state`
- `tests/test_z95_checkpoint2.py`: `test_both_achroma_shadow_is_zero_pin`, `test_f10_consensus_uint8_dark_frame_is_dark`, `test_f10_texture_ridge_noise_floor`, `test_f12_derived_visibility_radius_occludes_far_pin`, `test_f12_legacy_dustbin_off_unchanged`, `test_f13_diagonal_neighbours_enter_scan`, `test_f15_common_epoch_cohort_restriction`, `test_f15_outliers_do_not_flip_verdict`, `test_f17_diagonal_barrier_sealed`, `test_f18_opposite_hue_below_eps_scores_zero`, `test_f19_collapsed_dst_returns_none`, `test_f6_parallax_similarity_from_inliers`, `test_f6_static_and_pan_drift_valid`, `test_f6_tilted_plane_fallback_not_drift_trusted`, `test_f8_positional_border_fallback_removed`, `test_f9_chromatic_material_step_stays_sealed`, `test_f9_textured_shadow_grows_across_at_default_gate`
- `tests/test_z95_checkpoint3.py`: `test_f16_link_radius_threaded_to_seed_filter`, `test_f16_synthetic_smoke_runs`, `test_f20_catchup_mint_when_texture_boundary_skipped`, `test_f21_nonplanar_inversion_not_twin_corrected`, `test_f21_planar_scene_still_verifies`, `test_f22_extra_dict_cache_bounded`, `test_f23_crop_translation_invariance`
- `tests/test_z95_checkpoint4.py`: `test_f15_winsorize_bounds_gross_outliers`, `test_f15_winsorize_preserves_hinge_power`, `test_founding_cohort_restriction`, `test_stage2_enroll_records_epoch`, `test_stage2_test_part_uses_founding_cohort_and_sigma_floor`
- `tests/test_z95_phaseA_cohort.py`: `test_founding_cohort_fold_cap`, `test_founding_cohort_numeric_epoch_order`, `test_full_coverage_cohort_not_extended`, `test_one_sided_founding_cohort_expands_for_coverage`
- `tests/test_z95_phaseA_rigidity.py`: `test_articulated_subset_still_non_rigid`, `test_epoch_tiebreak_numeric_not_lexicographic`, `test_epoch_tiebreak_numeric_strings`, `test_moderate_hinge_still_non_rigid`, `test_outlier_exclusion_shrinks_n_keep`, `test_two_gross_outliers_keep_rigid_at_calibrated_noise`
- `tests/test_z95_phaseA_sigma.py`: `test_reference_cov_uses_frozen_floor_not_live_sigma`, `test_sigma_floor_constant_value`
- `tests/test_z9_phase2.py`: `test_ambiguous_split_abstains_empty_fg`, `test_featureless_border_refuses_promotion_new_module`, `test_reexport_identity`, `test_shaken_camera_twelve_still_points_dominant_wins`, `test_still_camera_keeps_strict_witnesses`, `test_z95_age1_pan_tracks_classified_bg_under_dominant`, `test_z95_age1_static_tracks_classified_bg`, `test_z95_ambiguous_abstains_empty_bg_contract`, `test_z95_fourteen_still_hundred_pan_dominant_bg`
