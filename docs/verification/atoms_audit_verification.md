# Learned Atoms — post-audit-fix verification (synthetic smoke-scale)

**Provenance:** generated with the fixed code on 5 tiny synthetic clips
(4 FIT instance_groups + 1 DEV group, 3 records each). This is a
plumbing/calibration verification, **not** Stage-4 real-data numbers.
The Stage-4 mining data (`atoms_mining/*_pairs.jsonl`) and fit artifact
are absent from this checkout; powered/held-out numbers must be
regenerated once they are restored. Prior Stage 1–4 numbers cited in
commit messages (C0 0.8728, C_coarse TPR@1%FPR dev 0.9145, latency
635.6 ms@128px) were produced by the pre-fix calibration path
(blend curves fitted at alpha=0) and must not be cited as current.

## What the audit fixes changed (Part II)

1. **OOF fold self_disc** (`build_atoms_fit._apply_inner_oof_self_disc`):
   fold vocabs now carry inner split-half OOF self_disc, so blend
   curves and OOF combo weights calibrate at alpha > 0 like inference
   (previously alpha=0 → d_blend ≡ d_raw in OOF).
2. **Arm D scale parity**: uncovered fallback adds the *weighted*
   layout term (w_LAYOUT·rel_pair·E) so it equals full C; covered
   pairs must be corresponding constellation *vertices* (same slot),
   not mere co-members; missing vertices count −1.0 LLR.
3. **Kind ARI** is computed by real KindManager clustering
   (`_kind_ari_entry`); the hardcoded ari=1.0 placeholder is gone.
4. **propose_merge** scores validation records only (∩ kind members).
5. **Eval plumbing**: stem-keyed carr_map actually passed (was dropped
   → carried=False everywhere); negative partners use their own
   radius; OOF rel_c mean-1 normalised like deployable finalize;
   BAG tie-breaker from raw distance (was constant 0.0).
6. **Library**: fit_artifacts NameError (`o_neg`), metric `_sigma`
   no-shrink without overlap evidence, LinkStore pair dedup +
   side-membership, constellation form check in matching, top_k
   actually shapes the coarse key.

## Results of this synthetic run

- Fit: blend curves abstain (below MIN_PAIRS_PER_CURVE, honest);
  `fold_mean_self_disc_fine = 0.0` — the honest zero-signal outcome
  on 3-record groups (pos/neg overlaps indistinguishable → disc 0).
  The unit test `test_inner_oof_self_disc_populates_fold_vocab`
  proves the path yields disc > 0 when signal exists.
- Eval criteria: all EXPLORATORY (dev underpowered: 1 group, 3 negs) —
  never PASS, as designed.
- Kind ARI: `{"ari": null, "label": "UNDERPOWERED/EXPLORATORY"}` at
  1 dev group (real computation path, honest null).
- Invariants intact: `learned_atoms = False`, zero `cv2` in
  `learned_atoms/*.py`, zero masks in training/inference.

Full machine-readable detail: `atoms_audit_verification.json`
(alongside this file). Regression: `tests/test_audit_fixes_ii.py`
12 passed (failing-first); atoms suites 107 passed + stage0 8 passed.
