# MISSION M52 STATUS LEDGER

Branch: `arena/0e0da75f-percept6` (branched from `36ffd89`)

## STEP 0 — ORIENT AND CLOSE SMALL DEBT
- **Status**: BUILT / DONE (`81b094d`)
- **0a Verification**: `R.registry_drift() == {}`, `R.underived_classes() == {}`, 26/26 tests passed (`test_m51_combined.py`, `test_m49_schema.py`, `test_m48_pooling.py`, `test_m48_seed_slice.py`, `test_m48_side_pool.py`). Spot-checked 3 `BINS_ONLY`/`NOT_POPULATIONS` (`CORNER_CONTENT`, `TEXTURE_RICH_12_5`, `CONTRAST`) — all 3 confirmed.
- **0b Orphan / Dead-Flag Census (`Topology/m34_audit.py --run`)**: 7/7 orphan modules recorded (kept for harness/historical compat), 11/11 dead-in-shipped flags recorded (kept for harness/cache-key compat).
- **0c Bundle & Pins**: Verified bit-identical.

## STEP 1 — PER-AXIS DISCRIMINATION
- **Status**: BUILT / DONE (`Topology/m52_step1_axis_auc.py`, `Topology/m52_step1_axis_auc.json`)
- **Cap**: 16 objects (8 FIT + 8 HELD-OUT) x 2 views = 32 images (under 40-object k=1 cap), 200-permutation shuffle control, chance = 0.500.
- **Decision rule**: held-out AUC <= 0.55 excludes axis from matched signature (kept in record for diagnostics).
- **Results**:
  - `PLACE_POOL`: 7/8 kept (`by_con` 0.9665, `lum_con` 0.9375, `coh` 0.9330, `lum_abs` 0.9308, `energy` 0.9040, `scale` 0.8728, `rg_con` 0.8616; `theta` excluded).
  - `SURFACE_PATCH`: 5/7 kept (`hue` 0.9464, `sat` 0.9353, `tex` 0.8571, `shape`, `grad_mag`; `lum`, `grad_side` excluded).
  - `CURVE_COMPLEX`: 16/44 kept (top: `arc_curv9` 0.6964, `shape0` 0.6562, `arc_curv17` 0.6451).
  - `JUNCTION`: 6/19 kept (top: `degree` 0.6875, `ref_theta` 0.6719).
  - `DENSE_FIELD`: 7 axes encoded from `DenseNode.values` via `soft_bump_from_value` in `PLACE_SIG`.

## STEP 2 & STEP 3 — REAL 5-COMPONENT `PLACE_SIG` + SEED INTEGRATION
- **Status**: BUILT / DONE (all 5 contract proofs verified, bundle re-frozen to `71200d070c67506b`)
- **(i) Reachable call graph**:
  - `matching/placement_matcher.py:598` (`build_side`) -> `matching/placement_pool.py:361` (`side_pool`) -> `matching/placement_pool.py:216` (`place_sig_for_side`) -> `Side.pool` (33 axes) -> `matching/placement_matcher.py:890` (`rescore_rows`) -> `matching/placement_pool.py:375` (`seed_cells`, masked by `PLACE_SIG_MATCHED_MASK`) -> `score_shipped`.
  - Door-compatible bag: `matching/placement_pool.py:338` (`place_sig_bag`).
- **(ii) Integration test + mutation check (`tests/test_m52_place_sig.py`)**:
  - 2/2 passed.
  - Flag OFF: bit-identical to frozen pin `0.3318384190899538`.
  - Flag ON (`PLACEMENT_PLACE_SIG=True`, `PLACEMENT_POOL_SEED=True`): opens `848` seed cells, moves real pair score to `0.3299634228`.
  - Mutation check: replacing `place_sig_for_side` with constant flat populations gives `seed_cells_created == 0` and returns score to `0.3318384190899538`.
- **(iii) Printed demo on real pair (`apple1-035-045` x `apple1-022-000`)**:
  - `places=1606 non_flat: dense=1448 ctx=1606 surface=593 curve=624 | seed_cells=848 | score_off=0.3318384191 score_on=0.3299634228`.
- **(iv) Flags, cache key, bundle, registry**:
  - 6 flags declared in `parameters/_text.py` (`PLACEMENT_PLACE_SIG`, `_GATED`, `_MAXPOOL`, `_SURFACE`, `_CURVE`, `_RELATIONS`), all 6 in `eth80_frontend._FRONTEND_SWITCHES` with flip test proving `switch_suffix()` moves on every flag.
  - `PLACE_SIG` (33 axes) registered in `core/registries.py`; `registry_drift() == {}` and `underived_classes() == {}`.
  - Bundle re-frozen (`matching/placement_bundle.json`, `code_digest 71200d070c67506b`).

## REMAINING STEPS
- **STEP 4 (Loss localisation & fusion)**: NOT (next)
- **STEP 5 (W1 texture energy & W2 curvature-tuned population)**: NOT
- **STEP 6 (Ablation ladder)**: NOT
- **STEP 7 (The Read)**: NOT
- **STEP 8 (Ship)**: NOT
