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

## CORRECTIONS (C1–C4)
- **C1 (5 pins, 13 audit cells, 5-component ablation)**: BUILT / DONE (`Topology/m52_c1_pins_and_ablation.py`)
  - **Five pins (OFF -> ON)**:
    - `apple1-035-045 x apple1-022-000` (same-object): `0.331838 -> 0.329963` (`-0.001875`), seed `[662, 848]`, map `1536->1549` (chg `252`)
    - `apple1-035-045 x apple2-035-045` (same-class):  `0.307705 -> 0.304455` (`-0.003250`), seed `[634, 735]`, map `1531->1556` (chg `388`)
    - `cup1-035-045   x cup2-035-045`   (same-class):  `0.412821 -> 0.411969` (`-0.000852`), seed `[676, 719]`, map `1675->1689` (chg `249`)
    - `apple1-035-045 x cup1-035-045`   (cross-class): `0.290706 -> 0.290447` (`-0.000259`), seed `[699, 453]`, map `1443->1460` (chg `662`)
    - `apple1-035-045 x car1-035-045`   (cross-class): `0.296343 -> 0.291382` (`-0.004961`), seed `[305, 358]`, map `1480->1487` (chg `292`)
    - Ordering `so > sc > cc`: `True` OFF and `True` ON. Apple margin: `+0.035496 -> +0.038582` (`+0.003086`).
  - **5-component ablation on 5 pins**:
    - `FULL_PLACE_SIG`: so `0.329963` (`-0.001875`), margin `+0.038582` (`+0.003086`)
    - `-GATED`:         so `0.329963` (`-0.001875`), margin `+0.038582` (`+0.003086`)
    - `-MAXPOOL`:       so `0.330091` (`-0.001748`), margin `+0.034503` (`-0.000993`) — MAXPOOL helps
    - **`-SURFACE`**:   so `0.331892` (`+0.000054`), margin `+0.040721` (`+0.005225`) — **SURFACE caused the true-pair drop**
    - `-CURVE`:         so `0.329741` (`-0.002098`), margin `+0.037532` (`+0.002036`) — CURVE helps
    - `-RELATIONS`:     so `0.329004` (`-0.002834`), margin `+0.037394` (`+0.001898`) — RELATIONS helps
    - `CONTEXT_ONLY`:   so `0.330573` (`-0.001265`), margin `+0.033168` (`-0.002328`) — hurts margin
  - **13 audit cells (`apple/10` 090-022 vs 13 stored 000-000)**:
    - Truth (`apple/10 x apple/10`): `0.328515 -> 0.328445` (`-0.000069`), seed `[552, 576]`, map `1627->1648` (chg `575`).
    - False mean (12 distractors): `0.273783 -> 0.273652` (`-0.000131`).
    - Audit truth margin over false mean: `+0.054732 -> +0.054793` (`+0.000061`).
- **C2 & C4 (40-object k=1 same-class AUC re-licensing + reconciled 33-axis table)**: BUILT / DONE (`Topology/m52_c2_c4_axis_licensing.py`, `Topology/m52_c2_c4_results.json`)
  - Protocol: 40 objects (instances 1..5 x 8 classes), k=1 stored `000-000` vs query `090-022` (90 deg), held-out queries (inst 4..5, 16 queries) vs 40-object gallery, 200-perm shuffle + 2000-resample query-bootstrap 95% CI.
  - All 7 `DENSE_FIELD` axes tested (closing C4(1)): `rg` sc_AUC `0.6123` (CI `[0.36, 0.75]`, includes 0.50 -> demoted); all others `0.4785–0.5371` -> demoted.
  - Curve projection rule (C4(2)): 7 of 44 `CURVE_COMPLEX` axes = 4 global structural (`n_contours`, `n_junctions`, `extent`, `closure`) + top 3 Step-1 shape/curvature (`shape0`, `arc_curv9`, `arc_curv17`).
  - Reconciliation: **33 stored axes | 2 licensed (`sc_AUC > 0.55` & `CI_lo > 0.50`) | 2 in `PLACE_SIG_MATCHED_MASK`**:
    - `idx 9` (`PLACE_POOL.by_con`): `any_AUC=0.6097`, `sc_AUC=0.6025`, CI `[0.52, 0.88]`, `sc_shuf=0.5048` -> LICENSED
    - `idx 17` (`SURFACE_PATCH.hue`): `any_AUC=0.8622`, `sc_AUC=0.7432`, CI `[0.75, 0.91]`, `sc_shuf=0.5013` -> LICENSED
    - 31 axes demoted (kept in `Side.pool` for diagnostics, excluded from `PLACE_SIG_MATCHED_MASK`).
  - Pin movement of demoted 2-axis mask: `so=0.331029` (up from `0.329963`), `ordering=True`, `margin=+0.036826` (`+0.001331` over OFF).
- **C3 (Substitution declared + membership rung built)**: BUILT / DONE (`PLACEMENT_PLACE_SIG_MEMBERSHIP` in `parameters/_text.py`, `eth80_frontend.py`, `matching/placement_pool.py`, `tests/test_m52_place_sig.py`)
  - Nearest-neighbour attribution for `(d)` and `(e)` declared in `place_sig_for_side` docstring and here.
  - Membership rung (`_extract_graph_membership`, direct graph-edge membership, abstains when not a member): coverage on `apple1-035-045` (1606 places) is `cc=28, rel=29` vs nearest `cc=624, rel=72`.
  - Verdict: because `(d)` and `(e)` are demoted from `PLACE_SIG_MATCHED_MASK` under C2/C4 and membership covers < 2% of places, membership does NOT replace nearest (`PLACEMENT_PLACE_SIG_MEMBERSHIP=False`).
- **Bundle re-frozen**: `matching/placement_bundle.json` (`code_digest cf155b877c4cd7cb`), `tests/test_m52_place_sig.py` 2/2 passed.

## REMAINING STEPS
- **STEP 4 (Loss localisation & fusion)**: NOT (next)
- **STEP 5 (W1 texture energy & W2 curvature-tuned population)**: NOT
- **STEP 6 (Ablation ladder)**: NOT
- **STEP 7 (The Read)**: NOT
- **STEP 8 (Ship)**: NOT
