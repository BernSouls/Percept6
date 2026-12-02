# MISSION M54 STATUS LEDGER

Branch: `arena/0e0da75f-percept6` (starting from `7264bf3`)

## TWO OPEN QUESTIONS FROM M53 — ANSWERED
- **Q1 (Blast radius of `interior_field_for` cache-key `TypeError`)**:
  - Audited all 4 callers of `interior_field_for`:
    1. `orchestration/pipeline.py:1778` — passed `observation` with `_raw_image` -> raised `TypeError` on EVERY image, caught by `except Exception:`, fell back to no `_interior_field_cache`.
    2. `perception/fragment_ownership.py:596` — passed `observation` with `_raw_image` -> raised `TypeError` on EVERY image, caught by `except Exception:`, **BorderOwnership / fragment_ownership lost its enclosure cue (`interior=None`) on every image**.
    3. `lenses/v4.py:594` — previously passed `observation=None` (no chroma, luminance-only).
    4. `matching/placement_pool.py:293` — previously passed `image` as `observation` (returned `None`).
- **Q2 (Why post-repair FULL was 0.328796 vs pre-fix 0.331838)**:
  - Fixing the `TypeError` in `interior_field_for` restored enclosure to `BorderOwnership` on the base graph, shifting the OFF baseline on `apple1-035-045 x apple1-022-000` from `0.331838` to `0.327736` (ordering still `True`, margin `+0.031809`).
  - Relative to the repaired OFF baseline (`0.327736`), `PLACE_SIG` ON (`0.328796`) actually moved the true pair **UP by `+0.001059`**.

## CLOSE-1..4 — SHIPPED ON (per F4 & F5)
- **CLOSE-1 (A5)**: Flipped ON by default in `parameters/_text.py`:
  - `LENS_ANCHOR_RESOLUTION = True`
  - `LENS_AREA_FROM_SHAPE = True`
  - `BOUNDARY_CIRCULARITY_RADIAL = True`
- **CLOSE-2 (A6)**: Verified 3 claims:
  - `lenses/v2.py:1646`: CONFIRMED (`TextureBoundaryLens` reads flank `o0, o1` opponent channels; Gabor flank replacement queued).
  - `orchestration/binder.py:3771`: Verified (`fa[2]` reads `SURFACE_PATCH` hue slot).
  - `lenses/keypoints.py:227`: REFUTED as bug (comment documents `var_x/var_y` pin at cap; intentionally kept in dict and omitted from `signature_of`).
- **CLOSE-3 (C2, C3)**: Flipped ON by default in `parameters/_text.py`:
  - `OBSERVATION_RETINEX_ON_SPARSE = True` (opponent `COLOR` nodes `0/57 -> 58/58`)
  - `INTERIOR_TEXTURE_BARRIER = True` (orthogonal grating seam edge `0.2608 -> 0.9180`)
- **CLOSE-4 (C1, D8)**: Built & shipped ON by default in `parameters/_text.py`:
  - `CHROMATIC_ORIENTED_BANK = True` (`perception/observation_2d.py`, `perception/local_difference.py`, keyed in `eth80_frontend._FRONTEND_SWITCHES`).
  - Isoluminant red-on-green disc probe: `DENSE_FIELD` nodes `OFF=409 -> ON=1774` (4.3x increase).

## REFRESHED 5 PINS (ALL M54 SHIPPED DEFAULTS ON; PLACE_SIG OFF vs ON, 2-AXIS LICENSED MASK)
- `apple1-035-045 x apple1-022-000` (same-object): `OFF=0.315334 -> ON=0.316823` (**`+0.001489` UP**), seed `[935, 1170]`
- `apple1-035-045 x apple2-035-045` (same-class):  `OFF=0.302739 -> ON=0.301090` (**`-0.001649` DOWN**), seed `[865, 1118]`
- `cup1-035-045   x cup2-035-045`   (same-class):  `OFF=0.412122 -> ON=0.417457` (**`+0.005335` UP**), seed `[1365, 1206]`
- `apple1-035-045 x cup1-035-045`   (cross-class): `OFF=0.294679 -> ON=0.293189` (**`-0.001490` DOWN**), seed `[928, 1332]`
- `apple1-035-045 x car1-035-045`   (cross-class): `OFF=0.295257 -> ON=0.291247` (**`-0.004010` DOWN**), seed `[906, 751]`
- **Ordering `so > sc > cc`**: `True` OFF and `True` ON.
- **Apple margin (`so - best cc`)**: `+0.020077 -> +0.023634` (**`+0.003556` UP**).
- **Same-object vs same-class gap (`so - sc`)**: `+0.012595 -> +0.015733` (**`+0.003138` UP**).

## F7 OFF-FLAG CLASSIFICATION (M52–M54 FLAGS)
| Flag | Default | Classification | Evidence |
|---|---|---|---|
| `LENS_ANCHOR_RESOLUTION` | **ON** | Shipped (F4) | Verified bug fix |
| `LENS_AREA_FROM_SHAPE` | **ON** | Shipped (F4) | Verified bug fix |
| `BOUNDARY_CIRCULARITY_RADIAL` | **ON** | Shipped (F4) | Verified bug fix |
| `OBSERVATION_RETINEX_ON_SPARSE` | **ON** | Shipped (F5) | Opponent `COLOR` `0/57 -> 58/58` |
| `INTERIOR_TEXTURE_BARRIER` | **ON** | Shipped (F5) | Orthogonal grating seam `0.2608 -> 0.9180` |
| `CHROMATIC_ORIENTED_BANK` | **ON** | Shipped (F5) | Isoluminant dense nodes `409 -> 1774` |
| `PLACEMENT_PLACE_SIG_MEMBERSHIP` | OFF | **F6(a) Alternative Arm** | Alternative to nearest-neighbour attribution; covers < 2% of places (`cc=28, rel=29` vs `624, 72`) |
| `PLACEMENT_POOL_COMBINED` | OFF | **F6(c) Legacy Path** | M51 scale-merge experiment superseded by `PLACEMENT_PLACE_SIG` |
| `PLACEMENT_PLACE_SIG` / `PLACEMENT_POOL_SEED` | OFF | **Pending CLOSE-8 Read** | Default decided by CLOSE-8 `k=1` read (`n >= 80`) per ship rule |

## CLOSE-5 — POST-REPAIR 40-OBJECT k=1 RE-LICENSING (M54 REPAIRED BASELINE)
- **Driver & output**: `Topology/m54_close5_relicense.py`, `Topology/m54_close5_results.json`
- **Protocol**: 40 objects (inst 1..5 x 8 classes), k=1 stored `000-000` vs query `090-022`, held-out 16 queries vs 40-object gallery, 200 shuffles, 2000-resample query-clustered bootstrap. Rule: `sc_AUC > 0.55 AND CI_lo > 0.50`.
- **Licensed count**: BEFORE (pre-repair) `2/33` -> AFTER (M54 repaired baseline) **`0/33`**.
- **7 `DENSE_FIELD` axes (called out explicitly)**:
  - `energy`: `0.4785 -> 0.5801` (**`+0.1016`**), CI `[0.44, 0.78]`, shuf `0.5053`
  - `rg`:     `0.6123 -> 0.6377` (**`+0.0254`**), CI `[0.44, 0.77]`, shuf `0.4947`
  - `by`:     `0.5371 -> 0.5713` (**`+0.0342`**), CI `[0.47, 0.75]`, shuf `0.5063`
  - `coh`:    `0.4785 -> 0.5156` (**`+0.0371`**), CI `[0.38, 0.72]`, shuf `0.5062`
  - `lum`:    `0.5195 -> 0.5146` (`-0.0049`), CI `[0.30, 0.67]`, shuf `0.5077`
  - `theta`:  `0.5298 -> 0.4844` (`-0.0454`), CI `[0.34, 0.56]`, shuf `0.5039`
  - `sigma`:  `0.4932 -> 0.4512` (`-0.0420`), CI `[0.30, 0.67]`, shuf `0.5128`
- **Limiters named**:
  1. `SURFACE_PATCH.hue` dropped `0.7432 -> 0.4995` (`-0.2437`) because `LENS_ANCHOR_RESOLUTION=True` routed `SurfaceLens` to the local `color_detection` branch instead of `_enclosure_pooled_material` (losing figure-ground hue).
  2. `DENSE_FIELD` (`rg=0.6377`, `energy=0.5801`, `by=0.5713`), `SURFACE_PATCH.tex` (`0.6191`, `+0.0410`), and `PLACE_POOL.by_con` (`0.5977`, CI `[0.50, 0.86]`) all improved, but 16 held-out queries gives a ~±0.16 bootstrap CI half-width so `CI_lo` sits at `0.44–0.50`.

## CLOSE-6 — REFRESHED 13 AUDIT CELLS (M54 REPAIRED BASELINE, 2-AXIS MASK)
- **Baseline**: `M54_repaired_defaults` (`apple/10` query `090-022` vs 13 stored `000-000` candidates).
- **Truth (`apple/10 x apple/10`)**: `OFF=0.313185 -> ON=0.320061` (**`+0.006876` UP**), seed `[981, 1020]`, map `1647->1686` (chg `570`).
- **False mean (12 distractors)**: `OFF=0.268437 -> ON=0.266731` (**`-0.001706` DOWN**).
- **Audit truth margin over false mean**: `OFF=+0.044748 -> ON=+0.053330` (**`+0.008582` UP** — replaces pre-repair `+0.000061`).

## CLOSE-10 — DENSE GRAPH FLAGS CLASSIFIED UNDER F7
- `PLACEMENT_DENSE_FIELD` (OFF): **F6(b) FAILED RULE + F6(a) ALTERNATIVE ARM** — dense wiring credit on 16 queries / 208 cells (`read_k1_cells.jsonl`) was a selection artefact (`+0.214` true vs `+0.204` false excess over shuffle), and adding dense mass/credit to the score denominator diluted/inverted ordering. Dense content is carried via `PLACE_SIG` without adding denominator mass.
- `PLACEMENT_DENSE_JOIN` (OFF): **F6(b) FAILED RULE** — same 208-cell dense-wiring selection artefact.

## FIX-1, FIX-2, FIX-3, FIX-4 — POWER-ANALYSED LICENSING, SURFACE FIX, RECONCILED 3-AXIS MASK
- **FIX-2 (`lenses/v4.py::_surface_population`)**: BUILT / SHIPPED ON
  - Enclosure-pooled figure-side material (`pooled`) now governs `SURFACE_PATCH` material slots whenever available; un-gated `color_detection` is fallback only.
  - **Surface path census (20 ETH-80 views, 514 emissions)**: `enclosure_pooled=514/514 (100.0%)`, `color_detection=0`, `flank_lum_as_hue=0`, `else_unmeasured=0`.
  - **Hue recovery**: `SURFACE_PATCH.hue` recovered from `0.4995` -> **`0.6231` (95% CI `[0.54, 0.76]`, shuf `0.5011`)**, LICENSED at both `n=16` and `n=40`.
  - **OFF baseline jump from FIX-2**: `apple1 x apple1` `0.315334 -> 0.324149` (`+0.008815`), apple margin `+0.020077 -> +0.030452` (`+0.010375`), `so - sc` gap `+0.012595 -> +0.025853` (`+0.013258`).
- **FIX-1 (Pre-registered power analysis + `n=40` licensing, `Topology/m54_fix1_power_licensing.py`, `Topology/m54_fix1_results.json`)**: BUILT / DONE
  - Pre-registered prediction: `n=16` half-width `~0.16` -> `n=40` projected `0.101`. Observed: `n=16` mean hw `0.142` -> `n=40` mean hw **`0.095`**.
  - **Licensed count (`sc_AUC > 0.55 AND CI_lo > 0.50`)**: `n=16` (pre-FIX-2) `0/33` -> `n=16` (post-FIX-2) `1/33` -> **`n=40` (post-FIX-2) `3/33`**:
    - `idx 2` (`DENSE_FIELD.energy`): `sc_40=0.5975`, 95% CI `[0.51, 0.72]`, shuf `0.5012` -> **LICENSED**
    - `idx 4` (`DENSE_FIELD.rg`):     `sc_40=0.6533`, 95% CI `[0.56, 0.76]`, shuf `0.5008` -> **LICENSED**
    - `idx 17` (`SURFACE_PATCH.hue`): `sc_40=0.6231`, 95% CI `[0.54, 0.76]`, shuf `0.5011` -> **LICENSED**
- **FIX-3 (Reconciled 3-axis `PLACE_SIG_MATCHED_MASK`, bundle `d4ac4e21f9a865e5`)**: BUILT / DONE
  - Applied `(idx 2 df_energy, idx 4 df_rg, idx 17 surf_hue)` to `matching/placement_pool.py::PLACE_SIG_MATCHED_MASK`.
  - **5 pins (`M54_repaired + FIX-2` baseline, OFF -> ON with 3-axis mask)**:
    - `apple1 x apple1` (so): `0.324149 -> 0.326433` (`+0.002284` UP), seed `[1219, 1145]`
    - `apple1 x apple2` (sc): `0.298296 -> 0.305038` (`+0.006743`), seed `[1252, 1255]`
    - `cup1   x cup2`   (sc): `0.412137 -> 0.415269` (`+0.003132`), seed `[1308, 1324]`
    - `apple1 x cup1`   (cc): `0.293696 -> 0.293047` (`-0.000650` DOWN), seed `[638, 799]`
    - `apple1 x car1`   (cc): `0.292287 -> 0.291447` (`-0.000840` DOWN), seed `[655, 1213]`
    - Ordering: `True` OFF and `True` ON. Apple margin: `+0.030452 -> +0.033386` (`+0.002934` UP).
- **FIX-4 (Separated dense decision & proper pending classification)**:
  - **Score credit (`PLACEMENT_DOOR_DENSE_WIRING`)**: F6(b) FAILED RULE (denominator mass/credit violates binding rule).
  - **Graph presence (`PLACEMENT_DENSE_FIELD` / `PLACEMENT_DENSE_JOIN` with no denominator mass)**: PENDING POST-REPAIR MEASUREMENT (unmeasured on `M54_repaired + FIX-2` baseline).
  - **`PLACEMENT_PLACE_SIG` / `PLACEMENT_POOL_SEED`**: PENDING CLOSE-8 READ (`k=1` read, `n >= 80`, decides default).

## ITEM-0..3 — FINAL MASK, FINAL SEED (EVIDENCE GATE), DENSE GRAPH PRESENCE SHIPPED ON
- **ITEM-0 (Bookkeeping & both separation metrics)**:
  - Bundle reconciled: `matching/placement_bundle.json` `code_digest d63281d8c31454f9`.
  - Both separation metrics (`margin = so - best cc` AND `so - sc gap`) reported together on every table.
- **ITEM-1 (Final 3-axis mask, `Topology/m54_fix1_results.json`)**:
  - Full 33-row `n=40` table published in `Topology/m54_fix1_results.json`.
  - Borderline axes (`sc_40 > 0.55`, `CI_lo <= 0.50`): `DENSE_FIELD.lum` (0.5650 `[0.45,0.66]`), `PLACE_POOL.rg_con` (0.5641 `[0.46,0.70]`), `PLACE_POOL.by_con` (0.5600 `[0.50,0.72]`), `JUNCTION.ref_theta` (0.5869 `[0.49,0.67]`). (`SURFACE_PATCH.tex` was 0.5214 at `n=40`.)
  - **FINAL `PLACE_SIG_MATCHED_MASK` (3/33)**: `idx 2` (`DENSE_FIELD.energy`, 0.5975 `[0.51,0.72]`), `idx 4` (`DENSE_FIELD.rg`, 0.6533 `[0.56,0.76]`), `idx 17` (`SURFACE_PATCH.hue`, 0.6231 `[0.54,0.76]`).
- **ITEM-2 (Seed quota diagnosis & null-referenced 3-sigma evidence gate)**:
  - **Pre-fix rank-quota diagnosis (`M54_repaired_plus_FIX2`, 3-axis mask)**:
    - `TRUE (apple1 x apple1)`: `n_open=2364`, **`kept=16`**, `val min=0.00000 med=0.00355 max=0.05000 sum=19.5835`
    - `IMPOSTOR (apple1 x apple2)`: `n_open=2507`, **`kept=41`** (2.5x more kept on impostor!), `val min=0.00000 med=0.00223 max=0.04998 sum=18.6127`
  - **Fix (`matching/placement_pool.py::seed_cells`, `PLACEMENT_POOL_SEED_Z = 3.0`)**: replaced rank percentile quota with null-referenced evidence gate (`sim >= max(floor, null_med + 3.0 * max(1.4826 * MAD, 0.05))`).
  - **5 pins (`M54_repaired_plus_FIX2`, FINAL 3-axis mask + FINAL 3-sigma gate)**:
    - All 5 pins: `seed=[0, 0]`, `d=+0.000000`, `ordering=True`, `margin=+0.030452` (`d=+0.000000`), `so-sc gap=+0.025853` (`d=+0.000000`). Both metrics >= OFF -> **FIX SHIPS**. Zero openings on pairs with no 3-sigma excess is correct behaviour.
- **ITEM-3c (Dense graph presence without denominator mass)**: **SHIPPED ON**
  - `PLACEMENT_DENSE_FIELD = True` and `PLACEMENT_DENSE_JOIN = True` declared and shipped ON in `parameters/_text.py` (with `PLACEMENT_DOOR_DENSE_WIRING = False` kept F6(b) FAILED RULE).
  - `apple1-035-045` graph: `OFF nodes=1619 edges=3397` -> **`ON nodes=2981 (+1362) edges=13417 (+10020)`**.
  - 5 pins: bit-identical (`d=+0.000000`), `ordering=True`, `margin=+0.030452`, `so-sc gap=+0.025853`. Neutral on score -> ships ON per spec.

## CORRECTION-1, CORRECTION-2, CLOSE-A (M54 CONTINUATION 4)
- **CORRECTION-1 (Headroom diagnosis & verdict on `PLACE_SIG` seed admission)**:
  - Measured on 3-axis mask (`[2, 4, 17]`) under `M54_repaired_plus_FIX2`:
    - `TRUE (apple1 x apple1)`:     `null_med=0.8380`, `raw_MAD=0.1156`, `1.4826*MAD=0.1713` (`eff_sig=0.1713`, NOT bound by 0.05 floor), `thresh=1.3520`, **`mat.max=1.0000`**, `p99.9=0.9999`
    - `IMPOSTOR (apple1 x apple2)`: `null_med=0.7763`, `raw_MAD=0.1736`, `1.4826*MAD=0.2573` (`eff_sig=0.2573`), `thresh=1.5482`, **`mat.max=1.0000`**, `p99.9=0.9996`
    - `CROSS (apple1 x cup1)`:      `null_med=0.6974`, `raw_MAD=0.1959`, `1.4826*MAD=0.2904` (`eff_sig=0.2904`), `thresh=1.5687`, **`mat.max=1.0000`**, `p99.9=0.9991`
  - **Verdict (fixed decision rule)**: `TRUE mat.max (1.0000)` does NOT exceed `IMPOSTOR mat.max (1.0000)`. `PLACE_SIG`'s seed admission channel (`PLACEMENT_PLACE_SIG` / `PLACEMENT_POOL_SEED`) is **REFUTED** and classified **F6(b) FAILED RULE** (`TRUE mat.max=1.0000 vs IMPOSTOR mat.max=1.0000`; pooled overlap cannot discriminate at the single-cell admission level). Stays OFF.
- **CORRECTION-2 (Honest state of dense graph presence)**:
  - `PLACEMENT_DENSE_FIELD = True` and `PLACEMENT_DENSE_JOIN = True` are **PRESENT + UNWIRED** (not a functional matching capability): +1362 dense nodes and +10020 `DENSE_IN_PLACE`/`DENSE_PROXIMITY` edges are built into the graph, but `matching/joint_mcs.py` has no reader when `PLACEMENT_DOOR_DENSE_WIRING=False`. A future consumer would use `DENSE_IN_PLACE` edges to gate/score dense content inside the place's local frame without adding denominator mass.
- **CLOSE-A (4 borderline axes powered at `n=80` queries, `Topology/m54_close_a_n80_borderline.py`, `Topology/m54_close_a_results.json`)**:
  - All 4 borderline axes **LICENSED** at `n=80` (observed half-widths `0.067–0.080` matching pre-registered `0.072`):
    - `idx 3` (`DENSE_FIELD.lum`):    `sc_80=0.5737`, 95% CI `[0.52,0.66]`, `hw=0.072`, shuf `0.4986` -> **YES**
    - `idx 8` (`PLACE_POOL.rg_con`):  `sc_80=0.6285`, 95% CI `[0.57,0.73]`, `hw=0.080`, shuf `0.4981` -> **YES**
    - `idx 9` (`PLACE_POOL.by_con`):  `sc_80=0.6183`, 95% CI `[0.62,0.77]`, `hw=0.075`, shuf `0.5025` -> **YES**
    - `idx 30` (`JUNCTION.ref_theta`): `sc_80=0.5796`, 95% CI `[0.52,0.65]`, `hw=0.067`, shuf `0.4983` -> **YES**
  - **FINAL `PLACE_SIG_MATCHED_MASK` = 7/33 axes** across 4/5 components: `[2, 3, 4, 8, 9, 17, 30]` (`df_energy`, `df_lum`, `df_rg`, `ctx_rg_con`, `ctx_by_con`, `surf_hue`, `rel_ref_theta`).
  - Bundle re-frozen: `matching/placement_bundle.json`, `code_digest 313c773253f447a3`.

## CLOSE-B, CLOSE-C, CLOSE-D, CLOSE-E (M54 CONTINUATION 5)
- **CLOSE-B (13 audit cells under final config, `Topology/m54_close_b_audit13.py`, `Topology/m54_close_b_results.json`, SHA `7d2429a`)**:
  - Baseline: `M54_repaired_plus_FIX2`, 7-axis mask `[2, 3, 4, 8, 9, 17, 30]`, `apple/10` query `090-022` vs 13 stored `000-000`.
  - Truth (`apple/10 x apple/10`): `OFF=0.321630 -> ON=0.321630` (`d=+0.000000`).
  - False mean (12 distractors): `OFF=0.268631 -> ON=0.268631` (`d=+0.000000`).
  - Truth margin over false mean: `OFF=+0.052999 -> ON=+0.052999` (`d=+0.000000`).
  - Seed cells per direction: `[0, 0]` on all 13 cells (`total=0`, `max|delta|=0.000000`).
  - **Verdict**: **INERTNESS** (`PLACE_SIG` is refuted F6(b) OFF; zero delta = inertness, NOT a neutral pass).
- **CLOSE-C Part 1 (Shipped bag door `S=8` + Loss Localisation, `Topology/m54_close_c_localise.py`, `Topology/m54_k1_door_shortlists.json`, `Topology/m54_close_c_localise_results.json`, SHA `40f981b`)**:
  - **Shipped bag door alone (R3, `k=1`, `n=80`, `M54_repaired_plus_FIX2`)**: `top-1=35/80 (0.4375)`, `top-5=66/80 (0.8250)`, `recall@8=71/80 (0.8875)`, `MRR=0.6116`.
  - **Loss Localisation (7 queries, shipped bag door `S=8`)**:
    - `pear/2`: `door_rank=2 (in_S8=True)`, `m_rank=5` (`0.2908` vs `pear/10 0.3270`), `align=1340/1486 (0.90)` -> **`MATCHER_RANK`**
    - `pear/3`: `door_rank=1 (in_S8=True)`, `m_rank=3` (`0.3112` vs `pear/5 0.3267`), `align=1327/1355 (0.98)` -> **`MATCHER_RANK`**
    - `dog/5`: `door_rank=1 (in_S8=True)`, `m_rank=5` (`0.2757` vs `cow/10 0.3013`), `align=1311/1493 (0.88)` -> **`MATCHER_RANK`**
    - `tomato/1`: `door_rank=1 (in_S8=True)`, `m_rank=8` (`0.2709` vs `tomato/6 0.3183`), `align=1273/1274 (1.00)` -> **`MATCHER_RANK`**
    - `tomato/2`: `door_rank=3 (in_S8=True)`, `m_rank=3` (`0.2925` vs `tomato/6 0.3121`), `align=1220/1253 (0.97)` -> **`MATCHER_RANK`**
    - `car/10`: `door_rank=18 (in_S8=False)`, `m_rank=None` (`0.3031` vs `dog/4 0.3240`), `align=1413/1475 (0.96)` -> **`DOOR_MISS`**
    - `car/2` (control): `door_rank=2 (in_S8=True)`, `m_rank=3` (`0.2944` vs `car/5 0.3493`), `align=1425/1463 (0.97)` -> **`MATCHER_RANK`**
  - **Root cause**: 6/7 queries survive the `S=8` bag door (3/7 ranked #1 by the door), yet the matcher aligns 88%–100% of all places and still ranks impostors higher (`MATCHER_RANK` saturation). 1/7 (`car/10`) is `DOOR_MISS`.
- **CLOSE-C Part 2 & CLOSE-D (THE READ: R1 PRE-REPAIR vs REPAIRED, R3 Door, R4 Fusion, `k=1`, `n=80`)**: IN PROGRESS (`Topology/m54_close_d_read.py`, resumable in `Topology/m54_read_k1_scores.jsonl`).
- **CLOSE-E (Full F7 OFF-flag table, default + shuffled test suite, bundle + registry_drift)**: NEXT AFTER CLOSE-D.

## M55 / M56 PART 2 — CORRECTED AUTOPSY VERDICT
- **Autopsy tooling fix (`Topology/m55_matcher_autopsy.py`)**: `_fg_ratio` fixed to use `side.anchor_of_node` and `maps/*-map.png`, failing loudly (`FileNotFoundError` / `ValueError`) if a map or position is missing (previous "0 background nodes" was an unmeasured early return).
- **Corrected M55 verdict**: *"Pooled Dice with raw edge mass is biased toward sparse stored graphs; weight tuning cannot fix it; chance-correction, per-side mass and per-place scoring are the repair."* (No untested arm is called refuted.)
