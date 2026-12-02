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

## REMAINING (CLOSE-5..9)
- **CLOSE-5 (B2 post-repair 40-object k=1 re-licensing)**: NOT YET RUN (~16 min)
- **CLOSE-6 (13 audit cells post-repair)**: NOT YET RUN (~8 min)
- **CLOSE-7 (Part D loss localisation + fusion)**: NOT YET RUN
- **CLOSE-8 (Part E `k=1` & `k=4` read, `n>=80`)**: NOT YET RUN
- **CLOSE-9 (Full suite default + shuffled, full legacy flag table)**: NOT YET RUN
- **Bundle**: re-frozen (`matching/placement_bundle.json`, `code_digest 0e06047347f380e2`).
