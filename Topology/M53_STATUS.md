# MISSION M53 STATUS LEDGER

Branch: `arena/0e0da75f-percept6` (starting from `567d509`)

## PART A — REPAIR THE INSTRUMENTS
- **A1 (Flag-default reconciliation, R1)**: DONE
  - `PLACEMENT_ILLUMINANT_LINEAR`: Declared `True`, after `FE.apply_recipe()` `True`, after `FE.matcher_flags()` `True` (refutes audit's False claim; matches pin `0.3318384190899538`).
  - `PLACEMENT_GRADED_POPULATIONS`: Declared `True`, runtime `True` (refutes audit's False claim).
  - `LENS_ANCHOR_RESOLUTION`, `LENS_AREA_FROM_SHAPE`, `BOUNDARY_CIRCULARITY_RADIAL`: Declared `False`, runtime `False`.
- **A2 (D1 gating fix — BOTH halves: luminance + chroma + dict extraction + tuple cache-key bug)**: BUILT / DONE
  - `perception/interior_field.py`: added `chroma=None` parameter to `interior_field_for`, preserved opponent chroma `(rg, by)` when an RGB ndarray is passed directly, and fixed pre-existing `TypeError` on `key = key + (":c" + ...,)` (tuple + str bug that silently aborted chroma caching!).
  - `matching/placement_pool.py`: `place_sig_for_side` calls `interior_field_for(None, luminance=image)` and extracts `res["interior"]`.
  - **Isoluminant probe (`tests/test_m53_part_a.py`)**: `edge.max() with_chroma=1.000000 without_chroma=0.000000`.
  - **`-GATED` ablation on real pair (`apple1-035-045 x apple1-022-000`)**: `FULL=0.3287957557 -GATED=0.3271472435 delta=+0.0016485122` (gating now runs and helps the true pair!).
- **A3 (D2 chroma passed in `SurfaceLens`)**: BUILT / DONE (`lenses/v4.py:590` passes `chroma=np.stack([_rg_p, _by_p], axis=-1)`).
- **A4 (D3 flat abstention in `_surface_population`)**: BUILT / DONE (`lenses/v4.py:256-288` uses `_absent_vec` for pooled-None `lum`/`sat` and final `else:` branch). Unit-tested in `tests/test_m53_part_a.py`.
- **A5 (D5/D6 flags `LENS_ANCHOR_RESOLUTION`, `LENS_AREA_FROM_SHAPE`, `BOUNDARY_CIRCULARITY_RADIAL`)**: NOT YET MEASURED
- **A6 (R3 three claims)**: NOT YET VERIFIED

## PART B — PATH CENSUS & RE-LICENSING
- **B1 (Surface path census, 20 ETH-80 views)**: DONE
  - `total=514`: `enclosure_pooled=514 (100.0%)`, `color_detection=0`, `flank_lum_as_hue=0`, `else_unmeasured=0`.
  - **Verdict on D4**: `SURFACE_PATCH.hue` (`sc_AUC=0.7432`) is 100% real chromatic hue from `_enclosure_pooled_material`, NOT luminance contrast. No renaming needed.
- **B2 (Re-license all 33 PLACE_SIG axes post-repair)**: NOT YET RUN (next)
- **B3 (Post-repair + post-demotion 5 pins, 13 audit cells, 5-component ablation)**: NOT YET RUN

## PART C — MISSING CHROMATIC & TEXTURE CHANNELS
- **C1 (Chromatic oriented quadrature bank, D8)**: NOT YET BUILT
- **C2 (Retinex opponent planes on `rich=False`, D7)**: BUILT / DONE (`OBSERVATION_RETINEX_ON_SPARSE=False` in `parameters/_text.py`, `eth80_frontend._FRONTEND_SWITCHES`, `perception/observation_2d.py`, flip-tested in `tests/test_m53_part_a.py`).
  - **Probe on `apple1-035-045`**: opponent `COLOR` nodes (vs `COLOR_LEGACY`) `OFF=0/57` -> `ON=58/58`.
- **C3 (Orientation-divergence texture barrier in `interior_field`, D9)**: BUILT / DONE (`INTERIOR_TEXTURE_BARRIER=False` in `parameters/_text.py`, `eth80_frontend._FRONTEND_SWITCHES`, `perception/interior_field.py::_texture_orientation_barrier`, flip-tested in `tests/test_m53_part_a.py`).
  - **Probe (adjacent orthogonal gratings, equal mean luminance/colour)**: seam mean edge `OFF=0.2608` -> `ON=0.9180`.

## PART D–F
- **PART D (Loss localisation + fusion)**: NOT YET RUN
- **PART E (The Read, k=1 & k=4, n>=80)**: NOT YET RUN
- **PART F (Final ship)**: NOT YET RUN
- **Bundle**: re-frozen (`matching/placement_bundle.json`, `code_digest 0e06047347f380e2`).
