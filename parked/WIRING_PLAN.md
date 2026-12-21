# Pack 1 future wiring plan (NOT applied; `repo/` remains untouched)

All parked modules stay pure NumPy + stdlib, deterministic, stateless.
`MATCH_M70_ENABLED` stays default False. `binder.py` gets ZERO changes.

## 1. `matching/m70/correspondence.py` — expose raw affine keys
- `match_pair` builds `best = {"pairs": ..., "A": A, "t": t, ...}` at ~line 419
  and returns the dict at ~lines 443–463.
- Add these read-only keys to the returned dict (no math or score changes):
  - `"a_matrix": best["A"]` (raw 2×2 affine, `x_b = A @ (x_a - ca) + t`)
  - `"a_center": ca` (the median of map A anchors used by `_warp`)
  - `"translation": best["t"]`
- `wiring_adapter.match_with_residual` already reads `a_matrix`/`A`,
  `translation`/`t`, `a_center` and falls back to `SharedAlignment` with
  `reconstructed_without_shear=True` until these keys exist.
- Do NOT change `SharedAlignment` fields, `_decompose`, or `modulation_scale`.

## 2. `matching/m70/placemap.py` — ROI hook (no edit needed)
- `build_place_map(..., region=(cx, cy, extent))` already exists (~lines 367–370).
- Pass `wiring_adapter.circle_region(circle)` (validated `AttentionCircle.region`).
- `retrieval.coarse_gate(..., region=...)` (~line 336) and
  `correspondence.match_pair(..., region=...)` (~line 131) already accept it.

## 3. `matching/m70/retrieval.py` — no edit needed
- `pre_gate` (~line 182) and `coarse_gate` (~line 336) stay as-is.
- `stage1_recall_report` default `cosine_z` replicates `pre_gate` exactly
  (z-scored cosine, clip ±4, 12-dp round, index tie-break).

## 4. `matching/m70/variable_similarity.py` — no edit needed
- `reliability_from_auc` (~line 479) feeds `query_weighting.query_weights`.
- `modulation_scale` keeps intentional `1 + gain * (2*c - 1)` sign.
- `bounded_knobs.decide_knob` matches that sign and uses `params.min_scale/max_scale`
  by default. Caller MUST pass a pre-modulation secondary score in `[0, 1]`.
- If correspondence already ran `vsim_mode="structure_modulated"`, pass
  `already_modulated=True` (adapter: `already_structure_modulated=True`) so the
  step refuses with `already_structure_modulated` (no double stacking).
- Salience/IOR NEVER multiply into similarities, evidence, or LLRs; knob output
  only adjusts a tolerance multiplier for ranking, never LLR/Evidence.

## 5. Module destinations when approved
- `parked/salience.py` -> `matching/m70/salience.py` (add flag gate
  `MATCH_M70_SALIENCE` default False in `parameters/_text.py`; default
  `min_area=5` speckle guard preserved).
- `parked/query_weighting.py` -> `matching/m70/query_weighting.py`
  (flag `MATCH_M70_QUERY_WEIGHTS`, default False).
- `parked/bundle3d.py` -> `matching/m70/bundle3d.py`
  (flag `MATCH_M70_BUNDLE3D`, default False; opt-in guards stay off by default).
- `parked/bounded_knobs.py` -> `matching/m70/bounded_knobs.py`
  (flag `MATCH_M70_BOUNDED_KNOBS`, default False).
- `parked/m70_diagnostics.py` -> `matching/m70/diagnostics.py`
  (read-only analysis; optional `MATCH_M70_DIAGNOSTICS`, default False).
- `parked/dorsal.py` -> `matching/m70/dorsal.py` (flag `MATCH_M70_DORSAL`,
  default False). It already prefers real `matching.m70.contracts` when repo is
  on path and keeps `DorsalGeometry` separate (`channel="DORSAL"`, never passed
  to `ChannelGeometry`). Do NOT change frozen `contracts.py`/`CHANNELS`.
- `parked/wiring_adapter.py` can become `matching/m70/wiring.py` or stay test-only;
  no globals, no disk writes.
- New flags default `"0"` in `parameters/_text.py`; no change to
  `MATCH_M70_ENABLED` default and no CONFIRM access.

## 6. Contracts / invariants checklist
- [ ] `CHANNELS` and `READOUT_DIMS` unchanged; separable `PlaceReadouts`.
- [ ] `Evidence.chance == 0.0` untouched; `modulation_scale` sign untouched.
- [ ] Bearings stay canonical `[0, 2*pi)`.
- [ ] Salience/IOR never enter similarity/evidence/LLR.
- [ ] `binder.py` untouched; no Stage 4/5 edits.
- [ ] Tests: run `parked/test_pack1.py`, `parked/test_stress_clutter.py`
      standalone and with repo on `PYTHONPATH`, plus `parked/test_wiring_smoke.py`.
