# 11_learned_atoms — Wiring Map

> Stage-1 audit doc, generated from live code at HEAD `0da90bd`. Verify every claim against the cited lines before relying on it.

## Owned Files & Entrypoints

| Path | Lines | Role / entrypoints |
|---|---|---|
| `mechanisms/learned_atoms/__init__.py` | 11 | `learned_atoms = False` (:9) — DISABLED by default invariant |
| `mechanisms/learned_atoms/detector.py` | 165 | multi-scale detector (pure NumPy/SciPy, OpenCV-free): `detect_by_tier` :123 |
| `mechanisms/learned_atoms/fit_artifacts.py` | 559 | FIT-split artifacts + raw-distance calibration (Part 2.5a) |
| `mechanisms/learned_atoms/tracks.py` | 1050 | track schema + positive-pair rules, split hygiene |
| `mechanisms/learned_atoms/v3_basis.py` | 916 | patch basis: `V3Block` :117, `BASIS_VERSION="v7"` :82, `tier_agreement` :879 |

Reseved future slots (per frozen build sequence in `__init__.py`): Prompts 2.5b–5 wiring behind explicit gates; `scripts/build_atoms_fit.py`, `scripts/mine_atom_tracks.py`, `scripts/make_xray_2_5b.py` are the mining/build entrypoints (also listed in 13).

## Purpose & 3-State Semantics

**Learned atom basis** (spec v11.0): six atom forms over the per-view v2 precompute (placemap `_view_precompute`), FIT-frozen calibration artifacts, and a multi-scale detector. The package is **disabled by default**; the v2 pipeline remains golden-pinned (`tests/fixtures/v2_golden.json`).

- **YES**: valid dim with measured value (blocks return `(vec, valid, valid_dims, dir_valid, coherence)`; LAYOUT adds `polarity_valid`/`axial_valid`/`contrast`).
- **NO**: measured-but-invalid dim — excluded from distance by `valid_dims`, not zero-filled.
- **CAN'T-TELL**: `dir_valid=False`, low coherence, SNR-invalid — carried explicitly per block. `tier_agreement` compares radii tiers and is **report-only, NOT wired** (v3_basis.py:879; analyze_2_5b_phaseE.py:21) — do not wire without the Phase-E STOP review.
- ⚠ **Abstain collapses**: raw-distance calibration (fit_artifacts) can map a collapsed descriptor to a mid-range distance — Phase E measured d≈0.0 continuously (0% of negatives exactly 0, 0% <1e-6) on flat patches: smechanisms.contracts-only discriminability collapse, not quantization. FIT-frozen artifacts applied to non-FIT splits abstain-by-design via hygiene asserts, not via smechanisms.contracts.

## Input Signals

| Name | Producer | Shape/dtype | Coord frame | Abstain encoding |
|---|---|---|---|---|
| grey/RGB frames | mining scripts / caller | H×W | image px | valid_dims masks |
| v2 precompute planes | 07 placemap `_view_precompute` | opponent + gradient planes | image px | dir_valid/coherence |
| FIT blocks | fit artifacts | per-form stats | n/a | spread floors |

## Output Signals

| Name | Consumer(s) | Shape/dtype | Invariants |
|---|---|---|---|
| `Detection` (corners + interior grid) | tracks mining | per-tier detections | radii = short_side/{32,22,16} (`radii_for_shape` v3_basis:153) |
| `V3Block` vecs + validity | distance/scoring (gated) | 6 forms × dims | `basis_version="v7"` stamped (:129) |
| FIT artifacts (global_mean/spread per form) | calibration consumers | frozen stats | FIT split ONLY; `assert_split_hygiene` fail-closed |

## Formulas, Thresholds & Constants

- `BASIS_VERSION = "v7"` (v3_basis.py:82) — [S2.2-3] COLOUR vec[7] raw dL* → log-luminance contrast.
- Detector radii: short_side / {32, 22, 16}; Shi-Tomasi on log-luminance (exposure-evened, matching placemap convention) + NMS + sparse interior grid (`is_grid=True`).
- Positive-pair rules + session/instance_group isolation in tracks.py; LK stepping lives ONLY in `scripts/mine_atom_tracks.py`.
- `MIN_SUPPORT`-style gates for artifact fitting (fit_artifacts docstring).

## Cross-Talk: Lateral & Top-Down

| Direction | Peer | Signal | Mode | Provenance field? | 1-round? | Circular risk? |
|---|---|---|---|---|---|---|
| BOTTOM-UP | 08 scoring (gated OFF) | atom distances | READ-ONLY when enabled | basis_version | n/a | **none while disabled** |
| TOP-DOWN (in) | 07 precompute | planes | READ-ONLY | n/a | n/a | none |
| LATERAL | 13 scripts | mining/build artifacts | WRITE (offline) | split hygiene | n/a | FIT/TEST isolation enforced |

## Known Bugs, Legacy & Compromises

- **`tier_agreement` unwired** (Phase-E STOP): method exists (v3_basis.py:879), report-only in scripts; wiring it was explicitly deferred.
- **d≈0 collapse** (Phase-E measured): on flat patches the 2-dim raw descriptor collapses continuously — neither fallback dims nor abstain-on-collapse are wired (STOP persists for BOUNDARY-collapsed + LAYOUT-ax(TEST) cells).
- **Golden-pin discipline**: `tests/fixtures/v2_golden.json` pins the untouched v2 pipeline; any atoms change must not perturb it while disabled.
- OpenCV-free invariant: zero `cv2` occurrences in all 5 files (grep-verified) — enforced by wiring-contract test.
- Split hygiene is fail-closed: white session naming bug (mining via repo mp4 name) broke `assert_split_hygiene` in Phase E — resolved by mining as `/tmp/white.mp4`.

## Pin Tests & Standalone Audit Checklist

```bash
.venv/bin/python -m pytest tests/test_wiring_contracts.py -q
```

Check:
1. `learned_atoms` still False?
2. Any cv2 import crept into `mechanisms/learned_atoms/`?
3. `BASIS_VERSION` bumped with any layout change?
4. FIT artifacts used only within hygiene bounds?
5. `tier_agreement` still report-only?
6. v2 golden fixture untouched?
7. Validity masks honoured (no zero-fill)?
