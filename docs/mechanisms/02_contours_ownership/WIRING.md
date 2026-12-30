# 02_contours_ownership — Wiring Map

> Stage-1 audit doc, generated from live code at HEAD `0da90bd`. Verify every claim against the cited lines before relying on it.

## Owned Files & Entrypoints

| Path | Lines | Role / entrypoints |
|---|---|---|
| `perception/contour_field.py` | 1926 | continuous V1/V2/V4 contour field: `field_from_luminance` :1608, `integration_field` :838, `extract_peaks` :1244; replaces shock-mechanisms.fixed_features `contours.py` |
| `perception/contour_peak.py` | 409 | `peaks_to_contour_peak_detections` :198 (`K_PEAK='CONTOUR_PEAK'` :35) |
| `perception/contour_structure.py` | 729 | tracing/structure moved verbatim from old `contours.py` (shim re-export) |
| `mechanisms/contours_ownership/chain_formation.py` | 2708 | `form_chains` :2541 sole public entry; bridges `_find_bridges` :2386, junction split `_apply_junction_split` :1902 |
| `mechanisms/contours_ownership/chain_flanks.py` | 595 | per-member flank fields: `chain_flank_fields` :407, `planes_from_rgb` :107 |
| `mechanisms/contours_ownership/chain_polylines.py` | 611 | ordered polylines from PEAK_CHAINs: `chain_polyline_for_detection` :498 |
| `mechanisms/contours_ownership/complex_links.py` | 203 | CurveComplex link rule: `group` :101, `link_evidence` :88 |
| `mechanisms/contours_ownership/ownership.py` | ~260 | signed ownership decode: `ownership_signed` :67, `ownership_strength` :187, deadzone :184 |
| `mechanisms/contours_ownership/fragment_ownership.py` | ~700 | fragment-level log-odds ownership (BO weights/calibration) |
| `perception/depth.py` | — | depth cues feeding ownership/3D consumers |

## Purpose & 3-State Semantics

Turns the integration field into **contours, chains, and side-ownership claims** — the structural skeleton every later folder reasons over.

- **YES**: peak above integration floor; chain linked; ownership side claimed with |strength| > deadzone.
- **NO**: measured absence — sub-floor peak (no detection), end-stopped link rejected, ownership *negative* evidence.
- **CAN'T-TELL**: the ownership deadzone is explicit and load-bearing: `SIGNED_DEADZONE = 1.0/BO_BINS` = 0.125 (`ownership.py:184`), and the decode is deliberately offset so "true 0.0 decodes to +1/BO_BINS, so 'no claim' is not readable as exactly zero" (:181,:239). **Testing `== 0.0` here is a known trap.**
- ⚠ **Abstain collapses**: `contour_peak._num(value, default)` :91 substitutes defaults for missing peak fields — a missing curvature reads as the default bin, indistinguishable downstream from a measured one. `complex_links.group` replaces the old temporal-EMA weight (0.0 on first presentation → every complex a singleton; with weight available → one complex swallowed the mechanisms.fixed_features) with one-step geometry (:1-7 docstring) — correct, but means link quality is now presentation-1 geometry only.

## Input Signals

| Name | Producer | Shape/dtype | Coord frame | Abstain encoding |
|---|---|---|---|---|
| luminance + Gabor bank | 01 `observation_2d`/`filters` | arrays | image px | n/a |
| peak list | `contour_field.extract_peaks` :1244 | dicts (pos, theta, strength, curvature, endstop) | image px | missing key → `_num` default (⚠) |
| endstopped_map | field NMS stage | per-peak claim | image px | unclaimed = free |

## Output Signals

| Name | Consumer(s) | Shape/dtype | Invariants |
|---|---|---|---|
| CONTOUR_PEAK detections | 01 ChainLens, 06 dorsal (via runner) | `Detection` | anchor = PEAK_ANCHOR_BASE+i in field order (see 01) |
| PEAK_CHAIN + membership | 01 `chain_lens`, 04/05 figure, 07 support | chain id + member indices | rings flagged `is_ring` |
| Flank fields (per-member side evidence) | 04 enclosure, 05 figure, 07 BOUNDARY | per-side planes | perpendicular offset scale 0.5 (`chain_flanks.py:60`) |
| Ownership signed/strength | 07 BOUNDARY[0] claim, 05 figure | float in [−1,1] / [0,1] | deadzone 0.125 must be respected |

## Formulas, Thresholds & Constants

- Chain adjacency (verbatim plan, `chain_formation.py` docstring): gap < factor × median wavelength (strict), axial θ distance < tol, end-stop < max (`CHAIN_ENDSTOP_MAX=0.6` :176), link support ≥ `LINK_SUPPORT_MIN=0.2` :208.
- Bridges: `BRIDGE_MAX_GAP_FACTOR=15.0` :1872, `BRIDGE_T_CROSS_WL=2.0` :1877, `BRIDGE_MIN_STRENGTH=0.3` :1894, relatability tol 0.25 :1889.
- Field: `_FIELD_FORMULA_VERSION=7` :182; peak border margin 16px :332 — peaks within 16px of border are dropped (structural blind band).
- Polylines: `CHAIN_MIN_POLYLINE=3` (`chain_polylines.py:40`; note `_text.py:51` sets 8 for the lens path — two different constants, two different consumers).
- Ownership: `BO_BINS=8` (`ownership.py:59`); log-odds weights override `P.BO_LOGODDS_WEIGHTS` (`fragment_ownership.py:127`), calibration slope/intercept :159-160.

## Cross-Talk: Lateral & Top-Down

| Direction | Peer | Signal | Mode | Provenance field? | 1-round? | Circular risk? |
|---|---|---|---|---|---|---|
| BOTTOM-UP | 01 ChainLens | peaks → chains | WRITE | chain id | n/a | none |
| LATERAL | 04 enclosure / 05 figure | flank fields, polylines | READ-ONLY (they consume; 02 does not read back) | side index | n/a | none |

No veto/write-back out of this folder. The end-stop claim map inside `form_chains` is a *local* arbitration (one claim per peak, `_endstopped_claims` :571) — the only internal "veto-like" mechanism, and it is intra-frame, not cross-folder.

## Known Bugs, Legacy & Compromises

- **Shock-mechanisms.fixed_features legacy**: `contour_structure.py` is verbatim-moved `contours.py` content kept import-compatible via shim; `contour_field.py` replaces it for peaks. Two contour world-models coexist — know which one your consumer reads.
- **Border blind band**: `_PEAK_BORDER_MARGIN_PX=16` (`contour_field.py:332`) — contours near frame edges structurally absent.
- **Segmenter-path emptiness** (`chain_flanks.py` docstring): the old region-anchor pathway "is empty on this tree (`entity_indices` is 0 on every image)" — flank fields replaced it; any surviving region-anchor consumer reads zeros.
- **EMA link rule retired** (`complex_links.py`): temporal weight caused singleton→swallow-mechanisms.fixed_features extremes; geometry-only now.
- `_num` default substitution (`contour_peak.py:91`) masks missing peak fields as measured values.

## Pin Tests & Standalone Audit Checklist

```bash
.venv/bin/python -m pytest tests/test_z7a_consensus.py tests/test_phaseD_inspect_channels.py -q
```

Check:
1. Ownership read respecting the 0.125 deadzone (not `==0` or raw sign)?
2. Peak order = field order through ChainLens/flanks?
3. Chain gaps/angles within the three adjacency conditions?
4. Bridges only where T-junction + relatability both hold?
5. Border-band (16px) contours expected-absent, not "lost"?
6. `_num` defaults leaking as measurements?
7. Region-anchor legacy paths read anywhere in live code?
