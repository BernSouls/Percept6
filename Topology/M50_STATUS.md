# M50 STATUS

## PART A — schema drift (8 of 10 fixed, 2 recorded)

`registry_drift()` compared `POPULATION_AXES` against the range/cycle tables. Read against
`core/slots.py` — the module that declares what a class's slots actually ARE — the ten names split
into three, and none of them was "axes out of step with slots":

| class | what it actually was | fix |
|---|---|---|
| ORIENTATION_SEGMENT (4 slots) | slots declared, ranges align, **no axes registered** → the class could not be compared as a population at all | axes derived: theta 24 circular, arc_len 7, chain_id 2, chain_pos 7 |
| ORIENTATION_GABOR (7) | same | theta_idx 12 circular, sf_idx 4, phase 24 circular, contrast 15, elongation 4, +2 |
| MOTION_POPULATION (16) | same | 16 axes, no cycles → none circular |
| MOTION_CONTENT (3), ORIENTATION_CONTENT (2), ORIENTATION_GABOR_CONTENT (2), ILLUSORY_CONTOUR_CONTENT (1) | same | derived from slot names + bin convention |
| PEAK_CHAIN (6 slots, 4 axes) | **not drift**: `core/slots.py:91` declares the graded layout names only 4 of the 6 bins (count and mean orientation are ungraded), and its cycle table indexes SLOTS (12-cycle on slot 1) | `GRADED_SUBSETS` + slot-indexed cycle rule; detector now clean |
| CORNER_CONTENT (3), ORIENTATION_RICH_12_5 (433) | **no slot declaration at all**, and the two cycle tables state different UNITS — 12 is a bin count, 6.283185 is 2·π radians | **not derived**: an axis would be a guess about the unit. `underived_classes()` records both, with the reason |

Rule used for derivation (stated before running): one axis per declared slot; a slot named in the
cycle table is circular and takes that cycle length as its bin count; every other slot takes its own
constitutional range; bin counts capped at 64.

Evidence: `registry_drift()` → **2** classes (both recorded as underived), down from 10.
`tests/test_m49_schema.py` 5/5 with the drift set now a snapshot of those two, so a NEW drift fails;
`tests/ -k "registr or populat or m39 or m37"` → **74 passed, 3 skipped**. No score moved: the
derived axes are registered for classes nothing compares yet, and pins were untouched.

New entry points: `ClassSchema.slot_count()`, `.graded_subset()`, `install_derived_axes()` (runs at
import), `underived_classes()`, `GRADED_SUBSETS`.

## PART B — verification (from M49, unchanged)

G1 regional texture: REFUTED (per-node richness only, `perception/rich.py:1346/1372/1490`).
G2 curvature population: REFUTED — `CURVE_COMPLEX` has zero references in `matching/`.
G5 figure/ground into the matcher: REFUTED — `interior` has zero occurrences in `matching/*.py`.
G6 one place signature: CONFIRMED missing — dense reaches the matcher, surface material and the
curve complex do not.

## Not done

Parts C–F (implement/wire/measure/ship) are not started. The next slice is the one Part B says is
missing and Part A now makes possible: build the combined place signature (dense + surface +
curve-complex + relations) with the eight newly-registered axis sets, wire it into the seed, and
measure on 16 queries.
