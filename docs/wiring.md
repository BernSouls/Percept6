# Percept6 wiring and retention

## What runs for a pair of images

| Stage | Live path | What it contributes |
| --- | --- | --- |
| Perception | `graph/build.py` → observation, settle loop, V1 and higher lenses, binder | Measured anchor positions, graded signatures and higher-tier sidecar positions. The graph builder has no memory, learning or consolidation dependency. |
| Dense sensing | `matching/m70/frontend.py` → `perception/local_difference.py` | Local contrast, orientation and opponent measurements. The M70 input uses linear-light opponents and reflected borders for dense filtering. The dense field is sampled directly, not attached through the old placement matcher. |
| Shared Places | `matching/m70/placemap.py` | Measured landmarks and dense candidates, local support, directed frames and separate readout vectors. No masks or fixed spatial lattice. |
| Channel geometry | `matching/m70/continuity.py` | Boundary continuation/turns, colour continuation/material steps, surface continuity/folds, and structural layout/symmetry relations. Shared Place IDs are not shared edge sets. Colour continuity and map photometric readouts use the same colour transform; it does not recolour surface shading or change the dense field used by the other channels. |
| Graded match | `matching/m70/correspondence.py` | One correspondence with pose and coverage, and independent channel evidence at the selected correspondence. A channel can have no usable relations; the code does not invent them. |

The first public route is `matching.m70.recognition.build_view` / `match_views`. The same `ViewGraph` can be used again without rebuilding it. The graph cache uses content and graph settings; M70 map and geometry artifact manifests include the graph source closure. The refactor changes M70 input measurements, so old cached maps/profiles must be rebuilt, and previous benchmark scores are not fresh validation. The two historical M58 node-null profiles also retain their original kernel digest; their current-source checks are marked as requiring a corpus rerun. No frozen benchmark results were restamped as if they had been rerun.

## Useful, but not in the default pair score

- **Retrieval** (`retrieval.py`): coarse ranking/pruning and multi-view pooling. Use it to bound comparisons, not as a substitute for structural evidence. `match_views` never uses it.
- **Attention and 3D** (`salience.py`, `attention_wiring.py`, `dorsal.py`, `bundle3d.py`): callable and covered by synthetic tests. They do not automatically drive the image encoder, change attention over time, or infer depth from one image.
- **Calibration and adaptive weighting** (`calibration.py`, `query_weighting.py`, `variable_similarity.py`, `bounded_knobs.py`): useful for explicit studies of calibrated evidence, reliability, and bounded modulation. The public pair route uses fixed similarity, with no fitted fusion model. Keep their guardrails; require a corpus refit and an ablation before promoting any of them to defaults.
- **BAG/logistic fusion** (`work/tools/m70_fusion.py`): historical benchmark comparison only. Removed from the matcher package rather than deleting the reproducible control (`m70_llr_fit.py --fit-fusion`). It can reward appearance without confirming the graph structure.
- **Older placement and episode paths** (`matching/placement_*`, `orchestration/pipeline.py`, `memory/`, `Topology/`): not loaded by the public M70 route (except the shared graph cache adapter). Kept where historical tests, harnesses or stored bundles still reference them. This includes `placement_assemble`, `placement_blend`, `placement_classscore`, `placement_joined`, the synthetic 3D renderer, and exact transform truth. A lack of production callers is not a reason to remove a working test or benchmark fixture.

## Retired and remaining boundaries

Removed the unwired surface-fragment emitter and its registrations, isolated builder/mapper and dynamics experiments, the duplicate B13 curve-complex implementation, a redundant canonical-order module, and unreferenced run logs. They can be recovered from the pre-cleanup revision `84d0c9d` if a future experiment actually needs them. The active surface lens and live binder grouping method remain. The single-view builder does not promise parity with episode-only feedback, including its post-tier surface-grouping intervention; M70 builds **its own** surface-channel geometry.

The older pipeline still uses shared `parameters/` switches and compatibility imports. The public M70 API exposes its own small `ViewConfig`; replacing the full parameter registry, legacy bundle formats, or the archival harness tree without a validated migration would break or invalidate historical runs. The graph tier still uses the established observation path and lens settings. This cleanup does not claim that every recorded cue or optional biological mechanism is used by M70.

## Verification notes

A fresh-process trace on the same synthetic RGB view loaded 67 repository Python modules for M70 map + geometry construction, down from 89 at `84d0c9d`. The two remaining imports outside `matching.m70` in the matching package are the graph cache and provenance helpers; the trace loaded **zero** episode, memory, learning, or consolidation modules (previously 13). This measures one runtime route, not the set of imports reachable under every experiment flag. Both versions yielded 150 Places, but the changed field and anchor inputs mean their edge sets need not match.

A separate graph-only parity probe matched the pre-cleanup graph on the same synthetic input for one and two presentations, including signatures, positions, edge parameters and weights. Corpus gate metrics and fitted profiles still need a real ETH-80 run.

The focused M70 and graph regression run passed 288 tests (15 skipped). A full-suite comparison against a clean `84d0c9d` checkout found no new failure/error test IDs. The full suite is still not green in this checkout: ETH-80 is absent, some legacy assertions were already failing, and the two historical null-profile checks above need a refit.
