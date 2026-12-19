# M70 v2 — Arena rebuild log (ETH-80 present)

Branch: `arena/f2117879-percept6` (based on `deepseek/m70-v2-arch` @ `c806549`).
This file is the running log of the Arena rebuild: environment, refits, caches,
arms and honest numbers. `CONFIRM` is never read, written or referenced.
`parameters.MATCH_M70_ENABLED` stays `False` by default (every entry point
fail-closed via `_require_enabled`).

Hard rules followed here: everything learnable is fitted on `fit32` only
(LOO-21) or measured on `res16` true-unseen cross pairs; no sign flips of
`modulation_scale`; headline metrics are top-1 + `within_top3_auc` + full AUC
labelled with its `0.9333` random baseline, next to `coarse_gate` and
2,000-resample paired bootstrap CIs.

---

## Batch 1 — environment, corpus, synthetic smoke, readout refit

### Environment

| item | value |
|---|---|
| python | 3.11.2 (`.venv`) |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| pillow | 13.0.0 |
| opencv-python-headless | 5.1.0.95 |
| pytest | 9.2.0 |
| CPU / RAM | 2 vCPU / 3.9 GiB (cold builds are CPU-bound and serial-ish) |

### Corpus

`python Topology/fetch_corpus.py --fetch` → 322 MB mirror
(`chenchkx/ETH-80`, codeload) unpacked to `.cache/ETH-80-raw`, symlinked as
`data/ETH-80-master`. Verified layout: 8 classes × 10 instances × 41 views
(80 objects), `data/ETH-80-master/1/3` present, per-view counts identical
across instances (80 objects per azimuth/elevation pair).

### Synthetic smoke check

`python -m pytest tests/test_m70_v2_synthetic.py tests/test_m70_v2_e2e_synthetic.py -q`
→ **44 passed** (42 synthetic + 2 end-to-end), 31.8 s.

### Readout re-fit (`m70_fit_readouts.py --all-places`)

Method unchanged from the design doc: per-dim population SD over ALL Places of
fit32 × 3 fit views (32 objects × 3 views = 96 views, `n_total = 14400`
Places — vs the old first-100 subset's 9600), SD floor 0.05; temperatures from
400 seeded random same-object cross-view place pairs per object
(seed 20261217). Runtime 19 m 56 s (37 m 46 s CPU). Evidence:
`Topology/m70_refit_readouts_v2.json`; pasted into `matching/m70/contracts.py`
by `work/tools/m70_patch_contracts.py` (run BEFORE any cache build, so
`m70_code_digest` is stable).

`READOUT_TEMPERATURE` old → new:

| channel | old | new |
|---|---|---|
| BOUNDARY | 1.8792 | **1.7911** |
| COLOUR | 1.5641 | **1.5720** |
| SURFACE | 1.9753 | **1.9530** |
| STRUCTURE | 1.5776 | **1.5954** |

`READOUT_SCALES["BOUNDARY"][26]` (the new signed border-ownership slot):
**old 0.0500 → new 0.0500** — and that is not a coincidence, see the finding
below.

### FINDING (real bug, not fixed — reported, not redesigned): the signed border-ownership readout is structurally dead on ETH-80

`perception/ownership.py` / `lenses/v2.py` *do* emit `BORDER_OWNERSHIP`
detections (measured: 56 on `apple/3:090-022`, 102 on `dog/1:000-000`, 93 on
`car/5:045-000`, 50 on `cup/2:090-022`), with sane quantized slots
(e.g. `(4.0, 7.0, 7.0, 7.0)` → signed `+0.875`).

But `placemap._graph_flags` only ever looks at the nodes it is handed, and
`build_place_map` hands it `g.subgraph.anchor_of_node` ids. Measured on the
same images:

* `len(anchor_of_node) = 1691`, `BORDER_OWNERSHIP` nodes in it: **0 / 56**;
* those nodes' `g.node_anchor` values are synthetic ids (`1000000000 + n`),
  not anchor keys, so they cannot be resolved to a position through
  `anchor_of_node` either (`0 / 56` resolvable);
* `g.v1_dets` rows are `(class, alpha, z, scale)` with no coordinates.

Consequence, measured over all 14,400 fit32 Places of the re-fit dump:

| BOUNDARY slot | mean | SD | min | max | non-zero frac |
|---|---|---|---|---|---|
| 24 `corner` | 0.0125 | 0.0330 | 0.0 | 0.76 | 0.418 |
| 25 `junction` | 0.0 | 0.0 | 0.0 | 0.0 | **0.000** |
| 26 `border_own` (signed) | 0.0 | 0.0 | 0.0 | 0.0 | **0.000** |
| 27 `curvature_norm` | −0.0384 | 0.5394 | −3.68 | 3.82 | 1.000 |

So slot 26 is **identically 0.0 for every Place**: the new `[-1, 1]` signed
ownership slot is inert on ETH-80 and its scale legitimately pins to the
`SD_FLOOR` of 0.05. The M6 change is therefore numerically a no-op on this
corpus (it re-labels a slot that was already ~always 0 as presence), and the
v2 readouts do not differ from v1 through that slot. Reviving it needs a
position for `BORDER_OWNERSHIP` nodes to be exposed by the frontend/binder
(today the lens knows the vertex, the graph does not) — that is a plumbing
redesign, deliberately **not** done here per the rebuild brief; it is reported
for the owners of `matching/placemap.py::_graph_flags` instead.

Slot 25 (`junction`) has the same problem for the same reason (classes emitted,
never anchored) — pre-existing, not introduced by v2.
