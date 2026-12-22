# Historical placement keep map

This map describes Mission 24; it is not the [current wiring map](../wiring.md).

Written before anything moved (Mission 24, item 1).  The rule the archive follows is at the
bottom; this table is what the rule was applied to.

The shipped system is: **content-count door + appearance, RRF k = 60, flat shortlist S = 16
(Mission 27 item 2), then the M19 matcher's plain re-order**.  Its one entry point is `matching/placement_recognise.py`
(`build_gallery`, `recognise`), and its one configuration is `matching/placement_bundle.json`.

## 1. Modules the shipped path imports

| file | lives in | note |
|---|---|---|
| `matching/placement_recognise.py` | **core (M24, extended M25)** | the entry point: build_gallery, recognise, order_plain, the pair cache |
| `matching/placement_kernel.py` | **core (M26)** | the registry's graded signature kernel as a numpy block, with the equality fallback COUNTED (parity to 1e-9 against `core.types`) |
| `matching/placement_views.py` | **core (M25)** | the view grid, the angular metric, and the score-free rule that picks k stored views per object |
| `matching/placement_bundle.py` | **core (new)** | the frozen bundle: load/validate/freeze, refusal on mismatch |
| `matching/placement_gallery.py` | **core (M24, extended M25)** | place records -> Gallery: k views per object, one flat pooled index, appearance, disk cache |
| `matching/placement_frontend.py` | **core (new, moved)** | the RECIPE, `cell`, `place_record`, `pair_score` -- was `Topology/placement_m20_eth80.RECIPE/_recipe/_cell` + `Topology/placement_m23_eth80.image_job` |
| `matching/placement_truth.py` | **core (new, moved)** | the exact-transform truth rule -- was `Topology/placement_m12_read_real._forward/_inverse/_truth` |
| `matching/placement_cache.py` | **core (new, moved)** | content-hash graph cache -- was `Topology/placement_cache.py`, which now re-exports it |
| `matching/placement_frontdoor.py` | core (was already) | PlaceIndex, count_scores (the shipped door), graded_scores (M26, `door.kind = "graded"`), relaxed_scores (M27 item 4b, experimental), appearance, rank_fuse |
| `matching/placement_records.py` | **core (M27)** | the compact committed form of the 320 place records (`data/placement_records_m27.npz`), the loader the door reads, and `placed_workers()` (the default worker count) |
| `matching/placement_bag.py` | **core (M35)** | the OBJECT descriptor (COLOUR/SHAPE/LAYOUT/CFG blocks, Hellinger-normalised), the arm registry, the bag door's score, `class_scores`; the shipped door since M35 |
| `matching/placement_bag_edges.json` | **core (M35)** | the descriptor's bin edges, computed once from the reference view's own values, with provenance; a missing file is a refusal |
| `matching/placement_prefilter.py` | core | `load_params`, `bag_v2`, `standardize`, `score_bags_v2` |
| `matching/placement_edges.py` | core | `node_frames_keypoint` (the place frames) |
| `matching/placement_matcher.py` | core | `build_side_cached`; its `_image_digest` now calls core's `key_for` |
| `matching/joint_mcs.py` | core | the M19 matcher entry point, returns `score_shipped` |
| `matching/m15_manifest.py` | core | writes every result JSON with its manifest |
| `eth80_frontend.py`, `concept_graph.py`, `parameters/`, `core/`, `perception/`, `lenses/` | core (top-level) | the front end that builds graphs; unchanged by this mission |
| `Topology/guard.py` | Topology, **kept** | the measurement guard; core does not import it and the moved code calls it nowhere |

**Before this mission the shipped path imported two Topology modules** (`placement_cache` from
`matching/placement_matcher`, and the truth rule from `matching/m15_places`), so "no imports from
Topology/" could not have passed.  Both moved; `tests/test_m24_core.py::TestNoTopologyImport`
walks the AST of every core package and fails on either.

## 2. Data files the shipped path reads

| file | lives in | why it is frozen |
|---|---|---|
| `matching/placement_bundle.json` | core (new) | the configuration: recipe, door `n_hits`, RRF `k`, S (objects), rerank, M19 weight, the stored view set and its rule, reserved query views, provenance, code digest |
| `matching/placement_score_params.json` | core | the M19 record's weight `w = 0.375` (and its fit provenance) |
| `matching/placement_prefilter_params.json` | core | the Mission-21 frozen ruler: per-slot mu/sd/keep + widths sigma 0.35 / 0.50 |
| `.cache/graphcache/*.pkl` | working state (gitignored) | built graphs, keyed on pixels + switch digest + source digest |
| `.cache/placement/gallery-*.pkl` | working state (gitignored) | gallery records, keyed on items + views + the bundle's code digest |
| `.cache/placement/pairs.jsonl` | working state (gitignored) | matcher pair scores, keyed on (matcher digest, query, view, weight) -- a re-read costs nothing |
| `data/ETH-80-master/` | corpus (gitignored symlink) | the images; fetched by `Topology/fetch_corpus.py --fetch` |
| `matching/placement_frozen_params*.json` | core | older frozen M17/M18 bundles: **no shipped code reads them** -- kept because the matcher's own tests pin them |

## 3. What the kept checks need from `Topology/` (kept, in place)

| root | modules it pulls in |
|---|---|
| `Topology/placement_m12_perf.py` (the legacy parity check) | corpus, placement_cache, placement_census, placement_dev, placement_eval_spec, placement_families_m9, placement_gate, placement_m11_eth80, placement_m11_families, placement_scenes, placement_truth, guard |
| `Topology/verify_m24_equivalence.py` (item 4) | placement_m23_eth80, placement_m22_eth80, placement_m20_eth80, placement_m23_stages, placement_m12_read_real |
| `Topology/placement_m25_read.py` (the M25 read) | placement_m23_eth80 (bootstrap), placement_m20_eth80 (objects) |
| `Topology/m26_records.py` (M26 records) | placement_frontend (core) -- builds and caches the 320 place records, nothing else |
| `Topology/m26_census.py` (M26 item 1) | m26_records; read-only |
| `Topology/m26_oracle.py` (M26 item 4) | m26_records, placement_frontdoor, placement_kernel |
| `Topology/m26_matcher.py` (M26 item 7) | m26_records, placement_recognise (pair cache + the shipped door step) |
| `Topology/m27_export_records.py` (M27 item 1b) | m26_records, matching/placement_records -- export + the 80/80 equivalence check |
| `Topology/m27_profile.py` (M27 items 1a/1c) | placement_frontend -- the pair-cost profile and the 3-pair recomputation proof |
| `Topology/m27_drift.py` (M27 item 1a) | placement_frontend -- recomputes committed shortlists to measure the pipeline drift |
| `Topology/m27_read.py` (M27 items 2/3) | m26_records, placement_frontdoor, placement_recognise -- the S read and the loss table |
| `Topology/m27_door.py` (M27 item 4) | m26_records, placement_frontdoor, placement_kernel, core/keypoint_classes -- the two door variants |
| `scripts/bootstrap_cache.py` (M27 item 1d) | the whole environment restore, with per-step seconds |
| `Topology/m28_determinism.py` (M28 item 1b) | placement_frontend -- the same 10 pairs at 1, 2, 4 workers and threads = 1 |
| `Topology/m35_bag.py` (M35 items 1-6) | m26_records, placement_bag, placement_records, placement_recognise, placement_fragment, placement_anchors, placement_fuse -- the ruler, the item-1 replication, the class test, the door candidates, the class output, the fragment ablation, the matcher pairs and the 1/2/4-worker determinism |
| `Topology/m28_gauge.py` (M28 items 4/5) | m26_records, placement_kernel, placement_content -- the G gauge and the four candidates |
| `Topology/m28_records.py` (M28 item 6) | matching/placement_records, placement_content -- the content record file and its equivalence check |
| `Topology/m28_door.py` (M28 item 6) | m26_records, placement_records, placement_content -- the two content door variants |
| `Topology/m28_speed.py` (M28 item 2) | placement_frontend, m27_profile -- the cProfile and the parity gate |
| `Topology/m30_read.py` (M30/M31 read) | m26_records, placement_frontdoor, placement_recognise -- the 640 shortlists; M32's item 5 reuses them |
| `Topology/m30_records.py` (M30 item B2) | m26_records, matching/placement_records -- the five-column enrichment, still the `--check` source for M32's file |
| `Topology/m30_parity.py` (M30) | placement_recognise, placement_frontdoor -- the parity gate |
| `Topology/m31_determinism.py` (M31 item 5) | m30_read -- the 1/2/4-worker determinism gate, re-run by M32 |
| `Topology/m32_saturation.py` (M32 item 2) | matching/placement_content, placement_shape, placement_records -- the flattening census |
| `Topology/m32_records.py` (M32 items 3/4) | matching/placement_records, placement_shape, placement_content -- the v30 record file and its `--check` |
| `Topology/m32_colour.py` (M32 item 3) | placement_content, placement_fuse, placement_frontdoor -- the distance, the three aggregators, the FIT/confirm cells |
| `Topology/m33_records.py` (M33 item 1) | matching/placement_records, m27_export_records -- the mixed-precision record file, its size, and the door's proof at both views |
| `Topology/m33_curvature.py` (M33 items 2/3) | matching/placement_shape, placement_fuse, placement_records -- the registered arm, the bootstrap, the mechanism |
| `Topology/m34_fragments.py` (M34 item 1/3) | matching/placement_fragment, placement_records -- the premise probe, the 240-cell build, the grouping report and the two screens |
| `Topology/m34_door.py` (M34 item 4) | placement_fuse, placement_records, placement_content -- the five-channel door read and its object-clustered CI |
| `Topology/m34_rerank.py` (M34 items 3b/5) | placement_shape, placement_fragment, placement_fuse -- a channel as a re-ranker inside the cached eight |
| `Topology/m34_audit.py` (M34, the user's charge) | the AST import closure, the edge/flag/class censuses and the emitted vocabulary of a real image |
| `Topology/m34_anchors.py` (M34 item 6) | matching/placement_anchors, placement_frontend -- export/check the committed fragment anchors |
| `Topology/m34_wire.py` (M34 item 6) | placement_recognise, placement_gallery, placement_anchors -- proves the shipped door returns the measured order |
| `Topology/m32_shape.py` (M32 item 4) | m26_records, placement_kernel, placement_shape -- the M28 gauge through the unclipped columns |
| the report-producing M20-M23 harnesses | placement_m20_eth80, m22_eth80, m23_eth80, m23_stages, m21_* , m20_fit, m22_power, m12_realphotos |
| the test suite (`tests/`) | 20 Topology modules, all inside the two lists above |
| M32's archived one-offs | `m26_census`, `m26_matcher`, `m27_door`, `m27_drift`, `m27_profile`, `m28_*`, `m29_representation`, `m30_door`, `m30_shape`, `m31_arms`, `m31_shape`, `m31_wire` -- in `archive/Topology/`, see `archive/ARCHIVE_INDEX.md` "Mission 32" |
| the committed anchor file | `data/placement_anchors_m34.npz` (616 KB, 320 cells x 2 groupings) -- the fragment anchors the shipped door reads; exempted from `.gitignore` on purpose, because the record does not carry them and a fresh checkout would rebuild 320 graphs |
| the committed record file | `data/placement_records_m32.npz` (38.03 MB, v30, graded columns float32) -- exempted from `.gitignore` on purpose; `tests/test_m33_records.py` fails if it is not in git or stops reproducing the door |
| result files cited by the README / the reports | `m12_perf_baseline.json`, `m20_splits.json`, `m22_*.json`, `m23_*.json`, `m23_read_rows.jsonl`, `m23_read_pairs.jsonl`, MISSION14..23 `.md` |

| M34's archived one-offs | none -- M34 deleted nothing and archived nothing |

## 4. The rule that decides the archive

> A `Topology/` file stays if it is (a) the legacy parity check or a module that check imports,
> (b) the item-4 verification or a module it imports, (c) a report-producing harness of M20-M23
> plus its imports, or (d) read/written by a kept test.  Everything else moves to `archive/`
> with `git mv` -- nothing is deleted, and `archive/ARCHIVE_INDEX.md` says which mission each file
> served and where its result is reported.

Applied mechanically: the import closure of the four roots above (parsed with `ast`, resolved
against the tree) is the keep set -- **27 modules**; the other 201 `Topology/*.py` files move.
`parameters/_text.py` is NOT touched by any of this: every legacy `PLACEMENT_*` flag stays, because
the front-end switch digest and the M14 switch-digest test both name them.
