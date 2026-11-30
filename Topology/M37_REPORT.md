# M37 — vision-representation remediation and matcher integration

Branch `arena/c316ca3a-percept6`, from `56198ac` (the M43 report). This is the lab notebook for
M37, not a summary of intent: every number below was measured in this working tree, and every
negative is stated as a negative.

**Note on the name.** The repository already carries a `MISSION37_REPORT.md` at the root from an
earlier mission number ("finish Mission 36"). This file is the M37 of *this* mission and lives
under `Topology/` as the brief asked, so the two do not overwrite each other.

---

## 0. The workspace was rolled back, and what happened to it

The sandbox this mission started in was checked out at `b541c99` — an *earlier* lineage — with 25
modified files and a large untracked `Topology/` set. `9f9db3e`, the commit the audit cites, did
**not exist** in it (`git cat-file -t` → "Not a valid object name"), so no audit line number could
be checked against it.

What was done, in order: the entire dirty tree was preserved as a stash
(`stash@{0}: "pre-M37 workspace snapshot (older lineage, b541c99 + local edits)"`, `git stash -u`),
the branch was **fast-forwarded** to `origin/arena/c316ca3a-percept6` = `56198ac` (verified an
ancestor first: `git merge-base --is-ancestor b541c99 FETCH_HEAD`), and the ETH-80 mirror was
re-fetched (`Topology/fetch_corpus.py --fetch`; `data/ETH-80-master` is a symlink into `.cache/`,
which is not snapshotted). Nothing was deleted and nothing was force-pushed.

---

## Part 1 — the two verified critical fixes

### F1 — the colour term was a norm, not a cosine (TRUE, fixed)

`matching/placement_matcher.py`. `placement_content.features` returns the six ring means RAW
(M32: `(L/100, a/128, b/128)` per ring), and `_side_colour`'s docstring claimed a *unit* vector
while storing the raw one. Both blend sites — dense `apply_node_colour` and candidate
`rescore_rows` — then took `np.dot(ca, cb)`, which is `cos * |a| * |b|`.

Measured on three real pairs (all cells with a frame and a scale, i.e. every cell the blend can
touch):

| pair | raw norms (min/median/max) | mean dot | mean cosine | max dot | Pearson(dot, cos) | argmax changed |
|---|---|---|---|---|---|---|
| apple/4 090-022 × apple/8 090-000 | 0.071 / 0.683 / 1.309 | 0.474 | 0.774 | **1.642** | 0.588 | 617 / 621 |
| car/2 090-022 × car/4 090-090 | 0.049 / 0.806 / 1.413 | 0.537 | 0.851 | **1.979** | 0.535 | 701 / 709 |
| dog/10 090-022 × dog/6 090-180 | 0.208 / 0.686 / 1.160 | 0.559 | 0.914 | **1.624** | 0.418 | 909 / 909 |

A "similarity" of 1.98 is the proof: the term was ranking on lightness magnitude, and it changed
the best candidate for essentially every node. Fix: normalise once, in the cache
(`_side_colour` / `_legacy_node_colour`), so both storage forms read the same unit rows and the
`np.dot` at both blend sites *is* the cosine. The shipped path is untouched — the flag
`PLACEMENT_NODE_COLOUR` is off by default and the blend is not reached.

### F2 — the keypoint frame tore at the axial wrap (TRUE, fixed)

`matching/placement_edges.node_frames_keypoint` sampled the tensor angle with `_bilinear`, i.e. it
interpolated the NUMBER. `ang = 0.5*arctan2(2Jxy, Jxx-Jyy)` lives in `(-pi/2, pi/2]`, so a field
that is `+1.56` on one pixel and `-1.56` on its neighbour is one vertical orientation, and the mean
of the two numbers is `0.0` — a 90-degree error exactly where the tensor is best conditioned.
`_bilinear_axial` (already used by `frame_at`) interpolates `cos 2a, sin 2a` and halves back.
Reproduced directly on the saddle image `f = y + 0.5 x y`: plain `0.000` rad vs axial `1.571` rad at
the same sub-pixel anchor, coherence 0.997 (so the frame is accepted either way).

Footprint on the 40 cells (`Topology/m37_digest.py`, new; 46,649 frames):

| |Δθ| bucket | share |
|---|---|---|
| bit-identical | 23.87 % |
| < 1e-4 deg (atan2 round-trip) | 49.89 % |
| < 0.01 deg | 19.09 % |
| 0.01 – 1 deg | 4.76 % |
| **> 3 deg** | **2.21 %** (1,029 frames) |
| **> 10 deg** | **1.95 %** (910 frames) |

median 3e-6 deg, p99 49.4 deg, max 90.0 deg. Frames feed the payload, so five scored pairs move by
`|Δ| <= 1.8e-5` (one pair exactly 0). Two frozen pins held the old numbers bit-for-bit and were
re-baselined with the deltas written into the test (`SHIPPED` in `tests/test_m38_views.py`,
`FROZEN` in `tests/test_m42_node_rule.py`: −5.721e-6, +1.183e-6, +1.562e-6).

Tests: `tests/test_m37_fixes.py`, 7 tests, **5 fail on revert** (the two that do not are the
invariants that must hold both before and after: the node set and the non-wrap region).

---

## Part 2 — 2b completed: the three continuous populations

`core/registries.py` now declares a graded layout for the three quantities the lenses measure in
the continuous domain and had no population for:

| class | axes (slot name → axis) | why that many bins |
|---|---|---|
| `ORIENTATION` | `theta` 24 circular over `[0, pi)`, `elongation` 5, `anchor_class` 16 | the emitter's own `n_theta = 24` (axial → circular with period pi, matching `CIRCULAR_CYCLE_LENGTHS["ORIENTATION"] = {0: 24}`), `P.ORIENTATION_N_ELONG = 5`, `_anchor_class_bin` in `[0, 15]` |
| `TEXTURE` | `roughness` 10 (log), `isotropy` 10 | `_q_log_unsigned(..., max_bins=10)` and `_q_unsigned(v, 0.1, max_bins=9)` |
| `COLOR_LEGACY` | `L` 8, `a` 16, `b` 16 | the opponent triple behind the raw-RGB key, on CIELAB's own spans |

A new quantiser, `log_floor`, makes the roughness slot name the SAME bin the emitter writes
(`lenses/base._q_log_unsigned`), checked on 501 values: 0 disagreements. A linear slot would have
centred roughness 0.4 on bin 4 while the bins path writes bin 7 — exactly the drift `quantise()`
exists to forbid.

`lenses/base.py` attaches the payload at the three emitters (`_run_orientation` single-region
branch, `_run_texture`, `_run_color_legacy_rgb`), behind `PLACEMENT_GRADED_POPULATIONS`
(**off by default**). The flag is declared in `eth80_frontend._FRONTEND_SWITCHES`: without it the
ON run was served the OFF graphs (1.3 s against 15.8 s, identical similarities) — measured, not
assumed.

`structural_similarity` compares them because `TypedSignature.similarity` is population-first for a
class with registered axes; what was missing was the layout and the payload, not the comparison.

**The mission's success test**, on apple/4 090-022 against apple/8 090-000 (content top-k, k=8,
prune on):

| class | payload | best-partner similarity (mean) | nodes whose best partner > 0.8 | pairs kept by the prune | recall@8 |
|---|---|---|---|---|---|
| ORIENTATION | off | 0.972 | 100 % | 100 % | 1.000 |
| ORIENTATION | **on** | 0.956 | 95.6 % | **21.8 %** | **1.000** |
| TEXTURE | off | 0.995 | 100 % | 100 % | 1.000 |
| TEXTURE | **on** | 0.984 | 98.8 % | **6.2 %** | **1.000** |
| COLOR_LEGACY | off | 0.988 | 100 % | 100 % | 1.000 |
| COLOR_LEGACY | **on** | 0.981 | 100 % | **8.8 %** | **1.000** |

With no payload the kernel cannot rank these classes at all, so it keeps every pair — the M43/2c
state (114 of 114 colour nodes unrankable). With the payload it keeps 6–22 % of the pairs and loses
none of the best partners.

**Why it ships off.** With the payload attached the *graph* changes: every one of the 40 cells
moves its node set (+3 % nodes), because the binder groups on the graded similarity. That is a
representation change, not wiring, so it is measured here and left to its own mission. At the
default the 40-cell digest is byte-identical (0 diffs in nodes, edges, frames, dense).

Tests: `tests/test_m37_populations.py`, 9 tests, **8 fail on revert**.

---

## Part 3 — the relational term

Profiled on a real pair (cup/3 090-022 × cup/8 090-090): **251,332 relational evaluations at
24.1 µs, 6.05 s of a 12.3 s pair** — against the M43/1d profile's 274,282 × 44 µs. Four changes,
none able to move a value:

1. **`_swap_delta` inverted the whole mapping twice per candidate swap** — `rv` and `trv`, ~1,500
   entries each, on ~6,900 candidates: ~20 M dictionary inserts per pair for data the caller
   already holds. `_swap_pass` now maintains the reverse map as it accepts swaps; `trv` is that
   dict with the two swapped entries replaced. Guarded by an injectivity check once per pass —
   when the mapping is not injective, both dicts are rebuilt exactly as before.
2. **Each node's relations are built once per alignment** (image, type, outward, undirected,
   compatible classes) instead of re-read per evaluation: `_undirected_of` falls from 1.7 M calls
   to 18 k, `_compatible_classes` from 2.9 M to 22 k (`_t_junction_near_nodes` 780 k, 0.24 s).
3. **The four edge sets are re-indexed by type once per pair**, so a membership test hashes two
   integers instead of a tuple containing an Enum (10.4 M enum hashes per pair, measured).
4. **Early termination**: the value is `min(agree_u, agree_v)`, so a side that agrees on nothing
   ends the evaluation. Guarded by the all-terms-non-negative contract, which the two credits are
   checked against and which a per-term sign check enforces.

| pair | before | after (2 reps) | score |
|---|---|---|---|
| apple/4 × apple/8 | 9.66 s | **7.59 / 8.20 s** | 0.4909530015736487, unchanged |
| cup/3 × cup/8 | 14.43 s | **11.57 / 12.74 s** | 0.32280921001585655, unchanged |

**The target is only partly met, and that is the honest result.** `< 8 s` holds on the apple pair
and does not hold on the cup pair (≈12 s): the relational term is now 49 % of that pair, and the
remaining half is the assignment solve, the placement context and the LLR rescore — each of which
changes the answer if short-circuited (M43/1d already recorded that a `_quality` cache did exactly
that: 0.19436 against 0.19340).

Tests: `tests/test_m37_relational.py`, 4 tests, **3 fail on revert** (the fourth is the
index-equals-set invariant, which must hold both ways).

---

## Part 4 — the audit, finding by finding

The audit text for F6–F9 was not retained in this session's context, so those four are marked
**UNVERIFIABLE** rather than guessed at. F1–F5 were checked against the code, and F1/F2 were fixed.

| # | claim | verdict | evidence |
|---|---|---|---|
| F1 | the colour term dots raw CIELAB vectors | **TRUE — fixed** | dot reached 1.98; argmax changed for 617/621, 701/709, 909/909 nodes (Part 1) |
| F2 | `node_frames_keypoint` interpolates an axial angle linearly | **TRUE — fixed** | 0.000 rad against 1.571 rad at the same anchor; 2.2 % of frames move > 3 deg (Part 1) |
| F3 | three different "grey" definitions in the tree | **TRUE, not fixed** | `perception/filters.opponent_channels` uses BT.601 luma; `lenses/keypoints._gray` and `matching/placement_edges` use the arithmetic mean of R,G,B; `placement_content.lab` linearises. On apple1-090-022 the two greys correlate **0.992** (mean abs difference 0.050) but their gradient orientations agree within 3 deg on only **25.8 %** of pixels (median disagreement **7.7 deg**) |
| F4 | the shipped front end builds `rich=False` | **TRUE, deliberate, mitigated** | `eth80_frontend.py` line 490 and its own docstring: rich=False takes the legacy RGB path, i.e. `COLOR_LEGACY`, and skips the per-region rich signatures. Measured on one image: **0.94 s vs 12.88 s** (13.7x), same 270 regions, gabor responses 0 vs 270. The consequence the audit points at — a population-bearing class missing — is repaired in Part 2 by giving `COLOR_LEGACY` its own (L, a, b) population instead of paying 12 s a cell |
| F5 | `joint_mcs.candidate_mask` is asymmetric / leaks across classes | **NOT REPRODUCED as described** | the mask is the union of row-top-k and column-top-k over `set(cls_a) & set(cls_b)` only; a node the kernel cannot rank is never pruned; sig-less nodes form their own `None` group. Every cross-class pair stays False by construction. What the code does *not* do is rank classes with no population — which was the real defect, and is Part 2 |
| F6–F9 | — | **UNVERIFIABLE** | the finding text was lost with the earlier context; re-paste them and they will be checked the same way |

F3 is left unfixed on purpose: changing the grey moves **every** frame (25.8 % of pixels already
disagree about the gradient), which is a bigger representation change than Part 2's and needs its
own measurement, not a line inside a remediation pass.

---

## Integration and acceptance

* **40-cell digest** (`Topology/m37_digest.py`, new, flags at their shipped defaults, fresh cache):
  **40 cells, 0 diffs** in nodes, edges, frames and dense vectors against the M43 tree. Written as
  a script precisely because "byte-identical" should be checkable by someone else:
  `python -m Topology.m37_digest --out d.json` then `--compare a.json b.json`.
* **Sparse path** (`MATCH_ALIGN_SPARSE=1`): untouched (`matching/alignment.py`'s component solver
  was not edited; `tests/test_m43_sparse.py` passes).
* **Shipped prune** `MATCH_PRUNE_DENSE_TOP_M = 0` (OFF) unchanged; `tests/test_m43_prune.py`,
  `test_m43_gate.py`, `test_m43_once.py` pass.
* **Every new switch is off by default**: `PLACEMENT_GRADED_POPULATIONS=False`. F1's fix lives
  under the existing `PLACEMENT_NODE_COLOUR` (also off). F2 has no switch: it is a correctness fix
  in the shipped frame provider, which is why its footprint is measured above.
* **The shipped bundle was re-frozen**: `code_digest` 5239fe0be230 → 3dc339fdb36c, configuration
  unchanged (door `bag`, content `colour_rings`, shortlist 8) — the documented mechanism from M32
  (`refreeze_from_current`, "only `code_digest` moves"). Without it the 21 bundle-refusal failures
  that were already failing at `56198ac` stay red.
* **Suite**: **390 passed, 3 failed, 14 skipped, 4 subtests passed** (15 m 55 s).
  The three failures are `tests/test_m16_graded_keypoints.py`, which **also fail at `56198ac` before
  any M37 change** and pass in isolation: they are order-dependent, not caused here. Stated as
  such rather than papered over.
* **Same-machine caveat**: this sandbox was rebuilt for M37, so the absolute timings above are this
  machine's; the before/after pairs are measured in one process, which is what makes the ratios
  meaningful.

## What is not done

* F3 (three greys) — measured, not changed.
* F6–F9 — no text to check.
* `< 8 s` per pair — reached on one of the two measured pairs only.
* Part 2's populations ship **off**; turning them on changes every cell's node set and needs its
  own mission.
* Nothing was deleted, no weight sweep, no bin sweep, no `--freeze` of the shipped configuration.
