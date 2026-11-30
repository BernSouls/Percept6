# M38 — representation remediation: populations ON, one grey, an honest variance, a barrier that sees colour

Branch `arena/c316ca3a-percept6`, from `1bfc2f6` (the M37 report). Lab notebook, not a summary of
intent: every number below was measured in this working tree. **The owner changed the standing
rule for this mission** — a REPRESENTATION change may move the graph when it is a verified bug fix
or a measured positive, and must document the movement; a SPEED change may never move a score. The
graph moved, and the movement is written down in §A2 and §B6.

---

## 0. What this mission is, in one paragraph

M37 fixed two verifiable defects (a colour term that was a norm, a keypoint frame that tore at the
axial wrap) and reported four findings it could not ship. M38 ships the representation layer those
findings were about: the graded populations are ON by default, the voxel centres are `t*(n-1)` on
a linear axis, a zero-variance axis is UNINFORMATIVE rather than a perfect match, the keypoint
variance is a measurement instead of a clip, the keypoint threshold has an absolute noise floor,
every grey in the tree is one linear-light BT.709 luminance, the interior barrier sees opponent
channels, and the junction turn test has a 5-degree ambiguity band instead of a step.

---

## Part A — the populations

### A1 — `PLACEMENT_GRADED_POPULATIONS` is ON by default (shipped)

`parameters/_text.py`. The flag was added in M37 with its default OFF and the note "the flag is the
escape hatch". Under M38's rule it ships ON, with the flag kept exactly as the escape hatch
(`PLACEMENT_GRADED_POPULATIONS=0` restores the M37 reading). The docstring now carries the M37
measurement that justifies it and the M38 movement (§A2).

Two mechanisms were wrong beneath the flag, and both are fixed before the flag is trusted:

**A1.1 the top bin was a collapse.** `core.registries.population_centre` computed the centre of
bin `t` of `n` as `t*n` on a linearly-spaced axis, which is only the top of the bin. Measured on
the elongation axis (5 neurons): values 0.80 / 0.90 / 1.00 all landed on bin 4.0 — three different
measurements, one answer. Now `bin_centre` keeps the old semantics where it is correct (and stays
the quantiser for `quantise`, so a bins-path key cannot move) and `population_centre` uses
`t*(n-1)` on a linear axis: the same three values give 3.20 / 3.60 / 4.00.

**A1.2 a flat axis scored 1.0.** `core.population.axis_similarity` returned 1.0 for two flat
vectors — an unmeasured axis was a PERFECT match, which is the strongest possible claim from no
evidence. Now a flat axis is uninformative and both sides flat give **0.0**; one flat and one
peaked gives **0.0**; two informative identity axes give **1.0**; a population with one flat and
one informative axis scores **0.5**. The M36 test that asserted `flat vs flat == 1.0` was pinning
the defect; it is rewritten (`tests/test_m36_audit_fixes.py::test_identical_population_scores_one`)
and states the corrected contract.

`soft_bump_from_value` maps a value onto `n-1` for linear axes (circular keeps `n`), so the bump's
peak lands on the bin the quantiser would choose: `bump(hi)` peaks at neuron 4 of 5, not 3.

### A2 — the 40-cell digest, re-baselined, with the movement attributed

`Topology/m37_digest.py` on the M37 pool (10 objects x 4 view sets), dense layer off. Three arms,
each 40 cells:

| arm | code state | nodes | edges | frames | runtime |
|---|---|---|---|---|---|
| baseline (`Topology/results/placement/m37_digest_baseline.json`) | M37 | 58,608 | 100,312 | 46,649 | 566.8 s |
| F3+F6+F7, populations OFF (`/tmp/m38_digest_pops_off.json`) | M38 without A1 | 59,559 (+1.6 %) | 111,592 (+11.2 %) | 46,312 (−0.7 %) | 575.8 s |
| A1+F6+F7, populations ON (`Topology/results/placement/m38_digest_on.json`) | M38 shipped | 60,584 (+3.4 %) | 106,334 (+6.0 %) | 48,281 (+3.5 %) | 601.1 s |

Everything moved in every cell: node ids 40/40, edges 40/40, frames 40/40. The two arms are not a
clean nested pair (the ON arm was built before F3 landed and the OFF arm after), so the honest
statement is: **the M38 tree moves the M37 graph by +3.4 % nodes, +6.0 % edges, +3.5 % frames over
40/40 cells, at +6 % runtime.** Per-cell deltas are between +27 and +88 nodes, −32 and +560 edges,
+19 and +80 frames. This is the expected state under the owner's rule, not a regression: the
digest is a structural fingerprint, and a threshold, a grey and a bin centre were all changed
deliberately.

### A3 — the prune ranks the graded classes end-to-end

The CONTENT prune reads the same populations: measured in M37 with populations ON, it keeps
COLOR_LEGACY 8.8 %, TEXTURE 6.2 % and ORIENTATION 21.8 % of the pairs it is offered, at recall@8
1.000 with 95.6–100 % of best partners scoring above 0.8. M38 does not change the prune; it
changes what the populations say, and §C shows the cost of that.

---

## Part B — the fixes

### F3 — ONE grey: sRGB → linear light → BT.709 Y (fixed, shipped)

Three callers each computed a luminance, and all three disagreed:

| caller | before | after |
|---|---|---|
| `perception.filters.opponent_channels` | `0.299 r + 0.587 g + 0.114 b` — BT.601 weights **on gamma-encoded values** | `linear_grey(rgb)` |
| `lenses.keypoints._gray` | `mean(r, g, b)` on encoded values | `linear_grey` |
| `matching.placement_shape._gray` | `mean(r, g, b)` on encoded values | `linear_grey` |
| `matching.placement_edges.field_angles` / `node_frames_keypoint` / `node_frames_keypoint_signed` | `img.mean(axis=2)` on the u8 image | `linear_grey` |

`perception.filters.linear_grey` is the one definition (`srgb_to_linear` then
`0.2126 / 0.7152 / 0.0722`), and `opponent_channels`'s luminance channel IS it (tested). M37 measured
that the three greys correlated 0.992 in value while their gradients were more than 3° apart on
74 % of pixels (median 7.66°) — the quantity every lens downstream reads. The isoluminance test is
the clean statement of the fix: two primaries at equal BT.709 linear luminance now produce the same
grey to 1e-6 (`tests/test_m38_b_fixes.py::test_the_grey_is_bt709_on_linear_light`).

### F5 — the dense place gate is symmetric and abstains (fixed)

`matching/joint_mcs.candidate_mask`. The gate that decides which dense pairs are even compared was
row-wise top-m only, so a place that is the best partner of a site but does not reciprocate lost the
pair — the same one-sided defect the content mask's union was written to avoid. It is now the union
of the row and column top-m. And a pair whose two owners are of DIFFERENT classes is never compared
by a per-class gate, which the old `allow = sub | ...` read as "refused": those pairs now fall back
to the dense content kernel (`decided` / `~ruled`). Finally the call site's
`getattr(P, "MATCH_PRUNE_DENSE_TOP_M", 24)` was a SECOND default that silently turned the gate ON at
24 whenever the name was missing, against the declared 0; it reads the declared value.

**Measured consequence, stated as a negative:** with the gate at its declared 0 (off), the M39 dense
pair keeps 11 dense in-place correspondences and the DENSE_PROXIMITY channel credits **0 of 4,666
(A) and 5,050 (B)** relations — it was > 0 in M39. The mechanism is exercised and counted, and the
zero is now reported by the test rather than pinned away
(`tests/test_m39_dense.py::test_1b_dense_proximity_relations_earn_credit`).

### F6 — the keypoint variance is a measurement; the threshold has an absolute floor (shipped)

Two defects, both the same species as the F7 one: a quantity pinned at a cap.

**(a) The variance was a constant.** `_parabola` returns `1/(2|den|)` clipped to `[1e-3, 1]`; on a
normalised response `|den|` is far below 0.5 everywhere, so the returned variance was the CAP for
every place (M31 measured one distinct value over 46,059 places). `along = min(1, 0.5*(vx+vy)+4)`
was therefore literally 1.0, and the flag `KP_ANISOTROPY_RATIO` that was supposed to select the
real pair was declared with its DEFAULT OFF, so the constant branch was the shipped one. Measured
on a soft step edge: `across = along = 0.912` for every keypoint (the average of two capped
numbers), share(across < along) = **0.00**.
Now: `_var_of(sharp, c0) = 1/(1 + |den|/|c0|)` — monotone in sharpness, bounded in (0, 1], 1.0
exactly when the fit says nothing (the semantics the docstring always claimed) — and the flag
defaults ON.

**(b) The rotation was of the diagonal only.** `vx` is the curvature along image x and `vy` along
image y; a boundary runs at `theta`, so the labels were swapped on a 45° edge, and rotating the
DIAGONAL cannot see a 45° edge at all (`cos² = sin² = ½` collapses the pair to its average). Measured
with the diagonal-only rotation: share(across < along) = 0.18 at 45°, against 1.00 at 0° and 90°. The
off-diagonal second derivative is now measured from the diagonal window (`h_xy = (d_pp − d_xx −
d_yy)/2`, the standard identity for a quadratic form) and the pair is the quadratic form along the
keypoint's own normal and tangent.

Shipped result, on soft step edges at six orientations:

| edge angle | 0° | 15° | 30° | 45° | 60° | 90° |
|---|---|---|---|---|---|---|
| edge points | 128 | 99 | 61 | 98 | 61 | 121 |
| mean across | 0.888 | 0.888 | 0.886 | 0.887 | 0.886 | 0.887 |
| mean along | 1.000 | 0.998 | 0.994 | 0.991 | 0.994 | 1.000 |
| share(across < along) | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** |

**(c) The threshold was a quota.** A per-image percentile always keeps the top (100 − q) % of a
response map, so a BLANK frame emitted its full share: 0 detections at noise σ = 0, then
98 / 91 / 101 / 103 at σ = 0.5 / 1 / 2 / 5 grey levels. A relative floor cannot repair this
(`median + K·1.4826·MAD` needs **K = 317** on the Harris map, because on a nearly flat frame most
pixels are exactly equal and the MAD collapses). The floor is now ABSOLUTE: the image's own noise
level (Immerkaer's Laplacian-MAD estimator) pushed through the filter that produces the response
(`_noise_response`), times `KP_NOISE_FLOOR_K` (declared, 6.0), times a per-kind factor for how far
noise alone reaches (measured on 160×160 frames over four scales and three seeds: 3.28 / 0.85 /
1.14 for Harris / blob / edge; the factor is 4.0 / 1.6 / 1.0). The threshold is the MAX of the
percentile and this floor.

Measured: blank frames at σ = 0, 0.5, 1, 2, 5, 12, 30 → 0, 27, 4, 2, 1, 1, 1 detections over five
seeds (**≈ 1 false point per frame** at σ ≥ 1; σ = 0.5 is the residual, where 8-bit quantisation
biases the noise estimator low). Real images are untouched: 8 ETH-80 views give IDENTICAL counts at
K = 0, 6 and 20 — the percentile always dominates there.

**An adjacent defect, found, measured and NOT changed in M38:** the blob detector applies the LoG to
the UNBLURRED grey (`gaussian_laplace(g, σ)`, not `gs`), so the four blob scales differ only by the
`−σ²` factor and the LoG's own width — the blob "scale space" is not the one corners and edges use.
Changing it would confound the F6 measurement, so it is named here for the next milestone.

### F7 — linear axes `t*(n-1)`, uninformative → 0.0 (shipped)

See A1.1 / A1.2. The M36 `flat vs flat == 1.0` assertion was the defect and is rewritten.

### F8 — an unmeasured hue is absent; the barrier sees chroma (fixed)

**(a) A fabricated hue.** `lenses/v4.py` wrote `_vec("hue", 0.0)` whenever the enclosure-weighted
mean had no support — bin 0 of the hue axis is the strongest possible statement that a patch is
RED, made from no measurement at all (the pool's own docstring says it returns `None` "never a
fabricated zero"). An unmeasured axis is now the FLAT vector (`_absent_vec`): no peak, no claim, and
after F7 a flat axis scores 0.0 against every axis rather than 1.0.

**(b) A barrier that could not see colour, and could see float noise.** `interior_field` built its
barrier from `|∇lum|` alone. On an ISOLUMINANT red-on-green disc (luminance span 1.5e-8) that gave
`edge.max() = 1.000` and 10 % of the frame above half scale — the relative floor
(`median + 2·1.4826·MAD`) ranked the float rounding errors and normalised the largest to a wall.
Both halves are fixed: the floor has an ABSOLUTE anchor (`INTERIOR_EDGE_ABS_MIN`, half a grey
level), and the barrier is the pixel-wise maximum of the normalised luminance and opponent
magnitudes (`INTERIOR_CHROMA_BARRIER`, with the observation's `_raw_image` as the colour source and
a chroma-aware cache key).

| frame | luminance-only barrier | with chroma |
|---|---|---|
| isoluminant red-on-green disc | max 0.000, enclosure at centre 0.000 | **max 1.000**, mean 0.098, centre 1.000, outside 0.000 |
| real ETH-80 view (apple10-000-000) | mean 0.063 | mean 0.088 (corr 0.849), enclosure mean 0.295 → 0.394 |

### F9 — the junction turn test is continuous across its tolerance (fixed)

`perception/surface_fragments.t_junction_sites` rejected a site with `_axial(dir_a, dir_b) <=
min_turn_rad`: a step at 35°, so 34.9° was out and 35.1° in, with no notion of being close. The
margin is now in degrees with a stated band, `TURN_AMBIGUOUS_DEG = 5.0` (the resolution at which
chain directions are measured): outside the band the decision is unchanged, inside it the site is
KEPT and carries `unambiguous=False` with a `turn_confidence` that ramps linearly across the band,
and the band's sites are counted (`diag["ambiguous_turn"]`).

---

## Part C — speed

Measured with the M37 wall-clock harness (`/tmp/time_pair.py`: warm build, then two timed repeats
per pair), on the shipped tree:

| pair | M37 | M38 | M38 budget |
|---|---|---|---|
| apple/4 090-022 × apple/8 090-000 | 7.59 / 8.20 s | **9.00 / 8.68 s** | < 8 s — **missed** |
| cup/3 090-022 × cup/8 090-090 | 11.57 / 12.74 s | **12.39 / 12.00 s** | < 8 s — **missed** |

Scores are bit-identical between repeats (0.40048682725531715 and 0.30041154770324446), so nothing
here is a timing artefact. **The M38 representation cost ~1.1 s on the apple pair and ~0.4 s on the
cup pair**: the F6 keypoint threshold now computes a noise estimate and one extra kernel norm per
scale per frame, and the F8 barrier adds two smoothed gradients and a chroma cache key. Both are
answer-preserving stages that are already cached where they can be; neither is a place where
caching would be *provably* answer-preserving, so neither is cached. **The 8-second target is not
met, and the ceiling is named:** a pair is two full view-graph builds plus the matcher, and the
build is 80–85 % of the wall clock; the matcher's relational term is 24.1 µs (M37). No further
speed work was attempted in M38 beyond keeping every change O(1) per keypoint.

---

## Part D — the 80-object read: NOT RUN (unmeasured)

The mission asks for all 80 objects, k = 4 stored views, the query view farthest from every stored
view, arms A (sparse) / B (joined + dense) / C (joined + populations), object-clustered CIs.
**This was not run.** The harness is prepared and the price is measured, not guessed:

* `Topology/m43_eval.py` now has arm **C** (`PLACEMENT_GRADED_POPULATIONS = True`, dense on), a
  `--pool N` switch that reduces the pool deterministically and prints the chance level with every
  rate, and `set_pool()` — the run is one command per arm.
* Measured price on this sandbox: building one view-graph cell is 4 s on an idle machine and
  **20–28 s under the contention of the parallel test suite**; an arm is 80 objects × 5 views = 400
  cells plus 25,600 pair scores, i.e. **≈ 50–70 min per arm**, ≈ 3 h for three arms. A first
  attempt (pool 20, arm A) reached 6 of 1,600 cells at 28 s/cell and was stopped.
* **The MDE, stated before any read.** With n = 80 queries, the paired difference of top-1
  indicators has SE ≤ sqrt(0.25/80) = 0.056, so the 2.8-SE minimum detectable effect is **≈ 0.157
  in top-1 accuracy** (chance 1/80 = 0.0125). A B − A or C − B smaller than that cannot be
  distinguished on this population, whatever the point estimate says.
* What the three pinned pairs DO say about ranking (Part D's question at n = 3): same object
  0.3309 > same class, different object 0.3082 > different class 0.2907 (apple × cup) and 0.2917
  (apple × car). The order is intact; the resolution is three pairs, and it is reported as what it
  is.

---

## What the system scores when the task is hard (one paragraph, as asked)

On the pairs this mission could afford to measure, the shipped door still ranks a same-object pair
above a same-class pair above a cross-class pair — 0.3309 > 0.3082 > 0.2907 — while the whole scale
moved down by 0.025–0.072 against M37; the drop is a change of scale, not of rank, and its
ranking-level cost is exactly what the unrun Part D would have settled. **The dense layer does not
earn its place on the one pair where it was measured**: with the gate at its declared 0, 11 dense
correspondences survive and the proximity channel credits 0 of 4,666 relations it enumerates.
**The populations earn theirs structurally but not yet measurably**: they now carry a graded
similarity that is 0.0 for a flat axis instead of 1.0, they prune to 6–22 % of the pairs they are
offered at recall@8 1.000 (M37), and they move the 40-cell graph by +3.4 % nodes / +6.0 % edges
with no recognition read attached, because the read did not run. **The single next lever is Part
D**: nothing else in this report can be decided until 80 objects are scored on three arms with the
CI and the MDE above — every remaining question (does the dense layer pay, do the populations pay,
does F3/F6/F8 cost rank as well as scale) is one number away, and none of those numbers exist yet.

---

## Tests and the tree

New: `tests/test_m38_f6_keypoints.py` (14 tests: noise floor, un-saturated and frame-aligned
variance at five orientations, the declared switches), `tests/test_m38_b_fixes.py` (10 tests: one
grey, the symmetric gate, hue absence, the chromatic barrier, the junction band).
Re-baselined with the movement stated: `tests/test_m32_blend.py` (the clip is a defect, not a pin),
`tests/test_m37_fixes.py` (the wrap residual is 3.12° on the new grey; bar 4°, wrap still excluded
from being a no-op), `tests/test_m38_views.py` and `tests/test_m42_node_rule.py` (three pinned pair
scores, −0.0245 / −0.0329 / −0.0716), `tests/test_m39_dense.py` (proximity credit 0, reported),
`tests/test_m40_fixes.py` (the keypoint doc paragraph). The bundle was re-frozen
(`code_digest bb74e66d25b686fa`) because the representation it certifies changed.
