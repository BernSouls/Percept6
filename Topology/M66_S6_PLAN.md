# M66 STAGE 6 PLAN — LEARNED FEATURE EVIDENCE (LAYER 1) + LIVE CONFUSER-RELATIVE COHORT (LAYER 2)

Branch `arena/2d9c01ff-percept6`. Base: Stage 5 complete (`Topology/M65_S5_CONFIRM_REPORT.md`).
**SPEC ONLY.** This file is the persisted Stage 6 specification; nothing below is implemented or
launched until it is reviewed and accepted. Every Stage 6 switch is default **OFF**, so Stage 5
and Stage 4 stay bit-identical until a switch is turned on.

Settled architecture (unchanged, MANDATORY): Phase 2R ON + `MATERIAL_CLIQUE_KNN_K=6` +
`MATCH_SEGREGATED_CHANNELS=True` + `MATCH_CHANNEL_DENSE_FIELD=True` + `MATCH_MULTIVIEW=True`
over the joined graph, with the Stage 5 settled switches (`Topology/m65_s5_frozen.json`):
`MATCH_S5_SWAP_BUDGET_SHARE=0.10`, `MATCH_S5_CHANNEL_RELIABILITY=True` (ALPHA 0.5, FLOOR 0.05),
`MATCH_COHORT_CONTRAST=False` (deferred cleanly to Stage 6 for a fair live trial).

Hard rules (same as Stage 5):
- Do NOT modify early-vision lenses (`perception/`, `lenses/`); matcher engineering only.
- `dynamics/settle.py` stays dormant; `consolidator.py` stays retired (`Topology/guard.py`).
- Any score-changing change recalibrates a SEPARATE `matching/channel_null_profile_s6.json`
  (never rewriting Stage 4's or Stage 5's frozen profiles).
- All Stage 6 switches default OFF. Stage 5 & Stage 4 default paths stay bit-identical
  (pinned by unit tests + the probe-pair equality).
- Commit and push every milestone.

---

## 0 — THE ZERO-LEAKAGE FIT PROTOCOL (applies to every learned quantity in Stage 6)

The 64 ETH-80 objects per the split in `Topology/m61_split.json` (`dev` = 32: `*/1,2,3,4`;
`confirm` = 32: `*/5,6,7,8,9,10`; `reserved` = the 16 objects in
`Topology/m58_null_reserved.json`):

| pool | objects | use in Stage 6 |
|---|---|---|
| **res16** (reserved reference, `m58_null_reserved.json`: apple/6,8; car/5,7; cow/6,10; cup/5,8; dog/9,10; horse/5,6; pear/5,6; tomato/7,10) | 16 | **STRICTLY OFF-LIMITS for fitting.** Used ONLY for the dedicated chance calibration `matching/channel_null_profile_s6.json` (`--verify` 1e-9). Zero weights/tolerances learned on res16. |
| **conf16** (CONFIRM queries, `m64_stage4_confirm.json`: apple/5,10; car/6,10; cow/5,7; cup/6,10; dog/5,6; horse/7,10; pear/7,10; tomato/5,6) | 16 | **100 % UNTOUCHED** — no reading, no fitting, no ablation, no threshold selection. One look only after the Stage 6 freeze. |
| **dev16** (`*/1,2`: apple/1,2; car/1,2; … tomato/1,2) | 16 | **EVAL ONLY** — the DEV gate (192 single-view pairs, 64×4 MV pairs) that reports a Stage 6 arm. Never a fit pool. |
| **FIT pool** (the 32 non-query, non-reserved objects: `*/3,4,7,8,9` subset) | 32 | **the ONLY pool any Stage 6 weight / tolerance is learned from** |

**FIT pool in detail (32 objects, verified from the split + confirm artifact):**
`apple/3,4,7,9; car/3,4,8,9; cow/3,4,8,9; cup/3,4,7,9; dog/3,4,7,8; horse/3,4,8,9; pear/3,4,8,9;
tomato/3,4,8,9` (4 per class).

**Leakage audit of the FIT pool (mandatory before any fit; repeat in the Stage 6 fit tool):**
- **17 of the 32** appear as IMPOSTOR candidates in `Topology/m64_stage4_confirm.json`:
  apple/4,7,9; car/4,8,9; cow/4,8,9; cup/7; dog/7; horse/4,9; pear/3,8,9; tomato/8.
  **15 are untouched** by CONFIRM: apple/3; car/3; cow/3; cup/3,4,9; dog/3,4,8; horse/3,8;
  pear/4; tomato/3,4,9.
  → A Stage 6 fit MUST NOT read any stored CONFIRM score for those 17; the fit uses fixtures
  built from the FIT objects' own images (FIT query view × FIT stored views), never the
  `m64_stage4_confirm.json` rows. Where a FIT-vs-FIT pair's (query, view) or (cand, view)
  image happens to coincide with a CONFIRM query image, the fitting must not condition on any
  CONFIRM label (it never does: FIT labels come from the FIT design, not the CONFIRM rows).
- **No target leakage from `conf_c` impostor IDs:** the FIT fixture's candidate identities are
  FIT objects only; no CONFIRM query/object identity, shortlist score, or label enters the
  feature/count tables. The fit tool writes a machine-checkable leakage manifest:
  `{"query_objects": FIT-only, "cand_objects": FIT-only, "touched_split": "dev+fit",
    "res16_used_for_fit": false, "conf16_used_for_fit": false}` and refuses to run if any
  `query`/`cand` object is in res16 or conf16 or dev16.
- **DEV validation rule:** any learned weight/tolerance is validated on dev16 (the Stage 5
  DEV protocol, `work/tools/m65_s5_dev.py`), and for any shared DEV+FIT ablation (e.g. a
  weight also evaluated on a pair both pools touch) use **Leave-One-Object-Out (LOO)**: the
  held-out object's identity is removed from the fit counts before its DEV score is read. The
  fit tool reports the LOO-corrected DEV number beside the raw DEV number.

---

## 1 — LAYER 1 (inside each channel): LEARNED FEATURE EVIDENCE

### 1.1 Audit facts (why Layer 1 exists — all read from the current code)

1. `matching/channel_graphs.py::_node_grid` computes the raw node-similarity grid with
   `signature_similarity_matrix(ga, gb, _sig_similarity)` — **it bypasses per-node/per-axis
   tolerances**; every node class shares the one kernel similarity `_sig_similarity`
   (`memory/cores.py`, `TypedSignature.similarity`), with the class gate
   `grid *= (ia[:,None]==ib[None,:])` and the optional COLOUR `_colour_patch`.
2. `align_channel` builds the chance-corrected grid `cc = OBJ.corrected_grid(grid, ka, kb,
   node_chance)` — **unweighted** — and passes `EdgeParams.confidence` as the only edge weight
   (`memoized_edge_pair_credit` → `J.edge_pair_credit(..., edge_weight_fn=_align_edge_weight)`,
   which reads `getattr(ep, "confidence", 1.0)`). The alignment objective is
   `global_consistency_alignment` (`matching/alignment.py`) on `cc`, with `unmatched_cost`,
   `systematicity_weight`, `rounds`, `max_pair_evals`.
3. `channel_score` sums **unweighted node credit** (`1.0` per matched node: `node_credit += val`,
   `node_credit/len(na)`, `node_credit/len(nb)`) plus **edge coverage**
   (`OBJ.edge_coverage(e_credit, mass_a, mass_b)`); the pre-clip read is the same arithmetic
   without the clip.
4. **Unused data already on the objects:** `Subgraph.node_weights` (`core/graph_types.py`) is
   never read by the channel aligner; `PopAxis.sigma_bins` / `PopAxis.weight`
   (`core/population.py`) are not read per node by the channel aligner either.

So today every node in a channel contributes the same 1.0 credit and the same kernel sigma,
and no relation type / geometry / motif carries a learned weight. Layer 1 learns those from
FIT.

### 1.2 Design: `FeatureEvidenceProfile` + `FeatureWeightScorer`

A new module `matching/feature_evidence.py` (pure functions, no I/O in the hot path; profile
loaded once and cached like `load_channel_null_profile`):

```
FeatureEvidenceProfile  (serializable JSON, schema "m66-feature-evidence-v1")
  schema, learned_on ("fit32"), fit_manifest (leakage record), fit_object_ids
  similarity:  per signature class -> per slot/axis -> tau (tolerance scale)
               per class -> per axis list of (axis_name, w_axis)
  weights:     w_node per node class (and per channel), w_edge per edge type,
               w_place per place relation type, w_motif per motif key,
               w_continuity (temporal/ordering continuity factor)
  provenance:  counts behind every term (n_pos, n_neg), LLR, Wilson LCB, clamped weight

FeatureWeightScorer  (applies a profile to raw quantities WITHOUT collapsing them)
  raw_distance(class, slot, a, b)     -> raw |a-b| (circular-aware)          [measurement]
  similarity(raw, tau)                -> exp(-(d/tau)^2) or kernel with learned tau  [tolerance]
  node_weight(class, channel)         -> w_node in [w_floor, w_max]          [weight]
  edge_weight(edge_type)              -> w_edge
  place_weight(relation_type)         -> w_place
  motif_weight(key)                   -> w_motif
  continuity(ordering_pair)           -> w_continuity
```

**The three quantities are kept separate** — this is the whole point of the module:
- **raw distance** is the un-modified measurement (never learned);
- **tolerance** `tau` is the learned width of a slot/axis/relation match — a learned `tau`
  widens/narrows WHICH distances count as a match;
- **weight** `w` is the learned per-term contribution to the objective / score.

### 1.2.A Learned variable similarity (tolerances)

- Per **signature class** (`TypedSignature.class_`) and per **slot / population axis**
  (`PopAxis.name`, e.g. quantized slots and population axes) learn a tolerance scale
  `tau[class][slot_or_axis]` — a multiplicative widening of the kernel sigma, replacing the
  single global kernel sigma per class.
- Per **motif / edge / geometry relation** (e.g. `TEXTURE_BOUNDARY_EDGE`, `BORDER_OWNERSHIP_EDGE`,
  native k-NN edges, SOURCE_FRAME_PLACEMENT relations, the distance/angle/orientation
  geometry fields) learn a relation tolerance `tau_rel[relation]` for the relation feature
  distance.
- **Sampling population (mandatory — Phase 2 fit-tool audit, fix 1):** `tau` is fit on
  cell deviances of ALIGNED same-class node pairs only — kept mapping cells with
  `grid > 0`, plus the per-row best same-class `grid > 0` cell for rows the matcher
  left unmatched. `grid == 0` cells (deviance clamp 26.28) are NEVER sampled: the
  original Cartesian `|A_c| × |B_c|` dump mixed ~97% unrelated cross-pairs into the
  positives and drowned true viewpoint variation.
- **Anti-collapse rule (mandatory):** a learned `tau` is accepted **only if the FIT
  positive − impostor separation strictly increases** at that `tau` vs the current kernel
  (paired comparison on the FIT fixture; a widening that flattens every pair — makes
  everything similar — is rejected). The fit records, per slot/relation, the separation at
  the current sigma and at the learned tau; `tau` is clamped to a declared band
  `[tau_min, tau_max]` (e.g. 0.5×–3× the kernel's current sigma) so no single slot can
  collapse the grid.

### 1.2.B Learned multi-level weights

- **Node level:** `w_node[class][channel]` — how much a matched node of a class contributes
  to the node term (today all 1.0). Also consumes `Subgraph.node_weights` when present
  (fallback contract: empty dict → 1.0; non-empty, missing key → 0.0, per its docstring) and
  `PopAxis.weight` per axis.
- **Edge / place level:** `w_edge[edge_type]`, `w_place[place_relation_type]` — the
  contribution of an edge/place credit to the edge term (today `EdgeParams.confidence` only).
- **Motif level:** `w_motif[key]` over **2–4 node connected batches** (small connected
  subgraphs: a node pair with its shared relation, a 3-node path/star, up to 4-node
  connected motifs in the channel subgraph) — a matched motif carries `w_motif[key]` per
  occurrence in the score.
- **Continuity level:** `w_continuity` for ordering/continuity features (view/ordering pairs).
- **Weight estimation (Jeffreys LLR + Wilson, THREE-way gate — amended by the Phase 2
  fit-tool audit; the original two-way "else floor" rule is withdrawn):**
  for each feature family key `k` count over the FIT fixture its positive count `pos_k`,
  negative count `neg_k`, `n_pos`, `n_neg` and compute
  `LLR = memory/distributions.py::_llr_from_counts(pos_k, neg_k, n_pos, n_neg)` (Jeffreys-
  smoothed log-likelihood ratio) and the two Wilson rules (z = 1.645 conventional, never
  swept): `_lcb_beats_chance` (LCB positive) and its mirror `_ucb_below_chance`
  (UCB below chance — significant impostor skew). The gate is:
  (a) LCB beats chance → `exp(LLR)` clamped to `[w_floor, w_max]` (positive evidence);
  (b) UCB below chance (enough support on both sides) → `exp(LLR) < 1`, floored at
  `w_floor` — ONLY genuinely impostor-skewed learned entries may sit below 1.0;
  (c) otherwise → **neutral 1.0**: a ubiquitous non-discriminative class (truth and
  impostor rates both ≈ 1.0) or a sparse key is absence of evidence, not evidence of
  harm. The old rule clamped (c) to the floor, which collapsed single-class channels
  to 0.05 and dragged `edge_weight`'s geometric mean to ~0.06 over neutral/unseen
  motif factors; `missing_weight_default` (unseen key) is neutral 1.0 for the same
  reason. `w_node` is fit at BOTH levels — `pattern_key` entries (declared minimum
  support `MIN_NODE_PATTERN_SUPPORT = 10` kept-node occurrences; rarer patterns stay
  unlearned → neutral) and broad class entries. `w_place` / `w_continuity` are
  **neutral by absence** (not fitted — the fixture counts edge types, not per-relation
  geometry keys; fitting them is a declared follow-up, never a silent floor). All
  learned weights are **clamped to `[w_floor, w_max]`** (declared constants — e.g.
  `w_floor = 0.05`, `w_max = 3.0` — never chosen on DEV/CONFIRM; `w_max` prevents any
  single family from dominating, `w_floor` prevents a family from being zeroed by a
  small FIT count). The profile stores the raw counts so any weight can be recomputed.

### 1.2.C Where the profile must be wired (BOTH sides — non-negotiable)

A profile is INERT unless it reaches **both** the alignment objective AND the score:

1. **Alignment objective:** `_node_grid` (learned per-slot similarity `tau` in place of the
   pure kernel; learned `w_node` applied per class/channel), `align_channel` (learned
   `w_edge` / `w_place` through the edge-weight function, `w_motif` through the edge/motif
   similarity, `w_continuity` through the continuity term), and the call into
   `global_consistency_alignment` (`matching/alignment.py`) — the corrected grid handed in
   must carry the learned tolerances/weights.
2. **`channel_score`:** the node-credit sum, the edge-coverage term, and the pre-clip read
   must use the SAME learned weights (`w_node`, `w_edge`/`w_place`, `w_motif`,
   `w_continuity`), so the score the harness reads is the score the aligner optimised.
   (Today: unweighted node credit 1.0/node + edge coverage.)

**Off-by-default guarantee:** with the Stage 6 switch OFF, `_node_grid` / `align_channel` /
`channel_score` / `global_consistency_alignment` execute exactly the current path (bit-identity
tested against the Stage 5 probe pair and the Stage 5 DEV rows).

### 1.3 Stage 6 chance recalibration

Any Layer 1 switch changes the channel scores the nulls are means of, so it gets a **dedicated**
`matching/channel_null_profile_s6.json` calibrated on **res16 only** (`work/tools/m64_channel_null.py`
style, `--verify` 1e-9), with **zero weights/tolerances learned on res16** (the null is a
chance calibration of the *frozen* learned profile, not a fit). Stage 4's
`matching/channel_null_profile.json` and Stage 5's `matching/channel_null_profile_s5.json` are
never rewritten. `channel_null_profile_path()` gets a Stage 6 branch (S6 switch on → S6 profile;
missing file → `FileNotFoundError`, never silently reuse lower-stage nulls).

---

## 2 — LAYER 2: LIVE CONFUSER-RELATIVE COHORT + `_swap_cap` CLEANUP + PRUNING

### 2.1 Live confuser-relative COHORT

**Why deferred from Stage 5 (record honestly, do NOT call it disproven):** the Stage 5 DEV
cohort re-score was neutral (same DEV 0.9028 / 0.7917 at gate 0.10/floor 0.05 and gate
0.25/floor 0.20; MV best-of-4 0.9375 / 0.9375). Its causes are artefacts of the wiring:
1. multiplying `r_c` into `utilities[c]` (which is `positive_evidence ** 1.5` under the Stage 4
   fusion) compressed SURFACE utilities (median 0.0391, p90 0.0816 across the 192 DEV rows in
   `Topology/m65_s5_dev.json`) below the 0.10 `signal_gate`, zeroing SURFACE's cohort spread;
2. `_cohort_rescore_mv` ran the cohort re-score per single view, not object-level
   `multiview_cohort_score`.

**Stage 6 design (live, not analytical):**
- Decouple the cohort-weight spread from reliability-compressed `ev^1.5`: the cohort reads the
  **un-shrunk** `positive_evidence(s_c, mu_c)` (and/or a recalibrated gate computed from the
  raw positive evidence distribution, never a gate below the compressed median) so a channel
  with real confuser-relative spread is not gated out.
- Run the cohort **live** alongside reliability (not as a stored-row re-score): the query's
  candidates form one cohort, `cohort_weights` produces one weight vector `w_tilde(Q)` per
  query, and every candidate is re-fused under it.
- **Object level:** run `multiview_cohort_score` (`matching/channel_graphs.py`) over the chosen
  best-view records `{(G_i, v*(G_i))}` — one cohort vector per query object at the object
  level (NOT per view).
- Keep the existing channel priors, the cross-channel spatial binding (`bridge_kappa`,
  `MATCH_CHANNEL_BINDING`/`_WEIGHT`) and reliability side by side; cohort is a tie-breaker
  layered on the fused score, gated by `MATCH_COHORT_SIGNAL_GATE` / `MATCH_COHORT_SHRINK_FLOOR`
  (defaults untouched; Stage 6 uses its own explicit values written in the Stage 6 freeze).
- New Stage 6 switch (default OFF) so `MATCH_COHORT_CONTRAST` stays Stage 4/5-compatible; a
  fair **live** DEV trial is the acceptance gate before any CONFIRM look.

### 2.2 `_swap_cap` cleanup (dedicated `swap_evals` counter)

Today `_swap_cap` (`matching/alignment.py::_swap_pass`) checks the **global cumulative
`pair_evals`** against `int(max_pair_evals * share)` — so a `pair_evals` already spent in the
seed / earlier rounds eats the swap-pass share. Stage 6 adds a **dedicated `swap_evals`
counter** under a Stage 6 switch (default OFF; the Stage 5 `_swap_cap` cumulative check is left
untouched), charging only the swap pass's own evaluations against `share * max_pair_evals`.
With the switch ON, re-sweep the share `0.05 .. 0.50` on DEV (a declared grid; report the
whole curve, not a cherry-picked point). Stage 5's `MATCH_S5_SWAP_BUDGET_SHARE=0.10` and its
cumulative `pair_evals` check stay exactly as frozen (the Stage 6 counter is a separate switch,
default OFF).

### 2.3 Coarse-to-fine candidate / view pruning

Cheap COLOUR / seed cues (e.g. colour-histogram or seed similarity) prune the candidate list
and/or the view list BEFORE the expensive per-channel alignment — under a Stage 6 switch
(default OFF), with the pruning rule ≤ a declared top-k / threshold grid, DEV-only selection,
and a report of the speedup beside any score change (speed is a win only if the score holds).

---

## 3 — SWITCHES, ACCEPTANCE, DELIVERABLES

All Stage 6 switches default **OFF** in `parameters/_text.py`; none alters the Stage 5 / Stage 4
default paths. Named candidates (final names fixed at implementation, all OFF):

```
MATCH_S6_FEATURE_EVIDENCE       (Layer 1 learned tolerances + weights; needs profile path)
MATCH_S6_FEATURE_PROFILE        (path pointer, not a measurement switch)
MATCH_S6_COHORT_LIVE             (Layer 2 live object-level confuser-relative cohort)
MATCH_S6_COHORT_RAW_EVIDENCE     (cohort spread from un-shrunk positive_evidence)
MATCH_S6_SWAP_COUNTER            (dedicated swap_evals counter; leaves Stage 5 _swap_cap as-is)
MATCH_S6_PRUNE                   (coarse-to-fine candidate/view pruning)
```

**Acceptance (DEV only, before any CONFIRM):**
- Layer 1 arm: DEV 3-bin AUC/top-1 and MV best-of-4 vs the Stage 5 baselines (DEV 0.9028 /
  0.7917; MV best-of-4 0.9375 / 0.9375); report the LOO-corrected DEV number for any shared
  DEV+FIT ablation.
- Layer 2 arm: live cohort DEV trial vs the same baselines, with the gated-out fraction and
  the spread reported (must not repeat the Stage 5 compression artefact).
- `_swap_cap` re-sweep curve and pruning speedup/score table.
- Unit tests pinning: (a) all Stage 6 switches OFF → bit-identical to Stage 5 (probe pair
  numbers + DEV rows); (b) `FeatureWeightScorer` keeps raw distance / tolerance / weight
  separate; (c) anti-collapse rejection; (d) Jeffreys LLR + Wilson LCB weight clamp
  `[w_floor, w_max]`; (e) dedicated `swap_evals` counts only swap-pass evaluations.
- A new S6 chance profile calibrated on res16 with `--verify` 1e-9 (zero weights/tolerances
  learned on res16).

**Deliverables when the plan is executed (after review):**
`matching/feature_evidence.py` + `matching/channel_null_profile_s6.json` + the Stage 6 fit
tool (`work/tools/m66_s6_fit.py`, writing the FIT leakage manifest) + Stage 6 DEV harness +
`Topology/m66_s6_frozen.json` + `Topology/M66_S6_DEV_REPORT.md`; then (only if DEV passes) the
CONFIRM ONCE protocol (`work/tools/m66_s6_confirm.py`) and `Topology/M66_S6_CONFIRM_REPORT.md`.

**Zero-leakage invariants (checked by the fit tool and re-checked at report time):**
res16 used for chance calibration ONLY; conf16 100 % untouched until the Stage 6 freeze; every
learned weight/tolerance from the FIT 32 (17 already seen as CONFIRM impostors, 15 untouched);
no target leakage from `conf_c` impostor IDs; DEV-only for evaluation with LOO where shared.

---

## 4 — IMPLEMENTATION AUDIT UPDATE (post-plan execution notes; no fitting/calibration performed)

The following corrections were completed before any FIT or null calibration:

- Pattern tolerance lookup now checks a learned pattern entry from **either endpoint** of a
  same-class node pair before falling back to the broad class entry. The previous `pat_a ==
  pat_b` guard was wrong because differing quantized signatures are precisely where a learned
  tolerance must act. Regression: `tests/test_m66_feature_evidence.py::
  test_nonidentical_quantized_pattern_uses_pattern_tau_in_node_grid`.
- `w_node` resolves pattern-specific keys before broad signature-class keys in both
  `align_channel` and `channel_score`. The node pair weight is `min(wA,wB)` on a FIXED 1.0
  reference — **no `max(A,B)` normalization** (audit C8/B1: one 3.0 outlier weight in B must
  not shrink every normal 1.0 node of A). The factor is a pure function of the pair's own
  weights, so it is comparable across candidates; `mass_a`/`mass_b` ARE the weighted divisors
  (`math.fsum` of the side's node weights, A8), keeping `systematicity_weight` a convex blend
  on one scale and `unmatched_cost` aligned with the matrix the aligner gates (B2: the derived
  price reads the weighted corrected cells under S6; the shipped raw arithmetic is preserved
  bit-identically when S6 is off).
- `w_edge`, `w_place`, `w_motif` (connected endpoint motifs of size 2–4), and `w_continuity`
  now feed both the alignment's weighted relation agreement and channel-score edge credit/mass.
  Edge families combine with a bounded geometric mean (A7 dedup of `(family, key)`); per-graph
  `edge_weight_fn`/`edge_weight_fn_b` dispatch so the B-side walk reads GRAPH B's weights at
  B's ids (A2/A3 — the old single fn was hard-bound to `sub_a`); numerators take the same
  `min(wA,wB)` pair rule the grid was scaled by; `edge_scale=1.0` and the edge mass is the
  actual sum of pair edge weights (the reported divisor). Tests assert weighted score remains
  in [0,1] and the pre-clip uses the same weighted masses (B3: symmetric gating documented
  and pinned — weights scale positive AND negative evidence in both the clipped score and
  the preclip).
- Profile loading rejects any fit object outside the declared FIT32 whitelist, rejects
  res16/conf16 fit flags, and rejects learned weights/tolerances outside the declared clamps.
  All Stage 6 switches remain OFF; `MATCH_CHANNEL_DENSE_FIELD=True` is unchanged.
- Dedicated swap counter corrected after the first sweep showed identical results at all shares:
  S6 now counts relational pair evaluations *inside* `_swap_delta` (not one per candidate),
  aborts an unfinished swap atomically when the share cap is met, and leaves Stage 5's
  cumulative `pair_evals` path unchanged when S6 is OFF. `Alignment.swap_evals` is exported to
  the Stage 6 probe artifacts.

### 4.1 Corrected fast swap-share sweep (16 rows; four N-bin queries)

The first sweep (`m66_s6_swap_probe_summary.json`) was diagnostic only: shares all tied because
candidate-count accounting did not reserve relation-evaluation budget. It is superseded by the
corrected, per-relation-evaluation sweep in `Topology/m66_s6_swap_probe_v2.json` and its summary
`Topology/m66_s6_swap_probe_summary_v2.json`:

| S6 share | AUC / top-1 (16 rows; 4 queries) | budget-exhausted B/C/S/St | swap-evals B/C/S/St |
|---:|---:|---:|---:|
| 0.05 | .9167 / .75 | 0/16 each | 160,000 / 154,654 / 160,000 / 160,000 |
| 0.10 | .9167 / .75 | 0/16 each | 320,000 / 294,353 / 320,000 / 320,000 |
| 0.20 | .9167 / .75 | 0/16 each | 640,000 / 486,243 / 640,000 / 634,279 |
| 0.35 | .9167 / .75 | 0/16 each | 1,101,186 / 640,050 / 1,120,000 / 1,084,279 |
| 0.50 | .9167 / .75 | 0/16 each | 1,501,579 / 717,517 / 1,600,000 / 1,506,531 |

Stage 5's frozen 0.10 baseline on the same slice is also .9167 / .75. The old apple/1
BOUNDARY/SURFACE/STRUCTURE budget exhaustions are absent (0/16 all channels) at every corrected
share. All ranking reads tie on this small four-query slice. **0.05 is only a provisional
compute-minimal probe setting, not a frozen selection**; the first share arm ran cold and wall
time cannot be compared with later cache-warm arms. The full Stage 6 DEV/MV selection remains
pending.

### 4.2 Phase 1 audit-fix record (commits `dbe5ce8` + `a0e1453`; no fitting/calibration performed)

Every verified audit bug A1–A9, B1–B11, C1–C11, D1–D15 was fixed BEFORE any fit tool exists:

| Area | Fixed in | Status |
|---|---|---|
| A1 `_node_grid` tau/deviance guard, A4 commutative `tau_for_pair`, A6 `select_tau`, A7 `edge_weight` dedup, A9 manifest checks, B4 floor default, B10 `pattern_key` | `dbe5ce8` (`matching/feature_evidence.py`) | done + `tests/test_m66_feature_evidence.py` (16) |
| A2/A3 B-side relational weights + `min(wa,wb)` numerators, B1/B2 wiring (`edge_weight_fn_b`, `pair_weight_fn`), B8 swap counters, C1/C2 share-cap semantics + atomic abort | `a0e1453` (`matching/alignment.py`) | done + `tests/test_m66_s6_fixes.py` |
| C4–C9 grid/score/cost/masses, B5 fail-closed nulls (`MATCH_S6_PROBE_ALLOW_BASE_NULLS`, stage `m66-s6`, explicit-nulls refusal), B6 present-key raw in `cohort_refuse`, B7 LRU/lock/degree-guard/class-motif edge contexts, A8 weighted `mass_a`/`mass_b` | `a0e1453` (`matching/channel_graphs.py`) | done + tests |
| A5 raw-evidence cohort (`raw_utilities` strict, measured-entry filter, raw re-fusion) | `a0e1453` (`matching/channel_fusion.py`) | done + tests |
| B3 symmetric gating | documented + pinned (C5/B3 tests) | done (decision: weights gate positive and negative evidence in score AND preclip) |
| B9 probe headers (env→S5 profile under S6) | `0943748` | done: probes set `MATCH_S6_PROBE_ALLOW_BASE_NULLS=1` and push to `arena/d8442001-percept6` |
| D9 | this note | shipped quirk found & preserved: the S6-off branch of the derived `unmatched_cost` collects B-side **node ids** (`float(v)` over `enumerate(nb)`) instead of cell values — latent in Stage 4/5 (only reachable with `MATCH_UNMATCHED_COST_DERIVED=True`, which is OFF by default); bit-identity forbids touching it off-S6, and `tests/test_m66_s6_fixes.py::test_derived_unmatched_cost_reads_weighted_cells_under_s6` pins the shipped expression verbatim |
| D14/D15 | `a0e1453` | tests done; fitting/calibration/DEV/CONFIRM = Phase 2 |

Verification at `a0e1453`: full suite `83F/836P/100s/29E`, `comm -13` vs the pristine
`558f329` baseline failure list = **empty** (112 pre-existing names unchanged);
`tests/test_m66_s6_fixes.py` 18 passed; related suites 102 passed / 8 skipped; S6-OFF
bit-identity of the synthetic probe pair proven by stash-diff against `558f329`
(goldens in `/tmp/bitid_new.json`: grid `[[1,1,0],[1,1,0],[0,0,1]]`, mapping
`0→100,1→101,2→102`, score/preclip 1.0, masses 3/3, edge masses 2/2, fused 1.0,
direction `forward`; only diff = new `pair_evals`/`swap_rel_calls` fields).

### 4.3 Phase 2 fit-tool audit-fix record (fit PAUSED before any 384-pair result was kept)

An audit of `work/tools/m66_s6_fit.py` (written at `aed6b45`, tuple-key crash fixed at
`87366fd`) found three defects that would have corrupted `feature_evidence_s6.json`. The
fit was PAUSED, ALL row fragments discarded (the tau payload format changed), and the
fixes landed BEFORE the fit restarted:

| # | Defect | Fix | Where |
|---|---|---|---|
| 1 | tau rows dumped the full Cartesian `\|A_c\|×\|B_c\|` same-class product including `grid==0` cells (deviance clamp 26.28) — ~97% unrelated cross-pairs drowned true viewpoint variation and broke `select_tau` | sample ONLY aligned cells: kept mapping cells (same class, `grid>0`) + per-row best same-class `grid>0` for unmatched rows; `grid==0` never sampled | `pair_stats`, plan §1.2.A |
| 2 | (a) no pattern-level `w_node` (§4.2 already promised pattern-before-class resolution); (b) the two-way weight gate clamped every non-significant key to `w_floor=0.05` — ubiquitous classes (rates ≈1.0 on both sides) and sparse keys collapsed, and `missing_weight_default`'s floor sent unseen motifs through `edge_weight`'s geometric mean, dragging edges to ~0.06; (c) `w_place`/`w_continuity` silently absent | (a) fit `node_by_pattern` with `MIN_NODE_PATTERN_SUPPORT=10`; (b) THREE-way Wilson gate: positive → `exp(LLR)` in clamps; significantly impostor-skewed (`_ucb_below_chance`, Wilson mirror) → `exp(LLR)<1` floored; else NEUTRAL 1.0; `missing_weight_default` → 1.0; (c) declared neutral-by-absence in provenance | `m66_s6_fit.py`, `feature_evidence.py`, plan §1.2.B, tests updated |
| 3 | multi-hour run pushed no progress; DEV cohort gates could silently fall back to the Stage-4 defaults 0.25/0.20 | fit pushes `Topology/m66_s6_fit_progress.json` every 16 rows (small JSON only; `work/cache/` gitignored); `m66_s6_dev.py` asserts `signal_gate=0.10 / shrink_floor=0.05` on the raw-evidence distribution at startup and records them; the S6 null is calibrated under the same gates | `_checkpoint`, `.gitignore`, `require_gates()`, `m66_s6_channel_null.py` |

Smoke evidence (2-pair fragment→aggregate): no `26.28` clamp in the tau payload (max
deviance 1.65), broad taus within [0.5, 1.0], weight regimes mostly neutral with
`< 1.0` only where the Wilson UCB says impostor-skewed, ZERO broad-class floor
collapses, `json.dumps` + `from_dict` round-trip OK.

**Phase 2 status:** fit tool + audit fixes DONE (`aed6b45`, `87366fd`, this section);
B9 probe headers DONE (`0943748`); null tool written (`d3aebc8`, not yet run); DEV/MV
ablation tool written (`m66_s6_dev.py`, smoke-tested, not yet run). Remaining: finish
the 384-pair fit → commit profile + 16 LOO + manifest; calibrate
`matching/channel_null_profile_s6.json` on res16 with `--verify 1e-9`; full DEV + MV DEV
with strict LOO; verify each mechanism (`swap`, `feature_evidence`, `raw_cohort`,
`MATCH_S6_PRUNE`) against Stage 5 (DEV 0.9028/0.7917, MV 0.9375/0.9375); CONFIRM ONCE.
All `MATCH_S6_*` switches stay OFF by default.
