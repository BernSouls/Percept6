# Stage A0 diagnosis — cat1 banking loss & white regression

HEAD `5f26031`. Probes: instrumented stride-1 unprompted traces
(`make_traces_z95` protocol, width 128) at HEAD and at `463be31c`
(F4, pre-Stage-1), plus a one-variable ablation (connected waiver
off) over the full white trace. All deltas below are stride-1/z9_5
unless labelled otherwise. Stride-2 (f1_probe/f7) numbers are never
mixed into these tables.

## 1. cat1 Z9.5_unprompted: freeze 25 -> None, bank 3 -> 0, static_matched 572 -> 0

**Provenance first:** the "old" values are from `stats.json` as
committed at `7a971dd`, which was generated at `c149511`
(Phase 3.2 era) and never regenerated until Stage 7b. They are not
7a971dd-era measurements. The flip therefore happened somewhere in
`c149511..463be31c` (143 commits), **not** in Stages 1-4:
an instrumented probe at `463be31c` (F4) is frame-for-frame
identical to HEAD on every relevant counter (`gated=False`,
belief inactive, `nfg≈0`, bank 0, provisional-only).

**Mechanism at HEAD (and F4), per-frame probe t0-29:**
- the motion split abstains / labels ~0 fg tracks on almost every
  cat1 frame (`nfg=0` on 24/30 frames; the known cat1 behaviour —
  still body rides dominant motion, residuals ~0.06px);
- top-down belief therefore never activates (`active=False`,
  `conf=0.0` every frame): activation requires `conf>=0.6` **and**
  >=16 post-keep points **and** (cf-supplied) >=16 weighted places;
- with no active belief and no caller mask, `_z4_motion_gate`
  returns no region -> every place build is ungated
  (`_z5_pm_gated=False` on all 30 probed frames);
- `freeze_anchor` is unreachable on ungated builds (`info=None`,
  `deferred=0`, `streak=0` throughout) -> attn bank stays empty;
- `matched_anchor_pairs` returns `no_bank` abstentions -> cold pool
  empty, and the static_matched witness (needs bank-matched places
  inside the warped belief) can never fire -> `static_matched=0`;
- cold start falls to the designed Commit-3 provisional path
  (render-only, never stores), which is exactly the loop HEAD shows.

**Which change flipped it:** at `c149511` belief activation was
`conf >= 0.6 and pts` (any points). The >=16-point floor
(`79ba105`, documented in-code) and the >=16 weighted-denominator
guard + decay-never-starts-activity sanitisation (`9c3744c`,
E1/D3d+) were deliberate anti-degeneracy fixes for the cat5-t9
blinds class — a scale-relative floor was explicitly considered
and rejected there. With those guards, cat1's sparse/abstaining
fg evidence can never activate a belief, so no gated build, no
freeze, no bank. Prompted cat1 still freezes at t5 because the
caller GT mask makes builds gated via the region path, bypassing
belief entirely.

**Verdict:** not a Stages 1-4 regression and not a confirmed
defect — it is the documented cost of the D3d anti-blinds floors
interacting with cat1's abstaining motion split. The earlier
Stage 7b wording "legitimately unfrozen" is superseded by this
attribution. No code change in A0 (any floor loosening would
re-admit the cat5-t9 blinds class and needs its own measured
spec). Per-frame consequence (stride-1 z9_5, HEAD scoreboard):
cat1 unprompted rows t26..t58 all popped via provisional;
all-frames mean 0.638, popped-only 0.638, coverage 8/8,
wrong-mask count 0 (identical coverage to the old board; the mean
delta vs the c149511-era board mixes protocol eras and is not a
same-code regression claim).

## 2. white Z9.5_unprompted: freeze 5 -> 16, t60 -0.0531, t115 -0.2191

Same provenance caveat: freeze=5 is the `c149511`-era value.

**Freeze delay mechanism (HEAD trace):** `freeze_anchor` is first
called at t5 (info≈117.9, no low-info/low-enc deferrals anywhere:
`deferred=0` throughout). The warm-up streak (3 consecutive gated
frames with coherent stripped-COLOUR prototypes, gate 15.0) resets
at t7 (streak 1->0) and t13 (2->0) — warm-up coherence resets, not
floor deferrals — and completes t14-t16 -> freeze at 16. Earlier
belief activation under the pre-floor rules is consistent with
the old t5 freeze.

**t115 drop localization (stride-1, HEAD):** IoU 0.4649
(mask 2575 px vs GT 5167 px; mask-only 118 px, GT-only 2710 px) —
severe *undergrowth* with high precision, not leakage. Seed
survival at t115: candidates 75, kept 71 (4 clusters;
`n_cold_kept=14`, temporal pool 48) vs t60's 126 kept.
Frontier rejections at t115: colour 5359 px, texture 6173 px,
both 2716 px, witness 1304 px; `par_frontier_vetoes=0`.
One-variable ablation with the Stage-4 connected waiver disabled
(`par_waive_connected=False`, full 121-frame trace) is
**bit-identical** at t60/t115 (IoU, mask px, kept) — the pre-growth
`_enc_deep_conn` freezing is exonerated for this regression, and
the parallax wall is not binding at t115 (0 vetoes). The drop is
seed-starved growth: few, clustered seeds -> narrow Lab prototype
-> frontier colour/texture gates exhaust. A thinner bank from the
later freeze (16 vs 5) is a plausible contributor via fewer cold
matches at t115 (`matched=93`, `fg_cold=15`), but is not isolated
by this probe; Stage C (enclosure-mass ablation) and Stage B M4
(connected-interior from kept centres) are the right vehicles.

**white:t15 enclosure mass:** HEAD stride-1 t15 total enclosure
sum = 3329.8 (mask-independent total; GT absent at t15 in z9_5).
The often-quoted 3103 -> 3306 (+6.6%) compares F1-era vs f7-era
**stride-2 capture** numbers — a different harness/frame indexing,
recorded here only to flag non-comparability (workflow rule 4).
No same-harness HEAD-vs-old mass delta is claimed in A0; Stage C
recomputes mass on a single harness.

## 3. Actions

- No production code change (no confirmed defect; both mechanisms
  trace to deliberate, documented guards).
- This doc replaces the Stage 7b "legitimately unfrozen" claim.
- Follow-ups already queued by the stage plan: Stage B M4
  (connected interior from kept-point centres), Stage C
  enclosure-mass ablation (incl. white), Stage F docs sync
  (stats metadata + findings numbers).
