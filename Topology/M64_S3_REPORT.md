# M64 STAGE 3 REPORT — SEGREGATED CHANNELS, FUSION, BRIDGE, RESERVED CHANNEL NULLS

Branch `arena/2d9c01ff-percept6` (tip `96694dd`, pushed; base `963943e`).
Every item below is backed by the committed file named. Nothing is claimed from prose
alone. The segregated-channel path is an ARM: `MATCH_SEGREGATED_CHANNELS` default OFF,
bit-identical OFF (measured, below).

## 1 — What shipped

| part | where | status |
|---|---|---|
| Strict channel partition (4 channels, disjoint, covering the 32 declared classes) | `matching/channel_graphs.py` (`CHANNELS`, `CHANNEL_CLASSES`, `channel_of`, `assert_partition`, `partition_digest`) | DONE |
| Channel subgraphs: native intra-channel edges + channel-local k-NN (`MATCH_CHANNEL_KNN_K=12`, `MATCH_CHANNEL_KNN_RADIUS_SCALES=4.0`), anchored nodes only, no fake coordinates | `matching/channel_graphs.py` (`channel_subgraphs`, `channel_frames`, `channel_knn_edges`) | DONE |
| Per-channel aligner on its own chance-corrected grid, symmetric (fwd/rev, better wins) | `matching/channel_graphs.py` (`align_channel`, `align_channel_symmetric`, `channel_score`) | DONE |
| Cross-channel binding bridge (cross-channel `BINDING_KINDS` edges never scored inside a channel; kappa mass-weighted, orientation-exact, both-empty = 1.0) | `matching/channel_graphs.py` (`CrossChannelBridge`, `bridge_for`, `bridge_kappa`) | DONE |
| Fusion: positive evidence against calibrated nulls, reliability gate, soft-OR/holder-p-mean, negative evidence deadband, cohort contrast, post-fusion multi-view best | `matching/channel_fusion.py` (`positive_evidence`, `negative_evidence`, `fuse_utilities`, `pair_score`, `cohort_weights`, `cohort_score`, `multiview_best`) + `matching/channel_graphs.py` (`fused_pair_score`, `cohort_refuse`, `multiview_pair_score`) | DONE |
| Reserved-reference channel null profile, calibrated + verified | `matching/channel_null_profile.json`; tool `work/tools/m64_channel_null.py` | DONE |
| Segregated matcher path in `joint_mcs` | `matching/joint_mcs.py` (`_segmented_channel_joint_mcs`, branch on `MATCH_SEGREGATED_CHANNELS`, `JointMCS.channel_record`) | DONE |
| Stage 3 flags, all default OFF, all `os.environ`-backed, all in `flag_digest` | `parameters/_text.py` `[M64 / STAGE 3]` block (L5487–5542) | DONE |

The four channels and their classes (`CHANNEL_CLASSES`):

- **BOUNDARY**: CONTOUR_PEAK, PEAK_CHAIN, Contour, ContourFragment, BorderOwnership,
  Boundary, BoundaryArc, Corner, CornerPoint, Junction, T, Y, L, Arrow, EndStopped,
  IllusoryContour
- **COLOUR**: Color, ColorBoundary, Onset, DENSE_FIELD_CHROMA
- **SURFACE**: Surface, SurfaceFragment, Texture, TextureBoundary, Orientation,
  OrientationPol, Polarity, DENSE_FIELD
- **STRUCTURE**: RegionShape, CurveComplex, Position, Blob

Unpartitioned (declared, never emitted on the ETH-80 path, `channel_of` → None):
EffectPresent, Keypoint, Motion, Size. The SURFACE ablations are views of one channel
(`SURFACE_NO_DENSE`, `SURFACE_NO_TB`, `SURFACE_CORE`), never channels of their own.

## 2 — Calibrated channel nulls (FINAL, committed `4956c42`)

Profile `matching/channel_null_profile.json`, schema `m64-channel-null-v1`,
view **joined** (the view the partition reads; DENSE_FIELD is a SURFACE member),
seed 20261203, 36 seeded UNRELATED pairs over the 16 M58 reserved residual objects
(EXCLUDED from the headline decision set), estimator = per-channel mean of the channel's
own symmetric aligner score `s_c` (raw_null = mean of the pre-clip `x_c`).

| channel | null | raw null | samples |
|---|---|---|---|
| BOUNDARY | 0.30158800199139946 | 0.29749701504404313 | 36 |
| COLOUR | 0.31860240670713924 | 0.31071427079888747 | 36 |
| SURFACE | 0.2156291504539231 | 0.21419543588193968 | 36 |
| STRUCTURE | 0.35186280266747727 | 0.34863506919480663 | 36 |

`uncalibrated_channels` = `[]` (4/4 calibrated). Provenance digests: `flag_digest`
b693b0c2…, `kernel_digest` a49ed22a…, `channel_kernel_digest` 7ca7b7d7… (sha256 over
`matching/channel_graphs.py` + `matching/channel_fusion.py`), `partition_digest` ==
`channel_graphs.partition_digest()`. Calibration cost: 36 pairs / 2 workers ≈ 12 min
(batch 1: 16 pairs; batch 2: 20 pairs in 713.2 s, resumable).

**VERIFY (post-hoc, fresh worker pool): `python3 work/tools/m64_channel_null.py --verify
--workers 2` → exit 0, "VERIFY: 4/4 channels agree to 1e-9; worst 0.000e+00", 36/36 pairs
"ok".** The stored nulls are reproducible from the frozen kernel.

Node-null provenance (unchanged, pre-existing contract `objective_node_null_m58_joined.json`):
7 emitted lens classes are declared UNCALIBRATED (Arrow, DENSE_FIELD_CHROMA, L, Onset,
SurfaceFragment, T, Y) plus the never-emitted EffectPresent/Keypoint/Motion/Size; a class
with null 1.0 earns ZERO chance-corrected credit by construction — documented, not a Stage 3
defect. A CHANNEL with no calibration is scored null 1.0 (zero positive evidence).

## 3 — OFF bit-identity (measured, at HEAD `96694dd`)

`MATCH_SEGREGATED_CHANNELS` default OFF. The one gate point in `joint_mcs` is a
`getattr(P, "MATCH_SEGREGATED_CHANNELS", False)` branch before the historical two-direction
solve; `channel_record` is `None` on the shipped path.

OFF baseline on apple2-022-000 × apple2-045-000 (Phase 2R config, `/tmp/off_baseline.py`):

| field | value |
|---|---|
| score | 0.40607463816336836 |
| score_shipped | 0.4132942214755637 |
| n_mapped | 1145 |
| mapping_sha (first 16) | 44a40f086890b6b9 |

Bit-identical to the same probe at `efeb738` (the commit that added the channel path).
The 40 targeted tests pass: `tests/test_channel_graphs.py` (402 lines),
`tests/test_channel_fusion.py`, `tests/test_segregated_matcher.py` (239 lines,
spy-pins the OFF path never enters the channel code), `tests/test_m64c_c0_cache_key.py`.

## 4 — ON path smoke (real pair, calibrated profile present)

Phase 2R graphs of the same apple pair with the JOINED graph handed to `joint_mcs`
(`dense_wiring=(pre_join...)`), row measured at HEAD:

| channel | s_c | preclip | null | positive evidence |
|---|---|---|---|---|
| BOUNDARY | 0.3369 | 0.3322 | 0.3016 | 0.051 |
| COLOUR | 0.3984 | 0.3889 | 0.3186 | 0.117 |
| SURFACE | 0.2498 | 0.2477 | 0.2156 | 0.044 |
| STRUCTURE | 0.3547 | 0.3523 | 0.3519 | 0.004 |

Fused score 0.0939 (four channels active), bridge kappa 0.483, fused mapping 1663 nodes
(union of the four disjoint channel mappings). The ON path runs end-to-end with the
installed profile; each channel beats its own null on a same-class pair.

## 5 — Stage 3 flags (all default OFF / inert, `parameters/_text.py` L5487–5542)

`MATCH_SEGREGATED_CHANNELS`(False), `MATCH_CHANNEL_KNN_K`(12),
`MATCH_CHANNEL_KNN_RADIUS_SCALES`(4.0), `MATCH_CHANNEL_DENSE_FIELD`(True, ablation toggle
inside the SURFACE channel), `MATCH_CHANNEL_COLOUR_LAB`(False), `MATCH_CHANNEL_BINDING`
(False), `MATCH_CHANNEL_BINDING_WEIGHT`(0.0), `MATCH_COHORT_CONTRAST`(False),
`MATCH_CHANNEL_WEIGHTS`("1,1,1,1"), `MATCH_CHANNEL_FUSION_BETA`(0.55),
`MATCH_CHANNEL_FUSION_LAMBDA`(0.60), `MATCH_CHANNEL_FUSION_P`(3.0), `MATCH_CHANNEL_GAMMA`
(0.0), `MATCH_CHANNEL_NEG_DELTA`(0.08), `MATCH_CHANNEL_BUDGET_DIVIDE`(False),
`MATCH_CHANNEL_MIN_PAIR_EVALS`(10000), `MATCH_MULTIVIEW`(False). Null-profile path is
env-only: `MATCH_CHANNEL_NULL_PROFILE`.

## 6 — Open items / defects noted (not fixed in Stage 3)

- **Gate tool `work/tools/m64_phase2b_gate.py` (read-only finding, gate output is frozen):**
  (a) the `SURFACE_NO_DENSE` "ablation" equals `SURFACE` — no DENSE_FIELD-class node reaches
  the gate channel records (dropped before channel records, likely joined→places_only), so
  the ablation removes nothing; (b) `f_truth_tail` p_neg/p_tail are all 0.0 with only
  positive cells mapped — an artifact of mapping holding only positive cells, not a
  measured tail. Neither affects Stage 3 outputs; fix, if wanted, is a separate item.
- **Test/code drift, pre-existing:** `tests/test_m61_step4a_clique.py:36` asserts
  `P.MATERIAL_CLIQUE_KNN_K == 0` while the shipped default is 6 (M64-A shipped K=6);
  unchanged here.
- `tests/test_m61_step5b_charge.py::test_the_charge_reaches_the_score_the_harnesses_read`
  fails at branch base `963943e` (pre-existing, verified in a clean worktree); not a
  Stage 3 regression.

## 7 — Files

- `matching/channel_graphs.py` (~1439 lines, new)
- `matching/channel_fusion.py` (+108)
- `matching/channel_null_profile.json` (new, 33 KB)
- `matching/joint_mcs.py` (+61)
- `parameters/_text.py` (+82: the Stage 3 block; also the RECURRENT_GROUPING_STEPS key)
- `work/tools/m64_channel_null.py` (new, ~502 lines)
- `tests/test_channel_graphs.py`, `tests/test_segregated_matcher.py`,
  `tests/test_channel_fusion.py` (+106)
- `eth80_frontend.py` (+7: `RECURRENT_GROUPING_STEPS` into `_FRONTEND_SWITCHES`, from M64
  Step 0B, not Stage 3)
- commits: `ee5737f`, `efeb738`, `ec897d4`, `4956c42`, `96694dd`
