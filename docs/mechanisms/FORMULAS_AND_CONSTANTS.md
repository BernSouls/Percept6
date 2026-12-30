# Formulas, Thresholds & Constants Registry (Stage 1)

> Every load-bearing threshold/formula at HEAD `0da90bd` with file:line. `mechanisms/contracts/_text.py` is the default-value source for perception/mechanisms.fixed_features knobs (imported as `mechanisms.contracts._text`); per-folder WIRING.md files carry the prose around each entry.

## 00 Contracts

| Item | Value / formula | Location |
|---|---|---|
| Readout dims | BOUNDARY 58 / COLOUR 61 / SURFACE 33 / STRUCTURE 29 | `mechanisms/contracts/contracts.py:74-86` |
| Schema strings | `m70-place-v3`, `m70-readouts-v7`, `m70-geometry-edge-v2`, `m70-channel-geometry-v4`, `m70-shared-alignment-v1`, `m70-evidence-v1`, `m70-place-map-v6` | `contracts.py:31-37` |
| Population sigma | `DEFAULT_SIGMA_BINS=1.0` | `mechanisms/contracts/population.py:39` |
| Masked similarity | coverage floor 1.0; veto distance 1.0 | `mechanisms/contracts/population_distance.py:56/:62` |
| Region-shape sentinels | undefined axis 12.0; no-symmetry 2.0 | `mechanisms/contracts/slots.py:274-277` |
| Defaults | `EPSILON=1e-9`; Gabor 12θ×5SF, SF 0.06-0.35, kernel≤113; `CONTOUR_PEAK_STRENGTH_CLIP=29.84`; `SETTLE_MAX_ITERS=6`, eps 0.02 | `mechanisms/contracts/_text.py:9,:317-333,:491,:521-523` |

## 01 Fixed Features

| Item | Value / formula | Location |
|---|---|---|
| Dense activity threshold | `DENSE_TAU=0.25` | `mechanisms/fixed_features/local_difference.py:74` |
| Local-difference geometry | centre σ=max(0.6, 0.5σ), surround σ=max(1.2, 1.5σ), pool σ=max(0.8, 0.5σ); Weber denom floor 0.5×median | `local_difference.py:67-70,:106,:341-354` |
| Noise floor | median/MAD per channel per frame (ONE statistic) | `mechanisms/fixed_features/noise_floor.py` |
| Settle | ≤6 iters, stability ≥1−0.02 | `dynamics/settle.py:34-35` + `_text.py:521-523` |

## 02 Contours & Ownership

| Item | Value / formula | Location |
|---|---|---|
| Chain adjacency | gap < factor×median_wavelength (strict) AND axial θ < tol AND end-stop < max | `mechanisms/contours_ownership/chain_formation.py` docstring |
| End-stop max / link support min | 0.6 / 0.2 | `chain_formation.py:176/:208` |
| Bridges | max gap 15.0×wl; T-cross 2.0×wl; min strength 0.3; relat tol 0.25 | `chain_formation.py:1872-1894` |
| Peak border margin | 16 px (blind band) | `perception/contour_field.py:332` |
| Field formula version | 7 | `contour_field.py:182` |
| Ownership | `BO_BINS=8`; deadzone 1/8=0.125; decode offset +1/BO_BINS | `mechanisms/contours_ownership/ownership.py:59,:181-184` |
| Flank offset | perpendicular scale 0.5 | `mechanisms/contours_ownership/chain_flanks.py:60` |
| Polyline min | 3 (polylines) / 8 (`_text` lens path) | `chain_polylines.py:40` / `_text.py:51` |

## 03 Consensus

| Item | Value / formula | Location |
|---|---|---|
| Causes | NONE=0 LUM=1 COL=2 TEX=3 MOT=4 MULTI=5 | `mechanisms/consensus/consensus.py:89-94` |
| Thresholds | lum 0.25, chroma 0.25 (==DENSE_TAU), texture 0.7, motion 0.12 | `consensus.py:126-168` |
| FB abstain | tol 1.0px, margin 5px | `consensus.py:149-152` |
| Ratio cap | 2.0 per cue | `consensus.py` config |
| Periodic suppression | **0.0 (disabled)** — enabling@0.85: IoU 0.542→0.340 | `consensus.py:159,:382` |
| Floors | `_WEBER_EPS=0.001`, `_COL_DENOM_FLOOR=0.02` | `consensus.py:105,:121` |

## 04 Enclosure

| Item | Value / formula | Location |
|---|---|---|
| Screened Poisson | −div(c·∇v)+λv=0; c=1/(1+60·clip(edge)); λ=36/min(Hw,Ww)²; length min/6 | `mechanisms/figure/figure.py:797-799,:863-946` |
| Work grid | `_SP_WORK=128` (Poisson) vs `INTERIOR_WORK_SIZE=64` (chamfer) | figure.py:799 / `_text.py:501` |
| Chamfer params | penalty 6.0, scale 3.0, floor-pct 95, noise-k 2.0, scale-pct 90 | `_text.py:497-511` |
| Probe | `INTERIOR_PROBE_PX=3.0` | `_text.py:503` |
| Output | clip(1 − v_edge/max(v_free,1e-9), 0, 1); v_edge ≤ v_free | figure.py `_diffuse_enclosure` |

## 05 Figure

| Item | Value / formula | Location |
|---|---|---|
| Abstain | seeds < `min_seed_pixels` → `insufficient_seeds`, zero mask | `mechanisms/figure/figure.py:1259` |
| Wall cap | MULTI/COLOUR_ONLY & strength≥norm & shadow<0.5 & ~region (completion only) | `figure.py:1886-1892` |
| Fusion | cons clip ±0.95 logit; enc clip [0,0.85]×2 unipolar; gates 0.01/0.05 | `figure.py:1055-1107` |
| Exterior plateau | sigmoid(−2.94)≈0.05; grown@enc0 ≈0.95 | `figure.py` `_fuse_gain` docstring |
| Material test | bilateral local L* std 5×5, Lab σ=20 | `figure.py:1262-1280` |

## 06 Motion / Ego / Rigidity

| Item | Value / formula | Location |
|---|---|---|
| Dorsal defaults | tolerance 0.4 px/frame; TOP_K=8; link radius extent×0.45 | `mechanisms/motion_ego_rigidity/dorsal.py:9,:885` |
| Common-fate link | dist≤radius ∧ shear≤tol ∧ both moving; w=conf/(1+shear/tol) | `dorsal.py` analyze |
| Residual smoothing | median over 6 nearest observable (+self); split uses RAW | `dorsal.py` analyze |
| Rigidity split | recursive 2-means on principal vel axis; halves ≥2; max-dev strictly shrinks; MST backstop gap >2.5×median | `dorsal.py:746,:749-882` |
| FG weights | clip(speed/0.75 − 0.5, 0, 1); <4 tracked abstain; ≥2 above 0.75px; held ×0.9 | `dorsal.py:1333+` |
| fg_split | H0 ≤0.35px (or ≤1.0 legacy); RANSAC resid ≤2.0px; ≥12 tracks, ≥4 cells; majority ∧ >1.5× loser | `mechanisms/motion_ego_rigidity/fg_split.py:100-183` |
| estimate_ego | min_n=12, min_frac=0.3, noise 0.35, inlier ≤3×noise, 0.5<s<2 | `mechanisms/motion_ego_rigidity/ego.py:11-46` |
| rigidity_2d_test | σ=2.0px, α=0.01, min motion 2.0px; epoch cohort restriction | `mechanisms/motion_ego_rigidity/rigidity.py:248+` |
| Occlusion cue | t_thresh 0.20, bo_thresh 0.25, young_age 2; bo_sign None=OFF | `dorsal.py:1245+` |

## 07 Channels / Placemap

| Item | Value / formula | Location |
|---|---|---|
| Dims | 58/61/33/29 (BOUNDARY[0:24]/[24]/[26]/[27]/[28]/[29]/[30]/[31:39]/[39:58]) | `contracts.py:74` + placemap layout |
| Coverage floor | `PLACE_MIN=100` (raise below); cap 150 (runner usage) | `placemap.py:64,:1237,:1270` |
| Support | `SUPPORT_FRAC=12.5%` of extent | placemap docstring |
| SNR abstain | `V2_SNR_ABSTAIN=0.2`, valid-frac min 0.5 | `placemap.py:507-508` |

## 08 Similarity / Scoring

| Item | Value / formula | Location |
|---|---|---|
| Refine credits | `FEAT_LAMBDA=0.5`, `TOPO_COST_LAMBDA=0.3` | `correspondence.py:70-71` |
| Dustbin | `c_out=0.5` (Hungarian abstain) | `correspondence.py:293` |
| Proposal pool | trimmed (default) / linear / joint(legacy) | `correspondence.py:293` |
| Calibration | `FIT_NBINS=32`; `MIN_SUPPORT=8` distinct objects; chance ≡ 0.0 | `calibration.py:52-65,:119-145` |
| Motifs | weight 0.25, max edges 8 (defaults) | `correspondence.py` signature |

## 09 Attention / Memory

| Item | Value / formula | Location |
|---|---|---|
| Freeze guards | min_info 1.8; min_enc_contrast 0.05; warmup 3; proto gate 15.0 | `runner.py:1735-1737` |
| Veto rule | median<0.55 ∨ (mean<0.60 ∧ ≥2 cues warn) | `memory_attention.py:20-24,:158-159` |
| Abstain band | 0.04 | `runner.py:1735` |
| Freeze contrast | median(enc@anchors) − median(enc@border); **exclude exact 0.5** | `runner.py:3175-3215` (Cleanup-5) |
| FG motion frac | ≥0.5px ego-compensated, both-frames tracks | `runner.py:3217+` |
| Provisional seeds | residual ≥1.5px vs frame median; fallback enc>0.5 top-150; cap 250 | `runner.py:3639-3713` |

## 10 Geometry 3D

| Item | Value / formula | Location |
|---|---|---|
| Depth observable | `observable_z` only for measured depth; sentinel z=0/σ=0 | `dorsal.py:539-543` |
| Depth-order admission | Δz > 2·hypot(σa,σb) | `dorsal.py` analyze |
| Occluded pins | abstain, no penalty (Part-4 sole path) | `verify3d.py:25,:762` |

## 11 Learned Atoms

| Item | Value / formula | Location |
|---|---|---|
| Basis version | `v7` | `v3_basis.py:82` |
| Detector radii | short_side/{32,22,16} | `v3_basis.py:153` + detector docstring |
| Package gate | `learned_atoms=False` | `atoms/__init__.py:9` |

## 12 Orchestrator

| Item | Value / formula | Location |
|---|---|---|
| Parallax | cumulative `atan2(cum_px, f)`; gate 2.0° | `runner.py:946+` (Build R) |
| Acceptance | median ≤2.0px; ≥4 correspondences; σ=1.0 | `runner.py` init defaults |
| Split confirm | Persist(n=3) non-rigid ∧ seam_test | `runner.py:5464,:5718` |

## 13 Diagnostics / Eval

| Item | Value / formula | Location |
|---|---|---|
| Wrong-mask | IoU < 0.10 | smechanisms.contractsboard scripts |
| Coverage | popped/masks; all_frames vs popped_only never mixed | `make_z95_smechanisms.contractsboard.py` |
| CIs | Wilson 95% + record-cluster bootstrap (headline) | `analyze_2_5b_phaseE.py` |
