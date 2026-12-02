# M54 pooled vs M56 chance-corrected: failures and old-arm passes

Each row compares truth with a fixed impostor: the old pooled winner for failures, and the strongest old pooled impostor for controls. This is not a full S=8 rerank.

| Group | Query | Impostor | Old truth | Old impostor | Old winner | New truth | New impostor | New winner |
|---|---|---|---:|---:|:---:|---:|---:|:---:|
| old_failure | pear/2 | pear/10 | 0.290822259341 | 0.326966598449 | impostor | 0.227885632554 | 0.268765235703 | impostor |
| old_failure | pear/3 | pear/5 | 0.311227949022 | 0.326720872672 | impostor | 0.298180599885 | 0.282249020045 | truth |
| old_failure | dog/5 | cow/10 | 0.275663684588 | 0.301327596186 | impostor | 0.212737880967 | 0.264771320296 | impostor |
| old_failure | tomato/1 | tomato/6 | 0.270865121690 | 0.318260635655 | impostor | 0.189910808931 | 0.211741157855 | impostor |
| old_failure | tomato/2 | tomato/6 | 0.292490419791 | 0.312143560782 | impostor | 0.241011318479 | 0.202938041364 | truth |
| old_failure | car/2 | car/5 | 0.294363034705 | 0.349314779116 | impostor | 0.205078752026 | 0.293340978648 | impostor |
| old_pass_control | apple/10 | apple/9 | 0.322373135220 | 0.295000481279 | truth | 0.267557726104 | 0.232034639608 | truth |
| old_pass_control | car/6 | car/1 | 0.381111977133 | 0.339514783447 | truth | 0.295485125038 | 0.315082214011 | impostor |
| old_pass_control | cow/9 | cow/1 | 0.300046459848 | 0.296768040126 | truth | 0.231750384727 | 0.239690096207 | impostor |
| old_pass_control | cup/1 | cup/7 | 0.322850542970 | 0.315800249805 | truth | 0.205396979288 | 0.219199629608 | impostor |
| old_pass_control | dog/3 | horse/5 | 0.340587674959 | 0.322876998007 | truth | 0.262989542568 | 0.207339205974 | truth |
| old_pass_control | horse/2 | car/3 | 0.313891962835 | 0.296123352486 | truth | 0.241229596582 | 0.208462327348 | truth |

**Readout:** M56 changes 2/6 historical failure pairs to truth wins (`pear/3`, `tomato/2`) and leaves 4/6 as impostor wins. It retains 3/6 prior-pass controls (`apple/10`, `dog/3`, `horse/2`) and flips 3 (`car/6`, `cow/9`, `cup/1`). Across these 12 fixed pairs, truth wins are 5/12 under M56 vs 6/12 under the old arm. This is a mixed diagnostic—not a full S=8 rerank or evidence of aggregate retrieval improvement.

Full margins, sources and exact values are in `m56_objective_rank_table.json`.
