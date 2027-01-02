# Stage 4 — 10-frame cat5 cProfile (where trace time goes)

Harness: unprompted cat5 loop (enroll excluded), frames 0–9,
stride-1 width-128, cProfile cumulative. 66.9s total under
profiler (~6.6s/frame profiled). Top 10 cumulative:

| # | function | calls | cumtime (s) |
|---|---|---|---|
| 1 | run10 (loop) | 1 | 67.0 |
| 2 | runner.step_frame | 10 | 66.4 |
| 3 | runner._update_figure_gain | 10 | 28.7 |
| 4 | runner.build_tracked_map | 2 | 23.7 |
| 5 | consensus.compute_boundary_layers | 12 | 13.7 |
| 6 | consensus._activity_lum_both | 12 | 12.9 |
| 7 | fixed_features.filters.compute_responses | 12 | 12.7 |
| 8 | filters._conv2d | 1440 | 12.5 |
| 9 | scipy.ndimage.convolve | 868 | 12.2 |
| 10 | scipy _correlate_or_convolve | 868 | 12.2 |

Reading: the Gabor bank (compute_responses/_conv2d/scipy
convolve, ~12.5s ≈ 19% of profiled time, called from
consensus activity + tracked-map paths) and
build_tracked_map (23.7s over 2 calls) dominate outside the
figure-gain update itself. `_bilateral_lstd` does not enter
the top 10 — consistent with the Stage F benchmark (15ms/
build at harness resolution vs seconds/frame overall). No
optimisation attempted here (profile first, per programme);
the Gabor convolution path and build_tracked_map are the
measured hot spots if trace runtime ever needs cutting.

Note: production masks changed under Stage 1/2 fixes (M2
revert, DS75 revert, M4 1px anchor); the z9_5 board at
20845c1 predates them. A single affected-mode rerun was
deferred by explicit instruction at Stage 4 close-out —
re-score cat5/cat1/white unprompted+prompted before citing
board numbers from the repaired tree.
