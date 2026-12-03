# M57 working scripts

These are the measurement scripts behind `Topology/M57_REPORT.md`. They are kept in `work/` (the
tree's working area) rather than `Topology/` because they are the mission's bench, not the
product; the results they write are committed under `Topology/m57_*.json[l]`.

| script | what it measures |
|---|---|
| `m57_bench.py` | the arm definitions (`m57_historical`, `m57_repaired`, one repair at a time), the graph/score caches, and the pair scorer every other script uses |
| `m57_b31_chroma_scale.py` | B3.1: chromatic vs luminance Gabor energy, before and after the `/255` removal |
| `m57_b32_b33_binder.py` | B3.2/B3.3: the material-discontinuity edge's endpoint census, and what the texture boundary's two divergence slots actually measure |
| `m57_b33_probe.py` | B3.3 on a synthetic step vs a flat pattern (the case where the right answer is known) |
| `m57_b35_frame.py` | B3.5: frame equivariance under a 20-degree rotation, for each sigma rule |
| `m57_place_auc.py` | B3.5: the place term's AUC on the shortlist (truth vs impostors) |
| `m57_autopsy.py` | the six named queries, every arm, with door rank, matcher rank, truth/impostor scores, alignment fraction and failure stage |
| `m57_read.py` | the full k=1 evaluation (80 queries x S=8), resumable and cached |
| `m57_analyse.py` | the paired comparison of a read against the M54 CLOSE-D baseline |
| `m57_repin.py` | re-measures the four frozen pins the repair moves |
| `m57_pin_check.py` | proves the harness reproduces the M55 pinned pair before any arm is trusted |
