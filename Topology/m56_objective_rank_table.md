# M56 Part A: calibrated objective comparison

The first 12 rows repeat the fixed truth-versus-impostor diagnostic. The next 20 are a seeded, stratified sample of CLOSE-D REPAIRED queries (10 pooled-arm top-1 correct, 10 wrong), reranked across each full eight-item M54 shortlist. Detailed score terms for every candidate pair are printed during scoring and persisted in `m56_objective_score_terms.jsonl`.

## Fixed six failures / six controls

| Group | Query | Impostor | Old winner | New winner | New margin | Truth terms (query/stored/edge/place) | Impostor terms (query/stored/edge/place) |
|---|---|---|:---:|:---:|---:|---|---|
| old_failure | pear/2 | pear/10 | impostor | impostor | -0.024302 | 0.4453, 0.4639, 0.0605, 0.1627 | 0.4766, 0.4902, 0.0927, 0.1702 |
| old_failure | pear/3 | pear/5 | impostor | impostor | -0.009112 | 0.4472, 0.5396, 0.0800, 0.2076 | 0.5063, 0.4741, 0.1149, 0.2155 |
| old_failure | dog/5 | cow/10 | impostor | impostor | -0.001104 | 0.4460, 0.4217, 0.0546, 0.2201 | 0.4188, 0.4667, 0.0568, 0.2046 |
| old_failure | tomato/1 | tomato/6 | impostor | truth | +0.025321 | 0.5378, 0.3904, 0.0407, 0.1465 | 0.3637, 0.4888, 0.0687, 0.0929 |
| old_failure | tomato/2 | tomato/6 | impostor | impostor | -0.020222 | 0.4799, 0.3845, 0.0429, 0.1732 | 0.3703, 0.5060, 0.0705, 0.2146 |
| old_failure | car/2 | car/5 | impostor | impostor | -0.013483 | 0.4837, 0.4279, 0.0280, 0.2244 | 0.4428, 0.4748, 0.0526, 0.2477 |
| old_pass_control | apple/10 | apple/9 | truth | truth | +0.011941 | 0.5269, 0.4917, 0.0905, 0.1751 | 0.5156, 0.4589, 0.0937, 0.1682 |
| old_pass_control | car/6 | car/1 | truth | truth | +0.004845 | 0.5154, 0.5624, 0.0632, 0.2351 | 0.4923, 0.5578, 0.0679, 0.2388 |
| old_pass_control | cow/9 | cow/1 | truth | impostor | -0.046570 | 0.4148, 0.4137, 0.0505, 0.1350 | 0.4747, 0.4891, 0.0538, 0.1829 |
| old_pass_control | cup/1 | cup/7 | truth | impostor | -0.001464 | 0.6150, 0.4361, 0.0328, 0.1895 | 0.6083, 0.4255, 0.0351, 0.2104 |
| old_pass_control | dog/3 | horse/5 | truth | truth | +0.055939 | 0.4710, 0.5351, 0.0736, 0.2504 | 0.3993, 0.4630, 0.0259, 0.2182 |
| old_pass_control | horse/2 | car/3 | truth | truth | +0.008352 | 0.3999, 0.4469, 0.0594, 0.1808 | 0.4261, 0.4108, 0.0317, 0.1850 |

## Twenty random CLOSE-D queries

| Stratum | Query | Old top-1 | New rank | New winner | New truth margin |
|---|---|:---:|---:|---|---:|
| random_old_correct | apple/3 | correct | 1 | apple/3 | +0.024413 |
| random_old_correct | apple/4 | correct | 1 | apple/4 | +0.028625 |
| random_old_correct | apple/8 | correct | 2 | apple/5 | -0.000972 |
| random_old_correct | apple/9 | correct | 1 | apple/9 | +0.004245 |
| random_old_correct | car/4 | correct | 4 | horse/1 | -0.018547 |
| random_old_correct | car/5 | correct | 2 | cow/9 | -0.010477 |
| random_old_correct | cow/6 | correct | 2 | cow/2 | -0.000644 |
| random_old_correct | dog/10 | correct | 1 | dog/10 | +0.002419 |
| random_old_correct | dog/6 | correct | 2 | cow/1 | -0.005816 |
| random_old_correct | horse/10 | correct | 1 | horse/10 | +0.012464 |
| random_old_wrong | apple/5 | wrong | 2 | apple/1 | -0.015002 |
| random_old_wrong | car/1 | wrong | 3 | horse/3 | -0.006458 |
| random_old_wrong | cow/2 | wrong | 3 | cow/4 | -0.023719 |
| random_old_wrong | cow/4 | wrong | 2 | cow/2 | -0.006952 |
| random_old_wrong | cup/9 | wrong | 4 | cup/8 | -0.005822 |
| random_old_wrong | dog/7 | wrong | 1 | dog/7 | +0.000318 |
| random_old_wrong | pear/4 | wrong | 6 | pear/10 | -0.021299 |
| random_old_wrong | pear/7 | wrong | 1 | pear/7 | +0.000855 |
| random_old_wrong | tomato/7 | wrong | 5 | apple/6 | -0.025335 |
| random_old_wrong | tomato/8 | wrong | 5 | apple/6 | -0.016013 |

## Default decision

On the combined 32-query set, the old arm wins 16/32 and the calibrated objective wins 12/32. The only permitted default by the strict-win rule is **pooled_dice**.

Every individual comparison and its four terms are in `m56_objective_score_terms.jsonl`.
