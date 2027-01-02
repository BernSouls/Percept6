# Stage E — adjudications (E1 vocab rank_cost, E2 kernel/logdet contract)

## Corpus status (honest absence)

The mined real corpus (`atoms_mining/{cat1,cat3,cat5,white}_
{rows,pairs}.jsonl`, `atoms_fit_full.json`, `eval_full.json`)
is **absent at HEAD**: it was deleted by the session-restore
`git clean -fdx` (ignored paths are not covered by the overlay
backup). No bounded real-corpus eval is possible without
re-mining (a Stage-6-scale job, out of scope here). Pre-6b
exploratory numbers from those artifacts are NOT cited as
current-HEAD results. E1/E2 below are adjudicated by code
inspection + synthetic pins; both verdicts require no corpus.

## E1 — `vocab.py` rank_cost: MDL intended → close no-change

`rank_cost = d_mahal + mean(2*log(clip(M/g)))` is algebraically
twice the diagonal-Gaussian negative log-likelihood up to a
per-query constant:

    d_mahal + (2/n)*sum(log(M/g))
      = (2/n)*[0.5*sum(dz^2) + sum(log M)] - (2/n)*sum(log g)

i.e. MDL: residual code length plus precision code length.
Proximity alone (d_mahal) systematically favours wide atoms
(dz shrinks as M grows); the logdet term prices that width.
Design intent is documented in the module docstring
("rank survivors by a complexity-penalised cost") and pinned
by the Stage-6 Occam test. The survivor GATE still reads
proximity (d_mahal <= C_dust_gate); only the ranking is NLL.

Verdict: intended as designed. Behaviour unchanged; a comment
at the site now states the equivalence so a future reader does
not "fix" it to proximity. Pinned by
`test_e1_rank_cost_orders_by_gaussian_nll_not_proximity`
(offset point: wide atom wins d_mahal 0.16 < 2.56, tight atom
wins rank_cost and the softmax top weight).

## E2 — `metric.py` kernel_distance/logdet: defer-document

Contract as shipped (Stage-6a floor included):

- `d_atom` = bounded kernel distance in [0, 1):
  mean_j(1 - exp(-dz2_j/T)) — commensurate with `d_raw`.
- `logdet` = mean_j(log(sigma_j/g_j)), a nats/dim log-normalizer.
  For FIT atoms sigma/g ∈ [0.5, 2.0]: `_sigma` blends g with
  fit-clipped view spreads (view_spread/g ∈ [0.5, 2]) under
  weights summing to 1 with alpha ∈ [0, 1], so
  logdet ∈ [-log 2, +log 2]. Hence the Stage-6a floor at 0 only
  clamps the tight-atom corner (close distinct points would
  otherwise score negative distance).
- The sum is therefore a SCORE, not a metric distance; the
  floor is part of the comparator contract, and calibration
  curves are fit with this exact comparator (train/test
  consistent). Replacing the sum with a commensurate unbounded
  term would change the comparator → requires SCHEMA bump
  (atoms-fit-v4) + full corpus refit. Deferred: the corpus is
  absent (above), and a silent patch is explicitly not done.
- Known gap recorded at the site: compare-time `_sigma` does
  not clip view_spread/g (assignment clips the member ratio);
  hand-built vocabs violating [0.5, 2] can push logdet outside
  the band; the floor bounds the harm.

Verdict: defer-document. Behaviour unchanged; contract written
at the `d_blend` site; pinned by
`test_e2_kernel_distance_bounded` and
`test_e2_sigma_band_and_logdet_band` (clip-extreme atoms,
override-with-no-overlap case included).

`constellations.py:137-138` untouched per programme.
