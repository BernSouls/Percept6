"""Percept6 Learned Atoms - masked mixture metric (Part 3, spec v11.0).

``E_c`` compares two v3 blocks of the selected form through the
hierarchical vocabulary (``learned_atoms.vocab`` - this module
imports and USES it for every assignment):

1. ``V = valid_dims(a) & valid_dims(b)``; abstain (None) when
   ``|V| < min_dims_c`` or the active mode curve is None.  Form
   selection is two-sided (BOUNDARY-collapsed iff either side
   ``dir_valid=False``; LAYOUT-ax iff either ``polarity_valid=
   False``) via ``fit_artifacts.select_form``.
2. Soft overlaps ``s_k = min(u_k(a), u_k(b))`` over the fine
   (resp. coarse) assignments give
   ``alpha_fine = clip(sum s_k * self_disc_k, 0, 1)`` (zeroed in
   coarse-only mode, ``a_f = 0``) and
   ``alpha_coarse = clip(sum s_c * self_disc_c, 0, 1)``; mixture
   weights ``a_f = alpha_fine``, ``a_c = (1 - a_f) * 0.5 *
   alpha_coarse``, ``alpha = a_f + a_c``.
3. Overlap weights ``q_fine`` / ``q_coarse`` are normalised to sum
   1 (each term 0 when its overlap is 0), so the per-dim sigma
   ``(1-alpha) g_j + a_f * sum q_fine view_kj + a_c * sum q_coarse
   view_cj`` stays an exact convex combination.
4. Short-circuit (``alpha < 1e-9``): ``d_blend = d_raw`` exactly
   (the bounded-kernel distance of ``fit_artifacts.raw_distance``,
   computed over ``V`` only so NaN in masked/unused dims can never
   leak in).  Blended: ``d_blend = (1-alpha) d_raw + alpha *
   (d_atom + logdet)`` with ``d_atom`` the same bounded kernel at
   the mixture sigma and ``logdet = mean_{j in V} log(sigma_j/g_j)``.
5. Two maps, NEVER mixed: ``sim_inv = exp(-d_raw / T_c)``
   (invariance checks only) and ``sim_cal = sigmoid(-d_blend/T_c)``
   feeding ``E_c = L_c^{mode}(sim_cal)`` (``L_c^blend`` coarse-only
   or fine).  ``bg_share`` is ranking-only and never enters ``E_c``.

Failure discipline: basis-version mismatch is the ONLY hard reject
(ValueError).  Curve absence, insufficient valid dims, invalid
blocks or dustbin-empty assignments are honest abstentions (None);
a blended LLR is NEVER fabricated as 0.0.  ``*mask*`` kwargs raise.
No LLRs are stored anywhere in this module.  OpenCV-free, LF.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

import learned_atoms.fit_artifacts as FA
import learned_atoms.v3_basis as V3
import learned_atoms.vocab as VO

ALPHA_EPS = 1e-9
ALPHA_COARSE_WEIGHT = 0.5
MODE_COARSE = "coarse_only"
MODE_FINE = "fine"
MODES = (MODE_COARSE, MODE_FINE)


@dataclass(frozen=True)
class MixtureResult:
    channel: str
    form: str
    mode: str
    alpha: float
    alpha_fine: float
    alpha_coarse: float
    a_fine: float
    a_coarse: float
    d_raw: float
    d_atom: Optional[float]          # None on the short-circuit path
    logdet: float
    d_blend: float
    sim_inv: float
    sim_cal: float
    llr: Optional[float]             # None iff the mode curve is None
    tie: float                       # -d_blend / T_c (ranking tie-break)
    n_valid: int
    short_circuit: bool
    fine_overlap: Dict[int, float] = field(default_factory=dict)
    coarse_overlap: Dict[int, float] = field(default_factory=dict)
    fine_top_a: Optional[int] = None
    fine_top_b: Optional[int] = None


def _check_basis(block: V3.V3Block, expected: str) -> None:
    if block.basis_version != expected:
        raise ValueError("block basis_version %r != fit %r (hard reject)"
                         % (block.basis_version, expected))


def _masked_d_raw(a: V3.V3Block, b: V3.V3Block, V: Tuple[int, ...],
                  g: Sequence[float],
                  kernel_temp: float) -> float:
    """Bounded-kernel d_raw over V only (identical formula to
    ``fit_artifacts.raw_distance``; NaN outside V never enters)."""
    idx = list(V)
    xa = np.asarray(a.vec, dtype=np.float64)[idx]
    xb = np.asarray(b.vec, dtype=np.float64)[idx]
    gv = np.asarray(g, dtype=np.float64)[idx]
    dz2 = ((xa - xb) / gv) ** 2
    return FA.kernel_distance(dz2, kernel_temp)


def _overlaps(ua: Mapping[int, float], ub: Mapping[int, float]
              ) -> Dict[int, float]:
    keys = set(ua) | set(ub)
    return {k: min(ua.get(k, 0.0), ub.get(k, 0.0)) for k in sorted(keys)}


def _self_disc_sum(vocab: VO.HierarchicalVocab, form: str, level: str,
                   overlap: Mapping[int, float]) -> float:
    tot = 0.0
    for aid, s in overlap.items():
        atom = vocab.get(form, level, aid)
        if atom is not None:
            tot += float(s) * float(atom.self_disc)
    return min(1.0, max(0.0, tot))


def _q_weights(overlap: Mapping[int, float]) -> Dict[int, float]:
    tot = float(sum(overlap.values()))
    if tot <= 0.0:
        return {}
    return {k: float(v) / tot for k, v in overlap.items() if v > 0.0}


def _sigma(V: Tuple[int, ...], g: np.ndarray, alpha: float,
           a_f: float, a_c: float,
           vocab: Optional[VO.HierarchicalVocab], form: str,
           q_fine: Mapping[int, float], q_coarse: Mapping[int, float]
           ) -> np.ndarray:
    idx = list(V)
    # [Audit fix] the (1-alpha) shrink applies only to the share
    # of alpha backed by actual overlap evidence: with zero
    # overlap (e.g. alpha_override > 0 on an empty-overlap pair)
    # shrinking g artificially reduces background variance.
    _eff = (float(a_f) if q_fine else 0.0) + (float(a_c) if q_coarse else 0.0)
    sigma = (1.0 - _eff) * g[idx]
    if vocab is not None and a_f > 0.0 and q_fine:
        acc = np.zeros(len(idx))
        for aid, q in q_fine.items():
            atom = vocab.get(form, VO.LEVEL_FINE, aid)
            if atom is not None:
                acc += q * np.asarray(atom.view_spread,
                                      dtype=np.float64)[idx]
        sigma = sigma + a_f * acc
    if vocab is not None and a_c > 0.0 and q_coarse:
        acc = np.zeros(len(idx))
        for aid, q in q_coarse.items():
            atom = vocab.get(form, VO.LEVEL_COARSE, aid)
            if atom is not None:
                acc += q * np.asarray(atom.view_spread,
                                      dtype=np.float64)[idx]
        sigma = sigma + a_c * acc
    return sigma


class MixtureMetric:
    """Masked mixture comparison over a fit artifact + vocabulary.

    ``fit`` supplies globals/temperatures/min-dims and the sealed
    ``L_c^blend`` curves; ``vocab`` supplies the hierarchical atoms
    and soft assignments.  With ``vocab=None`` every pair takes the
    short-circuit (alpha = 0) raw path - the mixture degenerates
    honestly to ``d_raw`` rather than inventing overlaps."""

    def __init__(self, fit: FA.AtomsFit,
                 vocab: Optional[VO.HierarchicalVocab] = None, *,
                 tau: float = VO.TAU_DEFAULT, **kw) -> None:
        FA._reject_mask_kwargs(kw)
        if vocab is not None and vocab.basis_version != fit.basis_version:
            raise ValueError("vocab/fit basis_version mismatch "
                             "(hard reject)")
        if not (math.isfinite(float(tau)) and float(tau) > 0.0):
            raise ValueError("tau must be finite > 0")
        self.fit = fit
        self.vocab = vocab
        self.tau = float(tau)

    # -- form-level core --------------------------------------------------
    def compare_form(self, a: V3.V3Block, b: V3.V3Block, form: str,
                     mode: str = MODE_COARSE, channel: str = "",
                     *, alpha_override: Optional[float] = None,
                     **kw) -> Optional[MixtureResult]:
        """Mixture comparison of two blocks of one form.

        Returns None when the pair abstains on dims (|V| <
        min_dims), invalid blocks, or the pair-level achromatic
        COLOUR rule.  When only the mode curve is missing the
        result is returned with ``llr=None`` (distances/sims are
        still exact); ``score_form`` maps that to a plain None.
        ``alpha_override`` forces the blended branch at a given
        alpha (spec continuity tests); public scoring never sets it.
        """
        FA._reject_mask_kwargs(kw)
        if mode not in MODES:
            raise ValueError("unknown mode %r" % (mode,))
        if form not in V3.FORM_DIMS:
            raise ValueError("unknown form %r" % (form,))
        fit = self.fit
        _check_basis(a, fit.basis_version)
        _check_basis(b, fit.basis_version)
        if not (a.valid and b.valid):
            return None
        if (form == "COLOUR"
                and a.chroma_mean < V3.COLOUR_CHROMA_FLOOR
                and b.chroma_mean < V3.COLOUR_CHROMA_FLOOR):
            return None
        V = tuple(j for j in range(len(a.vec))
                  if a.valid_mask[j] and b.valid_mask[j])
        min_dims = int(fit.min_dims[form])
        if len(V) < min_dims:
            return None
        g = np.asarray(fit.global_spread[form], dtype=np.float64)
        tk = float(fit.kernel_temperature[form])
        temp = float(fit.temperature_v3[form])
        d_raw = _masked_d_raw(a, b, V, g, tk)

        vocab = self.vocab
        fine_ov: Dict[int, float] = {}
        coarse_ov: Dict[int, float] = {}
        fine_top_a = fine_top_b = None
        alpha_fine = 0.0
        alpha_coarse = 0.0
        a_f = 0.0
        a_c = 0.0
        if vocab is not None:
            for level in (VO.LEVEL_COARSE, VO.LEVEL_FINE):
                if level == VO.LEVEL_FINE and mode == MODE_COARSE \
                        and alpha_override is None:
                    continue  # coarse-only fast path: a_f = 0
                aa = vocab.assign(a, form, level, V, tau=self.tau)
                bb = vocab.assign(b, form, level, V, tau=self.tau)
                ov = _overlaps(aa.as_map, bb.as_map)
                if level == VO.LEVEL_FINE:
                    fine_ov = ov
                    fine_top_a, fine_top_b = aa.top_atom(), bb.top_atom()
                    if mode == MODE_FINE:
                        alpha_fine = _self_disc_sum(vocab, form, level, ov)
                else:
                    coarse_ov = ov
                    alpha_coarse = _self_disc_sum(vocab, form, level, ov)
            a_f = float(alpha_fine) if mode == MODE_FINE else 0.0
            a_c = (1.0 - a_f) * ALPHA_COARSE_WEIGHT * float(alpha_coarse)
        alpha = a_f + a_c

        if alpha_override is not None:
            ov_alpha = float(alpha_override)
            if not (0.0 <= ov_alpha <= 1.0):
                raise ValueError("alpha_override must be in [0, 1]")
            if alpha > 0.0 and ov_alpha > 0.0:
                scale = ov_alpha / alpha
                a_f, a_c = a_f * scale, a_c * scale
            elif ov_alpha > 0.0:
                a_f, a_c = ov_alpha, 0.0
            else:
                a_f, a_c = 0.0, 0.0
            alpha = ov_alpha

        d_atom: Optional[float] = None
        logdet = 0.0
        short = alpha < ALPHA_EPS
        if short:
            d_blend = float(d_raw)
        else:
            sigma = _sigma(V, g, alpha, a_f, a_c, vocab, form,
                           _q_weights(fine_ov), _q_weights(coarse_ov))
            idx = list(V)
            xa = np.asarray(a.vec, dtype=np.float64)[idx]
            xb = np.asarray(b.vec, dtype=np.float64)[idx]
            dz2 = ((xa - xb) / sigma) ** 2
            d_atom = FA.kernel_distance(dz2, tk)
            logdet = float(np.mean(np.log(sigma / g[idx])))
            # [Stage6 deep bug] floor the atom term at 0: kernel
            # distance saturates (bounded) while logdet is
            # unbounded below as sigma -> 0, so d_atom + logdet
            # -> -inf for DISTINCT points in tight atoms, dragging
            # d_blend negative (sim_cal > 0.5 for far pairs).
            # The Gaussian-normaliser correction may discount the
            # kernel distance but never below zero; identical
            # points still score term 0 (maximally close on this
            # scale).  Train/test curves use the same comparator,
            # so the floor is calibration-consistent.
            #
            # [Stage E2 adjudication: comparator contract,
            # deferred-change, behaviour unchanged] d_atom is the
            # BOUNDED kernel distance in [0,1) (mean of
            # 1-exp(-dz2/T) per dim), commensurate with d_raw;
            # logdet is a mean log-normalizer in nats/dim.  Their
            # sum is a SCORE, not a metric distance.  For FIT
            # atoms sigma/g in [0.5, 2.0] (view_spread/g fit clip;
            # _sigma blends g and clipped view spreads with
            # weights summing to 1, alpha in [0,1]), so logdet
            # lies in [-log 2, +log 2] and the floor only clamps
            # the tight-atom corner.  The floor is PART of the
            # comparator contract: curves are fit with this exact
            # comparator.  Replacing the sum with a commensurate
            # unbounded term changes the comparator and requires
            # SCHEMA bump (atoms-fit-v4) + full corpus refit --
            # deferred, never silent-patched (corpus absent at
            # HEAD; see docs/verification/stageE_adjudication.md).
            # Known gap: compare-time _sigma does not clip
            # view_spread/g (assignment clips the member ratio);
            # hand-built vocabs violating [0.5, 2] can push
            # logdet outside the band -- the floor bounds harm.
            d_blend = float((1.0 - alpha) * d_raw
                            + alpha * max(d_atom + logdet, 0.0))
        sim_inv_v = FA.sim_inv(float(d_raw), temp)
        sim_cal_v = FA.sim_cal(float(d_blend), temp)
        curve = (fit.curves_blend_coarse.get(form) if mode == MODE_COARSE
                 else fit.curves_blend_fine.get(form))
        llr = float(curve.score(sim_cal_v)) if curve is not None else None
        return MixtureResult(
            channel=str(channel) if channel else FA.FORM_CHANNEL.get(form, ""),
            form=form, mode=mode, alpha=float(alpha),
            alpha_fine=float(alpha_fine), alpha_coarse=float(alpha_coarse),
            a_fine=float(a_f), a_coarse=float(a_c),
            d_raw=float(d_raw), d_atom=d_atom, logdet=float(logdet),
            d_blend=float(d_blend), sim_inv=float(sim_inv_v),
            sim_cal=float(sim_cal_v), llr=llr,
            tie=float(-d_blend / temp), n_valid=int(len(V)),
            short_circuit=bool(short),
            fine_overlap=dict(fine_ov), coarse_overlap=dict(coarse_ov),
            fine_top_a=fine_top_a, fine_top_b=fine_top_b)

    def score_form(self, a: V3.V3Block, b: V3.V3Block, form: str,
                   mode: str = MODE_COARSE, **kw) -> Optional[float]:
        """``E_c`` for one form pair (None = abstain; never 0.0)."""
        r = self.compare_form(a, b, form, mode, **kw)
        return None if r is None else r.llr

    # -- channel-level ------------------------------------------------------
    def compare(self, channel: str, forms_a: Mapping[str, V3.V3Block],
                forms_b: Mapping[str, V3.V3Block],
                mode: str = MODE_COARSE, **kw) -> Optional[MixtureResult]:
        """Channel comparison with two-sided form selection."""
        FA._reject_mask_kwargs(kw)
        form = FA.select_form(channel, forms_a, forms_b)
        return self.compare_form(forms_a[form], forms_b[form], form,
                                 mode, channel=channel, **kw)

    def compare_both_modes(self, channel: str,
                           forms_a: Mapping[str, V3.V3Block],
                           forms_b: Mapping[str, V3.V3Block], **kw
                           ) -> Dict[str, Optional[MixtureResult]]:
        """Both mode comparisons from the channel pair (the OOF/C0
        workhorse: coarse-only and fine distances in one pass)."""
        FA._reject_mask_kwargs(kw)
        form = FA.select_form(channel, forms_a, forms_b)
        return {
            MODE_COARSE: self.compare_form(forms_a[form], forms_b[form],
                                           form, MODE_COARSE,
                                           channel=channel, **kw),
            MODE_FINE: self.compare_form(forms_a[form], forms_b[form],
                                         form, MODE_FINE,
                                         channel=channel, **kw),
        }

    def score(self, channel: str, forms_a: Mapping[str, V3.V3Block],
              forms_b: Mapping[str, V3.V3Block],
              mode: str = MODE_COARSE, **kw) -> Optional[float]:
        r = self.compare(channel, forms_a, forms_b, mode, **kw)
        return None if r is None else r.llr

    def score2(self, channel: str, forms_a: Mapping[str, V3.V3Block],
               forms_b: Mapping[str, V3.V3Block],
               mode: str = MODE_COARSE, **kw) -> Optional[Tuple[float, float]]:
        """(E_c LLR, -d_blend/T tie-break) or None (never a 0.0 fill)."""
        r = self.compare(channel, forms_a, forms_b, mode, **kw)
        if r is None or r.llr is None:
            return None
        return (float(r.llr), float(r.tie))

    def similarity_inv(self, channel: str,
                       forms_a: Mapping[str, V3.V3Block],
                       forms_b: Mapping[str, V3.V3Block], **kw
                       ) -> Optional[float]:
        """Invariance similarity ``exp(-d_raw/T)`` (NOT sim_cal)."""
        r = self.compare(channel, forms_a, forms_b, MODE_COARSE, **kw)
        return None if r is None else float(r.sim_inv)


#: Spec-named alias.
TierMixtureMetric = MixtureMetric
