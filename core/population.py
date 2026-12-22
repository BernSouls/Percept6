"""core/population.py -- population coding primitives.

THESIS (representation is the hard problem; matching is trivial afterwards):
a quantity is held as GRADED ACTIVITY over overlapping tuning curves, and
similarity is read as the OVERLAP of those activity vectors. Bins are retained
only as LOOKUP KEYS (for identity, indexing and the coarse graph). This is
robust to bin-edge wobble -- the failure mode of argmax binning, where a value
that sits just across a bin edge scores maximally far from its true neighbour.

Design decisions (mine, stated so they can be audited):
  * Tuning width. A population bump has standard deviation `sigma_bins`
    expressed in BIN units. The default is 1.0 bin, i.e. the tuning width is
    the front-end resolution: adjacent-bin overlap is high (exp(-0.5) ~ 0.61 at
    one bin) which is exactly what removes edge wobble. For orientation the
    filter bank has GABOR_N_THETA channels spanning [0, pi), so one channel = one
    bin and the width IS the filter bandwidth, not a tuned free parameter.
  * Circular axes use a WRAPPED Gaussian in bin units; no doubling trick is
    needed because the axis is already the pi-periodic bin odometer.
  * Activity vectors are non-negative and L1-normalised, so they are
    distributions; the scale (how much evidence) travels separately in `z`,
    never inside the shape vector.
   * Similarity is the CHANCE-CORRECTED overlap: Pearson correlation of the
     activity vectors (mean subtracted, i.e. against the uniform null), read as
     its non-negative part. Identical shapes -> 1.0; unrelated bumps (orthogonal
     or negatively correlated, as disjoint supports always are) -> 0.0; a
     uniform (uninformative) vector -> 0.0. This is the overlap reading, and it
     agrees with the fuzzy-Gaussian branch's "far apart -> ~0" behaviour.
  * Deterministic; bounded compute (n_bins adds per axis); no randomness, no
    iteration to convergence, no ODEs.

Nothing here imports the rest of the project, so it can sit under core/.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

DEFAULT_SIGMA_BINS = 1.0

import numpy as np



@dataclass(frozen=True)
class PopAxis:
    """One tuning-curve axis of a population code.

    name      : stable identifier (documentation + diagnostics)
    n_bins    : number of tuning curves on the axis
    circular  : True if the axis wraps (last bin adjacent to first)
    sigma_bins: tuning width, in bins
    weight    : contribution to the combined similarity (>= 0)
    """
    name: str
    n_bins: int
    circular: bool = False
    sigma_bins: float = DEFAULT_SIGMA_BINS
    weight: float = 1.0

    def __post_init__(self):
        if self.n_bins <= 0:
            raise ValueError(f"PopAxis {self.name!r}: n_bins must be > 0")
        if self.sigma_bins <= 0.0:
            raise ValueError(f"PopAxis {self.name!r}: sigma_bins must be > 0")
        if self.weight < 0.0:
            raise ValueError(f"PopAxis {self.name!r}: weight must be >= 0")


def _wrapped_bin_distance(d: float, n_bins: int, circular: bool) -> float:
    d = abs(d)
    if circular and n_bins > 0:
        d = d % n_bins
        d = min(d, n_bins - d)
    return d


def soft_bump_bins(center_bins: float, axis: PopAxis) -> Tuple[float, ...]:
    """A normalised tuning bump centred at `center_bins` (a continuous bin index).

    Deterministic Gaussian profile; circular axes wrap. Returns an L1-normalised
    tuple of length `axis.n_bins`.
    """
    n = axis.n_bins
    s = axis.sigma_bins
    act = []
    for j in range(n):
        d = _wrapped_bin_distance(j - center_bins, n, axis.circular)
        act.append(math.exp(-0.5 * (d / s) ** 2))
    total = sum(act)
    if total <= 0.0:
        return tuple(1.0 / n for _ in range(n))
    return tuple(a / total for a in act)


def soft_bump_from_value(value: float, lo: float, hi: float,
                         axis: PopAxis) -> Tuple[float, ...]:
    """A normalised tuning bump for a CONTINUOUS value in [lo, hi], centred at
    the sub-bin position (value - lo) / (hi - lo) * n_bins.

    This is the graded companion of `population_for_bins`: the same axis, but
    centred on the pre-quantization value so the activity vector carries the
    sub-bin information the coarse bin throws away (the representation thesis:
    keep the full vector on the detection, bins as index only).
    """
    span = hi - lo
    if span <= 0.0:
        center = 0.0
    else:
        if not axis.circular:
            value = min(max(float(value), float(lo)), float(hi))
        # [M38 / F7] THE BUMP LANDS ON A NEURON, NEVER PAST THE LAST ONE.  A linear axis maps its
        # span onto its n neurons (`t * (n - 1)`), so `hi` centres on neuron n-1 exactly and no
        # value can centre past it; the old `t * n` put `hi` a whole neuron outside the axis and
        # collapsed the top interval onto the last neuron.  A circular axis has no last neuron and
        # keeps `t * n`.
        n = float(axis.n_bins if axis.circular else max(0, axis.n_bins - 1))
        center = (float(value) - float(lo)) / span * n
    return soft_bump_bins(center, axis)


def population_centre_bins(vec: Sequence[float], axis: PopAxis) -> float:
    """The CONTINUOUS bin position a tuning bump is centred at, recovered
    from its activity vector.

    The inverse of `soft_bump_bins`: a bump centred at a fractional bin
    position has its activity distribution's centre at that same
    fractional position.  This is what lets a reader address a population
    WITHOUT going through the quantiser -- and therefore without the
    quantiser's bin-edge jumps.

    For a circular axis the centre is the CIRCULAR mean of the activity
    weighted by the angle, so a bump straddling the wrap point still
    reports its true centre.
    """
    n = axis.n_bins
    if len(vec) != n or n == 0:
        return 0.0
    if axis.circular:
        s = 0.0
        c = 0.0
        for j, a in enumerate(vec):
            ang = 2.0 * math.pi * j / n
            s += a * math.sin(ang)
            c += a * math.cos(ang)
        if abs(s) < 1e-15 and abs(c) < 1e-15:
            return 0.0
        frac = (math.atan2(s, c) / (2.0 * math.pi)) % 1.0
        return frac * n
    total = 0.0
    acc = 0.0
    for j, a in enumerate(vec):
        acc += j * a
        total += a
    if total <= 0.0:
        return 0.0
    return acc / total


def merge_populations(
    pop_a: Sequence[Sequence[float]], n_a: float,
    pop_b: Sequence[Sequence[float]], n_b: float,
    axes: Sequence[PopAxis],
) -> Tuple[Tuple[float, ...], ...]:
    """Merge two member populations into a cluster centroid (a mixture).

    Each axis's activity vectors are averaged with weights (n_a, n_b), then
    L1-renormalised so the result stays a distribution. Averaging is valid for
    circular axes too (a distribution over wrapped bins is just a vector).
    Returns the more-populated side unchanged when layouts disagree, so a
    merge never destroys evidence.
    """
    if pop_a is None or not pop_a:
        return tuple(tuple(v) for v in (pop_b or ()))
    if pop_b is None or not pop_b:
        return tuple(tuple(v) for v in pop_a)
    if len(pop_a) != len(pop_b) or len(pop_a) != len(axes):
        return tuple(tuple(v) for v in pop_a) if n_a >= n_b else tuple(tuple(v) for v in pop_b)
    wa = float(n_a) if n_a > 0.0 else 1.0
    wb = float(n_b) if n_b > 0.0 else 1.0
    wsum = wa + wb
    out = []
    for axis, va, vb in zip(axes, pop_a, pop_b):
        if len(va) != len(vb):
            out.append(tuple(va) if n_a >= n_b else tuple(vb))
            continue
        merged = [((wa * a) + (wb * b)) / wsum for a, b in zip(va, vb)]
        total = sum(merged)
        if total > 0.0:
            merged = [m / total for m in merged]
        out.append(tuple(merged))
    return tuple(out)


def mixture_bins(center_bins_list: Sequence[float], axis: PopAxis,
                 weights: Optional[Sequence[float]] = None) -> Tuple[float, ...]:
    """A break-stable distribution: the normalised sum of member bumps.

    Used for ensembles (a chain has a DISTRIBUTION of member orientations, not a
    single mean). Weights default to uniform.
    """
    n = axis.n_bins
    acc = [0.0] * n
    if not center_bins_list:
        return tuple(1.0 / n for _ in range(n))
    if weights is None:
        weights = [1.0] * len(center_bins_list)
    for c, w in zip(center_bins_list, weights):
        bump = soft_bump_bins(c, axis)
        for j in range(n):
            acc[j] += float(w) * bump[j]
    total = sum(acc)
    if total <= 0.0:
        return tuple(1.0 / n for _ in range(n))
    return tuple(a / total for a in acc)


#: [MISSION 12 / step 1c] THE CENTRED FORM OF A VECTOR IS A PROPERTY OF THE VECTOR.
#: ``centered_cosine`` recomputed the mean, the centred vector and the sum of
#: squares of BOTH sides on every call -- and a population vector is compared
#: against every candidate of a match, so the same vector was re-centred millions
#: of times.  The centred vector and its sum of squares are cached here, keyed on
#: the identity of the vector object and VALIDATED against a digest of its
#: contents, so a mutated vector can never be read through a stale entry and an
#: id can never be recycled while the entry holds a reference to it.
#:
#: The cached values are the SAME floats in the SAME accumulation order the
#: function computed before (mean, then the per-element difference, then the sums
#: in element order), so every call returns the bit-identical result.
_CENTERED_CACHE: Dict[Any, Tuple[Any, Any, Tuple[float, ...], float]] = {}
_CENTERED_CACHE_MAX = 200000


def _vec_digest(vec: Any) -> Any:
    """A cheap, exact fingerprint of a vector's contents (validates the cache)."""
    try:
        return (len(vec), tuple(vec))
    except TypeError:
        return None


def _centered_form(vec: Sequence[float]) -> Tuple[Tuple[float, ...], float]:
    """(centred vector, sum of its squares), cached and bit-identical."""
    #: [Build B3 audit] key the cache by the vector's content digest, never
    #: by Python id(); identical content always gets identical centered form.
    dig = _vec_digest(vec)
    if dig is not None:
        ent = _CENTERED_CACHE.get(dig)
        if ent is not None and ent[0] == dig:
            return ent[1], ent[2]
    n = len(vec)
    if n == 0:
        return (), 0.0
    m = sum(vec) / n
    out = []
    ss = 0.0
    for x in vec:
        d = x - m
        out.append(d)
        ss += d * d
    c = tuple(out)
    if dig is not None and len(_CENTERED_CACHE) < _CENTERED_CACHE_MAX:
        _CENTERED_CACHE[dig] = (dig, c, ss)
    return c, ss


def centered_cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Pearson correlation of two activity vectors (chance correction = the
    uniform null). Returns 0.0 when either vector has ~no variance (uniform),
    i.e. carries no information -> neutral similarity (see axis_similarity)."""
    n = len(a)
    if n == 0 or len(b) != n:
        return 0.0
    ca, va = _centered_form(a)
    if va <= 1e-18:
        return 0.0
    cb, vb = _centered_form(b)
    if vb <= 1e-18:
        return 0.0
    num = 0.0
    for dx, dy in zip(ca, cb):
        num += dx * dy
    return max(-1.0, min(1.0, num / math.sqrt(va * vb)))


def _informative(v: Sequence[float]) -> bool:
    """True when the activity vector has any shape at all (non-zero centred variance).

    The tolerance is exact-arithmetic only: a vector whose entries all equal its mean is the
    uniform "no measurement" encoding, and every other vector carries a reading.

    [M39B / item 2 + 6d] THE DECISION IS UNCHANGED AND IT IS NOW CHEAP.  `any(|x - mean| > 1e-12)`
    is `max(x - mean) > 1e-12 or min(x - mean) < -1e-12`, and the centred form is already built and
    memoised by `_centered_form` (the same `sum(...)/n` mean, so the same deviations and the same
    decision).  The generator this replaces was 1.1 million Python-level comparisons per pair once
    every axis comparison started asking the question -- measured: the pair went from 8.7 s to
    20 s, ALL of it here.
    """
    try:
        if len(v) == 0:
            return False
        c, _ss = _centered_form(v)
        if not c:
            return False
        return bool(max(c) > 1e-12 or min(c) < -1e-12)
    except (TypeError, ValueError):
        return False


def axis_similarity_measured(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """Chance-corrected overlap of ONE axis -- or None when the axis is not measured.

    [M39B / item 2] AN UNMEASURED AXIS IS NOT A MEASUREMENT.  A flat activity vector is how this
    tree encodes "not measured" (`population_from_values` writes it for an ABSENT value), and the
    chance-corrected overlap of anything with a flat vector is UNDEFINED: there is no centred
    vector to correlate.  M36 answered 1.0 (so a detection could match itself), M38 answered 0.0
    (so "no information" would not read as perfect agreement) -- and 0.0 is the MAXIMALLY
    DISSIMILAR reading, which is just as wrong: two nodes that both failed to measure an axis
    were scored as the most distant pair on it.  The answer is neither: the axis is EXCLUDED from
    the average, and a population with no informative axis has no graded reading at all (None).
    The caller decides what a missing reading means for it; `axis_similarity` is the scalar view.

    Identical INFORMATIVE vectors are 1.0 (the identity case, checked first so exact arithmetic
    cannot turn a self-comparison into 0.99...).
    """
    if not _informative(a) or not _informative(b):
        return None
    if len(a) == len(b) and list(a) == list(b):
        return 1.0
    c = centered_cosine(a, b)
    return c if c > 0.0 else 0.0


def axis_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """The scalar view of `axis_similarity_measured`: an unmeasured axis reads 0.0.

    Kept for the callers that need a number per axis (reports, tests that print a table); every
    AGGREGATE in this module uses `axis_similarity_measured`, so an unmeasured axis contributes
    nothing rather than a zero.
    """
    v = axis_similarity_measured(a, b)
    return 0.0 if v is None else float(v)


def population_similarity_measured(
    pop_a: Sequence[Sequence[float]],
    pop_b: Sequence[Sequence[float]],
    axes: Sequence[PopAxis],
) -> Tuple[Optional[float], float]:
    """(similarity or None, coverage) over the axes BOTH sides measured.

    [M39B / item 2] The average runs over the MEASURED axes only, re-normalised by their weight:
    a flat axis on either side is excluded, not scored.  `coverage` is the excluded-reading
    fraction, `measured weight / total weight`, so a comparison that stands on one of four axes
    says so instead of hiding inside a diluted mean.

    None means UNDEFINED: no axis was measured on both sides, so this pair has no graded reading.
    The old answer in that case was 0.0 -- "maximally dissimilar" -- which fires the matcher's
    rejection on two nodes that simply agree about having nothing to say.

    A LAYOUT MISMATCH still reads 0.0, not None: that is a different statement ("these two are not
    comparable"), the callers rely on it to fall back to the bins, and it is not a missing reading
    inside a comparable pair.
    """
    if pop_a is None or pop_b is None:
        return 0.0, 0.0
    if len(pop_a) != len(pop_b) or len(pop_a) != len(axes):
        return 0.0, 0.0
    total = 0.0
    wsum = 0.0
    wall = 0.0
    for axis, va, vb in zip(axes, pop_a, pop_b):
        if len(va) != axis.n_bins or len(vb) != axis.n_bins:
            return 0.0, 0.0
        w = float(axis.weight)
        wall += w
        got = axis_similarity_measured(va, vb)
        if got is None:
            continue
        total += w * got
        wsum += w
    if wall <= 0.0:
        return 0.0, 0.0
    if wsum <= 0.0:
        return None, 0.0
    return total / wsum, wsum / wall


def population_similarity(
    pop_a: Sequence[Sequence[float]],
    pop_b: Sequence[Sequence[float]],
    axes: Sequence[PopAxis],
) -> Optional[float]:
    """Weighted mean of per-axis chance-corrected overlaps over the MEASURED axes.

    Returns None when no axis was measured on both sides (see `population_similarity_measured`);
    returns 0.0 on layout mismatch, which the caller reads as "population not applicable" and
    falls back to bins.  A self-comparison is 1.0 whenever at least one axis is informative.
    """
    sim, _cov = population_similarity_measured(pop_a, pop_b, axes)
    return sim


def aligned_population_similarity(
    pop_a: Sequence[Sequence[float]],
    pop_b: Sequence[Sequence[float]],
    axes: Sequence[PopAxis],
) -> Optional[float]:
    """The overlap over the axes BOTH sides actually carry.

    [P2] A class' population LAYOUT may declare more graded axes than a given writer has been
    taught to fill -- the CONTOUR_PEAK end-stop magnitude and the PEAK_CHAIN closure are exactly
    that case.  The strict comparison would then return a layout mismatch and SILENTLY disable
    the graded comparison for the whole class, so this skips the axes a side does not carry.

    [M39B / item 2] It also skips an axis either side left FLAT, and returns None when nothing is
    left: same rule as `population_similarity`, applied to the axes that exist on both sides.
    """
    if not pop_a or not pop_b or not axes:
        return 0.0
    total = 0.0
    wsum = 0.0
    n = 0
    for i, axis in enumerate(axes):
        if i >= len(pop_a) or i >= len(pop_b):
            continue
        va, vb = pop_a[i], pop_b[i]
        if len(va) != axis.n_bins or len(vb) != axis.n_bins:
            continue
        n += 1
        got = axis_similarity_measured(va, vb)
        if got is None:
            continue
        total += axis.weight * got
        wsum += axis.weight
    if n == 0:
        return 0.0
    if wsum <= 0.0:
        return None
    return total / wsum


def validate_population(pop: Sequence[Sequence[float]],
                        axes: Sequence[PopAxis]) -> None:
    """Contract check: one vector per axis, each of length axis.n_bins,
    non-negative and finite. Raises ValueError on violation."""
    if len(pop) != len(axes):
        raise ValueError(
            f"population has {len(pop)} axes but {len(axes)} were declared")
    for axis, v in zip(axes, pop):
        if len(v) != axis.n_bins:
            raise ValueError(
                f"axis {axis.name!r}: vector length {len(v)} != n_bins "
                f"{axis.n_bins}")
        for a in v:
            if not math.isfinite(a) or a < 0.0:
                raise ValueError(
                    f"axis {axis.name!r}: activity must be finite and >= 0")


def population_overlap_matrix(pop_a: Sequence[Sequence[Sequence[float]]],
                              pop_b: Sequence[Sequence[Sequence[float]]],
                              axes: Sequence["PopAxis"]) -> np.ndarray:
    """[M48 / SEED] The same reading `population_similarity_measured` gives, for EVERY pair.

    Pairwise loops over populations are what kept a pooled similarity out of the matcher: a
    200 x 200 candidate rectangle is 40 000 pairs and each pair walks eight axes in Python.  This is
    the matrix form of the SAME arithmetic -- centred cosine per axis (the uniform null), the flat
    axis excluded on either side, the weighted mean over the axes both sides measured, 0.0 where
    nothing was measured -- so `population_similarity_measured(a, b)` and
    `population_overlap_matrix([a], [b], axes)[0, 0]` agree to floating-point tolerance.

    Returns an (nA, nB) array in [0, 1].  It is a COMPARISON, never a score: callers that admit a
    cell on it must say so (`matching/placement_pool.py`).
    """
    na, nb = len(pop_a), len(pop_b)
    if na == 0 or nb == 0:
        return np.zeros((na, nb), dtype=np.float64)
    total = np.zeros((na, nb), dtype=np.float64)
    wsum = np.zeros((na, nb), dtype=np.float64)
    for k, axis in enumerate(axes):
        #: ragged by construction (an axis of 12 bins beside axes of 8): one array PER AXIS
        try:
            pa = np.asarray([list(p[k]) for p in pop_a], dtype=np.float64)
            pb = np.asarray([list(p[k]) for p in pop_b], dtype=np.float64)
        except (IndexError, TypeError, ValueError):
            return np.zeros((na, nb), dtype=np.float64)
        if pa.ndim != 2 or pb.ndim != 2 or pa.shape[1] != pb.shape[1]:
            return np.zeros((na, nb), dtype=np.float64)
        ca = pa - pa.mean(axis=1, keepdims=True)
        cb = pb - pb.mean(axis=1, keepdims=True)
        #: "informative" is the centred form's own test, vectorised (tolerance as in `_informative`)
        ia = (ca.max(axis=1) > 1e-12) | (ca.min(axis=1) < -1e-12)
        ib = (cb.max(axis=1) > 1e-12) | (cb.min(axis=1) < -1e-12)
        va = np.einsum("ij,ij->i", ca, ca)
        vb = np.einsum("ij,ij->i", cb, cb)
        num = ca @ cb.T
        den = np.sqrt(np.outer(va, vb))
        with np.errstate(divide="ignore", invalid="ignore"):
            cos = np.where(den > 1e-18, num / den, 0.0)
        cos = np.clip(cos, -1.0, 1.0)
        measured = np.outer(ia, ib)
        w = float(getattr(axis, "weight", 1.0))
        total += np.where(measured, w * np.clip(cos, 0.0, None), 0.0)
        wsum += np.where(measured, w, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(wsum > 0.0, total / wsum, 0.0)
    return np.clip(out, 0.0, 1.0)
