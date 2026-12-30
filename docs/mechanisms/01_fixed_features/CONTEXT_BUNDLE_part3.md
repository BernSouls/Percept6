        # on spiky arrays (one dominant sample), and a hand-built
        # polarity_split need not be in range either -- clamp both
        # branches onto the declared span before classifying.
        normalized = min(1.0, max(-1.0, float(normalized)))
        if normalized > P.POLARITY_ON_THRESHOLD:
            return 2, float(normalized)
        if normalized < -P.POLARITY_ON_THRESHOLD:
            return 0, float(normalized)
        return 1, float(normalized)



def compute_polarity_bin(observation, u):
    """[Option (b) directive] Polarity class for one anchor, or None.

    The classification itself is `PolarityLens._anchor_polarity` -- this
    wrapper exists so a second lens reuses it verbatim (one implementation,
    two entry shapes: per-anchor accessor here; the lens's own
    per-detection path there). Returns None when the anchor carries no
    Gabor response, which is the "not derivable -> skip" case: callers
    must NOT default to balanced (1).
    """
    getter = getattr(observation, "get_gabor_responses", None)
    if getter is None:
        return None
    g = getter(u)
    if g is None:
        return None
    return PolarityLens._anchor_polarity(g)


```

### `lenses/chain_lens.py:1-449`

```python
"""lenses/chain_lens.py -- [A5] ChainLens.

Groups the continuous contour field's peaks into chains via
`perception.chain_formation.form_chains` and emits one PEAK_CHAIN detection
per chain, with rho roles linking it to its member CONTOUR_PEAKs.

Why this exists
---------------
`form_chains` returns (indices, is_ring) tuples. A bare tuple is not visible
to the graph: this lens emits a canonical chain detection with explicit
membership roles. PeakLens owns member peak detections; the Binder resolves
those roles into containment edges (container -> member).

Anchor scheme
-------------
Peak and chain anchors are computed from their index in the field output, so
any lens can reference one without a lookup table:

    peak  i            -> PEAK_ANCHOR_BASE + i
    chain ordinal k    -> PEAK_ANCHOR_BASE + CHAIN_ANCHOR_OFFSET + k

PEAK_ANCHOR_BASE is far above any pipeline-internal anchor counter, so the
field's anchors cannot collide with region anchors or binder synthesised
anchors.

Signature (arity 6, registered in core/registries.py)
----------------------------------------------------
    0 n_peaks_bin          graded  0..15   min(15, len(members))
    1 mean_theta_bin       circular 12     circular mean of member thetas
    2 theta_var_bin        graded  0..7    1 - |R_bar| bounded circular spread
    3 closure_bin          binary          from form_chains' ring flag
    4 curvature_summary_bin graded 0..7    mean |signed_curvature|
    5 length_bin           graded  0..7    total length / (8 * median_wavelength)

Slot 1 is circular: CONTOUR_PEAK's theta axis is pi-periodic, so the mean is
computed on doubled angles and folded back, and the bin is taken modulo 12 to
satisfy the registry's N/2 range convention (range 6.0 over cycle 12).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import parameters as P
from core.types import (  # noqa: F401
    Detection,
    TypedSignature,
)
from perception.chain_formation import form_chains
from lenses.peak_lens import field_for_observation
from lenses.derived_base import (  # noqa: F401
    HigherLens,
)

K_CHAIN = "PEAK_CHAIN"
CLASS_CHAIN = "PEAK_CHAIN"
RELATION_CHAIN = "CHAIN_PROFILE"

# arity-6 slot bin counts
N_PEAKS_BINS = 16        # slot 0 max, clipped to 15
N_THETA_BINS = 12        # slot 1: circular bins over [0, pi)
N_VAR_BINS = 8           # slot 2 max, clipped to 7
N_CURV_BINS = 8          # slot 4 max, clipped to 7
N_LEN_BINS = 8           # slot 5 max, clipped to 7

# length normalisation: a full chain of 8 wavelengths fills the top bin.
LEN_FULL_WAVELENGTHS = 8.0


def _circular_mean_theta(thetas: List[float]) -> Optional[float]:
    """Circular mean of orientations on the pi-periodic axis, in [0, pi).

    Doubling maps each orientation onto the 2*pi circle, where an ordinary
    mean is well defined, then halving folds back to the orientation axis.
    Returns None when no member has a usable theta.
    """
    if not thetas:
        return None
    s = sum(math.sin(2.0 * t) for t in thetas)
    c = sum(math.cos(2.0 * t) for t in thetas)
    if abs(s) < 1e-12 and abs(c) < 1e-12:
        return None
    mean = 0.5 * math.atan2(s, c)
    return mean % math.pi


def _circular_spread_bin(thetas: List[float]) -> int:
    """Circular spread of orientations mapped to 0..7.

    Uses the resultant length R_bar of the doubled angles: R_bar == 1 means
    all members agree, 0 means uniformly spread. `1 - R_bar` is therefore a
    0..1 concentration-to-uniform measure, which is what the bin encodes.
    Falls back to 0 (tightly grouped) for a degenerate empty-or-opposing set.
    """
    if not thetas:
        return 0
    s = sum(math.sin(2.0 * t) for t in thetas) / len(thetas)
    c = sum(math.cos(2.0 * t) for t in thetas) / len(thetas)
    r_bar = math.hypot(s, c)
    spread = 1.0 - r_bar
    if not math.isfinite(spread):
        return 0
    spread = min(1.0, max(0.0, spread))
    q = int(spread * N_VAR_BINS)
    return min(N_VAR_BINS - 1, max(0, q))



def _clip_bin(value: Any, n_bins: int, lo: float = 0.0,
              hi: float = 1.0) -> int:
    """Clip a float into [lo, hi] and bin it into n_bins slots."""
    # [Audit-2] bool is an int subclass (True would bin as 1.0) and a
    # degenerate span has no bins to land in: both read as 0, matching
    # corner_lens._clip_bin.
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or hi <= lo or not math.isfinite(float(value)):
        return 0
    v = min(hi, max(lo, float(value)))
    q = int(math.floor((v - lo) / ((hi - lo) / float(n_bins))))
    return min(n_bins - 1, max(0, q))


def _peak_anchor(index: int) -> int:
    return int(P.PEAK_ANCHOR_BASE) + int(index)


def _chain_anchor(ordinal: int) -> int:
    return int(P.PEAK_ANCHOR_BASE) + int(P.CHAIN_ANCHOR_OFFSET) + int(ordinal)


class ChainLens(HigherLens):
    """[A5] Field peak chains. Emits PEAK_CHAIN detections.

    Reads the continuous contour field (peaks + end-stop), groups its peaks
    into chains with perception.chain_formation.form_chains, and emits one
    PEAK_CHAIN per chain with member roles pointing at the member peaks'
    computed anchors. Members are consumed by the Binder's
    `_run_peak_chain_orientation`, which turns them into CONTOUR_ORIENTATION
    containment edges.
    """

    def __init__(self) -> None:
        super().__init__()
        self._candidates_evaluated = 0
        self._field_rebuilt = 0
        self._no_luminance = 0
        self._field_missing = 0

    def get_diagnostics(self) -> Dict[str, int]:
        return {
            "emitted_total": self._emitted_total,
            "candidates_evaluated": self._candidates_evaluated,
            "field_rebuilt": self._field_rebuilt,
            "field_missing": self._field_missing,
        }

    # -- field access -----------------------------------------------------
    def _field_output(self, observation: Any,
                      luminance: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """Consume V1's cached field, or compute one on direct invocation."""
        cached = (getattr(observation, "_contour_field_cache", None)
                  if observation is not None else None)
        if not isinstance(cached, dict):
            self._field_rebuilt += 1
        field = field_for_observation(observation, luminance)
        if field is None:
            self._field_missing += 1
        return field

    @staticmethod
    def _median_wavelength(field: Dict[str, Any]) -> Optional[float]:
        """Median wavelength of the field's spatial-frequency band."""
        sfs = field.get("sfs")
        if sfs is None:
            return None
        arr = np.asarray(sfs, dtype=np.float64).ravel()
        if arr.size == 0:
            return None
        wavelengths = 1.0 / np.maximum(arr, 1e-6)
        wl = float(np.median(wavelengths))
        if not math.isfinite(wl) or wl <= 0.0:
            return None
        return wl

    # -- HigherLens API ---------------------------------------------------
    def step(
        self,
        t: int,
        concept_graph: Any,
        sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]],
        current_detections: Dict[str, List[Detection]],
        extraction_scale: float = 0.0,
        envelope_mask: Optional[
            Tuple[Tuple[float, float, float, float], ...]
        ] = None,
        observation: Optional[Any] = None,
        luminance: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[Detection]:
        if observation is None and luminance is None:
            # Nothing to extract from: neither an observation to inspect
            # nor an image plane. Explicit luminance is sufficient on its
            # own so callers on the region-construction path (which discard
            # the image) can still drive the lens.
            return []

        field = self._field_output(observation, luminance=luminance)
        if field is None:
            return []

        peaks: List[Dict[str, Any]] = list(field.get("peaks") or [])
        if not peaks:
            return []

        median_wl = self._median_wavelength(field)
        if median_wl is None:
            return []

        try:
            # [Q1] The geometric, corner, end-stop and link-support rules all
            # come from the field the peaks were extracted from, so the
            # integration array and the spatial frequencies travel with the
            # call. Without them the support rule is skipped and recall is
            # whatever the geometric rules alone give.
            # [AF RE-DERIVATION, Round 6] Link support reads the DRIVING
            # (pre-facilitation) field: the association field is modulatory and
            # must not inflate the support statistic, which is a ratio of
            # evidence along the segment to endpoint evidence.
            support_field = field.get("integration_driving")
            if support_field is None:
                support_field = field["integration"]
            from lenses.derived_common import endstopped_map_for
            emap = endstopped_map_for(observation)
            # [R-D3] The chord gate's evidence is the endstopped map from
            # `endstopped_map_for` (the matched-orientation endstopped map's
            # rel_best plane + open-side sign, computed once per observation).
            # When the observation carries no Gabor complex cache
            # (region-construction path) the chord gate abstains — every
            # candidate pair passes.
            # [C] The CONTINUOUS orientation per peak, read from the
            # field's own energy envelope. It goes to the chain's
            # ALIGNMENT rule (so the 35-degree tolerance is applied to a
            # graded angle, not a 15-degree argmax) and to the chain's
            # circular mean and spread.
            orientations = None
            try:
                from perception.chain_formation import (
                    continuous_orientations)
                _cplx = field.get("complex")
                if _cplx is not None:
                    # [B38] `sfs` selects the field's median-wavelength channel:
                    # the peak's own `sf_idx` is the argmax of the RAW
                    # integration over scales and is the coarsest channel for
                    # every peak, where a neighbouring structure inside the
                    # filter's support decides the orientation.
                    orientations = continuous_orientations(
                        np.asarray(_cplx, dtype=np.float64), peaks,
                        sfs=np.asarray(field["sfs"], dtype=np.float64))
            except Exception:
                orientations = None
            chains = form_chains(peaks, emap, median_wl,
                                 integration=np.asarray(support_field),
                                 sfs=np.asarray(field["sfs"],
                                                dtype=np.float64),
                                 orientations=orientations)
        except ValueError:
            # form_chains raises on a non-positive median wavelength or a
            # malformed end-stop shape; both mean "no usable field".
            return []

        emitted: List[Detection] = []

        # Peak anchor positions are owned by PeakLens, which emits the
        # CONTOUR_PEAK detections and populates anchor_positions itself.
        # This lens READS them (through member_positions in
        # perception.chain_polylines) rather than writing them: a second
        # writer would silently mask an ordering or anchor bug in the owner.

        # CONTOUR_PEAK detections are owned by the earlier PeakLens.
        for ordinal, (members, is_ring) in enumerate(chains):
            self._candidates_evaluated += 1
            if not members:
                continue

            if orientations is not None and len(orientations) == len(peaks):
                member_thetas = [float(orientations[i]) for i in members]
            else:
                member_thetas = [float(peaks[i].get("theta", 0.0))
                                 for i in members]
            slot0 = float(min(15, len(members)))

            # Slot 1: circular mean folded onto the 12-bin orientation axis.
            # +1e-9: the field emits channel angles EXACTLY on bin boundaries
            # (it * pi / 12), so float noise in the circular mean alone decided
            # between neighbouring bins (channels 5, 7, 8, 10, 11 landed one bin
            # low). Same guard as v2.py [A4#5].
            mean_theta = _circular_mean_theta(member_thetas)
            slot1 = float(int(math.floor(mean_theta * N_THETA_BINS / math.pi + 1e-9))
                          % N_THETA_BINS) if mean_theta is not None else 0.0

            # Slot 2: circular spread (0 = all members agree).
            slot2 = float(_circular_spread_bin(member_thetas))

            # Slot 3: closure flag from form_chains.
            # [P1-7] THE CLOSURE IS TOPOLOGICAL, NOT A GRADIENT. "Open" and
            # "closed" are two states of a property, not two points on a
            # scale: there is no quantity between them, so the slot stays a
            # FLAG (0 open, 1 closed) and is never dressed up as a
            # gradient. The graded companion of a chain is the ENSEMBLE's
            # evidence (the member orientation distribution, the member
            # curvature mixture, the normalised length), which the
            # population carries; the closure is a separate, binary fact.
            # [A5] The population layout (core.registries.POPULATION_AXES)
            # declares a two-level `closure` axis for it, and this writer
            # fills it below with the ONE-HOT activity of the level the
            # chain has.  It used to write three axes against that
            # four-axis layout, so every chain comparison fell back to the
            # aligned (skip-the-missing-axis) path.
            slot3 = 1.0 if is_ring else 0.0

            # Slot 4: mean |signed curvature| over members.
            curv_vals = []
            for i in members:
                v = peaks[i].get("signed_curvature", 0.0)
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    curv_vals.append(abs(float(v)))
            curv_mean = (sum(curv_vals) / len(curv_vals)) if curv_vals else 0.0
            slot4 = float(_clip_bin(curv_mean, N_CURV_BINS, 0.0, 1.0))

            # Slot 5: total chain length, in units of 8 wavelengths.
            length = 0.0
            for a, b in zip(members, members[1:]):
                pa, pb = peaks[a], peaks[b]
                length += math.hypot(float(pa.get("x", 0)) - float(pb.get("x", 0)),
                                     float(pa.get("y", 0)) - float(pb.get("y", 0)))
            if is_ring and len(members) >= 3:
                # The closing chord members[-1] -> members[0] is a real
                # arc of the chain: leaving it out shortchanges ring reach.
                pa, pb = peaks[members[-1]], peaks[members[0]]
                length += math.hypot(float(pa.get("x", 0)) - float(pb.get("x", 0)),
                                     float(pa.get("y", 0)) - float(pb.get("y", 0)))
            len_frac = length / (LEN_FULL_WAVELENGTHS * median_wl)
            slot5 = float(_clip_bin(len_frac, N_LEN_BINS, 0.0, 1.0))

            # [POPULATION CODING] The ensemble is a break-stable DISTRIBUTION of
            # evidence, not one collapsed number: the orientation axis holds the
            # mixture of member orientations (so a spread-out chain is faithful),
            # the curvature axis the mixture of member |curvature|, and the length
            # axis a bump on the normalised length. Bins above stay the index.
            from core.population import soft_bump_bins, mixture_bins
            from core.registries import population_axis
            # [U22] distributions stay distributions (a mixture per axis is
            # the right construct for an ensemble); what changes is that each
            # axis is fetched BY NAME, not by its index in the layout.
            _ax_theta = population_axis(CLASS_CHAIN, "theta_dist")
            _ax_curv = population_axis(CLASS_CHAIN, "curvature")
            _ax_len = population_axis(CLASS_CHAIN, "length")
            _ax_closure = population_axis(CLASS_CHAIN, "closure")
            if _ax_theta is None or _ax_curv is None or _ax_len is None:
                population = ()
            else:
                theta_centers = [((t % math.pi) / math.pi) * N_THETA_BINS
                                 for t in member_thetas]
                curv_centers = [min(1.0, v) * (N_CURV_BINS - 1) for v in curv_vals]
                population = (
                    mixture_bins(theta_centers, _ax_theta),
                    mixture_bins(curv_centers, _ax_curv),
                    soft_bump_bins(min(1.0, max(0.0, len_frac)) * (N_LEN_BINS - 1),
                                   _ax_len),
                )
                if _ax_closure is not None:
                    # [A5] Closure is topological: the chain returns to its
                    # start (level 1) or it does not (level 0).  There is no
                    # quantity between the two, so the activity is one-hot,
                    # not a tuning bump: two chains of the same level
                    # overlap at 1.0, a closed and an open chain at 0.0.
                    _level = 1 if is_ring else 0
                    population = population + (tuple(
                        1.0 if j == _level else 0.0
                        for j in range(_ax_closure.n_bins)),)

            sigma = TypedSignature(
                kind="CANONICAL",
                class_=CLASS_CHAIN,
                relation=RELATION_CHAIN,
                quantized=(slot0, slot1, slot2, slot3, slot4, slot5),
                population=population,
            )

            anchor = _chain_anchor(ordinal)

            # Member roles: the anchor scheme is index-derived, so the role
            # target is computable by any consumer without a lookup table.
            rho: Tuple[Tuple[str, Any, int, str], ...] = (
                ("entity", anchor, 0, "+"),
            )
            rho += tuple(
                ("member", _peak_anchor(i), k, "+")
                for k, i in enumerate(members)
            )

            if isinstance(anchor_positions, dict):
                xs = [float(peaks[i].get("x", 0.0)) for i in members]
                ys = [float(peaks[i].get("y", 0.0)) for i in members]
                anchor_positions[anchor] = (
                    sum(xs) / len(xs), sum(ys) / len(ys),
                )

            emitted.append(
                Detection(
                    k=K_CHAIN,
                    source_layer=1,
                    scale=0,
                    sigma=sigma,
                    alpha=anchor,
                    z=1.0,
                    t=t,
                    rho=rho,
                )
            )

        self._emitted_total += len(emitted)
        return emitted


if __name__ == "__main__":
    import sys

    def _selftest() -> int:
        import perception.observation_2d as obs_mod

        img = np.zeros((64, 64, 3), dtype=np.float32)
        for i in range(8, 56):
            img[32, i, 0] = 1.0
        obs = obs_mod.Observation2D.from_image(
            img, contours=None, rich=False
        )
        lens = ChainLens()
        dets = lens.step(0, None, None, {}, None, {}, observation=obs)
        print("emitted=%d diagnostics=%s"
              % (len(dets), lens.get_diagnostics()))
        for d in dets[:3]:
            print(" ", d.sigma.quantized, "rho=%d" % len(d.rho))
        return 0

    sys.exit(_selftest())

```

### `lenses/corner_lens.py:1-239`

```python
"""lenses/corner_lens.py -- [Phase 1] CornerLens.

Emits one CORNER typed node per LOCAL TURN-ANGLE EXTREMUM along a boundary
chain. This is the corners arm of the Phase 1 singular-point representation:
junctions (`JunctionLens`) and end-stops (`EndStoppedLens`) already exist as
typed nodes; corners existed only as `CONTOUR` slot 5 (`corner_count_bin`), a
summary, never a node.

DERIVED FROM THE CONTINUOUS FIELD + CHAIN RELATIONS, NOT THE SHOCK GRAPH. The
lens reads the PEAK_CHAIN detections that `ChainLens` formed from the
continuous contour field's peaks (perception/chain_formation.form_chains) and
walks each chain's member order; a corner is a member whose tangent turn to its
chain neighbours is at least as sharp as both of theirs (a turn-ANGLE extremum)
and exceeds `CORNER_MIN_TURN`. Nothing here touches the dead shock structure.

Signature (arity 4, registered in core/registries.py):
    0 turn_mag_bin   graded 0..7   |signed turn| over [0, pi]
    1 orient_bin     circular 12   corner-bisector orientation over [0, pi)
    2 prom_bin       graded 0..7   local prominence over [0, pi/2]
    3 scale_bin      graded 0..7   corner arm length / (8 * extraction_scale)

The anchor scheme mirrors the peak/chain one: the corner anchor is derived from
its emission ordinal, so any consumer can compute it, and it lives in the same
far-above-the-pipeline band (`PEAK_ANCHOR_BASE + CORNER_ANCHOR_OFFSET + k`).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import parameters as P
from core.hashing import _detection_sort_key, clamp
from core.registries import population_from_values
from core.types import (  # noqa: F401
    Detection,
    TypedSignature,
)
from lenses.derived_base import HigherLens
from perception.chain_polylines import (
    chain_is_closed,
    order_ring_positions,
)

K_CORNER = "Corner"
CLASS_CORNER = "CORNER"
RELATION_CORNER = "CORNER_PROFILE"

#: slot 1 is a circular orientation axis with a 12-bin cycle over [0, pi).
N_ORIENT_BINS = 12
#: graded slot bin count (slots 0, 2, 3).
N_GRADED_BINS = 8
#: Arm length that fills the top scale bin, in wavelengths.
CORNER_FULL_ARM_WAVELENGTHS = 8.0


def _clip_bin(value: float, n_bins: int, lo: float, hi: float) -> int:
    """Clip `value` into [lo, hi] and floor-bin it into n_bins slots."""
    if not math.isfinite(value) or hi <= lo:
        return 0
    v = min(hi, max(lo, value))
    q = int(math.floor((v - lo) / ((hi - lo) / float(n_bins))))
    return min(n_bins - 1, max(0, q))


def _corner_anchor(ordinal: int) -> int:
    return int(P.PEAK_ANCHOR_BASE) + int(P.CORNER_ANCHOR_OFFSET) + int(ordinal)


def _turn_and_bisector(a: Tuple[float, float],
                       b: Tuple[float, float],
                       c: Tuple[float, float]) -> Tuple[float, float]:
    """(signed turn, bisector orientation) at vertex b.

    `signed_turn` is the angle from the incoming step (a->b) to the outgoing
    step (b->c) in (-pi, pi]; `bisector` is the orientation of the external
    angle bisector (the direction a corner "opens" toward) folded onto
    [0, pi). A straight vertex has an ill-defined bisector, so it falls back
    to the tangent direction rotated +90 deg; its turn is ~0 and it is not a
    corner anyway.
    """
    v1x, v1y = b[0] - a[0], b[1] - a[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0, 0.0
    turn = math.atan2(v1x * v2y - v1y * v2x, v1x * v2x + v1y * v2y)
    # External-angle bisector: from b toward a, plus from b toward c.
    e1x, e1y = -v1x / n1, -v1y / n1
    e2x, e2y = v2x / n2, v2y / n2
    bx, by = e1x + e2x, e1y + e2y
    bn = math.hypot(bx, by)
    if bn < 1e-9:
        bx, by = -v1y / n1, v1x / n1
    return turn, math.atan2(by, bx) % math.pi


class CornerLens(HigherLens):
    """[Phase 1] Boundary corners as typed nodes (chain turn extrema)."""

    def __init__(self) -> None:
        super().__init__()

    def get_diagnostics(self) -> Dict[str, int]:
        diag = super().get_diagnostics()
        diag["emitted_total"] = self._emitted_total
        diag["candidates_evaluated"] = self._candidates_evaluated
        return diag

    def step(
        self,
        t: int,
        concept_graph: Any = None,
        sig_provider: Any = None,
        anchor_positions: Optional[Dict[Any, Tuple[float, ...]]] = None,
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]] = None,
        current_detections: Optional[Dict[str, List[Detection]]] = None,
        extraction_scale: float = 0.0,
        envelope_mask: Optional[Tuple[Tuple[float, float, float, float], ...]] = None,
        observation: Any = None,
        **kwargs: Any,
    ) -> List[Detection]:
        if not anchor_positions or not current_detections:
            return []
        chains = sorted(current_detections.get("PEAK_CHAIN", ()),
                        key=_detection_sort_key)
        if not chains:
            return []

        min_turn = float(P.CORNER_MIN_TURN)
        emitted: List[Detection] = []
        ordinal = 0
        for det in chains:
            members = [r[1] for r in (getattr(det, "rho", ()) or ())
                       if len(r) >= 2 and r[0] == "member"]
            pts: List[Tuple[float, float]] = []
            ok = True
            for m in members:
                p = anchor_positions.get(m)
                if p is None or len(p) < 2:
                    ok = False
                    break
                pts.append((float(p[0]), float(p[1])))
            if not ok or len(pts) < 3:
                continue
            self._candidates_evaluated += 1

            q = getattr(getattr(det, "sigma", None), "quantized", None) or ()
            closed = chain_is_closed(det)
            n = len(pts)
            if closed:
                # [F5] A closed chain's members arrive in INDEX order -- a
                # zig-zag through the ring -- so every turn computed on
                # them described the member numbering, not the contour.
                # The traversal order is recovered from the geometry.
                order = order_ring_positions(pts, list(range(n)),
                                      link_order=list(range(n)))
                if order:
                    pts = [pts[i] for i in order]
                    members = [members[i] for i in order]
            if closed:
                idx_range = range(n)          # every member, wrapping
            else:
                idx_range = range(1, n - 1)   # endpoints have no both-sides turn

            turns: Dict[int, Tuple[float, float]] = {}
            for k in idx_range:
                a = pts[(k - 1) % n]
                b = pts[k % n]
                c = pts[(k + 1) % n]
                turns[k] = _turn_and_bisector(a, b, c)

            for k, (turn, bisector) in turns.items():
                mag = abs(turn)
                if mag < min_turn:
                    continue
                # Turn-ANGLE extremum: at least as sharp as BOTH chain
                # neighbours. Non-strict, so a regular polygon (all turns
                # equal) keeps every vertex as a corner while a vertex tucked
                # beside a sharper one is suppressed.
                prev = turns.get((k - 1) % n)[0] if closed or k - 1 in turns else None
                nxt = turns.get((k + 1) % n)[0] if closed or k + 1 in turns else None
                nb = [abs(v) for v in (prev, nxt) if v is not None]
                if nb and mag < max(nb):
                    continue
                prom = mag - (max(nb) if nb else 0.0)

                turn_bin = float(_clip_bin(mag, N_GRADED_BINS, 0.0, math.pi))
                orient_bin = float(
                    int(math.floor(bisector * N_ORIENT_BINS / math.pi))
                    % N_ORIENT_BINS)
                prom_bin = float(_clip_bin(prom, N_GRADED_BINS, 0.0, math.pi / 2.0))
                if extraction_scale > 0.0:
                    a = pts[(k - 1) % n]
                    b = pts[k % n]
                    c = pts[(k + 1) % n]
                    arm = min(math.hypot(b[0] - a[0], b[1] - a[1]),
                              math.hypot(c[0] - b[0], c[1] - b[1]))
                    arm_frac = arm / (CORNER_FULL_ARM_WAVELENGTHS * extraction_scale)
                    scale_bin = float(_clip_bin(arm_frac, N_GRADED_BINS, 0.0, 1.0))
                else:
                    arm_frac = 0.0
                    scale_bin = 0.0

                slots = (turn_bin, orient_bin, prom_bin, scale_bin)
                # [GRADED POPULATION] The population is built from the
                # CONTINUOUS measurements (the turn magnitude, the bisector
                # orientation, the prominence and the arm fraction), not from
                # the bins: the bins are the lookup key, the activity vector
                # carries the sub-bin position the bin throws away.
                pop = population_from_values("CORNER", (mag, bisector, prom,
                                                         arm_frac))
                anchor = _corner_anchor(ordinal)
                ordinal += 1
                b = pts[k % n]
                if isinstance(anchor_positions, dict):
                    anchor_positions[anchor] = (b[0], b[1])
                emitted.append(Detection(
                    k=K_CORNER,
                    source_layer=1,
                    scale=0,
                    sigma=TypedSignature(
                        kind="CANONICAL",
                        class_=CLASS_CORNER,
                        relation=RELATION_CORNER,
                        quantized=slots,
                        population=pop,
                    ),
                    alpha=anchor,
                    z=float(clamp(mag / math.pi, 0.0, 1.0)),
                    t=t,
                    rho=(("entity", anchor, 0, "+"),
                         ("chain", getattr(det, "alpha", None), 0, "+"),
                         ("vertex", members[k % n], int(k), "+")),
                ))

        self._emitted_total += len(emitted)
        return emitted


```

### `lenses/derived_base.py:1-260`

```python
"""lenses/derived_base.py -- extracted from derived.py
(Move 3.5).

MOVE ONLY: whole top-level statements, verbatim.
"""
from __future__ import annotations

import math

import numpy as np
from typing import Any, Dict, List, Optional, Tuple
import parameters as P
from core.hashing import (  # noqa: F401
    clamp,
    hash_64,
    serialize_int,
    serialize_tuple,
)
from core.quantize import (  # noqa: F401
    q_linear,
)
from lenses.derived_common import (  # noqa: F401
    compute_endstopped_map,
)
from core.types import (  # noqa: F401
    Detection,
    TypedSignature,
)
from core.registries import population_from_values  # noqa: F401

class HigherLens:
    """Base class for all higher lenses. Each subclass initializes its
    per-instance counters in __init__ and implements step()."""

    def __init__(self) -> None:
        self._emitted_total: int = 0
        self._skipped_no_position: int = 0
        self._skipped_no_content: int = 0
        self._skipped_no_color: int = 0
        self._skipped_no_size: int = 0
        self._skipped_no_component: int = 0
        # [PHASE F] Content detections excluded from Part pooling by the
        # BorderOwnership figure-ground gate (ground side of a boundary).
        self._skipped_ground_side: int = 0
        # [PHASE B] Step 5. Candidates that passed every structural pre-check
        # and so reached the signature/emission stage. This is the
        # diagnostic that distinguishes "the lens found nothing to work
        # with" (candidates == 0) from "the lens found candidates and threw
        # all of them away" (candidates > 0, emitted == 0) — the second is a
        # bug, the first is usually just a quiet scene.
        self._candidates_evaluated: int = 0

    def step(
        self,
        t: int,
        concept_graph: Any,
        sig_provider: Any,
        anchor_positions: Dict[Any, Tuple[float, ...]],
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]],
        current_detections: Dict[str, List[Detection]],
        extraction_scale: float = 0.0,
        envelope_mask: Optional[
            Tuple[Tuple[float, float, float, float], ...]
        ] = None,
        observation: Optional[Any] = None,
        update_homeostasis: bool = True,
        object_envelope: Optional[
            Tuple[float, float, float, float]
        ] = None,
        scale_level: int = 0,
    ) -> List[Detection]:
        raise NotImplementedError

    def get_diagnostics(self) -> Dict[str, int]:
        return {
            "emitted_total": self._emitted_total,
            "skipped_no_position": self._skipped_no_position,
            "skipped_no_content": self._skipped_no_content,
            "skipped_no_color": self._skipped_no_color,
            "skipped_no_size": self._skipped_no_size,
            "skipped_no_component": self._skipped_no_component,
            "skipped_ground_side": self._skipped_ground_side,
        }

class EndStoppedLens(HigherLens):
    """[D1] Hypercomplex (End-Stopped) Lens.
    Emits ENDSTOPPED detections at termination peaks."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._emitted_total = 0
        self._candidates_evaluated = 0

    def step(
        self,
        t: int,
        concept_graph: Any = None,
        sig_provider: Any = None,
        anchor_positions: Optional[Dict[Any, Tuple[float, ...]]] = None,
        anchor_velocities: Optional[Dict[Any, Tuple[float, ...]]] = None,
        current_detections: Optional[Dict[str, List[Detection]]] = None,
        extraction_scale: float = 0.0,
        envelope_mask: Optional[Tuple[Tuple[float, float, float, float], ...]] = None,
        observation: Any = None,
        **kwargs: Any,
    ) -> List[Detection]:
        if observation is None:
            return []

        Eg = getattr(observation, "_gabor_complex", None)
        if Eg is None:
            return []

        thetas = getattr(observation, "_gabor_thetas", None)
        sfs = getattr(observation, "_gabor_sfs", None)
        if thetas is None or sfs is None:
            return []

        from scipy.ndimage import maximum_filter

        gmax = float(Eg.max()) if Eg.size > 0 else 0.0
        if gmax < 1e-6:
            return []

        # [M57 / 3.2] WHICH LENGTH WAS THE CONSTANT.  The end-stopped flank length is
        # `L_opt = kappa * GABOR_SIGMA_X_FRAC / sf`, i.e. it is already expressed in units of
        # the BANK's kernel, and the bank is built at `_front_end_scale(h, w)` -- so the FLANK
        # already tracks the frame and multiplying kappa by that scale again would make the
        # receptive field shrink as the image grows.
        #
        # The NMS WINDOW and the rim are the pixel quantities: `L_px = kappa * 3` is a constant
        # 4.5 px whatever the frame, so at 128 px the window suppressed a 3x3 region of an object
        # that occupies half the image, while at 512 it was a 4.5 px speck on an object ten times
        # larger and every ripple of the response survived.  Measured on one synthetic object at
        # 128/256/512 px, terminations per object: constant window 43 / 218 / 410 (2.0x more at
        # 512 than at 128); window scaled with the frame 266 / 218 / 146 (1.8x the other way);
        # window scaled and rim NOT scaled (the rim is a border guard, a pixel safety margin, not
        # a property of the object) 154 / 218 / 155.  That last one is the fix.
        _fe_scale = 1.0
        try:
            from perception.contour_field import front_end_scale as _fes
            _h, _w = int(Eg.shape[-2]), int(Eg.shape[-1])
            _fe_scale = float(_fes(_h, _w))
        except Exception:                                        # pragma: no cover - defensive
            _fe_scale = 1.0
        # THE NMS WINDOW AND THE RIM ARE DIFFERENT KINDS OF QUANTITY.  The window is how
        # far apart on the OBJECT two terminations must be, so it is the flank length times
        # the frame scale; the rim is a BORDER GUARD -- a safety margin from the pad band,
        # a pure pixel count -- so it is the flank length alone, unscaled.  Scaling both was
        # measured (one synthetic object at 128/256/512 px): 0.67 / 1.00 / 3.11 relative
        # terminations, i.e. it moved the problem instead of fixing it; the window alone
        # gives 1.22 / 1.00 / 0.67, and the two effects are what the combined 2.04 / 1.00 /
        # 1.41 was.  What remains is the discrete peak map (a 3 px window on a 512 px frame
        # cannot resolve the object's own 4-px-apart ripples), which this lens does not own:
        # the FIELD's peak extraction decides it.
        _kappa = float(P.ENDSTOP_FLANK_KAPPA)

        rel_s, rel_d, side = compute_endstopped_map(
            Eg, thetas, sfs, kappa=_kappa
        )

        energy_ok = Eg >= P.ENDSTOP_ENERGY_FRAC * gmax
        rel_best = np.where(rel_d >= P.ENDSTOP_DOUBLE_RATIO * rel_s, rel_d, rel_s)
        win = np.max(np.where(energy_ok, rel_best, -np.inf), axis=(0, 1))

        L_px = max(1.0, _kappa * 3.0)
        # the NMS window is in pixels on the OBJECT, so it is the flank length times the
        # frame's own scale (`_fe_scale` is 1.0 at the 256x256 reference).
        size = max(3, int(round(P.ENDSTOP_NMS_MULT * L_px * _fe_scale)))
        # [Audit] strict positivity: on a flat plateau win == 0 everywhere
        # satisfies >= the max filter and emitted z=0 detections with no
        # terminator contrast at all.
        peaks = (win > 0.0) & (win >= maximum_filter(win, size=size)) & energy_ok.any(axis=(0, 1))

        rim = int(round(P.ENDSTOP_RIM_FRAC * L_px))
        if rim > 0:
            peaks[:rim, :] = False
            peaks[-rim:, :] = False
            peaks[:, :rim] = False
            peaks[:, -rim:] = False

        emitted: List[Detection] = []
        n_theta = P.ORIENTATION_N_THETA
        nsf = len(sfs)
        ys, xs = np.nonzero(peaks)
        self._candidates_evaluated += len(ys)
        for y, x in zip(ys.tolist(), xs.tolist()):
            # [Audit] argmax over energy-qualified channels only (win
            # already masks with -inf; the raw rel_best argmax could
            # pick a low-energy channel with a higher ratio).
            channel = int(np.argmax(np.where(
                energy_ok[:, :, y, x], rel_best[:, :, y, x], -np.inf)))
            it, isf = divmod(channel, rel_best.shape[1])
            rel_s_v = float(rel_s[it, isf, y, x])
            rel_d_v = float(rel_d[it, isf, y, x])
            strength = max(rel_s_v, rel_d_v)
            if rel_d_v >= P.ENDSTOP_DOUBLE_RATIO * rel_s_v:
                ends = 0
            else:
                ends = 2 if int(side[it, isf, y, x]) > 0 else 1

            theta_bin = int(round((it / max(len(thetas), 1)) * n_theta)) % n_theta
            sf_bin = q_linear(float(isf), 8, 0.0, float(max(nsf - 1, 1)))
            strength_bin = q_linear(clamp(strength, 0.0, 1.0), 8, 0.0, 1.0)

            syn = hash_64(
                serialize_tuple([
                    serialize_int(y),
                    serialize_int(x),
                    serialize_int(it),
                    serialize_int(isf),
                ])
            )
            if anchor_positions is not None and isinstance(anchor_positions, dict):
                anchor_positions[syn] = (float(x), float(y))

            _es_slots = (
                float(theta_bin),
                float(sf_bin),
                float(ends),
                float(strength_bin),
            )
            # [GRADED POPULATION] Built from the CONTINUOUS measurements: the
            # terminator's orientation (in radians), the scale index
            # (normalised), the SIGNED open side (-1 open toward -a, +1
            # toward +a, 0 no end) and the end-stop strength. The bins stay
            # the lookup key.
            _es_pop = population_from_values(
                "ENDSTOPPED",
                ((it / max(len(thetas), 1)) * math.pi,
                 (isf / max(nsf - 1, 1)),
                 (0.0 if ends == 0 else (1.0 if ends == 2 else -1.0)),
                 float(clamp(strength, 0.0, 1.0))))
            emitted.append(
                Detection(
                    k="EndStopped",
                    source_layer=0,
                    scale=0,
                    sigma=TypedSignature(
                        kind="CANONICAL",
                        class_="ENDSTOPPED",
                        relation="LINE_TERMINATION",
                        quantized=_es_slots,
                        population=_es_pop,
                    ),
                    alpha=syn,
                    z=strength,
                    t=t,
                    rho=(("entity", syn, 0, "+"),),
                )
            )
        self._emitted_total += len(emitted)
        return emitted

    def get_diagnostics(self) -> Dict[str, int]:
        return {
            "candidates_evaluated": self._candidates_evaluated,
            "emitted_total": self._emitted_total,
        }


```

### `lenses/derived_common.py:1-1224`

```python
"""lenses/derived_common.py -- shared constants and helpers for the derived lenses (Move 3.5, part 2)."""
from __future__ import annotations

import numpy as np
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple, Sequence
import parameters as P
from core.quantize import carrier_to_tangent  # noqa: F401
from core.slots import orientation_theta_radians  # noqa: F401
from core.registries import (  # noqa: F401
    CONSTITUTIONAL_RANGES,
)
from core.types import (  # noqa: F401
    Detection,
    EdgeType,
)
from core.spatial import _pos_dist  # noqa: F401
from perception.depth import (  # noqa: F401
    _extract_member_anchors,
)
from perception.filters import (  # noqa: F401
    _TINY,
)


EPSILON = 1e-9

# =============================================================================
# [P0-1] THE LENS INPUT CONTRACT -- ONE PLACE, READ BY THE PIPELINE
# =============================================================================
#
# The higher tier used to be a hand-written sequence in the Pipeline: the
# order in which the lenses ran, and the order in which their outputs were
# bound, lived in the Pipeline's code, and the set of detections each lens
# actually READ lived inside each lens. Two lists of the same fact, so they
# drifted: a lens could be scheduled before the lens it reads (and then
# quietly saw nothing), and nothing noticed.
#
# This table is the ONE declaration. For every higher lens it says:
#
#   name      the lens's name (the key the Pipeline uses);
#   attribute the Pipeline attribute that holds the lens instance;
#   produces  the detection kind the lens emits;
#   reads     EVERY detection kind the lens reads;
#   required  the input GROUPS without which the lens cannot emit anything.
#             A group is a tuple of ALTERNATIVE kinds (any-of); all groups
#             must be non-empty for the lens to run. A lens with no required
#             group reads the observation (the front end's own field), not
#             another lens's output.
#
# The Pipeline READS this table: it derives the tier's ORDER from it (a
# topological sort over "reads a kind another lens produces", with this
# table's order as the tie-break) and it checks the required inputs BEFORE
# a lens runs. So the order and the alarm cannot disagree with what the
# lenses actually read: there is one list.
#
# The order the sort produces (with the declaration order below as the
# tie-break) is the order the tier has always run in, so the derivation
# reproduces the shipped behaviour instead of replacing it.


# [U20 LEAD 3] THE JUNCTION FAMILIES.
#
# A junction is not one feature: what a Corner, a T and a Y SHARE is only the
# word "junction"; their presence conditions, content and adjacency patterns
# are different features, so they are separate node kinds.  The generic
# "Junction" kind survives as the RESIDUAL class (two-arm continuations,
# four-arm crossings, five-plus stars, and the reflex three-arm figure) and as
# the compatibility ALIAS in the shared detection dict: every reader that asks
# for `current_detections["Junction"]` gets the union of the families plus the
# residual, so no consumer silently loses junctions.
JUNCTION_FAMILY_KINDS: Tuple[str, ...] = ("Corner", "T", "Y")
from core.junction_families import JUNCTION_FAMILY_EXTENSIONS

#: The residual, non-family junction kind (kept; never removed).
JUNCTION_RESIDUAL_KIND = "Junction"

#: Every kind the JunctionLens can emit.
JUNCTION_EMITTED_KINDS: Tuple[str, ...] = (
    JUNCTION_RESIDUAL_KIND,
) + JUNCTION_FAMILY_KINDS + JUNCTION_FAMILY_EXTENSIONS


_AREA_FROM_SHAPE = bool(getattr(__import__("parameters"), "LENS_AREA_FROM_SHAPE", False))


def _image_area(observation) -> float:
    """[M36/AUDIT-B1] THE FRAME AREA, FROM THE ATTRIBUTE THE FRAME ACTUALLY HAS.

    `getattr(observation, "image_area", 0.0) or 1.0` never found `image_area`:
    `Observation2D` exposes `image_shape` (and no `image_area`), so the divisor was
    always the fallback 1.0, `log10(area / 1.0) >= 0` for every region, and the
    area slot saturated on its top bin on 98/98 measured observations.  ON, the area
    comes from the shape; an observation with neither attribute still falls back to
    1.0 rather than raising.
    """
    if not _AREA_FROM_SHAPE:
        return float(getattr(observation, "image_area", 0.0)) or 1.0
    area = getattr(observation, "image_area", None)
    if area:
        return float(area)
    shape = getattr(observation, "image_shape", None)
    try:
        h, w = int(shape[0]), int(shape[1])
        if h > 0 and w > 0:
            return float(h * w)
    except (TypeError, IndexError, ValueError):
        pass
    return 1.0

def is_junction_kind(kind: Any) -> bool:
    """True for every kind that belongs to the junction tier.

    This is the ONE predicate readers use instead of `kind == "Junction"`.
    """
    return kind in JUNCTION_EMITTED_KINDS


def junction_alias(detections: Any) -> List[Any]:
    """The compatibility alias: `Junction` == families + residual.

    Returns the junction-tier detections of `detections`, in the order given.
    The pipeline installs this list under the "Junction" key of the shared
    detection dict, so CurveComplexLens and the binder keep seeing one
    junction stream while each node carries its own family kind.
    """
    return [d for d in detections if is_junction_kind(getattr(d, "k", None))]


@dataclass(frozen=True)
class LensInputDeclaration:
    """What ONE higher lens reads, and what it emits.

    `produces` is the kind readers look up.  `also_produces` lists the further
    kinds the lens emits under their own names (the junction families); the
    shared dict still carries them under `produces` through `junction_alias`.
    """

    name: str
    attribute: str
    produces: str
    reads: Tuple[str, ...]
    required: Tuple[Tuple[str, ...], ...] = ()
    also_produces: Tuple[str, ...] = ()

    def missing_inputs(self, available: Dict[str, List[Any]]) -> Tuple[str, ...]:
        """The declared input kinds that are EMPTY in `available`.

        A group is satisfied when AT LEAST ONE of its kinds has detections.
        A group with no kind at all available is reported by its names.
        """
        missing: List[str] = []
        for group in self.required:
            if not any(available.get(k) for k in group):
                missing.extend(group)
        return tuple(missing)


def missing_inputs_runs_empty(
    available: Dict[str, List[Any]], produced: int,
) -> Optional[Dict[str, Any]]:
    """[M60 / PART 2b] The POST-RUN half of the gate: a lens that ran and emitted nothing.

    `LensInputDeclaration.missing_inputs` answers only "was the declared KIND
    non-empty?", which is necessary and not sufficient.  Contour and Junction on
    the DEV views are the counter-example that cost this mission a diagnosis: the
    declared kind `Orientation` WAS populated (6 detections), so the gate opened,
    the lens ran, and it discarded every detection internally -- emitting 0 nodes
    for the entire mission while `skipped_lenses` reported only CurveComplex,
    which was merely the lens starved *downstream* of them.

    A lens that consumed non-empty input and produced nothing is a fault, not a
    quiet no-op, so it is recorded under `RAN_EMPTY` alongside its input counts.
    Returning `None` means "healthy": either it emitted, or it never ran because
    the declared-input check already named it.

    Rule: Topology/M60_PART2B_RULE.md, item 2.
    """
    if produced:
        return None
    return {
        "reason": "RAN_EMPTY",
        "inputs": {str(k): len(v or ()) for k, v in available.items()},
    }


# The tier, in the order the lenses are DECLARED. The order is also the
# tie-break of the topological sort, so lenses that do not depend on each
# other keep a stable, stated order.
#
# [U22.5] TIER CONTRACT.  Every entry below is annotated with its biological
# tier.  Tier 1 (retinotopic fields) emits no node, so it contributes no
# declaration -- it is the input the first Tier 2 entries read.  Tier 2 is 1D
# structural events; Tier 3 is 2D surfaces and material.
#
# The DECLARATION ORDER IS DELIBERATELY NOT REORDERED: it is the tie-break of
# the topological sort, and U22.5 must return an identical
# `declared_lens_order()`.  The invariant the annotations assert is the one
# that matters biologically -- a lens never reads a kind produced by a HIGHER
# tier -- and `diagnostics/_u22_5_lens_tiers.py` checks it.
#
#   Tier 1  retinotopic fields   (no declaration: CONTOUR_PEAK's field,
#                                 ENDSTOPPED's map, POLARITY's local sign)
#   Tier 2  Peak, Chain, BorderOwnership, Contour, Junction, Corner,
#           EndStopped, Polarity, TextureBoundary, IllusoryContour
#   Tier 3  Surface, RegionShape, CurveComplex
LENS_INPUT_DECLARATIONS: Tuple[LensInputDeclaration, ...] = (
    # Tier 2 -- 1D structural event: the peak field quantised.
    LensInputDeclaration(
        name="Peak",
        attribute="peak_lens",
        produces="CONTOUR_PEAK",
        reads=(),
        required=(),
    ),
    # Tier 2 -- 1D structural event: peaks grouped along a ridge.
    LensInputDeclaration(
        name="Chain",
        attribute="chain_lens",
        produces="PEAK_CHAIN",
        # The chain groups the FIELD's peaks; the peak tier is what turns
        # that list into detections, and the chain's members are addressed
        # by the peak list's own index. So the chain consumes the peak
        # tier's output.
        reads=("CONTOUR_PEAK",),
        required=(("CONTOUR_PEAK",),),
    ),
    # Tier 2 -- 1D border event (which side the boundary owns).  Read by the
    # Tier 2 contour AND by the Tier 3 surface, so it must stay at Tier 2 for
    # the dependency flow to be non-decreasing.
    LensInputDeclaration(
        name="BorderOwnership",
        attribute="border_ownership_lens",
        produces="BorderOwnership",
        reads=("PEAK_CHAIN",),
        required=(("PEAK_CHAIN",),),
    ),
    # Tier 3 -- 2D surface: the material carrier (one per chain).
    LensInputDeclaration(
        name="Surface",
        attribute="surface_lens",
        produces="Surface",
        reads=("PEAK_CHAIN", "BorderOwnership", "Boundary", "Color",
               "Texture"),
        required=(("PEAK_CHAIN",),),
    ),
    # Tier 2 -- 1D structural event (the contour spine).
    LensInputDeclaration(
        name="Contour",
        attribute="contour_lens",
        produces="Contour",
        # [U20 LEAD 2] PEAK_CHAIN is READ (not required): the identity
        # unification maps a contour onto the field-spine chain that samples
        # the same physical contour and adopts that chain's canonical anchor.
        # Keeping it out of `required` means the lens still runs when the
        # field spine is empty (its own spine is then the only one).
        # [U21 LEAD 1] The POLARISED family is read explicitly: it is a
        # separate family with its own anchors (measured: 0 anchors shared
        # with the GABOR family), and it is the family the binder's
        # continuity edges actually join on the 2D path.  Neither family is
        # required alone -- the lens runs when EITHER is present -- because a
        # modality may offer only one.
        reads=("Orientation", "OrientationPol", "BorderOwnership",
               "PEAK_CHAIN"),
        required=(("Orientation", "OrientationPol"),),
    ),
    # Tier 2 -- 1D structural event (junction families + residual).
    LensInputDeclaration(
        name="Junction",
        attribute="junction_lens",
        # `produces="Junction"` is the ALIAS (families + residual).  The
        # families are emitted under their own kinds and are listed so the
        # contract test can see that the alias is not a lie.
        produces="Junction",
        also_produces=JUNCTION_FAMILY_KINDS + JUNCTION_FAMILY_EXTENSIONS,
        # [U21 LEAD 1] the polarised family too: its pattern edges
        # (ORIENTATION_BEND / ORIENTATION_JUNCTION) are laid over it.
        reads=("Orientation", "OrientationPol"),
        required=(("Orientation", "OrientationPol"),),
    ),
    # Tier 2 -- 1D structural event.
    LensInputDeclaration(
        name="Corner",
        attribute="corner_lens",
        produces="Corner",
        reads=("PEAK_CHAIN",),
        required=(("PEAK_CHAIN",),),
    ),
    # Tier 2 -- 1D structural event: a terminated ridge.
    LensInputDeclaration(
        name="EndStopped",
        attribute="endstopped_lens",
        produces="EndStopped",
        reads=(),
        required=(),
    ),
    # Tier 3 -- 2D global shape descriptor.
    LensInputDeclaration(
        name="RegionShape",
        attribute="region_shape_lens",
        produces="RegionShape",
        reads=("PEAK_CHAIN",),
        required=(("PEAK_CHAIN",),),
    ),
    # Tier 2 -- 1D local event: luminance sign at an anchor.
    LensInputDeclaration(
        name="Polarity",
        attribute="polarity_lens",
        produces="Polarity",
        reads=(),
        required=(),
    ),
    # Tier 2 -- 1D structural event at a material discontinuity.
    # [M57 / B3.3] This lens now emits TWO roles, so its declaration names both: a chain whose
    # flanks differ in TEXTURE is a TextureBoundary, one whose flanks differ in COLOUR is a
    # ColorBoundary.  Both are 1D events on the same contours, so the inputs are unchanged.
    LensInputDeclaration(
        name="TextureBoundary",
        attribute="texture_boundary_lens",
        produces="TextureBoundary",
        also_produces=("ColorBoundary",),
        reads=("PEAK_CHAIN",),
        required=(("PEAK_CHAIN",),),
    ),
    # Tier 2 -- 1D completed structure.
    LensInputDeclaration(
        name="IllusoryContour",
        attribute="illusory_contour_lens",
        produces="IllusoryContour",
        reads=("EndStopped", "Termination"),
        required=(("EndStopped", "Termination"),),
    ),
    # Tier 3 -- 2D global shape / curve complex.
    LensInputDeclaration(
        name="CurveComplex",
        attribute="curve_complex_lens",
        produces="CurveComplex",
        reads=("Contour", "Junction"),
        # EITHER a contour or a junction is enough: the lens builds its
        # components over the union of the two.
        required=(("Contour", "Junction"),),
    ),
)

LENS_DECLARATION_BY_NAME: Dict[str, LensInputDeclaration] = {
    d.name: d for d in LENS_INPUT_DECLARATIONS
}


def declared_lens_order() -> Tuple[str, ...]:
    """The tier's ORDER, DERIVED from the declared inputs.

    A lens must run after every lens that produces a kind it reads. The
    order is a topological sort of that relation, with the declaration
    order as the tie-break, so lenses that do not depend on each other keep
    the stated, stable order.

    Raises ValueError on a cycle: a cycle in the declared inputs is a
    contradiction in the contract, not something to paper over.
    """
    order_index = {d.name: i for i, d in enumerate(LENS_INPUT_DECLARATIONS)}
    producer_of: Dict[str, str] = {}
    for d in LENS_INPUT_DECLARATIONS:
        if d.produces:
            producer_of[d.produces] = d.name

    # the edges of the dependency graph
    deps: Dict[str, Set[str]] = {d.name: set() for d in LENS_INPUT_DECLARATIONS}
    for d in LENS_INPUT_DECLARATIONS:
        for kind in d.reads:
            src = producer_of.get(kind)
            if src is not None and src != d.name:
                deps[d.name].add(src)

    ready = sorted(
        (n for n, ds in deps.items() if not ds),
        key=lambda n: order_index[n],
    )
    out: List[str] = []
    remaining = dict(deps)
    while ready:
        name = ready.pop(0)
        out.append(name)
        for other, ds in remaining.items():
            if name in ds:
                ds.discard(name)
                if not ds and other not in out and other not in ready:
                    ready.append(other)
        ready.sort(key=lambda n: order_index[n])
    if len(out) != len(LENS_INPUT_DECLARATIONS):
        raise ValueError(
            "the declared lens inputs contain a cycle: "
            f"{sorted(set(deps) - set(out))}"
        )
    return tuple(out)


BO_CURVATURE_WEIGHT = getattr(P, "BO_CURVATURE_WEIGHT", 0.4)

BO_TEXTURE_WEIGHT = getattr(P, "BO_TEXTURE_WEIGHT", 0.30)

BO_COLOR_WEIGHT = getattr(P, "BO_COLOR_WEIGHT", 0.20)

BO_GRAVITY_WEIGHT = getattr(P, "BO_GRAVITY_WEIGHT", 0.1)

BO_CUE_SCALE = getattr(P, "BO_CUE_SCALE", 2.0)

BO_GRAVITY_SCALE = getattr(P, "BO_GRAVITY_SCALE", 10.0)

BO_TEXTURE_BIN_MAX = getattr(P, "BO_TEXTURE_BIN_MAX", 9.0)

BO_RICHNESS_FALLBACK = getattr(P, "BO_RICHNESS_FALLBACK", 0.0)

# Import-time guard to catch arity/range drift between primitives and parameters
_CONTOUR_RANGES = CONSTITUTIONAL_RANGES["CONTOUR"]

if (
    len(_CONTOUR_RANGES) != 7 + P.CONTOUR_N_SEQ
    or any(r != P.CONTOUR_SEQ_LEVELS - 1 for r in _CONTOUR_RANGES[7:])
    or P.ORIENTATION_N_THETA % 2 != 0
):
    raise RuntimeError(
        "[B5] CONSTITUTIONAL_RANGES['CONTOUR'] is out of sync with "
        "CONTOUR_N_SEQ / CONTOUR_SEQ_LEVELS / ORIENTATION_N_THETA"
    )

_THETA_FRAME_SIGN = 1

def _signed_log_level(v: float, n_levels: int, v_ref: float) -> int:
    """Antisymmetric signed-log quantizer: level(-v) == (n_levels-1) - level(v)."""
    half = (n_levels - 1) // 2
    a = min(abs(v), math.pi)
    u = math.log1p(a / v_ref) / math.log1p(math.pi / v_ref)
    m = int(math.floor(u * half + 0.5))
    return half - m if v < 0.0 else half + m


def _signed_continuous(v: float, v_ref: float) -> float:
    """The SIGNED, log-compressed curvature of one sequence slot, in [-1, 1].

    The CONTINUOUS companion of `_signed_log_level`: the level is the
    coarse index, this value is the measurement the level rounds off.
    The same compression, so floor((value + 1) / 2 * levels) names the
    same level the quantiser does (up to the rounding the level itself
    applies), and the graded code keeps the sub-level position.
    """
    a = min(abs(v), math.pi)
    u = math.log1p(a / v_ref) / math.log1p(math.pi / v_ref)
    return -u if v < 0.0 else u

def _contour_turns(bins: List[int], periodic: bool, pts: Optional[List[Tuple[float, float]]]):
    """Per-corner (mags in orientation-bin units, signed turns in radians)."""
    n = len(bins)
    m = n if periodic else n - 1
    n_theta = P.ORIENTATION_N_THETA
    half_cycle = n_theta // 2
    unit = math.pi / n_theta
    band_lo = half_cycle - P.CONTOUR_GEOM_BAND_BINS
    tangents = None
    mags, turns = [], []
    for k in range(m):
        j = (k + 1) % n
        d = (bins[j] - bins[k]) % n_theta
        if d > half_cycle:
            d -= n_theta
        mag = abs(d)
        if pts is not None and mag >= band_lo:
            if tangents is None:
                tangents = _oriented_tangents(bins, pts, periodic)
            tu, tw = tangents[k], tangents[j]
            if tu is not None and tw is not None:
                cross = tu[0] * tw[1] - tu[1] * tw[0]
                dot = tu[0] * tw[0] + tu[1] * tw[1]
                ang = math.atan2(cross, dot)
                turns.append(ang)
                mags.append(int(math.floor(abs(ang) / unit + 0.5)))
                continue
        turns.append(0.0 if 2 * mag == n_theta else d * unit)
        mags.append(mag)
    return mags, turns

def _turn_positions(n: int, periodic: bool, pts: Optional[List[Tuple[float, float]]]) -> List[float]:
    m = n if periodic else n - 1
    gaps = None
    if pts is not None:
        gaps = [math.hypot(pts[(k + 1) % n][0] - pts[k][0],
                           pts[(k + 1) % n][1] - pts[k][1]) for k in range(m)]
        if sum(gaps) <= 1e-9:
            gaps = None
    if gaps is None:
        gaps = [1.0] * m
    total = math.fsum(gaps)
    x, s = [], 0.0
    for g in gaps:
        x.append((s + 0.5 * g) / total)
        s += g
    return x

def _splat(x, t, n_seq: int, periodic: bool = True):
    seq = np.zeros(n_seq)
    u = np.asarray(x, dtype=float) * n_seq - 0.5
    j0 = np.floor(u).astype(np.int64)
    f = u - j0
    lo, hi = j0, j0 + 1
    if periodic:
        lo, hi = lo % n_seq, hi % n_seq
    else:
        lo, hi = np.clip(lo, 0, n_seq - 1), np.clip(hi, 0, n_seq - 1)
    np.add.at(seq, lo, t * (1.0 - f))
    np.add.at(seq, hi, t * f)
    return seq

#: [M60-C / C4] A splatted turn below this magnitude is NO MEASUREMENT.
#:
#: `_splat` writes a turn into the two slots it falls between, so an untouched
#: slot is exactly 0.0. The epsilon exists only so that floating-point dust from
#: `x % 1.0` at the wrap boundary cannot turn a genuinely empty slot into a
#: measured one; it is many orders of magnitude below the smallest level.
_SEQ_ABSENT_EPS = 1.0e-12


def _canonical_curvature_measurements(mags, turns, x, periodic: bool = True):
    """(encoded_levels, canonical_signed_total_turn_radians, continuous_levels).

    `continuous_levels` are the SIGNED log-compressed curvature of each
    sequence slot in [-1, 1] -- the PRE-QUANTISATION value of the level
    the bins carry, so the graded population can be built from the
    measurement instead of echoing the level.
    """
    n_seq, levels = P.CONTOUR_N_SEQ, P.CONTOUR_SEQ_LEVELS
    v_ref = math.pi / P.ORIENTATION_N_THETA
    X, T = np.asarray(x, dtype=float), np.asarray(turns, dtype=float)

    def encode(xs, ts):
        s = _splat(xs, ts, n_seq, periodic)
        # [M60-C / C4] A SLOT WITH NO TURN ABSTAINS. It cannot be a curvature
        # measurement, so it must not be counted as agreement.
        #
        # `_splat` accumulates a turn into the two neighbouring slots, so a slot
        # holding no turn has s == 0 EXACTLY. Before this, that slot encoded to
        # the median level (levels//2) -- numerically identical to "flat here",
        # which is a claim. Every contour then carried a curvature sequence whose
        # empty slots asserted flatness, and the similarity kernel's `pairs` list
        # (which skips only `is_absent`) treated them as measurements on both
        # sides and scored them as AGREEMENT. That is the "zero-credit chain node
        # counted as agreement" the step-4 rule forbids: measured in step 1, 68%
        # of Contour nodes carry no curvature landmark at all.
        #
        # ABSENT (never a sentinel constant that could collide with a level) is
        # written, and `matching.structural_similarity` already excludes it from
        # the curvature term's `pairs` -- so an unmeasured slot is excluded from
        # the kernel rather than zero-weighted, no slot is deleted, and the
        # remaining slots keep their full weight.
        from core.registries import ABSENT as _ABSENT
        return (tuple(_ABSENT if abs(float(v)) <= _SEQ_ABSENT_EPS
                      else _signed_log_level(float(v), levels, v_ref) for v in s),
                tuple(_signed_continuous(float(v), v_ref) for v in s))

    def total(ts):
        return float(math.fsum(float(v) for v in ts))

    # [M62 / F4] An empty contour (no turns at all) has NO curvature measurement, so EVERY slot
    # abstains -- ABSENT, never the flat median level (levels//2) and never a zero continuous
    # value.  The flat fallback asserted "straight here" for a contour that carries no curvature
    # measurement, which the kernel then scored as AGREEMENT on both sides (the step-4
    # "zero-credit counted as agreement" rule).  ABSENT is excluded from the kernel's `pairs`,
    # so the empty contour contributes nothing rather than a fabricated flat.
    from core.registries import ABSENT as _ABSENT
    if len(X) == 0 or len(T) == 0:
        return (tuple([_ABSENT] * n_seq), 0.0,
                tuple([None] * n_seq))
    if periodic:
        views = ((X, T), ((1.0 - X) % 1.0, -T))
        top = max(mags) if len(mags) > 0 else 0
        cands = [c for c, g in enumerate(mags) if g == top] if len(mags) > 0 else [0]
        best = None
        best_cont = None
        best_total = total(T)
        for xs, ts in views:
            for c in cands:
                q, q_cont = encode((xs - xs[c]) % 1.0, ts)
                if best is None or q > best:
                    best = q
                    best_cont = q_cont
                    best_total = total(ts)
        if best is None:
            # [M62 / F4] defensive: no encode was attempted -> no measurement -> ABSENT (see above)
            return (tuple([_ABSENT] * n_seq), best_total,
                    tuple([None] * n_seq))
        return best, best_total, best_cont
    q0, c0 = encode(X, T)
    q1, c1 = encode(1.0 - X, -T)
    if q0 >= q1:
        return q0, total(T), c0
    return q1, total(-T), c1


def _canonical_curvature_sequence(mags, turns, x, periodic: bool = True):
    """Return (encoded_levels, canonical_signed_total_turn_radians)."""
    levels, total_turn, _continuous = _canonical_curvature_measurements(
        mags, turns, x, periodic)
    return levels, total_turn

def _contour_measurements(bins: List[int], closed: bool,
                          pts: Optional[List[Tuple[float, float]]]) -> Dict[str, Any]:
    """The CONTINUOUS measurements behind the CONTOUR slots.

    Every quantity the CONTOUR graded layout declares
    (core.registries.POPULATION_SLOTS["CONTOUR"]) is returned here in the
    units of that layout, next to the coarse bins `_contour_slots` derives
    from them. The lens builds the population from THESE, so the graded
    code and the lookup index always describe the same measurement.
    """
    n = len(bins)
    n_theta = P.ORIENTATION_N_THETA
    unit = math.pi / n_theta
    periodic = bool(closed) and n >= 3

    ang2 = [2.0 * (b + 0.5) * unit for b in bins]
    s2 = math.fsum(math.sin(a) for a in ang2) / n
    c2 = math.fsum(math.cos(a) for a in ang2) / n
    R = math.hypot(s2, c2)
    if R > 1e-9:
        mean_theta = (0.5 * math.atan2(s2, c2)) % math.pi
        mean_bin = int(math.floor(mean_theta * n_theta / math.pi)) % n_theta
    else:
        mean_theta = 0.0
        mean_bin = 0

    circ_var_bin = min(7, int((1.0 - R) * 8.0))

    mags, turns = _contour_turns(bins, periodic, pts)
    x = _turn_positions(n, periodic, pts)
    seq, canonical_total, curv = _canonical_curvature_measurements(
        mags, turns, x, periodic)

    total = sum(mags) * unit
    total_bin = min(7, int(8.0 * math.log1p(total) / math.log1p(P.CONTOUR_TOTAL_TURN_MAX)))
    # [M60-C / STEP 2] THE CORNER THRESHOLD WAS IN THE WRONG UNITS, so `corners`
    # was ALWAYS 0.
    #
    # `_contour_turns` documents its return: "mags in orientation-bin units, signed
    # turns in radians". A bin-unit magnitude spans 0..n_theta/2 = 0..6 here. The
    # threshold read `P.CONTOUR_CORNER_TURN_FRAC * n_theta`, and that parameter's own
    # declaration (`parameters/_text.py:1538`) defines the quantity as
    # "corner if |turn| > 0.25 * pi" -- 0.7854 RADIANS. Multiplying pi-fractions by a
    # COUNT gave 0.25 * 12 = 3.0 bin units, which no magnitude can exceed, so
    # `corner_count` was constant 0 on every contour of every view (measured: mode
    # share 1.0000 in Topology/m60c_contour_step1.json).
    #
    # The fix converts the bin magnitude to radians (the unit `_contour_turns` uses
    # for `turns`), so the comparison matches the parameter's stated units:
    #     corner  <=>  |turn_radians| > CONTOUR_CORNER_TURN_FRAC * pi
    # And the count must read `turns`, not `mags`: `_contour_turns` records a
    # HALF-CYCLE jump as turn 0.0 (two anti-parallel members are the same AXIAL
    # orientation, so there is no turn to measure) while its `mags` entry is still
    # n_theta/2. Counting magnitudes therefore reports a corner for a turn of
    # exactly zero -- the one case the turn model is most explicit about. The
    # parameter is defined on the TURN, so the turn is what is read.
    corners = sum(1 for r in turns
                  if abs(r) > (P.CONTOUR_CORNER_TURN_FRAC * math.pi))
    chir = max(-1.0, min(1.0, canonical_total / (2.0 * math.pi)))
    chirality_bin = min(7, max(0, int(math.floor((chir + 1.0) * 4.0))))

    return {
        # the arc length, in members (the bin names the quarter count)
        "length": n / 4.0,
        "n": n,
        # the mean AXIAL orientation, in radians over [0, pi)
        "mean_theta": mean_theta,
        "mean_bin": mean_bin,
        # the circular variance of the member orientations, in [0, 1]
        "circ_var": 1.0 - R,
        "circ_var_bin": circ_var_bin,
        # the closure flag (a measurement, not a lookup class)
        "closed": bool(closed),
        # the total turn, log-compressed and normalised to [0, 1]
        "total_turn": (math.log1p(total)
                       / math.log1p(P.CONTOUR_TOTAL_TURN_MAX)),
        "total_bin": total_bin,
        # the corner count (a count of members over the turn threshold)
        "corners": corners,
        # the net signed turn over 2pi, in [-1, 1]
        "chirality": chir,
        "chirality_bin": chirality_bin,
        # the canonical signed curvature sequence, and its CONTINUOUS
        # (signed, log-compressed) counterpart
        "seq": seq,
        "curv": curv,
    }


def _contour_slots_from_measurements(m: Dict[str, Any]) -> Tuple[float, ...]:
    """The coarse CONTOUR bins of an already-computed measurement set."""
    return (
        float(min(7, m["n"] // 4)), float(m["mean_bin"]), float(m["circ_var_bin"]),
        float(1 if m["closed"] else 0), float(m["total_bin"]), float(min(7, m["corners"])),
        float(m["chirality_bin"]),
    ) + tuple(float(q) for q in m["seq"])


def _contour_slots(bins: List[int], closed: bool, pts: Optional[List[Tuple[float, float]]]) -> Tuple[float, ...]:
    return _contour_slots_from_measurements(
        _contour_measurements(bins, closed, pts))

_JUNCTION_CANONICAL_BINS = 64

def qi(v: float, n: int, lo: float = 0.0, hi: float = 1.0) -> float:
    if not math.isfinite(v):
        return float(n // 2)
    u = (min(max(v, lo), hi) - lo) / (hi - lo)
    return float(min(n - 1, int(u * n)))

def qi_circ(v: float, period: float, n: int) -> float:
    return float(int(((v % period) / period) * n) % n)

def circ_mean_bin(bins: List[float], n: int) -> float:
    if not bins:
        return 0.0
    s = sum(math.sin(2 * math.pi * (b + 0.5) / n) for b in bins)
    c = sum(math.cos(2 * math.pi * (b + 0.5) / n) for b in bins)
    ang = math.atan2(s, c) % (2 * math.pi)
    return float(int((ang / (2 * math.pi)) * n) % n)

def texture_richness(det: Optional[Detection]) -> float:
    if det is None:
        return 0.0
    q, c = det.sigma.quantized, det.sigma.class_
    if c.startswith("TEXTURE_RICH_"):
        if len(q) >= 4:
            return float(q[-2]) * (1.0 - float(q[-4]))
        return 0.0
    if len(q) >= 2:
        return (float(q[0]) / BO_TEXTURE_BIN_MAX) * (1.0 - float(q[1]) / BO_TEXTURE_BIN_MAX)
    return 0.0

_TINY = 1e-12

def _resample_closed(pts, n: int):
    P_ = np.asarray(pts, np.float64)
    if P_.ndim != 2 or P_.shape[0] < 3 or P_.shape[1] < 2:
        return None
    seg = np.hypot(*(np.roll(P_, -1, axis=0) - P_).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    tot = cum[-1]
    if tot < _TINY:
        return None
    s = np.linspace(0.0, tot, n, endpoint=False)
    Q = np.concatenate([P_, P_[:1]], axis=0)
    return np.stack([np.interp(s, cum, Q[:, 0]),
                     np.interp(s, cum, Q[:, 1])], axis=1)

def _chamfer(A, B):
    d = np.hypot(A[:, None, 0] - B[None, :, 0],
                 A[:, None, 1] - B[None, :, 1])
    return float(d.min(axis=1).mean())

def contour_self_symmetry(pts):
    R = _resample_closed(pts, P.SYM_RESAMPLE_N)
    if R is None:
        return 0.0, float(P.SYM_AXIS_UNDEFINED_BIN), 0.0
    R = R - R.mean(axis=0)
    rms = math.sqrt(float((R ** 2).sum(axis=1).mean())) + _TINY
    tol = P.SYM_TAU * rms
    scores = []
    for k in range(P.SYM_N_AXES):
        phi = k * math.pi / P.SYM_N_AXES
        c2, s2 = math.cos(2 * phi), math.sin(2 * phi)
        M = np.array([[c2, s2], [s2, -c2]])
        scores.append(max(0.0, 1.0 - _chamfer(R @ M.T, R) / tol))
    best_k = int(np.argmax(scores))
    spread = max(scores) - min(scores)
    axis_bin = (float(P.SYM_AXIS_UNDEFINED_BIN)
                if spread < P.SYM_ISOTROPIC_SPREAD else float(best_k))

    fold = 1
    for k in range(2, 7):
        a = 2 * math.pi / k
        Rk = np.array([[math.cos(a), -math.sin(a)],
                       [math.sin(a), math.cos(a)]])
        if max(0.0, 1.0 - _chamfer(R @ Rk.T, R) / tol) >= P.SYM_FOLD_THRESHOLD:
            fold = k
    return float(qi(max(scores), 8)), float(axis_bin), float(fold - 1)

def _point_in_poly(pt, poly) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside

def reflection_symmetry(kappa, n_axes=8):
    k = np.asarray(kappa, float)
    if k.ndim != 1 or k.size < 2:
        return [0.0] * n_axes
    n = int(k.size)
    den = float(k @ k) + 1e-12
    idx = np.arange(n)
    return [max(0.0, float(k @ k[(m - idx) % n]) / den)
            for m in (np.arange(n_axes) * n // n_axes)]

def _arm_tangent_stats(
    j: int,
    hub_idx: int,
    G_j: Any,
    orient_dets: List[Detection],
    CONTINUITY_NBR: Optional[Dict[int, Set[int]]] = None,
) -> Tuple[int, float]:
    """Support and doubled-angle concentration of the oriented segments on an arm.

    [B21] Support = how many ORIENTATION_CONTINUITY segments the arm is made
    of; sharpness = how well those segments agree in direction (doubled-angle
    resultant, because orientation is axial).
    """
    members = {j} | set((CONTINUITY_NBR or {}).get(j, ()))
    ang2 = []
    for m in members:
        if m >= len(orient_dets):
            continue
        q = orient_dets[m].sigma.quantized
        if len(q) < 1:
            continue
        # [U25 LEAD 4 / V4] THE SHARED FAMILY READER (see the JunctionLens arm
        # filter): the doubled-angle concentration uses the signature's own
        # orientation family, not bin arithmetic over ORIENTATION_N_THETA.
        # orientation_theta_radians already returns the bar/segment tangent
        # (the Gabor bank's channel theta is the bar axis); no +pi/2 rotation.
        tan = orientation_theta_radians(orient_dets[m].sigma)
        ang2.append(2.0 * tan)
    if not ang2:
        return 0, 0.0
    s = sum(math.sin(a) for a in ang2) / len(ang2)
    c = sum(math.cos(a) for a in ang2) / len(ang2)
    return len(ang2), min(1.0, math.hypot(s, c))

def _collect_continuity_neighbours(
    concept_graph: Any,
    orient_dets: List[Detection],
    det_to_nid: Dict[int, int],
    anchor_positions: Dict[Any, Tuple[float, ...]],
    junction_radius: float,
    grid: Dict[Tuple[int, ...], List[int]],
) -> Dict[int, Set[int]]:
    """Builds instance-level neighbor lookup over outward ORIENTATION_CONTINUITY edges."""
    continuity_nbr: Dict[int, Set[int]] = defaultdict(set)
    if not concept_graph or not orient_dets or not det_to_nid:
        return continuity_nbr

    pattern_continuity: Set[Tuple[int, int]] = set()
    for nid in set(det_to_nid.values()):
        for edge in concept_graph.get_outgoing_edges(nid):
            if edge.edge_type == EdgeType.ORIENTATION_CONTINUITY:
                pattern_continuity.add((nid, edge.child))
                pattern_continuity.add((edge.child, nid))
        for edge in concept_graph.get_incoming_edges(nid):
            if edge.edge_type == EdgeType.ORIENTATION_CONTINUITY:
                pattern_continuity.add((edge.parent, nid))
                pattern_continuity.add((nid, edge.parent))

    for cell, indices in grid.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                neighbor_cell = (cell[0] + dx, cell[1] + dy)
                for j in grid.get(neighbor_cell, []):
                    for i in indices:
                        if i >= j:
                            continue
                        nid_i = det_to_nid.get(i)
                        nid_j = det_to_nid.get(j)
                        if nid_i is None or nid_j is None:
                            continue
                        if (nid_i, nid_j) not in pattern_continuity:
                            continue
                        pos_i = anchor_positions.get(orient_dets[i].alpha)
                        pos_j = anchor_positions.get(orient_dets[j].alpha)
                        if not pos_i or not pos_j or len(pos_i) < 2 or len(pos_j) < 2:
                            continue
                        if _pos_dist(pos_i, pos_j) <= junction_radius:
                            continuity_nbr[i].add(j)
                            continuity_nbr[j].add(i)
    return continuity_nbr

def _envelope_cov(env: np.ndarray) -> np.ndarray:
    kh, kw = env.shape
    yy, xx = np.mgrid[0:kh, 0:kw].astype(np.float64)
    w = env / (env.sum() + 1e-12)
    dy, dx = yy - (w * yy).sum(), xx - (w * xx).sum()
    return np.array([[(w * dy * dy).sum(), (w * dy * dx).sum()],
                     [(w * dx * dy).sum(), (w * dx * dx).sum()]], dtype=np.float64)

def compute_endstopped_map(
    Eg: np.ndarray,
    thetas: Sequence[float],
    sfs: Sequence[float],
    prep: Optional[Dict[str, Any]] = None,
    kappa: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """V1/V2 Continuous Length-Tuned Hypercomplex Filter.
    Hubel & Wiesel (1965); Dobbins, Zucker & Cynader (1987).

    Continuous length tuning: evaluates center length L_opt against
    extended inhibitory end-zones (2.2 * L_opt).
    """
    from scipy import ndimage
    nt, nsf, H, W = Eg.shape
    rel_s = np.zeros_like(Eg)
    rel_d = np.zeros_like(Eg)
    side = np.zeros(Eg.shape, dtype=np.int8)

    for it, th in enumerate(thetas):
        ay, ax = math.sin(th), math.cos(th)

        for isf in range(nsf):
            if sfs[isf] <= 0:
                continue

            sx = P.GABOR_SIGMA_X_FRAC / max(float(sfs[isf]), 0.05)
            L_opt = max(1.5, kappa * sx)
            L_long = L_opt * 2.2

            c = Eg[it, isf]

            # Receptive field center vs end-zone flank shifts
            f_pos_opt = ndimage.shift(c, (ay * L_opt, ax * L_opt), order=1, mode="nearest")
            f_neg_opt = ndimage.shift(c, (-ay * L_opt, -ax * L_opt), order=1, mode="nearest")
            f_pos_long = ndimage.shift(c, (ay * L_long, ax * L_long), order=1, mode="nearest")
            f_neg_long = ndimage.shift(c, (-ay * L_long, -ax * L_long), order=1, mode="nearest")

            denom = c + P.ENDSTOP_EPS

            # Continuous suppression index
            supp_pos = np.maximum(0.0, c - f_pos_long) / denom
            supp_neg = np.maximum(0.0, c - f_neg_long) / denom
            double_supp = np.maximum(0.0, c - np.maximum(f_pos_long, f_neg_long)) / denom

            rel_s[it, isf] = np.maximum(supp_pos, supp_neg)
            rel_d[it, isf] = double_supp
            side[it, isf] = np.where(f_neg_opt < f_pos_opt, 1, -1)

    return rel_s, rel_d, side


def endstopped_map_for(observation):
    """[U30 R-D3] The endstopped evidence for the chord gate, once per
    observation, memoised on the observation.

    Returns (rel_best, side, thetas, eg) where:
      rel_best : (n_theta, n_sf, H, W) float32  — the endstopped MAP at its
          matched channel (max(rel_s, rel_d) per the EndStoppedLens
          convention).  THIS is the evidence plane.  NOT field["complex"],
          NOT field["endstop"] (the ratio), NOT the field peak flag.
      side       : (n_theta, n_sf, H, W) int8 — the map's open-side sign
          (see compute_endstopped_map); the direction condition reads it.
      thetas     : list[float] — the channel axis angle per index (the
          bank's own it * pi / n_theta convention for the default bank).
      eg         : (n_theta, n_sf, H, W) float32 — the observation's Gabor
          complex cache, passed through so the chord gate can apply the
          lens's energy gate exactly as the lens does; never used as
          evidence itself.

    Returns None when the observation exposes no Gabor complex cache
    (region-construction path) or the map cannot be computed — the chord
    gate then abstains everywhere (no rejections), which is the
    subtractive-only contract.
    """
    if observation is None:
        return None
    cached = getattr(observation, "_endstopped_map_cache", None)
    if cached is not None:
        return cached
    Eg = getattr(observation, "_gabor_complex", None)
    thetas = getattr(observation, "_gabor_thetas", None)
    sfs_l = getattr(observation, "_gabor_sfs", None)
    if Eg is None or thetas is None or sfs_l is None:
        return None
    rel_s, rel_d, side = compute_endstopped_map(
        Eg, thetas, sfs_l, kappa=P.ENDSTOP_FLANK_KAPPA)
    rel_best = np.where(rel_d >= P.ENDSTOP_DOUBLE_RATIO * rel_s,
                        rel_d, rel_s)
    out = (np.ascontiguousarray(rel_best),
           np.ascontiguousarray(side),
           list(thetas),
           np.ascontiguousarray(Eg))
    try:
        observation._endstopped_map_cache = out
    except (AttributeError, TypeError):
        pass
    return out

_TIE_MIN_COS = 0.25

def _oriented_tangents(
    bins: Sequence[float],
    pts: Sequence[Tuple[float, float]],
    periodic: bool,
) -> List[Optional[Tuple[float, float]]]:
    n = len(bins)
    unit = math.pi / float(P.ORIENTATION_N_THETA)
    out: List[Optional[Tuple[float, float]]] = []
    for i in range(n):
        if periodic:
            a, b = pts[(i - 1) % n], pts[(i + 1) % n]
        else:
            a, b = pts[max(i - 1, 0)], pts[min(i + 1, n - 1)]
        cx, cy = b[0] - a[0], b[1] - a[1]
        cn = math.hypot(cx, cy)
        # ORIENTATION_SEGMENT / ORIENTATION_GABOR bins are already bar
        # tangents (filters._gabor_kernel); no carrier_to_tangent rotation.
        tang_th = (float(bins[i]) + 0.5) * unit
        tx, ty = math.cos(tang_th), math.sin(tang_th)
        dot = cx * tx + cy * ty
        if cn < 1e-6 or abs(dot) < _TIE_MIN_COS * cn:
            out.append(None)
        else:
            sgn = 1.0 if dot > 0 else -1.0
            out.append((sgn * tx, sgn * ty))
    return out

CURVATURE_TEMPLATES = [
    ("convex",       [ 1.0,  0.8,  0.6,  0.4,  0.2]),
    ("concave",      [-1.0, -0.8, -0.6, -0.4, -0.2]),
    ("saddle",       [ 1.0,  0.5, -0.2, -0.6, -0.9]),
    ("s_curve",      [ 1.0,  0.6,  0.0, -0.6, -1.0]),
    ("spiral_cw",    [ 0.2,  0.5,  0.8,  0.9,  1.0]),
    ("spiral_ccw",   [-0.2, -0.5, -0.8, -0.9, -1.0]),
    ("corner_n",     [ 0.0,  0.0,  1.0,  0.0,  0.0]),
    ("corner_e",     [ 1.0,  0.7,  0.0,  0.0,  0.0]),
    ("corner_s",     [ 0.0,  0.0, -1.0,  0.0,  0.0]),
    ("corner_w",     [ 0.0,  0.0,  0.0,  0.7,  1.0]),
    ("t_shape",      [ 0.5,  0.5,  1.0,  0.5,  0.5]),
    ("y_shape",      [-0.5, -0.5, -1.0, -0.5, -0.5]),
]

def sample_curvature_profile(contour_det, anchor_positions, n=5):
    """Sample a signed, max-normalized curvature profile along a contour.

    Anchors come from the contour detection's member roles; the profile is
    arc-length resampled to n points (menger curvature at interior points).
    """
    anchors = _extract_member_anchors(contour_det)
    pts = [anchor_positions[a] for a in anchors if a in anchor_positions]
    if len(pts) < 3:
        return np.zeros(n, dtype=np.float32)
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(
            cum[-1]
            + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
        )
    total = cum[-1]
    if total < 1e-6:
        return np.zeros(n, dtype=np.float32)
    sample_arcs = np.linspace(0, total, n)
    sampled = []
    j = 0
    for arc in sample_arcs:
        while j < len(cum) - 1 and cum[j + 1] < arc:
            j += 1
        if j >= len(cum) - 1:
            sampled.append(pts[-1])
        else:
            t = (arc - cum[j]) / (cum[j + 1] - cum[j] + 1e-9)
            sampled.append(
                (
                    pts[j][0] + t * (pts[j + 1][0] - pts[j][0]),
                    pts[j][1] + t * (pts[j + 1][1] - pts[j][1]),
                )
            )
    curv = np.zeros(n, dtype=np.float32)
    for i in range(1, n - 1):
        p0, p1, p2 = sampled[i - 1], sampled[i], sampled[i + 1]
        a = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        b = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        c = math.hypot(p2[0] - p0[0], p2[1] - p0[1])
        if a < 1e-6 or b < 1e-6 or c < 1e-6:
            continue
        cross = (
            (p1[0] - p0[0]) * (p2[1] - p1[1])
            - (p1[1] - p0[1]) * (p2[0] - p1[0])
        )
        area2 = abs(cross)
        if a * b * c < 1e-6:
            continue
        kappa = 2.0 * area2 / (a * b * c)
        curv[i] = math.copysign(kappa, cross)
    m = np.abs(curv).max()
    if m > 1e-6:
        curv = curv / m
    return curv.astype(np.float32)

def match_templates(profile):
    """Score a curvature profile against CURVATURE_TEMPLATES.

    Returns (best_index, best_score, softmax_population).
    """
    scores = np.zeros(len(CURVATURE_TEMPLATES), dtype=np.float32)
    for i, (_, tmpl) in enumerate(CURVATURE_TEMPLATES):
        scores[i] = float(
            np.dot(profile, np.array(tmpl, dtype=np.float32)) / 5.0
        )
    exp_s = np.exp((scores - scores.max()) / 0.2)
    pop = exp_s / (exp_s.sum() + 1e-9)
    best = int(np.argmax(scores))
    return best, float(scores[best]), pop



def polyline_shape_descriptor(poly, observation, closed: bool = True):
    """Shared RegionShape/HolisticShape descriptor; preserve binning order.

    `closed` says whether the polyline is a ring: it selects the periodic
    curvature encoding and whether the walk wraps. A closing edge is only
    real for a ring, so an open walk is not given spurious wrap turns.
    """
    n_pts = len(poly)
    periodic = bool(closed) and n_pts >= 3
    raw_area_sum = 0.0
    if periodic:
        for i in range(n_pts):
            p1 = poly[i]
            p2 = poly[(i + 1) % n_pts]
            raw_area_sum += p1[0] * p2[1] - p2[0] * p1[1]
    area = abs(raw_area_sum) / 2.0

    hist = [0.0] * P.REGION_SHAPE_CURV_BINS
    turns = [0.0] * n_pts
    arc_x = [0.0] * n_pts
    _arc = 0.0
    for i in range(n_pts):
        p_prev = (poly[(i - 1) % n_pts] if periodic
                  else poly[max(0, i - 1)])
        p_curr = poly[i]
        p_next = (poly[(i + 1) % n_pts] if periodic
                  else poly[min(n_pts - 1, i + 1)])
        v1x = p_curr[0] - p_prev[0]
        v1y = p_curr[1] - p_prev[1]
        v2x = p_next[0] - p_curr[0]
        v2y = p_next[1] - p_curr[1]
        cross = v1x * v2y - v1y * v2x
        dot = v1x * v2x + v1y * v2y
        theta = math.atan2(cross, dot)
        if raw_area_sum < 0:
            theta = -theta
        turns[i] = theta
        arc_x[i] = _arc
        bin_idx = int(
            math.floor(
                (theta + math.pi) / (2 * math.pi) * P.REGION_SHAPE_CURV_BINS
            )
        )
        bin_idx = min(P.REGION_SHAPE_CURV_BINS - 1, max(0, bin_idx))
        L_local = (math.hypot(v1x, v1y) + math.hypot(v2x, v2y)) / 2.0
        # [Audit] on an OPEN polyline the clamped endpoints have a
        # zero neighbour vector (theta == 0 by construction): their
        # arc weight must not pollute the curvature histogram.  The
        # turn/arc sequences below still need every i, endpoints
        # included -- only the histogram accumulation is guarded.
        if periodic or 0 < i < n_pts - 1:
            hist[bin_idx] += L_local
        _arc += L_local

    total_L = sum(hist)
    if total_L > 1e-6:
        hist = [h / total_L for h in hist]
    hist_bins = tuple(
        float(qi(math.sqrt(h), P.REGION_SHAPE_HIST_LEVELS, 0.0, 1.0))
        for h in hist
    )

    img_area = _image_area(observation)
    area_norm = math.log10(max(area / img_area, 1e-6))
    area_bin = float(qi(area_norm, P.REGION_SHAPE_AREA_BINS, -6.0, 0.0))

    _prof_turns = [turns[i] for i in range(n_pts)]
    _curv_unit = math.pi / max(1, getattr(P, "CONTOUR_SEQ_LEVELS", 9) - 1)
    total_arc = max(_arc, 1e-6)
    arc_x_norm = [a / total_arc for a in arc_x]
    _seq, _total = _canonical_curvature_sequence(
        [int(round(abs(t_) / _curv_unit)) for t_ in _prof_turns],
        _prof_turns,
        arc_x_norm,
        periodic=periodic,
    )

    _cx = sum(p[0] for p in poly) / n_pts
    _cy = sum(p[1] for p in poly) / n_pts
    _sxx = sum((p[0] - _cx) ** 2 for p in poly) / n_pts
    _syy = sum((p[1] - _cy) ** 2 for p in poly) / n_pts
    _sxy = sum((p[0] - _cx) * (p[1] - _cy) for p in poly) / n_pts
    _tr = _sxx + _syy
    _det = _sxx * _syy - _sxy * _sxy
    _disc = math.sqrt(max(0.0, _tr * _tr / 4.0 - _det))
    _l1 = _tr / 2.0 + _disc
    _l2 = _tr / 2.0 - _disc
    if _l2 > 1e-9:
        elong = math.sqrt(_l1 / _l2)
    elif _l1 > 1e-9:
        # straight / collinear points: maximal elongation, not a circle
        elong = 1e6
    else:
        elong = 1.0
    elong_norm = min(1.0, (elong - 1.0) / 4.0)
    elong_bin = min(7.0, math.floor(elong_norm * P.REGION_SHAPE_ASPECT_BINS))
    sym_bin, axis_bin, fold_bin = contour_self_symmetry(poly)
    return hist_bins, area_bin, elong_bin, sym_bin, axis_bin, fold_bin, _seq


# --------------------------------------------------------------------------
# [W1] Entity source: chain-derived field regions, or the segmenter's.
#
# The Shape/identity lenses used to iterate observation.entity_indices and
# read a segmenter polyline per entity. With the segmenter removed they have
# nothing to iterate. This returns the same two things -- an iterable of
# entity anchors and a polyline accessor -- from whichever source is enabled,
# so a lens body needs no knowledge of which produced them.
#
# Neural analogue: a closed contour in V2/V4 acts as a figure and acquires
# surface properties; the field-derived entity is that figure.

```
