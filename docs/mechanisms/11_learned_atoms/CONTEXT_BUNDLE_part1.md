# CONTEXT BUNDLE — 11_learned_atoms

HEAD: c913afbd1ad3c35f9e75a7596b165e0bf8bb7dcb  (commit date 2027-01-01)

## Owned files (primary ownership)

- `learned_atoms/__init__.py` (11 lines)
- `learned_atoms/constellations.py` (284 lines)
- `learned_atoms/detector.py` (165 lines)
- `learned_atoms/fit_artifacts.py` (666 lines)
- `learned_atoms/kinds.py` (247 lines)
- `learned_atoms/linking.py` (264 lines)
- `learned_atoms/metric.py` (352 lines)
- `learned_atoms/model.py` (522 lines)
- `learned_atoms/parts.py` (220 lines)
- `learned_atoms/tracks.py` (1050 lines)
- `learned_atoms/v3_basis.py` (915 lines)
- `learned_atoms/vocab.py` (732 lines)

This bundle is self-contained: owned code verbatim first, then 1-hop external symbols, external caller snippets, and the pin-test index. Pair with WIRING.md.


## Table of contents

- block 1: `__HEADER__`
- block 2: `owned:learned_atoms/__init__.py`
- block 3: `owned:learned_atoms/constellations.py`
- block 4: `owned:learned_atoms/detector.py`
- block 5: `owned:learned_atoms/fit_artifacts.py`
- block 6: `owned:learned_atoms/kinds.py`
- block 7: `owned:learned_atoms/linking.py`
- block 8: `owned:learned_atoms/metric.py`
- block 9: `owned:learned_atoms/model.py`
- block 10: `owned:learned_atoms/parts.py`
- block 11: `owned:learned_atoms/tracks.py`
- block 12: `owned:learned_atoms/v3_basis.py`
- block 13: `owned:learned_atoms/vocab.py`
- block 14: `ext:channels_placemap/placemap_v2_precompute.py:V2_SHADOW_CONF`
- block 15: `ext:channels_placemap/placemap_v2_precompute.py:V2_SNR_ABSTAIN`
- block 16: `ext:channels_placemap/placemap_v2_precompute.py:V2_VALID_FRAC_MIN`
- block 17: `ext:channels_placemap/placemap_v2_precompute.py:_view_precompute`
- block 18: `ext:similarity_scoring/calibration.py:LLRCurve`
- block 19: `ext:similarity_scoring/calibration.py:fit_combo_weights`
- block 20: `ext:similarity_scoring/calibration.py:fit_evidence`
- block 21: `ext:similarity_scoring/retrieval.py:pre_gate`
- block 22: `caller:scripts/analyze_2_5b_phaseE.py:1`
- block 23: `caller:scripts/analyze_2_5b_phaseE.py:80`
- block 24: `caller:scripts/analyze_2_5b_phaseE.py:118`
- block 25: `caller:scripts/bench_atoms_latency.py:79`
- block 26: `caller:scripts/bench_atoms_latency.py:125`
- block 27: `caller:scripts/bench_atoms_latency.py:170`
- block 28: `caller:scripts/build_atoms_fit.py:1`
- block 29: `caller:scripts/build_atoms_fit.py:71`
- block 30: `caller:scripts/build_atoms_fit.py:177`
- block 31: `caller:scripts/diag_atoms_curves.py:1`
- block 32: `caller:scripts/diag_atoms_curves.py:25`
- block 33: `caller:scripts/diag_atoms_curves.py:54`
- block 34: `caller:scripts/eval_learned_atoms.py:1`
- block 35: `caller:scripts/eval_learned_atoms.py:62`
- block 36: `caller:scripts/eval_learned_atoms.py:213`
- block 37: `caller:scripts/make_xray_2_5b.py:25`
- block 38: `caller:scripts/make_xray_2_5b.py:67`
- block 39: `caller:scripts/make_xray_2_5b.py:119`
- block 40: `caller:scripts/mine_atom_tracks.py:1`
- block 41: `caller:scripts/mine_atom_tracks.py:86`
- block 42: `caller:scripts/mine_atom_tracks.py:225`
- block 43: `__PINS__`

### `learned_atoms/__init__.py:1-11`

```python
"""Percept6 Learned Atoms (spec v11.0).

Invariant: this package is DISABLED by default.  ``learned_atoms``
stays False until the frozen build sequence (Prompts 2-6) wires it
in behind explicit gates; the v2 pipeline is untouched and remains
golden-pinned (tests/fixtures/v2_golden.json).
"""

learned_atoms = False

__all__ = ["learned_atoms"]

```

### `learned_atoms/constellations.py:1-284`

```python
"""Percept6 Learned Atoms - constellations (Arm D) (Part 5, Stage 3).

A constellation is an anchor record plus its 6 nearest neighbours
in the same (session, frame).  Its identity key is the top-k
(k <= 3) COARSE vertex keys of the chosen triangle vertices,
ordered by the deterministic tie-break ``(defining_sig,
opp_side_len, adj_side_ratio, axis_rel)`` so (A, A, B) isosceles
patterns - where two vertices share a coarse key - order stably.
``area_norm`` (area / max_side^2, scale-free) gates the turn sign:
below ``AREA_NORM_MIN`` (0.08) the turn is reported as exactly 0
(collinear patterns carry no chirality evidence).

Matching across frames requires the same coarse vertex key; the
constellation LLR combines mean vertex pair evidence (Arm C
scores) with a geometric side-ratio penalty.  Arm D is
NON-STACKING: :func:`apply_arm_d` REPLACES the covered LAYOUT
pair term with ``constellation_llr`` (never adds both), using the
single FIT-fitted two-feature combiner
(:func:`fit_arm_d_combiner` on ``(C_llr_without_layout,
constellation_llr)``).  At most one constellation per instance
(anchor record) is kept.  Coverage is logged by
:func:`coverage_report`.

Zero masks, OpenCV-free, LF endings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import learned_atoms.fit_artifacts as FA
import learned_atoms.linking as LI

AREA_NORM_MIN = 0.08
NN_DEFAULT = 6
TOPK_DEFAULT = 3


def _vertex_coarse_key(rec, form: str = "SURFACE",
                       top_k: int = TOPK_DEFAULT) -> Tuple[int, ...]:
    """Per-vertex coarse key: the record's top-`top_k` coarse ids
    for `form` (audit fix: top_k was validated but unused; the
    coarse key now carries all top_k ids per vertex, flattened by
    the caller).  Falls back to the defining signature."""
    ids = rec.top_k_coarse_ids.get(form, ()) if rec.top_k_coarse_ids else ()
    if ids:
        return tuple(int(x) for x in ids[: int(top_k)])
    if rec.defining_sig:
        try:
            return (int(rec.defining_sig[FA.FORMS.index(form)]),)
        except (ValueError, IndexError):
            return (-1,)
    return (-1,)


@dataclass(frozen=True)
class Constellation:
    const_id: int
    session_id: str
    frame: int
    anchor_key: str
    member_keys: Tuple[str, ...]
    vertex_keys: Tuple[str, ...]           # record keys, key order
    coarse_key: Tuple[int, ...]            # coarse vertex ids, tie-broken order
    side_lens: Tuple[float, ...]           # (opp v0, opp v1, opp v2) / max_side
    area_norm: float
    turn: float                            # gated: 0 when area_norm < AREA_NORM_MIN
    axis_rel: Mapping[str, float] = field(default_factory=dict)
    form: str = "SURFACE"

    def to_dict(self) -> Dict[str, object]:
        return {
            "const_id": int(self.const_id), "session_id": self.session_id,
            "frame": int(self.frame), "anchor_key": self.anchor_key,
            "member_keys": list(self.member_keys),
            "vertex_keys": list(self.vertex_keys),
            "coarse_key": [int(x) for x in self.coarse_key],
            "side_lens": [float(x) for x in self.side_lens],
            "area_norm": float(self.area_norm), "turn": float(self.turn),
            "axis_rel": {k: float(v) for k, v in self.axis_rel.items()},
            "form": self.form,
        }


def _xy(rec) -> Tuple[float, float]:
    return (float(rec.xy[0]), float(rec.xy[1]))


def _dist(p, q) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])


def _triangle_geometry(verts):
    """(side_lens_norm, area_norm, turn_raw, axis_rel per vertex)."""
    (x0, y0), (x1, y1), (x2, y2) = [v.xy for v in verts]
    s01 = math.hypot(x1 - x0, y1 - y0)
    s12 = math.hypot(x2 - x1, y2 - y1)
    s20 = math.hypot(x0 - x2, y0 - y2)
    mx = max(s01, s12, s20, 1e-12)
    area2 = abs((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)) / 2.0
    area_norm = area2 / (mx * mx)
    cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    turn_raw = 1.0 if cross > 0 else (-1.0 if cross < 0 else 0.0)
    # axis = longest side direction
    sides = [(s01, (x0, y0), (x1, y1)), (s12, (x1, y1), (x2, y2)),
             (s20, (x2, y2), (x0, y0))]
    _ls, pa, pb = max(sides, key=lambda t: t[0])
    axis_ang = math.atan2(pb[1] - pa[1], pb[0] - pa[0])
    rel = []
    for v in verts:
        ang = math.atan2(v.xy[1] - pa[1], v.xy[0] - pa[0]) - axis_ang
        rel.append(abs(math.atan2(math.sin(ang), math.cos(ang))))
    return (s12 / mx, s20 / mx, s01 / mx), area_norm, turn_raw, rel


def _order_vertices(verts, form: str):
    """Deterministic tie-break for (A,A,B) isosceles ambiguity:
    sort by (defining_sig, opp_side_len, adj_side_ratio, axis_rel)."""
    if len(verts) != 3:
        return tuple(verts)
    sides_norm, _an, _tr, rel = _triangle_geometry(verts)
    rows = []
    for i, v in enumerate(verts):
        opp = sides_norm[i]
        adj = [sides_norm[j] for j in range(3) if j != i]
        ratio = (min(adj) / max(adj)) if max(adj) > 0 else 0.0
        rows.append((tuple(float(x) for x in v.defining_sig),
                     float(opp), float(ratio), float(rel[i]), i))
    rows.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4]))
    return tuple(verts[int(r[4])] for r in rows)


def build_constellations(records: Sequence, *, nn: int = NN_DEFAULT,
                         top_k: int = TOPK_DEFAULT,
                         form: str = "SURFACE", **kw) -> List[Constellation]:
    """Anchor + 6NN constellations per (session, frame); at most one
    per anchor instance (the anchor's own candidate)."""
    FA._reject_mask_kwargs(kw)
    if not (2 <= int(top_k) <= 3):
        raise ValueError("top_k must be in 2..3 (spec k=2..3*)")
    groups: Dict[Tuple[str, int], list] = {}
    for rec in records:
        groups.setdefault((rec.session_id, int(rec.frame)), []).append(rec)
    out: List[Constellation] = []
    # deterministic anchor order: distinctiveness desc, key asc
    anchors = sorted(records,
                     key=lambda r: (-float(r.distinctiveness),
                                    LI.record_key(r)))
    for anchor in anchors:
        sibs = groups[(anchor.session_id, int(anchor.frame))]
        nbrs = sorted((r for r in sibs if r is not anchor),
                      key=lambda r: (_dist(anchor.xy, r.xy),
                                     LI.record_key(r)))[: int(nn)]
        members = [anchor] + list(nbrs)
        if len(members) < 3:
            continue
        # triangle vertices: top distinctive members (anchor forced v0 pool)
        ranked = sorted(members,
                        key=lambda r: (-float(r.distinctiveness),
                                       LI.record_key(r)))[:3]
        verts = _order_vertices(tuple(ranked), form)
        sides, area_norm, turn_raw, rel = _triangle_geometry(verts)
        turn = turn_raw if area_norm >= AREA_NORM_MIN else 0.0
        axis_rel = {LI.record_key(v): float(rel[i])
                    for i, v in enumerate(verts)}
        out.append(Constellation(
            const_id=len(out), session_id=anchor.session_id,
            frame=int(anchor.frame), anchor_key=LI.record_key(anchor),
            member_keys=tuple(LI.record_key(m) for m in members),
            vertex_keys=tuple(LI.record_key(v) for v in verts),
            coarse_key=tuple(
                kid for v in verts
                for kid in _vertex_coarse_key(v, form, top_k)),
            side_lens=tuple(float(x) for x in sides),
            area_norm=float(area_norm), turn=float(turn),
            axis_rel=axis_rel, form=form))
    return out


def coverage_report(constellations: Sequence[Constellation],
                    records: Sequence) -> Dict[str, object]:
    """Constellation coverage logging (records in ≥1 constellation)."""
    covered = set()
    for c in constellations:
        covered.update(c.member_keys)
    n = len(records)
    return {
        "n_records": int(n),
        "n_constellations": int(len(constellations)),
        "n_records_covered": int(sum(1 for r in records
                                     if LI.record_key(r) in covered)),
        "coverage_frac": (len([1 for r in records
                                if LI.record_key(r) in covered]) / n
                          if n else 0.0),
    }


def match_constellations(consts_a: Sequence[Constellation],
                         consts_b: Sequence[Constellation]
                         ) -> List[Tuple[Constellation, Constellation]]:
    """Pairs with identical coarse vertex keys (deterministic order)."""
    by_key: Dict[Tuple[int, ...], List[Constellation]] = {}
    for c in consts_b:
        by_key.setdefault(tuple(c.coarse_key), []).append(c)
    pairs = []
    for ca in consts_a:
        for cb in by_key.get(tuple(ca.coarse_key), ()):
            if ca.form != cb.form:
                continue  # [Audit fix] forms must agree to match
            if ca.turn != cb.turn and ca.area_norm >= AREA_NORM_MIN \
                    and cb.area_norm >= AREA_NORM_MIN:
                continue  # chirality mismatch on well-formed triangles
            pairs.append((ca, cb))
    pairs.sort(key=lambda p: (p[0].anchor_key, p[0].const_id,
                              p[1].const_id))
    return pairs


def constellation_llr(ca: Constellation, cb: Constellation,
                      vertex_scores: Sequence[float]) -> float:
    """Matched-constellation LLR: mean vertex evidence minus a
    geometric side-ratio penalty (scale-free)."""
    if not vertex_scores:
        return 0.0
    pen = 0.0
    for x, y in zip(ca.side_lens, cb.side_lens):
        if x > 0 and y > 0:
            pen += abs(math.log(x / y))
    # [Audit fix] slot-aligned scores: missing vertices (None)
    # count as -1.0 LLR evidence instead of being dropped.
    present = [float(v) for v in vertex_scores if v is not None]
    missing = len(vertex_scores) - len(present)
    return float((sum(present) - 1.0 * missing)
                 / len(vertex_scores) - pen)


def fit_arm_d_combiner(c_without_layout: Sequence[Optional[float]],
                       constellation_llr_values: Sequence[Optional[float]],
                       labels: Sequence[bool], **kw) -> Dict[str, float]:
    """FIT the non-stacking Arm D combiner on (C_llr, constellation_llr):
    one ``fit_combo_weights`` fit over the two features; channels
    under MIN_PAIRS_PER_CURVE non-None are zeroed by the estimator
    guard in model.fit_combo_weights_oof-style counting here."""
    FA._reject_mask_kwargs(kw)
    feats = {
        "C": [None if v is None else float(v)
              for v in c_without_layout],
        "CONST": [None if v is None else float(v)
                  for v in constellation_llr_values],
    }
    from similarity_scoring.calibration import fit_combo_weights as _fcw
    kept = [k for k in ("C", "CONST")
            if sum(1 for v in feats[k] if v is not None)
            >= FA.MIN_PAIRS_PER_CURVE]
    out = {"C": 0.0, "CONST": 0.0}
    if not kept or not labels or not any(labels) or all(labels):
        return out
    matrix = [[(float(feats[k][i]) if feats[k][i] is not None else 0.0)
               for k in kept] for i in range(len(labels))]
    w = _fcw(matrix, list(labels), channels=tuple(kept))
    for k in kept:
        out[k] = float(w[k])
    return out


def apply_arm_d(c_channel_llrs: Mapping[str, Optional[float]],
                c_llr_without_layout: float,
                constellation_llr_value: Optional[float],
                weights: Mapping[str, float], *,
                layout_channel: str = "LAYOUT") -> float:
    """Non-stacking Arm D combination: when a constellation covers
    the pair, its LLR REPLACES the LAYOUT term (w_C * C_without_layout
    + w_CONST * constellation_llr); otherwise fall back to full C
    (including the LAYOUT term when present)."""
    if constellation_llr_value is not None:
        return float(float(weights.get("C", 0.0)) * float(c_llr_without_layout)
                     + float(weights.get("CONST", 0.0))
                     * float(constellation_llr_value))
    total = float(c_llr_without_layout)
    lay = c_channel_llrs.get(layout_channel)
    if lay is not None:
        total += float(lay)
    return total

```

### `learned_atoms/detector.py:1-165`

```python
"""Percept6 Learned Atoms - multi-scale detector (Part 2, spec v11.0).

Pure NumPy/SciPy (OpenCV-free): per v3 radius tier
(``v3_basis.radii_for_shape`` = short_side / {32, 22, 16}) a
Shi-Tomasi corner response on log-luminance (exposure-evened,
matching the placemap gradient convention) + non-maximum
suppression, plus a sparse interior grid (``kind="grid"``,
``is_grid=True`` downstream) covering flat interiors corners
cannot.  No masks anywhere: a ``*mask*`` keyword to any public
entry point raises (fail-closed).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter as _gf
from scipy.ndimage import maximum_filter as _mf
from scipy.spatial import cKDTree

from learned_atoms.v3_basis import radii_for_shape

RESP_ABS_MIN = 1e-6        # log-gradient^2 floor for lam_min
GRID_DEDUPE_FRAC = 0.45    # drop grid pts this close (x r) to a corner


def _reject_mask_kwargs(kw: dict) -> None:
    bad = sorted(k for k in kw if "mask" in k.lower())
    if bad:
        raise ValueError(
            "mask inputs are forbidden in atom mining/fitting "
            "(offending arguments: %s)" % ", ".join(bad))


@dataclass(frozen=True)
class Detection:
    x: float
    y: float
    radius: float
    kind: str            # "harris" | "grid"
    response: float      # Shi-Tomasi lam_min (0.0-ish for grid pts)


def _log_grey(grey) -> np.ndarray:
    arr = np.asarray(grey)
    if arr.ndim != 2:
        raise ValueError("grey must be a 2D plane, got shape %r"
                         % (arr.shape,))
    g = arr.astype(np.float64)
    if not np.all(np.isfinite(g)):
        raise ValueError("grey contains non-finite values")
    # scale by DTYPE first [audit]: integer data is 0..255 by
    # convention — an ultra-dark uint8 frame (max == 1) must not be
    # misread as float [0, 1].  Float data above 1.5 keeps the legacy
    # 0..255-float interpretation.
    if np.issubdtype(arr.dtype, np.integer):
        g = g / 255.0
    elif g.size and float(g.max()) > 1.5:
        g = g / 255.0
    return np.log(np.maximum(g, 1e-3))


def _shi_tomasi(lg: np.ndarray, radius: float) -> np.ndarray:
    """lam_min of the structure tensor at this tier's scale."""
    r = float(radius)
    sig_g = max(1.0, r / 8.0)          # gradient smoothing
    sig_i = max(1.5, 0.4 * r)          # tensor integration
    sm = _gf(lg, sigma=sig_g)
    gy, gx = np.gradient(sm)
    jxx = _gf(gx * gx, sigma=sig_i)
    jyy = _gf(gy * gy, sigma=sig_i)
    jxy = _gf(gx * gy, sigma=sig_i)
    disc = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
    return 0.5 * ((jxx + jyy) - disc)


def _corners(resp: np.ndarray, radius: float, margin: int,
             response_rel: float, max_points: int,
             nms_frac: float) -> List[Tuple[int, int, float]]:
    h, w = resp.shape
    interior = resp[margin:h - margin:2, margin:w - margin:2] \
        if h > 2 * margin and w > 2 * margin else resp[::2, ::2]
    if interior.size == 0:
        return []
    robust_max = float(np.percentile(interior, 99.9))
    thr = max(RESP_ABS_MIN, response_rel * robust_max)
    work = resp.copy()
    work[:margin] = -np.inf
    work[h - margin:] = -np.inf
    work[:, :margin] = -np.inf
    work[:, w - margin:] = -np.inf
    win = int(round(2.0 * nms_frac * float(radius)))
    win = max(3, win | 1)
    keep = (work == _mf(work, size=win, mode="nearest")) & (work >= thr)
    ys, xs = np.nonzero(keep)
    if ys.size == 0:
        return []
    vals = work[ys, xs]
    if vals.size > max_points:
        top = np.argpartition(vals, -max_points)[-max_points:]
        ys, xs, vals = ys[top], xs[top], vals[top]
    order = np.argsort(-vals, kind="stable")
    return [(int(xs[i]), int(ys[i]), float(vals[i])) for i in order]


def _grid(shape, radius: float, margin: int,
          spacing_frac: float) -> List[Tuple[int, int]]:
    h, w = int(shape[0]), int(shape[1])
    spacing = max(6.0, float(spacing_frac) * float(radius))
    x0 = margin + 0.5 * spacing
    y0 = margin + 0.5 * spacing
    xs = np.arange(x0, w - margin, spacing)
    ys = np.arange(y0, h - margin, spacing)
    if xs.size == 0 or ys.size == 0:
        return []
    return [(int(round(float(x))), int(round(float(y))))
            for y in ys for x in xs
            if margin <= round(float(x)) < w - margin
            and margin <= round(float(y)) < h - margin]


def detect_by_tier(grey, radii: Optional[Sequence[float]] = None, *,
                   max_points_per_tier: int = 700,
                   grid_spacing_frac: float = 1.25,
                   response_rel: float = 0.01,
                   nms_frac: float = 0.75,
                   border_pad: int = 4,
                   **kw) -> Dict[float, List[Detection]]:
    """Detections per tier radius: Shi-Tomasi corners + interior grid."""
    _reject_mask_kwargs(kw)
    lg = _log_grey(grey)
    shape = lg.shape
    tiers = tuple(float(r) for r in (radii if radii is not None
                                     else radii_for_shape(shape)))
    out: Dict[float, List[Detection]] = {}
    for r in tiers:
        margin = int(np.ceil(r)) + int(border_pad)
        resp = _shi_tomasi(lg, r)
        corners = _corners(resp, r, margin, response_rel,
                           int(max_points_per_tier), nms_frac)
        dets = [Detection(float(x), float(y), r, "harris", float(v))
                for (x, y, v) in corners]
        grid = _grid(shape, r, margin, grid_spacing_frac)
        if dets and grid:
            tree = cKDTree(np.array([(d.x, d.y) for d in dets]))
            gxy = np.array(grid, dtype=np.float64)
            dist, _ = tree.query(gxy, k=1)
            grid = [g for g, dd in zip(grid, dist)
                    if dd >= GRID_DEDUPE_FRAC * r]
        for (gx_, gy_) in grid:
            dets.append(Detection(float(gx_), float(gy_), r, "grid",
                                  float(resp[gy_, gx_])))
        out[r] = dets
    return out


def detect(grey, radii: Optional[Sequence[float]] = None,
           **kw) -> List[Detection]:
    """All tiers flattened (radius, harris-before-grid, response desc)."""
    by_tier = detect_by_tier(grey, radii, **kw)
    flat: List[Detection] = []
    for r in sorted(by_tier):
        flat.extend(by_tier[r])
    return flat

```

### `learned_atoms/fit_artifacts.py:1-666`

```python
"""Percept6 Learned Atoms - FIT artifacts + raw-distance calibration
(Part 2.5a, spec v11.0).

Frozen on the FIT split ONLY (see ``tracks.assign_splits`` /
``assert_split_hygiene``; instance_group isolation is a split-level
property enforced fail-closed before any fitting):

* ``global_mean`` / ``global_spread`` (g_j) per v3 form - per-dim
  location/scale over FIT blocks (valid dims only; spread floored
  relative to |mean| so a constant FIT dim cannot explode dz).
  Global weights are FIXED at 1.0 (no learned per-dim weights in
  2.5a).
* ``READOUT_TEMPERATURE_V3`` (T_c) per form - label-free, fitted by
  bisection on FIT cross-pairs so the mean random-pair agreement
  ``exp(-d_raw / T_c)`` equals e^-1 (the v2 convention).
* ``min_dims_c`` per form (``v3_basis.MIN_DIMS``, frozen).
* ``L_c^raw`` per form - LLR curves over the calibration similarity
  ``sim_cal = 1 / (1 + exp(clip(d_raw / T_c, -60, 60)))`` fitted with
  ``matching.m70.calibration.fit_evidence`` (chance frozen at 0.0).
  A curve ABSTAINS (None) below ``MIN_PAIRS_PER_CURVE`` valid
  positive or negative FIT pairs.

Raw distance (per form): bounded per-dim kernel
``d_raw = mean_{j in V} (1 - exp(-dz_j^2 / T_dim,c))`` with
``V = mask(a) & mask(b)`` and ``dz_j = (a_j - b_j) / g_j``; ``None``
(abstain) when ``|V| < min_dims_c``.  [2.5a audit] the unbounded
mean-dz^2 let one corrupted dim (shadow crossing a ring) sink a
true pair; the bounded kernel (v2's proven per-dim combination)
caps per-dim damage at 1 and closed half the SURFACE dev gap.
``T_dim,c`` is FIT-only label-free (mean FIT-negative kernel
agreement = e^-1, v2 convention).  The invariance similarity is
``sim_inv = exp(-d_raw / T_c)`` (NOT the sigmoid - the sigmoid is
only the calibration input).  Zero masks: any ``*mask*`` keyword to
a public entry point raises (fail-closed).  OpenCV-free.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import learned_atoms.v3_basis as V3
from similarity_scoring.calibration import LLRCurve, fit_evidence

FORMS: Tuple[str, ...] = ("BOUNDARY-full", "BOUNDARY-collapsed",
                          "COLOUR", "SURFACE", "LAYOUT-pol", "LAYOUT-ax")
FORM_CHANNEL: Dict[str, str] = {
    "BOUNDARY-full": "BOUNDARY", "BOUNDARY-collapsed": "BOUNDARY",
    "COLOUR": "COLOUR", "SURFACE": "SURFACE",
    "LAYOUT-pol": "LAYOUT", "LAYOUT-ax": "LAYOUT",
}
#: channel -> candidate forms (two-sided selection picks one)
CHANNEL_FORMS: Dict[str, Tuple[str, ...]] = {
    "BOUNDARY": V3.BOUNDARY_FORMS, "COLOUR": ("COLOUR",),
    "SURFACE": ("SURFACE",), "LAYOUT": V3.LAYOUT_FORMS,
}
RELATION_RAW = "raw"
#: [Part 3] blended-curve relations (vocabulary-mixture distances;
#: separate coarse-only / fine curves, never mixed with L_c^raw).
RELATION_BLEND_COARSE = "blend-coarse"
RELATION_BLEND_FINE = "blend-fine"
BLEND_MODES = ("coarse_only", "fine")
MIN_PAIRS_PER_CURVE = 200

#: [2.5b] diagnostic reporting floor: per-form RAW (pre-curve)
#: TPR@1%FPR must reach this on BOTH held-out splits (dev + test)
#: for a GO verdict in the --full report.  Reporting only -- no
#: production gate consumes it; 0.50 = at least half the positives
#: recovered at a 1% false-positive budget.
REPORT_FLOOR_TPR = 0.50
#: per-dim spread floor: max(std, SPREAD_FLOOR_REL * (1 + |mean|))
SPREAD_FLOOR_REL = 1e-3
SCHEMA = "atoms-fit-v4"  # [1D.5] FORM_DIMS changed (BASIS v6: SURFACE 12, LAYOUT-pol 35, LAYOUT-ax 18, BOUNDARY-full 18, COLOUR 8)


def _reject_mask_kwargs(kw: dict) -> None:
    bad = sorted(k for k in kw if "mask" in k.lower())
    if bad:
        raise ValueError(
            "mask inputs are forbidden in atom mining/fitting "
            "(offending arguments: %s)" % ", ".join(bad))


# --------------------------------------------------------------- globals
def compute_globals(blocks_by_form: Mapping[str, Iterable[V3.V3Block]],
                    **kw) -> Tuple[Dict[str, Tuple[float, ...]],
                                   Dict[str, Tuple[float, ...]]]:
    """Per-form (global_mean, global_spread) over FIT blocks.

    Only dims valid on a block contribute.  A dim never valid in FIT
    gets mean 0.0 / spread 1.0 (it can only enter a distance if a
    later patch marks it valid on both sides - documented fallback).
    Spread uses ddof=1 and the relative floor above."""
    _reject_mask_kwargs(kw)
    means: Dict[str, Tuple[float, ...]] = {}
    spreads: Dict[str, Tuple[float, ...]] = {}
    for form in FORMS:
        dim = V3.FORM_DIMS[form]
        cols: List[List[float]] = [[] for _ in range(dim)]
        for blk in blocks_by_form.get(form, ()):
            if not blk.valid:
                continue  # [Audit B1] invalid blocks never enter FIT stats
            if (form == "COLOUR"
                    and blk.chroma_mean < V3.COLOUR_CHROMA_FLOOR):
                # [Part 2A3] achromatic blocks (vec ~ 0) would shrink
                # the COLOUR spread toward the shadow-noise floor;
                # they abstain pair-wise anyway, so exclude them
                # from FIT globals entirely.
                continue
            if len(blk.vec) != dim:
                raise ValueError("block for %s has len %d != %d"
                                 % (form, len(blk.vec), dim))
            for j, ok in enumerate(blk.valid_mask):
                if ok:
                    cols[j].append(float(blk.vec[j]))
        mu = np.zeros(dim)
        sd = np.ones(dim)
        for j, vals in enumerate(cols):
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            mu[j] = float(arr.mean())
            s = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
            sd[j] = max(s, SPREAD_FLOOR_REL * (1.0 + abs(mu[j])), 1e-12)
        means[form] = tuple(float(v) for v in mu)
        spreads[form] = tuple(float(v) for v in sd)
    return means, spreads


# -------------------------------------------------------------- distance
def dz2_vector(a: V3.V3Block, b: V3.V3Block,
               spread: Sequence[float], min_dims: int,
               **kw) -> Optional[np.ndarray]:
    """Per-dim squared z-distances over V = mask(a) & mask(b), or
    None (abstain) when |V| < min_dims.  ``spread`` is the form's FIT
    global_spread (g_j); global_mean cancels in the difference."""
    _reject_mask_kwargs(kw)
    # [Audit B1] an invalid block (flat BOUNDARY, low-contrast LAYOUT,
    # SNR-abstained COLOUR) carries no measurement, whatever its mask
    # bits say — never scored.
    if not (a.valid and b.valid):
        return None
    # [Audit C5] pair-level achromatic abstention: both sides below
    # the chroma floor carry no COLOUR identity signal (their
    # distance is ~0 to EVERY achromatic patch).  One achromatic
    # side vs a chromatic side is a valid mismatch measurement.
    if (a.chroma_mean < V3.COLOUR_CHROMA_FLOOR
            and b.chroma_mean < V3.COLOUR_CHROMA_FLOOR):
        return None
    if len(a.vec) != len(b.vec) or len(a.vec) != len(spread):
        raise ValueError("vec/spread length mismatch: %d / %d / %d"
                         % (len(a.vec), len(b.vec), len(spread)))
    va = np.asarray(a.vec, dtype=np.float64)
    vb = np.asarray(b.vec, dtype=np.float64)
    g = np.asarray(spread, dtype=np.float64)
    if not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb))
            and np.all(np.isfinite(g)) and np.all(g > 0.0)):
        raise ValueError("non-finite vec/spread or non-positive spread")
    both = np.array([x and y for x, y in zip(a.valid_mask, b.valid_mask)])
    if int(both.sum()) < int(min_dims):
        return None
    dz = (va - vb) / g
    return dz[both] ** 2


def kernel_distance(dz2: Sequence[float], kernel_temp: float) -> float:
    """Bounded per-dim kernel distance mean_j (1 - exp(-dz2_j / T_dim))
    in [0, 1): 0 = identical, ->1 when every dim disagrees."""
    t = float(kernel_temp)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("kernel_temp must be finite > 0, got %r" % (t,))
    arr = np.asarray(dz2, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("empty dz2 vector")
    return float(np.mean(1.0 - np.exp(-arr / t)))


def raw_distance(a: V3.V3Block, b: V3.V3Block,
                 spread: Sequence[float], min_dims: int,
                 kernel_temp: float = 1.0, **kw) -> Optional[float]:
    """Bounded kernel d_raw over V = mask(a) & mask(b), or None
    (abstain) when |V| < min_dims."""
    _reject_mask_kwargs(kw)
    dz2 = dz2_vector(a, b, spread, min_dims)
    if dz2 is None:
        return None
    return kernel_distance(dz2, kernel_temp)


def fit_kernel_temperature(neg_dz2: Iterable[Sequence[float]], **kw) -> float:
    """Label-free T_dim,c: bisection so the mean FIT-negative kernel
    agreement mean_j exp(-dz2_j / T) equals e^-1 (v2 convention).
    Degenerate inputs (no rows, or all dz2 == 0) return 1.0."""
    _reject_mask_kwargs(kw)
    rows = [np.asarray(r, dtype=np.float64) for r in neg_dz2
            if r is not None and len(r) > 0]
    if not rows:
        return 1.0
    mx = max(float(r.max()) for r in rows)
    if not (math.isfinite(mx) and mx > 0.0):
        return 1.0
    # [Audit C6] unreachable-target guard: the agreement floor as
    # T->0 is the share of zero DIMENSIONS (empty histogram bins
    # produce those without whole rows being zero); if that share
    # exceeds the e^-1 target the bisection collapses T -> 1e-12.
    if float(np.mean([np.mean(r == 0.0) for r in rows])) \
            > math.exp(-1.0):
        return float(min(float(r[r > 0.0].min()) for r in rows
                         if np.any(r > 0.0)))
    target = math.exp(-1.0)
    lo, hi = 1e-12, 1e12
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        m = float(np.mean([np.mean(np.exp(-r / mid)) for r in rows]))
        if m > target:
            hi = mid
        else:
            lo = mid
    return float(math.sqrt(lo * hi))


def sim_cal(d_raw: float, temperature: float) -> float:
    """Calibration similarity: 1 / (1 + exp(clip(d/T, -60, 60)))."""
    t = float(temperature)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("temperature must be finite > 0, got %r" % (t,))
    z = float(np.clip(float(d_raw) / t, -60.0, 60.0))
    return 1.0 / (1.0 + math.exp(z))


def sim_inv(d_raw: float, temperature: float) -> float:
    """Invariance similarity exp(-d/T) (NOT the sigmoid)."""
    t = float(temperature)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("temperature must be finite > 0, got %r" % (t,))
    return float(math.exp(-max(0.0, float(d_raw)) / t))


def select_form(channel: str, forms_a: Mapping[str, V3.V3Block],
                forms_b: Mapping[str, V3.V3Block]) -> str:
    """Two-sided form selection for a channel (spec rules)."""
    if channel == "BOUNDARY":
        return V3.select_boundary_form(forms_a["BOUNDARY-full"],
                                       forms_b["BOUNDARY-full"])
    if channel == "LAYOUT":
        return V3.select_layout_form(forms_a["LAYOUT-pol"],
                                     forms_b["LAYOUT-pol"])
    if channel in CHANNEL_FORMS:
        return channel
    raise ValueError("unknown channel %r" % (channel,))


# ------------------------------------------------------------ temperature
def fit_temperature(d_neg: Sequence[float], **kw) -> float:
    """Label-free T_c: bisection so mean exp(-d/T) over FIT random
    cross-pairs equals e^-1 (v2 convention).  Degenerate inputs
    (no finite d, or all d == 0) return 1.0 (documented)."""
    _reject_mask_kwargs(kw)
    ds = np.asarray([float(d) for d in d_neg
                     if d is not None and math.isfinite(float(d))],
                    dtype=np.float64)
    if ds.size == 0 or float(ds.max()) <= 0.0:
        return 1.0
    if float(ds.min()) < 0.0:
        raise ValueError("negative d_raw in temperature fit")
    # [Audit] if more than e^-1 of distances are exactly 0 the target
    # mean exp(-d/T) = e^-1 is unreachable (limit as T->0 is P(d=0))
    # and bisection would silently collapse T toward 1e-12.  Fall
    # back to the smallest positive distance scale (documented).
    if float(np.mean(ds == 0.0)) > math.exp(-1.0):
        return float(ds[ds > 0.0].min())
    target = math.exp(-1.0)
    lo, hi = 1e-12, 1e12
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if float(np.mean(np.exp(-ds / mid))) > target:
            hi = mid
        else:
            lo = mid
    return float(math.sqrt(lo * hi))


# ----------------------------------------------------------------- curves
def fit_form_curve(form: str, d_pos: Sequence[Optional[float]],
                   objs_pos: Sequence[Tuple[str, str]],
                   d_neg: Sequence[Optional[float]],
                   objs_neg: Sequence[Tuple[str, str]],
                   temperature: float, **kw) -> Optional[LLRCurve]:
    """Fit L_c^raw for one form, or None (abstain) when either class
    has < MIN_PAIRS_PER_CURVE valid (finite, non-abstained) pairs or
    the calibrator returns the neutral zero-signal curve."""
    _reject_mask_kwargs(kw)
    if form not in FORMS:
        raise ValueError("unknown form %r" % (form,))
    # [Audit] zip would silently truncate mismatched lists — fail loud.
    if len(d_pos) != len(objs_pos) or len(d_neg) != len(objs_neg):
        raise ValueError(
            "distances/objs length mismatch for %s: pos %d/%d neg %d/%d"
            % (form, len(d_pos), len(objs_pos), len(d_neg), len(objs_neg)))
    t = float(temperature)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("temperature must be finite > 0, got %r" % (t,))
    vp, op = [], []
    for d, (oa, ob) in zip(d_pos, objs_pos):
        if d is not None and math.isfinite(float(d)):
            vp.append(sim_cal(float(d), t))
            op.append((oa, ob))
    vn, on = [], []
    for d, (oa, ob) in zip(d_neg, objs_neg):
        if d is not None and math.isfinite(float(d)):
            vn.append(sim_cal(float(d), t))
            on.append((oa, ob))
    if len(vp) < MIN_PAIRS_PER_CURVE or len(vn) < MIN_PAIRS_PER_CURVE:
        return None
    curve = fit_evidence(vp + vn, [True] * len(vp) + [False] * len(vn),
                         [o for o, _ in op + on], [o for _, o in op + on],
                         form, RELATION_RAW)
    if int(sum(curve.n_same)) == 0 and int(sum(curve.n_cross)) == 0:
        return None  # neutral zero-signal curve -> abstain
    return curve


def fit_blend_form_curve(form: str, d_pos: Sequence[Optional[float]],
                         objs_pos: Sequence[Tuple[str, str]],
                         d_neg: Sequence[Optional[float]],
                         objs_neg: Sequence[Tuple[str, str]],
                         temperature: float, mode: str, **kw
                         ) -> Optional[LLRCurve]:
    """Fit one ``L_c^blend`` curve (coarse-only or fine mode), or
    None (abstain).

    Counts NON-None finite distances per class against
    ``MIN_PAIRS_PER_CURVE`` (200 pos + 200 neg); below the floor -
    or on a neutral zero-signal calibrator output - the curve is
    None and callers abstain.  A blended LLR is NEVER filled with
    0.0 for a missing curve (that fabrication path exists only in
    the legacy raw ``score2`` fallback, pinned by Part 2.5a tests).
    """
    _reject_mask_kwargs(kw)
    if form not in FORMS:
        raise ValueError("unknown form %r" % (form,))
    if mode not in BLEND_MODES:
        raise ValueError("unknown blend mode %r" % (mode,))
    if len(d_pos) != len(objs_pos) or len(d_neg) != len(objs_neg):
        raise ValueError(
            "distances/objs length mismatch for %s: pos %d/%d neg %d/%d"
            % (form, len(d_pos), len(objs_pos), len(d_neg), len(objs_neg)))
    t = float(temperature)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("temperature must be finite > 0, got %r" % (t,))
    vp, op = [], []
    for d, (oa, ob) in zip(d_pos, objs_pos):
        if d is not None and math.isfinite(float(d)):
            vp.append(sim_cal(float(d), t))
            op.append((oa, ob))
    vn, on = [], []
    for d, (oa, ob) in zip(d_neg, objs_neg):
        if d is not None and math.isfinite(float(d)):
            vn.append(sim_cal(float(d), t))
            on.append((oa, ob))
    if len(vp) < MIN_PAIRS_PER_CURVE or len(vn) < MIN_PAIRS_PER_CURVE:
        return None
    relation = RELATION_BLEND_COARSE if mode == "coarse_only" \
        else RELATION_BLEND_FINE
    curve = fit_evidence(vp + vn, [True] * len(vp) + [False] * len(vn),
                         [o for o, _ in op + on], [o for _, o in op + on],
                         form, relation)
    if int(sum(curve.n_same)) == 0 and int(sum(curve.n_cross)) == 0:
        return None  # neutral zero-signal curve -> abstain, never 0.0
    return curve


def tpr_at_fpr(pos_scores: Sequence[float], neg_scores: Sequence[float],
               fpr: float = 0.01,
               pos_tie: Optional[Sequence[float]] = None,
               neg_tie: Optional[Sequence[float]] = None) -> float:
    """TPR at the largest threshold whose FP count is <= fpr * n_neg
    (exact FP budget; constant scores honestly yield 0).

    [1C.1 tie-breaking] calibrated scores saturate in the curve's
    flat top/bottom regions (every sim beyond the last knot midpoint
    maps to the same LLR), so top-bin ties made post-curve TPR
    collapse to 0.000 even when the raw ranking was perfect.
    ``pos_tie``/``neg_tie`` (normalized raw distance ``-d / T_c``,
    higher = closer) break score ties lexicographically: thresholds
    are (score, tie) pairs, exact FP budget on the pair order.
    Without ties the legacy score-only behaviour is unchanged."""
    # [Audit] non-finite scores are a caller bug (abstentions must be
    # excluded by the CALLER and reported as coverage, consistently
    # across arms) — fail loud instead of silently changing denominators.
    pos = np.asarray([float(s) for s in pos_scores], dtype=np.float64)
    neg = np.asarray([float(s) for s in neg_scores], dtype=np.float64)
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(neg))):
        raise ValueError("non-finite scores in tpr_at_fpr")
    if (pos_tie is None) != (neg_tie is None):
        raise ValueError("pos_tie and neg_tie must be given together")
    if pos_tie is not None:
        pt = np.asarray([float(s) for s in pos_tie], dtype=np.float64)
        nt = np.asarray([float(s) for s in neg_tie], dtype=np.float64)
        if pt.shape != pos.shape or nt.shape != neg.shape:
            raise ValueError("tie arrays must match score shapes")
        if not (np.all(np.isfinite(pt)) and np.all(np.isfinite(nt))):
            raise ValueError("non-finite ties in tpr_at_fpr")
        if pos.size == 0 or neg.size == 0:
            return 0.0
        max_fp = int(float(fpr) * neg.size)
        pos_sorted = np.sort(pos)
        neg_sorted = np.sort(neg)
        best = 0.0
        for s in np.unique(pos)[::-1]:
            gt_fp = neg.size - int(np.searchsorted(
                neg_sorted, s, side="right"))
            gt_tp = pos.size - int(np.searchsorted(
                pos_sorted, s, side="right"))
            eq_nt = np.sort(nt[neg == s])
            eq_pt = np.sort(pt[pos == s])
            #: [S2.2-10] sorted tie arrays + searchsorted replace
            #: the per-threshold np.sum scans (quadratic in tie-
            #: group size under heavy ties).  Counts are exact:
            #: #{x >= t} == size - searchsorted(x_sorted, t, 'left').
            for t in np.unique(eq_pt)[::-1]:
                fp = gt_fp + int(eq_nt.size - np.searchsorted(
                    eq_nt, t, side="left"))
                if fp <= max_fp:
                    tp = (gt_tp + int(eq_pt.size - np.searchsorted(
                        eq_pt, t, side="left"))) / pos.size
                    best = max(best, tp)
        return float(best)
    if pos.size == 0 or neg.size == 0:
        return 0.0
    max_fp = int(float(fpr) * neg.size)
    neg_sorted = np.sort(neg)
    best = 0.0
    for s in np.unique(pos):
        fp = int(neg.size - np.searchsorted(neg_sorted, s, side="left"))
        if fp <= max_fp:
            tp = float(np.mean(pos >= s))
            best = max(best, tp)
    return float(best)


# --------------------------------------------------------------- artifact
@dataclass(frozen=True)
class AtomsFit:
    """Frozen FIT artifacts for raw-mode (2.5a) v3 scoring."""
    basis_version: str
    mode: str
    global_mean: Dict[str, Tuple[float, ...]]
    global_spread: Dict[str, Tuple[float, ...]]
    temperature_v3: Dict[str, float]
    kernel_temperature: Dict[str, float]
    min_dims: Dict[str, int]
    curves_raw: Dict[str, Optional[LLRCurve]]
    counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    split_map: Dict[str, str] = field(default_factory=dict)
    #: [Part 3] cross-fitted blended curves per mode (None per form
    #: until a --full FIT supplies >= MIN_PAIRS_PER_CURVE non-None
    #: OOF pairs per class; missing blend curves ALWAYS abstain in
    #: metric.py - never the raw 0.0 fallback).
    curves_blend_coarse: Dict[str, Optional[LLRCurve]] = \
        field(default_factory=dict)
    curves_blend_fine: Dict[str, Optional[LLRCurve]] = \
        field(default_factory=dict)
    #: [Part 3] serialized deployable HierarchicalVocab (vocab.py
    #: ``to_dict``) refit on full labelled FIT; None in raw-only
    #: mode.  Stored as a plain dict so this module stays
    #: import-cycle-free (vocab.py imports fit_artifacts).
    vocab: Optional[Mapping[str, object]] = None

    def __post_init__(self) -> None:
        if self.basis_version != V3.BASIS_VERSION:
            raise ValueError("basis_version %r != %r"
                             % (self.basis_version, V3.BASIS_VERSION))
        for form in FORMS:
            for name, table in (("global_mean", self.global_mean),
                                ("global_spread", self.global_spread)):
                vals = table.get(form)
                if vals is None or len(vals) != V3.FORM_DIMS[form]:
                    raise ValueError("%s[%s] must have %d dims"
                                     % (name, form, V3.FORM_DIMS[form]))
                if not all(math.isfinite(float(v)) for v in vals):
                    raise ValueError("%s[%s] non-finite" % (name, form))
            if any(float(v) <= 0.0 for v in self.global_spread[form]):
                raise ValueError("global_spread[%s] must be > 0" % form)
            t = self.temperature_v3.get(form)
            if t is None or not (math.isfinite(float(t)) and float(t) > 0.0):
                raise ValueError("temperature_v3[%s] must be finite > 0"
                                 % form)
            kt = self.kernel_temperature.get(form)
            if kt is None or not (math.isfinite(float(kt))
                                  and float(kt) > 0.0):
                raise ValueError("kernel_temperature[%s] must be > 0"
                                 % form)
            md = self.min_dims.get(form)
            if md is None or not (1 <= int(md) <= V3.FORM_DIMS[form]):
                raise ValueError("min_dims[%s] out of range" % form)
            c = self.curves_raw.get(form)
            if c is not None and c.chance != 0.0:
                raise ValueError("curves_raw[%s] chance must be 0.0" % form)
        #: [Part 3] normalise blend-curve tables (missing -> None
        #: per form) and validate chance + vocab basis.
        for _name in ("curves_blend_coarse", "curves_blend_fine"):
            _tab = dict(getattr(self, _name) or {})
            for form in FORMS:
                _c = _tab.get(form)
                if _c is not None and _c.chance != 0.0:
                    raise ValueError("%s[%s] chance must be 0.0"
                                     % (_name, form))
                _tab[form] = _c
            object.__setattr__(self, _name, _tab)
        if self.vocab is not None:
            _vb = self.vocab.get("basis_version")
            if _vb is not None and str(_vb) != self.basis_version:
                raise ValueError(
                    "vocab basis_version %r != fit %r (hard reject)"
                    % (_vb, self.basis_version))

    # -- scoring ------------------------------------------------------
    def form_distance(self, channel: str,
                      forms_a: Mapping[str, V3.V3Block],
                      forms_b: Mapping[str, V3.V3Block], **kw
                      ) -> Tuple[str, Optional[float]]:
        """(selected form, d_raw or None-abstain) for a channel pair."""
        _reject_mask_kwargs(kw)
        form = select_form(channel, forms_a, forms_b)
        d = raw_distance(forms_a[form], forms_b[form],
                         self.global_spread[form], self.min_dims[form],
                         self.kernel_temperature[form])
        return form, d

    def similarity_inv(self, channel: str,
                       forms_a: Mapping[str, V3.V3Block],
                       forms_b: Mapping[str, V3.V3Block], **kw
                       ) -> Optional[float]:
        _form, d = self.form_distance(channel, forms_a, forms_b, **kw)
        if d is None:
            return None
        return sim_inv(d, self.temperature_v3[_form])

    def score2(self, channel: str, forms_a: Mapping[str, V3.V3Block],
               forms_b: Mapping[str, V3.V3Block], **kw
               ) -> Optional[Tuple[float, float]]:
        """(calibrated LLR, raw tie-break) for a channel pair.

        [1C.1] the raw term ``-d / T_form`` (higher = closer) breaks
        calibrated top-bin ties in ranking metrics (``tpr_at_fpr``)
        exactly, with no epsilon distortion of the LLR.  Sparse
        FALLBACK forms with no fitted curve (BOUNDARY-collapsed /
        LAYOUT-ax under MIN_PAIRS_PER_CURVE) return the neutral
        zero-signal LLR 0.0 -- a valid score, not an abstention --
        so they keep coverage; only a distance abstention (d None)
        returns None."""
        _reject_mask_kwargs(kw)
        form, d = self.form_distance(channel, forms_a, forms_b)
        if d is None:
            return None
        t = float(self.temperature_v3[form])
        raw = -float(d) / t
        curve = self.curves_raw.get(form)
        if curve is None:
            return (0.0, raw)
        return (float(curve.score(sim_cal(d, t))), raw)

    def score(self, channel: str, forms_a: Mapping[str, V3.V3Block],
              forms_b: Mapping[str, V3.V3Block], **kw) -> Optional[float]:
        """Calibrated LLR via L_c^raw; None only when the selected
        form's distance abstains (un-curved forms fall back to the
        neutral 0.0 -- see score2)."""
        r = self.score2(channel, forms_a, forms_b, **kw)
        return None if r is None else r[0]

    # -- serialization --------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "schema": SCHEMA,
            "basis_version": self.basis_version,
            "mode": self.mode,
            "global_weights_fixed": 1.0,
            "global_mean": {f: [float(v) for v in self.global_mean[f]]
                            for f in FORMS},
            "global_spread": {f: [float(v) for v in self.global_spread[f]]
                              for f in FORMS},
            "temperature_v3": {f: float(self.temperature_v3[f])
                               for f in FORMS},
            "kernel_temperature": {f: float(self.kernel_temperature[f])
                                   for f in FORMS},
            "min_dims": {f: int(self.min_dims[f]) for f in FORMS},
            "curves_raw": {f: (self.curves_raw[f].as_dict()
                               if self.curves_raw.get(f) is not None
                               else None) for f in FORMS},
            "counts": {f: dict(self.counts.get(f, {})) for f in FORMS},
            "split_map": dict(self.split_map),
            "curves_blend_coarse": {
                f: (self.curves_blend_coarse[f].as_dict()
                    if self.curves_blend_coarse.get(f) is not None
                    else None) for f in FORMS},
            "curves_blend_fine": {
                f: (self.curves_blend_fine[f].as_dict()
                    if self.curves_blend_fine.get(f) is not None
                    else None) for f in FORMS},
            "vocab": (dict(self.vocab) if self.vocab is not None
                      else None),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "AtomsFit":
        # [Audit C4] old artifacts must fail loud, never silently
        # score with wrong-meaning features (kernel_temperature
        # previously defaulted to 1.0 on pre-kernel JSONs).
        if data.get("schema") != SCHEMA:
            raise ValueError("unknown atoms-fit schema %r (expected %r); "
                             "refit required" % (data.get("schema"), SCHEMA))
        _kt = data.get("kernel_temperature")
        if not isinstance(_kt, dict) or any(f not in _kt for f in FORMS):
            raise ValueError("atoms-fit artifact missing "
                             "kernel_temperature for some forms; "
                             "refit required")
        curves: Dict[str, Optional[LLRCurve]] = {}
        for f in FORMS:
            cd = (data.get("curves_raw") or {}).get(f)  # type: ignore[attr-defined]
            curves[f] = LLRCurve.from_dict(cd) if cd else None  # type: ignore[arg-type]

        def _blend(key: str) -> Dict[str, Optional[LLRCurve]]:
            out: Dict[str, Optional[LLRCurve]] = {}
            for f in FORMS:
                cd2 = (data.get(key) or {}).get(f)  # type: ignore[attr-defined]
                out[f] = LLRCurve.from_dict(cd2) if cd2 else None  # type: ignore[arg-type]
            return out

        return cls(
            basis_version=str(data["basis_version"]),
            mode=str(data["mode"]),
            global_mean={f: tuple(float(v) for v in
                                  data["global_mean"][f])  # type: ignore[index]
                         for f in FORMS},
            global_spread={f: tuple(float(v) for v in
                                    data["global_spread"][f])  # type: ignore[index]
                           for f in FORMS},
            temperature_v3={f: float(data["temperature_v3"][f])  # type: ignore[index]
                            for f in FORMS},
            kernel_temperature={f: float(_kt[f]) for f in FORMS},
            min_dims={f: int(data["min_dims"][f])  # type: ignore[index]
                      for f in FORMS},
            curves_raw=curves,
            counts={f: {k: int(v) for k, v in
                        (data.get("counts") or {}).get(f, {}).items()}  # type: ignore[attr-defined]
                    for f in FORMS},
            split_map={k: str(v) for k, v in
                       (data.get("split_map") or {}).items()},  # type: ignore[attr-defined]
            curves_blend_coarse=_blend("curves_blend_coarse"),
            curves_blend_fine=_blend("curves_blend_fine"),
            vocab=(dict(data["vocab"])  # type: ignore[arg-type]
                   if data.get("vocab") is not None else None),
        )

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1,
                                         sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "AtomsFit":
        return cls.from_dict(json.loads(Path(path).read_text()))

```

### `learned_atoms/kinds.py:1-247`

```python
"""Percept6 Learned Atoms - dev-gated kinds (Part 5, Stage 3).

Kind decisions are DEV-ONLY: the dev instance groups are split
into a *discover* half and a *validation* half (each >= 3 groups,
>= 6 total - otherwise the kind programme is UNDERPOWERED and no
commit happens).  A kind can COMMIT only with >= 6* instances
split >= 3 discover + >= 3 validation, >= 3 non-carried views and
>= 10 non-carried tracks (carried records never count).  Retirement
picks the lowest use count, then the lowest ``self_disc``.
Merges are optimistic with dev rollback: tentatively merge,
re-score on the validation half through the strict dev gate, and
restore the exact pre-merge state when validation does not
strictly improve.  Kind stores migrate by ``dict_version``
(re-assign-on-migrate; future versions hard-reject).

Zero masks, OpenCV-free, LF endings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import learned_atoms.fit_artifacts as FA

SCHEMA = "atoms-kinds-v1"
DICT_VERSION = 1
MIN_INSTANCES_TOTAL = 6
MIN_PER_HALF = 3
MIN_NONCARRIED_VIEWS = 3
MIN_NONCARRIED_TRACKS = 10
STATUS_CANDIDATE = "candidate"
STATUS_COMMITTED = "committed"
STATUS_RETIRED = "retired"


def dev_split(instance_groups: Iterable[Optional[str]], **kw
              ) -> Optional[Dict[str, Tuple[str, ...]]]:
    """Deterministic discover/validation split of dev groups.

    Returns {"discover": (...), "validation": (...)} with >=
    MIN_PER_HALF groups each (sorted round-robin), or None when
    fewer than MIN_INSTANCES_TOTAL distinct labelled groups exist
    (UNDERpowered - no kind decisions may be taken)."""
    FA._reject_mask_kwargs(kw)
    groups = sorted({g for g in instance_groups if g is not None})
    if len(groups) < MIN_INSTANCES_TOTAL:
        return None
    discover = tuple(g for i, g in enumerate(groups) if i % 2 == 0)
    validation = tuple(g for i, g in enumerate(groups) if i % 2 == 1)
    if len(discover) < MIN_PER_HALF or len(validation) < MIN_PER_HALF:
        return None
    return {"discover": discover, "validation": validation}


@dataclass
class Kind:
    kind_id: str
    member_keys: Tuple[str, ...] = ()
    use_count: int = 0
    self_disc: float = 0.0
    status: str = STATUS_CANDIDATE
    dict_version: int = DICT_VERSION

    def to_dict(self) -> Dict[str, object]:
        return {"kind_id": self.kind_id,
                "member_keys": list(self.member_keys),
                "use_count": int(self.use_count),
                "self_disc": float(self.self_disc),
                "status": self.status,
                "dict_version": int(self.dict_version)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "Kind":
        ver = int(data.get("dict_version", DICT_VERSION))  # type: ignore[arg-type]
        if ver > DICT_VERSION:
            raise ValueError("future kind dict_version %d > %d "
                             "(hard reject)" % (ver, DICT_VERSION))
        return cls(kind_id=str(data["kind_id"]),
                   member_keys=tuple(str(x) for x in  # type: ignore[index]
                                     (data.get("member_keys") or ())),
                   use_count=int(data.get("use_count", 0)),  # type: ignore[arg-type]
                   self_disc=float(data.get("self_disc", 0.0)),  # type: ignore[arg-type]
                   status=str(data.get("status", STATUS_CANDIDATE)),
                   dict_version=DICT_VERSION)


def _record_key_of(r) -> str:
    """Record key for validation records (AtomRecord-shaped)."""
    from learned_atoms.linking import record_key as _rk
    return _rk(r)


def _noncarried_counts(records: Sequence) -> Tuple[int, int]:
    """(distinct non-carried views, distinct non-carried tracks)."""
    views = set()
    tracks = set()
    for r in records:
        if getattr(r, "carried", False):
            continue
        views.add((r.session_id, int(r.frame)))
        tracks.add((r.session_id, int(r.point_id)))
    return len(views), len(tracks)


class KindManager:
    """Dev-only kind registry with commit/retire/merge discipline."""

    def __init__(self, dev_groups: Iterable[Optional[str]],
                 records_by_key: Mapping[str, object]) -> None:
        self.split = dev_split(dev_groups)
        self._records = dict(records_by_key)
        self.kinds: Dict[str, Kind] = {}

    # -- registry ---------------------------------------------------------
    def add_kind(self, kind: Kind) -> None:
        self.kinds[kind.kind_id] = kind

    def _records_of(self, kind: Kind) -> list:
        return [self._records[k] for k in kind.member_keys
                if k in self._records]

    def can_commit(self, kind: Kind) -> Tuple[bool, str]:
        if self.split is None:
            return False, "underpowered: <6 dev instance_groups"
        n_views, n_tracks = _noncarried_counts(self._records_of(kind))
        if n_views < MIN_NONCARRIED_VIEWS:
            return False, "non-carried views %d < %d" % (
                n_views, MIN_NONCARRIED_VIEWS)
        if n_tracks < MIN_NONCARRIED_TRACKS:
            return False, "non-carried tracks %d < %d" % (
                n_tracks, MIN_NONCARRIED_TRACKS)
        return True, ""

    def commit(self, kind_id: str, **kw) -> bool:
        """Dev-gated commit; False (reason via can_commit) when the
        evidence bars are unmet - never a silent commit."""
        FA._reject_mask_kwargs(kw)
        kind = self.kinds[kind_id]
        ok, _reason = self.can_commit(kind)
        if not ok:
            return False
        kind.status = STATUS_COMMITTED
        return True

    def retire_lowest(self, **kw) -> Optional[str]:
        """Retire the lowest-use kind (tie: lowest self_disc)."""
        FA._reject_mask_kwargs(kw)
        live = [k for k in self.kinds.values()
                if k.status != STATUS_RETIRED]
        if not live:
            return None
        victim = min(live, key=lambda k: (int(k.use_count),
                                          float(k.self_disc), k.kind_id))
        victim.status = STATUS_RETIRED
        return victim.kind_id

    def touch(self, kind_id: str, n: int = 1) -> None:
        self.kinds[kind_id].use_count += int(n)

    # -- optimistic merge with dev rollback ----------------------------------
    def propose_merge(self, kind_a: str, kind_b: str,
                      score_fn: Callable[[Sequence], float],
                      validation_records: Sequence, **kw) -> bool:
        """Tentatively merge two kinds; keep the merge only when
        ``score_fn`` (kind-records -> validation quality) strictly
        improves over kind_a alone (strict dev gate), else restore
        the exact pre-merge state.  Returns True when kept."""
        FA._reject_mask_kwargs(kw)
        if self.split is None:
            return False
        ka, kb = self.kinds[kind_a], self.kinds[kind_b]
        snapshot = (tuple(ka.member_keys), tuple(kb.member_keys),
                    ka.status, kb.status, ka.use_count, kb.use_count,
                    ka.self_disc, kb.self_disc)
        # [Audit fix] discovery/validation separation: both scores
        # are computed on the VALIDATION records restricted to the
        # kind(s) under test -- records outside validation_records
        # (discovery pool) never influence the merge decision.
        def _val_for(keys):
            kset = set(keys)
            out = []
            for r in validation_records:
                try:
                    rk = _record_key_of(r)
                except Exception:
                    continue
                if rk in kset:
                    out.append(r)
            return out

        _val_a = _val_for(ka.member_keys)
        _val_merged = _val_for(tuple(dict.fromkeys(
            ka.member_keys + kb.member_keys)))
        if not _val_a and not _val_merged:
            return False
        base_score = float(score_fn(_val_a))
        merged_keys = tuple(dict.fromkeys(ka.member_keys + kb.member_keys))
        ka.member_keys = merged_keys
        merged_score = float(score_fn(_val_merged))
        if merged_score > base_score:
            # absorb b into a (b stays as an empty retired alias)
            ka.use_count = int(snapshot[4]) + int(snapshot[5])
            ka.self_disc = max(float(snapshot[6]), float(snapshot[7]))
            kb.member_keys = ()
            kb.status = STATUS_RETIRED
            return True
        # rollback: exact restoration
        (ka.member_keys, kb.member_keys, ka.status, kb.status,
         ka.use_count, kb.use_count, ka.self_disc, kb.self_disc) = snapshot
        ka.member_keys = tuple(ka.member_keys)
        kb.member_keys = tuple(kb.member_keys)
        return False

    def strict_dev_gate(self, current_score: float,
                        candidate_score: float, **kw) -> bool:
        """Strict improvement only (ties reject)."""
        FA._reject_mask_kwargs(kw)
        return float(candidate_score) > float(current_score)

    # -- serialization / migration ----------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {"schema": SCHEMA, "dict_version": DICT_VERSION,
                "split": ({"discover": list(self.split["discover"]),
                           "validation": list(self.split["validation"])}
                          if self.split else None),
                "kinds": [k.to_dict() for k in
                          sorted(self.kinds.values(), key=lambda k: k.kind_id)]}

    @classmethod
    def from_dict(cls, data: Mapping[str, object],
                  records_by_key: Mapping[str, object]) -> "KindManager":
        if data.get("schema") not in (None, SCHEMA):
            raise ValueError("unknown kinds schema %r" % (data.get("schema"),))
        ver = int(data.get("dict_version", DICT_VERSION))  # type: ignore[arg-type]
        if ver > DICT_VERSION:
            raise ValueError("future kinds dict_version %d (hard reject)"
                             % ver)
        split = data.get("split")
        groups: list = []
        if split:
            groups = list(split.get("discover") or []) \
                + list(split.get("validation") or [])  # type: ignore[attr-defined]
        mgr = cls(groups, records_by_key)
        for kd in (data.get("kinds") or []):  # type: ignore[union-attr]
            kind = Kind.from_dict(kd)  # type: ignore[arg-type]
            mgr.kinds[kind.kind_id] = kind
        return mgr

```

### `learned_atoms/linking.py:1-264`

```python
"""Percept6 Learned Atoms - reversible linking (Part 5, spec v11.0 Stage 3).

A *link* merges two record groups on the strength of pairwise
matches: it is accepted only with at least ``min_matches`` (5)
pairwise matches at or above ``min_score`` spanning the two
groups.  Accepted links are exactly reversible: each link stores
the pre-merge partition it replaced, and :meth:`LinkStore.undo`
restores it bit-for-bit (LIFO across intersecting links - an
out-of-order undo that would corrupt a later merge raises).

Member roles inside a group derive from the accepted pairwise
match graph: degree >= 2 -> ``core``, degree 1 -> ``context``,
otherwise (including every member of no accepted link) ->
``unknown``.  Hidden/OOF records are NEVER context (or core):
edges touching a hidden key are excluded from degree counts and
the hidden record's role is forced to ``unknown``.

Zero masks, basis-agnostic (records are keyed, not scored here),
OpenCV-free, LF endings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import learned_atoms.fit_artifacts as FA

MIN_MATCHES_DEFAULT = 5
ROLE_CORE = "core"
ROLE_CONTEXT = "context"
ROLE_UNKNOWN = "unknown"


def record_key(rec) -> str:
    """Stable record identity key for linking/constellation stages."""
    return "%s:%s:%s" % (rec.session_id, int(rec.point_id), int(rec.frame))


@dataclass(frozen=True)
class PairMatch:
    a_key: str
    b_key: str
    score: float
    tie: float = 0.0


@dataclass(frozen=True)
class LinkRecord:
    link_id: int
    a_keys: Tuple[str, ...]
    b_keys: Tuple[str, ...]
    pairs: Tuple[PairMatch, ...]
    score: float                      # mean pairwise score
    seq: int                          # acceptance order


class LinkStore:
    """Reversible ≥5-match group linking over keyed records."""

    def __init__(self, min_matches: int = MIN_MATCHES_DEFAULT,
                 min_score: float = 0.0) -> None:
        if int(min_matches) < 1:
            raise ValueError("min_matches must be >= 1")
        self.min_matches = int(min_matches)
        self.min_score = float(min_score)
        self._known: set = set()
        self._groups: List[frozenset] = []      # partition of _known
        self._links: Dict[int, LinkRecord] = {}
        self._undo_stack: Dict[int, Tuple[int, Tuple[frozenset, ...]]] = {}
        self._next_id = 1
        self._seq = 0

    # -- membership --------------------------------------------------------
    def add_record_key(self, key: str) -> None:
        if key not in self._known:
            self._known.add(str(key))
            self._groups.append(frozenset([str(key)]))

    def add_record(self, rec) -> str:
        key = record_key(rec)
        self.add_record_key(key)
        return key

    def groups(self) -> List[frozenset]:
        return [frozenset(g) for g in self._groups]

    def group_of(self, key: str) -> Optional[frozenset]:
        for g in self._groups:
            if key in g:
                return g
        return None

    # -- linking ---------------------------------------------------------------
    def propose(self, a_keys: Iterable[str], b_keys: Iterable[str],
                pairs: Sequence[PairMatch], **kw) -> Optional[int]:
        """Accept a ≥5-match link merging the groups containing
        ``a_keys`` and ``b_keys``; return its link_id or None when
        fewer than ``min_matches`` pairs clear ``min_score`` (or
        the sides are empty / already one group)."""
        FA._reject_mask_kwargs(kw)
        a_keys = tuple(dict.fromkeys(str(k) for k in a_keys))
        b_keys = tuple(dict.fromkeys(str(k) for k in b_keys))
        if not a_keys or not b_keys:
            return None
        for k in a_keys + b_keys:
            self.add_record_key(k)
        # [Audit fix] dedupe (a_key, b_key) pairs and require the
        # pair endpoints to lie on their respective proposed sides:
        # repeated copies of one match must not satisfy
        # min_matches, and off-side pairs must not count.
        _aset, _bset = set(a_keys), set(b_keys)
        _seen = set()
        _good = []
        for p in pairs:
            if float(p.score) < self.min_score or p.a_key == p.b_key:
                continue
            if p.a_key not in _aset or p.b_key not in _bset:
                continue
            _k = (p.a_key, p.b_key)
            if _k in _seen:
                continue
            _seen.add(_k)
            _good.append(p)
        good = tuple(_good)
        if len(good) < self.min_matches:
            return None
        ga = self.group_of(a_keys[0])
        gb = self.group_of(b_keys[0])
        if ga is None or gb is None:
            return None
        if ga == gb and set(a_keys) <= ga and set(b_keys) <= gb:
            # already linked: extra pairs just strengthen (recorded,
            # partition unchanged - undo restores the same partition)
            merged = ga
            snapshot = (ga,)
            touched = [ga]
        else:
            member_groups = [g for g in self._groups
                             if g & (set(a_keys) | set(b_keys))]
            merged = frozenset().union(*member_groups) if member_groups \
                else frozenset(a_keys) | frozenset(b_keys)
            snapshot = tuple(member_groups)
            touched = member_groups
        link_id = self._next_id
        self._next_id += 1
        self._seq += 1
        rec = LinkRecord(link_id=link_id, a_keys=a_keys, b_keys=b_keys,
                         pairs=good,
                         score=float(sum(float(p.score) for p in good)
                                     / len(good)),
                         seq=self._seq)
        self._links[link_id] = rec
        # snapshot: (creation seq, pre-merge groups) for exact undo
        self._undo_stack[link_id] = (self._seq, snapshot)
        if touched:
            self._groups = [g for g in self._groups if g not in touched]
            self._groups.append(merged)
        return link_id

    def undo(self, link_id: int, **kw) -> None:
        """Exact undo of an accepted link (LIFO over intersecting
        links): restores the pre-merge partition precisely."""
        FA._reject_mask_kwargs(kw)
        if int(link_id) not in self._undo_stack:
            raise ValueError("unknown link_id %r" % (link_id,))
        seq, snapshot = self._undo_stack[int(link_id)]
        merged_keys = set()
        for g in snapshot:
            merged_keys |= set(g)
        # any later link whose snapshot intersects ours blocks LIFO undo
        for other_id, (other_seq, other_snap) in self._undo_stack.items():
            if other_seq <= seq:
                continue
            other_keys = set()
            for g in other_snap:
                other_keys |= set(g)
            if other_keys & merged_keys:
                raise ValueError(
                    "link %d must be undone before link %d (LIFO)"
                    % (other_id, link_id))
        # remove the merged group(s) covering our keys and restore
        self._groups = [g for g in self._groups
                        if not (set(g) & merged_keys)]
        # keys that only existed in our snapshot but were never in a
        # group (defensive): re-add as singletons
        restored = [frozenset(g) for g in snapshot]
        covered = set()
        for g in restored:
            covered |= set(g)
        for k in sorted(merged_keys - covered):
            restored.append(frozenset([k]))
        self._groups.extend(restored)
        del self._undo_stack[int(link_id)]
        del self._links[int(link_id)]

    # -- roles -----------------------------------------------------------------
    def role_of(self, key: str, hidden_keys: Iterable[str] = (),
                **kw) -> str:
        """core (match degree ≥2) | context (degree 1) | unknown.
        Hidden/OOF keys are always unknown and their edges never
        count toward anyone's degree."""
        FA._reject_mask_kwargs(kw)
        hidden = {str(k) for k in hidden_keys}
        key = str(key)
        if key in hidden:
            return ROLE_UNKNOWN
        deg = 0
        for link in self._links.values():
            for p in link.pairs:
                if p.a_key in hidden or p.b_key in hidden:
                    continue
                if p.a_key == key or p.b_key == key:
                    deg += 1
        if deg >= 2:
            return ROLE_CORE
        if deg == 1:
            return ROLE_CONTEXT
        return ROLE_UNKNOWN

    # -- serialization ------------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "schema": "atoms-links-v1",
            "min_matches": self.min_matches, "min_score": self.min_score,
            "known": sorted(self._known),
            "groups": [sorted(g) for g in self._groups],
            "next_id": self._next_id, "seq": self._seq,
            "links": [{
                "link_id": int(l.link_id),
                "a_keys": list(l.a_keys), "b_keys": list(l.b_keys),
                "pairs": [[p.a_key, p.b_key, float(p.score),
                           float(p.tie)] for p in l.pairs],
                "score": float(l.score), "seq": int(l.seq),
            } for l in sorted(self._links.values(),
                              key=lambda x: x.seq)],
            "undo": {str(k): [int(seq), [sorted(g) for g in snap]]
                     for k, (seq, snap) in self._undo_stack.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "LinkStore":
        store = cls(min_matches=int(data.get("min_matches",  # type: ignore[arg-type]
                                             MIN_MATCHES_DEFAULT)),
                    min_score=float(data.get("min_score", 0.0)))  # type: ignore[arg-type]
        for k in (data.get("known") or []):  # type: ignore[union-attr]
            store.add_record_key(str(k))
        store._groups = [frozenset(str(x) for x in g)
                         for g in (data.get("groups") or [])]  # type: ignore[union-attr]
        store._next_id = int(data.get("next_id", 1))  # type: ignore[arg-type]
        store._seq = int(data.get("seq", 0))  # type: ignore[arg-type]
        for ld in (data.get("links") or []):  # type: ignore[union-attr]
            rec = LinkRecord(
                link_id=int(ld["link_id"]),
                a_keys=tuple(str(x) for x in ld["a_keys"]),  # type: ignore[index]
                b_keys=tuple(str(x) for x in ld["b_keys"]),  # type: ignore[index]
                pairs=tuple(PairMatch(str(p[0]), str(p[1]), float(p[2]),  # type: ignore[index]
                                      float(p[3]) if len(p) > 3 else 0.0)
                            for p in ld["pairs"]),  # type: ignore[attr-defined]
                score=float(ld["score"]), seq=int(ld["seq"]))  # type: ignore[index]
            store._links[rec.link_id] = rec
        for k, (seq, snap) in (data.get("undo") or {}).items():  # type: ignore[union-attr]
            store._undo_stack[int(k)] = (
                int(seq), tuple(frozenset(str(x) for x in g) for g in snap))
        return store

```

### `learned_atoms/metric.py:1-352`

```python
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
            d_blend = float((1.0 - alpha) * d_raw
                            + alpha * (d_atom + logdet))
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

```

### `learned_atoms/model.py:1-522`

```python
"""Percept6 Learned Atoms - gated model + full records (Part 4, Stage 2).

``AtomRecord`` is the stored unit: the FULL v3 basis record (all
six form blocks) plus vocabulary assignments (``fine_ids``,
``top_k_coarse_ids``, ``defining_sig``), tier ``level``, anchor
``xy``, 3D/motion fields (``rel_pos_3d``, ``reproj_err``,
``motion``), ``distinctiveness``, ``cluster_disc`` (None for
static records), ``visibility_history``, per-channel ``rel_c`` and
the ``carried`` flag.  Records NEVER store LLRs/scores - only
measurements and parameters; every score is computed on demand by
``AtomsModel`` from the sealed FIT artifact (globals, sealed
``L_c^raw`` / ``L_c^blend`` curves, deployable vocabulary).

``AtomsModel`` scoring surface:

* coarse-only fast path and fine mode via
  ``metric.MixtureMetric`` (masked mixture E_c; basis mismatch is
  the ONLY hard reject - curve/distance abstentions are None);
* Arm C combo: ``sum_c w_c * rel_pair_c * E_c`` over available
  channels with the single FIT estimator weights from
  :func:`fit_combo_weights_oof` (fold-specific rel_c during FIT
  cross-fitting -> OOF ``rel_pair_c * E_c`` features -> one
  ``similarity_scoring.calibration.fit_combo_weights`` fit);
* fine-mode retrieval shortlist through
  ``similarity_scoring.retrieval.pre_gate`` (top-M coarse cohort)
  before comparison;
* scale-free 3D gate: pure 2D/camera rotation (significant
  rotation, unit log-scales, rigid residual) or high residual
  abstains the 3D-dependent score only; 2D scores unaffected.
  Upstream ``geometry_3d.bundle3d`` / ``verify3d`` products enter
  as record fields (``rel_pos_3d`` / ``reproj_err``).

``dict_version`` migration (:func:`migrate_records`) re-assigns
vocabulary ids from the stored forms, then (when a constellation
builder is injected) rebuilds constellations; the FIT refit and
dev-gate rerun are the ``build_atoms_fit --full`` pipeline steps
documented there.  Zero masks, OpenCV-free, LF endings.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import learned_atoms.fit_artifacts as FA
import learned_atoms.metric as ME
import learned_atoms.parts as PA
import learned_atoms.tracks as TR
import learned_atoms.v3_basis as V3
import learned_atoms.vocab as VO

SCHEMA = "atoms-model-v1"
DICT_VERSION = 1
CHANNELS = PA.CHANNELS
#: 3D neighbour-residual ceiling: 2x the tracks rigidity floor.
RESIDUAL_MAX_PX_DEFAULT = 2.0 * TR.DEFORM_MIN_PX


# ------------------------------------------------------------------- blocks
def block_to_dict(b: V3.V3Block) -> Dict[str, object]:
    return {
        "vec": [float(v) for v in b.vec],
        "valid": bool(b.valid),
        "valid_mask": [bool(x) for x in b.valid_mask],
        "dir_valid": bool(b.dir_valid),
        "coherence": float(b.coherence),
        "polarity_valid": bool(b.polarity_valid),
        "axial_valid": bool(b.axial_valid),
        "contrast": float(b.contrast),
        "chroma_mean": float(b.chroma_mean),
        "basis_version": b.basis_version,
    }


def block_from_dict(d: Mapping[str, object]) -> V3.V3Block:
    return V3.V3Block(
        vec=tuple(float(v) for v in d["vec"]),  # type: ignore[attr-defined]
        valid=bool(d["valid"]),
        valid_mask=tuple(bool(x) for x in d["valid_mask"]),  # type: ignore[attr-defined]
        dir_valid=bool(d["dir_valid"]),
        coherence=float(d["coherence"]),  # type: ignore[arg-type]
        polarity_valid=bool(d.get("polarity_valid", True)),
        axial_valid=bool(d.get("axial_valid", True)),
        contrast=float(d.get("contrast", 0.0)),  # type: ignore[arg-type]
        chroma_mean=float(d.get("chroma_mean", float("inf"))),  # type: ignore[arg-type]
        basis_version=str(d.get("basis_version") or V3.BASIS_VERSION))


# ------------------------------------------------------------------ records
@dataclass(frozen=True)
class AtomRecord:
    session_id: str
    instance_group: Optional[str]
    point_id: int
    frame: int
    xy: Tuple[float, float]
    radius: float
    level: str
    forms: Mapping[str, V3.V3Block]
    fine_ids: Mapping[str, Tuple[int, ...]] = field(default_factory=dict)
    top_k_coarse_ids: Mapping[str, Tuple[int, ...]] = field(default_factory=dict)
    defining_sig: Tuple[float, ...] = ()
    rel_c: Mapping[str, float] = field(default_factory=dict)
    rel_pos_3d: Optional[Tuple[float, float, float]] = None
    reproj_err: Optional[float] = None
    motion: Optional[Tuple[float, ...]] = None
    distinctiveness: float = 0.0
    cluster_disc: Optional[float] = None
    visibility_history: Tuple[int, ...] = ()
    carried: bool = False
    basis_version: str = V3.BASIS_VERSION
    dict_version: int = DICT_VERSION

    @property
    def identity_eligible(self) -> bool:
        return not self.carried

    @classmethod
    def from_part(cls, part: PA.Part, *,
                  rel_c: Optional[Mapping[str, float]] = None,
                  rel_pos_3d: Optional[Tuple[float, float, float]] = None,
                  reproj_err: Optional[float] = None,
                  motion: Optional[Sequence[float]] = None,
                  distinctiveness: Optional[float] = None,
                  cluster_disc: Optional[float] = None,
                  visibility_history: Sequence[int] = (),
                  vocab: Optional[VO.HierarchicalVocab] = None) -> "AtomRecord":
        if rel_c is None:
            rel_c = {ch: PA.rel_c_for_part(part, ch, vocab)
                     for ch in CHANNELS}
        if distinctiveness is None:
            hits = [1.0 if part.top_k_coarse_ids.get(f) else 0.0
                    for f in FA.FORMS]
            distinctiveness = float(sum(hits) / len(hits)) if hits else 0.0
        return cls(
            session_id=part.session_id, instance_group=part.instance_group,
            point_id=part.point_id, frame=part.frame, xy=part.xy,
            radius=part.radius, level=part.level, forms=dict(part.forms),
            fine_ids=dict(part.fine_ids),
            top_k_coarse_ids=dict(part.top_k_coarse_ids),
            defining_sig=tuple(part.defining_sig),
            rel_c={str(k): float(v) for k, v in rel_c.items()},
            rel_pos_3d=(tuple(float(v) for v in rel_pos_3d)
                        if rel_pos_3d is not None else None),
            reproj_err=(float(reproj_err) if reproj_err is not None
                        else None),
            motion=(tuple(float(v) for v in motion)
                    if motion is not None else None),
            distinctiveness=float(distinctiveness),
            cluster_disc=(float(cluster_disc)
                          if cluster_disc is not None else None),
            visibility_history=tuple(int(v) for v in visibility_history),
            carried=bool(part.carried), basis_version=part.basis_version)

    def to_dict(self) -> Dict[str, object]:
        return {
            "dict_version": int(self.dict_version),
            "session_id": self.session_id,
            "instance_group": self.instance_group,
            "point_id": int(self.point_id), "frame": int(self.frame),
            "xy": [float(self.xy[0]), float(self.xy[1])],
            "radius": float(self.radius), "level": self.level,
            "forms": {f: block_to_dict(b) for f, b in self.forms.items()},
            "fine_ids": {k: [int(x) for x in v]
                         for k, v in self.fine_ids.items()},
            "top_k_coarse_ids": {k: [int(x) for x in v]
                                 for k, v in self.top_k_coarse_ids.items()},
            "defining_sig": [float(x) for x in self.defining_sig],
            "rel_c": {k: float(v) for k, v in self.rel_c.items()},
            "rel_pos_3d": (list(self.rel_pos_3d)
                           if self.rel_pos_3d is not None else None),
            "reproj_err": self.reproj_err,
            "motion": (list(self.motion) if self.motion is not None
                       else None),
            "distinctiveness": float(self.distinctiveness),
            "cluster_disc": self.cluster_disc,
            "visibility_history": [int(x) for x in self.visibility_history],
            "carried": bool(self.carried),
            "basis_version": self.basis_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "AtomRecord":
        forms = {str(f): block_from_dict(b)  # type: ignore[arg-type]
                 for f, b in (data.get("forms") or {}).items()}  # type: ignore[attr-defined]
        versions = {b.basis_version for b in forms.values()}
        basis = str(data.get("basis_version") or V3.BASIS_VERSION)
        if versions and versions != {basis}:
            raise ValueError("record basis_version mismatch %r vs %r "
                             "(hard reject)" % (sorted(versions), basis))
        rp = data.get("rel_pos_3d")
        mot = data.get("motion")
        return cls(
            session_id=str(data.get("session_id", "")),
            instance_group=(str(data["instance_group"])  # type: ignore[index]
                            if data.get("instance_group") is not None
                            else None),
            point_id=int(data.get("point_id", -1)),  # type: ignore[arg-type]
            frame=int(data.get("frame", -1)),  # type: ignore[arg-type]
            xy=(float(data["xy"][0]), float(data["xy"][1])),  # type: ignore[index]
            radius=float(data.get("radius", 0.0)),  # type: ignore[arg-type]
            level=str(data.get("level", "")),
            forms=forms,
            fine_ids={str(k): tuple(int(x) for x in v)  # type: ignore[union-attr]
                      for k, v in (data.get("fine_ids") or {}).items()},
            top_k_coarse_ids={str(k): tuple(int(x) for x in v)  # type: ignore[union-attr]
                              for k, v in (data.get("top_k_coarse_ids") or {}).items()},
            defining_sig=tuple(float(x) for x in (data.get("defining_sig") or ())),  # type: ignore[union-attr]
            rel_c={str(k): float(v)  # type: ignore[union-attr]
                   for k, v in (data.get("rel_c") or {}).items()},
            rel_pos_3d=(tuple(float(v) for v in rp) if rp is not None else None),  # type: ignore[union-attr]
            reproj_err=(float(data["reproj_err"])  # type: ignore[arg-type]
                        if data.get("reproj_err") is not None else None),
            motion=(tuple(float(v) for v in mot) if mot is not None else None),  # type: ignore[union-attr]
            distinctiveness=float(data.get("distinctiveness", 0.0)),  # type: ignore[arg-type]
            cluster_disc=(float(data["cluster_disc"])  # type: ignore[arg-type]
                          if data.get("cluster_disc") is not None else None),
            visibility_history=tuple(int(x) for x in  # type: ignore[union-attr]
                                     (data.get("visibility_history") or ())),
            carried=bool(data.get("carried", False)),
            basis_version=basis,
            dict_version=int(data.get("dict_version", DICT_VERSION)))  # type: ignore[arg-type]


def migrate_records(record_dicts: Sequence[Mapping[str, object]],
                    vocab: VO.HierarchicalVocab, *,
                    constellation_builder=None, **kw) -> Dict[str, object]:
    """Dict-version migration pipeline (Stage 2 contract):

    1. re-assign vocabulary ids/signature from the stored FULL v3
       forms (basis mismatch hard-rejects; unknown future
       dict_version hard-rejects);
    2. rebuild constellations when a builder callable is injected
       (Stage 3 ``constellations.build_constellations``);
    3. FIT refit + dev-gate rerun happen in the caller pipeline
       (``scripts/build_atoms_fit.py --full`` regenerates the
       deployable vocabulary/curves and re-logs the C0 gate);
       this function returns the migrated record dicts plus any
       rebuilt constellation payload under ``"constellations"``.
    """
    FA._reject_mask_kwargs(kw)
    out: list = []
    records: list = []
    for d in record_dicts:
        ver = int(d.get("dict_version", DICT_VERSION))  # type: ignore[arg-type]
        if ver > DICT_VERSION:
            raise ValueError("future dict_version %d > %d (hard reject)"
                             % (ver, DICT_VERSION))
        rec = AtomRecord.from_dict(d)
        part = PA.make_part(
            rec.forms, xy=rec.xy, radius=rec.radius, level=rec.level,
            session_id=rec.session_id, instance_group=rec.instance_group,
            point_id=rec.point_id, frame=rec.frame, carried=rec.carried,
            vocab=vocab)
        migrated = replace(
            rec, fine_ids=dict(part.fine_ids),
            top_k_coarse_ids=dict(part.top_k_coarse_ids),
            defining_sig=tuple(part.defining_sig),
            dict_version=DICT_VERSION)
        records.append(migrated)
        out.append(migrated.to_dict())
    result: Dict[str, object] = {"dict_version": DICT_VERSION,
                                 "records": out}
    if constellation_builder is not None:
        result["constellations"] = constellation_builder(records)
    return result


# ------------------------------------------------------------------ combo fit
def fit_combo_weights_oof(features_by_channel: Mapping[str, Sequence[Optional[float]]],
                          labels: Sequence[bool], **kw) -> Dict[str, float]:
    """ONE FIT combo-weights estimator on OOF ``rel_pair_c * E_c``
    features (fold-specific rel_c applied during cross-fitting by
    the caller).  Channels with < MIN_PAIRS_PER_CURVE non-None
    scored pairs are excluded (weight 0.0); abstentions fill 0.0 in
    the feature matrix.  Uses
    ``similarity_scoring.calibration.fit_combo_weights``."""
    FA._reject_mask_kwargs(kw)
    from similarity_scoring.calibration import fit_combo_weights as _fcw
    chans = [c for c in CHANNELS if c in features_by_channel]
    if not chans:
        raise ValueError("no known channels in features_by_channel")
    y = [bool(v) for v in labels]
    n = len(y)
    kept: list = []
    cols: Dict[str, list] = {}
    for ch in chans:
        vals = list(features_by_channel[ch])
        if len(vals) != n:
            raise ValueError("channel %s length %d != labels %d"
                             % (ch, len(vals), n))
        n_scored = sum(1 for v in vals
                       if v is not None and math.isfinite(float(v)))
        cols[ch] = vals
        if n_scored >= FA.MIN_PAIRS_PER_CURVE:
            kept.append(ch)
    out: Dict[str, float] = {ch: 0.0 for ch in CHANNELS}
    if not kept or n == 0 or not any(y) or all(y):
        return out
    matrix = [[(float(cols[ch][i])
                if cols[ch][i] is not None
                and math.isfinite(float(cols[ch][i])) else 0.0)
               for ch in kept] for i in range(n)]
    w = _fcw(matrix, y, channels=tuple(kept))
    for ch in kept:
        out[ch] = float(w[ch])
    return out


# ----------------------------------------------------------------------- 3D
def three_d_abstain(geom: TR.GeomMetrics,
                    residual_max_px: float = RESIDUAL_MAX_PX_DEFAULT
                    ) -> Tuple[bool, str]:
    """(abstain, reason): pure-2D-rotation or high-residual gate
    (scale-free log-scale criteria from ``tracks``)."""
    rmax = float(residual_max_px)
    if not (math.isfinite(rmax) and rmax > 0.0):
        raise ValueError("residual_max_px must be finite > 0")
    if float(geom.deform_px) > rmax:
        return True, "high_residual"
    if (abs(float(geom.rot_rad)) >= TR.ROT_MIN_RAD
            and abs(float(geom.log_s1)) <= TR.SCALE_LOG_MIN
            and abs(float(geom.log_s2)) <= TR.SCALE_LOG_MIN
            and float(geom.deform_px) <= TR.DEFORM_MIN_PX):
        return True, "pure_2d_rotation"
    return False, ""


# -------------------------------------------------------------------- model
@dataclass(frozen=True)
class AtomsModel:
    fit: FA.AtomsFit
    metric: ME.MixtureMetric
    combo_weights: Optional[Mapping[str, float]] = None
    dict_version: int = DICT_VERSION
    residual_max_px: float = RESIDUAL_MAX_PX_DEFAULT

    def __post_init__(self) -> None:
        if self.metric.fit.basis_version != self.fit.basis_version:
            raise ValueError("metric/fit basis_version mismatch "
                             "(hard reject)")
        if self.metric.vocab is not None \
                and self.metric.vocab.basis_version != self.fit.basis_version:
            raise ValueError("vocab/fit basis_version mismatch "
                             "(hard reject)")

    @classmethod
    def from_fit_artifact(cls, fit: FA.AtomsFit, *,
                          combo_weights: Optional[Mapping[str, float]] = None,
                          residual_max_px: float = RESIDUAL_MAX_PX_DEFAULT
                          ) -> "AtomsModel":
        vocab = (VO.HierarchicalVocab.from_dict(fit.vocab)
                 if fit.vocab else None)
        return cls(fit=fit, metric=ME.MixtureMetric(fit, vocab=vocab),
                   combo_weights=combo_weights,
                   residual_max_px=float(residual_max_px))

    @property
    def vocab(self) -> Optional[VO.HierarchicalVocab]:
        return self.metric.vocab

    # -- records ---------------------------------------------------------
    def _check_record_basis(self, rec: AtomRecord) -> None:
        if rec.basis_version != self.fit.basis_version:
            raise ValueError("record basis_version %r != fit %r "
                             "(hard reject)"
                             % (rec.basis_version, self.fit.basis_version))

    def record_from_part(self, part: PA.Part, **kw2) -> AtomRecord:
        kw2.setdefault("vocab", self.vocab)
        if part.basis_version != self.fit.basis_version:
            raise ValueError("part basis_version %r != fit %r (hard reject)"
                             % (part.basis_version, self.fit.basis_version))
        return AtomRecord.from_part(part, **kw2)

    @staticmethod
    def finalize_rel_c(records: Sequence[AtomRecord]) -> list:
        """Deployable rel_c: per-channel mean-1 normalisation over
        non-carried records (carried stay 0.0)."""
        out = list(records)
        for ch in CHANNELS:
            vals = [float(r.rel_c.get(ch, 0.0)) for r in out]
            class _P:
                carried = False
            parts_like = []
            for r in out:
                p = _P()
                p.carried = bool(r.carried)  # type: ignore[attr-defined]
                parts_like.append(p)
            normed = PA.normalize_rel_c(vals, parts_like)  # type: ignore[arg-type]
            out = [replace(r, rel_c={**r.rel_c, ch: float(normed[i])})
                   for i, r in enumerate(out)]
        return out

    # -- scoring -----------------------------------------------------------
    def channel_scores(self, rec_a: AtomRecord, rec_b: AtomRecord,
                       mode: str = ME.MODE_COARSE, **kw
                       ) -> Dict[str, Optional[Tuple[float, float]]]:
        """Per-channel (E_c, tie) or None - computed, never stored."""
        FA._reject_mask_kwargs(kw)
        self._check_record_basis(rec_a)
        self._check_record_basis(rec_b)
        return {ch: self.metric.score2(ch, rec_a.forms, rec_b.forms,
                                       mode=mode) for ch in CHANNELS}

    def score_pair(self, rec_a: AtomRecord, rec_b: AtomRecord,
                   mode: str = ME.MODE_COARSE, **kw
                   ) -> Optional[Tuple[float, float]]:
        """Arm C combo score: sum_c w_c * rel_pair_c * E_c over the
        channels that scored (tie = mean -d_blend/T).  None when no
        combo weights are fitted or every channel abstains."""
        FA._reject_mask_kwargs(kw)
        if self.combo_weights is None:
            return None
        per = self.channel_scores(rec_a, rec_b, mode=mode)
        total = 0.0
        ties: list = []
        any_scored = False
        for ch in CHANNELS:
            s2 = per.get(ch)
            if s2 is None:
                continue
            any_scored = True
            w = float(self.combo_weights.get(ch, 0.0))
            rp = PA.rel_pair_c(float(rec_a.rel_c.get(ch, 0.0)),
                               float(rec_b.rel_c.get(ch, 0.0)))
            total += w * rp * float(s2[0])
            ties.append(float(s2[1]))
        if not any_scored:
            return None
        return (float(total), float(sum(ties) / len(ties)))

    def score_pair_3d(self, rec_a: AtomRecord, rec_b: AtomRecord,
                      geom: TR.GeomMetrics, mode: str = ME.MODE_COARSE,
                      **kw) -> Optional[Tuple[float, float]]:
        """3D-gated combo score: None on pure-2D-rotation, high
        neighbour residual, or excessive stored reprojection error."""
        FA._reject_mask_kwargs(kw)
        abstain, _reason = three_d_abstain(geom, self.residual_max_px)
        if abstain:
            return None
        for rec in (rec_a, rec_b):
            if rec.reproj_err is not None \
                    and float(rec.reproj_err) > float(self.residual_max_px):
                return None
        return self.score_pair(rec_a, rec_b, mode=mode)

    # -- retrieval ----------------------------------------------------------
    @staticmethod
    def _summary(rec: AtomRecord) -> Tuple[float, ...]:
        sig = list(rec.defining_sig) + [0.0] * max(
            0, 6 - len(rec.defining_sig))
        return tuple(sig[:6]) + tuple(float(rec.rel_c.get(ch, 0.0))
                                       for ch in CHANNELS)

    def shortlist(self, query: AtomRecord, candidates: Sequence[AtomRecord],
                  top_m: int, **kw) -> Tuple[int, ...]:
        """Fine-mode shortlist via ``retrieval.pre_gate`` over the
        (defining_sig, rel_c) cohort summaries (best first)."""
        FA._reject_mask_kwargs(kw)
        from similarity_scoring.retrieval import pre_gate
        if not candidates:
            return ()
        import numpy as _np
        C = _np.array([self._summary(c) for c in candidates],
                      dtype=_np.float64)
        top, _scores = pre_gate(_np.array(self._summary(query),
                                          dtype=_np.float64), C,
                                top_m=int(top_m))
        return tuple(int(i) for i in top)

    def score_candidates(self, query: AtomRecord,
                         candidates: Sequence[AtomRecord],
                         mode: str = ME.MODE_COARSE,
                         top_m: Optional[int] = None, **kw) -> list:
        """Combo scores aligned with ``candidates``; in fine mode
        with ``top_m`` only the pre_gate shortlist is compared
        (others None - gated out, never scored)."""
        FA._reject_mask_kwargs(kw)
        allowed = None
        if mode == ME.MODE_FINE and top_m is not None:
            allowed = set(self.shortlist(query, candidates, int(top_m)))
        out: list = []
        for i, cand in enumerate(candidates):
            if allowed is not None and i not in allowed:
                out.append(None)
            else:
                out.append(self.score_pair(query, cand, mode=mode))
        return out

    # -- serialization (parameters only - never scores) ---------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "schema": SCHEMA,
            "dict_version": int(self.dict_version),
            "fit": self.fit.to_dict(),
            "combo_weights": (dict(self.combo_weights)
                              if self.combo_weights else None),
            "residual_max_px": float(self.residual_max_px),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "AtomsModel":
        if data.get("schema") != SCHEMA:
            raise ValueError("unknown atoms-model schema %r (expected %r)"
                             % (data.get("schema"), SCHEMA))
        fit = FA.AtomsFit.from_dict(data["fit"])  # type: ignore[arg-type]
        cw = data.get("combo_weights")
        return cls.from_fit_artifact(
            fit, combo_weights=(dict(cw) if cw else None),  # type: ignore[arg-type]
            residual_max_px=float(data.get("residual_max_px",  # type: ignore[arg-type]
                                           RESIDUAL_MAX_PX_DEFAULT)))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1,
                                         sort_keys=True) + "\n")

    @classmethod
    def load(cls, path) -> "AtomsModel":
        return cls.from_dict(json.loads(Path(path).read_text()))

```
