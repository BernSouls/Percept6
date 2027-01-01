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
    # [Stage6 deep bug] dedupe pooled records by identity key
    # (first wins, matching callers' by_key.setdefault): eval/fit
    # pooling appends one record per PAIR endpoint, so the same
    # instance appears repeatedly.  Without dedupe the anchor's
    # own duplicates entered its neighbour set (`r is not anchor`
    # is identity, not key equality) and several constellations
    # shared one anchor_key -- violating the at-most-one-per-anchor
    # contract above.
    _seen_keys = set()
    _deduped = []
    for _rec in records:
        _k = LI.record_key(_rec)
        if _k in _seen_keys:
            continue
        _seen_keys.add(_k)
        _deduped.append(_rec)
    records = _deduped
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
                      vertex_scores: Sequence[Optional[float]]
                      ) -> Optional[float]:
    """Matched-constellation LLR: mean vertex evidence minus a
    geometric side-ratio penalty (scale-free).

    [Stage6 deep bug] a missing vertex score (None) ABSTAINS the
    whole constellation LLR (returns None): the Part II interim
    charged a hardcoded -1.0 per missing vertex, an uncalibrated
    constant that invented evidence and let partially-scored
    constellations compete with fully-scored ones.  Callers treat
    None as "not covered" (Arm D falls back; fit rows exclude)."""
    if not vertex_scores:
        return None
    if any(v is None for v in vertex_scores):
        return None
    pen = 0.0
    for x, y in zip(ca.side_lens, cb.side_lens):
        if x > 0 and y > 0:
            pen += abs(math.log(x / y))
    present = [float(v) for v in vertex_scores]
    return float(sum(present) / len(present) - pen)


def fit_arm_d_combiner(c_without_layout: Sequence[Optional[float]],
                       constellation_llr_values: Sequence[Optional[float]],
                       labels: Sequence[bool], **kw) -> Dict[str, float]:
    """FIT the non-stacking Arm D combiner on (C_llr, constellation_llr):
    one ``fit_combo_weights`` fit over the two features; channels
    under MIN_PAIRS_PER_CURVE non-None are zeroed by the estimator
    guard in model.fit_combo_weights_oof-style counting here."""
    FA._reject_mask_kwargs(kw)
    # [Stage6 deep bug] fit on COVERED rows only (constellation
    # present): substituting 0.0 for missing CONST let uncovered
    # pairs (often the majority) drag the CONST weight toward
    # their label distribution, and the fitted scale then applied
    # only to covered pairs at apply time (None-mixing).
    # Uncovered pairs never consume a CONST term, so they carry no
    # information about w_CONST and must not enter its fit.  A
    # missing C feature on a covered row substitutes 0.0 (callers
    # pass float c_wo; kept for the starved-channel guard).
    idx = [i for i, v in enumerate(constellation_llr_values)
           if v is not None]
    feats = {
        "C": [None if c_without_layout[i] is None
              else float(c_without_layout[i]) for i in idx],
        "CONST": [float(constellation_llr_values[i]) for i in idx],
    }
    from similarity_scoring.calibration import fit_combo_weights as _fcw
    kept = [k for k in ("C", "CONST")
            if sum(1 for v in feats[k] if v is not None)
            >= FA.MIN_PAIRS_PER_CURVE]
    out = {"C": 0.0, "CONST": 0.0}
    lab = [bool(labels[i]) for i in idx]
    if not kept or not idx or not any(lab) or all(lab):
        return out
    matrix = [[(float(feats[k][j]) if feats[k][j] is not None else 0.0)
               for k in kept] for j in range(len(idx))]
    w = _fcw(matrix, lab, channels=tuple(kept))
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
    # [Stage6 deep bug] scale-consistent fallback: covered pairs
    # score on the FITTED scale (w_C applied); the uncovered
    # fallback previously returned the raw combo-scale sum, mixing
    # two scales inside one arm's ranking.  Apply w_C here too so
    # covered (w_C*C_wo + w_CONST*const) and uncovered
    # (w_C*(C_wo + layout_term)) are commensurate.
    total = float(c_llr_without_layout)
    lay = c_channel_llrs.get(layout_channel)
    if lay is not None:
        total += float(lay)
    return float(weights.get("C", 0.0)) * total
