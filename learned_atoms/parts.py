"""Percept6 Learned Atoms - detection parts (Part 4, spec v11.0 Stage 2).

A ``Part`` is one detection at one radii tier: session/group/point
identity, anchor, tier radius, the FULL v3 form record, and the
vocabulary assignments made at construction (fine atom ids, top-k
coarse atom ids, ``defining_sig``).  Parts are the unit Arm C
scores; ``model.AtomRecord`` wraps a Part with the stored 3D/motion
fields.

Semantics (package invariants):

* Carried parts (``carried=True`` - tracked/propagated, not freshly
  detected) are APPEARANCE-ONLY: ``identity_eligible`` is False and
  their ``rel_c`` is 0.0, so they never contribute identity support
  or promotion evidence downstream.
* ``rel_c`` is a per-channel part reliability: the identity weight
  of the part's top coarse atom for the channel's selected form
  times the block's valid-dim fraction (0.0 when carried or no
  coarse atom survives).  During FIT cross-fitting a FOLD-SPECIFIC
  rel_c (train-fold vocabulary weights) produces the OOF features
  ``rel_pair_c * E_c`` for the single FIT combo-weights estimator
  (``model.fit_combo_weights_oof``); the deployable rel_c is refit
  on full labelled FIT, mean-1 normalised over non-carried parts
  (:func:`normalize_rel_c`) with spatial NMS available for
  candidate pruning (:func:`spatial_nms`).
* Basis consistency hard-rejects at construction (mixed
  basis_version inside one part, or != live BASIS_VERSION).

Zero masks (``*mask*`` kwargs raise), OpenCV-free, LF endings.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import learned_atoms.fit_artifacts as FA
import learned_atoms.v3_basis as V3
import learned_atoms.vocab as VO

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT")
TOPK_COARSE_DEFAULT = 3


@dataclass(frozen=True)
class Part:
    session_id: str
    instance_group: Optional[str]
    point_id: int
    frame: int
    xy: Tuple[float, float]
    radius: float
    level: str                       # tier label ("coarse"/"medium"/"fine")
    forms: Mapping[str, V3.V3Block]  # FULL v3 record (all six forms)
    fine_ids: Mapping[str, Tuple[int, ...]] = ()
    top_k_coarse_ids: Mapping[str, Tuple[int, ...]] = ()
    defining_sig: Tuple[float, ...] = ()
    carried: bool = False
    basis_version: str = V3.BASIS_VERSION

    @property
    def identity_eligible(self) -> bool:
        """Carried parts are appearance-only (never identity support)."""
        return not self.carried


def _top_ids(vocab: Optional[VO.HierarchicalVocab], form: str, level: str,
             block: V3.V3Block, k: int) -> Tuple[int, ...]:
    if vocab is None or not block.valid:
        return ()
    asg = vocab.assign(block, form, level)
    return tuple(aid for aid, _w in asg.u[:int(k)])


def make_part(forms: Mapping[str, V3.V3Block], *, xy, radius: float,
              level: str, session_id: str = "",
              instance_group: Optional[str] = None, point_id: int = -1,
              frame: int = -1, carried: bool = False,
              vocab: Optional[VO.HierarchicalVocab] = None,
              top_k: int = TOPK_COARSE_DEFAULT, **kw) -> Part:
    """Validated Part constructor; computes vocabulary assignments.

    ``defining_sig`` is the per-form top-coarse-id tuple in
    ``FA.FORMS`` order (-1 where no coarse atom survives) - the
    lexicographic signature constellation tie-breaks consume.
    Basis mismatch (mixed inside the part, or vs the vocabulary)
    is a hard reject."""
    FA._reject_mask_kwargs(kw)
    if not forms:
        raise ValueError("part requires at least one form block")
    versions = {b.basis_version for b in forms.values()}
    if len(versions) != 1:
        raise ValueError("mixed basis_version inside one part: %r "
                         "(hard reject)" % (sorted(versions),))
    basis = next(iter(versions))
    if basis != V3.BASIS_VERSION:
        raise ValueError("part basis_version %r != %r (hard reject)"
                         % (basis, V3.BASIS_VERSION))
    if vocab is not None and vocab.basis_version != basis:
        raise ValueError("vocab basis_version %r != part %r (hard reject)"
                         % (vocab.basis_version, basis))
    fine_ids: Dict[str, Tuple[int, ...]] = {}
    top_k_ids: Dict[str, Tuple[int, ...]] = {}
    sig: list = []
    for form in FA.FORMS:
        block = forms.get(form)
        if block is None:
            sig.append(-1.0)
            continue
        fids = _top_ids(vocab, form, VO.LEVEL_FINE, block, TOPK_COARSE_DEFAULT)
        cids = _top_ids(vocab, form, VO.LEVEL_COARSE, block, int(top_k))
        fine_ids[form] = fids
        top_k_ids[form] = cids
        sig.append(float(cids[0]) if cids else -1.0)
    return Part(session_id=str(session_id), instance_group=instance_group,
                point_id=int(point_id), frame=int(frame),
                xy=(float(xy[0]), float(xy[1])), radius=float(radius),
                level=str(level), forms=dict(forms), fine_ids=fine_ids,
                top_k_coarse_ids=top_k_ids, defining_sig=tuple(sig),
                carried=bool(carried), basis_version=basis)


def _selected_form(channel: str, part: Part, other: Optional[Part] = None
                   ) -> str:
    """Form the two-sided selector picks for this channel/profile."""
    if other is not None:
        return FA.select_form(channel, part.forms, other.forms)
    if channel == "BOUNDARY":
        return "BOUNDARY-full" if part.forms["BOUNDARY-full"].dir_valid \
            else "BOUNDARY-collapsed"
    if channel == "LAYOUT":
        return "LAYOUT-pol" if part.forms["LAYOUT-pol"].polarity_valid \
            else "LAYOUT-ax"
    return channel


def rel_c_for_part(part: Part, channel: str,
                   vocab: Optional[VO.HierarchicalVocab],
                   other: Optional[Part] = None, **kw) -> float:
    """Per-channel part reliability in [0, ~]: top-coarse identity
    weight x valid-dim fraction of the selected form block.
    Carried parts and gated-out parts score 0.0; with the
    deployable (full-FIT refit) vocabulary the batch is then
    mean-1 normalised by :func:`normalize_rel_c`."""
    FA._reject_mask_kwargs(kw)
    if part.carried:
        return 0.0
    form = _selected_form(channel, part, other)
    block = part.forms.get(form)
    if block is None or not block.valid:
        return 0.0
    valid_frac = block.valid_dims / max(1, len(block.vec))
    if vocab is None:
        return float(valid_frac)
    cids = part.top_k_coarse_ids.get(form, ())
    if not cids:
        return 0.0
    atom = vocab.get(form, VO.LEVEL_COARSE, int(cids[0]))
    if atom is None:
        return 0.0
    return float(atom.identity_weight) * float(valid_frac)


def rel_pair_c(rel_a: float, rel_b: float) -> float:
    """Pair reliability: weakest link (min). OOF features are
    ``rel_pair_c * E_c`` per channel."""
    return float(min(float(rel_a), float(rel_b)))


def compute_rel_c(parts: Sequence[Part], channel: str,
                  vocab: Optional[VO.HierarchicalVocab], **kw
                  ) -> list:
    """Per-part rel_c values for ONE channel, aligned with
    ``parts`` (fold-specific when ``vocab`` is a train-fold vocab
    during FIT cross-fitting)."""
    FA._reject_mask_kwargs(kw)
    return [rel_c_for_part(p, channel, vocab) for p in parts]


def normalize_rel_c(values: Sequence[float], parts: Sequence[Part],
                    **kw) -> list:
    """Mean-1 normalisation over non-carried parts (deployable rel_c
    convention).  Zero-mean input stays zero (honest no-signal);
    carried entries remain 0.0."""
    FA._reject_mask_kwargs(kw)
    if len(values) != len(parts):
        raise ValueError("values/parts length mismatch")
    live = [float(v) for v, p in zip(values, parts) if not p.carried]
    if not live:
        return [0.0] * len(values)
    mean_v = sum(live) / len(live)
    if mean_v <= 0.0:
        return [0.0] * len(values)
    return [0.0 if p.carried else float(v) / mean_v
            for v, p in zip(values, parts)]


def spatial_nms(parts: Sequence[Part], values: Sequence[float],
                min_dist_frac: float = 0.5, **kw) -> list:
    """Greedy spatial NMS indices: keep highest-value parts first,
    suppress any part within ``min_dist_frac * radius`` of a kept
    part (same session/frame).  Returns kept indices (value desc)."""
    FA._reject_mask_kwargs(kw)
    if len(values) != len(parts):
        raise ValueError("values/parts length mismatch")
    order = sorted(range(len(parts)), key=lambda i: (-float(values[i]), i))
    kept: list = []
    for i in order:
        p = parts[i]
        suppressed = False
        for j in kept:
            q = parts[j]
            if q.session_id != p.session_id or q.frame != p.frame:
                continue
            d = ((p.xy[0] - q.xy[0]) ** 2 + (p.xy[1] - q.xy[1]) ** 2) ** 0.5
            if d < float(min_dist_frac) * max(p.radius, q.radius):
                suppressed = True
                break
        if not suppressed:
            kept.append(i)
    return kept
