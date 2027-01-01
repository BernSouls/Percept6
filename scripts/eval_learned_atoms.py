#!/usr/bin/env python3
"""[Part 6] Learned Atoms one-shot evaluation (scripts-only).

Arms (all on mined pair records, uniform/combo as noted):
  * A        - placemap v2 baseline, DELETED with the v2 descriptor
               in Part 3; reported SKIPPED (never fabricated).
  * B own    - raw distance through ``L_c^raw`` (production 2.5a),
               uniform channel mean.
  * B shared - raw distance through the shared (blend-coarse)
               curve: isolates distance vs curve effects.
  * C        - Parts/Arm C: ``sum_c w_c * rel_pair_c * E_c`` with
               the single FIT estimator weights from 2-fold
               instance_group OOF features; coarse-only is the
               PRIMARY arm, fine is logged alongside.
  * D        - Arm D non-stacking combiner: constellation LLR
               REPLACES the covered LAYOUT term (FIT-fitted
               two-feature combiner), else falls back to C.
  * BAG      - bag-of-atoms overlap baseline: sum_k min(u_a,u_b)
               over coarse assignments of the selected form,
               uniform mean (ranking-only scores).

Metrics: TPR@1%FPR (tie-broken) + coverage + all-pair TPR per arm
per split; 95% session-bootstrap CIs for C-B own, C-B shared,
C-BAG, D-C deltas and Kind ARI.  Frozen criteria are reported
honestly as PASS / FAIL / UNDERPOWERED / SKIPPED / EXPLORATORY:
a split is only *powered* with >= 8 dev instance_groups AND
>= 1000 dev negatives; anything less is UNDERPOWERED/EXPLORATORY
(never PASS on a 1-clip split).

Held-out mode: ``--sessions-root ROOT --manifest m.json`` where
the manifest is ``{"sessions": [{"session_id", "instance_group",
"kind"?, "video", "pairs", "split"}]}`` (paths relative to ROOT;
``split`` in dev/test).  Enforced: >= 20 sessions, >= 18 distinct
instances, >= 3 kinds, >= 1000 negatives, unlabelled sessions
rejected.  Omitting the flags reports held-out SKIPPED cleanly.
``--iou-mask-dir`` (default ``docs/verification/iou_masks/``,
eval-only) supplies optional fg masks used strictly for the
``pct_bg_context`` diagnostic.

Usage (in-checkout):
    python scripts/eval_learned_atoms.py --mining atoms_mining \
        --video cat1=cat1.mov --video cat3=cat3.mov \
        --video cat5=cat5.mov --video white=/tmp/white.mp4 \
        --fit atoms_mining/atoms_fit_full.json \
        --out atoms_mining/eval_report.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # scripts-only
cv2.setNumThreads(1)

import build_atoms_fit as BAF
import learned_atoms.constellations as CO
import learned_atoms.fit_artifacts as FA
import learned_atoms.kinds as KI
import learned_atoms.linking as LI
import learned_atoms.metric as ME
import learned_atoms.model as MO
import learned_atoms.parts as PA
import learned_atoms.vocab as VO

CHANNELS = PA.CHANNELS
ARMS = ("A", "B_own", "B_shared", "C_coarse", "C_fine", "D", "BAG")
HELDOUT_MIN_SESSIONS = 20
HELDOUT_MIN_INSTANCES = 18
HELDOUT_MIN_KINDS = 3
HELDOUT_MIN_NEGATIVES = 1000
POWERED_MIN_GROUPS = 8
POWERED_MIN_NEGATIVES = 1000
DEFAULT_IOU_MASK_DIR = "docs/verification/iou_masks"
OOF_RECORDS_PER_FOLD = 8000
ARM_D_FIT_RECORDS = 3000


# --------------------------------------------------------------------- utils
def _tpr_entry(pos, neg, postie, negtie, tot_p):
    if not pos or not neg or tot_p == 0:
        return {"tpr": None, "coverage": None, "all_tpr": None,
                "n_pos_scored": len(pos), "n_neg_scored": len(neg),
                "n_pos_total": int(tot_p)}
    cov = len(pos) / tot_p
    tpr = FA.tpr_at_fpr(pos, neg, pos_tie=postie, neg_tie=negtie)
    return {"tpr": float(tpr), "coverage": float(cov),
            "all_tpr": float(tpr * cov),
            "n_pos_scored": len(pos), "n_neg_scored": len(neg),
            "n_pos_total": int(tot_p)}


def _all_tpr(lists, tot_p):
    pos, neg, pt, nt = lists
    e = _tpr_entry(pos, neg, pt, nt, tot_p)
    return e["all_tpr"]


def _boot_universe(by_session, arm_hi, arm_lo):
    """Bootstrap session universe for a delta CI: the UNION of
    sessions present in either arm.  [Stage6 deep bug] the caller
    previously keyed the universe on arm_hi alone, silently
    dropping sessions that only arm_lo scored (their neg/pos
    cells never resampled, biasing the CI toward hi-arm sessions).
    Sessions missing from an arm contribute empty cells in
    _delta's gather, which is the correct resampling semantics."""
    return {s: 1 for s in sorted(
        set(by_session.get(arm_hi, {}))
        | set(by_session.get(arm_lo, {})))}


def bootstrap_delta_ci(per_session, delta_fn, B=200, seed=20261223):
    """Session bootstrap: per_session maps session -> payload;
    delta_fn(sampled_sessions: list) -> float.  Returns (lo, hi,
    point).  With <2 sessions the CI is degenerate at the point
    estimate (flagged by caller labels)."""
    sessions = sorted(per_session)
    if not sessions:
        return (None, None, None)
    point = delta_fn(list(sessions))
    if len(sessions) < 2:
        return (point, point, point)
    rng = np.random.default_rng(int(seed))
    vals = []
    for _ in range(int(B)):
        sample = [sessions[int(i)] for i in
                  rng.integers(0, len(sessions), size=len(sessions))]
        try:
            v = delta_fn(sample)
        except Exception:
            continue
        if v is not None and math.isfinite(float(v)):
            vals.append(float(v))
    if not vals:
        return (point, point, point)
    return (float(np.percentile(vals, 2.5)),
            float(np.percentile(vals, 97.5)), point)


def adjusted_rand_index(labels_true: Sequence, labels_pred: Sequence) -> Optional[float]:
    n = len(labels_true)
    if n == 0 or len(labels_pred) != n:
        return None
    from collections import Counter, defaultdict
    contingency: Dict[Tuple, int] = defaultdict(int)
    true_counts: Dict[object, int] = Counter(labels_true)
    pred_counts: Dict[object, int] = Counter(labels_pred)
    for t, p in zip(labels_true, labels_pred):
        contingency[(t, p)] += 1

    def c2(x):
        return x * (x - 1) / 2.0

    sum_c = sum(c2(v) for v in contingency.values())
    sum_t = sum(c2(v) for v in true_counts.values())
    sum_p = sum(c2(v) for v in pred_counts.values())
    total = c2(n)
    if total == 0:
        return None
    expected = sum_t * sum_p / total
    max_index = 0.5 * (sum_t + sum_p)
    if max_index == expected:
        return 1.0 if sum_c == max_index else 0.0
    return float((sum_c - expected) / (max_index - expected))


def heldout_precheck(sessions_meta: Sequence[Mapping[str, object]],
                     n_negatives: int) -> Tuple[bool, List[str]]:
    """Held-out enforcement: counts, distinct instances/kinds,
    unlabelled rejection.  Returns (ok, reasons)."""
    reasons: List[str] = []
    if len(sessions_meta) < HELDOUT_MIN_SESSIONS:
        reasons.append("sessions %d < %d" % (len(sessions_meta),
                                             HELDOUT_MIN_SESSIONS))
    instances = set()
    kinds = set()
    unlabelled = []
    for s in sessions_meta:
        g = s.get("instance_group")
        if g is None:
            unlabelled.append(str(s.get("session_id", "?")))
        else:
            instances.add(str(g))
        k = s.get("kind") or g
        if k is not None:
            kinds.add(str(k))
    if unlabelled:
        reasons.append("unlabelled sessions rejected: %s"
                       % ", ".join(sorted(unlabelled)[:5]))
    if len(instances) < HELDOUT_MIN_INSTANCES:
        reasons.append("distinct instances %d < %d"
                       % (len(instances), HELDOUT_MIN_INSTANCES))
    if len(kinds) < HELDOUT_MIN_KINDS:
        reasons.append("distinct kinds %d < %d" % (len(kinds),
                                                   HELDOUT_MIN_KINDS))
    if int(n_negatives) < HELDOUT_MIN_NEGATIVES:
        reasons.append("negatives %d < %d" % (int(n_negatives),
                                              HELDOUT_MIN_NEGATIVES))
    return (len(reasons) == 0, reasons)


def bg_context_fraction(endpoints: Sequence[Tuple[str, int, float, float, float]],
                        mask_dir: Optional[str]) -> Optional[float]:
    """Mean background fraction over endpoint disks' CENTRE pixels
    (eval-only % bg context; strict: no masks -> None).
    endpoints: [(session, frame, x, y, radius)]."""
    if not mask_dir:
        return None
    root = Path(mask_dir)
    if not root.is_dir():
        return None
    vals = []
    cache: Dict[Tuple[str, int], Optional[np.ndarray]] = {}
    for (session, frame, x, y, _r) in endpoints:
        key = (str(session), int(frame))
        if key not in cache:
            p = root / ("%s_f%d.npy" % (session, int(frame)))
            cache[key] = np.load(str(p)) if p.exists() else None
        m = cache[key]
        if m is None or m.ndim < 2:
            continue
        xi = min(max(int(round(x)), 0), m.shape[1] - 1)
        yi = min(max(int(round(y)), 0), m.shape[0] - 1)
        vals.append(0.0 if float(m[yi, xi]) > 0 else 1.0)
    return float(np.mean(vals)) if vals else None


# --------------------------------------------------------------- OOF weights
def _gather_entries(sessions, stems, mining_dir):
    entries = {f: [] for f in FA.FORMS}
    for stem in stems:
        recs, data = sessions[stem]
        carr = BAF._carried_map(mining_dir, stem) \
            if os.path.isdir(mining_dir) else {}
        # [Stage6 deep bug] endpoint dedupe scope: `seen` is
        # per-stem (point_ids are not comparable across stems --
        # correct), but the gid/ident LABELS were first-record-wins:
        # a point whose first-seen pair-record was non-identity
        # stayed non-identity even when a later record of the same
        # point was identity-usable, silently dropping its group
        # from OOF fold grouping (order-dependent data loss).
        # Accumulate per kkey: gid = first non-None, ident =
        # any(use_for_identity) over records sharing the key.
        _acc = {}
        for r in recs:
            gid = r.get("instance_group")
            use_id = bool(r.get("use_for_identity"))
            for (fr, x, y) in ((r["frame_a"], r["x_a"], r["y_a"]),
                               (r["frame_b"], r["x_b"], r["y_b"])):
                kkey = (int(fr), int(r["point_id"]), float(r["radius"]))
                slot = _acc.get(kkey)
                if slot is None:
                    slot = _acc[kkey] = [gid, use_id,
                                         data.forms(fr, x, y,
                                                    float(r["radius"]))]
                else:
                    if slot[0] is None and gid is not None:
                        slot[0] = gid
                    slot[1] = slot[1] or use_id
        for kkey, (gid, use_id, forms) in _acc.items():
            ident = bool(use_id and gid is not None)
            for f in FA.FORMS:
                entries[f].append((forms[f], gid, ident,
                                   bool(carr.get(kkey, False))))
    return entries


def fit_oof_combo_weights(sessions, negs, fit_stems, fit, mining_dir,
                          cap_per_fold=OOF_RECORDS_PER_FOLD):
    """2-fold (by instance_group) OOF rel*E features -> one FIT
    combo estimator.  Returns (weights, counts).

    [Audit fixes] fold vocabularies carry inner-OOF self_disc
    (build_atoms_fit._apply_inner_oof_self_disc) so OOF features
    are calibrated at alpha > 0 like inference; rel_c is
    mean-1 normalised per fold pool exactly as deployable
    finalize_rel_c does (was: raw un-normalized rel_pair_c);
    negative partners use their own radius/carried key."""
    mean = {f: tuple(fit.global_mean[f]) for f in FA.FORMS}
    spread = {f: tuple(fit.global_spread[f]) for f in FA.FORMS}
    entries = _gather_entries(sessions, fit_stems, mining_dir)
    groups = sorted({e[1] for f in FA.FORMS for e in entries[f]
                     if e[2] and e[1] is not None})
    feat = {c: [] for c in CHANNELS}
    labels: List[bool] = []
    if len(groups) < 2:
        return ({c: 0.25 for c in CHANNELS},
                {"note": "uniform fallback: <2 FIT groups",
                 "groups": groups})
    identity_rows = [(stem, i) for stem in fit_stems
                     for i, r in enumerate(sessions[stem][0])
                     if r.get("use_for_identity")]
    fold_of = VO.crossfit_fold_of_group(groups, K=len(groups))
    for fold in sorted(set(fold_of.values())):
        train = {g for g, ff in fold_of.items() if int(ff) != fold}
        fold_entries = {f: [e for e in entries[f]
                            if e[1] is None or e[1] in train]
                        for f in FA.FORMS}
        fold_vocab = BAF._fit_vocab_from_entries(fold_entries, mean, spread)
        fold_vocab = BAF._apply_inner_oof_self_disc(
            fold_vocab, fold_entries, train, sessions, negs,
            identity_rows, fit, mean, spread)
        metric = ME.MixtureMetric(fit, vocab=fold_vocab)
        rows = []
        for stem in fit_stems:
            recs, data = sessions[stem]
            carr = BAF._carried_map(mining_dir, stem) \
                if os.path.isdir(mining_dir) else {}
            for i, r in enumerate(recs):
                if not r.get("use_for_identity"):
                    continue
                if VO.pair_oof_fold(r.get("instance_group"),
                                    r.get("instance_group"),
                                    fold_of) != fold:
                    continue
                rows.append((stem, i, carr))
        if len(rows) > int(cap_per_fold):
            pick = np.unique(np.linspace(0, len(rows) - 1,
                                         int(cap_per_fold)).round().astype(int))
            rows = [rows[int(t)] for t in pick]
        # build parts first so rel_c can be finalised over the pool
        jobs = []          # (r, fa, oforms, chans, label, idx_a, idx_o)
        pool = []
        for (stem, i, carr) in rows:
            recs, data = sessions[stem]
            r = recs[i]
            fa, fb = BAF._endpoints_of(data, r, None, recs)

            def _mk(forms, fr, x, y, pid, rad, _stem=stem, _carr=carr):
                kk = (int(fr), int(pid), float(rad))
                return PA.make_part(
                    forms, xy=(x, y), radius=float(rad),
                    level="coarse", session_id=_stem, frame=int(fr),
                    point_id=int(pid),
                    carried=bool(_carr.get(kk, False)),
                    vocab=fold_vocab)

            pa = _mk(fa, r["frame_a"], r["x_a"], r["y_a"], r["point_id"],
                     float(r["radius"]))
            pb = _mk(fb, r["frame_b"], r["x_b"], r["y_b"], r["point_id"],
                     float(r["radius"]))
            j = negs[stem].get(i)
            others = [(True, pb, fb)]
            if j is not None:
                srec = recs[j]
                _fa2, fb2 = BAF._endpoints_of(data, r, j, recs)
                nb = _mk(fb2, srec["frame_b"], srec["x_b"], srec["y_b"],
                         srec["point_id"], float(srec["radius"]))
                others.append((False, nb, fb2))
            ia = len(pool); pool.append(pa)
            for label, other, oforms in others:
                io = len(pool); pool.append(other)
                jobs.append((r, fa, oforms, label, ia, io))
        rel_norm = {}
        for ch in CHANNELS:
            raw = PA.compute_rel_c(pool, ch, fold_vocab) if pool else []
            rel_norm[ch] = PA.normalize_rel_c(raw, pool) if pool else []
        for (r, fa, oforms, label, ia, io) in jobs:
            for ch in CHANNELS:
                if ch not in (r.get("channels") or ()):
                    feat[ch].append(None)
                    continue
                res = metric.compare(ch, fa, oforms, ME.MODE_COARSE)
                if res is None or res.llr is None:
                    feat[ch].append(None)
                    continue
                rp = PA.rel_pair_c(float(rel_norm[ch][ia]),
                                   float(rel_norm[ch][io]))
                feat[ch].append(rp * float(res.llr))
            labels.append(bool(label))
    weights = MO.fit_combo_weights_oof(feat, labels)
    counts = {c: int(sum(1 for v in feat[c] if v is not None))
              for c in CHANNELS}
    return weights, {"groups": groups, "folds": fold_of,
                     "feature_counts": counts,
                     "n_pairs": len(labels)}


# ------------------------------------------------------------- pair evaluation
class _SplitEval:
    def __init__(self):
        self.lists = {arm: ([], [], [], []) for arm in ARMS}
        self.by_session = {arm: {} for arm in ARMS}
        self.tot_p = 0
        self.tot_n = 0
        self.tot_p_by_session: Dict[str, int] = {}
        self.groups: set = set()
        self.endpoints: list = []
        self.kind_records: list = []   # [(AtomRecord, group|None)]

    def _append(self, arm, session, label, score2):
        if score2 is None:
            return
        L = self.lists[arm]
        S = self.by_session[arm].setdefault(session, ([], [], [], []))
        idx = 0 if label else 1
        L[idx].append(float(score2[0]))
        L[idx + 2].append(float(score2[1]))
        S[idx].append(float(score2[0]))
        S[idx + 2].append(float(score2[1]))


def _bag_overlap(vocab, form, blk_a, blk_b, V):
    if vocab is None:
        return None
    aa = vocab.assign(blk_a, form, VO.LEVEL_COARSE, V)
    bb = vocab.assign(blk_b, form, VO.LEVEL_COARSE, V)
    ma, mb = aa.as_map, bb.as_map
    if not ma or not mb:
        return None
    return float(sum(min(ma.get(k, 0.0), mb.get(k, 0.0))
                     for k in set(ma) | set(mb)))


def _carr_lookup(carr_map, stem, kk):
    """Carried flag lookup: accepts a flat {(frame, pid, radius):
    bool} map (legacy) or a stem-keyed {stem: flat_map} dict
    (audit fix: per-stem maps must not collide across stems)."""
    if not carr_map:
        return False
    m = carr_map.get(stem) if isinstance(carr_map, dict) else None
    if isinstance(m, dict):
        return bool(m.get(kk, False))
    return bool(carr_map.get(kk, False))


def evaluate_records(pairs, fit, model, d_weights, carr_map=None,
                     iou_mask_dir=None):
    """pairs: [(stem, rec_dict, forms_a, forms_b, forms_neg_b|None,
    neg_rec_dict|None)].  Returns _SplitEval with all arms scored."""
    ev = _SplitEval()
    vocab = model.vocab
    metric = model.metric
    # build parts/records pooled for rel finalisation + constellations
    pending = []
    pooled: List[MO.AtomRecord] = []
    spans = []
    for (stem, r, fa, fb, fb2, _nrec) in pairs:
        def _mk(forms, fr, x, y, pid, _stem=stem, _rad=None):
            kk = (int(fr), int(pid), float(_rad))
            return PA.make_part(
                forms, xy=(x, y), radius=float(_rad),
                level="coarse", session_id=_stem, frame=int(fr),
                point_id=int(pid),
                carried=_carr_lookup(carr_map, _stem, kk),
                vocab=vocab)

        pa = _mk(fa, r["frame_a"], r["x_a"], r["y_a"], r["point_id"],
                 _rad=float(r["radius"]))
        pb = _mk(fb, r["frame_b"], r["x_b"], r["y_b"], r["point_id"],
                 _rad=float(r["radius"]))
        nb = None
        if fb2 is not None and _nrec is not None:
            # [Audit fix] negative partner uses ITS OWN radius
            # (was the positive record's radius via closure).
            nb = _mk(fb2, _nrec["frame_b"], _nrec["x_b"], _nrec["y_b"],
                     _nrec["point_id"], _rad=float(_nrec["radius"]))
        base = len(pooled)
        pooled.append(model.record_from_part(pa))
        pooled.append(model.record_from_part(pb))
        if nb is not None:
            pooled.append(model.record_from_part(nb))
        pending.append((stem, r, fa, fb, fb2, _nrec))
        spans.append((base, nb is not None))
        ev.endpoints.append((stem, int(r["frame_a"]), float(r["x_a"]),
                             float(r["y_a"]), float(r["radius"])))
        ev.endpoints.append((stem, int(r["frame_b"]), float(r["x_b"]),
                             float(r["y_b"]), float(r["radius"])))
    fin = MO.AtomsModel.finalize_rel_c(pooled) if pooled else []
    by_key = {}
    for rec in fin:
        by_key.setdefault(LI.record_key(rec), rec)
    # [Audit fix] retain pooled records + instance groups for real
    # KindManager ARI (was: hardcoded ari=1.0 placeholder).
    for (_stem, _r, _fa, _fb, _fb2, _nrec), (base, has_nb) in \
            zip(pending, spans):
        _g = _r.get("instance_group")
        ev.kind_records.append((fin[base], _g))
        ev.kind_records.append((fin[base + 1], _g))
        if has_nb:
            ev.kind_records.append(
                (fin[base + 2],
                 _nrec.get("instance_group") if _nrec else None))
    # constellations per (session, frame) over pooled records
    consts_by_frame: Dict[Tuple[str, int], list] = {}
    if fin:
        for c in CO.build_constellations(fin):
            consts_by_frame.setdefault((c.session_id, c.frame), []).append(c)
    match_cache: Dict[Tuple, list] = {}
    for (stem, r, fa, fb, fb2, _nrec), (base, has_nb) in zip(pending, spans):
        ra, rb = fin[base], fin[base + 1]
        rn = fin[base + 2] if has_nb else None
        if r.get("instance_group") is not None:
            ev.groups.add(str(r["instance_group"]))
        ev.tot_p += 1
        ev.tot_p_by_session[stem] = ev.tot_p_by_session.get(stem, 0) + 1
        jobs = [(True, rb, fb, ra)]
        if rn is not None:
            ev.tot_n += 1
            jobs.append((False, rn, fb2, ra))
        chans = tuple(r.get("channels") or ())
        for label, rec_other, forms_other, rec_a in jobs:
            channel_llrs: Dict[str, Optional[float]] = {}
            # B own (uniform raw) + B shared + BAG per channel
            b_llrs, b_ties = [], []
            bs_llrs, bs_ties = [], []
            bag_vals = []
            for ch in chans:
                s2 = fit.score2(ch, fa, forms_other)
                if s2:
                    b_llrs.append(s2[0]); b_ties.append(s2[1])
                    channel_llrs[ch] = float(s2[0])
                rc = metric.compare(ch, fa, forms_other, ME.MODE_COARSE)
                if rc is not None:
                    if rc.llr is not None:
                        channel_llrs.setdefault(ch, float(rc.llr))
                    curve = fit.curves_blend_coarse.get(rc.form)
                    if curve is not None:
                        bs_llrs.append(float(curve.score(
                            FA.sim_cal(rc.d_raw,
                                       fit.temperature_v3[rc.form]))))
                        bs_ties.append(float(-rc.d_raw
                                             / fit.temperature_v3[rc.form]))
                    V = tuple(j for j in range(len(fa[rc.form].vec))
                              if fa[rc.form].valid_mask[j]
                              and forms_other[rc.form].valid_mask[j])
                    bov = _bag_overlap(vocab, rc.form, fa[rc.form],
                                       forms_other[rc.form], V)
                    if bov is not None:
                        # [Audit fix] tie-breaker from the channel's
                        # raw distance (was constant 0.0, collapsing
                        # saturated-overlap TPR@1%FPR to 0.0000).
                        bag_vals.append((bov, float(
                            -rc.d_raw
                            / fit.temperature_v3[rc.form])))
            if b_llrs:
                ev._append("B_own", stem, label,
                           (float(np.mean(b_llrs)), float(np.mean(b_ties))))
            if bs_llrs:
                ev._append("B_shared", stem, label,
                           (float(np.mean(bs_llrs)), float(np.mean(bs_ties))))
            if bag_vals:
                ev._append("BAG", stem, label,
                           (float(np.mean([v[0] for v in bag_vals])),
                            float(np.mean([v[1] for v in bag_vals]))))
            s_c = model.score_pair(rec_a, rec_other, mode=ME.MODE_COARSE)
            ev._append("C_coarse", stem, label, s_c)
            s_f = model.score_pair(rec_a, rec_other, mode=ME.MODE_FINE)
            ev._append("C_fine", stem, label, s_f)
            # Arm D: constellation covering this pair?
            fa_frame = int(r["frame_a"])
            fb_frame = int(rec_other.frame)
            ckey = (stem, fa_frame, stem, fb_frame)
            if ckey not in match_cache:
                ca_list = consts_by_frame.get((stem, fa_frame), [])
                cb_list = consts_by_frame.get((stem, fb_frame), [])
                match_cache[ckey] = CO.match_constellations(ca_list, cb_list)
            const_llr = None
            ka_key, kb_key = LI.record_key(rec_a), LI.record_key(rec_other)
            for (ca, cb) in match_cache[ckey]:
                # [Audit fix] the pair must be corresponding
                # VERTICES of the matched constellations (same
                # vertex slot), not merely co-members of some
                # matched constellation (unrelated pairs inherited
                # constellation evidence through membership).
                if (ka_key, kb_key) not in zip(ca.vertex_keys,
                                               cb.vertex_keys):
                    continue
                vscores = []
                for va_key, vb_key in zip(ca.vertex_keys, cb.vertex_keys):
                    vr = by_key.get(va_key)
                    vo = by_key.get(vb_key)
                    vs = (model.score_pair(vr, vo, mode=ME.MODE_COARSE)
                          if vr is not None and vo is not None else None)
                    vscores.append(float(vs[0]) if vs is not None
                                   else None)
                const_llr = CO.constellation_llr(ca, cb, vscores)
                break
            # C without LAYOUT (weighted combo terms)
            per = model.channel_scores(rec_a, rec_other,
                                       mode=ME.MODE_COARSE)
            c_wo = 0.0
            wmap = model.combo_weights or {}
            full_c = 0.0
            for ch in CHANNELS:
                s2 = per.get(ch)
                if s2 is None:
                    continue
                rp = PA.rel_pair_c(float(rec_a.rel_c.get(ch, 0.0)),
                                   float(rec_other.rel_c.get(ch, 0.0)))
                term = float(wmap.get(ch, 0.0)) * rp * float(s2[0])
                full_c += term
                if ch != "LAYOUT":
                    c_wo += term
            if d_weights is None:
                d_score = s_c
            else:
                # [Audit fix] scale-consistent fallback: hand
                # apply_arm_d the WEIGHTED layout term
                # (w_LAYOUT * rel_pair_LAYOUT * E_LAYOUT) so the
                # uncovered fallback c_wo + lay equals full C,
                # instead of adding a raw unweighted LAYOUT llr
                # (incompatible scale) to the weighted c_wo.
                _lay_term = None
                _lay2 = per.get("LAYOUT")
                if _lay2 is not None:
                    _rp_lay = PA.rel_pair_c(
                        float(rec_a.rel_c.get("LAYOUT", 0.0)),
                        float(rec_other.rel_c.get("LAYOUT", 0.0)))
                    _lay_term = float(wmap.get("LAYOUT", 0.0)) \
                        * _rp_lay * float(_lay2[0])
                _ch_llrs_d = dict(channel_llrs)
                if _lay_term is not None:
                    _ch_llrs_d["LAYOUT"] = _lay_term
                else:
                    _ch_llrs_d.pop("LAYOUT", None)
                d_val = CO.apply_arm_d(_ch_llrs_d, c_wo, const_llr,
                                       d_weights)
                d_tie = s_c[1] if s_c else 0.0
                d_score = (float(d_val), float(d_tie)) \
                    if (s_c is not None or const_llr is not None) else None
            ev._append("D", stem, label, d_score)
    ev.pct_bg_context = bg_context_fraction(ev.endpoints, iou_mask_dir)
    return ev


def collect_pairs(sessions, negs, stems, mining_dir=None):
    pairs = []
    for stem in stems:
        recs, data = sessions[stem]
        for i, r in enumerate(recs):
            if not r.get("use_for_identity"):
                continue
            fa, fb = BAF._endpoints_of(data, r, None, recs)
            j = negs[stem].get(i)
            fb2 = nrec = None
            if j is not None:
                _fa2, fb2 = BAF._endpoints_of(data, r, j, recs)
                nrec = recs[j]
            pairs.append((stem, r, fa, fb, fb2, nrec))
    return pairs


def _arm_d_features(pairs, fit, model, carr_map=None):
    """Per-pair (C_without_layout weighted, constellation_llr|None, label)
    for the FIT combiner (pos+neg rows)."""
    ev_pairs = pairs
    # Build records/constellations exactly like evaluate_records but
    # return features instead of arm lists.
    vocab = model.vocab
    pending, pooled, spans = [], [], []
    for (stem, r, fa, fb, fb2, _nrec) in ev_pairs:
        def _mk(forms, fr, x, y, pid, _stem=stem, _rad=None):
            kk = (int(fr), int(pid), float(_rad))
            return PA.make_part(forms, xy=(x, y),
                                radius=float(_rad), level="coarse",
                                session_id=_stem, frame=int(fr),
                                point_id=int(pid),
                                carried=_carr_lookup(carr_map, _stem, kk),
                                vocab=vocab)
        pa = _mk(fa, r["frame_a"], r["x_a"], r["y_a"], r["point_id"],
                 _rad=float(r["radius"]))
        pb = _mk(fb, r["frame_b"], r["x_b"], r["y_b"], r["point_id"],
                 _rad=float(r["radius"]))
        nb = None
        if fb2 is not None and _nrec is not None:
            nb = _mk(fb2, _nrec["frame_b"], _nrec["x_b"], _nrec["y_b"],
                     _nrec["point_id"], _rad=float(_nrec["radius"]))
        base = len(pooled)
        pooled.append(model.record_from_part(pa))
        pooled.append(model.record_from_part(pb))
        if nb is not None:
            pooled.append(model.record_from_part(nb))
        pending.append((stem, r))
        spans.append((base, nb is not None))
    fin = MO.AtomsModel.finalize_rel_c(pooled) if pooled else []
    by_key = {}
    for rec in fin:
        by_key.setdefault(LI.record_key(rec), rec)
    consts_by_frame: Dict[Tuple[str, int], list] = {}
    if fin:
        for c in CO.build_constellations(fin):
            consts_by_frame.setdefault((c.session_id, c.frame), []).append(c)
    wmap = model.combo_weights or {}
    rows_cwo: list = []
    rows_const: list = []
    labels: list = []
    cache: Dict[Tuple, list] = {}
    for (stem, r), (base, has_nb) in zip(pending, spans):
        ra, rb = fin[base], fin[base + 1]
        rn = fin[base + 2] if has_nb else None
        for label, rec_other in ((True, rb), (False, rn)):
            if rec_other is None:
                continue
            per = model.channel_scores(ra, rec_other, mode=ME.MODE_COARSE)
            c_wo = 0.0
            for ch in CHANNELS:
                if ch == "LAYOUT":
                    continue
                s2 = per.get(ch)
                if s2 is None:
                    continue
                rp = PA.rel_pair_c(float(ra.rel_c.get(ch, 0.0)),
                                   float(rec_other.rel_c.get(ch, 0.0)))
                c_wo += float(wmap.get(ch, 0.0)) * rp * float(s2[0])
            ckey = (stem, int(ra.frame), stem, int(rec_other.frame))
            if ckey not in cache:
                cache[ckey] = CO.match_constellations(
                    consts_by_frame.get((stem, int(ra.frame)), []),
                    consts_by_frame.get((stem, int(rec_other.frame)), []))
            const_llr = None
            ka_key, kb_key = LI.record_key(ra), LI.record_key(rec_other)
            for (ca, cb) in cache[ckey]:
                if (ka_key, kb_key) not in zip(ca.vertex_keys,
                                               cb.vertex_keys):
                    continue
                vscores = []
                for va_key, vb_key in zip(ca.vertex_keys, cb.vertex_keys):
                    vr, vo = by_key.get(va_key), by_key.get(vb_key)
                    vs = (model.score_pair(vr, vo, mode=ME.MODE_COARSE)
                          if vr is not None and vo is not None else None)
                    vscores.append(float(vs[0]) if vs is not None
                                   else None)
                const_llr = CO.constellation_llr(ca, cb, vscores)
                break
            rows_cwo.append(float(c_wo))
            rows_const.append(const_llr)
            labels.append(bool(label))
    return rows_cwo, rows_const, labels


def split_report(ev: _SplitEval, B=200, seed=20261223):
    arms_out = {}
    for arm in ARMS:
        if arm == "A":
            arms_out[arm] = {"status": "SKIPPED",
                             "reason": "placemap v2 descriptor deleted (Part 3)"}
            continue
        pos, neg, pt, nt = ev.lists[arm]
        arms_out[arm] = _tpr_entry(pos, neg, pt, nt, ev.tot_p)
    # session-bootstrap deltas (all-TPR)
    def _delta(sample, arm_hi, arm_lo):
        def grab(arm):
            P, N, PT, NT = [], [], [], []
            tot = 0
            for s in sample:
                cell = ev.by_session[arm].get(s, ([], [], [], []))
                P += cell[0]; N += cell[1]; PT += cell[2]; NT += cell[3]
                tot += int(ev.tot_p_by_session.get(s, 0))
            return _all_tpr((P, N, PT, NT), max(1, tot))
        hi, lo = grab(arm_hi), grab(arm_lo)
        return None if hi is None or lo is None else float(hi - lo)

    cis = {}
    for name, hi, lo in (("C_minus_B_own", "C_coarse", "B_own"),
                         ("C_minus_B_shared", "C_coarse", "B_shared"),
                         ("C_minus_BAG", "C_coarse", "BAG"),
                         ("D_minus_C", "D", "C_coarse")):
        lo_ci, hi_ci, pt = bootstrap_delta_ci(
            _boot_universe(ev.by_session, hi, lo),
            lambda sample, h=hi, l=lo: _delta(sample, h, l), B=B, seed=seed)
        cis[name] = {"ci95": [lo_ci, hi_ci], "point_session_boot": pt}
    powered = len(ev.groups) >= POWERED_MIN_GROUPS \
        and ev.tot_n >= POWERED_MIN_NEGATIVES
    return {"arms": arms_out, "bootstrap": cis,
            "n_groups": int(len(ev.groups)), "groups": sorted(ev.groups),
            "n_pos_total": int(ev.tot_p), "n_neg_total": int(ev.tot_n),
            "pct_bg_context": getattr(ev, "pct_bg_context", None),
            "powered": bool(powered)}


def _adjusted_rand_index(true_labels, pred_labels):
    """Adjusted Rand index (contingency formula, comb2 based)."""
    n = len(true_labels)
    if n < 2 or len(pred_labels) != n:
        return 0.0
    from collections import Counter
    def _c2(k):
        return k * (k - 1) // 2
    cont = Counter(zip(true_labels, pred_labels))
    sum_ij = sum(_c2(v) for v in cont.values())
    sum_a = sum(_c2(v) for v in Counter(true_labels).values())
    sum_b = sum(_c2(v) for v in Counter(pred_labels).values())
    total = _c2(n)
    if total == 0:
        return 0.0
    expected = (sum_a * sum_b) / total
    max_ix = 0.5 * (sum_a + sum_b)
    denom = max_ix - expected
    if denom == 0:
        return 1.0 if sum_ij == sum_a == sum_b else 0.0
    return float((sum_ij - expected) / denom)


def _kind_ari_entry(records, groups):
    """[Audit fix] REAL KindManager clustering ARI (was a hardcoded
    ari=1.0 placeholder that powered runs reported as PASS).
    Records are clustered by their top-1 SURFACE coarse atom into
    candidate kinds; kinds commit only through KindManager's dev
    gate (split + non-carried view/track bars).  ARI is computed
    over labelled records: committed-kind id vs instance_group;
    uncommitted records are singletons.  <6 groups -> ari None
    (underpowered, honest)."""
    labelled = [(r, g) for r, g in zip(records, groups) if g is not None]
    uniq_groups = sorted({g for _r, g in labelled})
    if len(uniq_groups) < KI.MIN_INSTANCES_TOTAL or not labelled:
        return {"ari": None, "label": "UNDERPOWERED/EXPLORATORY",
                "n_dev_groups": len(uniq_groups),
                "n_records": len(labelled)}
    by_key = {}
    for r, _g in labelled:
        by_key.setdefault(LI.record_key(r), r)
    mgr = KI.KindManager(uniq_groups, by_key)
    clusters: Dict[int, list] = {}
    for r, _g in labelled:
        ids = (r.top_k_coarse_ids or {}).get("SURFACE", ()) \
            if getattr(r, "top_k_coarse_ids", None) else ()
        if ids:
            cid = int(ids[0])
        elif r.defining_sig:
            cid = int(r.defining_sig[0])
        else:
            continue
        clusters.setdefault(cid, []).append(LI.record_key(r))
    committed = {}
    for cid, keys in sorted(clusters.items()):
        kid = "coarse:%d" % cid
        mgr.add_kind(KI.Kind(kid, member_keys=tuple(
            dict.fromkeys(keys))))
        if mgr.commit(kid):
            committed[cid] = kid
    pred_of = {}
    for cid, kid in committed.items():
        for k in clusters[cid]:
            pred_of[k] = kid
    true_l, pred_l = [], []
    for r, g in labelled:
        k = LI.record_key(r)
        true_l.append(g)
        pred_l.append(pred_of.get(k, "single:%s" % k))
    return {"ari": _adjusted_rand_index(true_l, pred_l),
            "label": "COMPUTED",
            "n_records": len(labelled),
            "n_groups": len(uniq_groups),
            "n_candidate_kinds": len(clusters),
            "n_kinds_committed": len(committed),
            "note": "KindManager coarse-cluster kinds over pooled "
                    "endpoint records; uncommitted = singletons"}


def criteria_block(dev_report, kind_ari_entry):
    """Frozen criteria, honestly labelled."""
    out: Dict[str, object] = {}
    if not dev_report.get("powered"):
        for k in ("C_B_own", "C_B_shared", "C_BAG", "D_C"):
            out[k] = "EXPLORATORY"
        out["Kinds"] = "EXPLORATORY"
        out["Latency"] = "SKIPPED"
        out["note"] = ("dev split underpowered (n_dev_groups=%d, "
                       "n_dev_neg=%d): criteria exploratory, never PASS"
                       % (dev_report.get("n_groups", 0),
                          dev_report.get("n_neg_total", 0)))
        return out
    arms = dev_report["arms"]
    def _ge(hi, lo):
        a, b = arms[hi]["all_tpr"], arms[lo]["all_tpr"]
        if a is None or b is None:
            return "SKIPPED"
        return "PASS" if a >= b else "FAIL"
    out["C_B_own"] = _ge("C_coarse", "B_own")
    out["C_B_shared"] = _ge("C_coarse", "B_shared")
    out["C_BAG"] = _ge("C_coarse", "BAG")
    out["D_C"] = _ge("D", "C_coarse")
    ari = (kind_ari_entry or {}).get("ari")
    out["Kinds"] = "SKIPPED" if ari is None else \
        ("PASS" if float(ari) > 0 else "FAIL")
    out["Latency"] = "SKIPPED"
    return out


# ------------------------------------------------------------------------ main
def run_evaluation(mining_dir, videos, fit_path, *, out=None,
                   sessions_root=None, manifest_path=None,
                   iou_mask_dir=DEFAULT_IOU_MASK_DIR, bootstrap_B=200,
                   seed=20261223, endpoint_cache=None,
                   oof_cap=OOF_RECORDS_PER_FOLD) -> Dict[str, object]:
    fit = FA.AtomsFit.load(fit_path)
    split_map = dict(fit.split_map)
    stems = sorted(videos)
    rng = np.random.default_rng(int(seed))
    sessions, negs = {}, {}
    for stem in stems:
        recs = BAF._load_pairs(mining_dir, stem)
        negs[stem] = BAF._make_negatives(recs, rng)
        sessions[stem] = (recs, BAF._extract_session(
            videos[stem], recs, cache_dir=endpoint_cache))
    fit_stems = [s for s in stems if split_map.get(s) == "fit"]
    weights, oof_info = fit_oof_combo_weights(
        sessions, negs, fit_stems, fit, mining_dir, cap_per_fold=oof_cap)
    model = MO.AtomsModel.from_fit_artifact(fit, combo_weights=weights)
    # Arm D combiner (FIT subsample features)
    d_pairs = collect_pairs(sessions, negs, fit_stems, mining_dir)
    if len(d_pairs) > ARM_D_FIT_RECORDS:
        pick = np.unique(np.linspace(0, len(d_pairs) - 1,
                                     ARM_D_FIT_RECORDS).round().astype(int))
        d_pairs = [d_pairs[int(t)] for t in pick]
    carr_maps = {s_: BAF._carried_map(mining_dir, s_)
                 for s_ in stems} if os.path.isdir(mining_dir) else {}
    rows_cwo, rows_const, d_labels = _arm_d_features(
        d_pairs, fit, model, carr_map=carr_maps)
    d_weights = CO.fit_arm_d_combiner(rows_cwo, rows_const, d_labels)
    d_coverage = (sum(1 for v in rows_const if v is not None)
                  / len(rows_const)) if rows_const else 0.0

    report: Dict[str, object] = {
        "basis_version": fit.basis_version, "fit": str(fit_path),
        "split_map": split_map,
        "combo_weights_oof": weights, "combo_oof_info": oof_info,
        "arm_d_weights": d_weights,
        "arm_d_fit_constellation_coverage": float(d_coverage),
        "splits": {},
    }
    dev_ev = None
    for split in ("dev", "test"):
        s_stems = [s for s in stems if split_map.get(s) == split]
        if not s_stems:
            report["splits"][split] = {"status": "SKIPPED",
                                       "reason": "no sessions in split"}
            continue
        pairs = collect_pairs(sessions, negs, s_stems, mining_dir)
        ev = evaluate_records(pairs, fit, model, d_weights,
                              carr_map=carr_maps,
                              iou_mask_dir=iou_mask_dir)
        rep = split_report(ev, B=int(bootstrap_B), seed=int(seed))
        report["splits"][split] = rep
        if split == "dev":
            dev_ev = ev
    # Kind ARI (dev-only) -- [Audit fix] REAL KindManager clustering
    # over pooled dev endpoint records (was a hardcoded ari=1.0
    # placeholder that powered runs reported as PASS).
    kind_entry: Dict[str, object] = {"ari": None, "label": "UNDERPOWERED"}
    if dev_ev is not None:
        kind_entry = _kind_ari_entry(
            [r for r, _g in dev_ev.kind_records],
            [g for _r, g in dev_ev.kind_records])
    report["kind_ari"] = kind_entry
    dev_report = report["splits"].get("dev") or {}
    report["criteria"] = criteria_block(
        dev_report if isinstance(dev_report, dict) else {}, kind_entry)
    # held-out section
    if not sessions_root or not manifest_path:
        report["heldout"] = {"status": "SKIPPED",
                             "reason": "--sessions-root/--manifest omitted"}
    else:
        report["heldout"] = _run_heldout(
            Path(sessions_root), Path(manifest_path), fit, model,
            d_weights, iou_mask_dir, int(bootstrap_B), int(seed),
            endpoint_cache)
    if out:
        Path(out).write_text(json.dumps(report, indent=1, sort_keys=True)
                             + "\n")
    return report


def _run_heldout(root: Path, manifest_path: Path, fit, model, d_weights,
                 iou_mask_dir, B, seed, endpoint_cache):
    if not manifest_path.exists():
        return {"status": "REJECTED",
                "reasons": ["manifest not found: %s" % manifest_path]}
    manifest = json.loads(manifest_path.read_text())
    metas = list(manifest.get("sessions") or [])
    # negatives count = partner pairs generatable (records loaded lazily)
    total_neg = 0
    loaded: Dict[str, Tuple[list, object, list]] = {}
    rng = np.random.default_rng(int(seed))
    for s in metas:
        sid = str(s.get("session_id", ""))
        pairs_path = root / str(s.get("pairs", ""))
        video_path = root / str(s.get("video", ""))
        if not pairs_path.exists() or not video_path.exists():
            continue
        recs = [json.loads(ln) for ln in pairs_path.read_text().splitlines()
                if ln.strip()]
        negs_map = BAF._make_negatives(recs, rng)
        total_neg += len(negs_map)
        loaded[sid] = (recs, video_path, negs_map)
    ok, reasons = heldout_precheck(metas, total_neg)
    if not ok:
        return {"status": "REJECTED", "reasons": reasons,
                "n_sessions": len(metas), "n_negatives": int(total_neg)}
    # evaluate all held-out sessions as one split
    sessions = {}
    negs_all = {}
    for sid, (recs, video_path, negs_map) in loaded.items():
        sessions[sid] = (recs, BAF._extract_session(
            str(video_path), recs, cache_dir=endpoint_cache))
        negs_all[sid] = negs_map
    pairs = collect_pairs(sessions, negs_all, sorted(loaded), "")
    _carr_ho = {sid: BAF._carried_map(str(root), sid) for sid in loaded}
    ev = evaluate_records(pairs, fit, model, d_weights,
                          carr_map=_carr_ho,
                          iou_mask_dir=iou_mask_dir)
    return {"status": "EVALUATED",
            "report": split_report(ev, B=B, seed=seed),
            "n_sessions": len(metas), "n_negatives": int(total_neg)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mining", required=True,
                    help="directory holding STEM_pairs.jsonl files")
    ap.add_argument("--video", action="append", default=[],
                    metavar="STEM=PATH")
    ap.add_argument("--fit", required=True, help="atoms fit artifact JSON")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sessions-root", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--iou-mask-dir", default=DEFAULT_IOU_MASK_DIR)
    ap.add_argument("--bootstrap-B", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--endpoint-cache", default=None)
    ap.add_argument("--oof-cap", type=int, default=OOF_RECORDS_PER_FOLD)
    args = ap.parse_args(argv)
    videos: Dict[str, str] = {}
    for item in args.video:
        if "=" not in item:
            ap.error("--video expects STEM=PATH, got %r" % item)
        k, v = item.split("=", 1)
        videos[k.strip()] = v.strip()
    if not videos:
        ap.error("at least one --video STEM=PATH is required")
    report = run_evaluation(
        args.mining, videos, args.fit, out=args.out,
        sessions_root=args.sessions_root, manifest_path=args.manifest,
        iou_mask_dir=args.iou_mask_dir, bootstrap_B=args.bootstrap_B,
        seed=args.seed, endpoint_cache=args.endpoint_cache,
        oof_cap=args.oof_cap)
    print(json.dumps(report, indent=1, sort_keys=True))
    if report.get("heldout", {}).get("status") == "REJECTED":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
