#!/usr/bin/env python3
"""Build frozen Learned Atoms FIT artifacts (Part 2.5a raw mode).

Reads mined pair JSONL from ``scripts/mine_atom_tracks.py`` plus the
source videos, extracts v3 forms at every pair endpoint, and fits
pair endpoint, and fits - on the FIT split ONLY (instance_group
disjoint splits via ``tracks.assign_splits``, fail-closed hygiene):

* per-form ``global_mean`` / ``global_spread`` over FIT blocks
  (unlabelled FIT sessions contribute globals/view-spread only),
* per-form kernel temperatures ``T_dim`` + ``READOUT_TEMPERATURE_V3``
  (label-free bisections on FIT negatives),
* per-form raw LLR curves ``L_c^raw`` over the bounded-kernel
  distance (abstain < 200 pos + 200 neg).

Negatives are deterministic within-session mismatches: for each
positive pair, one endpoint-matched other point (same frame pair +
radius tier, spatially > 2.5 radii away), seeded RNG.  Objects for
calibration support are ``session:point_id``.

[Part 3] Arm A (the placemap v2 calibration comparison,
``B >= A - 1.0pt`` DEV floor) was deleted with the v2
descriptor; DEV reports the atoms basis (Arm B) alone.
[2.5a audit] abstained pairs are EXCLUDED from scored
lists and reported as coverage (never folded to 0.0 LLR).
Zero masks throughout (enforced by the library).

Usage:
    python scripts/build_atoms_fit.py --mining atoms_mining \
        --video cat1=cat1.mov --video cat3=cat3.mov \
        --video cat5=cat5.mov --out atoms_mining/atoms_fit_raw.json

``--full`` (Part 2.5b) runs the same FIT, then evaluates TEST,
compares the three curve-input transforms (sim_cal / d-space /
sim_inv) on FIT-fitted curves over dev+test, and prints per-form
raw-floor GO/STOP verdicts (see _full_report).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

import cv2  # scripts-only
cv2.setNumThreads(1)

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

import learned_atoms.fit_artifacts as FA
import learned_atoms.metric as ME
import learned_atoms.tracks as tracks
import learned_atoms.v3_basis as V3
import learned_atoms.vocab as VO
import channels_placemap.placemap as PM
from channels_placemap.placemap_readouts import smoothed_grey_grad
from channels_placemap.placemap_v2_precompute import _view_precompute
from similarity_scoring.calibration import fit_evidence
#: [Part 3] Arm A (placemap v2 readouts + READOUT_SCALES_V2/
#: READOUT_TEMPERATURE_V2 agreement) deleted with the v2
#: descriptor; this script fits/evaluates the atoms v3
#: basis (Arm B) only.

#: [Part 3] hierarchical-vocabulary / cross-fit sizing (FIT only;
#: deterministic strides, never dev/test-peeking subsamples).
VOCAB_N_COARSE = 12
VOCAB_FINE_PER_COARSE = 6
VOCAB_SUBSAMPLE_CAP = 6000
OOF_MAX_RECORDS_PER_FOLD = 20000


# ------------------------------------------------------------------ io
def _load_pairs(mining_dir: str, stem: str) -> List[dict]:
    path = os.path.join(mining_dir, "%s_pairs.jsonl" % stem)
    if not os.path.exists(path):
        raise SystemExit("pairs file not found: %s" % path)
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _pair_records(recs: List[dict]) -> List[tracks.PairRecord]:
    out = []
    for r in recs:
        d = dict(r)
        d["channels"] = tuple(d.get("channels") or ())
        out.append(tracks.PairRecord(**d))
    return out


# --------------------------------------------------------------- negatives
def _make_negatives(recs: List[dict], rng: np.random.Generator
                    ) -> Dict[int, int]:
    """positive index -> negative partner index (deterministic).

    Partner: another positive in the same (frame_a, frame_b, radius)
    group, different point, endpoint > 2.5 radii from this pair's
    a-endpoint (avoids near-duplicate overlapping patches)."""
    groups: Dict[Tuple, List[int]] = {}
    for i, r in enumerate(recs):
        groups.setdefault((int(r["frame_a"]), int(r["frame_b"]),
                           float(r["radius"])), []).append(i)
    out: Dict[int, int] = {}
    for i, r in enumerate(recs):
        grp = groups[(int(r["frame_a"]), int(r["frame_b"]),
                      float(r["radius"]))]
        cands = [j for j in grp
                 if j != i
                 and int(recs[j]["point_id"]) != int(r["point_id"])
                 and float(np.hypot(recs[j]["x_a"] - r["x_a"],
                                    recs[j]["y_a"] - r["y_a"]))
                 > 2.5 * float(r["radius"])]
        if cands:
            out[i] = cands[int(rng.integers(0, len(cands)))]
    return out


# ------------------------------------------------------------- extraction
class _SessionData:
    """Per-endpoint cache: v3 forms."""

    def __init__(self) -> None:
        # key -> (forms,)  [Part 3: v2 triples deleted]
        self.endpoints: Dict[Tuple[int, float, float, float], Tuple] = {}

    @staticmethod
    def key(frame, x, y, radius):
        return (int(frame), float(x), float(y), float(radius))

    def forms(self, frame, x, y, radius):
        return self.endpoints[self.key(frame, x, y, radius)][0]



def _extract_session(video_path: str, recs: List[dict],
                     cache_dir: Optional[str] = None) -> _SessionData:
    wanted: Dict[int, List[Tuple[float, float, float]]] = {}
    for r in recs:
        for fr, x, y in ((r["frame_a"], r["x_a"], r["y_a"]),
                         (r["frame_b"], r["x_b"], r["y_b"])):
            lst = wanted.setdefault(int(fr), [])
            item = (float(x), float(y), float(r["radius"]))
            if item not in lst:
                lst.append(item)
    data = _SessionData()
    #: [2.5b] optional endpoint memoization (default OFF, production
    #: path unchanged): extraction is full-frame precompute per
    #: (frame, radius); the cache key covers the video identity +
    #: the exact requested endpoint set, and stores the plain
    #: endpoints dict (V3Blocks pickle by their stable module path).
    _cache_file = None
    if cache_dir:
        import hashlib, pickle as _pickle
        _h = hashlib.md5()
        _st = os.stat(video_path)
        _h.update(os.path.basename(video_path).encode())
        _h.update(str((_st.st_size, _st.st_mtime_ns)).encode())
        for _fr in sorted(wanted):
            for _item in sorted(wanted[_fr]):
                _h.update(repr((_fr, _item)).encode())
        _cache_file = os.path.join(cache_dir, _h.hexdigest() + ".pkl")
        if os.path.exists(_cache_file):
            with open(_cache_file, "rb") as _fh:
                data.endpoints = _pickle.load(_fh)
            return data
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit("cannot open video %r" % video_path)
    try:
        frame_idx = -1
        while wanted:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            pts = wanted.pop(frame_idx, None)
            if pts is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            by_radius: Dict[float, List[Tuple[float, float]]] = {}
            for (x, y, rad) in pts:
                by_radius.setdefault(rad, []).append((x, y))
            for rad, xy_list in by_radius.items():
                grey, _s, _x, _y, _gm = smoothed_grey_grad(
                    rgb, rad)
                pre = _view_precompute(grey, rgb, rad)
                for (x, y) in xy_list:
                    forms = V3.extract_forms(pre, (x, y), rad)
                    key = data.key(frame_idx, x, y, rad)

                    data.endpoints[key] = (forms,)
    finally:
        cap.release()
    missing = sorted(wanted)
    if missing:
        raise SystemExit("video %r ended before frames %s"
                         % (video_path, missing[:5]))
    if _cache_file:
        import pickle as _pickle
        os.makedirs(cache_dir, exist_ok=True)
        with open(_cache_file, "wb") as _fh:
            _pickle.dump(data.endpoints, _fh)
    return data


def _endpoints_of(data: _SessionData, r: dict, neg_idx: Optional[int],
                  recs: List[dict]):
    """(forms_a, forms_b) for a positive or negative pair."""
    rad = float(r["radius"])
    fa = data.forms(r["frame_a"], r["x_a"], r["y_a"], rad)
    if neg_idx is None:
        fb = data.forms(r["frame_b"], r["x_b"], r["y_b"], rad)
    else:
        s = recs[neg_idx]
        fb = data.forms(s["frame_b"], s["x_b"], s["y_b"], rad)
    return fa, fb


def _obj(session: str, point_id) -> str:
    return "%s:%s" % (session, int(point_id))


def build(mining_dir: str, videos: Dict[str, str], smoke: List[str],
          seed: int, out_path: str,
          split_overrides=None, cache_dir=None, full=False,
          report_path=None) -> FA.AtomsFit:
    stems = sorted(videos)
    rng = np.random.default_rng(int(seed))
    sessions: Dict[str, Tuple[List[dict], _SessionData]] = {}
    negs: Dict[str, Dict[int, int]] = {}
    metas, all_records = [], []
    pair_sizes: Dict[str, int] = {}
    for stem in stems:
        recs = _load_pairs(mining_dir, stem)
        if not recs:
            raise SystemExit("no pairs in %s" % stem)
        group = recs[0].get("instance_group")
        metas.append((stem, group))
        all_records.extend(_pair_records(recs))
        #: [1A.1 fix] 4455453 deleted this assignment with Arm A,
        #: leaving negs={} -> KeyError at both FIT (:280) and DEV
        #: (:380) consumption sites.  Restored verbatim.
        negs[stem] = _make_negatives(recs, rng)
        pair_sizes[stem] = len(recs)
        sessions[stem] = (recs, _extract_session(videos[stem], recs,
                                                 cache_dir=cache_dir))
        print("[%s] %d pairs, %d endpoints extracted"
              % (stem, len(recs), len(sessions[stem][1].endpoints)),
              file=sys.stderr)
    #: [1C.1] size-balanced splits (no more cat5-only FIT by hash
    #: luck; --split-override still pins explicitly when given).
    split_map = tracks.assign_splits(metas, smoke_sessions=smoke,
                                     sizes=pair_sizes)
    # [Part 2A2] operator rebalance: hash splits can strand a tiny
    # clip as the whole FIT split; --split-override STEM=SPLIT pins
    # a balanced assignment (validated, then hygiene-checked).
    for _ov in (split_overrides or ()):
        _stem, _eq, _sp = _ov.partition("=")
        if not _eq or _sp not in ("fit", "dev", "test") \
                or _stem not in split_map:
            raise SystemExit("bad --split-override %r (want STEM=fit|dev|test)"
                             % (_ov,))
        split_map[_stem] = _sp
    # [Audit B] hygiene over ALL session metadata (incl. zero-pair /
    # globals-only sessions), then the pair-level check.
    tracks.assert_session_hygiene(metas, split_map,
                                  smoke_sessions=smoke)
    tracks.assert_split_hygiene(all_records, split_map,
                                smoke_sessions=smoke)
    # [Audit C] hashed splits can leave a split tiny (md5 made the
    # 1.9k-pair clip the whole FIT split last run, starving curves):
    # always print the balance before fitting on it.
    _sess_ct: Dict[str, int] = {}
    for _stem, _split in split_map.items():
        _sess_ct[_split] = _sess_ct.get(_split, 0) + 1
    _pair_ct: Dict[str, int] = {}
    for _r in all_records:
        _sp = split_map.get(getattr(_r, "session_id", None))
        if _sp:
            _pair_ct[_sp] = _pair_ct.get(_sp, 0) + 1
    print("split balance: sessions=%s pairs=%s"
          % (_sess_ct, _pair_ct), file=sys.stderr)
    for _sp in ("fit", "dev", "test"):
        if _sess_ct.get(_sp, 0) == 0:
            print("  [warn] split %r has NO sessions" % _sp,
                  file=sys.stderr)
        elif _pair_ct.get(_sp, 0) < 400:
            print("  [warn] split %r has only %d pairs - curves/"
                  "globals will be starved" % (_sp, _pair_ct.get(_sp, 0)),
                  file=sys.stderr)
    print("splits: %s" % split_map, file=sys.stderr)

    # ---- FIT globals (all FIT sessions; identity + view-spread) ----
    blocks_by_form: Dict[str, List[V3.V3Block]] = {f: [] for f in FA.FORMS}
    fit_identity_rows: List[Tuple[str, int]] = []
    for stem in stems:
        if split_map[stem] != "fit":
            continue
        recs, data = sessions[stem]
        for i, r in enumerate(recs):
            for (fr, x, y) in ((r["frame_a"], r["x_a"], r["y_a"]),
                               (r["frame_b"], r["x_b"], r["y_b"])):
                forms = data.forms(fr, x, y, float(r["radius"]))
                for f in FA.FORMS:
                    blocks_by_form[f].append(forms[f])
            if r.get("use_for_identity"):
                fit_identity_rows.append((stem, i))
    mean, spread = FA.compute_globals(blocks_by_form)

    # ---- FIT dz2 per form (identity pairs only) ----
    dz_pos: Dict[str, List[Optional[np.ndarray]]] = {f: [] for f in FA.FORMS}
    o_pos: Dict[str, List[Tuple[str, str]]] = {f: [] for f in FA.FORMS}
    dz_neg: Dict[str, List[Optional[np.ndarray]]] = {f: [] for f in FA.FORMS}
    o_neg: Dict[str, List[Tuple[str, str]]] = {f: [] for f in FA.FORMS}
    abstain: Dict[str, int] = {f: 0 for f in FA.FORMS}
    for (stem, i) in fit_identity_rows:
        recs, data = sessions[stem]
        r = recs[i]
        for ch in (r.get("channels") or ()):
            fa, fb = _endpoints_of(data, r, None, recs)
            form = FA.select_form(ch, fa, fb)
            z = FA.dz2_vector(fa[form], fb[form], spread[form],
                              V3.MIN_DIMS[form])
            if z is None:
                abstain[form] += 1
            dz_pos[form].append(z)
            o_pos[form].append((_obj(stem, r["point_id"]),
                                _obj(stem, r["point_id"])))
            j = negs[stem].get(i)
            if j is not None:
                fa2, fb2 = _endpoints_of(data, r, j, recs)
                form2 = FA.select_form(ch, fa2, fb2)
                z2 = FA.dz2_vector(fa2[form2], fb2[form2],
                                   spread[form2], V3.MIN_DIMS[form2])
                if z2 is None:
                    abstain[form2] += 1
                dz_neg[form2].append(z2)
                o_neg[form2].append(
                    (_obj(stem, r["point_id"]),
                     _obj(stem, recs[j]["point_id"])))
            else:
                dz_neg[form].append(None)
                o_neg[form].append((_obj(stem, r["point_id"]),
                                    _obj(stem, r["point_id"])))

    kernel_temp = {f: FA.fit_kernel_temperature(
        [z for z in dz_neg[f] if z is not None]) for f in FA.FORMS}
    d_pos = {f: [FA.kernel_distance(z, kernel_temp[f])
                 if z is not None else None for z in dz_pos[f]]
             for f in FA.FORMS}
    d_neg = {f: [FA.kernel_distance(z, kernel_temp[f])
                 if z is not None else None for z in dz_neg[f]]
             for f in FA.FORMS}
    temperature = {f: FA.fit_temperature(
        [d for d in d_neg[f] if d is not None]) for f in FA.FORMS}
    curves, counts = {}, {}
    for f in FA.FORMS:
        curves[f] = FA.fit_form_curve(f, d_pos[f], o_pos[f], d_neg[f],
                                      o_neg[f], temperature[f])
        counts[f] = {
            "n_pos": sum(1 for d in d_pos[f] if d is not None),
            "n_neg": sum(1 for d in d_neg[f] if d is not None),
            "n_abstain": int(abstain[f]),
            "fitted": curves[f] is not None,
        }
    artifact = FA.AtomsFit(
        basis_version=V3.BASIS_VERSION,
        mode="full" if full else "raw-only",
        global_mean=mean, global_spread=spread,
        temperature_v3=temperature, kernel_temperature=kernel_temp,
        min_dims=dict(V3.MIN_DIMS),
        curves_raw=curves, counts=counts, split_map=dict(split_map))
    #: [Part 3] --full refits the deployable hierarchical vocabulary
    #: on full labelled FIT and cross-fits (by instance_group) the
    #: blended curves; raw-only mode is byte-identical to 2.5a.
    blend_diag: Dict[str, object] = {}
    if full:
        artifact, blend_diag = _crossfit_blend(
            artifact, mining_dir, stems, sessions, negs, split_map,
            mean, spread, fit_identity_rows)
    artifact.save(out_path)
    print("wrote %s" % out_path, file=sys.stderr)
    for f in FA.FORMS:
        c = counts[f]
        print("  %-18s pos=%-6d neg=%-6d abstain=%-5d Tk=%.4f T=%.4f "
              "curve=%s"
              % (f, c["n_pos"], c["n_neg"], c["n_abstain"],
                 kernel_temp[f], temperature[f],
                 "FITTED" if c["fitted"] else "ABSTAIN"))

    # ---- DEV evaluation -------------------------------------------
    _evaluate_dev(artifact, stems, sessions, negs, split_map)
    if full:
        # [2.5b] full mode: variant report + TEST eval + floor
        # verdicts.  Curves/globals are the production sim_cal fit
        # (diagnostic (a) kept sim_cal: dspace score-only collapses,
        # sim_inv ties sim_cal exactly); --full adds measurement,
        # it does not change the fitted artifact's scoring path.
        _c0 = _c0_gate_report(artifact, stems, sessions, negs, split_map)
        _report = _full_report(artifact, stems, sessions, negs,
                               split_map, d_pos, o_pos, d_neg, o_neg,
                               blend_diag=blend_diag, c0_gate=_c0)
        _print_full_report(_report)
        if report_path:
            with open(report_path, "w") as _fh:
                json.dump(_report, _fh, indent=1, sort_keys=True)
                _fh.write("\n")
            print("wrote %s" % report_path, file=sys.stderr)
    return artifact


# ------------------------------------------------- [Part 3] vocab + cross-fit
def _carried_map(mining_dir: str, stem: str) -> Dict[Tuple[int, int, float], bool]:
    """(frame, point_id, radius) -> carried from STEM_rows.jsonl
    (missing rows file -> empty map; endpoints then default fresh)."""
    path = os.path.join(mining_dir, "%s_rows.jsonl" % stem)
    if not os.path.exists(path):
        return {}
    out: Dict[Tuple[int, int, float], bool] = {}
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            out[(int(d["frame"]), int(d["point_id"]),
                 float(d["radius"]))] = bool(d.get("carried"))
    return out


def _fit_vocab_from_entries(entries, mean, spread):
    """entries: {form: [(block, group, identity, carried)]} -> vocab."""
    blocks = {f: [e[0] for e in entries[f]] for f in FA.FORMS}
    ident = {f: [e[2] for e in entries[f]] for f in FA.FORMS}
    carr = {f: [e[3] for e in entries[f]] for f in FA.FORMS}
    return VO.fit_hierarchical_vocab(
        blocks, mean, spread, identity_by_form=ident,
        carried_by_form=carr, n_coarse=VOCAB_N_COARSE,
        fine_per_coarse=VOCAB_FINE_PER_COARSE,
        subsample_cap=VOCAB_SUBSAMPLE_CAP)


def _nearest_atom_map(fold_atoms, deploy_atoms, mu, g):
    """fold atom_id -> nearest deployable atom_id (z-space)."""
    if not fold_atoms or not deploy_atoms:
        return {}
    mu = np.asarray(mu, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    Q = np.array([(np.asarray(a.center) - mu) / g for a in deploy_atoms])
    out = {}
    for a in fold_atoms:
        z = (np.asarray(a.center) - mu) / g
        d = np.sum((Q - z[None, :]) ** 2, axis=1)
        out[int(a.atom_id)] = int(deploy_atoms[int(np.argmin(d))].atom_id)
    return out


def _seal_blend_curve(curve):
    """Seal a blended curve with source/settings digests."""
    from dataclasses import replace as _dc_replace
    from pathlib import Path as _Path
    from contracts.digests import settings_digest, source_digest
    root = _Path(__file__).resolve().parents[1]
    prov = {
        "source_digest": source_digest(root, [
            "learned_atoms/v3_basis.py", "learned_atoms/fit_artifacts.py",
            "learned_atoms/vocab.py", "learned_atoms/metric.py",
            "scripts/build_atoms_fit.py"]),
        "settings_digest": settings_digest(),
    }
    try:
        from contracts.m70_digests import m70_code_digest
        prov["m70_code_digest"] = m70_code_digest()
    except Exception:
        pass
    merged = dict(curve.provenance or {})
    merged.update(prov)
    return _dc_replace(curve, provenance=merged)


def _maxdz(a, b, g):
    if not (a.valid and b.valid):
        return None
    idx = [j for j in range(len(a.vec)) if a.valid_mask[j] and b.valid_mask[j]]
    if not idx:
        return None
    va = np.asarray(a.vec, dtype=np.float64)[idx]
    vb = np.asarray(b.vec, dtype=np.float64)[idx]
    gv = np.asarray(g, dtype=np.float64)[idx]
    vals = np.abs((va - vb) / gv)
    return float(vals.max()) if np.all(np.isfinite(vals)) else None


def _apply_inner_oof_self_disc(fold_vocab, fold_entries, train_groups,
                               sessions, negs, rows, artifact, mean,
                               spread, cap=OOF_MAX_RECORDS_PER_FOLD):
    """[Audit fix] inner split-half OOF self_disc for a fold vocab.

    The fold vocab is fit on ``train_groups``; its atoms' self_disc
    is estimated from a deterministic inner split of those same
    groups (even groups fit an inner vocab, odd groups supply
    held-out pos/neg pairs whose overlaps -- mapped inner->fold by
    nearest atom -- form the OOB stats).  Without this, fold vocabs
    carry self_disc = 0.0, MixtureMetric alpha collapses to 0, and
    the blend curves are calibrated on d_raw while inference
    evaluates d_blend at alpha > 0.  Degenerate splits (<2 train
    groups or no inner pairs) return the vocab unchanged (honest
    zero-disc fold, surfaced in diagnostics by the caller)."""
    groups = sorted({g for g in train_groups if g is not None})
    if len(groups) < 2:
        return fold_vocab
    hold = {g for i, g in enumerate(groups) if i % 2 == 1}
    inner_entries = {f: [e for e in fold_entries[f]
                         if e[1] is None or e[1] not in hold]
                     for f in FA.FORMS}
    inner_vocab = _fit_vocab_from_entries(inner_entries, mean, spread)
    metric = ME.MixtureMetric(artifact, vocab=inner_vocab)
    map_fine = {f: _nearest_atom_map(
        inner_vocab.fine_atoms(f), fold_vocab.fine_atoms(f),
        mean[f], spread[f]) for f in FA.FORMS}
    map_coarse = {f: _nearest_atom_map(
        inner_vocab.coarse_atoms(f), fold_vocab.coarse_atoms(f),
        mean[f], spread[f]) for f in FA.FORMS}
    sparse = {f: {"fine": ([], []), "coarse": ([], [])}
              for f in FA.FORMS}

    def _collect(fa, fb, channels, label):
        for ch in (channels or ()):
            form = FA.select_form(ch, fa, fb)
            both = metric.compare_both_modes(ch, fa, fb)
            for md, lvl, mp in ((ME.MODE_FINE, "fine", map_fine),
                                (ME.MODE_COARSE, "coarse", map_coarse)):
                res = both.get(md)
                if res is None:
                    continue
                ov = (res.fine_overlap if lvl == "fine"
                      else res.coarse_overlap)
                mapped: Dict[int, float] = {}
                for aid, sval in ov.items():
                    did = mp[form].get(int(aid))
                    if did is not None:
                        mapped[did] = max(mapped.get(did, 0.0),
                                          float(sval))
                sparse[form][lvl][0 if label else 1].append(mapped)

    n_pairs = 0
    for (stem, i) in rows:
        if n_pairs >= int(cap):
            break
        recs, data = sessions[stem]
        r = recs[i]
        if r.get("instance_group") not in hold:
            continue
        fa, fb = _endpoints_of(data, r, None, recs)
        _collect(fa, fb, r.get("channels") or (), True)
        n_pairs += 1
        j = negs.get(stem, {}).get(i)
        if j is not None and \
                recs[j].get("instance_group") in hold:
            _fa2, fb2 = _endpoints_of(data, r, j, recs)
            _collect(fa, fb2, r.get("channels") or (), False)
    stats = {}
    for f in FA.FORMS:
        for lvl, atoms_fn in (("fine", fold_vocab.fine_atoms),
                              ("coarse", fold_vocab.coarse_atoms)):
            pos, neg = sparse[f][lvl]
            if not pos or not neg:
                continue
            for a in atoms_fn(f):
                aid = int(a.atom_id)
                stats[(f, lvl, aid)] = (
                    [dd.get(aid, 0.0) for dd in pos],
                    [dd.get(aid, 0.0) for dd in neg])
    if not stats:
        return fold_vocab
    return VO.apply_oob_self_disc(fold_vocab, stats)


def _crossfit_blend(artifact, mining_dir, stems, sessions, negs,
                    split_map, mean, spread, fit_identity_rows):
    """[Part 3] cross-fit L_c^blend by instance_group + deployable
    vocab refit on full labelled FIT (unlabelled FIT endpoints
    contribute view statistics only; carried endpoints excluded
    from members/support).  Returns (artifact, diagnostics)."""
    from dataclasses import replace as _dc_replace
    entries = {f: [] for f in FA.FORMS}
    for stem in stems:
        if split_map[stem] != "fit":
            continue
        recs, data = sessions[stem]
        carr = _carried_map(mining_dir, stem)
        seen = set()
        for r in recs:
            gid = r.get("instance_group")
            ident = bool(r.get("use_for_identity") and gid is not None)
            for (fr, x, y) in ((r["frame_a"], r["x_a"], r["y_a"]),
                               (r["frame_b"], r["x_b"], r["y_b"])):
                key = (int(fr), int(r["point_id"]), float(r["radius"]))
                if key in seen:
                    continue
                seen.add(key)
                forms = data.forms(fr, x, y, float(r["radius"]))
                is_carr = bool(carr.get(key, False))
                for f in FA.FORMS:
                    entries[f].append((forms[f], gid, ident, is_carr))
    deploy = _fit_vocab_from_entries(entries, mean, spread)
    groups = sorted({e[1] for f in FA.FORMS for e in entries[f]
                     if e[2] and e[1] is not None})
    diag: Dict[str, object] = {"groups": groups, "folds": {},
                               "blend_counts": {}, "note": ""}
    if len(groups) < 2:
        diag["note"] = ("cross-fit impossible: <2 labelled "
                        "instance_groups in FIT; blend curves abstain")
        return _dc_replace(artifact, vocab=deploy.to_dict()), diag
    K = 3 if len(groups) >= 3 else len(groups)
    fold_of = VO.crossfit_fold_of_group(groups, K=K)
    diag["folds"] = dict(fold_of)
    oof = {f: {md: {"pos_d": [], "neg_d": [], "pos_o": [], "neg_o": []}
               for md in ME.MODES} for f in FA.FORMS}
    raw_lists = {f: ([], []) for f in FA.FORMS}
    diag_pairs = {f: [] for f in FA.FORMS}
    fine_sparse = {f: [] for f in FA.FORMS}
    coarse_sparse = {f: [] for f in FA.FORMS}
    held_by_fold: Dict[int, List[Tuple[str, int]]] = {}
    for (stem, i) in fit_identity_rows:
        r = sessions[stem][0][i]
        fo = VO.pair_oof_fold(r.get("instance_group"),
                              r.get("instance_group"), fold_of)
        if fo is not None:
            held_by_fold.setdefault(int(fo), []).append((stem, i))
    for fold in sorted(held_by_fold):
        train_groups = {g for g, ff in fold_of.items() if int(ff) != fold}
        fold_entries = {f: [e for e in entries[f]
                            if e[1] is None or e[1] in train_groups]
                        for f in FA.FORMS}
        fold_vocab = _fit_vocab_from_entries(fold_entries, mean, spread)
        # [Audit fix] fold self_disc via inner split-half OOF so
        # OOF blend distances are calibrated at alpha > 0.
        fold_vocab = _apply_inner_oof_self_disc(
            fold_vocab, fold_entries, train_groups, sessions, negs,
            fit_identity_rows, artifact, mean, spread)
        diag.setdefault("fold_mean_self_disc_fine", {})[fold] = (
            float(np.mean([a.self_disc
                           for f in FA.FORMS
                           for a in fold_vocab.fine_atoms(f)]))
            if any(fold_vocab.fine_atoms(f) for f in FA.FORMS) else None)
        metric = ME.MixtureMetric(artifact, vocab=fold_vocab)
        map_fine = {f: _nearest_atom_map(
            fold_vocab.fine_atoms(f), deploy.fine_atoms(f),
            mean[f], spread[f]) for f in FA.FORMS}
        map_coarse = {f: _nearest_atom_map(
            fold_vocab.coarse_atoms(f), deploy.coarse_atoms(f),
            mean[f], spread[f]) for f in FA.FORMS}
        rows = held_by_fold[fold]
        if len(rows) > OOF_MAX_RECORDS_PER_FOLD:
            pick = np.unique(np.linspace(
                0, len(rows) - 1, OOF_MAX_RECORDS_PER_FOLD)
                .round().astype(int))
            rows = [rows[int(t)] for t in pick]

        def _handle(fa, fb, pos_list, label, oa, ob,
                    _metric=metric, _mf=map_fine, _mc=map_coarse,
                    _fold=fold):
            for ch in (pos_list or ()):
                form = FA.select_form(ch, fa, fb)
                both = _metric.compare_both_modes(ch, fa, fb)
                for md in ME.MODES:
                    res = both[md]
                    slot = "pos_d" if label else "neg_d"
                    slot_o = "pos_o" if label else "neg_o"
                    oof[form][md][slot].append(
                        None if res is None else float(res.d_blend))
                    oof[form][md][slot_o].append((oa, ob))
                rc = both[ME.MODE_COARSE]
                rf = both[ME.MODE_FINE]
                if rc is not None:
                    raw_lists[form][0 if label else 1].append(
                        float(rc.d_raw))
                    diag_pairs[form].append((
                        bool(label), float(rc.d_raw), float(rc.sim_cal),
                        _maxdz(fa[form], fb[form], spread[form])))
                if rf is not None:
                    sparse: Dict[int, float] = {}
                    for fid, sval in rf.fine_overlap.items():
                        did = _mf[form].get(int(fid))
                        if did is not None:
                            sparse[did] = max(sparse.get(did, 0.0),
                                              float(sval))
                    fine_sparse[form].append((bool(label), sparse))
                    if rf.fine_top_a is not None and rf.fine_top_b is not None:
                        da = _mf[form].get(int(rf.fine_top_a))
                        db = _mf[form].get(int(rf.fine_top_b))
                        if da is not None and db is not None and da != db:
                            pa = deploy.get(form, "fine", da)
                            pb = deploy.get(form, "fine", db)
                            if pa is not None and pb is not None \
                                    and pa.parent_id == pb.parent_id:
                                cs: Dict[int, float] = {}
                                for cid, sval in rf.coarse_overlap.items():
                                    did = _mc[form].get(int(cid))
                                    if did is not None:
                                        cs[did] = max(cs.get(did, 0.0),
                                                      float(sval))
                                coarse_sparse[form].append(
                                    (bool(label), cs))

        for (stem, i) in rows:
            recs, data = sessions[stem]
            r = recs[i]
            fa, fb = _endpoints_of(data, r, None, recs)
            _handle(fa, fb, r.get("channels") or (), True,
                    _obj(stem, r["point_id"]), _obj(stem, r["point_id"]))
            j = negs[stem].get(i)
            if j is not None and VO.pair_oof_fold(
                    r.get("instance_group"),
                    recs[j].get("instance_group"), fold_of) == fold:
                fa2, fb2 = _endpoints_of(data, r, j, recs)
                _handle(fa2, fb2, r.get("channels") or (), False,
                        _obj(stem, r["point_id"]),
                        _obj(stem, recs[j]["point_id"]))
    bc: Dict[str, object] = {}
    bf: Dict[str, object] = {}
    for f in FA.FORMS:
        for md, tab in ((ME.MODE_COARSE, bc), (ME.MODE_FINE, bf)):
            d = oof[f][md]
            curve = FA.fit_blend_form_curve(
                f, d["pos_d"], d["pos_o"], d["neg_d"], d["neg_o"],
                float(artifact.temperature_v3[f]), md)
            tab[f] = _seal_blend_curve(curve) if curve is not None else None
            diag["blend_counts"]["%s/%s" % (f, md)] = {
                "n_pos_nonnull": sum(1 for x in d["pos_d"] if x is not None),
                "n_neg_nonnull": sum(1 for x in d["neg_d"] if x is not None),
                "fitted": bool(curve is not None)}
    stats = {}
    for level, sparse_by_form, atoms_fn in (
            ("fine", fine_sparse, deploy.fine_atoms),
            ("coarse", coarse_sparse, deploy.coarse_atoms)):
        for f in FA.FORMS:
            pairs = sparse_by_form[f]
            pos = [dd for lab, dd in pairs if lab]
            neg = [dd for lab, dd in pairs if not lab]
            for a in atoms_fn(f):
                stats[(f, level, int(a.atom_id))] = (
                    [dd.get(int(a.atom_id), 0.0) for dd in pos],
                    [dd.get(int(a.atom_id), 0.0) for dd in neg])
    deploy2 = VO.apply_oob_self_disc(deploy, stats)
    diag["raw_auc"] = {
        f: VO.auc_score([-x for x in raw_lists[f][0]],
                        [-x for x in raw_lists[f][1]]) for f in FA.FORMS}
    def _mean_disc(atoms):
        return float(np.mean([a.self_disc for a in atoms])) if atoms else None
    diag["mean_self_disc_fine"] = {
        f: _mean_disc(deploy2.fine_atoms(f)) for f in FA.FORMS}
    diag["mean_self_disc_coarse"] = {
        f: _mean_disc(deploy2.coarse_atoms(f)) for f in FA.FORMS}
    drift: Dict[str, object] = {}
    delta: Dict[str, object] = {}
    for f in FA.FORMS:
        T = float(artifact.temperature_v3[f])
        raw_curve = artifact.curves_raw.get(f)
        vals: List[float] = []
        big_llrs: List[float] = []
        n_big = 0
        for (label, d_raw, sim_c, maxdz) in diag_pairs[f]:
            llrb = bc[f].score(sim_c) if bc.get(f) is not None else None
            if llrb is not None and raw_curve is not None:
                vals.append(abs(float(llrb) - float(raw_curve.score(
                    FA.sim_cal(d_raw, T)))))
            if maxdz is not None and maxdz >= 2.0:
                n_big += 1
                if llrb is not None:
                    big_llrs.append(float(llrb))
        drift[f] = float(np.mean(vals)) if vals else None
        delta[f] = {
            "n": int(n_big),
            "frac": (n_big / len(diag_pairs[f])
                     if diag_pairs[f] else None),
            "mean_llr_blend_coarse": (
                float(np.mean(big_llrs)) if big_llrs else None)}
    diag["calibration_drift"] = drift
    diag["delta_ge_2"] = delta
    return _dc_replace(artifact, curves_blend_coarse=bc,
                       curves_blend_fine=bf,
                       vocab=deploy2.to_dict()), diag


def _c0_gate_report(artifact, stems, sessions, negs, split_map):
    """[Part 3] C0 dev gate: coarse-only (uniform weights, no Parts)
    vs B (raw) on DEV - own-curve (Lblend vs Lraw), shared-curve
    (Lblend sim_cal through Lraw), plus fine mode.  Honest label:
    UNDERPOWERED/EXPLORATORY unless >= 8 dev groups AND >= 1000 dev
    negatives are actually present."""
    vocab = (VO.HierarchicalVocab.from_dict(artifact.vocab)
             if artifact.vocab else None)
    metric = ME.MixtureMetric(artifact, vocab=vocab)
    arms = ("B_raw_own", "C0_coarse_own", "C0_coarse_shared", "C0_fine")
    chans = ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT")
    per = {arm: {ch: {"pos": [], "neg": [], "postie": [], "negtie": [],
                      "tot_p": 0, "tot_n": 0}
                 for ch in chans} for arm in arms}
    combo = {arm: {"pos": [], "neg": [], "postie": [], "negtie": []}
             for arm in arms}
    groups = set()
    tot_pos_records = 0
    tot_neg_records = 0
    for stem in stems:
        if split_map[stem] != "dev":
            continue
        recs, data = sessions[stem]
        for i, r in enumerate(recs):
            if not r.get("use_for_identity"):
                continue
            if r.get("instance_group") is not None:
                groups.add(str(r["instance_group"]))
            tot_pos_records += 1
            vals = {arm: {"p": [], "pt": [], "n": [], "nt": []}
                    for arm in arms}

            def _handle(fa, fb, label, _vals=vals, _r=r):
                for ch in (_r.get("channels") or ()):
                    s2 = artifact.score2(ch, fa, fb)
                    both = metric.compare_both_modes(ch, fa, fb)
                    rc = both[ME.MODE_COARSE]
                    rf = both[ME.MODE_FINE]
                    raw_c = (artifact.curves_raw.get(rc.form)
                             if rc is not None else None)
                    vals_arm = {
                        "B_raw_own": s2,
                        "C0_coarse_own": (
                            (float(rc.llr), float(rc.tie))
                            if rc is not None and rc.llr is not None
                            else None),
                        "C0_coarse_shared": (
                            (float(raw_c.score(rc.sim_cal)), float(rc.tie))
                            if rc is not None and raw_c is not None
                            else None),
                        "C0_fine": (
                            (float(rf.llr), float(rf.tie))
                            if rf is not None and rf.llr is not None
                            else None),
                    }
                    for arm, v in vals_arm.items():
                        cell = per[arm][ch]
                        cell["tot_p" if label else "tot_n"] += 1
                        if v is not None:
                            cell["pos" if label else "neg"].append(v[0])
                            cell["postie" if label else "negtie"].append(v[1])
                            _vals[arm]["p" if label else "n"].append(v[0])
                            _vals[arm]["pt" if label else "nt"].append(v[1])

            fa, fb = _endpoints_of(data, r, None, recs)
            _handle(fa, fb, True)
            j = negs[stem].get(i)
            if j is not None:
                tot_neg_records += 1
                fa2, fb2 = _endpoints_of(data, r, j, recs)
                _handle(fa2, fb2, False)
            for arm in arms:
                v = vals[arm]
                if v["p"]:
                    combo[arm]["pos"].append(float(np.mean(v["p"])))
                    combo[arm]["postie"].append(float(np.mean(v["pt"])))
                if v["n"]:
                    combo[arm]["neg"].append(float(np.mean(v["n"])))
                    combo[arm]["negtie"].append(float(np.mean(v["nt"])))

    def _entry(pos, neg, postie, negtie, tot_p):
        if not pos or not neg:
            return {"tpr": None, "coverage": None, "all_tpr": None,
                    "n_pos_scored": len(pos), "n_neg_scored": len(neg)}
        cov = len(pos) / tot_p if tot_p else None
        tpr = FA.tpr_at_fpr(pos, neg, pos_tie=postie, neg_tie=negtie)
        return {"tpr": float(tpr), "coverage": cov,
                "all_tpr": (float(tpr * cov) if cov is not None else None),
                "n_pos_scored": len(pos), "n_neg_scored": len(neg)}

    per_out: Dict[str, object] = {}
    for arm in arms:
        per_out[arm] = {}
        for ch in chans:
            c = per[arm][ch]
            e = _entry(c["pos"], c["neg"], c["postie"], c["negtie"],
                       c["tot_p"])
            e["n_pos_total"] = int(c["tot_p"])
            e["n_neg_total"] = int(c["tot_n"])
            per_out[arm][ch] = e
    combo_out: Dict[str, object] = {}
    for arm in arms:
        c = combo[arm]
        combo_out[arm] = _entry(c["pos"], c["neg"], c["postie"],
                                c["negtie"], tot_pos_records)
    b_all = combo_out["B_raw_own"]["all_tpr"]
    c_all = combo_out["C0_coarse_own"]["all_tpr"]
    if len(groups) < 8 or tot_neg_records < 1000:
        label = ("UNDERPOWERED/EXPLORATORY (n_dev_groups=%d, "
                 "n_dev_neg=%d)" % (len(groups), tot_neg_records))
    elif b_all is None or c_all is None:
        label = "UNDERPOWERED/EXPLORATORY (no scored dev pairs)"
    else:
        label = "PASS" if c_all >= b_all else "FAIL"
    return {"label": label, "arms": list(arms),
            "n_dev_groups": int(len(groups)),
            "dev_groups": sorted(groups),
            "n_dev_negatives": int(tot_neg_records),
            "n_dev_pos_records": int(tot_pos_records),
            "per_channel": per_out, "combo": combo_out,
            "criterion": "C0 coarse own-curve combo all-TPR >= B "
                         "raw own-curve combo all-TPR (uniform)"}


def _evaluate_dev(artifact, stems, sessions, negs, split_map) -> None:
    """DEV diagnostics for the fitted atoms artifact (Arm B only).

    [Part 3] Arm A (v2 placemap calibration) comparison deleted with
    the v2 descriptor; the B>=A floor verdict went with it.  Per-channel
    coverage/TPR and the raw-distance diagnostic are unchanged."""
    dev_rows = [(stem, i) for stem in stems if split_map[stem] == "dev"
                for i, r in enumerate(sessions[stem][0])
                if r.get("use_for_identity")]
    print("\nDEV evaluation (atoms v3 basis, L_c^raw):")
    print("  abstained pairs are excluded from scored lists; coverage "
          "= scored/total positives")
    if not dev_rows:
        print("  (no dev pairs)")
        return
    print("  %-9s %6s %6s | %-18s | %-22s | %s"
          % ("channel", "npos", "nneg", "cov/TPR", "raw covTPR (all)", "floor"))
    for ch in ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT"):
        sb, nb = [], []
        sb_tie, nb_tie = [], []
        # raw (pre-curve) diagnostic PER FORM over the curve-eligible
        # subset, scores normalized by T_c so pooling across forms
        # (BOUNDARY-full vs -collapsed) is scale-aligned.
        raw_p: Dict[str, list] = {}
        raw_n: Dict[str, list] = {}
        raw_tot_p: Dict[str, int] = {}
        raw_tot_n: Dict[str, int] = {}
        tot_p = tot_n = 0
        for (stem, i) in dev_rows:
            recs, data = sessions[stem]
            r = recs[i]
            if ch not in (r.get("channels") or ()):
                continue
            fa, fb = _endpoints_of(data, r, None, recs)
            _frm, _d = artifact.form_distance(ch, fa, fb)
            raw_tot_p[_frm] = raw_tot_p.get(_frm, 0) + 1
            if _d is not None and artifact.curves_raw.get(_frm) is not None:
                raw_p.setdefault(_frm, []).append(
                    -float(_d) / artifact.temperature_v3[_frm])
            tot_p += 1
            #: [1C.1] score2: calibrated LLR + raw tie-break so
            #: top-bin ties cannot zero the post-curve TPR.
            _s2 = artifact.score2(ch, fa, fb)
            if _s2 is not None:
                sb.append(_s2[0])
                sb_tie.append(_s2[1])
            j = negs[stem].get(i)
            if j is not None:
                tot_n += 1
                fa2, fb2 = _endpoints_of(data, r, j, recs)
                _s22 = artifact.score2(ch, fa2, fb2)
                if _s22 is not None:
                    nb.append(_s22[0])
                    nb_tie.append(_s22[1])
                _frm2, _d2 = artifact.form_distance(ch, fa2, fb2)
                raw_tot_n[_frm2] = raw_tot_n.get(_frm2, 0) + 1
                if _d2 is not None and artifact.curves_raw.get(_frm2) is not None:
                    raw_n.setdefault(_frm2, []).append(
                        -float(_d2) / artifact.temperature_v3[_frm2])
        if tot_p == 0 or tot_n == 0:
            print("  %-9s  no dev pairs" % ch)
            continue
        cov_b = len(sb) / tot_p
        tpr_b = FA.tpr_at_fpr(sb, nb, pos_tie=sb_tie, neg_tie=nb_tie)
        all_b = tpr_b * cov_b          # all-pair recall (abstain=miss)
        _rp_all = [v for vs in raw_p.values() for v in vs]
        _rn_all = [v for vs in raw_n.values() for v in vs]
        tpr_raw = FA.tpr_at_fpr(_rp_all, _rn_all) \
            if _rp_all and _rn_all else float("nan")
        _raw_tot_p_all = sum(raw_tot_p.values()) or 1
        all_raw = tpr_raw * (len(_rp_all) / _raw_tot_p_all) \
            if _rp_all and _rn_all else float("nan")
        def _per_form_lines():
            out = []
            for _f in sorted(raw_tot_p):
                _ps, _ns = raw_p.get(_f, []), raw_n.get(_f, [])
                _cov = len(_ps) / max(1, raw_tot_p[_f])
                _t = FA.tpr_at_fpr(_ps, _ns) if _ps and _ns else float("nan")
                out.append("%s cov %.3f covTPR %.4f allTPR %.4f"
                           % (_f, _cov, _t, _t * _cov))
            return " | ".join(out)
        print("  %-9s %6d %6d | %.3f/%-12.4f | %.4f (all %.4f)      "
              "| ArmB only" % (ch, tot_p, tot_n, cov_b, tpr_b,
                               tpr_raw, all_raw))
        if len(raw_tot_p) > 1:
            print("    raw-per-form: %s [ArmB all-pair %.4f]"
                  % (_per_form_lines(), all_b))



def _variant_transforms(T):
    """[2.5b-a] the three curve-input transforms under comparison:
    production sim_cal, d-space (-d/T), sim_inv (exp(-d/T))."""
    return {
        "sim_cal": lambda d: FA.sim_cal(d, T),
        "dspace": lambda d: -float(d) / T,
        "sim_inv": lambda d: FA.sim_inv(d, T),
    }


def _fit_variant_curve(form, d_pos, o_pos, d_neg, o_neg, xf):
    """fit_evidence on transformed distances (mirrors
    FA.fit_form_curve guards); None when a class is below
    MIN_PAIRS_PER_CURVE or the calibrator returns neutral."""
    import math as _math
    from similarity_scoring.calibration import fit_evidence as _fe
    vp = [(xf(d), o) for d, o in zip(d_pos, o_pos)
          if d is not None and _math.isfinite(float(d))]
    vn = [(xf(d), o) for d, o in zip(d_neg, o_neg)
          if d is not None and _math.isfinite(float(d))]
    if len(vp) < FA.MIN_PAIRS_PER_CURVE or len(vn) < FA.MIN_PAIRS_PER_CURVE:
        return None
    curve = _fe([v for v, _ in vp + vn],
                [True] * len(vp) + [False] * len(vn),
                [o for _, o in vp + vn], [o for _, o in vp + vn],
                form, FA.RELATION_RAW)
    if int(sum(curve.n_same)) == 0 and int(sum(curve.n_cross)) == 0:
        return None
    return curve


def _split_form_lists(artifact, stems, sessions, negs, split_map, split):
    """Per-form scored distance lists + totals and per-channel
    score2 lists for one split (production selection via
    artifact.form_distance; raw lists gated on the production
    curve exactly like _evaluate_dev)."""
    per_form = {f: ([], []) for f in FA.FORMS}
    per_form_tot = {f: [0, 0] for f in FA.FORMS}
    per_chan = {c: ([], [], [], [])
                for c in ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT")}
    per_chan_tot = {c: [0, 0] for c in per_chan}
    for stem in stems:
        if split_map[stem] != split:
            continue
        recs, data = sessions[stem]
        for i, r in enumerate(recs):
            if not r.get("use_for_identity"):
                continue
            for ch in (r.get("channels") or ()):
                fa, fb = _endpoints_of(data, r, None, recs)
                form, d = artifact.form_distance(ch, fa, fb)
                per_form_tot[form][0] += 1
                per_chan_tot[ch][0] += 1
                if d is not None and artifact.curves_raw.get(form) is not None:
                    per_form[form][0].append(float(d))
                _s2 = artifact.score2(ch, fa, fb)
                if _s2 is not None:
                    per_chan[ch][0].append(_s2[0])
                    per_chan[ch][2].append(_s2[1])
                j = negs[stem].get(i)
                if j is not None:
                    fa2, fb2 = _endpoints_of(data, r, j, recs)
                    form2, d2 = artifact.form_distance(ch, fa2, fb2)
                    per_form_tot[form2][1] += 1
                    per_chan_tot[ch][1] += 1
                    if d2 is not None \
                            and artifact.curves_raw.get(form2) is not None:
                        per_form[form2][1].append(float(d2))
                    _s22 = artifact.score2(ch, fa2, fb2)
                    if _s22 is not None:
                        per_chan[ch][1].append(_s22[0])
                        per_chan[ch][3].append(_s22[1])
    return per_form, per_form_tot, per_chan, per_chan_tot


def _full_report(artifact, stems, sessions, negs, split_map,
                 d_pos_fit, o_pos, d_neg_fit, o_neg,
                 blend_diag=None, c0_gate=None):
    """[2.5b] structured full-mode report: per-form raw/post-curve
    TPR@1%FPR for the three curve variants on dev+test, production
    per-channel score2 lines, and raw-floor GO/STOP verdicts."""
    report = {
        "mode": "full",
        "schema": FA.SCHEMA,
        "basis_version": artifact.basis_version,
        "split_map": dict(split_map),
        "counts": artifact.counts,
        "temperature_v3": {f: float(artifact.temperature_v3[f])
                           for f in FA.FORMS},
        "kernel_temperature": {f: float(artifact.kernel_temperature[f])
                               for f in FA.FORMS},
        "report_floor_tpr": FA.REPORT_FLOOR_TPR,
        "blend_diagnostics": blend_diag or {},
        "c0_gate": c0_gate,
        "variants": {},
        "production": {},
        "verdicts": {},
        "tier_agreement": {
            "ablated": False,
            "reason": ("measurement-only blocks "
                       "(v3_basis.MultiScaleV3.tier_agreement) carry "
                       "no registered FORM_DIMS/schema entries and "
                       "mining records carry a single radius per "
                       "endpoint; wiring needs a basis-dim change + "
                       "multi-tier extraction (Step 2.3 candidate), "
                       "and the raw-failing forms (BOUNDARY-"
                       "collapsed/LAYOUT-ax) are not among its "
                       "pair-forms"),
        },
    }
    var_curves = {}
    for f in FA.FORMS:
        var_curves[f] = {}
        for name, xf in _variant_transforms(
                float(artifact.temperature_v3[f])).items():
            var_curves[f][name] = _fit_variant_curve(
                f, d_pos_fit[f], o_pos[f], d_neg_fit[f], o_neg[f], xf)
    for split in ("dev", "test"):
        per_form, per_form_tot, per_chan, per_chan_tot = \
            _split_form_lists(artifact, stems, sessions, negs,
                              split_map, split)
        rep_split = {}
        for f in FA.FORMS:
            T = float(artifact.temperature_v3[f])
            dp, dn = per_form[f]
            tp, tn = per_form_tot[f]
            entry = {"n_pos_total": tp, "n_neg_total": tn,
                     "coverage": (len(dp) / tp if tp else None)}
            if dp and dn:
                raw_p = [-d / T for d in dp]
                raw_n = [-d / T for d in dn]
                entry["raw_tpr"] = FA.tpr_at_fpr(raw_p, raw_n)
                entry["variants"] = {}
                for name, xf in _variant_transforms(T).items():
                    curve = var_curves[f][name]
                    if curve is None:
                        entry["variants"][name] = None
                        continue
                    sp = [float(curve.score(xf(d))) for d in dp]
                    sn = [float(curve.score(xf(d))) for d in dn]
                    entry["variants"][name] = {
                        "bins": len(curve.edges) - 1,
                        "post_score_only": FA.tpr_at_fpr(sp, sn),
                        "post_tiebroken": FA.tpr_at_fpr(
                            sp, sn, pos_tie=raw_p, neg_tie=raw_n),
                    }
            rep_split[f] = entry
        report["variants"][split] = rep_split
        prod = {}
        for ch in ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT"):
            sb, nb, sbt, nbt = per_chan[ch]
            tp, tn = per_chan_tot[ch]
            if tp and tn and sb and nb:
                cov = len(sb) / tp
                tpr = FA.tpr_at_fpr(sb, nb, pos_tie=sbt, neg_tie=nbt)
                prod[ch] = {"coverage": cov, "tpr": tpr,
                            "all_tpr": tpr * cov,
                            "n_pos": tp, "n_neg": tn}
            else:
                prod[ch] = {"coverage": None, "tpr": None,
                            "all_tpr": None, "n_pos": tp, "n_neg": tn}
        report["production"][split] = prod
    for f in FA.FORMS:
        rd = report["variants"]["dev"][f].get("raw_tpr")
        rt = report["variants"]["test"][f].get("raw_tpr")
        ok = (rd is not None and rt is not None
              and rd >= FA.REPORT_FLOOR_TPR
              and rt >= FA.REPORT_FLOOR_TPR)
        report["verdicts"][f] = "GO" if ok else "STOP"
    return report


def _print_full_report(report):
    print("\nFULL (2.5b) report: raw / post-curve TPR@1%FPR per form")
    print("  (post = score-only/tie-broken; floor raw >= %.2f on "
          "dev AND test)" % report["report_floor_tpr"])
    for split in ("dev", "test"):
        print("  [%s]" % split)
        for f in FA.FORMS:
            e = report["variants"][split][f]
            if "raw_tpr" not in e:
                print("  %-18s no scored pairs" % f)
                continue
            parts = []
            for name in ("sim_cal", "dspace", "sim_inv"):
                v = e["variants"].get(name)
                parts.append("%s ABSTAIN" % name if v is None else
                             "%s %.4f/%.4f" % (name,
                                               v["post_score_only"],
                                               v["post_tiebroken"]))
            print("  %-18s cov=%.3f raw=%.4f | %s | %s" % (
                f, e["coverage"] or 0.0, e["raw_tpr"],
                " | ".join(parts), report["verdicts"][f]))
        for ch, p in report["production"][split].items():
            if p["tpr"] is None:
                print("  prod %-9s no scored pairs" % ch)
            else:
                print("  prod %-9s cov=%.3f TPR=%.4f all=%.4f"
                      % (ch, p["coverage"], p["tpr"], p["all_tpr"]))
    _bd = report.get("blend_diagnostics") or {}
    if _bd:
        print("\nBLEND (Part 3 cross-fit by instance_group):")
        if _bd.get("note"):
            print("  note: %s" % _bd["note"])
        print("  groups: %s folds: %s" % (_bd.get("groups"),
                                         _bd.get("folds")))
        for _k in sorted(_bd.get("blend_counts") or {}):
            _c = _bd["blend_counts"][_k]
            print("  %-28s pos_nonnull=%-7d neg_nonnull=%-7d fitted=%s"
                  % (_k, _c["n_pos_nonnull"], _c["n_neg_nonnull"],
                     _c["fitted"]))
        for _f in FA.FORMS:
            print("  %-18s rawAUC=%s drift=%s delta>=2=%s "
                  "meanSelfDiscFine=%s"
                  % (_f,
                     ("%.4f" % _bd["raw_auc"][_f]
                      if _bd.get("raw_auc", {}).get(_f) is not None
                      else "None"),
                     ("%.4f" % _bd["calibration_drift"][_f]
                      if _bd.get("calibration_drift", {}).get(_f) is not None
                      else "None"),
                     _bd.get("delta_ge_2", {}).get(_f),
                     _bd.get("mean_self_disc_fine", {}).get(_f)))
    _c0 = report.get("c0_gate")
    if _c0:
        print("\nC0 DEV GATE (Part 3): %s" % _c0["label"])
        print("  criterion: %s" % _c0.get("criterion"))
        for _arm in _c0["arms"]:
            _e = _c0["combo"][_arm]
            if _e["tpr"] is None:
                print("  combo %-18s no scored pairs" % _arm)
            else:
                print("  combo %-18s cov=%.3f TPR=%.4f all=%.4f "
                      "(npos %d/%d)"
                      % (_arm, _e["coverage"], _e["tpr"], _e["all_tpr"],
                         _e["n_pos_scored"], _c0["n_dev_pos_records"]))
            for _ch, _ce in sorted(_c0["per_channel"][_arm].items()):
                if _ce["tpr"] is not None:
                    print("    %-9s cov=%.3f TPR=%.4f all=%.4f"
                          % (_ch, _ce["coverage"], _ce["tpr"],
                             _ce["all_tpr"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mining", required=True,
                    help="directory holding STEM_pairs.jsonl files")
    ap.add_argument("--video", action="append", default=[],
                    metavar="STEM=PATH",
                    help="video for a stem (repeatable; default STEM.mov)")
    ap.add_argument("--out", default=None,
                    help="artifact JSON path (default: <mining>/atoms_fit_raw.json)")
    ap.add_argument("--smoke", action="append", default=[],
                    help="stem treated as smoke clip (never test)")
    ap.add_argument("--seed", type=int, default=20261223)
    mode = ap.add_mutually_exclusive_group()
    ap.add_argument("--split-override", action="append", default=[],
                    metavar="STEM=SPLIT",
                    help="pin a session's split (repeatable; rebalance "
                         "hash assignment, e.g. --split-override cat3=fit)")
    mode.add_argument("--raw-only", action="store_true",
                      help="Part 2.5a raw curves (default)")
    mode.add_argument("--full", action="store_true",
                      help="Part 2.5b full mode: production fit + "
                           "curve-variant report + TEST eval + "
                           "floor verdicts (JSON via --report)")
    ap.add_argument("--report", default=None,
                    help="full-mode report JSON path (default: "
                         "<out>.report.json)")
    ap.add_argument("--endpoint-cache", default=None,
                    help="optional endpoint extraction cache dir "
                         "(memoization only; default off)")
    args = ap.parse_args(argv)
    videos: Dict[str, str] = {}
    for item in args.video:
        if "=" not in item:
            ap.error("--video expects STEM=PATH, got %r" % item)
        k, v = item.split("=", 1)
        videos[k.strip()] = v.strip()
    if not videos:
        ap.error("at least one --video STEM=PATH is required")
    if args.out:
        out = args.out
    elif args.full:
        out = os.path.join(args.mining, "atoms_fit_full.json")
    else:
        out = os.path.join(args.mining, "atoms_fit_raw.json")
    report_path = None
    if args.full:
        report_path = args.report or (
            os.path.splitext(out)[0] + ".report.json")
    build(args.mining, videos, list(args.smoke or ()), args.seed, out,
          split_overrides=list(args.split_override or ()),
          cache_dir=args.endpoint_cache, full=bool(args.full),
          report_path=report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
