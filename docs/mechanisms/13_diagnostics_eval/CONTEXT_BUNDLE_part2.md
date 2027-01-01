### `scripts/build_atoms_fit.py:1-1302`

```python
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

```

### `scripts/build_wiring_bundles.py:1-537`

```python
#!/usr/bin/env python3
"""[Stage 1] Build self-contained audit bundles for docs/mechanisms/.

Pure-Python AST tooling (no imports of repo code, so it runs on a
bare clone).  Reads docs/mechanisms/manifest.json (folder -> owned
files + line-range slices + allowlist) and generates, per folder:

  CONTEXT_BUNDLE.md            (or _part1/_part2... when > ~115 KB,
                                part1 carries the table of contents)
  ATTACH_LIST.txt

Bundle contents: stamped header (git SHA + HEAD commit date),
owned files verbatim (or declared slices), 1-hop external symbols
referenced by owned code (verbatim, path:start-end), external
caller snippets from importing files, and a pin-test index.

CLI:
  (default)   regenerate all bundles + attach lists (LF, deterministic)
  --check     exit 1 if any bundle/attach list is missing or stale
  --export NN_name --out DIR
              copy owned files/slices, WIRING.md, CONTEXT_BUNDLE*.md
              and pin tests into DIR (repo-relative layout)
"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MECH = ROOT / "docs" / "mechanisms"
MANIFEST_PATH = MECH / "manifest.json"
MAX_PART_BYTES = 115_000
SNIPPET_CTX = 14
MAX_SNIPPETS_PER_FOLDER = 70


# ---------------------------------------------------------------- git
def git_head():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True,
                             timeout=20).stdout.strip() or "unknown"
        date = subprocess.run(["git", "log", "-1", "--format=%cs"],
                              cwd=ROOT, capture_output=True, text=True,
                              timeout=20).stdout.strip() or "unknown"
        return sha, date
    except Exception:
        return "unknown", "unknown"


# ---------------------------------------------------------------- repo index
def live_py_files():
    out = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT,
                         capture_output=True, text=True,
                         timeout=30).stdout.split()
    files = {p for p in out if not p.startswith("tests/")}
    # This builder (and its manifest) may be untracked on first run;
    # index everything the manifest/tests reference from disk too.
    try:
        man = json.loads((ROOT / "docs" / "mechanisms" / "manifest.json")
                         .read_text(encoding="utf-8"))
        for spec in man["folders"].values():
            files.update(spec["files"])
    except (OSError, ValueError, KeyError):
        pass
    files.add("scripts/build_wiring_bundles.py")
    return sorted(files)


class SrcFile:
    """Parsed repo file: lines + top-level symbol index + imports."""

    def __init__(self, rel):
        self.rel = rel
        self.path = ROOT / rel
        self.text = self.path.read_text(encoding="utf-8", errors="replace")
        self.lines = self.text.splitlines()
        self.n_lines = len(self.lines)
        try:
            self.tree = ast.parse(self.text)
        except SyntaxError:
            self.tree = None
        self.symbols = {}   # name -> (start, end, kind)
        self.imports = []   # (resolved_rel_or_None, module_dotted, [names], level)
        if self.tree is not None:
            for node in self.tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.symbols[node.name] = (node.lineno,
                                               node.end_lineno, "def")
                elif isinstance(node, ast.ClassDef):
                    self.symbols[node.name] = (node.lineno,
                                               node.end_lineno, "class")
                elif isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            self.symbols[t.id] = (node.lineno,
                                                  node.end_lineno, "const")
                elif isinstance(node, ast.AnnAssign) \
                        and isinstance(node.target, ast.Name):
                    end = node.end_lineno or node.lineno
                    self.symbols[node.target.id] = (node.lineno, end,
                                                    "const")
            for node in ast.walk(self.tree):
                if isinstance(node, ast.ImportFrom):
                    self.imports.append((node.module or "", node.level,
                                         [a.name for a in node.names]))
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        self.imports.append((a.name, 0, []))

    def extract(self, start, end):
        return "\n".join(self.lines[start - 1:end])


def resolve_module(from_rel, module, level, index):
    """Resolve an import in file `from_rel` to a repo-relative .py path."""
    if level:
        parts = Path(from_rel).parent.parts
        base = parts[:len(parts) - level + 1] if level <= len(parts) \
            else ()
        cands = ["/".join(base + tuple(module.split(".")))] if module \
            else ["/".join(base)]
    else:
        cands = [module.replace(".", "/")]
    for c in cands:
        for cand in (c + ".py", c + "/__init__.py"):
            if cand in index:
                return cand
    return None


class Repo:
    def __init__(self):
        self.files = {}
        for rel in live_py_files():
            try:
                self.files[rel] = SrcFile(rel)
            except FileNotFoundError:
                pass
        self.tests = {}
        for rel in sorted((ROOT / "tests").rglob("*.py")):
            r = rel.relative_to(ROOT).as_posix()
            self.tests[r] = SrcFile(r)

    def importers_of(self, target_rel):
        """Files (live) that import from target_rel's module."""
        out = []
        for rel, sf in self.files.items():
            if rel == target_rel:
                continue
            for (mod, level, _names) in sf.imports:
                if resolve_module(rel, mod, level, self.files) == target_rel:
                    out.append(rel)
                    break
        return sorted(out)


# ---------------------------------------------------------------- manifest
def load_manifest():
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def unassigned(manifest, repo):
    owned = set()
    for spec in manifest["folders"].values():
        owned.update(spec.get("files", []))
    allow = set(manifest.get("allowlist", {}))
    return sorted(set(repo.files) - owned - allow)


def folder_of(manifest, rel):
    for name, spec in manifest["folders"].items():
        if rel in spec.get("files", []):
            return name
    return None


# ---------------------------------------------------------------- bundle parts
def referenced_external_symbols(repo, manifest, folder, owned_rels):
    """1-hop external symbols used by owned code: from-imports of repo
    modules (symbol-level verbatim) + transitive parameters/_text.py
    constants referenced by owned code or by those symbols."""
    owned_set = set(owned_rels)
    wanted = {}   # (rel, sym) -> (start, end, kind)
    text_refs = set()
    for rel in owned_rels:
        sf = repo.files[rel]
        for (mod, level, names) in sf.imports:
            tgt = resolve_module(rel, mod, level, repo.files)
            if tgt is None or tgt in owned_set:
                continue
            tsf = repo.files[tgt]
            for nm in names:
                if nm in tsf.symbols:
                    wanted[(tgt, nm)] = tsf.symbols[nm]
        # names mentioned anywhere in owned source (for _text pull-in)
        text_refs.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sf.text))
    # transitive: parameters/_text.py constants referenced by name
    trel = "contracts/_text.py"
    if trel in repo.files and trel not in owned_set:
        tsf = repo.files[trel]
        for nm, rng in tsf.symbols.items():
            if nm in text_refs:
                wanted[(trel, nm)] = rng
    return sorted(wanted.items())


def caller_snippets(repo, manifest, folder, owned_rels, owned_set):
    """Snippets from NON-owned files that import an owned module and
    reference one of its top-level symbols (20-40 lines context)."""
    cand = []  # (priority, rel, start, end, sym)
    sym_by_file = {}
    for rel in owned_rels:
        sym_by_file[rel] = set(repo.files[rel].symbols)
    importers = set()
    for rel in owned_rels:
        importers.update(repo.importers_of(rel))
    importers -= owned_set
    prio = lambda r: (0 if r == "orchestrator/runner.py" else
                      1 if r.startswith("scripts/inspect") else
                      2 if r.startswith("scripts/") else 3)
    for rel in sorted(importers, key=lambda r: (prio(r), r)):
        sf = repo.files[rel]
        refs = set()
        for (mod, level, names) in sf.imports:
            tgt = resolve_module(rel, mod, level, repo.files)
            if tgt in sym_by_file:
                refs.update(n for n in names if n in sym_by_file[tgt])
                # module-attribute usage: search owned symbols textually
                refs.update(sym_by_file[tgt])
        if not refs:
            continue
        hits = []
        for sym in sorted(refs):
            for m in re.finditer(r"\b" + re.escape(sym) + r"\b", sf.text):
                ln = sf.text.count("\n", 0, m.start()) + 1
                hits.append((ln, sym))
        hits.sort()
        used = []
        for ln, sym in hits:
            if any(abs(ln - u) <= 2 * SNIPPET_CTX for u, _ in used):
                continue
            used.append((ln, sym))
            if len(used) >= 3:
                break
        for ln, sym in used:
            cand.append((prio(rel), rel,
                         max(1, ln - SNIPPET_CTX),
                         min(sf.n_lines, ln + SNIPPET_CTX), sym))
    cand.sort()
    return cand[:MAX_SNIPPETS_PER_FOLDER]


def pin_tests_for(repo, owned_rels):
    stems = set()
    for rel in owned_rels:
        p = Path(rel)
        stems.add(p.stem)
        stems.add(rel)
    out = []
    for trel in sorted(repo.tests):
        sf = repo.tests[trel]
        if any(s in sf.text for s in stems):
            fns = sorted(n for n, (_a, _b, k) in sf.symbols.items()
                         if n.startswith("test_"))
            out.append((trel, fns))
    return out


def build_folder(repo, manifest, name, sha, date):
    spec = manifest["folders"][name]
    owned = sorted(spec.get("files", []))
    slices = spec.get("slices", [])
    owned_set = set(owned)
    blocks = []  # (title, body)

    hdr = [f"# CONTEXT BUNDLE — {name}", "",
           f"HEAD: {sha}  (commit date {date})", "",
           "## Owned files (primary ownership)", ""]
    for rel in owned:
        hdr.append(f"- `{rel}` ({repo.files[rel].n_lines} lines)")
    for sl in slices:
        hdr.append(f"- slice `{sl['path']}:{sl['start']}-{sl['end']}`"
                   f" — {sl.get('label', '')}")
    hdr += ["", "This bundle is self-contained: owned code verbatim first,"
            " then 1-hop external symbols, external caller snippets,"
            " and the pin-test index. Pair with WIRING.md."]
    blocks.append(("__HEADER__", "\n".join(hdr)))

    for rel in owned:
        sf = repo.files[rel]
        body = f"### `{rel}:1-{sf.n_lines}`\n\n```python\n{sf.text}\n```"
        blocks.append((f"owned:{rel}", body))
    for sl in slices:
        sf = repo.files[sl["path"]]
        seg = sf.extract(sl["start"], sl["end"])
        body = (f"### `{sl['path']}:{sl['start']}-{sl['end']}`"
                f" — {sl.get('label', '')}\n\n```python\n{seg}\n```")
        blocks.append((f"slice:{sl['path']}:{sl['start']}", body))

    ext = referenced_external_symbols(repo, manifest, name, owned)
    for (rel, sym), (a, b, kind) in ext:
        seg = repo.files[rel].extract(a, b)
        body = f"### `{rel}:{a}-{b}` — {kind} `{sym}`\n\n```python\n{seg}\n```"
        blocks.append((f"ext:{rel}:{sym}", body))

    for (_p, rel, a, b, sym) in caller_snippets(repo, manifest, name,
                                                owned, owned_set):
        seg = repo.files[rel].extract(a, b)
        body = (f"### caller `{rel}:{a}-{b}` (references `{sym}`)"
                f"\n\n```python\n{seg}\n```")
        blocks.append((f"caller:{rel}:{a}", body))

    pins = pin_tests_for(repo, owned)
    lines = ["## Pin tests (index only — bodies live in tests/)", ""]
    for trel, fns in pins:
        lines.append(f"- `{trel}`: " +
                     (", ".join(f"`{f}`" for f in fns) if fns else "(helpers)"))
    if not pins:
        lines.append("- (none discovered by module-stem reference)")
    blocks.append(("__PINS__", "\n".join(lines)))

    # ---- shard ------------------------------------------------------
    parts, cur, cur_bytes = [], [], 0
    rendered = []
    for title, body in blocks:
        rendered.append((title, body))
    toc_lines = ["", "## Table of contents", ""]
    for i, (title, _b) in enumerate(rendered):
        toc_lines.append(f"- block {i + 1}: `{title}`")
    toc = "\n".join(toc_lines)
    def _split_block(title, body):
        """Yield (sub-title, chunk) pieces each <= MAX_PART_BYTES,
        splitting oversized blocks at line boundaries (Stage-1 fix:
        a single huge owned file must not produce a 267 KB part)."""
        raw = body + "\n"
        if len(raw.encode("utf-8")) <= MAX_PART_BYTES:
            yield title, raw
            return
        buf, n = [], 0
        k = 0
        for line in raw.splitlines(keepends=True):
            ln = len(line.encode("utf-8"))
            if buf and n + ln > MAX_PART_BYTES:
                yield f"{title} (cont. {k})", "".join(buf)
                k += 1
                buf, n = [], 0
            buf.append(line)
            n += ln
        if buf:
            yield f"{title} (cont. {k})", "".join(buf)

    for title, body in rendered:
        for _st, chunk in _split_block(title, body):
            n = len(chunk.encode("utf-8"))
            if cur and cur_bytes + n > MAX_PART_BYTES:
                parts.append(cur)
                cur, cur_bytes = [], 0
            cur.append(chunk)
            cur_bytes += n
    if cur:
        parts.append(cur)
    # inject TOC into part 1 right after header block
    parts[0].insert(1, toc + "\n")
    names = []
    if len(parts) == 1:
        names = ["CONTEXT_BUNDLE.md"]
        contents = {"CONTEXT_BUNDLE.md": "\n".join(parts[0])}
    else:
        contents = {}
        for i, part in enumerate(parts, 1):
            nm = f"CONTEXT_BUNDLE_part{i}.md"
            names.append(nm)
            contents[nm] = "\n".join(part)

    attach = [f"# ATTACH_LIST for {name} — hand ALL of these to the AI "
              f"alongside WIRING.md", "# (owned files + pin tests)"]
    attach += owned
    for sl in slices:
        attach.append(f"{sl['path']}  # slice :{sl['start']}-{sl['end']}")
    for trel, _f in pins:
        attach.append(trel)
    attach.append(f"docs/mechanisms/{name}/WIRING.md")
    for nm in names:
        attach.append(f"docs/mechanisms/{name}/{nm}")
    return contents, "\n".join(attach) + "\n", pins


def folder_dir(name):
    return MECH / name


def generate(manifest, repo):
    sha, date = git_head()
    out = {}
    for name in sorted(manifest["folders"]):
        contents, attach, _pins = build_folder(repo, manifest, name,
                                               sha, date)
        out[name] = (contents, attach)
    return out


def write_all(manifest, repo):
    gen = generate(manifest, repo)
    changed = []
    for name, (contents, attach) in sorted(gen.items()):
        d = folder_dir(name)
        d.mkdir(parents=True, exist_ok=True)
        # drop stale bundle parts from earlier shardings
        for old in d.glob("CONTEXT_BUNDLE*.md"):
            if old.name not in contents:
                old.unlink()
        for fname, text in sorted(contents.items()):
            p = d / fname
            data = text if text.endswith("\n") else text + "\n"
            if not p.exists() or p.read_text(encoding="utf-8") != data:
                p.write_text(data, encoding="utf-8", newline="\n")
                changed.append(f"{name}/{fname}")
        ap = d / "ATTACH_LIST.txt"
        if not ap.exists() or ap.read_text(encoding="utf-8") != attach:
            ap.write_text(attach, encoding="utf-8", newline="\n")
            changed.append(f"{name}/ATTACH_LIST.txt")
    return changed


def _normalize_stamp(text):
    # The HEAD stamp necessarily changes when the bundle itself is
    # committed; freshness is everything EXCEPT that one line.
    return re.sub(r"(?m)^HEAD: .*$", "HEAD: <stamp>", text)


def check_all(manifest, repo):
    gen = generate(manifest, repo)
    problems = []
    for name, (contents, attach) in sorted(gen.items()):
        d = folder_dir(name)
        for fname, text in sorted(contents.items()):
            p = d / fname
            want = text if text.endswith("\n") else text + "\n"
            if not p.exists():
                problems.append(f"missing {name}/{fname}")
            elif _normalize_stamp(
                    p.read_text(encoding="utf-8")) != _normalize_stamp(want):
                problems.append(f"stale {name}/{fname}")
        ap = d / "ATTACH_LIST.txt"
        if not ap.exists():
            problems.append(f"missing {name}/ATTACH_LIST.txt")
        elif ap.read_text(encoding="utf-8") != attach:
            problems.append(f"stale {name}/ATTACH_LIST.txt")
        for old in d.glob("CONTEXT_BUNDLE*.md"):
            if old.name not in contents:
                problems.append(f"unexpected stale shard {name}/{old.name}")
    un = unassigned(manifest, repo)
    if un:
        problems.append(f"unassigned live files: {un}")
    return problems


def do_export(manifest, repo, name, outdir):
    if name not in manifest["folders"]:
        # bare mechanism name alias (e.g. motion_ego_rigidity -> 06_motion_ego_rigidity)
        alias = [k for k in manifest["folders"] if k.split("_", 1)[-1] == name]
        if len(alias) == 1:
            name = alias[0]
        else:
            print(f"unknown folder {name}", file=sys.stderr)
            return 2
    spec = manifest["folders"][name]
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    sha, date = git_head()
    contents, attach, pins = build_folder(repo, manifest, name, sha, date)
    for rel in spec.get("files", []):
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ROOT / rel).read_bytes())
    slice_notes = []
    for sl in spec.get("slices", []):
        dst = out / sl["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.write_bytes((ROOT / sl["path"]).read_bytes())
        slice_notes.append(f"{sl['path']}:{sl['start']}-{sl['end']}"
                           f" — {sl.get('label', '')}")
    if slice_notes:
        (out / "SLICES.txt").write_text("\n".join(slice_notes) + "\n",
                                        encoding="utf-8", newline="\n")
    d = folder_dir(name)
    for fname, text in sorted(contents.items()):
        (out / fname).write_text(
            text if text.endswith("\n") else text + "\n",
            encoding="utf-8", newline="\n")
    w = d / "WIRING.md"
    if w.exists():
        (out / "WIRING.md").write_bytes(w.read_bytes())
    (out / "ATTACH_LIST.txt").write_text(attach, encoding="utf-8",
                                         newline="\n")
    (out / "manifest.json").write_text(
        json.dumps({"folders": {name: spec}}, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    for trel, _f in pins:
        dst = out / trel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ROOT / trel).read_bytes())
    print(f"exported {name} -> {out}")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    manifest = load_manifest()
    repo = Repo()
    if "--check" in argv:
        problems = check_all(manifest, repo)
        if problems:
            print("STALE/MISSING bundles:")
            for p in problems:
                print(" -", p)
            return 1
        print("all bundles fresh")
        return 0
    if "--export" in argv:
        i = argv.index("--export")
        name = argv[i + 1]
        j = argv.index("--out")
        return do_export(manifest, repo, name, argv[j + 1])
    changed = write_all(manifest, repo)
    print(f"regenerated ({len(changed)} changed):")
    for c in changed:
        print(" -", c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

```

### `scripts/co3d_eval_adapter.py:1-537`

```python
"""Build M: ready-to-run CO3D/COLMAP camera-table adapter CLI.

Usage (once a local CO3D sequence / COLMAP sparse reconstruction is
mounted):

  CO3D:
    .venv/bin/python scripts/co3d_eval_adapter.py --source co3d \
        --annotations /path/to/<category>.json[.gz/.jgz] \
        --image-root /path/to/co3d_images \
        --out /tmp/co3d_out.json

  COLMAP:
    .venv/bin/python scripts/co3d_eval_adapter.py --source colmap \
        --annotations /path/to/sparse/0/images.txt \
        --cameras /path/to/sparse/0/cameras.txt \
        --image-root /path/to/images \
        --out /tmp/colmap_out.json

Pipeline: CameraTable -> per-sequence scale normalization ->
parallax-band frame graph -> place extraction per view (shared
frontend cache) -> pose-known matching along graph edges ->
orbit_depth + bundle3d reframing/chaining into the root frame ->
verify3d per non-root view.  View IDs are opaque strings throughout;
no "elev-azim" parsing happens on this path.

Smoke checks without a dataset:
  .venv/bin/python scripts/co3d_eval_adapter.py --help
  .venv/bin/python scripts/co3d_eval_adapter.py --source co3d \
      --annotations <file> --out /tmp/out.json --no-chain
(the latter writes table/graph/scale metadata only).
"""
from __future__ import annotations

import argparse
import importlib.util
from dataclasses import replace as _dc_replace
import json
import math
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "pc_eval_build_h", str(ROOT / "scripts" / "pc_eval_build_h.py"))
H = importlib.util.module_from_spec(spec)
sys.modules["pc_eval_build_h"] = H
spec.loader.exec_module(H)

import numpy as np  # noqa: E402

import geometry_3d.bundle3d as B3D
import similarity_scoring.correspondence as COR
import motion_ego_rigidity.dorsal as DOR
import geometry_3d.verify3d as V3
import similarity_scoring.calibration as CAL
import similarity_scoring.variable_similarity as VS
from geometry_3d.camera_adapter import CameraTable, build_frame_graph, normalize_scale
from similarity_scoring.recognition import ViewGraph


def _log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def _sanitize(view_id: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(view_id))
    return s[:100] or "view"


def _resolve_image(image_root: Path, view_id: str):
    cand = image_root / str(view_id)
    if cand.exists():
        return cand
    cand2 = image_root / Path(str(view_id)).name
    if cand2.exists():
        return cand2
    matches = sorted(image_root.rglob(Path(str(view_id)).name))
    return matches[0] if matches else None


def _load_places(cache_dir: Path, image_root: Path, view_id: str, size: int):
    pth = _resolve_image(image_root, view_id)
    if pth is None:
        return None
    #: [Build O] load_or_build_view (not _places): the returned
    #: ViewGraph carries channel geometries, which match_pair needs
    #: -- the Build N adapter passed geoms=None on every real match.
    #: [Build P] load_size=size: working images are pre-resized on
    #: disk for Herz-Jesu (identity there), but native-res inputs
    #: now resize at load instead of OOMing the dense field/graph.
    return H.load_or_build_view(cache_dir, pth, _sanitize(view_id),
                                "frame", size=size, load_size=size,
                                descriptor_version="v1")  # [Part 3] was "v2"


class _UnionFind:
    """Tiny union-find over (view_id, place_id) members [Build N helper]."""

    def __init__(self):
        self.uf = {}

    def find(self, x):
        uf = self.uf
        uf.setdefault(x, x)
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.uf[max(ra, rb)] = min(ra, rb)


def _build_member_anchor(matches, uf):
    """pin -> {(view_id, place_id): (view_id, place_id)} membership.

    [Build N regression] the inner dict MUST be keyed by the full
    (view_id, place_id) tuple: keying by bare local place_id lets
    identical local IDs from different views overwrite each other
    and silently drops correspondences at verify time."""
    member_anchor = {}
    for (p, v), pairs in matches.items():
        for a, b in pairs.items():
            member_anchor.setdefault(uf.find((p, a)), {})[(p, a)] = (p, a)
            member_anchor.setdefault(uf.find((v, b)), {})[(v, b)] = (v, b)
    return member_anchor

def _lift_edge_obs(ga, p, depths, pose_p, root_pose, root_centroid, find,
                 *, sigma_px=0.5):
    """Reframe one BFS edge's ``orbit_depth`` output into root-frame obs.

    [Build N-fix] ``dorsal.orbit_depth(map_a=ga, ...)`` measures depth
    in the PARENT frame (map_a == ga, pose table[p]): each
    ``d.place_id`` is a ga place, ``d.frame_view_id`` equals
    ``ga.places.view_id`` and ``d.z`` is relative to ga's centroid
    plane.  The anchor, centroid and source pose fed to
    ``reframe_depth`` must therefore come from ga/table[p] -- never
    from the child view (gb/table[v] pixels turn parent depth into a
    pin twisted by the full inter-view rotation).  The frame assert
    pins this contract; pin identity is ``find((p, d.place_id))``.
    """
    anchor_of = {pl.place_id: pl.anchor for pl in ga.places.places}
    out = {}
    for d in depths:
        if not getattr(d, "observable", False):
            continue
        assert getattr(d, "frame_view_id", None) == ga.places.view_id, (
            "depth for place %r measured in frame %r; expected parent "
            "frame %r" % (d.place_id,
                          getattr(d, "frame_view_id", None),
                          ga.places.view_id))
        anchor = anchor_of.get(d.place_id)
        if anchor is None:
            continue
        ref = B3D.reframe_depth(
            d, anchor, ga.places.centroid, pose_p, root_pose,
            sigma_px=sigma_px)
        pin = find((p, d.place_id))
        #: [Build O] keep the full ChainedObservation (point_ref +
        #: cov_ref) for information-form fusion in the caller; the
        #: root-centroid offset is a pure translation applied to
        #: point_ref now (covariance unchanged).
        ref = _dc_replace(ref, point_ref=(
            ref.point_ref[0] + float(root_centroid[0]),
            ref.point_ref[1] + float(root_centroid[1]),
            ref.point_ref[2]))
        out.setdefault(pin, []).append(ref)
    return out


def _knn_pairs(cloud, anchors_by_pin, k=4, max_dist=60.0):
    pins = [p for p in anchors_by_pin if p in cloud]
    if len(pins) < 2:
        return []
    arr = np.array([anchors_by_pin[p] for p in pins], dtype=float)
    pairs = []
    for i, pin in enumerate(pins):
        d = np.linalg.norm(arr - arr[i], axis=1)
        for j in np.argsort(d)[1:k + 1]:
            if d[int(j)] <= max_dist:
                pairs.append((pin, pins[int(j)]))
    return pairs


def _fit_view_pose(cloud, anch, fallback_pose, px_scale, *,
                 hint_pose=None):
    """Fit an orthographic pose for one target view from its anchors.

    [Build O] depth-order edges must be computed under the EVALUATED
    view's pose: edges ordered solely under pose_root (the root view)
    invert genuine camera-z order for targets rotated >30deg away
    (the synthetic 0007 case: 42.4deg from the root).  Mirrors the
    pose_root fit (canonical-z edges first disambiguate planar
    twins); falls back to `fallback_pose` when underdetermined.

    [Build P] `hint_pose` (optional): when the camera table is
    available, pass the relative-rotation pose R_v @ R_root^T so
    the twin-disambiguating edges are ordered under the TARGET
    view's true camera geometry instead of canonical root z.
    Canonical-z ordering inverts on most edges once the target is
    rotated >30deg from the root with strong relief, and the
    fitter then adopts the flipped twin (depth edges inverted
    downstream).  The hint is non-circular: it comes from the
    calibrated table, not from the fit.  Without a hint the
    canonical-z behavior (and its >30deg boundary) is unchanged.
    """
    pins = [pp for pp in anch if pp in cloud]
    if len(pins) < 4:
        return fallback_pose
    try:
        xs = [cloud[pp] for pp in pins]
        ys = [anch[pp] for pp in pins]
        knn = _knn_pairs(cloud, anch, max_dist=60.0 * px_scale)
        e0 = V3.cloud_depth_order_edges(
            cloud, knn, pose=hint_pose, min_dz=1.0 * px_scale)
        return V3.estimate_orthographic_pose(
            xs, ys, scale=1.0, depth_order_edges=e0 or None,
            points_by_id=cloud)
    except Exception:
        return fallback_pose


def run(args) -> dict:
    t0 = time.time()
    convention = (getattr(args, "co3d_convention", "pytorch3d")
                  if args.source == "co3d" else "colmap")
    if args.source == "co3d":
        table = CameraTable.from_co3d_annotations(
            args.annotations, convention=convention)
    else:
        table = CameraTable.from_colmap_txt(args.annotations,
                                            args.cameras)
    _log("camera table: %d views (%s)" % (len(table), args.source))
    table, scale = normalize_scale(table)
    _log("scale normalization: scale=%.6g" % scale)
    graph = build_frame_graph(table, max_neighbors=args.max_neighbors)
    n_edges = sum(len(v) for v in graph.values()) // 2
    _log("frame graph: %d undirected parallax edges" % n_edges)
    #: [Build N-fix] pixel thresholds were tuned at the 128px working
    #: width; scale them linearly with --size (which MUST equal the
    #: working image width -- load_view does not resize, so the
    #: contract is documented in --help and the applied values are
    #: reported in the summary).
    #: [Build O] optional fitted-profile wiring via CLI flags (never
    #: hardcoded paths): serialized VariableSimilarity /
    #: CalibratedLLRProfile dicts.
    _vsim = None
    if getattr(args, "vsim_json", None):
        _vsim = VS.VariableSimilarity.from_dict(
            json.loads(Path(args.vsim_json).read_text("utf-8")))
    _llr_profile = None
    if getattr(args, "llr_profile_json", None):
        _llr_profile = CAL.CalibratedLLRProfile.from_dict(
            json.loads(Path(args.llr_profile_json).read_text("utf-8")))
    _band = float(getattr(args, "pose_band_width", 0.2))
    _px_scale = max(float(getattr(args, "size", 128) or 128), 1.0) / 128.0
    summary = dict(
        source=args.source, n_views=len(table), scale=scale,
        convention=convention,
        scale_mode=getattr(args, "scale_mode", "unit"),
        px_scale=_px_scale,
        accept_median_px=3.0 * _px_scale,
        max_rigidity_px=3.0 * _px_scale,
        pose_band_width=_band,
        llr_profile=_llr_profile is not None,
        vsim=_vsim is not None,
        n_pose_known=0, n_fallback_unconstrained=0,
        n_frame_edges=n_edges,
        view_ids=table.view_ids,
        note="table/scale/graph built; chaining requires --image-root "
             "with images resolvable per view_id")
    if args.no_chain or not args.image_root:
        summary["chained"] = False
        if not args.image_root and not args.no_chain:
            summary["note"] = ("no --image-root given; table/scale/"
                               "graph only (pass --image-root to chain)")
        return summary

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    image_root = Path(args.image_root)
    view_ids = table.view_ids
    if args.max_views:
        view_ids = view_ids[:args.max_views]
    views = {}
    for vid in view_ids:
        vg = _load_places(cache_dir, image_root, vid, args.size)
        if vg is not None:
            views[vid] = vg
    _log("places extracted for %d/%d views" % (len(views), len(view_ids)))
    if len(views) < 2:
        summary["chained"] = False
        summary["note"] = ("fewer than 2 views resolved under "
                           "--image-root; place extraction skipped")
        return summary
    root = sorted(views.keys())[0]
    root_pm = views[root].places
    root_pose = table[root]
    # BFS over the parallax graph from the root (deterministic order)
    parent = {root: None}
    order = [root]
    for v in order:
        for nb in graph.get(v, []):
            if nb in views and nb not in parent:
                parent[nb] = v
                order.append(nb)
    _log("chaining BFS from %r reaches %d views" % (root, len(order)))

    # union-find over matched places + reframed observations in root frame
    _uf = _UnionFind()
    find = _uf.find
    union = _uf.union

    obs = {}   # pin -> list of root-frame (x, y, z) in root pixel coords
    matches = {}  # (va, vb) -> {place_a: place_b}
    for v in order[1:]:
        p = parent[v]
        ga, gb = views[p], views[v]
        res = None
        #: [Build O] mirror pc_eval_build_h._match_pair wiring:
        #: channel geometries unconditionally (load_or_build_view),
        #: per-channel voting, dustbin convention tied to the LLR
        #: profile, pose band 0.05 -> _band (default 0.2, matching
        #: Build H/I POSE_WIDTH_EXTENT_FRAC).
        _mkw = dict(geoms_a=ga.channels, geoms_b=gb.channels,
                    vote_mode="per_channel", llr_profile=_llr_profile,
                    c_out=(0.0 if _llr_profile is not None else None),
                    pose_band_width_extent_frac=_band)
        if _vsim is not None:
            _mkw["vsim"] = _vsim
        for _attempt, kwargs in enumerate(
                (dict(_mkw, pose_known_views=(table[p], table[v])),
                 dict(_mkw))):
            try:
                res = COR.match_pair(ga.places, gb.places, **kwargs)
                if _attempt == 0:
                    summary["n_pose_known"] += 1
                else:
                    #: pose-gate fallback must never be hidden [Build N]
                    summary["n_fallback_unconstrained"] += 1
                break
            except COR.NoCorrespondence:
                continue
        if res is None:
            _log("  no correspondence %r -> %r" % (p, v))
            continue
        pairs = dict(res["alignment"].pairs)
        matches[(p, v)] = pairs
        for a, b in pairs.items():
            union((p, a), (v, b))
        try:
            _lifted, depths, _meta = DOR.orbit_depth(
                ga.places, gb.places, res["alignment"],
                table[p], table[v], sigma_px=0.5 * _px_scale,
                max_rigidity_px=3.0 * _px_scale)
        except Exception as exc:  # pragma: no cover - defensive
            _log("  orbit_depth failed %r->%r: %s" % (p, v, exc))
            continue
        #: [Build N-fix] depths are parent-frame (ga/table[p]); see
        #: _lift_edge_obs.  (Build N reframed with the child gb
        #: anchor/centroid/table[v], twisting every pin by the
        #: inter-view rotation before verify3d ever saw it.)
        for pin, refs in _lift_edge_obs(
                ga, p, depths, table[p], root_pose,
                root_pm.centroid, find,
                sigma_px=0.5 * _px_scale).items():
            obs.setdefault(pin, []).extend(refs)
    #: [Build O] information-form fusion over cov_ref (clean scalar /
    #: unweighted fallbacks inside) -- replaces the unweighted mean.
    cloud = {str(pin): B3D.fuse_chained_points(ol)[0]
             for pin, ol in obs.items() if ol}
    _log("cloud pins: %d" % len(cloud))

    # per-view verification against the chained cloud
    member_anchor = _build_member_anchor(matches, _uf)
    # enrolled-view pose (root view): transports depth ordering into
    # the reference frame for every verify_cloud call below [Build N,
    # matching Build L/M].  Canonical-z edges first disambiguate the
    # root pose fit itself on near-planar clouds.
    pose_root = None
    try:
        _xs, _ys, _pins = [], [], []
        _root_anchor = {pl.place_id: pl.anchor
                        for pl in root_pm.places}
        for pin, members in member_anchor.items():
            if str(pin) not in cloud:
                continue
            for (mv, mpl) in members.values():
                if mv == root and mpl in _root_anchor:
                    _xs.append(cloud[str(pin)])
                    _ys.append(_root_anchor[mpl])
                    _pins.append(str(pin))
        if len(_xs) >= 4:
            _knn_root = _knn_pairs(
                cloud, dict(zip(_pins, _ys)),
                max_dist=60.0 * _px_scale)
            _edges0 = V3.cloud_depth_order_edges(
                cloud, _knn_root, pose=None, min_dz=1.0 * _px_scale)
            pose_root = V3.estimate_orthographic_pose(
                _xs, _ys, scale=1.0,
                depth_order_edges=_edges0 or None,
                points_by_id=cloud)
    except Exception as exc:  # pragma: no cover - defensive
        _log("  root pose fit failed (%s); canonical edges" % exc)
        pose_root = None
    verify_rows = []
    for vid in order[1:]:
        vg = views[vid]
        corr = {}
        anch = {}
        for pin, members in member_anchor.items():
            if str(pin) not in cloud:
                continue
            for _pid, (mv, mpl) in members.items():
                if mv == vid:
                    a = next(pl.anchor for pl in vg.places.places
                             if pl.place_id == mpl)
                    corr[str(pin)] = tuple(a)
                    anch[str(pin)] = a
        if len(corr) < 4:
            verify_rows.append(dict(view_id=vid, n_corr=len(corr),
                                    accepted=False, reason="too_few"))
            continue
        #: [Build O] edges under THIS view's fitted pose (pose_root
        #: only as fallback) -- never solely under the root pose.
        #: [Build P] twin disambiguation hinted by the calibrated
        #: relative rotation R_v @ R_root^T when the table has both.
        _hint = None
        try:
            _Rrel = (np.asarray(table[vid].R, dtype=float)
                     @ np.asarray(table[root].R, dtype=float).T)
            _hint = V3.OrthographicPose(
                R=tuple(tuple(float(x) for x in row) for row in _Rrel),
                t=(0.0, 0.0), scale=1.0)
        except Exception:
            _hint = None
        _pose_v = _fit_view_pose(cloud, anch, pose_root, _px_scale,
                                 hint_pose=_hint)
        edges = V3.cloud_depth_order_edges(
            cloud, _knn_pairs(cloud, anch, max_dist=60.0 * _px_scale),
            pose=_pose_v, min_dz=1.0 * _px_scale)
        _extent_ratio = float(vg.places.extent) / float(root_pm.extent)
        #: [Build N] default unit scale (Build M finding: extent_ratio
        #: has +-30-70% bbox outliers); --scale-mode extent ablates.
        _scale = 1.0 if getattr(args, "scale_mode", "unit") == "unit" \
            else _extent_ratio
        vr = V3.verify_cloud(
            cloud, corr, scale=_scale,
            depth_order_edges=edges,
            pose_huber_px=4.0 * _px_scale,
            accept_median_px=3.0 * _px_scale)
        verify_rows.append(dict(
            view_id=vid, n_corr=len(corr), accepted=bool(vr.accepted),
            score=float(vr.score), scale_used=float(_scale),
            extent_ratio=_extent_ratio,
            median_residual_px=vr.median_residual_px,
            depth_order=[int(x) for x in vr.depth_order],
            n_edges=int(len(edges))))
    summary.update(
        chained=True, root_view=root, n_cloud_pins=len(cloud),
        geoms_wired=True,
        verify=verify_rows, runtime_s=float(time.time() - t0))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="CO3D/COLMAP camera-table adapter: build a "
                    "CameraTable, normalize scale, select the "
                    "parallax frame graph, chain views and verify "
                    "with verify3d (opaque view IDs, no elev-azim "
                    "parsing).")
    ap.add_argument("--source", choices=["co3d", "colmap"], required=True,
                    help="annotation format")
    ap.add_argument("--annotations", required=True,
                    help="CO3D .json/.jsonl/.jgz file, or COLMAP "
                         "sparse images.txt")
    ap.add_argument("--cameras", default=None,
                    help="COLMAP cameras.txt (colmap source only)")
    ap.add_argument("--co3d-convention",
                    choices=["colmap", "pytorch3d"],
                    default="pytorch3d",
                    help="CO3D viewpoint convention (default "
                         "pytorch3d: raw CO3D v1/v2 files; use "
                         "colmap only for already-converted files)")
    ap.add_argument("--scale-mode", choices=["unit", "extent"],
                    default="unit",
                    help="verify3d scale: unit = 1.0 (default, "
                         "Build M finding), extent = bbox extent "
                         "ratio ablation")
    ap.add_argument("--pose-band-width", type=float, default=0.2,
                    help="match_pair pose_band_width_extent_frac "
                         "(default 0.2, matching Build H/I; the "
                         "Build M/N adapter silently used 0.05) "
                         "[Build O]")
    ap.add_argument("--vsim-json", default=None,
                    help="optional VariableSimilarity JSON dict path "
                         "(omit = version-correct neutral default) "
                         "[Build O]")
    ap.add_argument("--llr-profile-json", default=None,
                    help="optional CalibratedLLRProfile JSON dict "
                         "path (omit = raw agreement scoring) "
                         "[Build O]")
    ap.add_argument("--image-root", default=None,
                    help="root directory containing view images")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--cache-dir", default="/tmp/co3d_adapter_cache",
                    help="places frontend cache directory")
    ap.add_argument("--size", type=int, default=128,
                    help="frontend working size in px (default 128); "
                         "MUST equal the working image width: pixel "
                         "thresholds (rigidity/accept/KNN/min_dz) "
                         "scale as size/128 [Build N-fix]")
    ap.add_argument("--max-views", type=int, default=0,
                    help="limit to first N sorted views (0 = all)")
    ap.add_argument("--max-neighbors", type=int, default=None,
                    help="cap frame-graph neighbors per view")
    ap.add_argument("--no-chain", action="store_true",
                    help="only build table/scale/graph (no image "
                         "extraction or matching)")
    args = ap.parse_args(argv)
    summary = run(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, default=str), "utf-8")
    _log("wrote %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

```

### `scripts/diag_atoms_curves.py:1-202`

```python
#!/usr/bin/env python3
"""[Part 2.5b diagnostic (a)] Curve-variant comparison on ONE mined
corpus.  Variants: sim_cal (current) vs d-space (-d/T) vs sim_inv
(exp(-d/T)).  Per form x split (dev/test) prints raw TPR@1%FPR
(score-only on -d/T), post-curve score-only, post-curve tie-broken
(production score2 semantics), coverage.  FIT split only for curves;
globals/temps mirror build_atoms_fit.build() exactly.
"""
import sys, os, math
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, _HERE)

import numpy as np
import build_atoms_fit as BAF
import learned_atoms.fit_artifacts as FA
import learned_atoms.tracks as TR
import learned_atoms.v3_basis as V3
from similarity_scoring.calibration import fit_evidence


def _collect(stems, sessions, negs, split_map, split, spread):
    """dz2 vectors per form for one split (mirror build() FIT loop)."""
    dz_pos = {f: [] for f in FA.FORMS}
    dz_neg = {f: [] for f in FA.FORMS}
    o_pos = {f: [] for f in FA.FORMS}
    o_neg = {f: [] for f in FA.FORMS}
    tot = {f: [0, 0] for f in FA.FORMS}
    for stem in stems:
        if split_map[stem] != split:
            continue
        recs, data = sessions[stem]
        for i, r in enumerate(recs):
            if not r.get('use_for_identity'):
                continue
            for ch in (r.get('channels') or ()):
                fa, fb = BAF._endpoints_of(data, r, None, recs)
                form = FA.select_form(ch, fa, fb)
                z = FA.dz2_vector(fa[form], fb[form], spread[form],
                                  V3.MIN_DIMS[form])
                tot[form][0] += 1
                dz_pos[form].append(z)
                o_pos[form].append((BAF._obj(stem, r['point_id']),
                                    BAF._obj(stem, r['point_id'])))
                j = negs[stem].get(i)
                if j is not None:
                    fa2, fb2 = BAF._endpoints_of(data, r, j, recs)
                    form2 = FA.select_form(ch, fa2, fb2)
                    z2 = FA.dz2_vector(fa2[form2], fb2[form2],
                                       spread[form2], V3.MIN_DIMS[form2])
                    tot[form2][1] += 1
                    dz_neg[form2].append(z2)
                    o_neg[form2].append(
                        (BAF._obj(stem, r['point_id']),
                         BAF._obj(stem, recs[j]['point_id'])))
                else:
                    dz_neg[form].append(None)
                    o_neg[form].append((BAF._obj(stem, r['point_id']),
                                        BAF._obj(stem, r['point_id'])))
    return dz_pos, dz_neg, o_pos, o_neg, tot


def _xforms(T):
    return {
        'sim_cal': lambda d: FA.sim_cal(d, T),
        'dspace': lambda d: -float(d) / T,
        'sim_inv': lambda d: FA.sim_inv(d, T),
    }


def _fit_variant(form, d_pos, o_pos, d_neg, o_neg, xf):
    vp = [(xf(d), o) for d, o in zip(d_pos, o_pos)
          if d is not None and math.isfinite(float(d))]
    vn = [(xf(d), o) for d, o in zip(d_neg, o_neg)
          if d is not None and math.isfinite(float(d))]
    if len(vp) < FA.MIN_PAIRS_PER_CURVE or len(vn) < FA.MIN_PAIRS_PER_CURVE:
        return None
    curve = fit_evidence([v for v, _ in vp + vn],
                         [True] * len(vp) + [False] * len(vn),
                         [o for _, o in vp + vn], [o for _, o in vp + vn],
                         form, FA.RELATION_RAW)
    if int(sum(curve.n_same)) == 0 and int(sum(curve.n_cross)) == 0:
        return None
    return curve


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--mining', required=True)
    ap.add_argument('--video', action='append', default=[])
    ap.add_argument('--split-override', action='append', default=[])
    ap.add_argument('--seed', type=int, default=20261223)
    args = ap.parse_args()
    videos = {}
    for item in args.video:
        k, v = item.split('=', 1)
        videos[k.strip()] = v.strip()
    stems = sorted(videos)
    rng = np.random.default_rng(int(args.seed))
    sessions, negs, metas, all_records, pair_sizes = {}, {}, [], [], {}
    for stem in stems:
        recs = BAF._load_pairs(args.mining, stem)
        if not recs:
            raise SystemExit('no pairs in %s' % stem)
        metas.append((stem, recs[0].get('instance_group')))
        all_records.extend(BAF._pair_records(recs))
        negs[stem] = BAF._make_negatives(recs, rng)
        pair_sizes[stem] = len(recs)
        sessions[stem] = (recs, BAF._extract_session(
            videos[stem], recs, cache_dir='/tmp/atoms_endpoints_cache'))
        print('[%s] %d pairs' % (stem, len(recs)), file=sys.stderr)
    split_map = TR.assign_splits(metas, sizes=pair_sizes)
    for ov in args.split_override:
        _stem, _eq, _sp = ov.partition('=')
        if not _eq or _sp not in ('fit', 'dev', 'test') or _stem not in split_map:
            raise SystemExit('bad --split-override %r' % ov)
        split_map[_stem] = _sp
    TR.assert_session_hygiene(metas, split_map)
    TR.assert_split_hygiene(all_records, split_map)
    _sess_ct, _pair_ct = {}, {}
    for _stem, _sp in split_map.items():
        _sess_ct[_sp] = _sess_ct.get(_sp, 0) + 1
    for _r in all_records:
        _sp = split_map.get(getattr(_r, 'session_id', None))
        if _sp:
            _pair_ct[_sp] = _pair_ct.get(_sp, 0) + 1
    print('SPLIT BALANCE sessions=%s pairs=%s map=%s'
          % (_sess_ct, _pair_ct, split_map))

    blocks_by_form = {f: [] for f in FA.FORMS}
    for stem in stems:
        if split_map[stem] != 'fit':
            continue
        recs, data = sessions[stem]
        for r in recs:
            for (fr, x, y) in ((r['frame_a'], r['x_a'], r['y_a']),
                               (r['frame_b'], r['x_b'], r['y_b'])):
                forms = data.forms(fr, x, y, float(r['radius']))
                for f in FA.FORMS:
                    blocks_by_form[f].append(forms[f])
    _mean, spread = FA.compute_globals(blocks_by_form)

    dzp, dzn, op, on, _tot = _collect(stems, sessions, negs, split_map,
                                      'fit', spread)
    kernel_temp = {f: FA.fit_kernel_temperature(
        [z for z in dzn[f] if z is not None]) for f in FA.FORMS}
    d_pos = {f: [FA.kernel_distance(z, kernel_temp[f]) if z is not None
                 else None for z in dzp[f]] for f in FA.FORMS}
    d_neg = {f: [FA.kernel_distance(z, kernel_temp[f]) if z is not None
                 else None for z in dzn[f]] for f in FA.FORMS}
    temperature = {f: FA.fit_temperature(
        [d for d in d_neg[f] if d is not None]) for f in FA.FORMS}

    variants = {}
    for f in FA.FORMS:
        variants[f] = {}
        for name, xf in _xforms(temperature[f]).items():
            variants[f][name] = _fit_variant(f, d_pos[f], op[f],
                                             d_neg[f], on[f], xf)
        print('%-18s Tk=%.4f T=%.4f npos=%d nneg=%d curves=%s' % (
            f, kernel_temp[f], temperature[f],
            sum(1 for d in d_pos[f] if d is not None),
            sum(1 for d in d_neg[f] if d is not None),
            {k: (len(v.edges) - 1 if v is not None else None)
             for k, v in variants[f].items()}))

    for split in ('dev', 'test'):
        dzp_s, dzn_s, _op, _on, tot_s = _collect(
            stems, sessions, negs, split_map, split, spread)
        print('\n=== %s ===' % split.upper())
        for f in FA.FORMS:
            T = temperature[f]
            dp = [FA.kernel_distance(z, kernel_temp[f])
                  for z in dzp_s[f] if z is not None]
            dn = [FA.kernel_distance(z, kernel_temp[f])
                  for z in dzn_s[f] if z is not None]
            tp, tn = tot_s[f]
            cov = len(dp) / tp if tp else float('nan')
            if not dp or not dn:
                print('%-18s no scored pairs (tot %d/%d)' % (f, tp, tn))
                continue
            raw_p = [-d / T for d in dp]
            raw_n = [-d / T for d in dn]
            tpr_raw = FA.tpr_at_fpr(raw_p, raw_n)
            line = ('%-18s cov=%.3f raw=%.4f' % (f, cov, tpr_raw))
            for name, xf in _xforms(T).items():
                curve = variants[f][name]
                if curve is None:
                    line += ' | %s ABSTAIN' % name
                    continue
                sp = [float(curve.score(xf(d))) for d in dp]
                sn = [float(curve.score(xf(d))) for d in dn]
                so = FA.tpr_at_fpr(sp, sn)
                tb = FA.tpr_at_fpr(sp, sn, pos_tie=raw_p, neg_tie=raw_n)
                line += ' | %s %.4f/%.4f' % (name, so, tb)
            print(line)


if __name__ == '__main__':
    main()

```
