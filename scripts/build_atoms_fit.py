#!/usr/bin/env python3
"""Build frozen Learned Atoms FIT artifacts (Part 2.5a raw mode).

Reads mined pair JSONL from ``scripts/mine_atom_tracks.py`` plus the
source videos, extracts v3 forms (and v2 readouts for Arm A) at every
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

Arm B (``L_c^raw``) vs Arm A (v2 calibration: READOUT_SCALES_V2 +
READOUT_TEMPERATURE_V2 agreement curves fitted the same way on FIT)
is reported as TPR@1%FPR on DEV against the frozen floor
``B >= A - 1.0pt``.  [2.5a audit] abstained pairs are EXCLUDED from
both arms' scored lists and reported as coverage (never folded to
0.0 LLR), and Arm A is evaluated with pair-estimated rotation
(``frame_angle`` = rotation of the pair's consensus affine from the
mined rows) as the headline, with the naive frame_angle=0 variant
reported alongside — both arms face the same rotation regime.
Zero masks throughout (enforced by the library).

Usage:
    python scripts/build_atoms_fit.py --mining atoms_mining \
        --video cat1=cat1.mov --video cat3=cat3.mov \
        --video cat5=cat5.mov --out atoms_mining/atoms_fit_raw.json

``--full`` is the Part 2.5b stub (not implemented in 2.5a).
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

from matching.atoms import fit_artifacts as FA  # noqa: E402
from matching.atoms import tracks, v3_basis as V3  # noqa: E402
from matching.m70 import placemap as PM  # noqa: E402
from matching.m70.calibration import fit_evidence  # noqa: E402
from matching.m70.contracts import (READOUT_SCALES_V2,  # noqa: E402
                                    READOUT_TEMPERATURE_V2, Place,
                                    feature_dim_slice)
from matching.m70.continuity import dim_agreement  # noqa: E402

ARM_A_CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE")
FLOOR_POINTS = 0.01  # B >= A - 1.0pt TPR@1%FPR


# ------------------------------------------------------------------ io
def _load_pairs(mining_dir: str, stem: str) -> List[dict]:
    path = os.path.join(mining_dir, "%s_pairs.jsonl" % stem)
    if not os.path.exists(path):
        raise SystemExit("pairs file not found: %s" % path)
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_rots(mining_dir: str, stem: str) -> Dict[Tuple[int, int], float]:
    """(point_id, frame) -> consensus-affine rotation (rad) from the
    mined rows (Arm A pair-estimated frame_angle).  Missing rows file
    -> empty map (0.0 fallback, caller-visible via coverage print)."""
    path = os.path.join(mining_dir, "%s_rows.jsonl" % stem)
    out: Dict[Tuple[int, int], float] = {}
    if not os.path.exists(path):
        print("  [warn] no rows file for %s; Arm A rotation = 0"
              % stem, file=sys.stderr)
        return out
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            A = np.asarray(r["independent_affine"], dtype=np.float64).reshape(2, 3)
            out[(int(r["point_id"]), int(r["frame"]))] = float(
                tracks.decompose_affine(A)[0])
    return out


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
def _place(x, y, rad, angle):
    return Place(place_id="atom", view_id="atom:0", object_id="session",
                 landmark="sample", anchor=(float(x), float(y)),
                 centroid=(float(x), float(y)), extent=float(rad),
                 frame_angle=float(angle), r_norm=0.0, theta=0.0,
                 curvature_norm=0.0, n_rings=2, n_sectors=8)


class _SessionData:
    """Per-endpoint cache: v3 forms + v2 readouts @angle0 and @pair-rot."""

    def __init__(self) -> None:
        # key -> (forms, v2@0, {rotkey: v2})
        self.endpoints: Dict[Tuple[int, float, float, float], Tuple] = {}

    @staticmethod
    def key(frame, x, y, radius):
        return (int(frame), float(x), float(y), float(radius))

    def forms(self, frame, x, y, radius):
        return self.endpoints[self.key(frame, x, y, radius)][0]

    def v2(self, frame, x, y, radius, rotkey: float = 0.0):
        _f, v0, vrot = self.endpoints[self.key(frame, x, y, radius)]
        return vrot.get(round(float(rotkey), 4), v0)


def _extract_session(video_path: str, recs: List[dict],
                     needed_rots: Dict[Tuple, set]) -> _SessionData:
    wanted: Dict[int, List[Tuple[float, float, float]]] = {}
    for r in recs:
        for fr, x, y in ((r["frame_a"], r["x_a"], r["y_a"]),
                         (r["frame_b"], r["x_b"], r["y_b"])):
            lst = wanted.setdefault(int(fr), [])
            item = (float(x), float(y), float(r["radius"]))
            if item not in lst:
                lst.append(item)
    data = _SessionData()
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
            L, A, B = PM._rgb_to_lab(rgb)
            by_radius: Dict[float, List[Tuple[float, float]]] = {}
            for (x, y, rad) in pts:
                by_radius.setdefault(rad, []).append((x, y))
            for rad, xy_list in by_radius.items():
                grey, _s, _x, _y, grad_mag = PM.smoothed_grey_grad(
                    rgb, rad)
                pre = PM._view_precompute(grey, rgb, rad)
                for (x, y) in xy_list:
                    forms = V3.extract_forms(pre, (x, y), rad)
                    key = data.key(frame_idx, x, y, rad)

                    def v2at(angle):
                        r2 = PM._readouts_v2_for(
                            place=_place(x, y, rad, angle), grey=grey,
                            grad_mag=grad_mag, L=L, A=A, B=B,
                            support_r=rad, rgb=rgb, view_precomputed=pre)
                        return (r2.boundary, r2.colour, r2.surface)

                    vrot = {rk: v2at(rk) for rk in
                            sorted(needed_rots.get(key, ())) if rk != 0.0}
                    data.endpoints[key] = (forms, v2at(0.0), vrot)
    finally:
        cap.release()
    missing = sorted(wanted)
    if missing:
        raise SystemExit("video %r ended before frames %s"
                         % (video_path, missing[:5]))
    return data


def _pair_rot(rots: Dict[Tuple[int, int], float], r: dict) -> float:
    return float(rots.get((int(r["point_id"]), int(r["frame_b"])), 0.0))


def _endpoints_of(data: _SessionData, r: dict, neg_idx: Optional[int],
                  recs: List[dict], rot: float = 0.0):
    """(forms_a, forms_b, v2_a@0, v2_b@rot) for a positive or negative.
    The b-side v2 readout is at the PAIR's estimated rotation."""
    rad = float(r["radius"])
    fa = data.forms(r["frame_a"], r["x_a"], r["y_a"], rad)
    va = data.v2(r["frame_a"], r["x_a"], r["y_a"], rad)
    if neg_idx is None:
        fb = data.forms(r["frame_b"], r["x_b"], r["y_b"], rad)
        vb = data.v2(r["frame_b"], r["x_b"], r["y_b"], rad, rot)
    else:
        s = recs[neg_idx]
        fb = data.forms(s["frame_b"], s["x_b"], s["y_b"], rad)
        vb = data.v2(s["frame_b"], s["x_b"], s["y_b"], rad, rot)
    return fa, fb, va, vb


def _obj(session: str, point_id) -> str:
    return "%s:%s" % (session, int(point_id))


# ------------------------------------------------------------------ Arm A
def _arm_a_agreement(channel: str, va: Tuple, vb: Tuple) -> float:
    idx = {"BOUNDARY": 0, "COLOUR": 1, "SURFACE": 2}[channel]
    a = np.asarray(va[idx], dtype=np.float64)
    b = np.asarray(vb[idx], dtype=np.float64)
    if channel == "COLOUR" and (a[7] > 0.5 or b[7] > 0.5):
        return 0.0  # abstained endpoint carries no colour measurement
    sl = feature_dim_slice(channel, "v2") or slice(None)
    scales = np.asarray(READOUT_SCALES_V2[channel], dtype=np.float64)[sl]
    return float(dim_agreement(a[sl] / scales, b[sl] / scales,
                               READOUT_TEMPERATURE_V2[channel]))


def _arm_a_abstained(channel: str, va: Tuple, vb: Tuple) -> bool:
    if channel != "COLOUR":
        return False
    return bool(va[1][7] > 0.5 or vb[1][7] > 0.5)


def _fit_arm_a(fit_rows, sessions, negs, rots_by_stem):
    """Returns (curves_matched, curves_zero): Arm A curves fitted on
    FIT with rotation-matched b readouts, and with frame_angle=0."""
    out = []
    for matched in (True, False):
        curves: Dict[str, Optional[object]] = {}
        for ch in ARM_A_CHANNELS:
            vals, labs, oa, ob = [], [], [], []
            for (stem, i) in fit_rows:
                recs, data = sessions[stem]
                r = recs[i]
                if ch not in (r.get("channels") or ()):
                    continue
                rot = _pair_rot(rots_by_stem[stem], r) if matched else 0.0
                fa, fb, va, vb = _endpoints_of(data, r, None, recs, rot)
                if not _arm_a_abstained(ch, va, vb):
                    vals.append(_arm_a_agreement(ch, va, vb))
                    labs.append(True)
                    oa.append(_obj(stem, r["point_id"]))
                    ob.append(_obj(stem, r["point_id"]))
                j = negs[stem].get(i)
                if j is not None:
                    fa2, fb2, va2, vb2 = _endpoints_of(
                        data, r, j, recs, rot)
                    if not _arm_a_abstained(ch, va2, vb2):
                        vals.append(_arm_a_agreement(ch, va2, vb2))
                        labs.append(False)
                        oa.append(_obj(stem, r["point_id"]))
                        ob.append(_obj(stem, recs[j]["point_id"]))
            if labs.count(True) < FA.MIN_PAIRS_PER_CURVE \
                    or labs.count(False) < FA.MIN_PAIRS_PER_CURVE:
                curves[ch] = None
                continue
            c = fit_evidence(vals, labs, oa, ob, ch, "raw")
            curves[ch] = None if (int(sum(c.n_same)) == 0
                                  and int(sum(c.n_cross)) == 0) else c
        out.append(curves)
    return out[0], out[1]


# ------------------------------------------------------------------- main
def build(mining_dir: str, videos: Dict[str, str], smoke: List[str],
          seed: int, out_path: str,
          split_overrides=None) -> FA.AtomsFit:
    stems = sorted(videos)
    rng = np.random.default_rng(int(seed))
    sessions: Dict[str, Tuple[List[dict], _SessionData]] = {}
    rots_by_stem: Dict[str, Dict[Tuple[int, int], float]] = {}
    negs: Dict[str, Dict[int, int]] = {}
    metas, all_records = [], []
    for stem in stems:
        recs = _load_pairs(mining_dir, stem)
        if not recs:
            raise SystemExit("no pairs in %s" % stem)
        group = recs[0].get("instance_group")
        metas.append((stem, group))
        all_records.extend(_pair_records(recs))
        rots = _load_rots(mining_dir, stem)
        rots_by_stem[stem] = rots
        neg = _make_negatives(recs, rng)
        negs[stem] = neg
        # rotation-matched b-readouts needed per endpoint (positives
        # at their own pair rot; negatives at the positive's rot)
        needed: Dict[Tuple, set] = {}
        for i, r in enumerate(recs):
            rk = round(_pair_rot(rots, r), 4)
            kb = _SessionData.key(r["frame_b"], r["x_b"], r["y_b"],
                                  float(r["radius"]))
            needed.setdefault(kb, set()).add(rk)
            j = neg.get(i)
            if j is not None:
                s = recs[j]
                kb2 = _SessionData.key(s["frame_b"], s["x_b"], s["y_b"],
                                       float(s["radius"]))
                needed.setdefault(kb2, set()).add(rk)
        sessions[stem] = (recs, _extract_session(videos[stem], recs,
                                                 needed))
        print("[%s] %d pairs, %d endpoints extracted"
              % (stem, len(recs), len(sessions[stem][1].endpoints)),
              file=sys.stderr)
    split_map = tracks.assign_splits(metas, smoke_sessions=smoke)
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
            fa, fb, _va, _vb = _endpoints_of(data, r, None, recs)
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
                fa2, fb2, _va2, _vb2 = _endpoints_of(data, r, j, recs)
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
        basis_version=V3.BASIS_VERSION, mode="raw-only",
        global_mean=mean, global_spread=spread,
        temperature_v3=temperature, kernel_temperature=kernel_temp,
        min_dims=dict(V3.MIN_DIMS),
        curves_raw=curves, counts=counts, split_map=dict(split_map))
    artifact.save(out_path)
    print("wrote %s" % out_path, file=sys.stderr)
    for f in FA.FORMS:
        c = counts[f]
        print("  %-18s pos=%-6d neg=%-6d abstain=%-5d Tk=%.4f T=%.4f "
              "curve=%s"
              % (f, c["n_pos"], c["n_neg"], c["n_abstain"],
                 kernel_temp[f], temperature[f],
                 "FITTED" if c["fitted"] else "ABSTAIN"))

    # ---- Arm A + DEV evaluation -------------------------------------
    arm_a_m, arm_a_0 = _fit_arm_a(fit_identity_rows, sessions, negs,
                                  rots_by_stem)
    _evaluate_dev(artifact, arm_a_m, arm_a_0, stems, sessions, negs,
                  rots_by_stem, split_map)
    return artifact


def _evaluate_dev(artifact, arm_a_m, arm_a_0, stems, sessions, negs,
                  rots_by_stem, split_map) -> None:
    dev_rows = [(stem, i) for stem in stems if split_map[stem] == "dev"
                for i, r in enumerate(sessions[stem][0])
                if r.get("use_for_identity")]
    print("\nDEV evaluation (Arm B = L_c^raw vs Arm A = v2 calibration):")
    print("  abstained pairs are excluded from scored lists; coverage "
          "= scored/total positives")
    if not dev_rows:
        print("  (no dev pairs)")
        return
    print("  %-9s %6s %6s | %-18s | %-10s | %-18s | %-18s | %s"
          % ("channel", "npos", "nneg", "ArmB cov/TPR", "ArmB-raw",
             "ArmA-rot", "ArmA-zero", "floor"))
    for ch in ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT"):
        sb, sa_m, sa_0 = [], [], []
        nb, na_m, na_0 = [], [], []
        # [Part 1.2] raw (pre-curve) diagnostic PER FORM over the
        # curve-eligible subset, scores normalized by T_c so pooling
        # across forms (BOUNDARY-full vs -collapsed) is scale-aligned.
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
            rot = _pair_rot(rots_by_stem[stem], r)
            fa, fb, va, vb_rot = _endpoints_of(data, r, None, recs, rot)
            _frm, _d = artifact.form_distance(ch, fa, fb)
            raw_tot_p[_frm] = raw_tot_p.get(_frm, 0) + 1
            if _d is not None and artifact.curves_raw.get(_frm) is not None:
                raw_p.setdefault(_frm, []).append(
                    -float(_d) / artifact.temperature_v3[_frm])
            _f0, _f1, _va0, vb_0 = _endpoints_of(data, r, None, recs, 0.0)
            tot_p += 1
            s = artifact.score(ch, fa, fb)
            if s is not None:
                sb.append(s)
            if ch in ARM_A_CHANNELS:
                if not _arm_a_abstained(ch, va, vb_rot):
                    sa_m.append(float(arm_a_m[ch].score(
                        _arm_a_agreement(ch, va, vb_rot)))
                        if arm_a_m.get(ch) is not None else 0.0)
                if not _arm_a_abstained(ch, va, vb_0):
                    sa_0.append(float(arm_a_0[ch].score(
                        _arm_a_agreement(ch, va, vb_0)))
                        if arm_a_0.get(ch) is not None else 0.0)
            j = negs[stem].get(i)
            if j is not None:
                tot_n += 1
                fa2, fb2, va2, vb2_rot = _endpoints_of(data, r, j, recs,
                                                       rot)
                _g0, _g1, _w0, vb2_0 = _endpoints_of(data, r, j, recs, 0.0)
                s2 = artifact.score(ch, fa2, fb2)
                if s2 is not None:
                    nb.append(s2)
                _frm2, _d2 = artifact.form_distance(ch, fa2, fb2)
                raw_tot_n[_frm2] = raw_tot_n.get(_frm2, 0) + 1
                if _d2 is not None and artifact.curves_raw.get(_frm2) is not None:
                    raw_n.setdefault(_frm2, []).append(
                        -float(_d2) / artifact.temperature_v3[_frm2])
                if ch in ARM_A_CHANNELS:
                    if not _arm_a_abstained(ch, va2, vb2_rot):
                        na_m.append(float(arm_a_m[ch].score(
                            _arm_a_agreement(ch, va2, vb2_rot)))
                            if arm_a_m.get(ch) is not None else 0.0)
                    if not _arm_a_abstained(ch, va2, vb2_0):
                        na_0.append(float(arm_a_0[ch].score(
                            _arm_a_agreement(ch, va2, vb2_0)))
                            if arm_a_0.get(ch) is not None else 0.0)
        if tot_p == 0 or tot_n == 0:
            print("  %-9s  no dev pairs" % ch)
            continue
        cov_b = len(sb) / tot_p
        tpr_b = FA.tpr_at_fpr(sb, nb)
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
        if ch in ARM_A_CHANNELS:
            cov_am = len(sa_m) / tot_p
            tpr_am = FA.tpr_at_fpr(sa_m, na_m)
            tpr_a0 = FA.tpr_at_fpr(sa_0, na_0)
            verdict = "PASS" if tpr_b >= tpr_am - FLOOR_POINTS else "STOP"
            print("  %-9s %6d %6d | %.3f/%-12.4f | raw %.4f (all %.4f) "
                  "| %.3f/%-12.4f "
                  "| %s/%-12.4f | %s (B>=Arot-1pt)"
                  % (ch, tot_p, tot_n, cov_b, tpr_b, tpr_raw, all_raw,
                     cov_am, tpr_am,
                     len(sa_0) / tot_p, tpr_a0, verdict))
            if len(raw_tot_p) > 1:
                print("    raw-per-form: %s [ArmB all-pair %.4f]"
                      % (_per_form_lines(), all_b))
        else:
            print("  %-9s %6d %6d | %.3f/%-12.4f | raw %.4f (all %.4f) "
                  "| %-18s | %-18s | "
                  "ArmB only" % (ch, tot_p, tot_n, cov_b, tpr_b, tpr_raw,
                                 all_raw, "-", "-"))
            if len(raw_tot_p) > 1:
                print("    raw-per-form: %s [ArmB all-pair %.4f]"
                      % (_per_form_lines(), all_b))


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
                      help="Part 2.5b full mode (stub)")
    args = ap.parse_args(argv)
    if args.full:
        print("full mode is Part 2.5b (stub, not implemented in 2.5a)",
              file=sys.stderr)
        return 2
    videos: Dict[str, str] = {}
    for item in args.video:
        if "=" not in item:
            ap.error("--video expects STEM=PATH, got %r" % item)
        k, v = item.split("=", 1)
        videos[k.strip()] = v.strip()
    if not videos:
        ap.error("at least one --video STEM=PATH is required")
    out = args.out or os.path.join(args.mining, "atoms_fit_raw.json")
    build(args.mining, videos, list(args.smoke or ()), args.seed, out,
          split_overrides=list(args.split_override or ()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
