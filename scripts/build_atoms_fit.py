#!/usr/bin/env python3
"""Build frozen Learned Atoms FIT artifacts (Part 2.5a raw mode).

Reads mined pair JSONL from ``scripts/mine_atom_tracks.py`` plus the
source videos, extracts v3 forms (and v2 readouts for Arm A) at every
pair endpoint, and fits - on the FIT split ONLY (instance_group
disjoint splits via ``tracks.assign_splits``, fail-closed hygiene):

* per-form ``global_mean`` / ``global_spread`` over FIT blocks
  (unlabelled FIT sessions contribute globals/view-spread only),
* per-form ``READOUT_TEMPERATURE_V3`` (label-free bisection),
* per-form raw LLR curves ``L_c^raw`` (abstain < 200 pos + 200 neg).

Negatives are deterministic within-session mismatches: for each
positive pair, one endpoint-matched other point (same frame pair +
radius tier, spatially > 2.5 radii away), seeded RNG.  Objects for
calibration support are ``session:point_id``.

Also reports Arm B (``L_c^raw``) vs Arm A (v2 calibration:
READOUT_SCALES_V2 + READOUT_TEMPERATURE_V2 agreement curves fitted
the same way on FIT) TPR@1%FPR on DEV against the frozen floor
``B >= A - 1.0pt``.  Zero masks throughout (enforced by the library).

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


def _pair_records(recs: List[dict]) -> List[tracks.PairRecord]:
    out = []
    for r in recs:
        d = dict(r)
        d["channels"] = tuple(d.get("channels") or ())
        out.append(tracks.PairRecord(**d))
    return out


# ------------------------------------------------------------- extraction
class _SessionData:
    """Compact per-endpoint extraction cache for one session."""

    def __init__(self) -> None:
        # key (frame, x, y, radius) -> (forms dict, v2 tuple)
        self.endpoints: Dict[Tuple[int, float, float, float], Tuple] = {}

    def key(self, frame, x, y, radius):
        return (int(frame), float(x), float(y), float(radius))

    def forms(self, frame, x, y, radius):
        return self.endpoints[self.key(frame, x, y, radius)][0]

    def v2(self, frame, x, y, radius):
        return self.endpoints[self.key(frame, x, y, radius)][1]


def _extract_session(video_path: str, recs: List[dict]) -> _SessionData:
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
                pre = PM._v2_precompute(grey, rgb, rad)
                for (x, y) in xy_list:
                    forms = V3.extract_forms(pre, (x, y), rad)
                    place = Place(
                        place_id="atom", view_id="atom:0",
                        object_id="session", landmark="sample",
                        anchor=(float(x), float(y)),
                        centroid=(float(x), float(y)), extent=float(rad),
                        frame_angle=0.0, r_norm=0.0, theta=0.0,
                        curvature_norm=0.0, n_rings=2, n_sectors=8)
                    r2 = PM._readouts_v2_for(
                        place=place, grey=grey, grad_mag=grad_mag,
                        L=L, A=A, B=B, support_r=rad, rgb=rgb,
                        v2_precomputed=pre)
                    data.endpoints[data.key(frame_idx, x, y, rad)] = (
                        forms, (r2.boundary, r2.colour, r2.surface))
    finally:
        cap.release()
    missing = sorted(wanted)
    if missing:
        raise SystemExit("video %r ended before frames %s"
                         % (video_path, missing[:5]))
    return data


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


def _endpoints_of(data: _SessionData, r: dict, neg_idx: Optional[int],
                  recs: List[dict]):
    """(forms_a, forms_b, v2_a, v2_b) for a positive or its negative."""
    rad = float(r["radius"])
    fa = data.forms(r["frame_a"], r["x_a"], r["y_a"], rad)
    va = data.v2(r["frame_a"], r["x_a"], r["y_a"], rad)
    if neg_idx is None:
        fb = data.forms(r["frame_b"], r["x_b"], r["y_b"], rad)
        vb = data.v2(r["frame_b"], r["x_b"], r["y_b"], rad)
    else:
        s = recs[neg_idx]
        fb = data.forms(s["frame_b"], s["x_b"], s["y_b"], rad)
        vb = data.v2(s["frame_b"], s["x_b"], s["y_b"], rad)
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


def _fit_arm_a(fit_rows, sessions_data, negs) -> Dict[str, Optional[object]]:
    """rows: (session, rec_index) identity positives in FIT."""
    curves: Dict[str, Optional[object]] = {}
    for ch in ARM_A_CHANNELS:
        vals, labs, oa, ob = [], [], [], []
        for (stem, i) in fit_rows:
            r = sessions_data[stem][0][i]
            if ch not in (r.get("channels") or ()):
                continue
            fa, fb, va, vb = _endpoints_of(
                sessions_data[stem][1], r, None, sessions_data[stem][0])
            vals.append(_arm_a_agreement(ch, va, vb))
            labs.append(True)
            oa.append(_obj(stem, r["point_id"]))
            ob.append(_obj(stem, r["point_id"]))
            j = negs[stem].get(i)
            if j is not None:
                fa2, fb2, va2, vb2 = _endpoints_of(
                    sessions_data[stem][1], r, j, sessions_data[stem][0])
                vals.append(_arm_a_agreement(ch, va2, vb2))
                labs.append(False)
                oa.append(_obj(stem, r["point_id"]))
                ob.append(_obj(stem, sessions_data[stem][0][j]["point_id"]))
        if labs.count(True) < FA.MIN_PAIRS_PER_CURVE \
                or labs.count(False) < FA.MIN_PAIRS_PER_CURVE:
            curves[ch] = None
            continue
        c = fit_evidence(vals, labs, oa, ob, ch, "raw")
        curves[ch] = None if (int(sum(c.n_same)) == 0
                              and int(sum(c.n_cross)) == 0) else c
    return curves


# ------------------------------------------------------------------- main
def build(mining_dir: str, videos: Dict[str, str], smoke: List[str],
          seed: int, out_path: str) -> FA.AtomsFit:
    stems = sorted(videos)
    sessions_data: Dict[str, Tuple[List[dict], _SessionData]] = {}
    metas, all_records = [], []
    for stem in stems:
        recs = _load_pairs(mining_dir, stem)
        if not recs:
            raise SystemExit("no pairs in %s" % stem)
        group = recs[0].get("instance_group")
        metas.append((stem, group))
        all_records.extend(_pair_records(recs))
        sessions_data[stem] = (recs, _extract_session(videos[stem], recs))
        print("[%s] %d pairs, %d endpoints extracted"
              % (stem, len(recs), len(sessions_data[stem][1].endpoints)),
              file=sys.stderr)
    split_map = tracks.assign_splits(metas, smoke_sessions=smoke)
    tracks.assert_split_hygiene(all_records, split_map,
                                smoke_sessions=smoke)
    print("splits: %s" % split_map, file=sys.stderr)

    rng = np.random.default_rng(int(seed))
    negs = {stem: _make_negatives(sessions_data[stem][0], rng)
            for stem in stems}

    # ---- FIT globals (all FIT sessions; identity + view-spread) ----
    blocks_by_form: Dict[str, List[V3.V3Block]] = {f: [] for f in FA.FORMS}
    fit_identity_rows: List[Tuple[str, int]] = []
    for stem in stems:
        if split_map[stem] != "fit":
            continue
        recs, data = sessions_data[stem]
        for i, r in enumerate(recs):
            for (fr, x, y) in ((r["frame_a"], r["x_a"], r["y_a"]),
                               (r["frame_b"], r["x_b"], r["y_b"])):
                forms = data.forms(fr, x, y, float(r["radius"]))
                for f in FA.FORMS:
                    blocks_by_form[f].append(forms[f])
            if r.get("use_for_identity"):
                fit_identity_rows.append((stem, i))
    mean, spread = FA.compute_globals(blocks_by_form)

    # ---- FIT distances per form (identity pairs only) ----
    d_pos: Dict[str, List[Optional[float]]] = {f: [] for f in FA.FORMS}
    o_pos: Dict[str, List[Tuple[str, str]]] = {f: [] for f in FA.FORMS}
    d_neg: Dict[str, List[Optional[float]]] = {f: [] for f in FA.FORMS}
    o_neg: Dict[str, List[Tuple[str, str]]] = {f: [] for f in FA.FORMS}
    abstain: Dict[str, int] = {f: 0 for f in FA.FORMS}
    for (stem, i) in fit_identity_rows:
        recs, data = sessions_data[stem]
        r = recs[i]
        for ch in (r.get("channels") or ()):
            fa, fb, _va, _vb = _endpoints_of(data, r, None, recs)
            form = FA.select_form(ch, fa, fb)
            d = FA.raw_distance(fa[form], fb[form], spread[form],
                                V3.MIN_DIMS[form])
            if d is None:
                abstain[form] += 1
            d_pos[form].append(d)
            o_pos[form].append((_obj(stem, r["point_id"]),
                                _obj(stem, r["point_id"])))
            j = negs[stem].get(i)
            if j is not None:
                fa2, fb2, _va2, _vb2 = _endpoints_of(data, r, j, recs)
                form2 = FA.select_form(ch, fa2, fb2)
                d2 = FA.raw_distance(fa2[form2], fb2[form2],
                                     spread[form2], V3.MIN_DIMS[form2])
                if d2 is None:
                    abstain[form2] += 1
                d_neg[form2].append(d2)
                o_neg[form2].append(
                    (_obj(stem, r["point_id"]),
                     _obj(stem, recs[j]["point_id"])))
            else:
                # keep pos/neg form tallies aligned to chosen form
                d_neg[form].append(None)
                o_neg[form].append((_obj(stem, r["point_id"]),
                                    _obj(stem, r["point_id"])))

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
        temperature_v3=temperature, min_dims=dict(V3.MIN_DIMS),
        curves_raw=curves, counts=counts, split_map=dict(split_map))
    artifact.save(out_path)
    print("wrote %s" % out_path, file=sys.stderr)
    for f in FA.FORMS:
        c = counts[f]
        print("  %-18s pos=%-6d neg=%-6d abstain=%-5d T=%.4f curve=%s"
              % (f, c["n_pos"], c["n_neg"], c["n_abstain"],
                 temperature[f], "FITTED" if c["fitted"] else "ABSTAIN"))

    # ---- Arm A + DEV evaluation -------------------------------------
    arm_a = _fit_arm_a(fit_identity_rows, sessions_data, negs)
    _evaluate_dev(artifact, arm_a, stems, sessions_data, negs, split_map)
    return artifact


def _evaluate_dev(artifact, arm_a, stems, sessions_data, negs,
                  split_map) -> None:
    dev_rows = [(stem, i) for stem in stems if split_map[stem] == "dev"
                for i, r in enumerate(sessions_data[stem][0])
                if r.get("use_for_identity")]
    print("\nDEV evaluation (Arm B = L_c^raw vs Arm A = v2 calibration):")
    if not dev_rows:
        print("  (no dev pairs)")
        return
    print("  %-9s %7s %7s %9s %9s %9s %s"
          % ("channel", "npos", "nneg", "ArmB", "ArmA", "B-A", "floor"))
    for ch in ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT"):
        sb, sa, nb = [], [], []
        for (stem, i) in dev_rows:
            recs, data = sessions_data[stem]
            r = recs[i]
            if ch not in (r.get("channels") or ()):
                continue
            fa, fb, va, vb = _endpoints_of(data, r, None, recs)
            sb.append(artifact.score(ch, fa, fb) or 0.0)
            sa.append(0.0 if ch not in ARM_A_CHANNELS or
                      arm_a.get(ch) is None else
                      float(arm_a[ch].score(_arm_a_agreement(ch, va, vb))))
            j = negs[stem].get(i)
            if j is not None:
                fa2, fb2, va2, vb2 = _endpoints_of(data, r, j, recs)
                nb.append((artifact.score(ch, fa2, fb2) or 0.0,
                           0.0 if ch not in ARM_A_CHANNELS or
                           arm_a.get(ch) is None else
                           float(arm_a[ch].score(
                               _arm_a_agreement(ch, va2, vb2)))))
        if not sb or not nb:
            print("  %-9s  no scored dev pairs" % ch)
            continue
        tpr_b = FA.tpr_at_fpr(sb, [x[0] for x in nb])
        if ch in ARM_A_CHANNELS:
            tpr_a = FA.tpr_at_fpr(sa, [x[1] for x in nb])
            verdict = "PASS" if tpr_b >= tpr_a - FLOOR_POINTS else "STOP"
            print("  %-9s %7d %7d %9.4f %9.4f %+9.4f %s"
                  % (ch, len(sb), len(nb), tpr_b, tpr_a, tpr_b - tpr_a,
                     verdict + " (B>=A-1pt)"))
        else:
            print("  %-9s %7d %7d %9.4f %9s %9s %s"
                  % (ch, len(sb), len(nb), tpr_b, "-", "-", "ArmB only"))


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
    build(args.mining, videos, list(args.smoke or ()), args.seed, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
