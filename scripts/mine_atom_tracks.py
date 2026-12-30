#!/usr/bin/env python3
"""Mine LK track pairs for Percept6 Learned Atoms (Part 2).

The ONLY place cv2 (PyrLK) is used - strictly scripts-only,
single-threaded for determinism.  Detector + all schema/pairing
rules live in ``matching/atoms/`` (pure NumPy/SciPy); this script
is glue: decode frames, step LK chains frame-to-frame, and at
each keyframe hand detections + LK endpoints + patch photometric
deltas to ``tracks.SessionBuilder``.  Zero masks (enforced by the
library, fail-closed).

Usage:
    python scripts/mine_atom_tracks.py cat1.mov cat3.mov cat5.mov \
        --out atoms_mining --max-frames 300
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict

import numpy as np

import cv2  # scripts-only: never import from matching/atoms
cv2.setNumThreads(1)

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

import mechanisms.learned_atoms.detector as detector
import mechanisms.learned_atoms.tracks as tracks

LK_WIN = (25, 25)
LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)

#: spec v11.0 dual FB gates: per-step chain max <= 1.0 px (the
#: builder's step_fb_err gate) AND direct keyframe->frame->
#: keyframe LK FB <= 1.5 px across the whole gap.  The direct
#: error is folded onto the step scale (direct * 1.0/1.5) so the
#: single schema field enforces both.  A direct track that LK
#: cannot measure at all (status=0, common on legitimately
#: deforming texture) folds NOTHING: absence of a measurement is
#: not a bad measurement, and the chained per-step FB remains
#: the fallback evidence.
KF_DIRECT_FB_MAX = 1.5
STEP_FB_MAX_LK = 1.0
_KF_FB_SCALE = STEP_FB_MAX_LK / KF_DIRECT_FB_MAX
_KF_FB_CAP = 3.0 * KF_DIRECT_FB_MAX


def _to_grey(frame_bgr: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return g.astype(np.float32) / 255.0


_OFFSET_CACHE: Dict = {}


def _disk_offsets(radius: float, stride: int = 2) -> np.ndarray:
    key = (float(radius), int(stride))
    if key not in _OFFSET_CACHE:
        r = int(np.ceil(radius))
        yy, xx = np.mgrid[-r:r + 1:stride, -r:r + 1:stride]
        m = (xx.astype(np.float64) ** 2 + yy.astype(np.float64) ** 2
             <= float(radius) ** 2)
        _OFFSET_CACHE[key] = np.column_stack(
            [xx[m].astype(int), yy[m].astype(int)])
    return _OFFSET_CACHE[key]


def _photo_deltas(log_a: np.ndarray, log_b: np.ndarray,
                  grey_a: np.ndarray, grey_b: np.ndarray,
                  anchor_pos: dict, incoming: dict,
                  radii: dict) -> Dict[int, float]:
    """Median |d log-lum| over each point's disk (both-valid pixels),
    comparing the PREVIOUS KEYFRAME patch at the anchor row position
    vs the CURRENT keyframe.  Two motion compensations are computed
    and the SMALLER median taken [Audit C9]: (a) global-affine warp
    of the current frame into the previous keyframe, both patches
    sampled at the anchor (accurate for camera motion, but a
    single global warp mis-aligns a moving foreground); (b) the
    current patch sampled at the point's own LK ENDPOINT (per-point
    motion, but edge-sensitive).  Genuine exposure/blur change
    raises BOTH medians, so the min stays sensitive to real
    photometric change while suppressing motion artifacts.

    MEDIAN, not mean: exposure/blur shifts move the whole disk,
    while a few-px endpoint error on high-frequency texture moves
    only edge pixels - the median responds to the former and is
    robust to the latter.  Shadow pixels (grey <= 0.01 in either
    frame) are excluded so log-noise in the dark cannot masquerade
    as photometric change."""
    h, w = log_a.shape
    out: Dict[int, float] = {}
    pids_all = [p for p in incoming if p in anchor_pos]
    if len(pids_all) >= 3:
        try:
            A = tracks.fit_affine_ls(
                np.array([anchor_pos[p] for p in pids_all],
                         dtype=np.float64),
                np.array([(incoming[p][0], incoming[p][1])
                          for p in pids_all], dtype=np.float64))
            log_bw = cv2.warpAffine(
                log_b, A.astype(np.float64), (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE)
            grey_bw = cv2.warpAffine(
                grey_b, A.astype(np.float64), (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE)
        except Exception:
            log_bw, grey_bw = log_b, grey_b
    else:
        log_bw, grey_bw = log_b, grey_b
    by_radius: Dict[float, list] = {}
    for pid, (ex, ey, _fb) in incoming.items():
        by_radius.setdefault(float(radii[pid]), []).append(pid)
    for radius, pids in by_radius.items():
        offs = _disk_offsets(radius)
        ox, oy = offs[:, 0][None, :], offs[:, 1][None, :]
        ax = np.array([anchor_pos[p][0] for p in pids])[:, None]
        ay = np.array([anchor_pos[p][1] for p in pids])[:, None]
        bx = np.array([incoming[p][0] for p in pids])[:, None]
        by = np.array([incoming[p][1] for p in pids])[:, None]
        xa, ya = np.round(ax).astype(int) + ox, np.round(ay).astype(int) + oy
        xb, yb = np.round(bx).astype(int) + ox, np.round(by).astype(int) + oy
        va = (xa >= 0) & (xa < w) & (ya >= 0) & (ya < h)
        both = va
        la = log_a[np.clip(ya, 0, h - 1), np.clip(xa, 0, w - 1)]
        lb = log_bw[np.clip(ya, 0, h - 1), np.clip(xa, 0, w - 1)]
        ga = grey_a[np.clip(ya, 0, h - 1), np.clip(xa, 0, w - 1)]
        gb = grey_bw[np.clip(ya, 0, h - 1), np.clip(xa, 0, w - 1)]
        ok = both & (ga > 0.01) & (gb > 0.01)
        diff = np.where(ok, np.abs(lb - la), np.nan)
        cnt = ok.sum(axis=1)
        with np.errstate(all="ignore"):
            med = np.nanmedian(diff, axis=1)
        # (b) endpoint-sampled comparison on the unwarped frame
        vb = (xb >= 0) & (xb < w) & (yb >= 0) & (yb < h)
        lb2 = log_b[np.clip(yb, 0, h - 1), np.clip(xb, 0, w - 1)]
        gb2 = grey_b[np.clip(yb, 0, h - 1), np.clip(xb, 0, w - 1)]
        ok2 = va & vb & (ga > 0.01) & (gb2 > 0.01)
        diff2 = np.where(ok2, np.abs(lb2 - la), np.nan)
        cnt2 = ok2.sum(axis=1)
        with np.errstate(all="ignore"):
            med2 = np.nanmedian(diff2, axis=1)
        for i, pid in enumerate(pids):
            cands = []
            if cnt[i] >= 8 and np.isfinite(med[i]):
                cands.append(float(med[i]))
            if cnt2[i] >= 8 and np.isfinite(med2[i]):
                cands.append(float(med2[i]))
            out[pid] = min(cands) if cands else 0.0
    return out


def _lk_step(prev_grey_u8: np.ndarray, grey_u8: np.ndarray,
             active: dict, chain_fb: dict):
    """One PyrLK step + backward check; updates active/chain_fb in place."""
    if not active:
        return
    pids = sorted(active)
    pts = np.array([active[p] for p in pids], dtype=np.float32).reshape(-1, 1, 2)
    nxt, status, _err = cv2.calcOpticalFlowPyrLK(
        prev_grey_u8, grey_u8, pts, None, winSize=LK_WIN, maxLevel=3,
        criteria=LK_CRITERIA)
    if nxt is None or status is None:
        active.clear()
        chain_fb.clear()
        return
    back, bstatus, _e2 = cv2.calcOpticalFlowPyrLK(
        grey_u8, prev_grey_u8, nxt, None, winSize=LK_WIN, maxLevel=3,
        criteria=LK_CRITERIA)
    if back is None or bstatus is None:
        active.clear()
        chain_fb.clear()
        return
    nxt2 = nxt.reshape(-1, 2).astype(np.float64)
    back2 = back.reshape(-1, 2).astype(np.float64) if back is not None \
        else np.full_like(nxt2, np.nan)
    fb = np.linalg.norm(back2 - pts.reshape(-1, 2).astype(np.float64),
                        axis=1)
    ok = (status.reshape(-1).astype(bool)
          & bstatus.reshape(-1).astype(bool) & np.isfinite(fb))
    new_active, new_fb = {}, {}
    for i, pid in enumerate(pids):
        if ok[i]:
            new_active[pid] = nxt2[i]
            new_fb[pid] = max(float(chain_fb.get(pid, 0.0)), float(fb[i]))
    active.clear()
    active.update(new_active)
    chain_fb.clear()
    chain_fb.update(new_fb)


def _direct_kf_fb(prev_kf_u8: np.ndarray, grey_u8: np.ndarray,
                  anchor_pos: dict, incoming: dict) -> Dict[int, float]:
    """Direct prev-keyframe -> current -> prev-keyframe LK FB errors
    (px) for the fed chains, seeded at their ANCHOR positions.
    Catches smooth multi-frame drift that the per-step FB max
    cannot see.  Only MEASURABLE tracks are reported: a failed
    direct track (expected on deforming texture even for perfect
    chains) is omitted so the caller folds nothing - the chained
    per-step FB remains the fallback evidence, not a cap penalty."""
    pids = sorted(incoming)
    if not pids:
        return {}
    pts0 = np.array([anchor_pos[p] for p in pids],
                    dtype=np.float32).reshape(-1, 1, 2)
    fwd, st, _e = cv2.calcOpticalFlowPyrLK(
        prev_kf_u8, grey_u8, pts0, None, winSize=LK_WIN, maxLevel=3,
        criteria=LK_CRITERIA)
    if fwd is None or st is None:
        return {}
    back, bst, _e2 = cv2.calcOpticalFlowPyrLK(
        grey_u8, prev_kf_u8, fwd, None, winSize=LK_WIN, maxLevel=3,
        criteria=LK_CRITERIA)
    if back is None or bst is None:
        return {}
    fb = np.linalg.norm(
        back.reshape(-1, 2).astype(np.float64)
        - pts0.reshape(-1, 2).astype(np.float64), axis=1)
    ok = (st.reshape(-1).astype(bool) & bst.reshape(-1).astype(bool)
          & np.isfinite(fb))
    return {p: float(min(fb[i], _KF_FB_CAP))
            for i, p in enumerate(pids) if ok[i]}


def mine_video(path: str, *, gap: int = 8, stride: int = 1,
               max_frames=None, max_points_per_tier: int = 700,
               grid_spacing_frac: float = 1.25,
               instance_group=None, labelled: bool = True,
               max_carried_streak: int = 3):
    session_id = os.path.splitext(os.path.basename(path))[0]
    group = (instance_group if instance_group is not None
             else (session_id if labelled else None))
    builder = tracks.SessionBuilder(session_id, group)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit("cannot open video %r" % path)
    active: dict = {}
    chain_fb: dict = {}
    anchor_pos: dict = {}
    radii: dict = {}
    carried_streak: dict = {}
    prev_grey_u8 = None
    prev_kf_log = None
    prev_kf_grey = None
    prev_kf_u8 = None
    frame_idx = -1
    proc_idx = -1
    n_keyframes = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if max_frames is not None and frame_idx >= int(max_frames):
                break
            if stride > 1 and frame_idx % stride:
                continue
            proc_idx += 1
            grey = _to_grey(frame)
            grey_u8 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            #: keyframes counted in PROCESSED frames: with stride>1
            #: the old frame_idx % gap test silently stretched the
            #: gap to lcm(gap, stride).
            is_kf = (proc_idx % max(1, gap) == 0)
            if prev_grey_u8 is not None and active:
                _lk_step(prev_grey_u8, grey_u8, active, chain_fb)
            prev_grey_u8 = grey_u8
            if not is_kf:
                continue
            n_keyframes += 1
            dets = detector.detect(
                grey, max_points_per_tier=max_points_per_tier,
                grid_spacing_frac=grid_spacing_frac)
            if n_keyframes == 1:
                rows = builder.add_keyframe(frame_idx, dets)
            else:
                incoming = {pid: (float(xy[0]), float(xy[1]),
                                  float(chain_fb.get(pid, 0.0)))
                            for pid, xy in active.items()
                            if pid in anchor_pos}
                direct_fb = _direct_kf_fb(prev_kf_u8, grey_u8,
                                          anchor_pos, incoming)
                incoming = {
                    pid: (x, y, max(
                        fb, direct_fb[pid] * _KF_FB_SCALE)
                        if pid in direct_fb else fb)
                    for pid, (x, y, fb) in incoming.items()}
                log_b = np.log(np.maximum(grey, 1e-3))
                pdeltas = _photo_deltas(prev_kf_log, log_b, prev_kf_grey,
                                        grey, anchor_pos, incoming, radii)
                rows = builder.add_keyframe(frame_idx, dets,
                                            incoming=incoming,
                                            photo_deltas=pdeltas)
            prev_kf_log = np.log(np.maximum(grey, 1e-3))
            prev_kf_grey = grey
            prev_kf_u8 = grey_u8
            active = {r.point_id: np.array([r.x, r.y], dtype=np.float64)
                      for r in rows}
            chain_fb = {r.point_id: 0.0 for r in rows}
            anchor_pos = {r.point_id: (float(r.x), float(r.y))
                          for r in rows}
            radii = {r.point_id: float(r.radius) for r in rows}
            carried_streak = {
                r.point_id: (carried_streak.get(r.point_id, 0) + 1
                             if r.carried else 0) for r in rows}
            # retire chains LK keeps alive but the detector has not
            # re-found for several keyframes (zombie bound)
            for pid in [p for p, s in carried_streak.items()
                        if s >= int(max_carried_streak)]:
                active.pop(pid, None)
                anchor_pos.pop(pid, None)
                radii.pop(pid, None)
                chain_fb.pop(pid, None)
            if n_keyframes % 10 == 0:
                print("  [%s] keyframe %d (frame %d): %d rows, "
                      "%d pairs so far" % (session_id, n_keyframes,
                                           frame_idx, len(builder.rows),
                                           len(builder.pairs)),
                      file=sys.stderr)
    finally:
        cap.release()
    rows, pairs = builder.finalize()
    return session_id, rows, pairs


def _write_jsonl(path: str, records) -> None:
    import dataclasses
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(dataclasses.asdict(rec)) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default="atoms_mining")
    ap.add_argument("--gap", type=int, default=8,
                    help="keyframe gap in frames")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--max-points-per-tier", type=int, default=700)
    ap.add_argument("--grid-spacing-frac", type=float, default=1.25)
    ap.add_argument("--max-carried-streak", type=int, default=3)
    ap.add_argument("--unlabelled", action="store_true",
                    help="instance_group=None (fit-view-spread only)")
    ap.add_argument("--group", action="append", default=[],
                    metavar="STEM=GROUP",
                    help="map a video stem to an instance_group "
                         "(repeatable; default: stem itself)")
    args = ap.parse_args(argv)
    group_map: Dict[str, str] = {}
    for item in args.group:
        if "=" not in item:
            ap.error("--group expects STEM=GROUP, got %r" % item)
        k, v = item.split("=", 1)
        group_map[k.strip()] = v.strip()
    os.makedirs(args.out, exist_ok=True)
    sessions, all_pairs = [], []
    for path in args.videos:
        stem = os.path.splitext(os.path.basename(path))[0]
        sid, rows, pairs = mine_video(
            path, gap=args.gap, stride=args.stride,
            max_frames=args.max_frames,
            max_points_per_tier=args.max_points_per_tier,
            grid_spacing_frac=args.grid_spacing_frac,
            instance_group=group_map.get(stem),
            labelled=not args.unlabelled,
            max_carried_streak=args.max_carried_streak)
        _write_jsonl(os.path.join(args.out, "%s_rows.jsonl" % sid), rows)
        _write_jsonl(os.path.join(args.out, "%s_pairs.jsonl" % sid), pairs)
        sessions.append(sid)
        all_pairs.extend(pairs)
        carried = sum(1 for r in rows if r.carried)
        print("%s: rows=%d (carried=%d, support=%d) pairs=%d"
              % (sid, len(rows), carried, tracks.support_count(rows),
                 len(pairs)))
    report = tracks.yield_report(all_pairs, sessions)
    print("\nper-session per-channel positives:")
    for s in sessions:
        print("  %-8s %s" % (s, {c: report.counts[(s, c)]
                                 for c in tracks.CHANNELS}))
    print("median positives/channel/session: %s" % report.medians)
    low = [c for c, v in report.medians.items() if v < 50]
    if low:
        print("WARNING: median < 50 for %s - yield below Part-2 "
              "smoke criterion" % ", ".join(low))
        return 2
    print("smoke criterion met (all channel medians >= 50)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
