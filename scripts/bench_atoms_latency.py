#!/usr/bin/env python3
"""[Part 4] Learned Atoms latency benchmark (scripts-only).

Single-thread CPU benchmark of the production comparison path -
v3 form extraction + coarse vocabulary assignment + masked
mixture comparison - at short sides 128px and 512px.  No LK
tracking anywhere (extraction is per-frame detection, outside
pytest).  Reports mean/p50 ms per component per frame plus
per-anchor / per-pair costs, the named CPU, and whether the
per-frame (extract+assign+compare) total meets the Part 4
budgets (<= 33 ms @ 128px, <= 100 ms @ 512px).  Numbers are
measured, never aspirational.

Usage:
    python scripts/bench_atoms_latency.py --video cat1.mov \
        --fit atoms_mining/atoms_fit_full.json --frames 10
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # scripts-only
cv2.setNumThreads(1)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import learned_atoms.detector as detector
import learned_atoms.fit_artifacts as FA
import learned_atoms.metric as ME
import learned_atoms.vocab as VO
import learned_atoms.v3_basis as V3
from channels_placemap.placemap_readouts import smoothed_grey_grad

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "LAYOUT")
TARGETS_MS = {128: 33.0, 512: 100.0}


def _cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.machine() or "unknown"


def _resize_short(frame_bgr, short_side):
    h, w = frame_bgr.shape[:2]
    s = float(short_side) / float(min(h, w))
    if abs(s - 1.0) < 1e-9:
        return frame_bgr
    return cv2.resize(frame_bgr, (int(round(w * s)), int(round(h * s))),
                      interpolation=cv2.INTER_AREA)


def _summ(xs):
    return {"mean_ms": round(float(statistics.mean(xs)), 3) if xs else None,
            "p50_ms": round(float(np.percentile(xs, 50)), 3) if xs else None,
            "n": len(xs)}


def bench_size(video, fit, vocab, metric, short_side, n_frames,
               anchors_per_tier, max_pairs):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit("cannot open video %r" % video)
    t_detect, t_extract, t_assign, t_compare = [], [], [], []
    n_anchors = n_pairs = n_scored = 0
    prev = None  # tier radius -> list of (xy, forms)
    used = 0
    try:
        while used < int(n_frames):
            ok, frame_bgr = cap.read()
            if not ok:
                break
            used += 1
            frame = _resize_short(frame_bgr, short_side)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            grey_u8 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            t0 = time.perf_counter()
            by_tier = detector.detect_by_tier(grey_u8)
            t_detect.append((time.perf_counter() - t0) * 1e3)

            radii = sorted(by_tier, reverse=True)
            cur = {}
            for r in radii:
                grey_sm = smoothed_grey_grad(rgb, r)[0]
                ms = V3.MultiScaleV3(grey_sm, rgb)
                lst = []
                for det in by_tier[r][: int(anchors_per_tier)]:
                    lst.append(((det.x, det.y), ms.forms((det.x, det.y), r)))
                cur[float(r)] = lst
            t_extract.append((time.perf_counter() - t0) * 1e3
                             - t_detect[-1])
            n_anchors += sum(len(v) for v in cur.values())

            # coarse assignment over every extracted anchor/form
            t0 = time.perf_counter()
            if vocab is not None:
                for lst in cur.values():
                    for _xy, forms in lst:
                        for f in FA.FORMS:
                            vocab.assign(forms[f], f, VO.LEVEL_COARSE)
            t_assign.append((time.perf_counter() - t0) * 1e3)

            # nearest-anchor consecutive-frame comparisons (coarse)
            t0 = time.perf_counter()
            scored_here = 0
            if prev is not None:
                made = 0
                for r, lst in cur.items():
                    prev_list = prev.get(r, [])
                    if not prev_list or made >= int(max_pairs):
                        continue
                    parr = np.array([xy for xy, _f in prev_list])
                    for xy, forms in lst:
                        if made >= int(max_pairs):
                            break
                        d = np.hypot(parr[:, 0] - xy[0], parr[:, 1] - xy[1])
                        j = int(np.argmin(d))
                        if float(d[j]) > 2.0 * r:
                            continue
                        made += 1
                        n_pairs += 1
                        for ch in CHANNELS:
                            res = metric.compare(
                                ch, prev_list[j][1], forms, ME.MODE_COARSE)
                            if res is not None and res.llr is not None:
                                scored_here += 1
            t_compare.append((time.perf_counter() - t0) * 1e3)
            n_scored += scored_here
            prev = cur
    finally:
        cap.release()

    def per(xs, denom):
        return round(float(statistics.mean(xs)) / denom, 4) \
            if xs and denom else None

    total = [(a + b + c) for a, b, c in
             zip(t_extract, t_assign, t_compare)]
    return {
        "short_side": int(short_side), "frames": used,
        "anchors": n_anchors, "pairs": n_pairs,
        "channel_scores_nonabstain": n_scored,
        "detect": _summ(t_detect),
        "extract": _summ(t_extract),
        "coarse_assign": _summ(t_assign),
        "compare": _summ(t_compare),
        "extract_assign_compare_total": _summ(total),
        "per_anchor_extract_assign_ms": per(
            [a + b for a, b in zip(t_extract, t_assign)],
            max(1, n_anchors // max(1, used))),
        "per_pair_compare_ms": per(t_compare, max(1, n_pairs // max(1, used - 1))) if used > 1 else None,
        "target_ms": TARGETS_MS.get(int(short_side)),
        "meets_target": (bool(total)
                         and float(statistics.mean(total))
                         <= TARGETS_MS.get(int(short_side), float("inf"))),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="cat1.mov")
    ap.add_argument("--fit", default="atoms_mining/atoms_fit_full.json")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--anchors-per-tier", type=int, default=60)
    ap.add_argument("--max-pairs-per-frame", type=int, default=200)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    fit = FA.AtomsFit.load(args.fit)
    vocab = VO.HierarchicalVocab.from_dict(fit.vocab) if fit.vocab else None
    metric = ME.MixtureMetric(fit, vocab=vocab)
    report = {
        "video": args.video, "fit": args.fit,
        "basis_version": fit.basis_version,
        "cpu": platform.processor() or _cpu_name(),
        "cpu_count": os.cpu_count(),
        "opencv_threads": 1,
        "anchors_per_tier_cap": int(args.anchors_per_tier),
        "sizes": {},
    }
    for short_side in (128, 512):
        report["sizes"][str(short_side)] = bench_size(
            args.video, fit, vocab, metric, short_side, args.frames,
            args.anchors_per_tier, args.max_pairs_per_frame)
    print(json.dumps(report, indent=1, sort_keys=True))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1,
                                             sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
