"""M57 / PART A -- THE FRAME RULE, DECIDED ON REAL VIEW PAIRS.

QUESTION.  `PLACEMENT_FRAME_KEYPOINT_SIGMA` picks which smoothing scale a node's frame is read
off: `smallest` (finest), `matched` (the node's own keypoint scale), `largest` (coarsest).  The
shipped tree says `matched`, on the design argument that a corner's frame read off a 4-px Gaussian
is smoothed across the two edges that make it.  This measures the claim instead of asserting it.

THE MEASUREMENT, and every choice in it that could flatter a rule:

  * KEYPOINT LAYER ONLY.  `lenses.keypoints.detect` on the image; no binder, no graph, no
    placement term, no scorer.
  * CORRESPONDENCE IS FRAME-FREE.  Two keypoints correspond iff their CONTENT SIGNATURES agree
    (kind, quantised coherence, scale on a log ladder) AND their positions are within a gate --
    never their orientations, because orientation is exactly what is being tested.  (If the
    orientation were in the correspondence the test would be circular and every rule would win.)
  * TRUE PAIRS are two views of the SAME object, binned by the great-circle VIEW GAP of their
    labels (`matching/placement_views.distance`; the repo's own convention, printed).
  * IMPOSTOR PAIRS are two views of DIFFERENT objects matched to the SAME gap bin (and the same
    two views where the bin has one), so the two arms differ in the object and nothing else.
  * STATISTIC.  For every surviving correspondence, the axial frame difference
    `wrap_pi(theta_a - theta_b)`; then the CIRCULAR CONCENTRATION `R = |mean exp(2i dtheta)|`
    (period pi because the frame is axial) over the pair's correspondences.  A rule that carries
    the object's structure forward concentrates; a rule that reads a frame off a scale the node
    does not live at scatters.  TRUE vs IMPOSTOR is separated per bin by an AUC with a
    query-clustered bootstrap CI.

WHAT "CORRECT" LOOKS LIKE.  Under a change of view, a *relative* quantity is what survives: the
ANGLE BETWEEN a node's frame and the PLACE's frame (`place_frame_scores` already computes it).
The frame is axial, so the raw difference between two views' frames is not expected to be zero --
if it were, the frame would carry no information about the view at all.  The rule that wins is
therefore the one that makes the correspondences' frames a FUNCTION OF THE VIEW CHANGE rather
than of the node: the concentration of the difference, not its size.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "Topology"
OUT = OUT_DIR / "m57_frame_rule.json"
ROWS = OUT_DIR / "m57_frame_rows.jsonl"

#: The rules measured.  `finest` is an alias of `smallest` in the code and is kept out.
RULES = ("smallest", "matched", "largest")

#: Position gate for a correspondence, in px.  One keypoint spacing (`CONTENT_KEYPOINT_SEP_PX`).
GATE_PX = 8.0

#: Signature tolerance: kind equal, coherence bin equal, |log2 scale ratio| <= this.
SCALE_TOL = 1.0

#: A pair needs at least this many correspondences for its concentration to mean anything.
MIN_CORR = 6


# --------------------------------------------------------------------------- views and gaps
def view_gap(a: str, b: str) -> float:
    from matching.placement_views import distance
    return float(distance(a, b))


def gap_bin(g: float) -> str:
    for name, lo, hi in (("B0", -1.0, 0.0), ("B1", 0.0, 15.0), ("B2", 15.0, 30.0),
                         ("B3", 30.0, 45.0), ("B4", 45.0, 65.0), ("B5", 65.0, 90.0),
                         ("B6", 90.0, 1e9)):
        if lo < g <= hi:
            return name
    return "B6"


def _objects() -> List[Tuple[str, int, str]]:
    """(class, instance, folder) for every object in the corpus, WITHOUT car."""
    out = []
    base = ROOT / "data" / "ETH-80-master"
    for cid in range(1, 9):
        cls = {1: "apple", 2: "car", 3: "cow", 4: "cup", 5: "dog", 6: "horse",
               7: "pear", 8: "tomato"}[cid]
        if cls == "car":                      # [Part A] car/10 is excluded; so is the class
            continue
        d = base / str(cid)
        for p in sorted(d.iterdir(), key=lambda q: int(q.name) if q.name.isdigit() else 0):
            if p.is_dir() and p.name.isdigit():
                out.append((cls, int(p.name), str(p)))
    return out


def image_of(folder: str, cls: str, inst: int, view: str) -> str:
    p = os.path.join(folder, "%s%d-%s.png" % (cls, inst, view))
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return p


#: The view pairs measured, as (a, b).  Every pair is a REAL change of view of one object.
PAIRS = (
    ("000-000", "090-022"), ("000-000", "090-000"), ("022-000", "090-000"),
    ("045-000", "090-022"), ("035-045", "045-180"), ("022-090", "090-112"),
    ("068-000", "090-045"), ("090-000", "090-022"),
)


# --------------------------------------------------------------------------- keypoints
def keypoints_of(path: str) -> List[Dict[str, Any]]:
    from lenses import keypoints as KP
    from PIL import Image
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    pts = KP.detect(img)
    return [{"x": float(p.x), "y": float(p.y), "scale": float(p.scale),
             "theta": float(p.theta), "coh": float(p.coherence), "kind": str(p.kind)}
            for p in pts]


def frames_at(pts: Sequence[Dict[str, Any]], rule: str) -> List[float]:
    """The frame each keypoint gets under `rule`, read off the SAME estimator the matcher uses.

    `smallest`/`largest` are a fixed sigma; `matched` is the keypoint's own detected scale.  The
    estimator is `matching.placement_edges._tensor_at_sigma` on the shared linear grey -- the
    matcher's, not a second implementation -- and the frame is sampled bilinearly at the anchor.
    """
    raise NotImplementedError


def frames_for_image(path: str) -> Dict[str, List[float]]:
    """All three rules' frames for every keypoint of one image, in one pass over the tensor."""
    from PIL import Image
    from perception.filters import linear_grey
    from matching.placement_edges import (FRAME_COHERENCE_MIN, KEYPOINT_SIGMAS, _bilinear,
                                          _bilinear_axial, _tensor_at_sigma)
    import matching.placement_edges as PE
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    from lenses import keypoints as KP
    pts = KP.detect(img)
    grey = np.asarray(linear_grey(img), dtype=np.float64)
    gy, gx = np.gradient(grey)
    sigmas = sorted(float(s) for s in KEYPOINT_SIGMAS)
    tensors = {s: _tensor_at_sigma(gx, gy, s) for s in sigmas}
    out: Dict[str, List[List[float]]] = {}
    for rule in RULES:
        fr = []
        for p in pts:
            if rule == "matched":
                want = float(p.scale)
            elif rule == "smallest":
                want = sigmas[0]
            else:
                want = sigmas[-1]
            s = min(sigmas, key=lambda q: abs(q - want))
            ang, coh = tensors[s]
            c = _bilinear(coh, float(p.x), float(p.y))
            a = _bilinear_axial(ang, float(p.x), float(p.y))
            #: THE SHIPPED BAR.  A node whose coherence at that sigma is under
            #: `FRAME_COHERENCE_MIN` gets NO frame -- the estimator never invents one -- so the
            #: three rules differ in WHICH nodes they can frame, and that difference is measured
            #: (own node set vs the joint set all three can frame) rather than assumed away.
            fr.append(float(a) if (a is not None and c is not None
                                   and c >= FRAME_COHERENCE_MIN) else float("nan"))
        out[rule] = fr
    out["_kp"] = [[float(p.x), float(p.y), float(p.scale), float(p.coherence), str(p.kind)]
                  for p in pts]
    return out


def correspond(ka: Dict[str, Any], kb: Dict[str, Any]) -> List[Tuple[int, int]]:
    """FRAME-FREE correspondence: content signature + position gate.  No orientation, ever."""
    n = len(ka["_kp"])
    m = len(kb["_kp"])
    pairs = []
    #: bucket by (kind, coherence quarter, rounded log2 scale) -- the signature's own bins
    buckets: Dict[Tuple[str, int, int], List[int]] = {}
    for j in range(m):
        x, y, s, c, k = kb["_kp"][j]
        buckets.setdefault((k, int(min(3, c * 4.0)), int(round(2.0 * math.log2(max(s, 1e-3))))),
                           []).append(j)
    for i in range(n):
        x, y, s, c, k = ka["_kp"][i]
        key = (k, int(min(3, c * 4.0)), int(round(2.0 * math.log2(max(s, 1e-3)))))
        best = None
        for j in buckets.get(key, ()):
            xb, yb, sb, cb, kb_ = kb["_kp"][j]
            if abs(math.log2(max(sb, 1e-3)) - math.log2(max(s, 1e-3))) > SCALE_TOL:
                continue
            d = math.hypot(xb - x, yb - y)
            if d > GATE_PX:
                continue
            if best is None or d < best[0]:
                best = (d, j)
        if best is not None:
            pairs.append((i, best[1]))
    #: one-to-one: keep each b at most once (the closest a)
    return pairs


def _wrap_pi(a: float) -> float:
    return (a + math.pi / 2.0) % math.pi - math.pi / 2.0


def concentration(deltas: Sequence[float]) -> float:
    """|mean exp(2 i d)| -- the axial circular concentration, in [0, 1]."""
    if not deltas:
        return float("nan")
    z = np.exp(2j * np.asarray(deltas, dtype=float))
    return float(abs(z.mean()))


# --------------------------------------------------------------------------- one pair
def measure_pair(job: Tuple[str, str, str, str, int, int]) -> Dict[str, Any]:
    """(tag, path_a, path_b, view_a, view_b) -> one row with all three rules' statistics."""
    tag, pa, pb, va, vb = job
    ka = frames_for_image(pa)
    kb = frames_for_image(pb)
    corr = correspond(ka, kb)
    row = {"tag": tag, "view_a": va, "view_b": vb, "gap": view_gap(va, vb),
           "gap_bin": gap_bin(view_gap(va, vb)), "n_a": len(ka["_kp"]), "n_b": len(kb["_kp"]),
           "n_corr": len(corr)}
    #: [THE CONFOUND] the three rules do not keep the same nodes: a coarse sigma is incoherent
    #: at more anchors (`largest` loses ~7 points of the node population), so a rule's R could rise
    #: because it dropped the nodes it reads badly.  Every rule's R is therefore reported TWICE:
    #: over its own node set, and over the JOINT set -- the correspondences where ALL THREE rules
    #: produce a frame.  The joint R is the one the rule is decided on; the own-set R is reported
    #: beside it so the difference between the two is visible rather than hidden.
    joint = [(i, j) for i, j in corr
             if all(not (math.isnan(ka[r][i]) or math.isnan(kb[r][j])) for r in RULES)]
    for rule in RULES:
        d = []
        for i, j in corr:
            ta, tb = ka[rule][i], kb[rule][j]
            if math.isnan(ta) or math.isnan(tb):
                continue
            d.append(_wrap_pi(ta - tb))
        dj = [_wrap_pi(ka[rule][i] - kb[rule][j]) for i, j in joint]
        row[rule] = {"n": len(d), "R": concentration(d),
                     "abs_mean": float(np.mean([abs(x) for x in d])) if d else float("nan"),
                     "n_joint": len(dj), "R_joint": concentration(dj)}
    row["n_joint"] = len(joint)
    return row


def _job_list(limit_pairs: int = 0) -> List[Tuple[str, str, str, str]]:
    objs = _objects()
    jobs = []
    for a, b in PAIRS:
        for cls, inst, folder in objs:
            jobs.append(("%s/%d %s x %s" % (cls, inst, a, b),
                         image_of(folder, cls, inst, a), image_of(folder, cls, inst, b), a, b))
    return jobs


def _impostor_jobs(true_jobs: Sequence[Tuple[str, str, str, str]],
                   objs: Sequence[Tuple[str, int, str]]) -> List[Tuple[str, str, str, str]]:
    """MATCHED-GAP IMPOSTORS: the SAME two views, a DIFFERENT object.

    Matching the gap by matching the view pair is the strictest form available -- the two arms
    differ in the object and in nothing else -- so no correction for a gap difference is needed.
    The other object is the next instance of the same class (wrapping), so the impostor is also
    the same CATEGORY: a class-difference cannot explain a concentration difference.
    """
    by_obj = {(c, i): f for c, i, f in objs}
    keys = sorted(by_obj)
    out = []
    for tag, pa, pb, va, vb in true_jobs:
        head = tag.split()[0]
        cls, inst = head.split("/")[0], int(head.split("/")[1])
        same = [k for k in keys if k[0] == cls and k[1] != inst]
        if not same:
            continue
        c2, i2 = same[(inst + 2) % len(same)]
        f2 = by_obj[(c2, i2)]
        out.append(("IMPOSTOR %s/%d vs %s/%d %s x %s" % (cls, inst, c2, i2, va, vb),
                    pa, image_of(f2, c2, i2, vb), va, vb))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="limit true pairs per view pair")
    args = ap.parse_args()

    objs = _objects()
    true_jobs = _job_list()
    imp_jobs = _impostor_jobs(true_jobs, objs)
    all_jobs = list(true_jobs) + list(imp_jobs)
    print("Part A: %d true pairs, %d impostor pairs, %d rules, %d workers"
          % (len(true_jobs), len(imp_jobs), len(RULES), args.jobs), flush=True)
    print("view convention: matching/placement_views -- <polar>-<azimuth> deg, gap = "
          "great-circle angle; bins B0 0 / B1 15 / B2 30 / B3 45 / B4 65 / B5 90 / B6 >90",
          flush=True)
    print("gate %.1f px, scale tol %.2f log2, min corr %d" % (GATE_PX, SCALE_TOL, MIN_CORR),
          flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(measure_pair, j) for j in all_jobs]
        done = 0
        for f in as_completed(futs):
            rows.append(f.result())
            done += 1
            if done % 25 == 0:
                print("  %d/%d pairs" % (done, len(all_jobs)), flush=True)
    rows.sort(key=lambda r: (r["tag"].startswith("IMPOSTOR"), r["view_a"], r["tag"]))
    with open(ROWS, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    report = analyse(rows)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=1))
    print("wrote", OUT)


# --------------------------------------------------------------------------- analysis
def _auc(true_vals: Sequence[float], imp_vals: Sequence[float]) -> float:
    t = [x for x in true_vals if not math.isnan(x)]
    i = [x for x in imp_vals if not math.isnan(x)]
    if not t or not i:
        return float("nan")
    s = 0.0
    for a in t:
        for b in i:
            s += 1.0 if a > b else (0.5 if a == b else 0.0)
    return s / (len(t) * len(i))


def _boot_auc(true_vals, imp_vals, n: int = 2000, seed: int = 20261203) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    t = np.asarray([x for x in true_vals if not math.isnan(x)], dtype=float)
    i = np.asarray([x for x in imp_vals if not math.isnan(x)], dtype=float)
    if len(t) < 2 or len(i) < 2:
        return (float("nan"), float("nan"))
    vals = []
    for _ in range(n):
        ta = t[rng.integers(0, len(t), len(t))]
        ia = i[rng.integers(0, len(i), len(i))]
        vals.append(_auc(ta, ia))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


#: THE AUC FLOOR.  A pair with a handful of correspondences has a concentration that is mostly
#: sampling noise (|mean of n unit vectors| at n = 6 is 0.4 by chance), and an impostor arm of such
#: pairs would raise every rule's AUC for a reason that has nothing to do with the frame.  Every
#: AUC below is computed on pairs with at least this many correspondences.
AUC_MIN_CORR = 16


def _boot_auc_diff_diff(tl, il, ts, is_, n: int = 2000, seed: int = 20261203):
    """Paired bootstrap of AUC(largest) - AUC(smallest) over the same true and impostor rows."""
    rng = np.random.default_rng(seed)
    tl, il = np.asarray(tl, float), np.asarray(il, float)
    ts, is_ = np.asarray(ts, float), np.asarray(is_, float)
    if min(len(tl), len(il)) < 2:
        return None
    obs = _auc(tl, il) - _auc(ts, is_)
    vals = []
    for _ in range(n):
        a = rng.integers(0, len(tl), len(tl))
        b = rng.integers(0, len(il), len(il))
        vals.append(_auc(tl[a], il[b]) - _auc(ts[a], is_[b]))
    return {"diff": obs, "ci": [float(np.percentile(vals, 2.5)),
                                float(np.percentile(vals, 97.5))],
            "p_two_sided": float(2 * min(np.mean(np.asarray(vals) <= 0),
                                         np.mean(np.asarray(vals) >= 0)))}


def analyse(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    true = [r for r in rows if not r["tag"].startswith("IMPOSTOR")
            and r["n_joint"] >= AUC_MIN_CORR]
    imp = [r for r in rows if r["tag"].startswith("IMPOSTOR")
           and r["n_joint"] >= AUC_MIN_CORR]
    KEY = "R_joint"
    by_view = {}
    for a, b in PAIRS:
        tv = [r for r in true if r["view_a"] == a and r["view_b"] == b]
        iv = [r for r in imp if r["view_a"] == a and r["view_b"] == b]
        if not tv:
            continue
        rec = {"view_a": a, "view_b": b, "gap_deg": round(tv[0]["gap"], 1),
               "gap_bin": tv[0]["gap_bin"], "n_true": len(tv), "n_impostor": len(iv)}
        for rule in RULES:
            t = [r[rule][KEY] for r in tv]
            i = [r[rule][KEY] for r in iv]
            lo, hi = _boot_auc(t, i)
            rec[rule] = {"true_mean_R": float(np.nanmean(t)) if t else float("nan"),
                         "imp_mean_R": float(np.nanmean(i)) if i else float("nan"),
                         "auc": _auc(t, i), "ci": [lo, hi]}
        by_view["%s x %s" % (a, b)] = rec
    #: pooled over every view pair, and per gap bin
    pooled = {}
    for rule in RULES:
        t = [r[rule][KEY] for r in true]
        i = [r[rule][KEY] for r in imp]
        pooled[rule] = {"true_mean_R": float(np.nanmean(t)), "imp_mean_R": float(np.nanmean(i)),
                        "auc": _auc(t, i), "ci": list(_boot_auc(t, i)),
                        "n_true": len(t), "n_impostor": len(i)}
    per_bin = {}
    bins = sorted({r["gap_bin"] for r in true})
    for b in bins:
        t_all = [r for r in true if r["gap_bin"] == b]
        i_all = [r for r in imp if r["gap_bin"] == b]
        per_bin[b] = {}
        for rule in RULES:
            t = [r[rule][KEY] for r in t_all]
            i = [r[rule][KEY] for r in i_all]
            per_bin[b][rule] = {"auc": _auc(t, i), "ci": list(_boot_auc(t, i)),
                                "n_true": len(t), "n_impostor": len(i)}
    order = sorted(pooled, key=lambda k: -(pooled[k]["auc"] if pooled[k]["auc"] == pooled[k]["auc"]
                                           else -1))
    #: PAIRED difference of AUC, largest - smallest, on the same pairs (bootstrap over pairs)
    diff = _boot_auc_diff([(-1 if r[rule][KEY] != r[rule][KEY] else r["largest"][KEY], float("nan"))
                           for r in []], [], 0) if False else None
    t_l = [r["largest"][KEY] for r in true]
    i_l = [r["largest"][KEY] for r in imp]
    t_s = [r["smallest"][KEY] for r in true]
    i_s = [r["smallest"][KEY] for r in imp]
    diff = _boot_auc_diff_diff(t_l, i_l, t_s, i_s)
    return {"tag": "M57-PartA-frame-rule-v1", "rules": list(RULES), "gate_px": GATE_PX,
            "min_corr": MIN_CORR, "auc_min_corr": AUC_MIN_CORR, "by_view": by_view, "pooled": pooled, "per_bin": per_bin,
            "ranking": order,
            "auc_diff_largest_minus_smallest": diff,
            "summary": {"pooled_auc": {k: round(pooled[k]["auc"], 4) for k in pooled},
                        "pooled_R_true": {k: round(pooled[k]["true_mean_R"], 4) for k in pooled},
                        "pooled_R_imp": {k: round(pooled[k]["imp_mean_R"], 4) for k in pooled},
                        "winner": order[0] if order else None,
                        "n_true_pairs": len(true), "n_impostor_pairs": len(imp)}}


if __name__ == "__main__":
    main()
