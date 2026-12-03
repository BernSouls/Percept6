"""M57 / B3.5 -- THE KEYPOINT FRAME SIGMA, MEASURED ON THE THING IT CHANGES.

`PLACEMENT_FRAME_KEYPOINT_SIGMA` decides which Gaussian-smoothed structure tensor a place node's
AXIAL FRAME is read off.  The shipped value is `"largest"` (sigma = 4.0 px, the top of the
keypoint ladder); `"smallest"` (1.0 px) and the new `"matched"` (the sigma the node's own
keypoint was DETECTED at) are the alternatives.

WHAT A FRAME IS FOR.  The frame is one of the three axes of the place payload
(``SOURCE_FRAME_PLACEMENT``): a matched pair of places votes with its relative orientation, so a
frame that does not track the local structure under a rotation of the object carries the
orientation error straight into the match.  The measurement here is therefore the one the choice
actually moves: FRAME EQUIVARIANCE under a rotation of the image -- rotate the image by delta,
read the frames again, and ask whether the frame moved by delta.

THE ROTATION IS EXACT.  `scipy.ndimage.rotate(order=3, reshape=False)` on a smoothly masked copy
of the object, re-detected and re-framed by the same code path, so the only difference between
the two readings is the rotation.  For every place with a frame in BOTH readings the error is
`|wrap(frame_rot - frame - delta)|` over the pi period; the statistic is the share of places
within 5, 10 and 15 degrees, and the median error.

Run:  .venv/bin/python work/topology/m57_b35_frame.py [--deltas 20,45] [--write]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "topology"))

import numpy as np

import m57_bench as B
import parameters as P

IMAGES = ("pear/2", "dog/5", "tomato/1", "car/10", "apple/1", "cup/2",
          "pear/3", "pear/10", "tomato/6", "cow/10", "horse/1", "cup/7")


def _rotate(img: np.ndarray, deg: float) -> np.ndarray:
    from scipy.ndimage import rotate
    out = rotate(img.astype(np.float64), deg, reshape=False, order=3, mode="nearest")
    return np.clip(out, 0, 255).astype(np.uint8)


def _frames(image_u8, graph, rule: str):
    from matching.placement_edges import node_frames_keypoint
    theta, _src = node_frames_keypoint(graph.subgraph, image_u8, sigma_rule=rule)
    return theta


def _positions(graph):
    anc = getattr(graph.subgraph, "anchor_of_node", {}) or {}
    out = {}
    for n, a in anc.items():
        if a is None or len(a) < 2:
            continue
        out[int(n)] = (float(a[0]), float(a[1]))
    return out


def _fit_rotation(src_xy, dst_xy, angles):
    """The rotation angle (from `angles`) that best maps src onto dst, refined by one ICP step.

    Node ids are NOT comparable between two independent builds, so the correspondence is spatial:
    for a candidate angle, rotate the source cloud about the images' common centre, match each
    point to its nearest destination point, and score the mean residual.  The best angle wins, and
    its matched pairs are what the frame test reads.
    """
    from scipy.spatial import cKDTree
    src = np.asarray(src_xy, dtype=float)
    dst = np.asarray(dst_xy, dtype=float)
    tree = cKDTree(dst)
    best = None
    for ang in angles:
        c, s = math.cos(ang), math.sin(ang)
        rot = np.column_stack([c * src[:, 0] - s * src[:, 1],
                               s * src[:, 0] + c * src[:, 1]])
        d, idx = tree.query(rot)
        score = float(np.median(d))
        if best is None or score < best[0]:
            best = (score, ang, rot, idx, d)
    return best


def _equivariance(a_frames, a_pos, b_frames, b_pos, cand_a, cand_b,
                  centre=(128.0, 128.0)) -> dict:
    """Frame error over the spatially matched pairs, for both rotation signs.

    `cand_a`/`cand_b` are the centre-relative angle candidates in radians.  The fit chooses the
    one the POSITIONS support, so the expected rotation is measured, not assumed from a library's
    sign convention; the report carries the fitted angle so the choice is auditable.
    """
    ids_a = [n for n in a_frames if n in a_pos]
    ids_b = [n for n in b_frames if n in b_pos]
    if not ids_a or not ids_b:
        return {"n": 0}
    # BOTH clouds are taken relative to the IMAGE centre, because `scipy.ndimage.rotate`
    # (reshape=False) rotates about that centre; rotating a cloud about the origin would put the
    # correspondence tens of pixels away and the frame error would measure the offset instead.
    cx, cy = float(centre[0]), float(centre[1])
    ax = [(a_pos[n][0] - cx, a_pos[n][1] - cy) for n in ids_a]
    bx = [(b_pos[n][0] - cx, b_pos[n][1] - cy) for n in ids_b]
    score, ang, rot, idx, dist = _fit_rotation(ax, bx, cand_a + cand_b)
    errs = []
    for i, n in enumerate(ids_a):
        j = int(idx[i])
        if not np.isfinite(dist[i]) or dist[i] > 5.0:
            continue
        m = ids_b[j]
        e = (b_frames[m] - a_frames[n] - ang) % math.pi
        e = min(e, math.pi - e)
        errs.append(math.degrees(e))
    if not errs:
        return {"n": 0, "fitted_deg": math.degrees(ang)}
    arr = np.asarray(errs)
    return {"n": int(arr.size), "fitted_deg": math.degrees(ang),
            "median_match_px": score,
            "median_err_deg": float(np.median(arr)),
            "within_5": float((arr <= 5).mean()),
            "within_10": float((arr <= 10).mean()),
            "within_15": float((arr <= 15).mean()),
            "coverage": float(len(errs) / max(1, len(a_frames)))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deltas", default="20,45")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    deltas = [float(x) for x in a.deltas.split(",") if x]
    out = {"images": list(IMAGES), "deltas": deltas, "rules": {}}
    # the graph must be built once per rule; the frames are a pure function of (graph, image)
    for rule in ("largest", "smallest", "matched"):
        per_rule = {}
        for key in IMAGES:
            path = B.stored_view_path(key)
            prev = B._cook("m57_historical")
            try:
                P.PLACEMENT_FRAME_KEYPOINT_SIGMA = rule
                from matching import placement_frontend as FE
                FE._CELLS.clear()
                img, g, _side = B._cook_graph("m57_historical", path)
                P.PLACEMENT_FRAME_KEYPOINT_SIGMA = rule
                f0 = _frames(img, g, rule)
                p0 = _positions(g)
                per = {}
                for delta in deltas:
                    img2 = _rotate(img, delta)
                    from matching import placement_cache as GC
                    g2 = GC.get_or_build(img2, "m57rot|" + path)
                    P.PLACEMENT_FRAME_KEYPOINT_SIGMA = rule
                    f2 = _frames(img2, g2, rule)
                    p2 = _positions(g2)
                    th = math.radians(delta)
                    per[f"{delta:g}"] = _equivariance(
                        f0, p0, f2, p2, (th,), (-th,),
                        centre=(img.shape[1] / 2.0, img.shape[0] / 2.0))
            finally:
                B.restore(prev)
            per_rule[key] = {"n_frames": len(f0), "per_delta": per}
            print(f"{rule:9s} {key:9s} frames={len(f0):5d} " + " ".join(
                f"d{k}: med={v.get('median_err_deg', float('nan')):5.1f} "
                f"w10={v.get('within_10', float('nan')):.3f} fit={v.get('fitted_deg', float('nan')):5.1f}" for k, v in per.items()),
                flush=True)
        # pooled
        pooled = {}
        for dk in per_rule[IMAGES[0]]["per_delta"]:
            vals = [per_rule[k]["per_delta"][dk] for k in IMAGES]
            n = sum(v.get("n", 0) for v in vals)
            pooled[dk] = {
                "n": n,
                "median_err_deg": float(np.median([v["median_err_deg"] for v in vals])),
                "within_5": sum(v.get("within_5", 0) * v.get("n", 0) for v in vals) / max(1, n),
                "within_10": sum(v.get("within_10", 0) * v.get("n", 0) for v in vals) / max(1, n),
                "within_15": sum(v.get("within_15", 0) * v.get("n", 0) for v in vals) / max(1, n),
                "coverage": sum(v.get("coverage", 0) * v.get("n", 0) for v in vals) / max(1, n),
            }
        out["rules"][rule] = {"per_image": per_rule, "pooled": pooled}
        print(f"{rule:9s} POOLED " + " ".join(
            f"d{k}: med={v['median_err_deg']:5.1f} w5={v['within_5']:.3f} "
            f"w10={v['within_10']:.3f} cov={v['coverage']:.3f}" for k, v in pooled.items()),
            flush=True)
    if a.write:
        p = ROOT / "Topology" / "m57_b35_frame.json"
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
