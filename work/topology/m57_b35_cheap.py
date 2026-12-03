"""M57 / B3.5 -- THE PLACE FRAME, MEASURED ON CACHED GRAPHS IN SECONDS.

WHAT THE DESIGN SAYS.  A place node's axial frame must be read at the scale the place exists at,
i.e. the scale its own keypoint was DETECTED at (`"matched"`), not at the top of the sigma
ladder (`"largest"`, the shipped value) and not at the bottom (`"smallest"`).

WHAT IS MEASURED HERE, and why it is not the 100-second-per-pair read:

  * the frames are a PURE FUNCTION of (cached graph, image, rule), so no pair is ever scored.
  * for each cached graph the frames are read once per rule; then the image is rotated by a
    known angle, the graph is rebuilt once, and the frames are read again.  The statistic is
    the RESIDUAL of the rotation: |wrap(frame_rot - frame - delta)| over the pi period, for the
    places whose anchor survives the rotation (matched spatially, nearest survivor within 4 px).
  * the same residual is reported for the MATCHED PLACE FRAMES the matcher would actually vote
    with: for each query and each shortlist candidate, the places the shipped matcher pairs are
    taken from `joint_mcs`, and the residual is the circular mean of the paired places'
    relative-orientation disagreement.  Truth pairs are compared with impostor pairs.

Run:  .venv/bin/python work/topology/m57_b35_cheap.py [--write] [--limit 32]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "topology"))

import numpy as np

import m57_bench as B
import parameters as P

IMAGES = ("pear/2", "dog/5", "tomato/1", "car/10", "apple/1", "cup/2")
RULES = ("largest", "matched", "smallest")
DELTA_DEG = 20.0


def _frames(graph, img, rule):
    from matching.placement_edges import node_frames_keypoint
    theta, src = node_frames_keypoint(graph.subgraph, img, sigma_rule=rule)
    return theta, src


def _positions(graph):
    out = {}
    for n, a in (getattr(graph.subgraph, "anchor_of_node", {}) or {}).items():
        if a is not None and len(a) >= 2:
            out[int(n)] = (float(a[0]), float(a[1]))
    return out


def _rotate(img, deg):
    from scipy.ndimage import rotate
    out = rotate(np.asarray(img, dtype=np.float64), deg, reshape=False, order=3,
                 mode="nearest")
    return np.clip(out, 0, 255).astype(np.uint8)


def _residual(a_th, a_pos, b_th, b_pos, centre, delta_rad):
    """|wrap(theta_b - theta_a - delta)| over pi, for spatially matched survivors."""
    from scipy.spatial import cKDTree
    ids_a = [n for n in a_th if n in a_pos]
    ids_b = [n for n in b_th if n in b_pos]
    if not ids_a or not ids_b:
        return {}
    cx, cy = centre
    pa = np.array([[a_pos[n][0] - cx, a_pos[n][1] - cy] for n in ids_a])
    pb = np.array([[b_pos[n][0] - cx, b_pos[n][1] - cy] for n in ids_b])
    # the QUERY cloud is rotated into the destination frame before the nearest-survivor match:
    # `scipy.ndimage.rotate` rotates about the image centre, so both clouds are centre-relative
    # and the query side must be carried through the same rotation or the correspondence is tens
    # of pixels away and the residual measures that offset instead of the frame.
    # THE SIGN OF THE ROTATION IS FITTED FROM THE POSITIONS, not assumed: `rotate`'s angle
    # convention is the library's, and a frame test that guesses it measures the convention
    # error instead of the frames.  Both signs are tried on the point cloud and the one whose
    # nearest-survivor match is tighter is the rotation the image actually underwent.
    tree = cKDTree(pb)
    best = None
    for sign in (1.0, -1.0):
        ang = sign * delta_rad
        c, s_ = math.cos(ang), math.sin(ang)
        rot = np.column_stack([c * pa[:, 0] - s_ * pa[:, 1],
                               s_ * pa[:, 0] + c * pa[:, 1]])
        d_, idx_ = tree.query(rot)
        score = float(np.median(d_))
        if best is None or score < best[0]:
            best = (score, ang, d_, idx_)
    score, ang, d, idx = best
    delta_rad = ang          # the fitted rotation, used by the residual below
    errs = []
    for i, n in enumerate(ids_a):
        if not np.isfinite(d[i]) or d[i] > 4.0:
            continue
        e = (b_th[ids_b[int(idx[i])]] - a_th[n] - delta_rad) % math.pi
        errs.append(math.degrees(min(e, math.pi - e)))
    if not errs:
        return {}
    arr = np.asarray(errs)
    return {"n": int(arr.size), "fit_deg": math.degrees(delta_rad),
            "median_match_px": score, "median_deg": float(np.median(arr)),
            "within_5": float((arr <= 5).mean()),
            "within_10": float((arr <= 10).mean()),
            "coverage": float(arr.size / max(1, len(a_th)))}


def image_test() -> dict:
    """Frame equivariance per rule, on cached graphs, one rebuilt graph per image."""
    out = {}
    delta = math.radians(DELTA_DEG)
    for rule in RULES:
        per = {}
        for key in IMAGES:
            t0 = time.time()
            prev = B._cook("m57_repaired")
            try:
                P.PLACEMENT_FRAME_KEYPOINT_SIGMA = rule
                from matching import placement_frontend as FE
                FE.clear_cells()
                path = B.stored_view_path(key)
                img, g, _side = B._cook_graph("m57_repaired", path)
                P.PLACEMENT_FRAME_KEYPOINT_SIGMA = rule
                th0, _s0 = _frames(g, img, rule)
                pos0 = _positions(g)
                img2 = _rotate(img, DELTA_DEG)
                from matching import placement_cache as GC
                g2 = GC.get_or_build(img2, "m57b35|%s" % path)
                P.PLACEMENT_FRAME_KEYPOINT_SIGMA = rule
                th2, _s2 = _frames(g2, img2, rule)
                pos2 = _positions(g2)
            finally:
                B.restore(prev)
            got = _residual(th0, pos0, th2, pos2,
                            (img.shape[1] / 2.0, img.shape[0] / 2.0), delta)
            per[key] = got
            print("  image %-9s %-9s n=%4d median=%5.1f w10=%.3f cov=%.3f (%.1fs)"
                  % (rule, key, got.get("n", 0), got.get("median_deg", float("nan")),
                     got.get("within_10", 0.0), got.get("coverage", 0.0),
                     time.time() - t0), flush=True)
        vals = [v for v in per.values() if v]
        n = sum(v["n"] for v in vals)
        out[rule] = {
            "per_image": per,
            "pooled": {
                "n": n,
                "median_deg": float(np.median([v["median_deg"] for v in vals])),
                "within_5": sum(v["within_5"] * v["n"] for v in vals) / max(1, n),
                "within_10": sum(v["within_10"] * v["n"] for v in vals) / max(1, n),
                "coverage": sum(v["coverage"] * v["n"] for v in vals) / max(1, n),
            }}
    return out


def _pair_residual(q_key: str, c_key: str) -> dict:
    """The residual of the RELATIVE orientation of the matcher's own matched place pairs.

    For a pair, every place-to-place match the shipped matcher returns contributes the angle
    between (frame_b - frame_a) and 0 -- i.e. the relative orientation the pair would vote with.
    A correct correspondence has its places' frames differing by the rotation the object actually
    underwent, so the MEAN RESULTANT LENGTH of those relative angles measures whether the frames
    carry consistent orientation at all (1.0 = every matched pair agrees on one rotation).
    """
    from matching import placement_matcher as PM
    from matching.joint_mcs import joint_mcs
    import parameters as PP
    prev = B._cook("m57_repaired")
    try:
        PM._SIDE_CACHE.clear()
        qpath, cpath = B.query_path(q_key), B.stored_view_path(c_key)
        qimg, q, _s = B._cook_graph("m57_repaired", qpath)
        rimg, r, _s2 = B._cook_graph("m57_repaired", cpath)
        c = joint_mcs(q, r, q.sigs, r.sigs, placement_images=(qimg, rimg),
                      dense_wiring=None)
        mapping = dict(c.mapping)
        fq, _ = _frames(_wrap(q), qimg, str(PP.PLACEMENT_FRAME_KEYPOINT_SIGMA))
        fr, _ = _frames(_wrap(r), rimg, str(PP.PLACEMENT_FRAME_KEYPOINT_SIGMA))
        angs = []
        for a, b in mapping.items():
            if a in fq and b in fr:
                d = (fr[b] - fq[a]) % math.pi
                angs.append(2.0 * d)
        if not angs:
            return {"n_mapped": len(mapping), "n_frames": 0}
        z = np.exp(1j * np.asarray(angs))
        return {"n_mapped": len(mapping), "n_frames": len(angs),
                "resultant": float(abs(z.mean())),
                "mean_abs_rel_deg": float(np.degrees(np.abs(
                    np.angle(z) / 2.0)))}
    finally:
        B.restore(prev)


class _Wrap:
    def __init__(self, g):
        self.subgraph = g


def pair_test(limit: int) -> dict:
    """Truth pairs vs impostor pairs: does the matched place frames' orientation agree?"""
    short = B.shortlists()
    rows = []
    for q in list(short)[:limit]:
        rec = short[q]
        cands = [c for c in rec["shortlist"] if c != q][:3]
        for c in cands:
            got = _pair_residual(q, c)
            got.update({"query": q, "candidate": c, "is_truth": c == q})
            rows.append(got)
            print("  pair %-9s x %-9s truth=%d n_frame=%3d resultant=%.3f"
                  % (q, c, int(c == q), got.get("n_frames", 0),
                     got.get("resultant", float("nan"))), flush=True)
    return {"rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--skip-pairs", action="store_true")
    a = ap.parse_args()
    out = {"delta_deg": DELTA_DEG, "images": list(IMAGES)}
    print("== frame equivariance per rule (cached graphs)")
    out["equivariance"] = image_test()
    for rule, v in out["equivariance"].items():
        p = v["pooled"]
        print("  POOLED %-9s n=%5d median=%5.2f deg w5=%.3f w10=%.3f cov=%.3f"
              % (rule, p["n"], p["median_deg"], p["within_5"], p["within_10"],
                 p["coverage"]))
    if not a.skip_pairs:
        print("== matched place frames: relative-orientation agreement")
        out["pairs"] = pair_test(a.limit)
    if a.write:
        p = ROOT / "Topology" / "m57_b35_cheap.json"
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("wrote %s" % p)


if __name__ == "__main__":
    main()
