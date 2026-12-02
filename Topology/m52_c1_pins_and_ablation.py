"""M52 C1 — Five pins, 13 audit cells, and 5-component ablation for PLACE_SIG.

Prints:
  1. Five pins: OFF vs ON (score_off, score_on, delta, seed_a2b, seed_b2a, n_mapped, n_changed),
     apple-query ordering (same-object > same-class > best cross-class), and margin delta.
  2. 5-component ablation on the 5 pins: -GATED, -MAXPOOL, -SURFACE, -CURVE, -RELATIONS,
     and CONTEXT-ONLY (PLACE_POOL with seed ON, PLACE_SIG OFF).
  3. 13 audit cells (apple/10 query 090-022 vs 13 stored 000-000 candidates from read_k1_cells.jsonl):
     same columns + truth margin over false mean.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

import parameters as P
from matching import placement_frontend as FE, placement_join as PJ, placement_matcher as PM, placement_pool as PP
from matching.joint_mcs import joint_mcs
from matching.placement_bundle import shipped_weight

DATA = os.path.join(ROOT, "data", "ETH-80-master")
CLASS_ID = {"apple": 1, "car": 2, "cow": 3, "cup": 4, "dog": 5, "horse": 6, "pear": 7, "tomato": 8}

PINS = [
    ("apple1-035-045 x apple1-022-000", "1/1/apple1-035-045.png", "1/1/apple1-022-000.png", "same-object"),
    ("apple1-035-045 x apple2-035-045", "1/1/apple1-035-045.png", "1/2/apple2-035-045.png", "same-class"),
    ("cup1-035-045   x cup2-035-045",   "4/1/cup1-035-045.png",   "4/2/cup2-035-045.png",   "same-class"),
    ("apple1-035-045 x cup1-035-045",   "1/1/apple1-035-045.png", "4/1/cup1-035-045.png",   "cross-class"),
    ("apple1-035-045 x car1-035-045",   "1/1/apple1-035-045.png", "2/1/car1-035-045.png",   "cross-class"),
]


def _obj_path(obj: str, view: str) -> str:
    cls, inst = obj.split("/")
    cid = CLASS_ID[cls]
    return os.path.join(DATA, str(cid), str(inst), f"{cls}{inst}-{view}.png")


def _audit_13_pairs() -> List[Tuple[str, str, str, str]]:
    p = os.path.join(ROOT, "Topology", "dense_audit", "read_k1_cells.jsonl")
    seen = []
    with open(p) as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("arm") == "A" and d.get("q") == "apple/10":
                s = d["s"]
                sv = d["sv"]
                if (s, sv) not in seen:
                    seen.append((s, sv))
    q_path = _obj_path("apple/10", "090-022")
    out = []
    for s, sv in seen[:13]:
        kind = "same-object" if s == "apple/10" else ("same-class" if s.startswith("apple/") else "cross-class")
        out.append((f"apple/10 x {s}", q_path, _obj_path(s, sv), kind))
    return out


_GRAPH_MEMO: Dict[str, Tuple[Any, Any]] = {}


def _get_graph(path: str) -> Tuple[Any, Any]:
    if path not in _GRAPH_MEMO:
        img, g, _s = FE.cell(path, "corepair")
        _GRAPH_MEMO[path] = (img, g)
    return _GRAPH_MEMO[path]


def _score_pair(pa: str, pb: str, flags: Dict[str, Any]) -> Dict[str, Any]:
    for n in ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING"):
        setattr(P, n, False)
    FE.apply_recipe()
    for k, v in FE.matcher_flags(float(shipped_weight())).items():
        setattr(P, k, v)
    defaults = {
        "PLACEMENT_POOL_SEED": False,
        "PLACEMENT_PLACE_SIG": False,
        "PLACEMENT_PLACE_SIG_GATED": True,
        "PLACEMENT_PLACE_SIG_MAXPOOL": True,
        "PLACEMENT_PLACE_SIG_SURFACE": True,
        "PLACEMENT_PLACE_SIG_CURVE": True,
        "PLACEMENT_PLACE_SIG_RELATIONS": True,
    }
    for k, v in defaults.items():
        setattr(P, k, v)
    q_img, q = _get_graph(pa)
    r_img, r = _get_graph(pb)
    for k, v in flags.items():
        setattr(P, k, v)

    dir_counts: List[int] = []
    orig_seed = PP.seed_cells

    def _wrapped_seed(*args, **kwargs):
        n = orig_seed(*args, **kwargs)
        dir_counts.append(int(n))
        return n

    PP.seed_cells = _wrapped_seed
    try:
        PM._SIDE_CACHE.clear()
        c = joint_mcs(PJ.places_only(q.subgraph), PJ.places_only(r.subgraph), q.sigs, r.sigs,
                      placement_images=(q_img, r_img), dense_wiring=None)
        mapping = dict(getattr(c, "mapping", {}) or {})
        return {
            "score": float(c.score_shipped),
            "seed_dirs": list(dir_counts),
            "n_mapped": len(mapping),
            "mapping": mapping,
        }
    finally:
        PP.seed_cells = orig_seed
        for k, v in defaults.items():
            setattr(P, k, v)


def _mapping_diff(m_off: Dict[int, int], m_on: Dict[int, int]) -> int:
    keys = set(m_off) | set(m_on)
    return sum(1 for k in keys if m_off.get(k) != m_on.get(k))


def _ordering_and_margin(scores: Dict[str, float]) -> Tuple[bool, float]:
    so = scores["apple1-035-045 x apple1-022-000"]
    sc = scores["apple1-035-045 x apple2-035-045"]
    cc = max(scores["apple1-035-045 x cup1-035-045"], scores["apple1-035-045 x car1-035-045"])
    return (so > sc > cc), (so - cc)


def main() -> int:
    t0 = time.time()
    print("=" * 80)
    print("M52 C1 — FIVE PINS (OFF vs PLACE_SIG ON)")
    print("=" * 80)
    pin_off: Dict[str, Dict[str, Any]] = {}
    pin_on: Dict[str, Dict[str, Any]] = {}
    for name, ra, rb, kind in PINS:
        pa, pb = os.path.join(DATA, ra), os.path.join(DATA, rb)
        pin_off[name] = _score_pair(pa, pb, {})
        pin_on[name] = _score_pair(pa, pb, {"PLACEMENT_PLACE_SIG": True, "PLACEMENT_POOL_SEED": True})
        d = pin_on[name]["score"] - pin_off[name]["score"]
        sd = pin_on[name]["seed_dirs"]
        chg = _mapping_diff(pin_off[name]["mapping"], pin_on[name]["mapping"])
        print(f"  {name:32s} ({kind:11s}) | OFF={pin_off[name]['score']:.6f} ON={pin_on[name]['score']:.6f} "
              f"d={d:+.6f} | seed={sd} | map={pin_off[name]['n_mapped']}->{pin_on[name]['n_mapped']} (chg={chg})")

    ord_off, m_off = _ordering_and_margin({k: v["score"] for k, v in pin_off.items()})
    ord_on, m_on = _ordering_and_margin({k: v["score"] for k, v in pin_on.items()})
    print(f"\n  Apple ordering (so > sc > cc): OFF={ord_off} (margin={m_off:+.6f}) | "
          f"ON={ord_on} (margin={m_on:+.6f}, delta={m_on - m_off:+.6f})")

    print("\n" + "=" * 80)
    print("M52 C1 — 5-COMPONENT ABLATION ON FIVE PINS")
    print("=" * 80)
    arms = [
        ("FULL_PLACE_SIG", {"PLACEMENT_PLACE_SIG": True, "PLACEMENT_POOL_SEED": True}),
        ("-GATED",         {"PLACEMENT_PLACE_SIG": True, "PLACEMENT_POOL_SEED": True, "PLACEMENT_PLACE_SIG_GATED": False}),
        ("-MAXPOOL",       {"PLACEMENT_PLACE_SIG": True, "PLACEMENT_POOL_SEED": True, "PLACEMENT_PLACE_SIG_MAXPOOL": False}),
        ("-SURFACE",       {"PLACEMENT_PLACE_SIG": True, "PLACEMENT_POOL_SEED": True, "PLACEMENT_PLACE_SIG_SURFACE": False}),
        ("-CURVE",         {"PLACEMENT_PLACE_SIG": True, "PLACEMENT_POOL_SEED": True, "PLACEMENT_PLACE_SIG_CURVE": False}),
        ("-RELATIONS",     {"PLACEMENT_PLACE_SIG": True, "PLACEMENT_POOL_SEED": True, "PLACEMENT_PLACE_SIG_RELATIONS": False}),
        ("CONTEXT_ONLY",   {"PLACEMENT_PLACE_SIG": False, "PLACEMENT_POOL_SEED": True}),
    ]
    ablation: Dict[str, Any] = {}
    for arm_name, fl in arms:
        sc = {}
        for name, ra, rb, _kind in PINS:
            if arm_name == "FULL_PLACE_SIG":
                sc[name] = pin_on[name]["score"]
            else:
                sc[name] = _score_pair(os.path.join(DATA, ra), os.path.join(DATA, rb), fl)["score"]
        ok, margin = _ordering_and_margin(sc)
        so = sc["apple1-035-045 x apple1-022-000"]
        d_so = so - pin_off["apple1-035-045 x apple1-022-000"]["score"]
        ablation[arm_name] = {"scores": sc, "ordering": ok, "margin": margin, "d_margin": margin - m_off, "d_so": d_so}
        print(f"  {arm_name:15s} | so={so:.6f} (d={d_so:+.6f}) | ord={str(ok):5s} | margin={margin:+.6f} (d={margin - m_off:+.6f})")

    print("\n" + "=" * 80)
    print("M52 C1 — 13 AUDIT CELLS (apple/10 query 090-022 vs 13 stored 000-000)")
    print("=" * 80)
    audit_rows = []
    for name, pa, pb, kind in _audit_13_pairs():
        r_off = _score_pair(pa, pb, {})
        r_on = _score_pair(pa, pb, {"PLACEMENT_PLACE_SIG": True, "PLACEMENT_POOL_SEED": True})
        d = r_on["score"] - r_off["score"]
        chg = _mapping_diff(r_off["mapping"], r_on["mapping"])
        audit_rows.append({
            "pair": name, "kind": kind,
            "off": r_off["score"], "on": r_on["score"], "delta": d,
            "seed_dirs": r_on["seed_dirs"], "n_mapped_off": r_off["n_mapped"],
            "n_mapped_on": r_on["n_mapped"], "n_changed": chg,
        })
        print(f"  {name:24s} ({kind:11s}) | OFF={r_off['score']:.6f} ON={r_on['score']:.6f} "
              f"d={d:+.6f} | seed={r_on['seed_dirs']} | map={r_off['n_mapped']}->{r_on['n_mapped']} (chg={chg})")

    true_off = [r["off"] for r in audit_rows if r["kind"] == "same-object"]
    false_off = [r["off"] for r in audit_rows if r["kind"] != "same-object"]
    true_on = [r["on"] for r in audit_rows if r["kind"] == "same-object"]
    false_on = [r["on"] for r in audit_rows if r["kind"] != "same-object"]
    if true_off and false_off:
        tm_off = true_off[0] - sum(false_off) / len(false_off)
        tm_on = true_on[0] - sum(false_on) / len(false_on)
        print(f"\n  Audit truth margin over false mean: OFF={tm_off:+.6f} | ON={tm_on:+.6f} (delta={tm_on - tm_off:+.6f})")

    out_path = os.path.join(ROOT, "Topology", "m52_c1_results.json")
    with open(out_path, "w") as fh:
        json.dump({
            "pins_off": {k: {kk: vv for kk, vv in v.items() if kk != "mapping"} for k, v in pin_off.items()},
            "pins_on": {k: {kk: vv for kk, vv in v.items() if kk != "mapping"} for k, v in pin_on.items()},
            "ordering_off": ord_off, "margin_off": m_off,
            "ordering_on": ord_on, "margin_on": m_on,
            "ablation": ablation,
            "audit_13": audit_rows,
            "seconds": round(time.time() - t0, 1),
        }, fh, indent=2)
    print(f"\nWrote {out_path} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
