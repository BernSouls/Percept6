"""M44 / step 2 -- the five pinned pairs, three correspondences, one entry point.

    sparse   the three dense flags off                       (must reproduce the pinned value)
    content  the shipped correspondence (`content`)
    anchor   the anchored correspondence  (`anchor`, [M44 / 1])

Prints, per pair: sparse-only score, joined score under each correspondence, and COVERAGE --
the share of dense nodes whose anchor place was matched by the sparse alignment, which is the
ceiling on every relation that can be charged.

    python3 Topology/m44_pins.py            (writes /tmp/m44_pins.json)
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

DATA = os.path.join(ROOT, "data", "ETH-80-master")
DENSE = ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING")

#: (query, gallery, the pinned sparse score, the relation between the two objects)
PINNED = [
    ("1/1/apple1-035-045.png", "1/1/apple1-022-000.png", 0.33252895308080127, "same-object"),
    ("1/1/apple1-035-045.png", "1/2/apple2-035-045.png", 0.30850684850618254, "same-class"),
    ("4/1/cup1-035-045.png", "4/2/cup2-035-045.png", 0.41282112801567261, "same-class"),
    ("1/1/apple1-035-045.png", "4/1/cup1-035-045.png", 0.2897981629342159, "cross-class"),
    ("1/1/apple1-035-045.png", "2/1/car1-035-045.png", 0.29666107423659804, "cross-class"),
]


def _set_dense(on: bool) -> None:
    import parameters as P
    for n in DENSE:
        setattr(P, n, bool(on))


def _score(qa: str, qb: str, correspondence: str | None, charge_paired: bool = False):
    """(score_shipped, the dense record) for one pair, through the shipped call, in ONE pass.

    The arithmetic is `placement_frontend.pair_score`'s, line for line -- cells first (the recipe
    is applied by `cell`), then the matcher flags, then `joint_mcs` on the places-only view with the
    joined graphs handed over -- because a cell built under a differently flagged `parameters` is
    not the configuration the record was measured in.  It is inlined so the RECORD of the score can
    be read; `pair_score` returns the number only.
    """
    import parameters as P
    from matching import placement_frontend as FE
    from matching import placement_join as PJ
    from matching.joint_mcs import joint_mcs
    from matching.placement_bundle import shipped_weight

    old_corr = getattr(P, "PLACEMENT_DENSE_CORRESPONDENCE", "content")
    old_paired = getattr(P, "PLACEMENT_DENSE_CHARGE_PAIRED", False)
    _set_dense(correspondence is not None)
    if correspondence is not None:
        P.PLACEMENT_DENSE_CORRESPONDENCE = correspondence
    P.PLACEMENT_DENSE_CHARGE_PAIRED = bool(charge_paired)
    FE.clear_cells()
    flags = FE.matcher_flags(float(shipped_weight()) if False else 0.5)
    saved = {k: getattr(P, k) for k in flags}
    try:
        q_img, q, _sq = FE.cell(qa, "corepair")
        r_img, r, _sr = FE.cell(qb, "corepair")
        for k, v in flags.items():
            setattr(P, k, v)
        wiring = None
        if correspondence is not None:
            qj = getattr(PJ.places_only(q.subgraph), "pre_join", None) or q.subgraph
            rj = getattr(PJ.places_only(r.subgraph), "pre_join", None) or r.subgraph
            if PJ.dense_relations(qj) and PJ.dense_relations(rj):
                wiring = (qj, rj)
        c = joint_mcs(PJ.places_only(q.subgraph), PJ.places_only(r.subgraph),
                      q.sigs, r.sigs, placement_images=(q_img, r_img), dense_wiring=wiring)
        return float(c.score_shipped), (c.dense_record or {})
    finally:
        for k, v in saved.items():
            setattr(P, k, v)
        P.PLACEMENT_DENSE_CORRESPONDENCE = old_corr
        P.PLACEMENT_DENSE_CHARGE_PAIRED = old_paired


def main() -> None:
    from matching import placement_frontend as FE
    FE.apply_recipe()
    rows = []
    for pa, pb, pin, label in PINNED:
        qa, qb = os.path.join(DATA, pa), os.path.join(DATA, pb)
        arms = {}
        arms["sparse"] = _score(qa, qb, None)
        arms["content"] = _score(qa, qb, "content")
        arms["anchor"] = _score(qa, qb, "anchor")
        arms["anchor_paired"] = _score(qa, qb, "anchor", True)
        row = {"pair": "%s x %s" % (pa, pb), "label": label, "pinned": pin,
               "scores": {k: v[0] for k, v in arms.items()},
               "coverage": {k: round(float(v[1].get("coverage", {}).get("mean", 0.0)), 4)
                            for k, v in arms.items()},
               "paired": {k: int(v[1].get("match", {}).get("n_matched", 0)) for k, v in arms.items()},
               "charged": {k: int(v[1].get("n_credited", 0)) for k, v in arms.items()},
               "mass": {k: int(v[1].get("mass", 0)) for k, v in arms.items()},
               "mass_all": {k: int(v[1].get("mass_all", 0)) for k, v in arms.items()}}
        print(json.dumps(row), flush=True)
        rows.append(row)
    json.dump(rows, open("/tmp/m44_pins.json", "w"), indent=1)
    print("\nordering, query apple1-035-045 (same-object > same-class > cross-class):")
    for arm in ("sparse", "content", "anchor", "anchor_paired"):
        so = [r["scores"][arm] for r in rows if r["label"] == "same-object"][0]
        sc = [r["scores"][arm] for r in rows if r["label"] == "same-class"
              and r["pair"].startswith("1/1/")][0]
        cc = max(r["scores"][arm] for r in rows if r["label"] == "cross-class")
        print("  %-14s same-object %.6f  same-class %.6f  cross-class(max) %.6f  -> %s"
              % (arm, so, sc, cc, "HOLDS" if so > sc > cc else "BROKEN"))


if __name__ == "__main__":
    main()
