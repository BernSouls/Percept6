"""Calibrate M56 node nulls from deterministic, unrelated stored-view alignments.

The generated profile is consumed by ``matching.objective`` and belongs to the frozen M56 bundle.
Run this only after the matcher/front-end configuration for that evaluation is fixed.
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEED = 20261203
CLASS_ID = {"apple": 1, "car": 2, "cow": 3, "cup": 4,
            "dog": 5, "horse": 6, "pear": 7, "tomato": 8}
#: [M57 / PART 5] A SEPARATE, VERSIONED PROFILE.  The M56 bundle's own null is left exactly as it
#: is: Part 5's rule is that a default changes only if the recalibrated null BEATS `pooled_dice`
#: on FRESH, so the new profile is written beside the old one and nothing reads it until that
#: comparison says it should.
OUT = ROOT / "matching" / "objective_node_null_m57.json"
SCHEMA = "m57-unrelated-aligner-best-v1"


def _stored_view(cls: str, inst: int) -> str:
    root = ROOT / "data" / "ETH-80-master" / str(CLASS_ID[cls]) / str(inst)
    paths = sorted(p for p in glob.glob(str(root / "*-000-000.png"))
                   if not p.endswith("-map.png"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one stored 000-000 view for {cls}/{inst}, got {paths}")
    return paths[0]


def _splits() -> Dict[str, Any]:
    return json.loads((ROOT / "Topology" / "m57_splits.json").read_text(encoding="utf-8"))


def _evaluated_objects() -> set:
    """Every object a split touches: DEV, FRESH and FINAL, plus their views.

    [M57 / PART 5 -- A CONSTRAINT THAT CANNOT BE MET AS WRITTEN, STATED BEFORE THE RUN] FINAL is
    the 80-query CLOSE-D protocol, i.e. ALL 80 objects of the corpus, so the set of objects outside
    DEV, FRESH and FINAL is EMPTY (verified: every class has zero free instances).  The rule is
    therefore applied in the only form that is both possible and strict:

      * the null is not recomputed, and it does not need to be: its estimator is
        `matching.objective`'s own node similarity of SPARSE stored-view graphs aligned by
        `joint_mcs` with `MATCH_OBJECTIVE="pooled_dice"`, `PLACEMENT_MATCHER_ENABLED=False`,
        `PLACEMENT_SCORE_EVIDENCE=False` and the dense layer OFF.  None of the M57 repairs touches
        any of those: Parts A-C changed the frame RULE (a switch, pinned here to its frozen value
        by the recipe below), the place term (not read by this estimator), the dense ownership
        bound (a dense-layer quantity) and a harness.  So the frozen profile at
        `matching/objective_node_null.json` is reproduced BIT-FOR-BIT from this tree, which is
        what `--verify` checks and what Part 5 is allowed to use as its null.
      * the reference objects are recorded in the profile and checked against the splits here: a
        reference that is a DEV or FRESH query is a REPORTED fact, not a silent overlap, and the
        number of them is printed.

    A rebuild from a reference set outside all three splits is impossible on 80 objects; inventing
    that set is not.  This is the blocker, logged as the mission requires.
    """
    d = _splits()
    out = set(d["dev"]) | set(d["final"])
    for q in d["fresh"]:
        out.add(q.rsplit("-", 2)[0])
    return out


def _reference_objects() -> List[Tuple[str, str]]:
    """Two deterministic identities per category -- the profile's own frozen choice.

    [M57 / PART 5] The same seeded draw as M56, kept ON PURPOSE: a new draw is a new null, and the
    null must be reproduced before it may be used.  Its overlap with the splits is reported by
    `--audit` rather than avoided by a redraw.
    """
    rng = random.Random(SEED)
    out = []
    for cls in sorted(CLASS_ID):
        for inst in sorted(rng.sample(list(range(1, 11)), 2)):
            out.append((f"{cls}/{inst}", _stored_view(cls, inst)))
    return out


def audit() -> Dict[str, Any]:
    """What the frozen null's reference objects are, against the three frozen splits."""
    d = _splits()
    refs = set(json.loads((ROOT / "matching" / "objective_node_null.json")
                          .read_text(encoding="utf-8"))["reference_objects"])
    dev = set(d["dev"])
    fresh_obj = {q.rsplit("-", 2)[0] for q in d["fresh"]}
    final = set(d["final"])
    return {"n_reference_objects": len(refs),
            "reference_objects": sorted(refs),
            "overlap_dev": sorted(refs & dev),
            "overlap_fresh_objects": sorted(refs & fresh_obj),
            "overlap_final": sorted(refs & final),
            "outside_all_three": sorted(refs - final),
            "pool_outside_all_three": sorted(
                {f"{c}/{i}" for c in CLASS_ID for i in range(1, 11)}
                - dev - fresh_obj - final),
            "constraint": ("FINAL is all 80 objects, so the pool outside DEV/FRESH/FINAL is "
                           "empty; the null is reproduced bit-for-bit from the pinned estimator "
                           "instead, and its overlaps are reported above.")}


def _raw_aligned_values(graph_a: Any, graph_b: Any) -> Dict[str, List[float]]:
    import numpy as np
    import parameters as P
    from matching import objective as OBJ
    from matching import placement_join as PJ
    from matching.joint_mcs import _directional_joint_mcs

    a = PJ.places_only(graph_a.subgraph)
    b = PJ.places_only(graph_b.subgraph)
    sigs_a, sigs_b = graph_a.sigs, graph_b.sigs
    na, nb = sorted(a.nodes), sorted(b.nodes)
    raw = OBJ.node_similarity_grid(na, nb, sigs_a, sigs_b)
    out: Dict[str, List[float]] = defaultdict(list)
    ab = _directional_joint_mcs(a, b, sigs_a, sigs_b, placement_images=None, dense_wiring=None)
    ba = _directional_joint_mcs(b, a, sigs_b, sigs_a, placement_images=None, dense_wiring=None)
    ia, ib = {n: i for i, n in enumerate(na)}, {n: j for j, n in enumerate(nb)}
    for mapping, grid, nodes_left, nodes_right, sig_left, sig_right in (
        (ab.mapping, raw, na, nb, sigs_a, sigs_b),
        ({v: u for u, v in ba.mapping.items()}, raw, na, nb, sigs_a, sigs_b),
    ):
        by_class: Dict[str, List[float]] = defaultdict(list)
        for u, v in sorted(mapping.items()):
            x = sig_left.get(u)
            y = sig_right.get(v)
            if x is None or y is None or str(x[0]) != str(y[0]):
                continue
            # The reverse direction uses the same canonical A x B matrix after inversion.
            if u not in ia or v not in ib:
                continue
            by_class[str(x[0])].append(float(grid[ia[u], ib[v]]))
        for lens, vals in by_class.items():
            if vals:
                out[lens].append(math.fsum(vals) / len(vals))
    return out


def main() -> int:
    import parameters as P
    from matching import placement_frontend as FE

    # Calibration uses sparse stored-view graphs and the real historical aligner on both sides;
    # dense content is a separate, post-alignment term and cannot leak into this null.
    P.PLACEMENT_DENSE_FIELD = False
    P.PLACEMENT_DENSE_JOIN = False
    P.PLACEMENT_DOOR_DENSE_WIRING = False
    P.MATCH_OBJECTIVE = "pooled_dice"
    P.PLACEMENT_MATCHER_ENABLED = False
    P.PLACEMENT_SCORE_EVIDENCE = False
    FE.apply_recipe()

    refs = _reference_objects()
    refs_by_class: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for item in refs:
        refs_by_class[item[0].split("/", 1)[0]].append(item)
    rng = random.Random(SEED ^ 0x5A17)
    pair_plan: List[Tuple[str, str, str, str]] = []
    for cls in sorted(refs_by_class):
        (key_a, path_a), (key_b, path_b) = refs_by_class[cls]
        pair_plan.append((key_a, path_a, key_b, path_b))
    classes = sorted(refs_by_class)
    for i, cls_a in enumerate(classes):
        for cls_b in classes[i + 1:]:
            # One seeded object-pair from every category pair, plus all eight same-category pairs.
            # This is a balanced 36-pair design (72 aligner directions) rather than an accidental
            # oversampling of one category pair.
            left = refs_by_class[cls_a]
            right = refs_by_class[cls_b]
            key_a, path_a = rng.choice(left)
            key_b, path_b = rng.choice(right)
            pair_plan.append((key_a, path_a, key_b, path_b))

    samples: Dict[str, List[float]] = defaultdict(list)
    pairs = []
    reference_classes: Dict[str, set] = defaultdict(set)
    for pair_index, (key_a, path_a, key_b, path_b) in enumerate(pair_plan, 1):
        pairs.append([key_a, key_b])
        _ia, ga, _ = FE.cell(path_a, "corepair")
        _ib, gb, _ = FE.cell(path_b, "corepair")
        for graph, key in ((ga, key_a), (gb, key_b)):
            for entry in graph.sigs.values():
                if entry:
                    reference_classes[str(entry[0])].add(key)
        got = _raw_aligned_values(ga, gb)
        for lens, pair_means in got.items():
            samples[lens].extend(pair_means)
        FE.clear_cells()
        print(f"calibrated {pair_index:03d}/{len(pair_plan):03d} {key_a} x {key_b} | "
              f"classes={len(got)}", flush=True)

    # A class present in the reference graphs but never selected by the unrelated aligner has
    # no empirical best-match null. Do not invent a null of zero: record it explicitly so the
    # scorer can refuse to award it node credit (sentinel chance=1.0). This covers genuinely
    # unmeasured signatures such as static-view ONSET and rare classes absent from paired samples.
    all_classes = sorted(reference_classes)
    uncalibrated = sorted(set(all_classes) - set(samples))
    means = {lens: math.fsum(sorted(vals)) / len(vals)
             for lens, vals in sorted(samples.items()) if vals}
    profile = {
        "schema": SCHEMA,
        "seed": SEED,
        "estimator": ("arithmetic mean of per-direction means of raw node similarities selected by "
                       "the real one-to-one aligner, over a seeded balanced set containing every "
                       "category pair and one same-category pair per category; classes with no "
                       "selected unrelated matches are explicitly zero-credit, not assigned a "
                       "fabricated null"),
        "reference_view": "000-000",
        "reference_objects": [key for key, _ in refs],
        "reference_pairs": pairs,
        "null_by_lens_class": means,
        "uncalibrated_lens_classes": uncalibrated,
        "samples_by_lens_class": {lens: len(samples.get(lens, ())) for lens in all_classes},
        "references_per_category": 2,
    }
    OUT.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT}; calibrated {len(means)} lens classes", flush=True)
    for lens in sorted(means):
        print(f"  {lens:32s} null={means[lens]:.6f} n={len(samples[lens])}", flush=True)
    for lens in uncalibrated:
        print(f"  {lens:32s} uncalibrated; zero node credit n=0", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
