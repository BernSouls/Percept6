"""M58 / PART 3.5 -- RECALIBRATE THE NULL after the front-end fixes, LEAKAGE-SAFE, reproducible.

WHY A THIRD PROFILE.  F11/F9c: the frozen M56 profile does not reproduce on this tree (19 of 23
lens classes return, 5 are missing, 3 agree to 1e-9), and `chance_corrected` raises
`KeyError: node-null profile lacks shared lens classes: ColorBoundary` unless a caller monkeypatches
`NODE_NULL_PATH`.  M57's own profile was calibrated from 36 unrelated pairs drawn from objects that
are all in DEV/FRESH/FINAL, and a single-pair recomputation differs from it by up to 0.143 -- it is
an artefact of a run nobody can re-enter.

THE LEAKAGE-SAFE DESIGN, stated before the run (PART 3.5's escape clause).  FINAL is the 80-query
CLOSE-D protocol, i.e. EVERY object in the corpus, so an object outside DEV/FRESH/FINAL does not
exist (verified per class).  The corpus therefore cannot supply a disjoint reference set, and the
rule is applied in its documented second form:

  * a REFERENCE SUBSET is reserved from the residual (`final` minus DEV minus FRESH), 2 objects per
    class, seeded -- 16 objects, written to `Topology/m58_null_reserved.json`;
  * those objects are EXCLUDED from the headline decision set, which is reported on the remainder
    (48 -> 32 queries);
  * the null is calibrated from UNRELATED pairs among the reserved objects only, so no object a
    decision is made on contributes to any null value.

The profile is written beside the others; nothing reads it until a measurement chooses it.  It is
regenerated AFTER the front-end fixes (PART 2/3) and BEFORE PART 4/5, and it carries the digest of
the switches it was built under so a later change invalidates it loudly.
"""
from __future__ import annotations

import glob
import hashlib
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
OUT = ROOT / "matching" / "objective_node_null_m58.json"
#: [M58 / PART 3] the joined-view profile writes beside it, under its own name; the places-only
#: file above is NOT overwritten, because every PART 1 number was produced against it.
OUT_DENSE = ROOT / "matching" / "objective_node_null_m58_joined.json"
RESERVED = ROOT / "Topology" / "m58_null_reserved.json"
SCHEMA = "m58-unrelated-aligner-best-v1"
#: [M58 / PART 3] the joined-view profile is a different arithmetic over a different node set, so
#: it is a different schema string -- a reader can never mistake one file for the other.
SCHEMA_DENSE = "m58-unrelated-aligner-best-joined-v1"
CLASSES = ("apple", "car", "cow", "cup", "dog", "horse", "pear", "tomato")
CLASS_ID = {c: i + 1 for i, c in enumerate(CLASSES)}


def _splits() -> Dict[str, Any]:
    return json.loads((ROOT / "Topology" / "m57_splits.json").read_text(encoding="utf-8"))


def _object_of(key: str) -> str:
    cls, rest = key.split("/")
    return "%s/%s" % (cls, rest.split("-")[0])


def residual() -> List[str]:
    """`final` minus every object DEV and FRESH touch: the only objects a null may draw from."""
    d = _splits()
    dev = {_object_of(q) for q in d["dev"]}
    fresh = {_object_of(q) for q in d["fresh"]}
    return [o for o in d["final"] if o not in dev and o not in fresh]


def reserve(per_class: int = 2) -> Dict[str, Any]:
    """The reserved reference objects, seeded, and the headline they leave behind."""
    res = residual()
    by: Dict[str, List[str]] = defaultdict(list)
    for o in res:
        by[o.split("/")[0]].append(o)
    rng = random.Random(SEED)
    refs: List[str] = []
    for cls in CLASSES:
        lst = sorted(by[cls])
        rng.shuffle(lst)
        refs += sorted(lst[:per_class])
    refs = sorted(refs)
    keep = [o for o in res if o not in set(refs)]
    out = {"seed": SEED, "per_class": per_class, "residual": sorted(res),
           "reference_objects": refs, "headline_after_exclusion": keep,
           "why": ("FINAL is all 80 objects, so no object is outside DEV/FRESH/FINAL; the reserved "
                   "subset leaves the headline (48 -> %d) instead of overlapping it" % len(keep))}
    RESERVED.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def _stored(cls: str, inst: str, view: str = "000-000") -> str:
    base = ROOT / "data" / "ETH-80-master" / str(CLASS_ID[cls]) / inst
    hits = [h for h in glob.glob(str(base / ("*-%s.png" % view))) if not h.endswith("-map.png")]
    if len(hits) != 1:
        raise RuntimeError("expected one %s view for %s/%s, got %r"
                           % (view, cls, inst, hits))
    return hits[0]


def _raw_aligned_values(ga, gb, dense: bool = False) -> Dict[str, List[float]]:
    """Per-lens-class mean of the node sims an UNRELATED one-to-one alignment selects.

    Identical in form to M57's estimator (`m57_calibrate_null._raw_aligned_values`), so the two
    profiles answer the same question; written here so the M58 profile has no dependency on a
    calibration script whose provenance is disputed (F11).
    """
    from matching.joint_mcs import joint_mcs
    from matching import placement_join as PJ
    #: [M58 / PART 3] WITH DENSE ON, THE JOINED VIEW IS THE ONE THE READ USES.  Calibrating the
    #: null on `places_only` while the read passes the joined graph is how `DENSE_FIELD` came to be
    #: missing from the profile and the dense path to raise `KeyError` on the first pair.  The null
    #: must be built from the SAME node set the aligner will be handed, so the two are switched
    #: together and the profile records which one it was.
    if dense:
        na = sorted(ga.subgraph.nodes)
        nb = sorted(gb.subgraph.nodes)
    else:
        na = sorted(PJ.places_only(ga.subgraph).nodes)
        nb = sorted(PJ.places_only(gb.subgraph).nodes)
    ia = {n: i for i, n in enumerate(na)}
    ib = {n: j for j, n in enumerate(nb)}
    sigs_a = {n: ga.sigs.get(n) for n in na}
    sigs_b = {n: gb.sigs.get(n) for n in nb}
    from memory.cores import _sig_similarity
    from matching.signature_matrix import signature_similarity_matrix
    #: a signature entry is `(lens_class, payload)`; the node similarity is defined on the PAYLOAD
    grid = signature_similarity_matrix([sigs_a[n][1] for n in na], [sigs_b[n][1] for n in nb],
                                       _sig_similarity)
    from matching.placement_join import places_only as _places_only
    va, vb = ((ga.subgraph, gb.subgraph) if dense
              else (_places_only(ga.subgraph), _places_only(gb.subgraph)))
    ab = joint_mcs(va, vb, ga.sigs, gb.sigs)
    ba = joint_mcs(vb, va, gb.sigs, ga.sigs)
    out: Dict[str, List[float]] = defaultdict(list)
    for mapping in (ab.mapping, {v: u for u, v in ba.mapping.items()}):
        by: Dict[str, List[float]] = defaultdict(list)
        for u, v in sorted(mapping.items()):
            x, y = sigs_a.get(u), sigs_b.get(v)
            if x is None or y is None or str(x[0]) != str(y[0]):
                continue
            if u not in ia or v not in ib:
                continue
            by[str(x[0])].append(grid[ia[u]][ib[v]])
        for lens, vals in by.items():
            if vals:
                out[lens].append(math.fsum(vals) / len(vals))
    return out


#: [M64 / STEP 0B] THE GRAPH-PRODUCING SWITCHES KEY THE NULL TOO.  The digest below used to
#: hash only names starting with MATCH_/PLACEMENT_/KP_/FE_ (plus EDGE_SURFACE_GROUPING_POST_TIER3).
#: A null is a property of the GRAPH the front end emits, so every switch that decides what
#: `build_graph` emits has to be folded in -- not a hand-picked handful: if a new switch lands in
#: `eth80_frontend._FRONTEND_SWITCHES` and changes the graph, the digest MUST move with it or a
#: profile calibrated on one graph gets stamped fresh while describing another.  Hashing the whole
#: tuple (plus the named extras that are not in it) makes that true by construction.
DIGEST_EXTRA_NAMES = ("EDGE_SURFACE_GROUPING_POST_TIER3", "RECURRENT_GROUPING_ENABLED",
                      "RECURRENT_GROUPING_STEPS", "CHROMATIC_OPPONENT_COLOR_CONSTANCY",
                      "POLARITY_RICH_FIELD_UNIFIED", "PLACEMENT_NODE_COLOUR",
                      "PLACEMENT_NODE_COLOUR_LAM_L", "PLACEMENT_NODE_COLOUR_W",
                      "PLACEMENT_NODE_COLOUR_SIGMA",
                      "PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN",
                      "PLACEMENT_DOOR_DENSE_WIRING", "MATCH_OBJECTIVE",
                      "PLACEMENT_MATCHER_ENABLED", "PLACEMENT_SCORE_EVIDENCE",
                      "PLACEMENT_SCORE_WEIGHT",
                      # [Finding S] parity with matching/core_digests.py:
                      # graph-deciding parameters outside the prefix rules.
                      "DENSE_NORMALISER", "VIEWGRAPH_DROP_CLASSES")


#: [M64 / STEP 0B] EVERY LENS CLASS THIS TREE CAN EMIT.  An uncalibrated class is only meaningful
#: if the reader can see WHICH classes were looked for and found zero times -- the old profile listed
#: only classes that happened to appear in `seen_classes` (the signatures present on the 36 pairs),
#: so a lens that simply never fired on those 36 images (`Onset`: it is emitted only at t>=1 of a
#: recurrent build, and the one-step graph has no t>=1; `OrientationPol`, the junction family aliases
#: `T`/`Y`/`L`/`Arrow`, the dense chromatic class `DENSE_FIELD_CHROMA`, `SurfaceFragment`) was
#: ABSENT from both lists, not declared uncalibrated.  The list below is derived from the tree's own
#: declarations -- the V1 lens names, the higher-tier lens declaration order + families, the keypoint
#: classes, the dense classes, the junction family extensions and the place/derived class names --
#: so it cannot drift from what the lenses actually emit.
def declared_lens_classes() -> List[str]:
    names = set()
    try:
        from lenses.base import _LENS_NAMES
        names.update(str(x) for x in _LENS_NAMES)
    except Exception:                                        # pragma: no cover
        pass
    try:
        from lenses.derived_common import HIGHER_LENS_NAMES, LENS_INPUT_DECLARATIONS, JUNCTION_FAMILY_KINDS
        names.update(str(x) for x in HIGHER_LENS_NAMES)
        for d in LENS_INPUT_DECLARATIONS:
            names.add(str(d.produces))
            for a in getattr(d, "also_produces", ()) or ():
                names.add(str(a))
        names.update(str(x) for x in JUNCTION_FAMILY_KINDS)
    except Exception:                                        # pragma: no cover
        pass
    try:
        from core.junction_families import JUNCTION_FAMILY_EXTENSIONS
        names.update(str(x) for x in JUNCTION_FAMILY_EXTENSIONS)
    except Exception:                                        # pragma: no cover
        pass
    try:
        from core.keypoint_classes import KEYPOINT_CLASSES
        names.update(str(x) for x in KEYPOINT_CLASSES)
    except Exception:                                        # pragma: no cover
        pass
    try:
        from core.registries import DENSE_FIELD_CHROMA_CLASS
        names.add(str(DENSE_FIELD_CHROMA_CLASS))
    except Exception:                                        # pragma: no cover
        pass
    names.update(("DENSE_FIELD", "ContourFragment", "ColorBoundary", "SurfaceFragment",
                  "PEAK_CHAIN", "CONTOUR_PEAK"))
    #: `Keypoint` is the fallback name for an unknown keypoint kind, never an emitted class on the
    #: ETH-80 path; `Motion`, `Size`, `EffectPresent`, `Action` are non-visual lanes that emit no
    #: node on this corpus.  They are DECLARED here (name every class that cannot be calibrated),
    #: which is the contract: "a profile must name every class it cannot calibrate".
    return sorted(n for n in names if n)


def _digest_names() -> List[str]:
    import parameters as P
    try:
        import eth80_frontend as _EF
        front = tuple(getattr(_EF, "_FRONTEND_SWITCHES", ()) or ())
    except Exception:                                        # pragma: no cover - import cycle
        front = ()
    return sorted({n for n in dir(P)
                   if n.startswith(("MATCH_", "PLACEMENT_", "KP_", "FE_"))}
                  | set(front) | set(DIGEST_EXTRA_NAMES))


def flag_digest() -> str:
    import parameters as P
    names = _digest_names()
    h = hashlib.sha256()
    for n in names:
        h.update(("%s=%r;" % (n, getattr(P, n, None))).encode())
    return h.hexdigest()


def kernel_digest() -> str:
    """The digest of the KERNEL that produced the null, not just the flags.

    [M60-C / C4] THE GAP THIS CLOSES. `flag_digest` hashes `MATCH_*`,
    `PLACEMENT_*`, `KP_*` and `FE_*` PARAMETERS. A null is a property of the
    similarity kernel as well, and the kernel lives in code: C4 changed how a
    Contour's curvature slots are encoded (`lenses/derived_common.py`) and how the
    population abstains (`lenses/v2.py`) without touching a single parameter. The
    flag digest therefore came out IDENTICAL and the profile looked fresh while
    being measured against a kernel that no longer exists.

    This hashes the source of the files that decide a node's signature and its
    similarity -- the two things a null is a property of -- so a code-level kernel
    change is visible in the profile instead of silent.
    """
    here = Path(__file__).resolve().parents[1]
    rel = (
        "lenses/derived_common.py",   # the slot encoders (curvature, contour)
        "lenses/v2.py",               # the Contour lens + junction family kinds
        "lenses/v4.py",               # the CurveComplex lens (D15)
        "lenses/base.py",             # the Polarity/tiling lens signature emission (D17)
        "orchestration/binder.py",    # the edge-param kernel inputs (D19)
        "core/registries.py",         # the slot layout and ABSENT
        "matching/structural_similarity.py",   # the node kernel
    )
    h = hashlib.sha256()
    for r in rel:
        f = here / r
        h.update(r.encode())
        data = f.read_bytes() if f.exists() else b"<missing>"
        #: LF-normalize so Windows CRLF checkouts hash equal to core_digests
        h.update(data.replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _plan(refs: List[str]) -> List[Tuple[str, str]]:
    """The seeded pair plan, from the reserved objects alone.  Pure function of `refs`+SEED."""
    by_cls: Dict[str, List[str]] = defaultdict(list)
    for o in refs:
        by_cls[o.split("/")[0]].append(o)
    rng = random.Random(SEED ^ 0x5A17)
    plan: List[Tuple[str, str]] = []
    for cls in CLASSES:
        a, b = sorted(by_cls[cls])
        plan.append((a, b))                                   # one same-class pair per class
    classes = sorted(by_cls)
    for i, ca in enumerate(classes):                          # one cross-class pair per category pair
        for cb in classes[i + 1:]:
            plan.append((rng.choice(by_cls[ca]), rng.choice(by_cls[cb])))
    return plan


def main(verify: bool = False, dense: bool = False, phase2r: bool = False,
         batch_size: int = 8, max_pairs: int | None = None,
         resume: bool = False) -> int:
    import parameters as P
    from matching import placement_frontend as FE

    r = reserve()
    refs = r["reference_objects"]
    #: the estimator is the shipped sparse one: dense content is a post-alignment term and cannot
    #: enter this null.  `PLACEMENT_MATCHER_ENABLED=False` is the historical null's own setting.
    #: [M58 / PART 3] `dense=True` calibrates on the JOINED view, which is the view the read hands
    #: the aligner once the place term is live.  Off, this is the M58 profile unchanged.
    P.PLACEMENT_DENSE_FIELD = bool(dense)
    P.PLACEMENT_DENSE_JOIN = bool(dense)
    P.PLACEMENT_DOOR_DENSE_WIRING = False
    P.MATCH_OBJECTIVE = "pooled_dice"
    P.PLACEMENT_MATCHER_ENABLED = False
    P.PLACEMENT_SCORE_EVIDENCE = False
    #: [M64 / PHASE 2B] re-measure the nulls under the Phase 2R lens config so the profile
    #: matches the graph the matcher consumes (the one-PRESENTATION default is the shipped
    #: build; `RECURRENT_GROUPING_ENABLED=False` keeps `build_graph` at n_steps=1).
    #: NOTE: [M64 / STEP 0B] the digest is taken AFTER `FE.apply_recipe()` -- the recipe sets
    #: `PLACEMENT_FRAME_KEYPOINT_SIGMA`, `PLACEMENT_FRAME_FALLBACK`, `PLACEMENT_M15_PLACES`,
    #: `FE_KEYPOINTS`, `FE_PLACE_LAYER`, `FE_SUBPIXEL_*`, `PLACEMENT_FRAME_KEYPOINT` and
    #: `KP_GRADED_*` (all MATCH_/PLACEMENT_/KP_/FE_ names now folded into `flag_digest`), so a
    #: digest computed before the recipe would describe a parameter state no graph is built under.
    if phase2r:
        P.PLACEMENT_NODE_COLOUR = True
        P.PLACEMENT_NODE_COLOUR_LAM_L = 0.0
        P.CHROMATIC_OPPONENT_COLOR_CONSTANCY = True
        P.POLARITY_RICH_FIELD_UNIFIED = True
        # Phase 2R profiles must be built from the same post-tier-3 grouping kernel as
        # the graphs consumed by the matcher. This switch affects emitted graph content,
        # so it belongs in the provenance digest above.
        P.EDGE_SURFACE_GROUPING_POST_TIER3 = True
        P.RECURRENT_GROUPING_ENABLED = False
    FE.apply_recipe()
    digest = flag_digest()

    plan = _plan(refs)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if max_pairs is not None and max_pairs < 1:
        raise ValueError("max_pairs must be positive")
    plan_digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    progress_path = ROOT / "Topology" / "results" / (
        "m58_null_progress_%s_%s.json" %
        ("joined" if dense else "places", "phase2r" if phase2r else "baseline"))
    progress_path.parent.mkdir(parents=True, exist_ok=True)

    samples: Dict[str, List[float]] = defaultdict(list)
    seen_classes = set()
    pairs: List[List[str]] = []
    if resume:
        if not progress_path.is_file():
            raise FileNotFoundError("no resumable calibration checkpoint: %s" % progress_path)
        saved = json.loads(progress_path.read_text(encoding="utf-8"))
        expected = {"plan_digest": plan_digest, "flag_digest": digest,
                    "kernel_digest": kernel_digest(), "dense": bool(dense),
                    "phase2r": bool(phase2r)}
        mismatches = [k for k, v in expected.items() if saved.get(k) != v]
        if mismatches:
            raise ValueError("calibration checkpoint provenance mismatch: " +
                             ", ".join(mismatches))
        pairs = list(saved.get("pairs", []))
        if pairs != [list(p) for p in plan[:len(pairs)]]:
            raise ValueError("calibration checkpoint pair order does not match seeded plan")
        samples.update({k: [float(x) for x in v]
                        for k, v in saved.get("samples", {}).items()})
        seen_classes.update(str(x) for x in saved.get("seen_classes", []))
    elif progress_path.exists():
        raise FileExistsError("checkpoint exists; pass --resume or remove it explicitly: %s" %
                              progress_path)

    def save_progress() -> None:
        record = {"schema": "m58-null-progress-v1", "plan_digest": plan_digest,
                  "flag_digest": digest, "kernel_digest": kernel_digest(),
                  "dense": bool(dense), "phase2r": bool(phase2r),
                  "pairs": pairs, "samples": dict(samples),
                  "seen_classes": sorted(seen_classes)}
        tmp = progress_path.with_suffix(progress_path.suffix + ".tmp")
        tmp.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(progress_path)

    start = len(pairs)
    stop = min(len(plan), start + max_pairs) if max_pairs is not None else len(plan)
    for plan_idx in range(start, stop):
        ka, kb = plan[plan_idx]
        pairs.append([ka, kb])
        pa, pb = _stored(*ka.split("/")), _stored(*kb.split("/"))
        _ia, ga, _ = FE.cell(pa, "corepair")
        _ib, gb, _ = FE.cell(pb, "corepair")
        for g in (ga, gb):
            for entry in g.sigs.values():
                if entry:
                    seen_classes.add(str(entry[0]))
        for lens, vals in _raw_aligned_values(ga, gb, dense=dense).items():
            samples[lens].extend(vals)
        #: Cache keys include the full switch digest. Within a chunk, retaining FE cells
        #: avoids rebuilding repeated views; across chunks the disk graph cache is reused.
        if not phase2r:
            FE.clear_cells()
        done = plan_idx + 1
        print("calibrated %03d/%03d %s x %s" % (done, len(plan), ka, kb), flush=True)
        if done % batch_size == 0 or done == stop:
            save_progress()
            print("checkpointed %03d/%03d -> %s" %
                  (done, len(plan), progress_path), flush=True)

    if stop < len(plan):
        print("partial calibration saved; resume with --resume (completed %d/%d pairs)" %
              (stop, len(plan)), flush=True)
        return 0

    means = {k: math.fsum(sorted(v)) / len(v)
             for k, v in sorted(samples.items()) if v}
    #: `seen_classes` is every class present in the pairs' signatures -- with dense on that is the
    #: JOINED view's class set, the one the aligner can be asked for.  A class seen but never
    #: selected on an unrelated pair is recorded as uncalibrated, not given a fabricated null.
    #: [M64 / STEP 0B] UNEMITTED DECLARED CLASSES ARE NAMED, NOT OMITTED.  `seen_classes` is what
    #: fired on the 36 pairs; a declared class that never fired there is not "missing from the
    #: profile" (which made the loader accept a profile that could KeyError on a later pair), it is
    #: UNCALIBRATED with samples = 0 and chance = 1.0 (zero credit).  Verified absent from the
    #: one-step graph by a direct census (`work/tools/m64_class_census.py`): Onset, OrientationPol,
    #: T, Y, L, Arrow, DENSE_FIELD_CHROMA, SurfaceFragment.
    declared = declared_lens_classes()
    uncal = sorted((seen_classes | set(declared)) - set(means))
    prof = {
        "schema": (SCHEMA_DENSE if dense else SCHEMA), "seed": SEED,
        "phase2r": bool(phase2r),
        "estimator": ("mean of per-direction means of raw node similarities selected by the real "
                      "one-to-one aligner over seeded UNRELATED pairs OF THE RESERVED OBJECTS "
                      "ONLY; a lens class with no selected unrelated match is explicitly "
                      "uncalibrated (sentinel chance=1.0), never given a fabricated null"),
        "reference_view": "000-000",
        #: [M58 / PART 3] WHICH GRAPH VIEW THE NULL WAS ALIGNED ON.  "places_only" is the M58
        #: profile: the aligner was handed the places view.  "joined" includes the dense node set,
        #: which the live place term requires -- calibrating on one and reading on the other is how
        #: `DENSE_FIELD` came to be absent from the profile and the dense path to raise KeyError.
        "aligner_view": "joined" if dense else "places_only",
        "reference_objects": refs,
        "reference_pairs": pairs,
        "null_by_lens_class": means,
        "uncalibrated_lens_classes": uncal,
        #: the full declared class set the calibration accounted for (calibrated + uncalibrated)
        "declared_lens_classes": declared,
        #: [PART 1a] the loader requires the counts to cover EXACTLY the calibrated and
        #: uncalibrated classes, so an uncalibrated class is recorded with count 0 rather than
        #: left out -- "we looked and it was never selected" is a fact, not a missing key.
        "samples_by_lens_class": {**{k: len(v) for k, v in sorted(samples.items())},
                                  **{u: 0 for u in uncal}},
        "flag_digest": digest,
        "kernel_digest": kernel_digest(),
        "leakage": ("references are the reserved residual objects and are EXCLUDED from the "
                    "headline decision set; DEV and FRESH contribute nothing"),
        "how_uncalibrated_is_scored": (
            "chance=1.0, i.e. the node earns ZERO credit under chance_corrected: the corrected "
            "term is `credit * (1 - chance)`, so an unmeasured lens class contributes nothing "
            "rather than an invented baseline. Stated in the profile and in the scorer's docstring."),
    }
    if verify:
        #: [PART 1a] REPRODUCTION IS AN AGGREGATE PROPERTY, NOT A PAIR PROPERTY.  The stored value
        #: is the mean over every sample of the whole plan, so comparing one pair's value to it
        #: compares a single pair against 72 -- that comparison is meaningless, and it is what
        #: made the M57 profile look unreproducible.  The test is: recompute the whole plan, same
        #: seed, same order, same switches, and require the aggregate to agree to 1e-9.
        old = json.loads((OUT_DENSE if dense else OUT).read_text(encoding="utf-8"))
        worst, bad = 0.0, []
        for k in sorted(set(old["null_by_lens_class"]) | set(means)):
            a_ = old["null_by_lens_class"].get(k)
            b_ = means.get(k)
            if a_ is None or b_ is None:
                bad.append((k, a_, b_))
                continue
            d = abs(a_ - b_)
            worst = max(worst, d)
            if d > 1e-9:
                bad.append((k, a_, b_, d))
        print("VERIFY: %d/%d classes agree to 1e-9; worst %.3e; digest %s"
              % (len(means) - len(bad), len(means), worst,
                 "same" if old.get("flag_digest") == digest else "DIFFERS"))
        for b in bad:
            print("   MISMATCH", b)
        progress_path.unlink(missing_ok=True)
        return 0 if (not bad and worst <= 1e-9) else 1

    #: Output provenance is view-specific: places-only results write OUT, while joined
    #: results write OUT_DENSE. The phase2r flag never changes the destination by itself.
    # The output path encodes the graph view, not the phase flag. Phase 2R in the
    # places-only view must never overwrite the joined/DENSE_FIELD calibration file.
    dest = OUT_DENSE if dense else OUT
    dest.write_text(json.dumps(prof, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    progress_path.unlink(missing_ok=True)
    print("wrote %s: %d calibrated, uncalibrated %s" % (dest.name, len(means), uncal))
    for k in sorted(means):
        print("  %-30s null=%.6f n=%d" % (k, means[k], len(samples[k])))
    return 0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--dense", action="store_true",
                        help="calibrate the joined graph, including DENSE_FIELD")
    parser.add_argument("--phase2r", action="store_true",
                        help="apply the Phase 2R frontend and color settings")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="atomically checkpoint after this many pairs (default: 8)")
    parser.add_argument("--max-pairs", type=int,
                        help="process at most this many pairs in this invocation")
    parser.add_argument("--resume", action="store_true",
                        help="resume only from a matching provenance checkpoint")
    args = parser.parse_args()
    sys.exit(main(verify=args.verify, dense=args.dense, phase2r=args.phase2r,
                  batch_size=args.batch_size, max_pairs=args.max_pairs,
                  resume=args.resume))
