# M61 / STEP 5b — VOIDED READ (kept so the mistake is not repeated)

**The first DEV read of the abstention charge is VOID and its numbers must never be used.**

## What was wrong

`work/tools/m61_step5b_dev.py` built the query with `m58_labels.query_path`, which honours a
per-query recorded view.  That view is `000-000` — the same view as every candidate.  So for
**7 of the 8** DEV queries the tool compared an image with **ITSELF**:

    apple/1   apple/1   off 0.382673   <- the query image IS the candidate image
    car/2     car/2     off 0.597636
    ...

The read reported top-1 0.8750 and AUC 1.0000, and those numbers were self-matching, not
recognition.  This is the same trap the mission exists to remove, reproduced by my own instrument.

## The second cause: a stale bytecode cache

`work/tools/__pycache__/m58_labels.cpython-311.pyc` was older than the source's second-resolution
timestamp and carried `QUERY_VIEW = "000-000"`.  The source says `090-022`.  Python trusted the
cache, so even an explicit `view=LB.QUERY_VIEW` resolved to `000-000`.  `rm -rf work/tools/__pycache__`
fixed it, and the value now reads `090-022` from source.

## The fixes, both permanent

1. The tool forces the query view (`LB.QUERY_VIEW`) and the stored view (`000-000`), and
   **refuses** any pair whose two resolved paths are identical rather than scoring it.
2. The tool refuses to start unless the loaded `QUERY_VIEW` is not the stored view, and it prints
   the resolved paths for the first pair so the instrument is visible in the log.

## Verified before the rerun

    64 pairs, 0 identical images, 7 same-object pairs
    apple/1: query .../apple1-090-022.png  vs  stored .../apple1-000-000.png

The 7 same-object pairs are a 90 degree change of view, which is a legitimate recognition trial
(the same criterion M61 STEP 1 used for the corrected colour baseline).
