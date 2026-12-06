# M60 / PART 7 — WIRE `DenseNode.chroma`

## The defect, stated exactly

`DENSE_FIELD_CHROMA` has been registered since M58/F4 with **two slot specs, two population
axes, and a circular cycle**, and `DenseNode.chroma` carries `(theta_c, coh_c)` on every node
that measured it (added by M58's F4 precisely because *"a chromatic plane is the maximum of the
oriented energy in 46.4% of cells"* on apple1/000-000 — so a node can exist only because of an
isoluminant colour edge and then report a luminance orientation that is unoriented).

**Nothing in the tree ever emitted one.** `grep DENSE_FIELD_CHROMA` across every non-archive
module returned the registry block and one test. A registered class with no emitter cannot be
scored, cannot be calibrated and cannot be accounted for — the same defect PART 2c found in
`Onset`, and the one the directive names.

A second, quieter half of the same defect: the class had **no `CONSTITUTIONAL_RANGES` entry**.
That table is what `core.types._similarity_gaussian` reads to normalise a slot before comparing
it, so even with an emitter the class would have been *registered but not comparable*.

## What was wired

| file | change |
|---|---|
| `core/registries.py` | `DENSE_FIELD_CHROMA_CLASS` name constant; `CONSTITUTIONAL_RANGES` `(6.0, 8.0)`; `CIRCULAR_CYCLE_LENGTHS {0: 12}` |
| `lenses/dense_field.py` | `as_detections` emits one chromatic detection per node that HAS a reading, at the same place |
| `matching/placement_join.py` | the reading travels with its node in a parallel map keyed by node id; `stats["chroma_nodes"]`; the map is attached to the subgraph |
| `parameters/_text.py` | `DENSE_FIELD_CHROMA_EMIT`, default **False** |

The range convention is the one the file already uses for axial orientation
(`CONTOUR_PEAK`, `DENSE_FIELD` slot 0): a 12-cycle has range `N/2 = 6.0`, so adjacent bins are
1 apart and opposite ones 6.

## What the fix deliberately does NOT do

* **It does not mint a second node.** A chromatic node at the same place would double that
  place's node mass and charge the same physical content twice — the dedupe rule the contour
  work established. The reading travels in a parallel map keyed by the *same* node id.
* **It does not widen `DENSE_FIELD.values`.** That arity is a contract; every stored field has
  seven columns and widening it silently reinterprets them.
* **It does not touch memory or rewrite the term.** PART 7's other half (coherence-weighted
  place slots with reported EFFECTIVE MASS) is a scored change and needs a rule pushed before
  the read; it is staged, not bundled here.

## Measured

| | DENSE_FIELD detections | DENSE_FIELD_CHROMA detections |
|---|---|---|
| flag OFF | 1362 | **0** |
| flag ON | 1362 | **1362** |

The DENSE_FIELD count is **unchanged**, which is the point: one node, both readings.

## Tests — `tests/test_m60_p7_chroma.py`, 5 passing

1. the class is registered with the kernel it will be compared by (slots, axes, ranges, cycle);
2. the lens emits the chromatic class when the flag is on, and **exactly as many chromatic
   detections as dense nodes** (every node measured a reading);
3. the flag-off path emits **only** `DENSE_FIELD`, byte-identical to before;
4. the emitted signature carries the node's own population, not a re-measurement;
5. **no extra node is minted** — the DENSE_FIELD count is identical either way.

`tests/test_m58_chromatic_field.py` (16 tests) still passes. The 4 failures in
`tests/test_m36_dense.py` are **pre-existing** — the same 4 fail with my change stashed, and they
are part of the baseline's 11 for that file.
