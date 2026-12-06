# M60-C / C5 — CURVECOMPLEX: the grouping rule was unreachable, not unhelpful

## The diagnosis

`_geometric_components` builds each Contour's ends with `contour_ends(nid, pts,
theta)`, where `pts` come from:

```python
pts = [q for q in (_xy(pos, a) for a in _members(det)) if q is not None]
```

`_members` returns the detection's role anchors as **tuples** — `(205, 9, 0,
'simple')` = (anchor id, surface, region, label) — while the position map is
keyed by the **anchor id alone**.

**Measured on apple/1:**

| call | result |
|---|---|
| `_xy(pos, 205)` | `(190.0, 89.0)` ✅ |
| `_xy(pos, (205, 9, 0, 'simple'))` | **`None`** ❌ |
| position-map key types | 649 keys, **every one an `int`** |

So `contour_ends` was called **40 times**, received **zero points every time**,
and returned `None` **40/40**. Every contour fell into `alone`, and `group()`
received **`(0 contours, 0 junctions)`** — it linked nothing, because it was
given nothing.

## Why this hid for so long

The node COUNT was the same either way. With every contour in `alone`, the
complexes that appeared came from the weight-based component walk, and on apple/1
the `CurveComplex` output was **byte-identical with the rule on and off** —
verified here: 19 nodes, 19 distinct signatures, identical multiset. Correct code,
gated on, measuring nothing. The only thing that could have revealed it was
looking at what the rule *received*, which nobody did.

## The fix

One unwrap: `_member_anchor()` takes the anchor id from the role tuple (and
returns a non-tuple anchor unchanged, so a map keyed by the tuple still works).
Nothing is fabricated — a member whose anchor id is absent from the map still
yields `None` and is still skipped, which is the abstention rule.

## Measured effect

| | before | after |
|---|---|---|
| contours reaching the link rule | **0** | **40** of 40 |
| junctions reaching it | 0 | 4 |
| link candidates | 0 | 7 |
| links made | **0** | **3** |
| ends resolved onto junctions | 0 | 49 |
| max contour degree | 0 | 1 |
| CurveComplex nodes, apple/1 | 19 | **7** |

The complex count **falls** from 19 to 7 because contours that belong to one
complex are now actually grouped — a link rule merges, it does not split, and the
test asserts that direction.

## Null

The CurveComplex null was already recalibrated in C4 on the abstaining kernel
(0.94092 → **0.93865**). That recalibration used the **old** grouping, so it is
stale again as of this fix and is re-measured next, in the same fresh run that
also re-measures Contour.

## Tests

`tests/test_m60c_c5_curvecomplex.py` — 4 tests: the unwrap itself; the anchor id
resolves where the tuple does not (the defect in one assertion); the link rule
receives contours at all (it received zero); and the grouping changes the
complexes and can only reduce them.

---

## The recalibration after the fix — and an honest negative result

The C4 null was produced with the **broken** grouping, so it was stale by
construction once C5 landed. Re-ran the full 36-pair calibration.

| class | pre-C4 | after C4 (abstention) | **after C5 (grouping fix)** |
|---|---|---|---|
| Contour | 0.96694 | 0.93221 | **0.93221** |
| CurveComplex | 0.94092 | 0.93865 | **0.93865** |
| Junction | 0.62115 | 0.62181 | 0.62181 |
| Orientation | 0.86352 | 0.86325 | 0.86325 |
| OrientationPol | 0.33465 | 0.33465 | 0.33465 |
| Blob | 0.89814 | 0.89814 | 0.89814 |

**Every value is identical to the C4 run — the recalibration moved nothing.** The
file changed in exactly one field: `kernel_digest`, `aacd1fe3…` → `1b583eb8…`.

That is stated as a negative result, not dressed up:

**Why the grouping fix cannot move this null.** The null is computed with
`PLACEMENT_MATCHER_ENABLED = False` and `PLACEMENT_SCORE_EVIDENCE = False`
(`m58_calibrate_null.main`), so the estimator is the *sparse* node-similarity arm.
A `CurveComplex` node's comparable identity is its **signature** — the 27-slot
`POPULATION_SLOTS["CONTOUR"]`-family vector with the abstaining curvature
sequence. Grouping changes **which contours are bundled into one complex**, i.e.
how many such nodes exist and what each contains; it does not change how two
`CurveComplex` signatures compare. The sparse arm never sees the bundle.

So the null correctly stayed put, and the digest is what records that the kernel
underneath it changed. This also means the grouping fix's payoff, if any, is in
**which complexes exist**, not in the null — measured on apple/1 as 19 → 7 nodes.

**The stale-run is still worth having**: it proves the pipeline is deterministic
across a code change that should not touch it, which is the control the earlier
C4 change lacked.
