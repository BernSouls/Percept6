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
