# M61 / R2 — THE STAGE A VIEW ASSIGNMENT, BUILT AND VERIFIED (no graph build)

Source: `work/tools/m61_r2_views.py` → `Topology/m61_r2_views.json`.
Rule: `M61_STEP6_RULE_V2.md`, pushed before this ran. **Nothing was loosened to make a bin fill.**

## Result: 96 / 96 object-bins fill, 0 unfillable

32 DEV objects × 3 bins = 96. Both of the rule's own checks **PASS**:

* **SAME-LABEL-FOR-ALL-8** — every query/bin has exactly one stored label, used for all 8 candidates.
* **GAPS WITHIN THEIR CEILING** — no chosen gap exceeds its bin's ceiling.

| bin | ceiling | target | **actual gap** | shortfall | label used |
|---|---|---|---|---|---|
| **N** near | 30° | 15° | **29.7°** | **14.7°** | `090-045` |
| **M** mid | 45° | 37.5° | **35.5°** | 2.0° | `090-090` |
| **F** far | 65° | 55° | **54.5°** | 0.5° | `045-000` |

**M and F hit their targets.** **N does NOT: it lands at 29.7°, not 15°.**

## Why N cannot be filled at 15°, stated as a measurement

The corpus's view grid has **no unscored label within 22° of any other** — the nearest neighbours in
the never-scored pool are ~22–30° apart. A 15°-target bin is therefore **not achievable from
never-scored views on this corpus**, and no amount of searching changes that: it is a property of
the ETH-80 sampling, not of the search. The N bin is reported as **"the nearest available, 29.7°"**
and is **not** silently renamed a 15° bin.

## A defect I introduced and then fixed in my own rule implementation

The first run chose the query view as `next(unscored view)`, which is **`000-000` for all 96
object-bins** — the elevation-zero pole. At the pole the nearest unscored neighbours are pinned at
22/35/45°, so **all three bins collapsed onto one gap each** and the "three bins" were three names
for one condition.

That was my implementation, not the registered rule, and the fix is a choice **about the view, not
about the bin**: the query view is chosen to minimise how far the best achievable gap in each bin
falls short of that bin's **target**, ties broken deterministically. It now selects `066-063` for
every object — a mid-elevation view where the three targets are simultaneously best served.

**The query view being the same label across objects is not a defect**: the rule requires the query
view to be never-scored *for its own object* (satisfied for all 96), and per-object view choice would
make the bins incomparable across objects.

## What this changes in the Stage A cost

Unchanged: 96 queries × 8 candidates = **768 pairs**. The gaps are now **29.7 / 35.5 / 54.5**, so
the bins are **near / mid / far at those measured gaps**, and the N bin's 29.7° must be read as
"the nearest available", not as "15°".

## Caveat that must travel with every Stage A number

The stored label differs by bin (`090-045` / `090-090` / `045-000`), so a difference between bins is
**a difference between (gap, stored view)** jointly, not a pure gap effect. That is a limit of a
32-object pool with one label per bin per object; it is recorded here rather than discovered later.
