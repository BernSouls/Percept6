# M60 / PART 9 — THE CONFIRMATION READ: pre-registration (pushed BEFORE the read)

R4: the confirmation read is spent **ONCE, whole**. This document is the rule; it is committed
and pushed before any confirmation query is scored, and `9c` (the read itself) is **NOT run in
this session** — the design is not finished to the point where spending it would be honest.

## 9a — The untouched universe

Define `UNIVERSE = FINAL \ DEV \ FRESH \ reserved-null-objects`.

| split | queries in the tree | used for |
|---|---|---|
| `dev` | 32 | every DEV measurement in this mission |
| `fresh` | 40 | earlier missions' readings |
| `final` | 80 | the confirmation split (below) |
| `headline` | 48 | M58's headline |

**Asserted before the read, not after:**

1. `UNIVERSE` is disjoint from `dev` and from `fresh` — asserted by query id, not by count.
2. The **reserved null objects** used to calibrate the null profiles appear in NEITHER the
   confirmation queries NOR the confirmation galleries. This closes the null-gallery leak: a
   null calibrated on an object that then appears in the gallery is calibrated partly on the
   answer.
3. No prior rows file — including the lost-session files and every `Topology/m*_rows*.jsonl`
   this mission produced — contains a `UNIVERSE` query id. Asserted by scanning the files, so a
   file that is merely *named* like a read cannot hide one.
4. The object count, gallery size and chance are stated WITH the numbers: gallery 8, chance
   **1/8 = 0.125**, object-clustered (R6 — clustered by object, never by query).

## 9b — The pre-registered rule and its consequence

**Arms, both at the SAME stored-view count (R7: one baseline per level):**

* **A — multi-view, `chance_corrected`** (the settled candidate): 4 stored views per object, the
  repo's covering-radius set (`000-000`, `045-000`, `066-117`, `066-243`), object score =
  best view.
* **B — multi-view, `pooled_dice`**: the same 4 stored views, the retired objective.

**Statistic:** paired delta in top-1 (A − B), object-clustered bootstrap CI, 10,000 resamples,
cluster = object.

**The consequence, written before the number exists:**

> If the object-clustered CI of the paired delta **includes ZERO**, `MATCH_OBJECTIVE` returns to
> `pooled_dice`, and the mission's default is recorded as "no measurable difference".

The consequence is unconditional. It is not "re-examined in light of the result": a rule whose
consequence is negotiable after the read is not a rule.

## 9c — The read (NOT RUN IN THIS SESSION), and why

Spending it correctly requires the design to be finished, and three things are still open:

1. **the candidate leak** — every shortlist contains the query object itself (`M60_P3_CONTROLS.md`
   §1). Fixing it changes every historical number, so it needs its own pre-registered rule, and
   running confirmation on a protocol known to leak would spend the one read on a number that is
   partly the protocol.
2. **the multi-view arm has only been measured at n=8** (one DEV view per class). Its gain is
   large and its confound was ruled out (`M60_P3A_RULE.md`), but a 3x top-1 jump measured on 8
   objects is exactly the kind of result that should be re-measured on more DEV objects before
   it is asked to survive an untouched split.
3. **the edge and place terms contribute nothing to top-1** (`M60_P8_LAYERS.md`). Spending the
   confirmation read on a configuration whose two non-node terms are inert would answer a
   question about the node set, not about the representation.

**What would make 9c ready:** the leak rule, a multi-view DEV re-measure at a larger object
count, and a decision about whether the inert terms are acceptable as shipped. Each is a
pre-registered unit; none is improvised at the end of a session.

## What IS committed by this document

The universe definition, the disjointness assertions, the two arms at equal stored-view count,
the statistic, and an unconditional consequence. When 9c is run, none of those can move.

---

# 9a RUN — AND THE UNIVERSE IS EMPTY. THE CONFIRMATION READ CANNOT BE SPENT AS WRITTEN.

Tool: `work/tools/m60_p9_universe.py` (spends nothing — it reads id lists and file text, never a
pair score). Evidence: `Topology/m60_p9_universe.json`.

## The definition defeats itself

`UNIVERSE = FINAL \ DEV \ FRESH`. Measured from the tree's own splits:

| split | queries |
|---|---|
| `dev` | 32 |
| `fresh` | 40 |
| `final` | **80** |
| **UNIVERSE** | **48** |

So `final` is not a held-out split at all — it is **all 80 objects of the corpus**. `UNIVERSE`
is 48 objects, which is *the same 48 objects as the `headline` split*. It is a **reserved
subset of the headline**, not a confirmation set, and the tree says so in its own words
(`Topology/m58_null_reserved.json`):

> *"FINAL is all 80 objects, so no object is outside DEV/FRESH/FINAL; the reserved subset leaves
> the headline (48 -> 32) instead of overlapping it"*

So the "untouched universe" was never untouched, and the honest reading of PART 9's rule 9a is
that **it cannot be satisfied on this corpus**: there is no object that is in FINAL and not in
DEV or FRESH in the sense the rule intends, because FINAL contains everything.

## The leak scan, and what it does and does not show

The scan's first pass reported 82 prior files containing a universe id, and all 48 universe ids
appeared somewhere. Read carefully, the hits are almost all *galleries and reference lists*, not
scored queries:

* `m54_k1_door_shortlists.json`, `m57_splits.json`, `m58_null_reserved.json` and the
  `m23`/`m25`/`m27`/`m28`/`m30`/`m32` records files name the objects as **candidates and
  reference objects** — 16 of them are the null-profile's reference objects.
* `m54_read_k1_scores.jsonl` contains **0** scored rows whose query is a universe id.

So the *query-side* leak the rule asks about is **not** present: no universe object has been
spent as a query. What IS present, and what the rule's own clause 2 was written to prevent, is
the **gallery-side** leak: 16 universe objects are the null-profile's reference objects, and
they therefore appear in the galleries of the calibration. That is the leak
(`M60_P3_CONTROLS.md` §1's cousin): the null was calibrated on objects that then compete.

## The verdict on PART 9

**9c is not run, and the reason is not caution — it is that the pre-registration cannot be
honoured.** Spending the one read on a split that is defined as "everything not in DEV/FRESH"
when everything IS in FINAL would produce a number and call it untouched. That is the exact
failure mode the rule exists to prevent.

**What would make PART 9 spendable — a decision for the mission, not for this session:**

1. a **corpus-level hold-out**: reserve N objects per class, at the instance level, BEFORE any
   calibration, and exclude them from every null, every door file and every gallery; OR
2. accept that this corpus has no untouched objects left, and state that the confirmation read
   is a **replication on the same objects**, with the split indicated in the number's name.

Both are pre-registered units. Neither is improvised here, and 9c stays unspent. The rule,
the universe definition, the two arms at equal stored-view count and the unconditional
consequence (CI including zero -> `pooled_dice`) are committed and pushed, so when the split
question is settled none of the arithmetic can move.
