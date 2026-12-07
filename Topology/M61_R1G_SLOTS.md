# M61 / R1.g — WHICH Contour / CurveComplex SLOTS SATURATE

Source: `work/tools/m61_r1g_slots.py` → `Topology/m61_r1g_slots.json`. 24 s, no alignment.
8 objects at `068-090`; **null = different-class pairs** (the population the recorded nulls were
calibrated on); the identity pair is the ceiling. Per-slot similarity = `1 - |difference|`.

**A slot is SATURATED when its null is 1.0000 with zero spread**: two unrelated objects agree
perfectly on it, so it cannot carry identity however reliably it is measured.

## Contour — 6 of 27 slots measured, **2 saturated**

| slot | null | null sd | identity | |
|---|---|---|---|---|
| 0 | 0.6130 | 0.0889 | 0.6556 | carries a little |
| **2** | **1.0000** | **0.0000** | 1.0000 | **SATURATED** |
| 3 | 0.8267 | 0.0439 | 0.8315 | nearly saturated |
| 4 | 0.8426 | 0.0778 | 0.8569 | nearly saturated |
| **5** | **1.0000** | **0.0000** | 1.0000 | **SATURATED** |
| 6 | 0.8986 | 0.0677 | 0.9075 | nearly saturated |

The remaining 21 slots carry **sentinel values** (`-1e8` scale), i.e. **unmeasured and abstaining** —
C4's abstention, visible from outside.

**Only slot 0 separates identity from null at all** (0.6556 vs 0.6130, a 0.043 gap; slots 3/4/6 add
0.004–0.009). **Everything Contour can say about identity is in one slot, and it says very little.**

## CurveComplex — 23 of 44 slots measured, **15 saturated**

The 8 **informative** slots are 4–11:

| slot | null | null sd | identity | gap |
|---|---|---|---|---|
| **5** | **0.5070** | 0.2432 | 0.6454 | **+0.138** |
| **6** | **0.4817** | 0.2363 | 0.6221 | **+0.140** |
| 7 | 0.4798 | 0.1950 | 0.5379 | +0.058 |
| 8 | 0.5880 | 0.1491 | 0.6391 | +0.051 |
| 9 | 0.5568 | 0.1995 | 0.6407 | +0.084 |
| 10 | 0.7407 | 0.2367 | 0.8232 | +0.083 |
| 11 | 0.7322 | 0.1581 | 0.7757 | +0.044 |
| 4 | 0.7201 | 0.1241 | 0.7646 | +0.045 |

**Slots 5 and 6 are the only genuinely informative slots in either class** (null ~0.48–0.51, identity
~0.62–0.65) — they carry real, high-variance information. Slots 0–2 and 12–23 (15 of them) are
**exactly saturated**.

## What this says about the recorded nulls (and what it does not)

The recorded nulls — **Contour 0.93221**, **CurveComplex 0.93865** — sit **well above** the
informative slots' nulls (0.48–0.61) and **below** the saturated ones (1.0000). That is consistent
with a null computed over **all measured slots**: 21 near-saturated or saturated Contour slots out
of 27 pull the aggregate to 0.93, and the informative minority is averaged away.

**This is a consistency check, not a derivation.** The file does not recompute the recorded nulls,
and it must not be read as contradicting them: two different slot populations are involved and no
null was moved here.

**What it establishes:** the class null is **dominated by slots that carry no identity information**,
and the informative content sits in **1 slot (Contour) and 2 slots (CurveComplex)**. Any future
recalibration that wants these classes to carry identity has to be done **per slot**, not per class.

## Coverage caveat that must travel with this

`Contour` and `CurveComplex` nodes are **sparse and unevenly detected**: at `068-090` the 8 objects
show Contour nodes `58, 0, 0, 12, 13, 0, 22, 44` and CurveComplex `14, 0, 0, 2, 6, 0, 3, 13` —
**three of eight objects emit NONE**, and the null rests on **10 cross-class pairs**. That is thin,
and it is reported rather than smoothed: a per-slot null over 10 pairs and ≤58 nodes is a first
measurement, not a stable constant.
