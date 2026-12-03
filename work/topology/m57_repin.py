"""M57 RE-PIN, exact -- the numbers the four frozen-pin tests have to carry now.

The pins are NOT the calibrated objective's score; they are `placement_frontend.pair_score(q, r,
weight=0.5)` with the dense wiring OFF and the RETIRED pooled objective (`MATCH_OBJECTIVE =
"pooled_dice"`).  So this script calls exactly that, in exactly that environment, and prints the
full-precision value for each of the three pinned pairs -- twice, in two independent passes, so a
pin that is not stable to 1e-12 is caught here rather than in the test suite.

It also prints the same three pins measured with the four M57 switches OFF (the pre-repair graph),
which is what shows the pin moved BECAUSE of the repairs: with the switches off the value is the
old pin to within the switch-digest drift M57_STATUS documents.

Run:  .venv/bin/python work/topology/m57_repin.py [--write]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "topology"))

import m57_bench as B

PAIRS = [
    ("same_object", "data/ETH-80-master/1/1/apple1-035-045.png",
     "data/ETH-80-master/1/1/apple1-022-000.png", 0.3241486437395313),
    ("same_class", "data/ETH-80-master/1/1/apple1-035-045.png",
     "data/ETH-80-master/1/2/apple2-035-045.png", 0.2982956593527176),
    ("cup_same_class", "data/ETH-80-master/4/1/cup1-035-045.png",
     "data/ETH-80-master/4/2/cup2-035-045.png", 0.41213716145792983),
]

DENSE = ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN", "PLACEMENT_DOOR_DENSE_WIRING")


def _pin(arm: str, q: str, r: str) -> float:
    """The exact quantity the tests assert."""
    import parameters as P
    from matching import placement_frontend as FE
    prev = B._cook(arm)
    saved = {n: getattr(P, n, None) for n in DENSE + ("MATCH_OBJECTIVE",)}
    try:
        for n in DENSE:
            setattr(P, n, False)
        P.MATCH_OBJECTIVE = "pooled_dice"
        FE.clear_cells()
        return float(FE.pair_score(str(ROOT / q), str(ROOT / r), weight=0.5))
    finally:
        for n, v in saved.items():
            if v is None:
                try:
                    delattr(P, n)
                except AttributeError:
                    pass
            else:
                setattr(P, n, v)
        FE.clear_cells()
        B.restore(prev)


def main() -> None:
    out = {"pins": {}, "old": {}}
    for name, q, r, old in PAIRS:
        first = _pin("m57_repaired", q, r)
        second = _pin("m57_repaired", q, r)
        hist = _pin("m57_historical", q, r)
        out["pins"][name] = {"pair": [q, r], "value": first, "repeat": second,
                             "stable": abs(first - second) < 1e-12,
                             "old_pin": old, "delta": first - old,
                             "pre_repair_value": hist, "pre_repair_delta": hist - old}
        print(f"{name:16s} NEW {first!r:22s} (repeat diff {abs(first-second):.1e}) "
              f"old {old!r} d={first-old:+.6f}  | switches-off {hist!r} d={hist-old:+.2e}",
              flush=True)
    if "--write" in sys.argv:
        p = ROOT / "Topology" / "m57_repin.json"
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
