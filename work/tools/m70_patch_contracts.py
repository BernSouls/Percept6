#!/usr/bin/env python3
"""Patch contracts.READOUT_SCALES / READOUT_TEMPERATURE from the freshly
re-fit /tmp JSONs (audit MUST-FIX 2).  Run AFTER work/tools/m70_fit_readouts.py
and BEFORE m70_warm.py (contracts bytes feed m70_code_digest).

[v2 Batch1] reads /tmp/m70_fit_readouts_meta.json written by
m70_fit_readouts.py, validates exact channel dims + finiteness + > 0 BEFORE
touching contracts.py, and writes the REAL run metadata into the contracts
note (pool_mode, frame_mode, all_places, views, n_total) instead of a
hardcoded "first 100 Places" note.
"""
from __future__ import annotations

import datetime
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTRACTS = ROOT / "matching" / "m70" / "contracts.py"
DIMS = {"BOUNDARY": 39, "COLOUR": 57, "SURFACE": 33, "STRUCTURE": 5}
#: [v2.1] physical minimum scale per (channel, slot); kept in sync with
#: contracts.READOUT_SCALE_FLOORS and m70_fit_readouts.SCALE_FLOORS.
SCALE_FLOORS = {
    "BOUNDARY": {24: 0.25, 25: 0.25, 26: 0.50, 28: 0.25, 29: 0.25,
                 30: 0.25, 31: 0.10, 32: 0.10, 33: 0.10, 34: 0.10,
                 35: 0.10, 36: 0.10, 37: 0.10, 38: 0.10},
    "COLOUR": {},
    "SURFACE": {26: 0.25, 30: 0.25, 31: 0.50, 32: 0.50},
    "STRUCTURE": {3: 0.25},
}
SD_PATH = "/tmp/m70_fit32_sds.json"
TEMP_PATH = "/tmp/m70_temperatures.json"
META_PATH = "/tmp/m70_fit_readouts_meta.json"

_OLD_NOTE_RE = re.compile(
    r"#: \[[^\n]*re-fit\][^\n]*\n(?:#: [^\n]*\n)*")


def validate_meta(sds, temps, meta):
    """Raise ValueError on any bad scale/temperature/meta payload."""
    if not isinstance(meta, dict):
        raise ValueError("missing readouts metadata (run m70_fit_readouts.py)")
    for k in ("n_total", "pool_mode", "frame_mode", "all_places", "views",
              "kernel"):
        if k not in meta:
            raise ValueError("readouts metadata missing %r" % (k,))
    if meta.get("kernel") != "per_dim":
        raise ValueError("readouts metadata kernel %r != 'per_dim'"
                         % (meta.get("kernel"),))
    if int(meta["n_total"]) <= 0:
        raise ValueError("readouts metadata n_total must be > 0")
    if set(sds) != set(DIMS):
        raise ValueError("scales channels %r != %r" % (sorted(sds),
                                                       sorted(DIMS)))
    if set(temps) != set(DIMS):
        raise ValueError("temps channels %r != %r" % (sorted(temps),
                                                      sorted(DIMS)))
    for ch, dim in DIMS.items():
        vals = sds[ch]
        if not isinstance(vals, list) or len(vals) != dim:
            raise ValueError("READOUT_SCALES[%s] length %r != %d"
                             % (ch, len(vals) if isinstance(vals, list)
                                else None, dim))
        floors = SCALE_FLOORS.get(ch, {})
        for k, v in enumerate(vals):
            f = float(v)
            if not (f == f and abs(f) != float("inf")) or f <= 0.0:
                raise ValueError("READOUT_SCALES[%s] non-finite or <= 0: %r"
                                 % (ch, v))
            floor = float(floors.get(k, 0.0))
            if f < floor - 1e-12:
                raise ValueError(
                    "READOUT_SCALES[%s][%d] = %.4f below physical floor %.4f"
                    % (ch, k, f, floor))
        t = float(temps[ch])
        if not (t == t and abs(t) != float("inf")) or t <= 0.0:
            raise ValueError("READOUT_TEMPERATURE[%s] must be finite > 0: %r"
                             % (ch, temps[ch]))
    return True


def note_lines(meta):
    views = ", ".join(str(v) for v in meta["views"])
    per_view = meta.get("n_per_view", "?")
    return (
        "#: [%s re-fit] recomputed by work/tools/m70_fit_readouts.py:\n"
        "#: pool_mode=%s, frame_mode=%s, all_places=%s, n_per_view=%s,\n"
        "#: views=(%s), n_total=%d (%d views), kernel=per_dim\n"
        "#: (T solved for random-pair mean per-dim agreement == e^-1).\n"
        % (meta.get("date") or datetime.date.today().isoformat(),
           meta["pool_mode"], meta["frame_mode"],
           bool(meta["all_places"]), per_view, views,
           int(meta["n_total"]), int(meta.get("n_views", 0))))


def patch_text(src, sds, temps, meta):
    """Return patched contracts.py source text."""
    validate_meta(sds, temps, meta)
    start = src.index("READOUT_SCALES: Dict[str, Tuple[float, ...]] = {")
    end = src.index("}\n", start) + 1
    lines = ["READOUT_SCALES: Dict[str, Tuple[float, ...]] = {"]
    for ch in DIMS:
        floors = SCALE_FLOORS.get(ch, {})
        #: [v2.3 Block A] non-destructive: max(fitted, floor), never clobber
        #: a fitted value that already sits above its physical floor.
        vals = ", ".join("%.4f" % max(float(v), float(floors.get(k, 0.0)))
                         for k, v in enumerate(sds[ch]))
        lines.append('    "%s": (%s),' % (ch, vals))
    lines.append("}")
    src = src[:start] + "\n".join(lines) + src[end:]

    start = src.index("READOUT_TEMPERATURE: Dict[str, float] = {")
    end = src.index("}\n", start) + 1
    row = ", ".join('"%s": %.4f' % (ch, float(temps[ch])) for ch in DIMS)
    new_temp = ("READOUT_TEMPERATURE: Dict[str, float] = {\n    " + row
                + ",\n}\n")
    src = src[:start] + new_temp + src[end:]

    #: replace any previous re-fit note block, then append the real one
    src = _OLD_NOTE_RE.sub("", src)
    anchor = "#: once and hardcoded; SD_FLOOR 0.05 guards near-constant dims.\n"
    pos = src.index(anchor) + len(anchor)
    src = src[:pos] + note_lines(meta) + src[pos:]
    return src


def main() -> int:
    try:
        sds = json.load(open(SD_PATH))
        temps = json.load(open(TEMP_PATH))
        meta = json.load(open(META_PATH))
    except Exception as e:
        raise SystemExit("missing/bad refit JSONs (%s) -- run "
                         "work/tools/m70_fit_readouts.py first" % (e,))
    src = CONTRACTS.read_text(encoding="utf-8")
    new_src = patch_text(src, sds, temps, meta)
    CONTRACTS.write_text(new_src, encoding="utf-8")
    print("contracts patched:")
    print(new_src[new_src.index("READOUT_SCALES"):][:400], "...")
    print(note_lines(meta))
    sys.path.insert(0, str(ROOT))
    import ast
    ast.parse(new_src)
    print("AST OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
