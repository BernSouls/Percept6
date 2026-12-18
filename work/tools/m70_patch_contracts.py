#!/usr/bin/env python3
"""Patch contracts.READOUT_SCALES / READOUT_TEMPERATURE from the freshly
re-fit /tmp JSONs (audit MUST-FIX 2).  Run AFTER work/tools/m70_fit_readouts.py
and BEFORE m70_warm.py (contracts bytes feed m70_code_digest)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTRACTS = ROOT / "matching" / "m70" / "contracts.py"

sds = json.load(open("/tmp/m70_fit32_sds.json"))
temps = json.load(open("/tmp/m70_temperatures.json"))
src = CONTRACTS.read_text()

# ---- READOUT_SCALES dict literal ---------------------------------------
start = src.index("READOUT_SCALES: Dict[str, Tuple[float, ...]] = {")
end = src.index("}\n", start) + 1
lines = ["READOUT_SCALES: Dict[str, Tuple[float, ...]] = {"]
for ch in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE"):
    vals = ", ".join("%.4f" % v for v in sds[ch])
    lines.append('    "%s": (%s),' % (ch, vals))
lines.append("}")
new_scales = "\n".join(lines)
src = src[:start] + new_scales + src[end:]

# ---- READOUT_TEMPERATURE dict literal ----------------------------------
start = src.index("READOUT_TEMPERATURE: Dict[str, float] = {")
end = src.index("}\n", start) + 1
row = ", ".join('"%s": %.4f' % (ch, temps[ch])
                for ch in ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE"))
new_temp = ("READOUT_TEMPERATURE: Dict[str, float] = {\n    " + row + ",\n}")
src = src[:start] + new_temp + src[end:]

# ---- docstring date / n note -------------------------------------------
src = src.replace(
    "#: once and hardcoded; SD_FLOOR 0.05 guards near-constant dims.",
    "#: once and hardcoded; SD_FLOOR 0.05 guards near-constant dims.\n"
    "#: [2026-12-18 re-fit] recomputed after the axial-chroma / extent-\n"
    "#: scaled BOUNDARY / curvature-cap fixes (work/tools/m70_fit_readouts.py):\n"
    "#: n = 9600 = 32 FIT objects x 3 fit views x first 100 Places.")

CONTRACTS.write_text(src)
print("contracts patched:")
print(new_scales[:400], "...")
print(new_temp)
# validate import + dims
sys.path.insert(0, str(ROOT))
import ast
ast.parse(src)
print("AST OK")
