"""M64-C / C5 — F8 mask-isolation guard test.

The ETH-80 `-map.png` masks are EVALUATION-ONLY (F8): the visual front end
must NEVER read them.  This test scans every production Python module and
asserts that none of them references the mask files (by the `-map.png`
suffix, the `maps/` directory, or a mask-reading helper).  Masks may be
read only by work/tools and tests.

This is a static AST/source scan: no graph build, no mask read.
"""
import ast
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: production source trees that must NEVER read masks
PRODUCTION_DIRS = [
    "eth80_frontend.py",
    "perception",
    "lenses",
    "matching",
    "core",
    "orchestration",
    "concept_graph.py",
    "dynamics",
    "parameters",
    "memory",
]

#: substrings that indicate a mask read
MASK_MARKERS = ("-map.png", "maps/", "map_path", "read_mask", "load_mask",
                "-map\"", "-map'")


def _production_files():
    files = []
    for rel in PRODUCTION_DIRS:
        p = ROOT / rel
        if p.is_file() and p.suffix == ".py":
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.py")))
    return files


def test_no_production_module_reads_masks():
    offenders = []
    for f in _production_files():
        try:
            src = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        # skip pure comment/docstring matches by checking code lines only
        for lineno, line in enumerate(src.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for marker in MASK_MARKERS:
                if marker in line:
                    offenders.append("%s:%d: %s" % (f.relative_to(ROOT), lineno,
                                                    stripped[:80]))
    assert not offenders, (
        "F8 violation: production modules reference mask files:\n"
        + "\n".join(offenders))


def test_mask_files_exist_for_dev_objects():
    """Sanity: the evaluation masks are present (so C5 (a) can run)."""
    maps_dir = ROOT / "data" / "ETH-80-master" / "1" / "1" / "maps"
    assert maps_dir.is_dir(), "mask maps/ directory missing from corpus"
    assert any(maps_dir.glob("*-map.png")), "no -map.png files in maps/"
