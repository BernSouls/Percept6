"""M64-C / C5 — F8 mask-isolation guard test.

The ETH-80 `-map.png` masks are EVALUATION-ONLY (F8): the visual front end
must NEVER read them.  This test scans every production Python module and
asserts that none of them references the mask files (by the `-map.png`
suffix, the `maps/` directory, or a mask-reading helper).  The production reader treats its RGB input as unsegmented.

This is a static AST/source scan: no graph build, no mask read.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: production source trees that must NEVER read masks
PRODUCTION_DIRS = [
    "contracts", "fixed_features", "contours_ownership", "consensus",
    "enclosure", "figure", "motion_ego_rigidity",
    "channels_placemap", "similarity_scoring",
    "attention_memory", "geometry_3d", "learned_atoms",
    "orchestrator", "diagnostics_eval"
]

MASK_SUFFIXES = ("-map.png", "/maps/", "maps/")
MASK_SYMBOLS = {"map_path", "read_mask", "load_mask"}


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
        tree = ast.parse(f.read_text(encoding="utf-8"))
        docstrings = {n.body[0].value for n in ast.walk(tree)
                      if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                        ast.AsyncFunctionDef)) and n.body
                      and isinstance(n.body[0], ast.Expr)
                      and isinstance(n.body[0].value, ast.Constant)}
        for n in ast.walk(tree):
            symbol = getattr(n, "id", getattr(n, "attr", None))
            suspicious = symbol in MASK_SYMBOLS
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n not in docstrings:
                suspicious |= n.value.endswith(MASK_SUFFIXES)
            if suspicious:
                offenders.append(f"{f.relative_to(ROOT)}:{n.lineno}")
    assert not offenders, (
        "F8 violation: production modules reference mask files:\n"
        + "\n".join(offenders))
