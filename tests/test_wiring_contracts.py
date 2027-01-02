"""Stage-1 wiring contracts (fast, AST-only, no cv2 import).

Pins the docs/mechanisms/ layout produced by Stage 1:
  * all 14 folders exist with WIRING.md (8 mandated headings),
    ATTACH_LIST.txt and CONTEXT_BUNDLE* files;
  * every live .py outside tests/ has exactly one primary owner
    in docs/mechanisms/manifest.json (package-marker allowlist);
  * former matching/ packages (now flat top-level packages,
    incl. learned_atoms/) stay cv2-free;
  * a frozen reverse-import baseline: passes today, fails when a
    NEW forbidden cross-folder import appears;
  * scripts/build_wiring_bundles.py --check exits 0.
"""
import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MECH = ROOT / "docs" / "mechanisms"
MANIFEST = MECH / "manifest.json"
BUILDER = ROOT / "scripts" / "build_wiring_bundles.py"

HEADINGS = (
    "## Owned Files & Entrypoints",
    "## Purpose & 3-State Semantics",
    "## Input Signals",
    "## Output Signals",
    "## Formulas, Thresholds & Constants",
    "## Cross-Talk: Lateral & Top-Down",
    "## Known Bugs, Legacy & Compromises",
    "## Pin Tests & Standalone Audit Checklist",
)

# Frozen cross-folder import baseline (Stage-1 freeze, HEAD 0da90bd;
# refined at Stage-2 Step 0).  Two sets:
#   ALLOWED_LAYER_EDGES    -- normal dependencies (consumer imports
#                             lower-layer producer; hub/top folders
#                             12/13 importing downward included).
#   KNOWN_BACK_EDGES_TO_FIX -- true reverse/upward edges against the
#                             documented layering, scheduled for
#                             eventual removal; do NOT grow this set.
# A NEW edge in EITHER set fails the test.  Removing an edge is
# welcome (move it out of the set deliberately, with a wiring note).
ALLOWED_LAYER_EDGES = {
    ("01_fixed_features", "00_contracts"),
    ("01_fixed_features", "02_contours_ownership"),
    ("02_contours_ownership", "00_contracts"),
    ("02_contours_ownership", "01_fixed_features"),
    ("03_consensus", "00_contracts"),  # Phase 2: parameters->_text home
    ("03_consensus", "01_fixed_features"),
    ("03_consensus", "02_contours_ownership"),
    ("04_enclosure", "00_contracts"),  # Phase 2: parameters->_text home
    ("04_enclosure", "01_fixed_features"),
    ("04_enclosure", "02_contours_ownership"),  # planes_from_rgb
    ("04_enclosure", "03_consensus"),  # TYPE_CHECKING BoundaryLayers
    ("05_figure", "02_contours_ownership"),
    ("05_figure", "03_consensus"),
    ("05_figure", "04_enclosure"),
    ("05_figure", "07_channels_placemap"),
    ("06_motion_ego_rigidity", "00_contracts"),
    ("06_motion_ego_rigidity", "01_fixed_features"),  # tracking_view DenseField/frontend
    ("06_motion_ego_rigidity", "07_channels_placemap"),  # tracking_view PLACE_MIN
    ("06_motion_ego_rigidity", "08_similarity_scoring"),  # dorsal:1339 salience socket
    ("06_motion_ego_rigidity", "10_geometry_3d"),
    ("07_channels_placemap", "00_contracts"),
    ("07_channels_placemap", "01_fixed_features"),
    ("08_similarity_scoring", "00_contracts"),
    ("08_similarity_scoring", "01_fixed_features"),
    ("08_similarity_scoring", "06_motion_ego_rigidity"),
    ("08_similarity_scoring", "07_channels_placemap"),
    ("08_similarity_scoring", "10_geometry_3d"),
    ("09_attention_memory", "00_contracts"),
    ("09_attention_memory", "10_geometry_3d"),
    ("10_geometry_3d", "00_contracts"),
    ("11_learned_atoms", "07_channels_placemap"),
    ("11_learned_atoms", "08_similarity_scoring"),
    ("12_orchestrator", "00_contracts"),
    ("12_orchestrator", "01_fixed_features"),
    ("12_orchestrator", "03_consensus"),
    ("12_orchestrator", "04_enclosure"),  # Phase 1: direct (was via figure)
    ("12_orchestrator", "05_figure"),
    ("12_orchestrator", "06_motion_ego_rigidity"),
    ("12_orchestrator", "07_channels_placemap"),
    ("12_orchestrator", "08_similarity_scoring"),
    ("12_orchestrator", "09_attention_memory"),
    ("12_orchestrator", "10_geometry_3d"),
    ("13_diagnostics_eval", "00_contracts"),
    ("13_diagnostics_eval", "01_fixed_features"),
    ("13_diagnostics_eval", "03_consensus"),
    ("13_diagnostics_eval", "04_enclosure"),  # Phase 1: make_xray_z8b direct
    ("13_diagnostics_eval", "05_figure"),
    ("13_diagnostics_eval", "06_motion_ego_rigidity"),
    ("13_diagnostics_eval", "07_channels_placemap"),
    ("13_diagnostics_eval", "08_similarity_scoring"),
    ("13_diagnostics_eval", "09_attention_memory"),
    ("13_diagnostics_eval", "10_geometry_3d"),
    ("13_diagnostics_eval", "11_learned_atoms"),
    ("13_diagnostics_eval", "12_orchestrator"),
}

KNOWN_BACK_EDGES_TO_FIX = {
    ("00_contracts", "01_fixed_features"),   # digests.py -> graph.cache/recipe
    ("01_fixed_features", "04_enclosure"),   # enclosure helpers pulled into lenses path
    ("02_contours_ownership", "04_enclosure"),
    ("03_consensus", "07_channels_placemap"),  # _rgb_to_lab private upward import
    ("08_similarity_scoring", "09_attention_memory"),  # pipeline -> attention_wiring
    ("09_attention_memory", "06_motion_ego_rigidity"),
    ("09_attention_memory", "08_similarity_scoring"),
    ("09_attention_memory", "13_diagnostics_eval"),  # attention_wiring -> diagnostics
}

FORBIDDEN_BASELINE = ALLOWED_LAYER_EDGES | KNOWN_BACK_EDGES_TO_FIX


ALLOWLIST = set()
# Final flatten: every live .py is manifest-owned; the 13 Phase-2
# forwarding shims and the mechanisms/ wrapper are gone, so the
# allowlist is empty.  Package __init__.py files are owned entries.


def _manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _live_py():
    out = subprocess.run(
        ["git", "ls-files", "*.py"], cwd=ROOT,
        capture_output=True, text=True, check=True).stdout
    files = []
    for line in out.splitlines():
        p = line.strip()
        if p.startswith("tests/"):
            continue
        files.append(p)
    # Untracked-but-present deliverables (builder; newly extracted
    # Stage-2 modules before their first commit) are part of the tree.
    man = _manifest()
    for folder, spec in man["folders"].items():
        for f in spec["files"]:
            if (ROOT / f).exists() and f not in files:
                files.append(f)
    return sorted(files)


def _owner_map(man):
    owner = {}
    for folder, spec in man["folders"].items():
        for f in spec["files"]:
            owner[f] = folder
    return owner


def _resolve(mod, owner):
    parts = mod.split(".")
    for k in range(len(parts), 0, -1):
        p = "/".join(parts[:k]) + ".py"
        if p in owner:
            return p
        p2 = "/".join(parts[:k]) + "/__init__.py"
        if p2 in owner:
            return p2
    return None


def test_fourteen_folders_with_wiring_and_bundles():
    man = _manifest()
    folders = sorted(man["folders"].keys())
    assert len(folders) == 14, folders
    for folder in folders:
        d = MECH / folder
        assert d.is_dir(), f"missing folder {folder}"
        wiring = d / "WIRING.md"
        assert wiring.exists(), f"{folder}: WIRING.md missing"
        text = wiring.read_text(encoding="utf-8")
        for h in HEADINGS:
            assert h in text, f"{folder}: heading missing: {h}"
        assert (d / "ATTACH_LIST.txt").exists(), f"{folder}: ATTACH_LIST.txt"
        bundles = sorted(d.glob("CONTEXT_BUNDLE*.md"))
        assert bundles, f"{folder}: no CONTEXT_BUNDLE*"


def test_global_maps_exist():
    for name in ("INDEX.md", "CROSS_TALK_MATRIX.md",
                 "FORMULAS_AND_CONSTANTS.md", "DEAD_AND_LEGACY.md"):
        assert (MECH / name).exists(), f"global map missing: {name}"


def test_every_live_py_owned_exactly_once():
    man = _manifest()
    owner = _owner_map(man)
    seen = {}
    for folder, spec in man["folders"].items():
        for f in spec["files"]:
            assert f not in seen, f"duplicate owner for {f}"
            seen[f] = folder
    live = set(_live_py())
    assert live - set(owner) - ALLOWLIST == set(), \
        f"unassigned live files: {sorted(live - set(owner) - ALLOWLIST)}"
    assert set(owner) - live == set(), \
        f"owned but not live: {sorted(set(owner) - live)}"


# [Speedup Step 2] the single cv2-allowlisted file (see
# test_matching_has_zero_cv2_imports).
CV2_ALLOWLIST = {"fixed_features/filters.py"}


# Every package that received former matching/ files
# (incl. learned_atoms/, ex matching/atoms/) stays cv2-free.
CV2_BAN_DIRS = ("learned_atoms", "contracts",
                "fixed_features", "motion_ego_rigidity",
                "channels_placemap", "similarity_scoring",
                "attention_memory", "geometry_3d",
                "diagnostics_eval")


def test_matching_has_zero_cv2_imports():
    offenders = []
    for ban_dir in CV2_BAN_DIRS:
        for py in (ROOT / ban_dir).rglob("*.py"):
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for n in names:
                    if n == "cv2" or n.startswith("cv2."):
                        _rel = f"{py.relative_to(ROOT)}"
                        # [Speedup Step 2] explicit narrow allowlist:
                        # the front-end Gabor bank (fixed_features/
                        # filters.py) runs its convolution backend on
                        # cv2.filter2D per the authorized speedup
                        # (parity-pinned, docs/verification/
                        # speed_profile_step1.md).  Every other file
                        # in the banned packages stays cv2-free.
                        if _rel in CV2_ALLOWLIST:
                            continue
                        offenders.append(f"{_rel}:{node.lineno}")
    assert offenders == [], f"cv2 imports in former matching/ packages: {offenders}"


def test_no_new_forbidden_cross_folder_imports():
    man = _manifest()
    owner = _owner_map(man)
    edges = set()
    for path, folder in owner.items():
        try:
            tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            cands = []
            if isinstance(node, ast.ImportFrom):
                if node.module:
                    cands.append(node.module)
                    cands += [node.module + "." + a.name for a in node.names]
                if node.level:
                    base = "/".join(path.split("/")[:-node.level]) \
                        if "/" in path else ""
                    base = base.replace("/", ".")
                    if node.module:
                        cands.append(base + "." + node.module)
                    for a in node.names:
                        cands.append(((base + "." + node.module)
                                      if node.module else base)
                                     + "." + a.name)
            elif isinstance(node, ast.Import):
                cands += [a.name for a in node.names]
            for m in cands:
                target = _resolve(m, owner)
                if target and owner.get(target) not in (None, folder):
                    edges.add((folder, owner[target]))
    new_edges = edges - FORBIDDEN_BASELINE
    assert new_edges == set(), \
        f"NEW cross-folder import edges not in frozen baseline: " \
        f"{sorted(new_edges)} (classify into ALLOWED_LAYER_EDGES or " \
        f"KNOWN_BACK_EDGES_TO_FIX + wiring docs deliberately)"
    remaining_back = edges & KNOWN_BACK_EDGES_TO_FIX
    assert len(remaining_back) <= len(KNOWN_BACK_EDGES_TO_FIX)


def test_bundle_check_exits_zero():
    proc = subprocess.run(
        [sys.executable, str(BUILDER), "--check"], cwd=ROOT,
        capture_output=True, text=True)
    assert proc.returncode == 0, \
        f"--check failed:\n{proc.stdout}\n{proc.stderr}"
