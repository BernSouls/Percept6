### `scripts/build_wiring_bundles.py:1-537`

```python
#!/usr/bin/env python3
"""[Stage 1] Build self-contained audit bundles for docs/mechanisms/.

Pure-Python AST tooling (no imports of repo code, so it runs on a
bare clone).  Reads docs/mechanisms/manifest.json (folder -> owned
files + line-range slices + allowlist) and generates, per folder:

  CONTEXT_BUNDLE.md            (or _part1/_part2... when > ~115 KB,
                                part1 carries the table of contents)
  ATTACH_LIST.txt

Bundle contents: stamped header (git SHA + HEAD commit date),
owned files verbatim (or declared slices), 1-hop external symbols
referenced by owned code (verbatim, path:start-end), external
caller snippets from importing files, and a pin-test index.

CLI:
  (default)   regenerate all bundles + attach lists (LF, deterministic)
  --check     exit 1 if any bundle/attach list is missing or stale
  --export NN_name --out DIR
              copy owned files/slices, WIRING.md, CONTEXT_BUNDLE*.md
              and pin tests into DIR (repo-relative layout)
"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MECH = ROOT / "docs" / "mechanisms"
MANIFEST_PATH = MECH / "manifest.json"
MAX_PART_BYTES = 115_000
SNIPPET_CTX = 14
MAX_SNIPPETS_PER_FOLDER = 70


# ---------------------------------------------------------------- git
def git_head():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True,
                             timeout=20).stdout.strip() or "unknown"
        date = subprocess.run(["git", "log", "-1", "--format=%cs"],
                              cwd=ROOT, capture_output=True, text=True,
                              timeout=20).stdout.strip() or "unknown"
        return sha, date
    except Exception:
        return "unknown", "unknown"


# ---------------------------------------------------------------- repo index
def live_py_files():
    out = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT,
                         capture_output=True, text=True,
                         timeout=30).stdout.split()
    files = {p for p in out if not p.startswith("tests/")}
    # This builder (and its manifest) may be untracked on first run;
    # index everything the manifest/tests reference from disk too.
    try:
        man = json.loads((ROOT / "docs" / "mechanisms" / "manifest.json")
                         .read_text(encoding="utf-8"))
        for spec in man["folders"].values():
            files.update(spec["files"])
    except (OSError, ValueError, KeyError):
        pass
    files.add("scripts/build_wiring_bundles.py")
    return sorted(files)


class SrcFile:
    """Parsed repo file: lines + top-level symbol index + imports."""

    def __init__(self, rel):
        self.rel = rel
        self.path = ROOT / rel
        self.text = self.path.read_text(encoding="utf-8", errors="replace")
        self.lines = self.text.splitlines()
        self.n_lines = len(self.lines)
        try:
            self.tree = ast.parse(self.text)
        except SyntaxError:
            self.tree = None
        self.symbols = {}   # name -> (start, end, kind)
        self.imports = []   # (resolved_rel_or_None, module_dotted, [names], level)
        if self.tree is not None:
            for node in self.tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.symbols[node.name] = (node.lineno,
                                               node.end_lineno, "def")
                elif isinstance(node, ast.ClassDef):
                    self.symbols[node.name] = (node.lineno,
                                               node.end_lineno, "class")
                elif isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            self.symbols[t.id] = (node.lineno,
                                                  node.end_lineno, "const")
                elif isinstance(node, ast.AnnAssign) \
                        and isinstance(node.target, ast.Name):
                    end = node.end_lineno or node.lineno
                    self.symbols[node.target.id] = (node.lineno, end,
                                                    "const")
            for node in ast.walk(self.tree):
                if isinstance(node, ast.ImportFrom):
                    self.imports.append((node.module or "", node.level,
                                         [a.name for a in node.names]))
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        self.imports.append((a.name, 0, []))

    def extract(self, start, end):
        return "\n".join(self.lines[start - 1:end])


def resolve_module(from_rel, module, level, index):
    """Resolve an import in file `from_rel` to a repo-relative .py path."""
    if level:
        parts = Path(from_rel).parent.parts
        base = parts[:len(parts) - level + 1] if level <= len(parts) \
            else ()
        cands = ["/".join(base + tuple(module.split(".")))] if module \
            else ["/".join(base)]
    else:
        cands = [module.replace(".", "/")]
    for c in cands:
        for cand in (c + ".py", c + "/__init__.py"):
            if cand in index:
                return cand
    return None


class Repo:
    def __init__(self):
        self.files = {}
        for rel in live_py_files():
            try:
                self.files[rel] = SrcFile(rel)
            except FileNotFoundError:
                pass
        self.tests = {}
        for rel in sorted((ROOT / "tests").rglob("*.py")):
            r = rel.relative_to(ROOT).as_posix()
            self.tests[r] = SrcFile(r)

    def importers_of(self, target_rel):
        """Files (live) that import from target_rel's module."""
        out = []
        for rel, sf in self.files.items():
            if rel == target_rel:
                continue
            for (mod, level, _names) in sf.imports:
                if resolve_module(rel, mod, level, self.files) == target_rel:
                    out.append(rel)
                    break
        return sorted(out)


# ---------------------------------------------------------------- manifest
def load_manifest():
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def unassigned(manifest, repo):
    owned = set()
    for spec in manifest["folders"].values():
        owned.update(spec.get("files", []))
    allow = set(manifest.get("allowlist", {}))
    return sorted(set(repo.files) - owned - allow)


def folder_of(manifest, rel):
    for name, spec in manifest["folders"].items():
        if rel in spec.get("files", []):
            return name
    return None


# ---------------------------------------------------------------- bundle parts
def referenced_external_symbols(repo, manifest, folder, owned_rels):
    """1-hop external symbols used by owned code: from-imports of repo
    modules (symbol-level verbatim) + transitive parameters/_text.py
    constants referenced by owned code or by those symbols."""
    owned_set = set(owned_rels)
    wanted = {}   # (rel, sym) -> (start, end, kind)
    text_refs = set()
    for rel in owned_rels:
        sf = repo.files[rel]
        for (mod, level, names) in sf.imports:
            tgt = resolve_module(rel, mod, level, repo.files)
            if tgt is None or tgt in owned_set:
                continue
            tsf = repo.files[tgt]
            for nm in names:
                if nm in tsf.symbols:
                    wanted[(tgt, nm)] = tsf.symbols[nm]
        # names mentioned anywhere in owned source (for _text pull-in)
        text_refs.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sf.text))
    # transitive: parameters/_text.py constants referenced by name
    trel = "contracts/_text.py"
    if trel in repo.files and trel not in owned_set:
        tsf = repo.files[trel]
        for nm, rng in tsf.symbols.items():
            if nm in text_refs:
                wanted[(trel, nm)] = rng
    return sorted(wanted.items())


def caller_snippets(repo, manifest, folder, owned_rels, owned_set):
    """Snippets from NON-owned files that import an owned module and
    reference one of its top-level symbols (20-40 lines context)."""
    cand = []  # (priority, rel, start, end, sym)
    sym_by_file = {}
    for rel in owned_rels:
        sym_by_file[rel] = set(repo.files[rel].symbols)
    importers = set()
    for rel in owned_rels:
        importers.update(repo.importers_of(rel))
    importers -= owned_set
    prio = lambda r: (0 if r == "orchestrator/runner.py" else
                      1 if r.startswith("scripts/inspect") else
                      2 if r.startswith("scripts/") else 3)
    for rel in sorted(importers, key=lambda r: (prio(r), r)):
        sf = repo.files[rel]
        refs = set()
        for (mod, level, names) in sf.imports:
            tgt = resolve_module(rel, mod, level, repo.files)
            if tgt in sym_by_file:
                refs.update(n for n in names if n in sym_by_file[tgt])
                # module-attribute usage: search owned symbols textually
                refs.update(sym_by_file[tgt])
        if not refs:
            continue
        hits = []
        for sym in sorted(refs):
            for m in re.finditer(r"\b" + re.escape(sym) + r"\b", sf.text):
                ln = sf.text.count("\n", 0, m.start()) + 1
                hits.append((ln, sym))
        hits.sort()
        used = []
        for ln, sym in hits:
            if any(abs(ln - u) <= 2 * SNIPPET_CTX for u, _ in used):
                continue
            used.append((ln, sym))
            if len(used) >= 3:
                break
        for ln, sym in used:
            cand.append((prio(rel), rel,
                         max(1, ln - SNIPPET_CTX),
                         min(sf.n_lines, ln + SNIPPET_CTX), sym))
    cand.sort()
    return cand[:MAX_SNIPPETS_PER_FOLDER]


def pin_tests_for(repo, owned_rels):
    stems = set()
    for rel in owned_rels:
        p = Path(rel)
        stems.add(p.stem)
        stems.add(rel)
    out = []
    for trel in sorted(repo.tests):
        sf = repo.tests[trel]
        if any(s in sf.text for s in stems):
            fns = sorted(n for n, (_a, _b, k) in sf.symbols.items()
                         if n.startswith("test_"))
            out.append((trel, fns))
    return out


def build_folder(repo, manifest, name, sha, date):
    spec = manifest["folders"][name]
    owned = sorted(spec.get("files", []))
    slices = spec.get("slices", [])
    owned_set = set(owned)
    blocks = []  # (title, body)

    hdr = [f"# CONTEXT BUNDLE — {name}", "",
           f"HEAD: {sha}  (commit date {date})", "",
           "## Owned files (primary ownership)", ""]
    for rel in owned:
        hdr.append(f"- `{rel}` ({repo.files[rel].n_lines} lines)")
    for sl in slices:
        hdr.append(f"- slice `{sl['path']}:{sl['start']}-{sl['end']}`"
                   f" — {sl.get('label', '')}")
    hdr += ["", "This bundle is self-contained: owned code verbatim first,"
            " then 1-hop external symbols, external caller snippets,"
            " and the pin-test index. Pair with WIRING.md."]
    blocks.append(("__HEADER__", "\n".join(hdr)))

    for rel in owned:
        sf = repo.files[rel]
        body = f"### `{rel}:1-{sf.n_lines}`\n\n```python\n{sf.text}\n```"
        blocks.append((f"owned:{rel}", body))
    for sl in slices:
        sf = repo.files[sl["path"]]
        seg = sf.extract(sl["start"], sl["end"])
        body = (f"### `{sl['path']}:{sl['start']}-{sl['end']}`"
                f" — {sl.get('label', '')}\n\n```python\n{seg}\n```")
        blocks.append((f"slice:{sl['path']}:{sl['start']}", body))

    ext = referenced_external_symbols(repo, manifest, name, owned)
    for (rel, sym), (a, b, kind) in ext:
        seg = repo.files[rel].extract(a, b)
        body = f"### `{rel}:{a}-{b}` — {kind} `{sym}`\n\n```python\n{seg}\n```"
        blocks.append((f"ext:{rel}:{sym}", body))

    for (_p, rel, a, b, sym) in caller_snippets(repo, manifest, name,
                                                owned, owned_set):
        seg = repo.files[rel].extract(a, b)
        body = (f"### caller `{rel}:{a}-{b}` (references `{sym}`)"
                f"\n\n```python\n{seg}\n```")
        blocks.append((f"caller:{rel}:{a}", body))

    pins = pin_tests_for(repo, owned)
    lines = ["## Pin tests (index only — bodies live in tests/)", ""]
    for trel, fns in pins:
        lines.append(f"- `{trel}`: " +
                     (", ".join(f"`{f}`" for f in fns) if fns else "(helpers)"))
    if not pins:
        lines.append("- (none discovered by module-stem reference)")
    blocks.append(("__PINS__", "\n".join(lines)))

    # ---- shard ------------------------------------------------------
    parts, cur, cur_bytes = [], [], 0
    rendered = []
    for title, body in blocks:
        rendered.append((title, body))
    toc_lines = ["", "## Table of contents", ""]
    for i, (title, _b) in enumerate(rendered):
        toc_lines.append(f"- block {i + 1}: `{title}`")
    toc = "\n".join(toc_lines)
    def _split_block(title, body):
        """Yield (sub-title, chunk) pieces each <= MAX_PART_BYTES,
        splitting oversized blocks at line boundaries (Stage-1 fix:
        a single huge owned file must not produce a 267 KB part)."""
        raw = body + "\n"
        if len(raw.encode("utf-8")) <= MAX_PART_BYTES:
            yield title, raw
            return
        buf, n = [], 0
        k = 0
        for line in raw.splitlines(keepends=True):
            ln = len(line.encode("utf-8"))
            if buf and n + ln > MAX_PART_BYTES:
                yield f"{title} (cont. {k})", "".join(buf)
                k += 1
                buf, n = [], 0
            buf.append(line)
            n += ln
        if buf:
            yield f"{title} (cont. {k})", "".join(buf)

    for title, body in rendered:
        for _st, chunk in _split_block(title, body):
            n = len(chunk.encode("utf-8"))
            if cur and cur_bytes + n > MAX_PART_BYTES:
                parts.append(cur)
                cur, cur_bytes = [], 0
            cur.append(chunk)
            cur_bytes += n
    if cur:
        parts.append(cur)
    # inject TOC into part 1 right after header block
    parts[0].insert(1, toc + "\n")
    names = []
    if len(parts) == 1:
        names = ["CONTEXT_BUNDLE.md"]
        contents = {"CONTEXT_BUNDLE.md": "\n".join(parts[0])}
    else:
        contents = {}
        for i, part in enumerate(parts, 1):
            nm = f"CONTEXT_BUNDLE_part{i}.md"
            names.append(nm)
            contents[nm] = "\n".join(part)

    attach = [f"# ATTACH_LIST for {name} — hand ALL of these to the AI "
              f"alongside WIRING.md", "# (owned files + pin tests)"]
    attach += owned
    for sl in slices:
        attach.append(f"{sl['path']}  # slice :{sl['start']}-{sl['end']}")
    for trel, _f in pins:
        attach.append(trel)
    attach.append(f"docs/mechanisms/{name}/WIRING.md")
    for nm in names:
        attach.append(f"docs/mechanisms/{name}/{nm}")
    return contents, "\n".join(attach) + "\n", pins


def folder_dir(name):
    return MECH / name


def generate(manifest, repo):
    sha, date = git_head()
    out = {}
    for name in sorted(manifest["folders"]):
        contents, attach, _pins = build_folder(repo, manifest, name,
                                               sha, date)
        out[name] = (contents, attach)
    return out


def write_all(manifest, repo):
    gen = generate(manifest, repo)
    changed = []
    for name, (contents, attach) in sorted(gen.items()):
        d = folder_dir(name)
        d.mkdir(parents=True, exist_ok=True)
        # drop stale bundle parts from earlier shardings
        for old in d.glob("CONTEXT_BUNDLE*.md"):
            if old.name not in contents:
                old.unlink()
        for fname, text in sorted(contents.items()):
            p = d / fname
            data = text if text.endswith("\n") else text + "\n"
            if not p.exists() or p.read_text(encoding="utf-8") != data:
                p.write_text(data, encoding="utf-8", newline="\n")
                changed.append(f"{name}/{fname}")
        ap = d / "ATTACH_LIST.txt"
        if not ap.exists() or ap.read_text(encoding="utf-8") != attach:
            ap.write_text(attach, encoding="utf-8", newline="\n")
            changed.append(f"{name}/ATTACH_LIST.txt")
    return changed


def _normalize_stamp(text):
    # The HEAD stamp necessarily changes when the bundle itself is
    # committed; freshness is everything EXCEPT that one line.
    return re.sub(r"(?m)^HEAD: .*$", "HEAD: <stamp>", text)


def check_all(manifest, repo):
    gen = generate(manifest, repo)
    problems = []
    for name, (contents, attach) in sorted(gen.items()):
        d = folder_dir(name)
        for fname, text in sorted(contents.items()):
            p = d / fname
            want = text if text.endswith("\n") else text + "\n"
            if not p.exists():
                problems.append(f"missing {name}/{fname}")
            elif _normalize_stamp(
                    p.read_text(encoding="utf-8")) != _normalize_stamp(want):
                problems.append(f"stale {name}/{fname}")
        ap = d / "ATTACH_LIST.txt"
        if not ap.exists():
            problems.append(f"missing {name}/ATTACH_LIST.txt")
        elif ap.read_text(encoding="utf-8") != attach:
            problems.append(f"stale {name}/ATTACH_LIST.txt")
        for old in d.glob("CONTEXT_BUNDLE*.md"):
            if old.name not in contents:
                problems.append(f"unexpected stale shard {name}/{old.name}")
    un = unassigned(manifest, repo)
    if un:
        problems.append(f"unassigned live files: {un}")
    return problems


def do_export(manifest, repo, name, outdir):
    if name not in manifest["folders"]:
        # bare mechanism name alias (e.g. motion_ego_rigidity -> 06_motion_ego_rigidity)
        alias = [k for k in manifest["folders"] if k.split("_", 1)[-1] == name]
        if len(alias) == 1:
            name = alias[0]
        else:
            print(f"unknown folder {name}", file=sys.stderr)
            return 2
    spec = manifest["folders"][name]
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    sha, date = git_head()
    contents, attach, pins = build_folder(repo, manifest, name, sha, date)
    for rel in spec.get("files", []):
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ROOT / rel).read_bytes())
    slice_notes = []
    for sl in spec.get("slices", []):
        dst = out / sl["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.write_bytes((ROOT / sl["path"]).read_bytes())
        slice_notes.append(f"{sl['path']}:{sl['start']}-{sl['end']}"
                           f" — {sl.get('label', '')}")
    if slice_notes:
        (out / "SLICES.txt").write_text("\n".join(slice_notes) + "\n",
                                        encoding="utf-8", newline="\n")
    d = folder_dir(name)
    for fname, text in sorted(contents.items()):
        (out / fname).write_text(
            text if text.endswith("\n") else text + "\n",
            encoding="utf-8", newline="\n")
    w = d / "WIRING.md"
    if w.exists():
        (out / "WIRING.md").write_bytes(w.read_bytes())
    (out / "ATTACH_LIST.txt").write_text(attach, encoding="utf-8",
                                         newline="\n")
    (out / "manifest.json").write_text(
        json.dumps({"folders": {name: spec}}, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    for trel, _f in pins:
        dst = out / trel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ROOT / trel).read_bytes())
    print(f"exported {name} -> {out}")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    manifest = load_manifest()
    repo = Repo()
    if "--check" in argv:
        problems = check_all(manifest, repo)
        if problems:
            print("STALE/MISSING bundles:")
            for p in problems:
                print(" -", p)
            return 1
        print("all bundles fresh")
        return 0
    if "--export" in argv:
        i = argv.index("--export")
        name = argv[i + 1]
        j = argv.index("--out")
        return do_export(manifest, repo, name, argv[j + 1])
    changed = write_all(manifest, repo)
    print(f"regenerated ({len(changed)} changed):")
    for c in changed:
        print(" -", c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

```

### `scripts/co3d_eval_adapter.py:1-537`

```python
"""Build M: ready-to-run CO3D/COLMAP camera-table adapter CLI.

Usage (once a local CO3D sequence / COLMAP sparse reconstruction is
mounted):

  CO3D:
    .venv/bin/python scripts/co3d_eval_adapter.py --source co3d \
        --annotations /path/to/<category>.json[.gz/.jgz] \
        --image-root /path/to/co3d_images \
        --out /tmp/co3d_out.json

  COLMAP:
    .venv/bin/python scripts/co3d_eval_adapter.py --source colmap \
        --annotations /path/to/sparse/0/images.txt \
        --cameras /path/to/sparse/0/cameras.txt \
        --image-root /path/to/images \
        --out /tmp/colmap_out.json

Pipeline: CameraTable -> per-sequence scale normalization ->
parallax-band frame graph -> place extraction per view (shared
frontend cache) -> pose-known matching along graph edges ->
orbit_depth + bundle3d reframing/chaining into the root frame ->
verify3d per non-root view.  View IDs are opaque strings throughout;
no "elev-azim" parsing happens on this path.

Smoke checks without a dataset:
  .venv/bin/python scripts/co3d_eval_adapter.py --help
  .venv/bin/python scripts/co3d_eval_adapter.py --source co3d \
      --annotations <file> --out /tmp/out.json --no-chain
(the latter writes table/graph/scale metadata only).
"""
from __future__ import annotations

import argparse
import importlib.util
from dataclasses import replace as _dc_replace
import json
import math
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "pc_eval_build_h", str(ROOT / "scripts" / "pc_eval_build_h.py"))
H = importlib.util.module_from_spec(spec)
sys.modules["pc_eval_build_h"] = H
spec.loader.exec_module(H)

import numpy as np  # noqa: E402

import geometry_3d.bundle3d as B3D
import similarity_scoring.correspondence as COR
import motion_ego_rigidity.dorsal as DOR
import geometry_3d.verify3d as V3
import similarity_scoring.calibration as CAL
import similarity_scoring.variable_similarity as VS
from geometry_3d.camera_adapter import CameraTable, build_frame_graph, normalize_scale
from similarity_scoring.recognition import ViewGraph


def _log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def _sanitize(view_id: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(view_id))
    return s[:100] or "view"


def _resolve_image(image_root: Path, view_id: str):
    cand = image_root / str(view_id)
    if cand.exists():
        return cand
    cand2 = image_root / Path(str(view_id)).name
    if cand2.exists():
        return cand2
    matches = sorted(image_root.rglob(Path(str(view_id)).name))
    return matches[0] if matches else None


def _load_places(cache_dir: Path, image_root: Path, view_id: str, size: int):
    pth = _resolve_image(image_root, view_id)
    if pth is None:
        return None
    #: [Build O] load_or_build_view (not _places): the returned
    #: ViewGraph carries channel geometries, which match_pair needs
    #: -- the Build N adapter passed geoms=None on every real match.
    #: [Build P] load_size=size: working images are pre-resized on
    #: disk for Herz-Jesu (identity there), but native-res inputs
    #: now resize at load instead of OOMing the dense field/graph.
    return H.load_or_build_view(cache_dir, pth, _sanitize(view_id),
                                "frame", size=size, load_size=size,
                                descriptor_version="v1")  # [Part 3] was "v2"


class _UnionFind:
    """Tiny union-find over (view_id, place_id) members [Build N helper]."""

    def __init__(self):
        self.uf = {}

    def find(self, x):
        uf = self.uf
        uf.setdefault(x, x)
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.uf[max(ra, rb)] = min(ra, rb)


def _build_member_anchor(matches, uf):
    """pin -> {(view_id, place_id): (view_id, place_id)} membership.

    [Build N regression] the inner dict MUST be keyed by the full
    (view_id, place_id) tuple: keying by bare local place_id lets
    identical local IDs from different views overwrite each other
    and silently drops correspondences at verify time."""
    member_anchor = {}
    for (p, v), pairs in matches.items():
        for a, b in pairs.items():
            member_anchor.setdefault(uf.find((p, a)), {})[(p, a)] = (p, a)
            member_anchor.setdefault(uf.find((v, b)), {})[(v, b)] = (v, b)
    return member_anchor

def _lift_edge_obs(ga, p, depths, pose_p, root_pose, root_centroid, find,
                 *, sigma_px=0.5):
    """Reframe one BFS edge's ``orbit_depth`` output into root-frame obs.

    [Build N-fix] ``dorsal.orbit_depth(map_a=ga, ...)`` measures depth
    in the PARENT frame (map_a == ga, pose table[p]): each
    ``d.place_id`` is a ga place, ``d.frame_view_id`` equals
    ``ga.places.view_id`` and ``d.z`` is relative to ga's centroid
    plane.  The anchor, centroid and source pose fed to
    ``reframe_depth`` must therefore come from ga/table[p] -- never
    from the child view (gb/table[v] pixels turn parent depth into a
    pin twisted by the full inter-view rotation).  The frame assert
    pins this contract; pin identity is ``find((p, d.place_id))``.
    """
    anchor_of = {pl.place_id: pl.anchor for pl in ga.places.places}
    out = {}
    for d in depths:
        if not getattr(d, "observable", False):
            continue
        assert getattr(d, "frame_view_id", None) == ga.places.view_id, (
            "depth for place %r measured in frame %r; expected parent "
            "frame %r" % (d.place_id,
                          getattr(d, "frame_view_id", None),
                          ga.places.view_id))
        anchor = anchor_of.get(d.place_id)
        if anchor is None:
            continue
        ref = B3D.reframe_depth(
            d, anchor, ga.places.centroid, pose_p, root_pose,
            sigma_px=sigma_px)
        pin = find((p, d.place_id))
        #: [Build O] keep the full ChainedObservation (point_ref +
        #: cov_ref) for information-form fusion in the caller; the
        #: root-centroid offset is a pure translation applied to
        #: point_ref now (covariance unchanged).
        ref = _dc_replace(ref, point_ref=(
            ref.point_ref[0] + float(root_centroid[0]),
            ref.point_ref[1] + float(root_centroid[1]),
            ref.point_ref[2]))
        out.setdefault(pin, []).append(ref)
    return out


def _knn_pairs(cloud, anchors_by_pin, k=4, max_dist=60.0):
    pins = [p for p in anchors_by_pin if p in cloud]
    if len(pins) < 2:
        return []
    arr = np.array([anchors_by_pin[p] for p in pins], dtype=float)
    pairs = []
    for i, pin in enumerate(pins):
        d = np.linalg.norm(arr - arr[i], axis=1)
        for j in np.argsort(d)[1:k + 1]:
            if d[int(j)] <= max_dist:
                pairs.append((pin, pins[int(j)]))
    return pairs


def _fit_view_pose(cloud, anch, fallback_pose, px_scale, *,
                 hint_pose=None):
    """Fit an orthographic pose for one target view from its anchors.

    [Build O] depth-order edges must be computed under the EVALUATED
    view's pose: edges ordered solely under pose_root (the root view)
    invert genuine camera-z order for targets rotated >30deg away
    (the synthetic 0007 case: 42.4deg from the root).  Mirrors the
    pose_root fit (canonical-z edges first disambiguate planar
    twins); falls back to `fallback_pose` when underdetermined.

    [Build P] `hint_pose` (optional): when the camera table is
    available, pass the relative-rotation pose R_v @ R_root^T so
    the twin-disambiguating edges are ordered under the TARGET
    view's true camera geometry instead of canonical root z.
    Canonical-z ordering inverts on most edges once the target is
    rotated >30deg from the root with strong relief, and the
    fitter then adopts the flipped twin (depth edges inverted
    downstream).  The hint is non-circular: it comes from the
    calibrated table, not from the fit.  Without a hint the
    canonical-z behavior (and its >30deg boundary) is unchanged.
    """
    pins = [pp for pp in anch if pp in cloud]
    if len(pins) < 4:
        return fallback_pose
    try:
        xs = [cloud[pp] for pp in pins]
        ys = [anch[pp] for pp in pins]
        knn = _knn_pairs(cloud, anch, max_dist=60.0 * px_scale)
        e0 = V3.cloud_depth_order_edges(
            cloud, knn, pose=hint_pose, min_dz=1.0 * px_scale)
        return V3.estimate_orthographic_pose(
            xs, ys, scale=1.0, depth_order_edges=e0 or None,
            points_by_id=cloud)
    except Exception:
        return fallback_pose


def run(args) -> dict:
    t0 = time.time()
    convention = (getattr(args, "co3d_convention", "pytorch3d")
                  if args.source == "co3d" else "colmap")
    if args.source == "co3d":
        table = CameraTable.from_co3d_annotations(
            args.annotations, convention=convention)
    else:
        table = CameraTable.from_colmap_txt(args.annotations,
                                            args.cameras)
    _log("camera table: %d views (%s)" % (len(table), args.source))
    table, scale = normalize_scale(table)
    _log("scale normalization: scale=%.6g" % scale)
    graph = build_frame_graph(table, max_neighbors=args.max_neighbors)
    n_edges = sum(len(v) for v in graph.values()) // 2
    _log("frame graph: %d undirected parallax edges" % n_edges)
    #: [Build N-fix] pixel thresholds were tuned at the 128px working
    #: width; scale them linearly with --size (which MUST equal the
    #: working image width -- load_view does not resize, so the
    #: contract is documented in --help and the applied values are
    #: reported in the summary).
    #: [Build O] optional fitted-profile wiring via CLI flags (never
    #: hardcoded paths): serialized VariableSimilarity /
    #: CalibratedLLRProfile dicts.
    _vsim = None
    if getattr(args, "vsim_json", None):
        _vsim = VS.VariableSimilarity.from_dict(
            json.loads(Path(args.vsim_json).read_text("utf-8")))
    _llr_profile = None
    if getattr(args, "llr_profile_json", None):
        _llr_profile = CAL.CalibratedLLRProfile.from_dict(
            json.loads(Path(args.llr_profile_json).read_text("utf-8")))
    _band = float(getattr(args, "pose_band_width", 0.2))
    _px_scale = max(float(getattr(args, "size", 128) or 128), 1.0) / 128.0
    summary = dict(
        source=args.source, n_views=len(table), scale=scale,
        convention=convention,
        scale_mode=getattr(args, "scale_mode", "unit"),
        px_scale=_px_scale,
        accept_median_px=3.0 * _px_scale,
        max_rigidity_px=3.0 * _px_scale,
        pose_band_width=_band,
        llr_profile=_llr_profile is not None,
        vsim=_vsim is not None,
        n_pose_known=0, n_fallback_unconstrained=0,
        n_frame_edges=n_edges,
        view_ids=table.view_ids,
        note="table/scale/graph built; chaining requires --image-root "
             "with images resolvable per view_id")
    if args.no_chain or not args.image_root:
        summary["chained"] = False
        if not args.image_root and not args.no_chain:
            summary["note"] = ("no --image-root given; table/scale/"
                               "graph only (pass --image-root to chain)")
        return summary

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    image_root = Path(args.image_root)
    view_ids = table.view_ids
    if args.max_views:
        view_ids = view_ids[:args.max_views]
    views = {}
    for vid in view_ids:
        vg = _load_places(cache_dir, image_root, vid, args.size)
        if vg is not None:
            views[vid] = vg
    _log("places extracted for %d/%d views" % (len(views), len(view_ids)))
    if len(views) < 2:
        summary["chained"] = False
        summary["note"] = ("fewer than 2 views resolved under "
                           "--image-root; place extraction skipped")
        return summary
    root = sorted(views.keys())[0]
    root_pm = views[root].places
    root_pose = table[root]
    # BFS over the parallax graph from the root (deterministic order)
    parent = {root: None}
    order = [root]
    for v in order:
        for nb in graph.get(v, []):
            if nb in views and nb not in parent:
                parent[nb] = v
                order.append(nb)
    _log("chaining BFS from %r reaches %d views" % (root, len(order)))

    # union-find over matched places + reframed observations in root frame
    _uf = _UnionFind()
    find = _uf.find
    union = _uf.union

    obs = {}   # pin -> list of root-frame (x, y, z) in root pixel coords
    matches = {}  # (va, vb) -> {place_a: place_b}
    for v in order[1:]:
        p = parent[v]
        ga, gb = views[p], views[v]
        res = None
        #: [Build O] mirror pc_eval_build_h._match_pair wiring:
        #: channel geometries unconditionally (load_or_build_view),
        #: per-channel voting, dustbin convention tied to the LLR
        #: profile, pose band 0.05 -> _band (default 0.2, matching
        #: Build H/I POSE_WIDTH_EXTENT_FRAC).
        _mkw = dict(geoms_a=ga.channels, geoms_b=gb.channels,
                    vote_mode="per_channel", llr_profile=_llr_profile,
                    c_out=(0.0 if _llr_profile is not None else None),
                    pose_band_width_extent_frac=_band)
        if _vsim is not None:
            _mkw["vsim"] = _vsim
        for _attempt, kwargs in enumerate(
                (dict(_mkw, pose_known_views=(table[p], table[v])),
                 dict(_mkw))):
            try:
                res = COR.match_pair(ga.places, gb.places, **kwargs)
                if _attempt == 0:
                    summary["n_pose_known"] += 1
                else:
                    #: pose-gate fallback must never be hidden [Build N]
                    summary["n_fallback_unconstrained"] += 1
                break
            except COR.NoCorrespondence:
                continue
        if res is None:
            _log("  no correspondence %r -> %r" % (p, v))
            continue
        pairs = dict(res["alignment"].pairs)
        matches[(p, v)] = pairs
        for a, b in pairs.items():
            union((p, a), (v, b))
        try:
            _lifted, depths, _meta = DOR.orbit_depth(
                ga.places, gb.places, res["alignment"],
                table[p], table[v], sigma_px=0.5 * _px_scale,
                max_rigidity_px=3.0 * _px_scale)
        except Exception as exc:  # pragma: no cover - defensive
            _log("  orbit_depth failed %r->%r: %s" % (p, v, exc))
            continue
        #: [Build N-fix] depths are parent-frame (ga/table[p]); see
        #: _lift_edge_obs.  (Build N reframed with the child gb
        #: anchor/centroid/table[v], twisting every pin by the
        #: inter-view rotation before verify3d ever saw it.)
        for pin, refs in _lift_edge_obs(
                ga, p, depths, table[p], root_pose,
                root_pm.centroid, find,
                sigma_px=0.5 * _px_scale).items():
            obs.setdefault(pin, []).extend(refs)
    #: [Build O] information-form fusion over cov_ref (clean scalar /
    #: unweighted fallbacks inside) -- replaces the unweighted mean.
    cloud = {str(pin): B3D.fuse_chained_points(ol)[0]
             for pin, ol in obs.items() if ol}
    _log("cloud pins: %d" % len(cloud))

    # per-view verification against the chained cloud
    member_anchor = _build_member_anchor(matches, _uf)
    # enrolled-view pose (root view): transports depth ordering into
    # the reference frame for every verify_cloud call below [Build N,
    # matching Build L/M].  Canonical-z edges first disambiguate the
    # root pose fit itself on near-planar clouds.
    pose_root = None
    try:
        _xs, _ys, _pins = [], [], []
        _root_anchor = {pl.place_id: pl.anchor
                        for pl in root_pm.places}
        for pin, members in member_anchor.items():
            if str(pin) not in cloud:
                continue
            for (mv, mpl) in members.values():
                if mv == root and mpl in _root_anchor:
                    _xs.append(cloud[str(pin)])
                    _ys.append(_root_anchor[mpl])
                    _pins.append(str(pin))
        if len(_xs) >= 4:
            _knn_root = _knn_pairs(
                cloud, dict(zip(_pins, _ys)),
                max_dist=60.0 * _px_scale)
            _edges0 = V3.cloud_depth_order_edges(
                cloud, _knn_root, pose=None, min_dz=1.0 * _px_scale)
            pose_root = V3.estimate_orthographic_pose(
                _xs, _ys, scale=1.0,
                depth_order_edges=_edges0 or None,
                points_by_id=cloud)
    except Exception as exc:  # pragma: no cover - defensive
        _log("  root pose fit failed (%s); canonical edges" % exc)
        pose_root = None
    verify_rows = []
    for vid in order[1:]:
        vg = views[vid]
        corr = {}
        anch = {}
        for pin, members in member_anchor.items():
            if str(pin) not in cloud:
                continue
            for _pid, (mv, mpl) in members.items():
                if mv == vid:
                    a = next(pl.anchor for pl in vg.places.places
                             if pl.place_id == mpl)
                    corr[str(pin)] = tuple(a)
                    anch[str(pin)] = a
        if len(corr) < 4:
            verify_rows.append(dict(view_id=vid, n_corr=len(corr),
                                    accepted=False, reason="too_few"))
            continue
        #: [Build O] edges under THIS view's fitted pose (pose_root
        #: only as fallback) -- never solely under the root pose.
        #: [Build P] twin disambiguation hinted by the calibrated
        #: relative rotation R_v @ R_root^T when the table has both.
        _hint = None
        try:
            _Rrel = (np.asarray(table[vid].R, dtype=float)
                     @ np.asarray(table[root].R, dtype=float).T)
            _hint = V3.OrthographicPose(
                R=tuple(tuple(float(x) for x in row) for row in _Rrel),
                t=(0.0, 0.0), scale=1.0)
        except Exception:
            _hint = None
        _pose_v = _fit_view_pose(cloud, anch, pose_root, _px_scale,
                                 hint_pose=_hint)
        edges = V3.cloud_depth_order_edges(
            cloud, _knn_pairs(cloud, anch, max_dist=60.0 * _px_scale),
            pose=_pose_v, min_dz=1.0 * _px_scale)
        _extent_ratio = float(vg.places.extent) / float(root_pm.extent)
        #: [Build N] default unit scale (Build M finding: extent_ratio
        #: has +-30-70% bbox outliers); --scale-mode extent ablates.
        _scale = 1.0 if getattr(args, "scale_mode", "unit") == "unit" \
            else _extent_ratio
        vr = V3.verify_cloud(
            cloud, corr, scale=_scale,
            depth_order_edges=edges,
            pose_huber_px=4.0 * _px_scale,
            accept_median_px=3.0 * _px_scale)
        verify_rows.append(dict(
            view_id=vid, n_corr=len(corr), accepted=bool(vr.accepted),
            score=float(vr.score), scale_used=float(_scale),
            extent_ratio=_extent_ratio,
            median_residual_px=vr.median_residual_px,
            depth_order=[int(x) for x in vr.depth_order],
            n_edges=int(len(edges))))
    summary.update(
        chained=True, root_view=root, n_cloud_pins=len(cloud),
        geoms_wired=True,
        verify=verify_rows, runtime_s=float(time.time() - t0))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="CO3D/COLMAP camera-table adapter: build a "
                    "CameraTable, normalize scale, select the "
                    "parallax frame graph, chain views and verify "
                    "with verify3d (opaque view IDs, no elev-azim "
                    "parsing).")
    ap.add_argument("--source", choices=["co3d", "colmap"], required=True,
                    help="annotation format")
    ap.add_argument("--annotations", required=True,
                    help="CO3D .json/.jsonl/.jgz file, or COLMAP "
                         "sparse images.txt")
    ap.add_argument("--cameras", default=None,
                    help="COLMAP cameras.txt (colmap source only)")
    ap.add_argument("--co3d-convention",
                    choices=["colmap", "pytorch3d"],
                    default="pytorch3d",
                    help="CO3D viewpoint convention (default "
                         "pytorch3d: raw CO3D v1/v2 files; use "
                         "colmap only for already-converted files)")
    ap.add_argument("--scale-mode", choices=["unit", "extent"],
                    default="unit",
                    help="verify3d scale: unit = 1.0 (default, "
                         "Build M finding), extent = bbox extent "
                         "ratio ablation")
    ap.add_argument("--pose-band-width", type=float, default=0.2,
                    help="match_pair pose_band_width_extent_frac "
                         "(default 0.2, matching Build H/I; the "
                         "Build M/N adapter silently used 0.05) "
                         "[Build O]")
    ap.add_argument("--vsim-json", default=None,
                    help="optional VariableSimilarity JSON dict path "
                         "(omit = version-correct neutral default) "
                         "[Build O]")
    ap.add_argument("--llr-profile-json", default=None,
                    help="optional CalibratedLLRProfile JSON dict "
                         "path (omit = raw agreement scoring) "
                         "[Build O]")
    ap.add_argument("--image-root", default=None,
                    help="root directory containing view images")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--cache-dir", default="/tmp/co3d_adapter_cache",
                    help="places frontend cache directory")
    ap.add_argument("--size", type=int, default=128,
                    help="frontend working size in px (default 128); "
                         "MUST equal the working image width: pixel "
                         "thresholds (rigidity/accept/KNN/min_dz) "
                         "scale as size/128 [Build N-fix]")
    ap.add_argument("--max-views", type=int, default=0,
                    help="limit to first N sorted views (0 = all)")
    ap.add_argument("--max-neighbors", type=int, default=None,
                    help="cap frame-graph neighbors per view")
    ap.add_argument("--no-chain", action="store_true",
                    help="only build table/scale/graph (no image "
                         "extraction or matching)")
    args = ap.parse_args(argv)
    summary = run(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, default=str), "utf-8")
    _log("wrote %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

```

### `scripts/diag_atoms_curves.py:1-202`

```python
#!/usr/bin/env python3
"""[Part 2.5b diagnostic (a)] Curve-variant comparison on ONE mined
corpus.  Variants: sim_cal (current) vs d-space (-d/T) vs sim_inv
(exp(-d/T)).  Per form x split (dev/test) prints raw TPR@1%FPR
(score-only on -d/T), post-curve score-only, post-curve tie-broken
(production score2 semantics), coverage.  FIT split only for curves;
globals/temps mirror build_atoms_fit.build() exactly.
"""
import sys, os, math
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, _HERE)

import numpy as np
import build_atoms_fit as BAF
import learned_atoms.fit_artifacts as FA
import learned_atoms.tracks as TR
import learned_atoms.v3_basis as V3
from similarity_scoring.calibration import fit_evidence


def _collect(stems, sessions, negs, split_map, split, spread):
    """dz2 vectors per form for one split (mirror build() FIT loop)."""
    dz_pos = {f: [] for f in FA.FORMS}
    dz_neg = {f: [] for f in FA.FORMS}
    o_pos = {f: [] for f in FA.FORMS}
    o_neg = {f: [] for f in FA.FORMS}
    tot = {f: [0, 0] for f in FA.FORMS}
    for stem in stems:
        if split_map[stem] != split:
            continue
        recs, data = sessions[stem]
        for i, r in enumerate(recs):
            if not r.get('use_for_identity'):
                continue
            for ch in (r.get('channels') or ()):
                fa, fb = BAF._endpoints_of(data, r, None, recs)
                form = FA.select_form(ch, fa, fb)
                z = FA.dz2_vector(fa[form], fb[form], spread[form],
                                  V3.MIN_DIMS[form])
                tot[form][0] += 1
                dz_pos[form].append(z)
                o_pos[form].append((BAF._obj(stem, r['point_id']),
                                    BAF._obj(stem, r['point_id'])))
                j = negs[stem].get(i)
                if j is not None:
                    fa2, fb2 = BAF._endpoints_of(data, r, j, recs)
                    form2 = FA.select_form(ch, fa2, fb2)
                    z2 = FA.dz2_vector(fa2[form2], fb2[form2],
                                       spread[form2], V3.MIN_DIMS[form2])
                    tot[form2][1] += 1
                    dz_neg[form2].append(z2)
                    o_neg[form2].append(
                        (BAF._obj(stem, r['point_id']),
                         BAF._obj(stem, recs[j]['point_id'])))
                else:
                    dz_neg[form].append(None)
                    o_neg[form].append((BAF._obj(stem, r['point_id']),
                                        BAF._obj(stem, r['point_id'])))
    return dz_pos, dz_neg, o_pos, o_neg, tot


def _xforms(T):
    return {
        'sim_cal': lambda d: FA.sim_cal(d, T),
        'dspace': lambda d: -float(d) / T,
        'sim_inv': lambda d: FA.sim_inv(d, T),
    }


def _fit_variant(form, d_pos, o_pos, d_neg, o_neg, xf):
    vp = [(xf(d), o) for d, o in zip(d_pos, o_pos)
          if d is not None and math.isfinite(float(d))]
    vn = [(xf(d), o) for d, o in zip(d_neg, o_neg)
          if d is not None and math.isfinite(float(d))]
    if len(vp) < FA.MIN_PAIRS_PER_CURVE or len(vn) < FA.MIN_PAIRS_PER_CURVE:
        return None
    curve = fit_evidence([v for v, _ in vp + vn],
                         [True] * len(vp) + [False] * len(vn),
                         [o for _, o in vp + vn], [o for _, o in vp + vn],
                         form, FA.RELATION_RAW)
    if int(sum(curve.n_same)) == 0 and int(sum(curve.n_cross)) == 0:
        return None
    return curve


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--mining', required=True)
    ap.add_argument('--video', action='append', default=[])
    ap.add_argument('--split-override', action='append', default=[])
    ap.add_argument('--seed', type=int, default=20261223)
    args = ap.parse_args()
    videos = {}
    for item in args.video:
        k, v = item.split('=', 1)
        videos[k.strip()] = v.strip()
    stems = sorted(videos)
    rng = np.random.default_rng(int(args.seed))
    sessions, negs, metas, all_records, pair_sizes = {}, {}, [], [], {}
    for stem in stems:
        recs = BAF._load_pairs(args.mining, stem)
        if not recs:
            raise SystemExit('no pairs in %s' % stem)
        metas.append((stem, recs[0].get('instance_group')))
        all_records.extend(BAF._pair_records(recs))
        negs[stem] = BAF._make_negatives(recs, rng)
        pair_sizes[stem] = len(recs)
        sessions[stem] = (recs, BAF._extract_session(
            videos[stem], recs, cache_dir='/tmp/atoms_endpoints_cache'))
        print('[%s] %d pairs' % (stem, len(recs)), file=sys.stderr)
    split_map = TR.assign_splits(metas, sizes=pair_sizes)
    for ov in args.split_override:
        _stem, _eq, _sp = ov.partition('=')
        if not _eq or _sp not in ('fit', 'dev', 'test') or _stem not in split_map:
            raise SystemExit('bad --split-override %r' % ov)
        split_map[_stem] = _sp
    TR.assert_session_hygiene(metas, split_map)
    TR.assert_split_hygiene(all_records, split_map)
    _sess_ct, _pair_ct = {}, {}
    for _stem, _sp in split_map.items():
        _sess_ct[_sp] = _sess_ct.get(_sp, 0) + 1
    for _r in all_records:
        _sp = split_map.get(getattr(_r, 'session_id', None))
        if _sp:
            _pair_ct[_sp] = _pair_ct.get(_sp, 0) + 1
    print('SPLIT BALANCE sessions=%s pairs=%s map=%s'
          % (_sess_ct, _pair_ct, split_map))

    blocks_by_form = {f: [] for f in FA.FORMS}
    for stem in stems:
        if split_map[stem] != 'fit':
            continue
        recs, data = sessions[stem]
        for r in recs:
            for (fr, x, y) in ((r['frame_a'], r['x_a'], r['y_a']),
                               (r['frame_b'], r['x_b'], r['y_b'])):
                forms = data.forms(fr, x, y, float(r['radius']))
                for f in FA.FORMS:
                    blocks_by_form[f].append(forms[f])
    _mean, spread = FA.compute_globals(blocks_by_form)

    dzp, dzn, op, on, _tot = _collect(stems, sessions, negs, split_map,
                                      'fit', spread)
    kernel_temp = {f: FA.fit_kernel_temperature(
        [z for z in dzn[f] if z is not None]) for f in FA.FORMS}
    d_pos = {f: [FA.kernel_distance(z, kernel_temp[f]) if z is not None
                 else None for z in dzp[f]] for f in FA.FORMS}
    d_neg = {f: [FA.kernel_distance(z, kernel_temp[f]) if z is not None
                 else None for z in dzn[f]] for f in FA.FORMS}
    temperature = {f: FA.fit_temperature(
        [d for d in d_neg[f] if d is not None]) for f in FA.FORMS}

    variants = {}
    for f in FA.FORMS:
        variants[f] = {}
        for name, xf in _xforms(temperature[f]).items():
            variants[f][name] = _fit_variant(f, d_pos[f], op[f],
                                             d_neg[f], on[f], xf)
        print('%-18s Tk=%.4f T=%.4f npos=%d nneg=%d curves=%s' % (
            f, kernel_temp[f], temperature[f],
            sum(1 for d in d_pos[f] if d is not None),
            sum(1 for d in d_neg[f] if d is not None),
            {k: (len(v.edges) - 1 if v is not None else None)
             for k, v in variants[f].items()}))

    for split in ('dev', 'test'):
        dzp_s, dzn_s, _op, _on, tot_s = _collect(
            stems, sessions, negs, split_map, split, spread)
        print('\n=== %s ===' % split.upper())
        for f in FA.FORMS:
            T = temperature[f]
            dp = [FA.kernel_distance(z, kernel_temp[f])
                  for z in dzp_s[f] if z is not None]
            dn = [FA.kernel_distance(z, kernel_temp[f])
                  for z in dzn_s[f] if z is not None]
            tp, tn = tot_s[f]
            cov = len(dp) / tp if tp else float('nan')
            if not dp or not dn:
                print('%-18s no scored pairs (tot %d/%d)' % (f, tp, tn))
                continue
            raw_p = [-d / T for d in dp]
            raw_n = [-d / T for d in dn]
            tpr_raw = FA.tpr_at_fpr(raw_p, raw_n)
            line = ('%-18s cov=%.3f raw=%.4f' % (f, cov, tpr_raw))
            for name, xf in _xforms(T).items():
                curve = variants[f][name]
                if curve is None:
                    line += ' | %s ABSTAIN' % name
                    continue
                sp = [float(curve.score(xf(d))) for d in dp]
                sn = [float(curve.score(xf(d))) for d in dn]
                so = FA.tpr_at_fpr(sp, sn)
                tb = FA.tpr_at_fpr(sp, sn, pos_tie=raw_p, neg_tie=raw_n)
                line += ' | %s %.4f/%.4f' % (name, so, tb)
            print(line)


if __name__ == '__main__':
    main()

```

### `scripts/eval_figure_iou.py:1-584`

```python
#!/usr/bin/env python3
"""[Build Z7e] Cross-dataset mask-IoU evaluation for the read-only
figure layer F (``p6ext/figure.py``).

Scoreboards are STRICTLY SEPARATE: this script reports SegTrackv2 /
Bonn-balloon / synthetic mask IoU only -- never mix these numbers
with the cat1/cat3/cat5 X-ray diagnostics, ETH-80 rotation, or
Stage-0b perspective results.

Modes
-----
--synthetic
    Deterministic built-in sequence (textured background, moving
    textured disk, exact GT masks).  Cold start seeded ONCE from the
    first GT mask's eroded core (labelled GT-seeded), then the
    production temporal-persistence protocol (warped previous
    verified F, enclosure + Lab gates).  Readiness smoke test.

--dir IMAGES MASKS
    Per-frame ORACLE seeding: seeds are the eroded core of that
    frame's GT mask (upper-bound diagnostic for the growth rule,
    NOT deployable performance -- always reported as "oracle").
    Drop-in for any directory of ``<stem>.png`` images with
    same-stem binary GT masks (SegTrackv2 layout on disk).

--trace PKL --video MOV --masks DIR
    Realistic protocol replaying a recorded runner trace (snapshots
    + gated bank, honest regime flags since Z7e): cold seeds from
    memory-matched anchor pairs through ``filter_seed_points`` plus
    verified-F temporal persistence.  Frame indices in the trace
    must line up with ``<index>.png`` masks in MASKS.

All modes sweep ``SeedFilterConfig.enc_min`` (default
0.15/0.25/0.30/0.40) and report per-frame IoU, median/IQR, pop rate,
and median enclosure contrast (mean_in_mask - mean_out_of_mask).

[Build Z9.5 F16] parity notes: seed filter + growth run the
runner's FigureConfig/SeedFilterConfig bindings (support-bound
link_radius, texture-ridge enclosure, eroded belief core).
Residual divergences needing live runner state, deliberately NOT
replayed: the ego-compensated parallax veto maps, the fused
depth-order gain raster, and the static_matched seed pool.
Trace-mode link_radius uses the recorded snapshot's
support_radius (runner uses the current map's).

Examples (PC agent, SegTrackv2 on disk)::

    python scripts/eval_figure_iou.py --dir <SegTrackv2_frames_dir> <SegTrackv2_masks_dir> --json segtrackv2_iou.json
    python scripts/eval_figure_iou.py --synthetic

Bonn RGB-D balloon has pose/depth GT but no instance masks in this
repo's copy, so it cannot be scored here until masks exist::

    python scripts/eval_figure_iou.py --dir <balloon_rgb_dir> <balloon_mask_dir> --json bonn_balloon_iou.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from consensus.consensus import compute_boundary_layers
from figure.figure import SeedFilterConfig, TemporalFigurePersistence, build_figure, filter_seed_points, seeds_from_points
from channels_placemap.placemap_v2_precompute import _rgb_to_lab
from enclosure.enclosure import _enclosure_map


# ----------------------------------------------------------------------
# IoU core (pure functions -- unit tested exactly)
# ----------------------------------------------------------------------
def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection-over-union of two binary masks.  Two empty
    masks score 1.0 (perfect agreement on absence); empty vs
    non-empty scores 0.0."""
    p = np.asarray(pred, bool)
    g = np.asarray(gt, bool)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {g.shape}")
    union = int((p | g).sum())
    if union == 0:
        return 1.0
    return float((p & g).sum()) / float(union)


def _iqr(xs) -> float:
    if len(xs) < 2:
        return 0.0
    q1, q3 = np.percentile(np.asarray(xs, float), (25.0, 75.0))
    return float(q3 - q1)


def _load_image(path):
    import cv2
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read image {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _load_mask(path):
    import cv2
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise IOError(f"cannot read mask {path}")
    return m > 127


def _sample(field, pts, shape):
    h, w = shape
    xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return field[ys, xs]


def _run_frame(image, flow, cand_pts, cand_pc, belief_mask, belief_lab,
               enc_min, origins=None, link_radius=None):
    """One F frame through the production seed filter + growth.
    Returns the FigureRegion (abstains honestly on empty seeds)."""
    layers = compute_boundary_layers(image, flow=flow)
    shape = image.shape[:2]
    kept = np.zeros((0, 2), float)
    finfo = {"reason": "empty_candidates"}
    if cand_pts is not None and len(cand_pts):
        # [Build Z9.5 F16] production parity: the runner's frame
        # enclosure is computed WITH the texture ridge
        # (runner._frame_enc_map); the eval previously used the
        # unridged map, so seed-filter enclosure gating replayed
        # a different F than production.
        enc_map, _ = _enclosure_map(image, image.ndim == 3, layers,
                                    texture_ridge=True)
        penc = _sample(enc_map, cand_pts, shape)
        plab = None
        if image.ndim == 3:
            # [Build Z7f audit fix] raw input to _rgb_to_lab
            # (uint8 preserved; _rgb01 owns scale normalisation).
            lab_img = np.stack(_rgb_to_lab(image), axis=-1)
            plab = _sample(lab_img, cand_pts, shape)
        # [Build Z7g] production parity: cold-origin candidates
        # carry is_cold into the filter (cold re-acquisition).
        _is_cold = None
        if origins is not None:
            _org_arr = np.asarray(origins, dtype=object)
            if len(_org_arr) == len(np.asarray(cand_pts)):
                _is_cold = np.asarray(_org_arr == "cold", bool)
        # [Build Z8a.1 #6] production parity: same dominant-border
        # appearance modes the runner feeds the seed filter.
        _bmodes = None
        if image.ndim == 3:
            try:
                from figure.figure import border_appearance_modes
                _bmodes = border_appearance_modes(
                    lab_img, shape,
                    SeedFilterConfig(enc_min=float(enc_min)))
            except Exception:
                _bmodes = None
        # [Build Z9.5 F16] production parity: the runner binds
        # link_radius to the current map's support radius
        # (floor 12px, Z7f audit fix); the eval silently used the
        # 28px library default.  Trace mode threads the recorded
        # snapshot's support_radius; oracle/synthetic modes have
        # no place map and take the runner floor.
        _lr = 12.0 if link_radius is None else max(12.0, float(link_radius))
        kept, finfo = filter_seed_points(
            np.asarray(cand_pts, float), cand_pc, plab,
            belief_mask=belief_mask, belief_lab=belief_lab,
            shape=shape, point_enc=penc, is_cold=_is_cold,
            border_modes=_bmodes,
            cfg=SeedFilterConfig(enc_min=float(enc_min),
                                 link_radius=_lr))
    seeds = seeds_from_points([(float(x), float(y)) for x, y in kept],
                              shape, radius=2) if len(kept) \
        else np.zeros(shape, bool)
    # [Build Z9.5 F16] production parity: runner FigureConfig
    # (runner._update_figure_gain) -- enc_texture_ridge=True is
    # the active difference (library default False); the other
    # constants duplicate the runner's explicit values so future
    # runner tuning drifts visibly here.  Residual divergences
    # (no parallax/depth-order maps, no static_matched pool --
    # both need live runner state) are documented in the module
    # docstring.
    from figure.figure import FigureConfig as _FigureConfig
    region = build_figure(
        image, layers, seeds, seed_info=finfo,
        cfg=_FigureConfig(step_l_gate=15.0, shade_l_gate=35.0,
                          texture_coh_hi=0.75, texture_coh_min=0.35,
                          parallax_hard=0.25))
    # [Build Z7f audit fix] recover each kept point's pool of origin
    # by exact-coordinate match (kept rows are verbatim input rows;
    # cold wins collisions, mirroring the runner) so the caller can
    # apply production persistence semantics.
    kept_origins = None
    if origins is not None and len(kept):
        _lut = {}
        for (_x, _y), _o in zip(np.asarray(cand_pts, float), origins):
            _k = (round(float(_x), 6), round(float(_y), 6))
            if _o == "cold" or _k not in _lut:
                _lut[_k] = _o
        kept_origins = np.array([
            _lut.get((round(float(x), 6), round(float(y), 6)), "cold")
            for x, y in kept])
    return region, layers, kept, kept_origins


def _contrast(region) -> float:
    if region.enclosure is None or region.abstain_reason is not None \
            or not region.mask.any() or region.mask.all():
        return float("nan")
    enc = np.asarray(region.enclosure, float)
    return float(enc[region.mask].mean() - enc[~region.mask].mean())


def evaluate(frames, gt_masks, seed_source, enc_sweep):
    """Run a sequence under each enclosure_min in the sweep.

    ``seed_source(t, ctx, persist)`` returns
    ``(points, pair_cos, belief_mask, belief_lab)`` for frame t,
    where ctx carries the previous frame image / predicted mask.
    Returns the summary dict (also printed by main)."""
    out = {"seed_mode": seed_source.__name__ if hasattr(
        seed_source, "__name__") else str(seed_source),
        "n_frames": len(frames), "sweep": {}}
    flows = [None]
    for t in range(1, len(frames)):
        import cv2
        g0 = cv2.cvtColor(frames[t - 1], cv2.COLOR_RGB2GRAY) \
            if np.ndim(frames[t - 1]) == 3 else frames[t - 1]
        g1 = cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY) \
            if np.ndim(frames[t]) == 3 else frames[t]
        flows.append(np.asarray(cv2.calcOpticalFlowFarneback(
            g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0), float))
    for enc_min in enc_sweep:
        persist = TemporalFigurePersistence()
        prev_pred = None
        prev_img = None
        ious, pops, contrasts, reasons = [], 0, [], {}
        for t, (img, gt) in enumerate(zip(frames, gt_masks)):
            _ss = seed_source(
                t, {"prev_pred": prev_pred, "prev_img": prev_img,
                    "gt": gt, "persist": persist,
                    "flow_bwd": _bwd_flow(frames, t)})
            pts, pc, bmask, blab = _ss[0], _ss[1], _ss[2], _ss[3]
            origins = _ss[4] if len(_ss) > 4 else None
            _link_radius = _ss[5] if len(_ss) > 5 else None
            region, _layers, kept, kept_origins = _run_frame(
                img, flows[t], pts, pc, bmask, blab, enc_min,
                origins=origins, link_radius=_link_radius)
            ious.append(mask_iou(region.mask, gt))
            if region.abstain_reason is None:
                pops += 1
                # [Build Z7f audit fix] production persistence
                # semantics (was a bare store(mask, img), which
                # let temporal-only pops re-anchor the prototype
                # onto the grown mask and never reported outcomes):
                # cold-kept points refresh the pure prototype;
                # temporal-only pops preserve it; outcomes reported
                # so TTL/corraboration match the runner exactly.
                if kept_origins is not None and len(kept):
                    _cold = np.asarray(kept)[kept_origins == "cold"]
                elif kept_origins is None and len(kept):
                    _cold = np.asarray(kept)   # unlabelled: all cold
                else:
                    _cold = np.zeros((0, 2), float)
                # [Build Z7g] runner parity: corroboration needs
                # >= 3 cold-kept points to reset the TTL clock.
                if len(_cold) >= 3:
                    persist.store(region.mask, img, lab_points=_cold)
                    persist.note_outcome(True, corroborated=True)
                else:
                    persist.store(region.mask, img, preserve_lab=True)
                    persist.note_outcome(True, corroborated=False)
                c = _contrast(region)
                if np.isfinite(c):
                    contrasts.append(c)
            else:
                persist.note_outcome(False)
                reasons[region.abstain_reason] = \
                    reasons.get(region.abstain_reason, 0) + 1
            prev_pred = region.mask
            prev_img = img
        out["sweep"][str(enc_min)] = {
            "iou_median": float(np.median(ious)) if ious else 0.0,
            "iou_iqr": _iqr(ious),
            "iou_min": float(np.min(ious)) if ious else 0.0,
            "pop_rate": pops / max(1, len(frames)),
            "enclosure_contrast_median": float(np.median(contrasts))
            if contrasts else None,
            "abstain_reasons": reasons,
            "iou_per_frame": [round(float(x), 4) for x in ious],
        }
    return out


def _bwd_flow(frames, t):
    if t == 0 or np.shape(frames[t - 1]) != np.shape(frames[t]):
        return None
    import cv2
    g1 = cv2.cvtColor(frames[t], cv2.COLOR_RGB2GRAY) \
        if np.ndim(frames[t]) == 3 else frames[t]
    g0 = cv2.cvtColor(frames[t - 1], cv2.COLOR_RGB2GRAY) \
        if np.ndim(frames[t - 1]) == 3 else frames[t - 1]
    return np.asarray(cv2.calcOpticalFlowFarneback(
        g1, g0, None, 0.5, 3, 15, 3, 5, 1.2, 0), float)


# ----------------------------------------------------------------------
# seed-source protocols
# ----------------------------------------------------------------------
def synthetic_sequence(n_frames=24, size=(96, 128), seed=7):
    """Deterministic textured-bg moving-disk sequence + exact GT."""
    rng = np.random.default_rng(seed)
    h, w = size
    bg = (105 + 28 * rng.standard_normal((h, w, 3))).clip(0, 255)
    from scipy.ndimage import uniform_filter as _uf
    for c in range(3):
        bg[:, :, c] = _uf(bg[:, :, c], size=3, mode="reflect")
    frames, masks = [], []
    yy, xx = np.mgrid[0:h, 0:w]
    for t in range(n_frames):
        cx = 26 + 2.2 * t
        cy = 48 + 6 * np.sin(t / 4.0)
        r = 16
        m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        img = bg.copy()
        tex = 55 + 30 * rng.standard_normal((h, w))
        obj = np.stack([np.full((h, w), 150.0) + tex,
                        np.full((h, w), 70.0) + 0.6 * tex,
                        np.full((h, w), 60.0) + 0.4 * tex], axis=-1)
        img[m] = obj[m]
        frames.append(img.clip(0, 255).astype(np.uint8))
        masks.append(m)
    return frames, masks


def seed_gt_cold_then_temporal(t, ctx):
    """--synthetic protocol: GT-eroded core seeds the FIRST frame
    only; afterwards production temporal persistence (warped
    previous verified F core points, enclosure + Lab gated)."""
    persist = ctx["persist"]
    if t == 0:
        pts = persist.core_points(np.asarray(ctx["gt"], bool))
        return pts, None, None, None, np.full(len(pts), "cold")
    if persist.active and ctx["flow_bwd"] is not None:
        warped = persist.warp_forward(ctx["flow_bwd"])
        if warped is not None and warped.any():
            pts = persist.core_points(warped)
            # [Build Z9.5 F16] belief mask = 2px-eroded warped
            # core (runner + trace-mode parity; raw warped was
            # passed here).
            from scipy.ndimage import binary_erosion as _erode_syn
            _core_syn = _erode_syn(warped, structure=np.ones((3, 3), bool),
                                   iterations=2)
            _bmask_syn = _core_syn if _core_syn.any() else warped
            return pts, None, _bmask_syn, persist.lab, \
                np.full(len(pts), "temporal")
    return np.zeros((0, 2), float), None, None, None, \
        np.zeros((0,), dtype=object)


def seed_oracle_gt(t, ctx):
    """--dir protocol: per-frame GT-eroded core (ORACLE upper bound)."""
    pts = ctx["persist"].core_points(np.asarray(ctx["gt"], bool))
    return pts, None, None, None, np.full(len(pts), "cold")


def make_seed_trace_mode(snaps_by_t, bank, frames_by_t):
    """--trace protocol factory: cold matched-anchor pairs from the
    recorded snapshots (honest regime flags) + temporal persistence."""
    from attention_memory.memory_attention import AttentionConfig, MemoryAttention

    def seed_trace(t, ctx):
        persist = ctx["persist"]
        snap = snaps_by_t.get(t)
        pts_list, pc_list = [], []
        origins = []
        if snap is not None and bank:
            attn = MemoryAttention(AttentionConfig())
            attn._bank = list(bank)
            pr = attn.matched_anchor_pairs(snap)
            if pr is not None and len(pr[0]):
                pts_list.append(pr[0])
                pc_list.append(pr[1])
                origins.append("cold")
        warped = None
        if persist.active and ctx["flow_bwd"] is not None:
            warped = persist.warp_forward(ctx["flow_bwd"])
            if warped is not None and warped.any():
                tp = persist.core_points(warped)
                if len(tp):
                    pts_list.append(tp)
                    pc_list.append(np.full(len(tp), 1.0))
                    origins.append("temporal")
        if not pts_list:
            return np.zeros((0, 2), float), None, None, None, \
                np.zeros((0,), dtype=object)
        pts = np.vstack(pts_list)
        pc = np.concatenate(pc_list)
        _org = np.concatenate([
            np.full(len(p), o) for p, o in zip(pts_list, origins)])
        # [Build Z7g] belief mask = ERODED core of the warped
        # mask (production runner parity), not the raw warped
        # mask: the 2px erosion keeps frontier-band drift out of
        # the core-interior test; fall back to raw warped when
        # erosion empties a thin mask.
        bmask = None
        if persist.active and warped is not None:
            from scipy.ndimage import binary_erosion as _erode_ev
            _core_ev = _erode_ev(warped, structure=np.ones((3, 3), bool),
                                 iterations=2)
            bmask = _core_ev if _core_ev.any() else warped
        blab = persist.lab if persist.active else None
        # [Build Z9.5 F16] runner binds link_radius to the CURRENT
        # map's support radius; the recorded snapshot's support
        # is the closest trace-available equivalent.
        _sup = float(getattr(snap, "support_radius", 0.0) or 0.0) \
            if snap is not None else 0.0
        return pts, pc, bmask, blab, _org, _sup

    seed_trace.__name__ = "trace_cold_plus_temporal"
    return seed_trace


# ----------------------------------------------------------------------
def _print_summary(res, label):
    print(f"== {label} (seed_mode={res['seed_mode']}, "
          f"n={res['n_frames']})")
    for enc_min in sorted(res["sweep"], key=float):
        s = res["sweep"][enc_min]
        print(f"  enc_min={enc_min}: IoU med={s['iou_median']:.3f} "
              f"IQR={s['iou_iqr']:.3f} min={s['iou_min']:.3f} "
              f"pop={s['pop_rate']:.2f} "
              f"enc_contrast={s['enclosure_contrast_median']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synthetic", action="store_true",
                    help="built-in synthetic smoke sequence")
    ap.add_argument("--dir", nargs=2, metavar=("IMAGES", "MASKS"),
                    help="image dir + GT mask dir (same stems)")
    ap.add_argument("--trace", metavar="PKL",
                    help="recorded runner trace pkl (snapshots+bank)")
    ap.add_argument("--fig-iou", metavar="PKL",
                    help="[Build Z8a.1 #6] direct IoU of the trace's "
                         "PRODUCTION figure masks vs hand masks in "
                         "--masks dir (tNNNN.png); no replay")
    ap.add_argument("--video", metavar="MOV",
                    help="video frames for --trace mode")
    ap.add_argument("--masks", metavar="DIR",
                    help="GT mask dir for --trace mode (<index>.png)")
    ap.add_argument("--enc-sweep", nargs="+", type=float,
                    default=[0.15, 0.25, 0.30, 0.40])
    ap.add_argument("--json", metavar="PATH", dest="json_out")
    args = ap.parse_args(argv)

    if args.fig_iou:
        # [Build Z8a.1 #6] direct production-figure IoU: the masks
        # the runner actually emitted in the trace vs hand masks.
        # Abstentions score IoU 0 with their reason (honest: a
        # blanket lock and a clean abstain are different failures
        # and the per-row status keeps them apart).
        if not args.masks:
            print("--fig-iou needs --masks DIR", file=sys.stderr)
            return 2
        import pickle
        data = pickle.load(open(args.fig_iou, "rb"))
        figs = data.get("figures") or {}
        rows = []
        for mp in sorted(os.listdir(args.masks)):
            if not mp.lower().endswith(".png"):
                continue
            stem = mp.rsplit(".", 1)[0]
            try:
                t = int(stem.lstrip("t"))
            except ValueError:
                continue
            gt = _load_mask(os.path.join(args.masks, mp))
            f = figs.get(t)
            if f is None:
                rows.append({"t": t, "status": "no_figure", "iou": 0.0,
                             "gt_frac": float(gt.mean())})
                continue
            si = f.get("seed_info") or {}
            if f.get("abstain_reason") is not None:
                rows.append({"t": t,
                             "status": f"abstain:{f['abstain_reason']}",
                             "iou": 0.0, "frac": 0.0,
                             "gt_frac": float(gt.mean()),
                             "border_app": si.get("border_app")})
                continue
            pred = np.asarray(f["mask"], bool)
            rows.append({"t": t, "status": "popped",
                         "iou": float(mask_iou(pred, gt)),
                         "frac": float(pred.mean()),
                         "gt_frac": float(gt.mean()),
                         "border_app": si.get("border_app"),
                         "n_border_app_rejected":
                             si.get("n_border_app_rejected")})
        ious = [r["iou"] for r in rows]
        # [Build Z8d Part 1 #5] label aggregations explicitly:
        # "all_frames" scores abstentions as IoU 0 (end-to-end
        # production behaviour); "popped_only" averages only
        # popped frames (ablation-from-stored-seeds probes live
        # in the latter world and must never be quoted as the
        # former).
        _pop = [r["iou"] for r in rows if r["status"] == "popped"]
        res = {"mode": "fig_direct", "trace": args.fig_iou,
               "masks": args.masks, "n": len(rows),
               "aggregation": "all_frames",
               "iou_mean": float(np.mean(ious)) if ious else 0.0,
               "iou_median": float(np.median(ious)) if ious else 0.0,
               "iou_mean_popped_only":
                   float(np.mean(_pop)) if _pop else 0.0,
               "n_popped": len(_pop),
               "rows": rows}
        print(f"== fig-direct IoU on {args.fig_iou} vs {args.masks} "
              f"(n={len(rows)} mean={res['iou_mean']:.3f} "
              f"median={res['iou_median']:.3f})")
        for r in rows:
            print(f"  t={r['t']:04d} {r['status']:<28s} "
                  f"IoU={r['iou']:.3f} frac={r.get('frac', 0.0):.3f} "
                  f"gt={r.get('gt_frac', 0.0):.3f} "
                  f"border={r.get('border_app')}")
        if args.json_out:
            with open(args.json_out, "w") as fh:
                json.dump(res, fh, indent=1)
        return 0

    if args.synthetic:
        frames, masks = synthetic_sequence()
        res = evaluate(frames, masks, seed_gt_cold_then_temporal,
                       args.enc_sweep)
        label = "synthetic (GT-seeded cold start, then temporal)"
    elif args.dir:
        idir, mdir = args.dir
        stems = sorted(f.rsplit(".", 1)[0]
                       for f in os.listdir(idir)
                       if f.lower().endswith((".png", ".jpg", ".jpeg")))
        frames, masks = [], []
        for s in stems:
            ip = next(p for p in os.listdir(idir)
                      if p.rsplit(".", 1)[0] == s)
            mp = next((p for p in os.listdir(mdir)
                       if p.rsplit(".", 1)[0] == s), None)
            if mp is None:
                continue
            frames.append(_load_image(os.path.join(idir, ip)))
            masks.append(_load_mask(os.path.join(mdir, mp)))
        if not frames:
            print("no matched image/mask pairs found", file=sys.stderr)
            return 2
        res = evaluate(frames, masks, seed_oracle_gt, args.enc_sweep)
        label = f"oracle GT-core seeding on {idir}"
    elif args.trace and args.video and args.masks:
        import pickle
        from inspect_channels import load_frames
        data = pickle.load(open(args.trace, "rb"))
        snaps = data["snapshots"]
        bank = data.get("bank") or []
        frames_all = load_frames(args.video, stride=1, width=128)
        ts = sorted(snaps.keys())
        frames = [frames_all[t] for t in ts]
        masks = [_load_mask(os.path.join(args.masks, f"{t:04d}.png"))
                 for t in ts]
        snaps_by_t = {t: snaps[t] for t in ts}
        seed_fn = make_seed_trace_mode(snaps_by_t, bank, frames_all)
        res = evaluate(frames, masks, seed_fn, args.enc_sweep)
        label = f"trace-replay protocol on {args.video}"
    else:
        ap.error("one of --synthetic | --dir IMAGES MASKS | "
                 "--trace PKL --video MOV --masks DIR is required")
    _print_summary(res, label)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"label": label, **res}, f, indent=1)
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

```
