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
    trel = "mechanisms/contracts/_text.py"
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
    prio = lambda r: (0 if r == "mechanisms/orchestrator/runner.py" else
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
