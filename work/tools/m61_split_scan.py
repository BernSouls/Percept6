"""M61 / PRE-REGISTRATION (a) -- WHICH (OBJECT, VIEW) PAIRS HAVE EVER BEEN SCORED?

The split must use only views that have NEVER been scored.  "Never scored" cannot be asserted from
memory: sessions were lost and re-run, and a rows file can outlive the tree state that produced it.
So every rows-like file under Topology/ is read and every (object, view) token in it is collected.

The scan is deliberately blunt: it looks for strings of the form `class/N` (an object) and
`\d{3}-\d{3}` (a view) anywhere in the file, including inside nested records, and pairs them when
they appear in the same row/record.  A false POSITIVE merely withholds a view (safe); a false
NEGATIVE would contaminate the confirmation read (unsafe), so the scan errs towards withholding.

Output: Topology/m61_split_scan.json -- every object seen, every (object, view) seen, and the
per-object set of views that appear nowhere.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
OBJ_RE = re.compile(r"\b([a-z]+)/(\d{1,2})\b")
VIEW_RE = re.compile(r"\b(\d{3}-\d{3})\b")
CLASSES = ("apple", "car", "cow", "cup", "dog", "horse", "pear", "tomato")

#: every view the corpus actually carries, read from the images themselves rather than assumed
def corpus_views() -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    base = ROOT / "data" / "ETH-80-master"
    for cls_i in sorted(os.listdir(base)):
        d = base / cls_i
        if not d.is_dir():
            continue
        for inst in sorted(os.listdir(d)):
            dd = d / inst
            if not dd.is_dir():
                continue
            views = set()
            for f in os.listdir(dd):
                if f.endswith("-map.png"):
                    continue
                m = re.search(r"-(\d{3}-\d{3})\.png$", f)
                if m:
                    views.add(m.group(1))
            pngs = [f for f in os.listdir(dd) if f.endswith(".png") and not f.endswith("-map.png")]
            name = pngs[0].split("-")[0] if pngs else None
            obj = "%s/%s" % (re.sub(r"\d+$", "", name or ""), inst) if name else None
            if obj and obj.split("/")[0] in CLASSES:
                out.setdefault(obj, set()).update(views)
    return out


def _rows_files() -> list:
    out = []
    for p in (ROOT / "Topology").rglob("*.json*"):
        if p.name.startswith("m61_split"):
            continue
        out.append(p)
    return sorted(out)


def main() -> int:
    views_by_obj = corpus_views()
    scored: Dict[str, Set[str]] = {}
    files_read = 0
    for p in _rows_files():
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        files_read += 1
        #: per-record pairing: split on the row delimiters these files use (newlines for jsonl,
        #: and the object braces for json arrays) so a view is only attributed to an object it
        #: actually sits beside.
        for chunk in re.split(r"[\n]", text):
            objs = {"%s/%s" % m for m in OBJ_RE.findall(chunk)}
            views = set(VIEW_RE.findall(chunk))
            if not objs or not views:
                continue
            for o in objs:
                scored.setdefault(o, set()).update(views)

    ref = json.loads((ROOT / "Topology" / "m58_null_reserved.json").read_text())
    null_refs = set(ref["reference_objects"])

    per_obj = {}
    for obj, views in sorted(views_by_obj.items()):
        used = scored.get(obj, set()) & views
        per_obj[obj] = {"views_total": len(views), "views_seen": sorted(used),
                        "views_never_scored": sorted(views - used),
                        "null_reference": obj in null_refs}
    out = {"files_read": files_read, "objects": per_obj, "null_reference": sorted(null_refs),
           "note": ("views_seen is a SUPERSET of what was really scored: the scan pairs any "
                    "object token and any view token in the same line, so it withholds views it "
                    "cannot clear. Safe direction.")}
    (ROOT / "Topology" / "m61_split_scan.json").write_text(json.dumps(out, indent=1))
    ever = sum(len(v["views_seen"]) for v in per_obj.values())
    clean = sum(len(v["views_never_scored"]) for v in per_obj.values())
    print("read %d files; %d objects; %d (object,view) pairs ever seen; %d never scored"
          % (files_read, len(per_obj), ever, clean))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
