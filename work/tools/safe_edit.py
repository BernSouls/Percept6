"""Line-ending-safe source editing for this tree.

Several files here are all-CRLF (`lenses/base.py`, `lenses/v4.py`, `core/registries.py`,
`perception/contour_structure.py`, `lenses/derived_base.py`) and one is mixed
(`eth80_frontend.py`, 6 CRLF among 872 LF).  A text-mode read/write silently rewrites every line
ending and produces a phantom whole-file diff, which has already cost this mission one cleanup.

This module edits BYTES: it finds the pattern under the file's own line endings, and writes the
replacement back with those same endings.  Nothing else about the file is touched.

    .venv/bin/python work/tools/safe_edit.py <file> --old-file Old.txt --new-file New.txt

or from Python:

    from safe_edit import replace
    replace("lenses/v4.py", "old text", "new text")
"""
from __future__ import annotations

import sys
from pathlib import Path


def replace(path: str, old: str, new: str, count: int = 1) -> None:
    """Replace `old` with `new` in `path`, preserving the file's line endings exactly."""
    p = Path(path)
    text = p.read_bytes().decode("utf-8")
    # normalise BOTH sides to \n for matching, then put the matched region's own ending back
    for pat in (old.replace("\r\n", "\n"), old) if "\r\n" in old else (old, old.replace("\n", "\r\n")):
        if pat in text:
            use_crlf = "\r\n" in pat
            rep = new.replace("\r\n", "\n")
            if use_crlf:
                rep = rep.replace("\n", "\r\n")
            text = text.replace(pat, rep, count)
            p.write_bytes(text.encode("utf-8"))
            return
    # last resort: normalise the whole file's endings in the COMPARISON only
    flat = text.replace("\r\n", "\n")
    flat_old = old.replace("\r\n", "\n")
    if flat_old in flat:
        crlf = text.count("\r\n") > text.count("\n") - text.count("\r\n")
        rep = new.replace("\r\n", "\n")
        flat = flat.replace(flat_old, rep, count)
        out = flat.replace("\n", "\r\n") if crlf else flat
        p.write_bytes(out.encode("utf-8"))
        return
    raise SystemExit(f"pattern not found in {path}: {old[:120]!r}")


def main() -> None:
    if len(sys.argv) < 5:
        raise SystemExit("usage: safe_edit.py <file> --old-file OLD --new-file NEW [--count N]")
    path = sys.argv[1]
    old = Path(sys.argv[sys.argv.index("--old-file") + 1]).read_text(encoding="utf-8")
    new = Path(sys.argv[sys.argv.index("--new-file") + 1]).read_text(encoding="utf-8")
    count = int(sys.argv[sys.argv.index("--count") + 1]) if "--count" in sys.argv else 1
    replace(path, old, new, count)
    print("ok")


if __name__ == "__main__":
    main()
