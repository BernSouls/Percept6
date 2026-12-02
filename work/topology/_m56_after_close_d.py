"""Run the required M56 comparison and objective suite only after CLOSE-D releases the box."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROWS = ROOT / "Topology" / "m54_read_k1_scores.jsonl"
PIDFILE = Path("/tmp/close_d.pid")
PYTHON = ROOT / ".venv" / "bin" / "python"
EXPECTED = {(arm, f"{cls}/{i}") for arm in ("REPAIRED", "PRE_REPAIR")
            for cls in ("apple", "car", "cow", "cup", "dog", "horse", "pear", "tomato")
            for i in range(1, 11)}


def _completed_keys() -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if ROWS.exists():
        with ROWS.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if item.get("arm") and item.get("query"):
                    done.add((str(item["arm"]), str(item["query"])))
    return done


def _tracked_parent_alive() -> bool:
    try:
        pid = int(PIDFILE.read_text().strip())
        raw = Path(f"/proc/{pid}/stat").read_text()
        state = raw[raw.rfind(")") + 2:].split()[0]
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
        return state != "Z" and b"m54_close_d_read.py" in cmdline
    except (OSError, ValueError, IndexError):
        return False


def main() -> int:
    last = None
    while True:
        done = _completed_keys() & EXPECTED
        alive = _tracked_parent_alive()
        current = (len(done), alive)
        if current != last:
            print(f"CLOSE-D validation gate: unique_rows={len(done)}/160 parent_alive={alive}", flush=True)
            last = current
        if len(done) == 160 and not alive:
            break
        time.sleep(60)

    print("CLOSE-D complete; starting serial, niced old-vs-new table.", flush=True)
    compare = subprocess.run(
        ["nice", "-n", "15", str(PYTHON), "-u", "work/topology/_m56_old_vs_new.py"],
        cwd=ROOT, check=False,
    )
    if compare.returncode:
        print(f"old-vs-new comparison exited {compare.returncode}; objective suite not run", flush=True)
        return compare.returncode

    print("Old-vs-new table complete; running the full M56 objective suite.", flush=True)
    tests = subprocess.run(
        [str(PYTHON), "-m", "pytest", "tests/test_m56_objective.py",
         "tests/test_m56_objective_unit.py", "-q"],
        cwd=ROOT, check=False,
    )
    if tests.returncode:
        print(f"M56 objective suite exited {tests.returncode}.", flush=True)
        return tests.returncode
    print("M56 comparison and objective suite completed successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
