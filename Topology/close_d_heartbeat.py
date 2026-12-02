#!/usr/bin/env python3
"""Heartbeat and guarded resume supervisor for the M54 CLOSE-D read.

Each invocation records one compact, machine-readable heartbeat in
``Topology/close_d_heartbeat.log`` and prints the same line. In ``--watch`` mode it
repeats on the requested interval and resumes the baseline-tree CLOSE-D driver if it
has died or has had no row and no aggregate CPU progress for twenty minutes.

CLOSE-D's driver is resumable from its own JSONL; its pristine code and bundle live in
``/home/user/percept6_baseline``. This monitor never imports or edits that copy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path("/home/user/percept6_baseline")
PYTHON = Path("/home/user/Percept6/.venv/bin/python")
ROWS = ROOT / "Topology" / "m54_read_k1_scores.jsonl"
LOG = ROOT / "Topology" / "close_d_heartbeat.log"
PIDFILE = Path("/tmp/close_d.pid")
DRIVER = BASELINE / "Topology" / "m54_close_d_read.py"
DRIVER_LOG = Path("/tmp/close_d.log")
TOTAL_ROWS = 160


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _iso(t: dt.datetime) -> str:
    return t.isoformat(timespec="seconds").replace("+00:00", "Z")


def _read_rows() -> int:
    if not ROWS.exists():
        return 0
    with ROWS.open("rb") as f:
        return sum(1 for line in f if line.strip())


def _read_history() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not LOG.exists():
        return out
    with LOG.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and "ts" in obj:
                    out.append(obj)
            except (json.JSONDecodeError, TypeError):
                continue
    return out


def _proc_stat(pid: int) -> Optional[Tuple[int, int, int]]:
    """Return (utime_ticks, stime_ticks, rss_bytes) for a live PID."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
        # comm is parenthesized and may contain spaces; split only after its last ')'.
        rest = raw[raw.rfind(")") + 2:].split()
        utime = int(rest[11])
        stime = int(rest[12])
        rss_pages = int(rest[21])
        page_size = os.sysconf("SC_PAGE_SIZE")
        return utime, stime, rss_pages * page_size
    except (OSError, ValueError, IndexError):
        return None


def _children(pid: int) -> List[int]:
    """Read Linux child PID lists recursively without shelling out."""
    found: List[int] = []
    todo = [int(pid)]
    seen = set()
    while todo:
        parent = todo.pop()
        if parent in seen:
            continue
        seen.add(parent)
        try:
            kids = [int(x) for x in Path(f"/proc/{parent}/task/{parent}/children")
                    .read_text().split()]
        except (OSError, ValueError):
            kids = []
        found.extend(k for k in kids if k not in seen)
        todo.extend(kids)
    return found


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def _proc_snapshot(pid: int) -> Dict[str, Any]:
    if pid <= 0 or not _pid_alive(pid):
        return {"alive": False, "pid": pid, "tracked_pids": [], "cpu_s": None,
                "rss_mb": None, "pid_cpu_s": None, "pid_rss_mb": None}
    pids = [pid] + _children(pid)
    total_ticks = 0
    total_rss = 0
    live: List[int] = []
    for p in pids:
        s = _proc_stat(p)
        if s is None:
            continue
        live.append(p)
        total_ticks += s[0] + s[1]
        total_rss += s[2]
    own = _proc_stat(pid)
    clk = float(os.sysconf("SC_CLK_TCK"))
    return {
        "alive": bool(own), "pid": pid, "tracked_pids": live,
        "cpu_s": round(total_ticks / clk, 2),
        "rss_mb": round(total_rss / (1024.0 * 1024.0), 1),
        "pid_cpu_s": round((own[0] + own[1]) / clk, 2) if own else None,
        "pid_rss_mb": round(own[2] / (1024.0 * 1024.0), 1) if own else None,
    }


def _load_pid(default_pid: int) -> int:
    try:
        p = int(PIDFILE.read_text().strip())
        if p > 0:
            return p
    except (OSError, ValueError):
        pass
    return int(default_pid)


def _launch_resume(reason: str) -> Tuple[int, str]:
    if not BASELINE.is_dir() or not DRIVER.is_file() or not PYTHON.is_file():
        raise RuntimeError(f"cannot resume CLOSE-D: missing baseline/driver/python ({reason})")
    DRIVER_LOG.parent.mkdir(parents=True, exist_ok=True)
    with DRIVER_LOG.open("ab", buffering=0) as out:
        out.write((f"\n[{_iso(_now())}] HEARTBEAT RESUME: {reason}; resuming from existing JSONL\n")
                  .encode())
        proc = subprocess.Popen(
            ["nice", "-n", "10", str(PYTHON), "Topology/m54_close_d_read.py"],
            cwd=str(BASELINE), stdin=subprocess.DEVNULL,
            stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
            close_fds=True,
        )
    PIDFILE.write_text(str(proc.pid) + "\n", encoding="ascii")
    return proc.pid, reason


def _get_last_new_row(history: List[Dict[str, Any]], rows: int) -> Tuple[Optional[str], str]:
    """Return the observed time of the last row-count advance, or JSONL mtime if newer.

    The watcher can miss multiple appends between ten-minute observations. In that case the
    current JSONL count is authoritative and its mtime is a better estimate than re-reporting an
    older heartbeat's timestamp.
    """
    previous_count = None
    latest_observed_count = None
    last = None
    for item in history:
        n = item.get("rows")
        if not isinstance(n, int):
            continue
        if previous_count is None or n > previous_count:
            last = item.get("ts")
        previous_count = n
        latest_observed_count = n
    if latest_observed_count is not None and rows > latest_observed_count and ROWS.exists():
        stamp = dt.datetime.fromtimestamp(ROWS.stat().st_mtime, dt.timezone.utc)
        return _iso(stamp), "jsonl-mtime-unobserved-row-advance"
    if last is not None:
        return str(last), "heartbeat-observed"
    if ROWS.exists() and rows > 0:
        stamp = dt.datetime.fromtimestamp(ROWS.stat().st_mtime, dt.timezone.utc)
        return _iso(stamp), "jsonl-mtime-first-observation"
    return None, "no-rows-yet"


def heartbeat(default_pid: int, allow_resume: bool = True) -> str:
    now = _now()
    history = _read_history()
    rows = _read_rows()
    pid = _load_pid(default_pid)
    snap = _proc_snapshot(pid)
    resume = None

    if not snap["alive"] and rows < TOTAL_ROWS and allow_resume:
        reason = f"tracked PID {pid} is dead with {rows}/{TOTAL_ROWS} score rows"
        pid, why = _launch_resume(reason)
        resume = why
        time.sleep(1.0)
        snap = _proc_snapshot(pid)

    # If rows are unchanged and aggregate CPU did not advance across >=20 minutes, terminate
    # the hung process group and let the driver's JSONL resume path refill unfinished rows.
    if snap["alive"] and rows < TOTAL_ROWS and allow_resume:
        cutoff = now - dt.timedelta(minutes=20)
        old = None
        for item in reversed(history):
            try:
                ts = dt.datetime.fromisoformat(str(item["ts"]).replace("Z", "+00:00"))
            except (KeyError, ValueError):
                continue
            if ts <= cutoff:
                old = item
                break
        if old and int(old.get("rows", -1)) == rows:
            cpu_old = old.get("cpu_s")
            cpu_now = snap.get("cpu_s")
            if cpu_old is not None and cpu_now is not None and float(cpu_now) <= float(cpu_old) + 0.01:
                reason = (f"hung: rows stayed at {rows}/{TOTAL_ROWS} and aggregate CPU "
                          f"did not progress for >=20 min ({cpu_old}s -> {cpu_now}s)")
                # Kill the tracked process group, including workers. The original CLOSE-D group
                # was launched by start_process, so its PGID may differ from the Python parent PID.
                try:
                    pgid = os.getpgid(pid)
                except ProcessLookupError:
                    pgid = pid
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                time.sleep(3.0)
                if _pid_alive(pid):
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
                pid, why = _launch_resume(reason)
                resume = why
                time.sleep(1.0)
                snap = _proc_snapshot(pid)

    # Use an observation actually close to ten minutes old. Never turn a seconds-old sample into
    # a ten-minute rate: during monitor warm-up, report unknown count/rate/ETA until a valid window
    # exists. The hourly slope uses the measured timestamp interval, not a rounded ten minutes.
    target = now - dt.timedelta(minutes=10)
    ref = None
    ref_ts = None
    for item in reversed(history):
        try:
            ts = dt.datetime.fromisoformat(str(item["ts"]).replace("Z", "+00:00"))
        except (KeyError, ValueError):
            continue
        if ts <= target:
            ref = item
            ref_ts = ts
            break
    rows_10m = None
    rate_h = None
    rate_window_s = None
    if ref is not None and ref_ts is not None:
        age_error_s = (target - ref_ts).total_seconds()
        elapsed_s = (now - ref_ts).total_seconds()
        if 0.0 <= age_error_s <= 120.0 and elapsed_s > 0.0:
            try:
                rows_10m = int(ref.get("rows", rows))
                rate_window_s = elapsed_s
                rate_h = max(0.0, (rows - rows_10m) / (elapsed_s / 3600.0))
            except (TypeError, ValueError):
                rows_10m = None
                rate_h = None
    rem_h = ((TOTAL_ROWS - rows) / rate_h) if rate_h and rate_h > 0 else None
    finish = _iso(now + dt.timedelta(seconds=rem_h * 3600.0)) if rem_h is not None else None
    last_new, last_source = _get_last_new_row(history, rows)
    rec = {
        "ts": _iso(now), "pid": int(pid), "pid_alive": bool(snap["alive"]),
        "tracked_pids": snap["tracked_pids"], "cpu_s": snap["cpu_s"],
        "rss_mb": snap["rss_mb"], "pid_cpu_s": snap["pid_cpu_s"],
        "pid_rss_mb": snap["pid_rss_mb"], "rows": int(rows), "total_rows": TOTAL_ROWS,
        "rows_10m_ago": rows_10m, "rate_window_s": round(rate_window_s, 1) if rate_window_s is not None else None,
        "rows_per_hour": round(rate_h, 2) if rate_h is not None else None,
        "projected_hours_remaining": round(rem_h, 2) if rem_h is not None else None,
        "projected_finish_utc": finish, "last_new_row_utc": last_new,
        "last_new_row_source": last_source, "resume_reason": resume,
    }
    line = (
        f"HEARTBEAT {_iso(now)} | pid={pid} alive={snap['alive']} "
        f"cpu_s={snap['cpu_s']} rss_mb={snap['rss_mb']} tracked={snap['tracked_pids']} "
        f"rows={rows}/{TOTAL_ROWS} rows_10m_ago={rows_10m} "
        f"last_new_row_utc={last_new} ({last_source}) "
        f"rate_window_s={rec['rate_window_s']} "
        f"rate_rows_per_hour={rec['rows_per_hour']} "
        f"eta_hours={rec['projected_hours_remaining']} finish_utc={finish} "
        f"resume_reason={resume or 'none'}"
    )
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
    print(line, flush=True)
    return line


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, default=3290, help="CLOSE-D parent PID for first observation")
    ap.add_argument("--interval", type=int, default=600)
    ap.add_argument("--watch", action="store_true", help="run repeatedly on the interval")
    ap.add_argument("--no-resume", action="store_true", help="record only; do not restart/kill")
    args = ap.parse_args()
    if args.interval < 30:
        ap.error("--interval must be at least 30 seconds")
    if args.watch:
        while True:
            try:
                heartbeat(args.pid, allow_resume=not args.no_resume)
            except Exception as exc:
                fail = {"ts": _iso(_now()), "error": repr(exc)}
                line = f"HEARTBEAT_ERROR {_iso(_now())} | {exc!r}"
                with LOG.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(fail, sort_keys=True, separators=(",", ":")) + "\n")
                print(line, flush=True)
            time.sleep(args.interval)
    heartbeat(args.pid, allow_resume=not args.no_resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
