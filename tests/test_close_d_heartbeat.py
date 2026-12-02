"""Fast regression tests for CLOSE-D's 10-minute heartbeat window."""
from __future__ import annotations

import datetime as dt
import json

from Topology import close_d_heartbeat as HB


def _stamp(value: dt.datetime) -> str:
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def _run(monkeypatch, tmp_path, now, history, rows):
    row_file = tmp_path / "scores.jsonl"
    row_file.write_text("{}\n" * rows, encoding="utf-8")
    log_file = tmp_path / "heartbeat.jsonl"
    log_file.write_text("".join(json.dumps(item) + "\n" for item in history), encoding="utf-8")
    monkeypatch.setattr(HB, "ROWS", row_file)
    monkeypatch.setattr(HB, "LOG", log_file)
    monkeypatch.setattr(HB, "_now", lambda: now)
    monkeypatch.setattr(HB, "_load_pid", lambda _default: 123)
    monkeypatch.setattr(HB, "_proc_snapshot", lambda _pid: {
        "alive": True, "pid": 123, "tracked_pids": [123], "cpu_s": 100.0,
        "rss_mb": 50.0, "pid_cpu_s": 1.0, "pid_rss_mb": 50.0,
    })
    HB.heartbeat(123, allow_resume=False)
    return json.loads(log_file.read_text(encoding="utf-8").splitlines()[-1])


def test_seconds_old_history_never_becomes_a_ten_minute_rate(monkeypatch, tmp_path):
    now = dt.datetime(2026, 12, 2, 21, 31, 0, tzinfo=dt.timezone.utc)
    history = [{"ts": _stamp(now - dt.timedelta(seconds=20)), "rows": 59, "cpu_s": 90.0}]

    rec = _run(monkeypatch, tmp_path, now, history, rows=60)

    assert rec["rows_10m_ago"] is None
    assert rec["rate_window_s"] is None
    assert rec["rows_per_hour"] is None
    assert rec["projected_hours_remaining"] is None
    assert rec["projected_finish_utc"] is None
    assert rec["last_new_row_source"] == "jsonl-mtime-unobserved-row-advance"


def test_real_ten_minute_sample_uses_its_measured_elapsed_time(monkeypatch, tmp_path):
    now = dt.datetime(2026, 12, 2, 21, 31, 0, tzinfo=dt.timezone.utc)
    history = [{"ts": _stamp(now - dt.timedelta(seconds=602)), "rows": 50, "cpu_s": 90.0}]

    rec = _run(monkeypatch, tmp_path, now, history, rows=60)

    assert rec["rows_10m_ago"] == 50
    assert rec["rate_window_s"] == 602.0
    assert abs(rec["rows_per_hour"] - (10 * 3600 / 602)) < 0.01
    assert rec["projected_hours_remaining"] is not None
