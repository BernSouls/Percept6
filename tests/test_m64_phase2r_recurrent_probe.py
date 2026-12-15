"""Coverage and balance guards for the small recurrent-settling DEV probe."""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))
import m64_phase2r_recurrent_probe as probe


def test_probe_has_64_pairs_all_dev_objects_and_every_gap_bin():
    plan = probe._pair_plan()
    assert len(plan) == 64
    assert {r["query"] for r in plan} == set(probe.DEV_OBJECTS)
    assert set(r["bin"] for r in plan) == {"N", "M", "F"}
    by_query = defaultdict(list)
    by_bin = Counter()
    for row in plan:
        by_query[row["query"]].append(row)
        by_bin[row["bin"]] += 1
    assert all(len(rows) == 4 for rows in by_query.values())
    assert max(by_bin.values()) - min(by_bin.values()) <= 2
    for rows in by_query.values():
        assert sum(bool(r["is_truth"]) for r in rows) == 2
        assert sum(not r["is_truth"] for r in rows) == 2
