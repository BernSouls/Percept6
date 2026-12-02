# M56 final graph-record rebuild estimate

## Count and rate basis

The M54 k=1 builder enumerates 8 ETH-80 classes × 10 instances and defines the final one-query-view set as **80 stored `000-000` records + 80 query records (`090-022`) = 160 unique records**. Its explicit planning rate is **16 seconds per record**, with **2 build workers** (`Topology/m54_build_k1_records.py`). For k=4, the stored set uses four views per each of the same 80 objects: `000-000`, `045-000`, `066-117`, and `066-243`; the same 80 query images are shared.

All 80 objects were checked against the four stored views and query views `090-022`, `035-045`, and `045-180`: 560 requested image paths, with zero missing or ambiguous files.

Estimate: `unique_records × 16 s ÷ 2 workers ÷ 3600 s/hour`. These are nominal two-worker wall-clock hours with no competing workload; they exclude matcher scoring and I/O variance.

| Evaluation | Stored records | Query records | Unique records | Projected wall time |
|---|---:|---:|---:|---:|
| k=1, one 80-query view (M54 `090-022`) | 80 | 80 | 160 | **0.36 h** (21.3 min) |
| k=4, same 80-query view | 320 | 80 | 400 | **0.89 h** (53.3 min) |

For a two-query-view read like Mission 25 (`035-045` and `045-180`), the query records rise from 80 to 160 while stored records remain shared:

| Evaluation | Stored records | Query records | Unique records | Projected wall time |
|---|---:|---:|---:|---:|
| k=1, two query views | 80 | 160 | 240 | **0.53 h** (32 min) |
| k=4, two query views | 320 | 160 | 480 | **1.07 h** (64 min) |

The active CLOSE-D workers occupy the machine while it runs, so actual concurrent-build wall time could be longer than these nominal projections. No graph rebuild was started during CLOSE-D.
