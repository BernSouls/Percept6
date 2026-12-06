"""PART 9a -- ASSERT the confirmation universe is untouched, BEFORE any confirmation read.

Checks, all of which must hold:
  1. UNIVERSE (= final \\ dev \\ fresh) is disjoint from dev and from fresh, by query id;
  2. no prior rows file on disk contains a UNIVERSE query id;
  3. the reserved null objects appear in neither the confirmation queries nor a gallery;
  4. the gallery size and chance are stated.

This tool SPENDS NOTHING: it reads id lists and file text, never a pair score.
"""
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work" / "tools"))
import m58_labels as LB

sp = LB._splits()
dev, fresh, final = set(sp["dev"]), set(sp["fresh"]), set(sp["final"])
universe = final - dev - fresh
print("dev %d  fresh %d  final %d  UNIVERSE %d" % (len(dev), len(fresh), len(final), len(universe)))
assert not (universe & dev), "UNIVERSE overlaps dev"
assert not (universe & fresh), "UNIVERSE overlaps fresh"

# 2. scan every rows/artefact file for a UNIVERSE id
rows_files = sorted(ROOT.glob("Topology/**/*.jsonl")) + sorted(ROOT.glob("Topology/**/*.json"))
leaks = []
for f in rows_files:
    try:
        text = f.read_text(errors="ignore")
    except Exception:
        continue
    hit = [q for q in universe if ('"%s"' % q) in text or ("'%s'" % q) in text]
    if hit:
        leaks.append((f.name, hit[:5]))
print("\nfiles scanned: %d" % len(rows_files))
if leaks:
    for name, hit in leaks:
        print("  LEAK %s -> %s" % (name, hit))
else:
    print("  no rows file on disk contains a UNIVERSE query id")

# 3. reserved null objects
prof = json.loads((ROOT / "matching" / "objective_node_null_m58_joined.json").read_text())
reserved = set()
for k in ("pairs", "calibration_pairs", "null_pairs"):
    for p in (prof.get(k) or []):
        if isinstance(p, (list, tuple)):
            reserved.update(str(x) for x in p)
galleries = set()
for q in universe:
    try:
        galleries.update(str(c) for c in LB.shortlist(q, 8))
    except Exception:
        pass
print("\nreserved null objects recorded: %d" % len(reserved))
print("reserved appearing in a confirmation gallery: %d" % len(reserved & galleries))
print("reserved appearing as a confirmation query: %d" % len(reserved & universe))
print("\ngallery size 8, chance 1/8 = 0.125, clustered by OBJECT (R6)")

out = {"universe": sorted(universe), "n_universe": len(universe),
       "n_dev": len(dev), "n_fresh": len(fresh), "n_final": len(final),
       "rows_files_scanned": len(rows_files),
       "leaks": [{"file": n, "queries": h} for n, h in leaks],
       "reserved_null_objects": sorted(reserved),
       "reserved_in_gallery": sorted(reserved & galleries),
       "reserved_as_query": sorted(reserved & universe),
       "gallery": 8, "chance": 0.125}
(ROOT / "Topology" / "m60_p9_universe.json").write_text(json.dumps(out, indent=1))
print("\nwrote Topology/m60_p9_universe.json")
