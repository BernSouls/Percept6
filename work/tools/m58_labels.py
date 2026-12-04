"""M58 -- LABELS, PATHS AND VIEW RULES, in one place.

Every number in this mission is a function of *which image stands for which object at which
view*, so that mapping lives here and nowhere else.  The rules it encodes:

  * an object is `class/instance`; a query may also name the view it was recorded at
    (`class/instance-view`), and its identity is the OBJECT, never the string (M57 shipped a
    read in which no candidate was ever the truth because of exactly that confusion);
  * the corpus's own file names are authoritative -- the car class is numbered
    `1,2,3,11,5,6,7,12,9,14`, so an instance id must never be used to build a path;
  * the stored views are the M57 frozen k=4 rule (`000-000`, `045-000`, `066-117`,
    `066-243`), and the query view is only ever compared with a DIFFERENT view when the
    question is about identity across pose (R6: same-view pairs are leakage, reported apart).
"""
from __future__ import annotations

import glob
import json
import os
import sys
from typing import Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CLASSES = ("apple", "car", "cow", "cup", "dog", "horse", "pear", "tomato")
CLASS_ID = {c: i + 1 for i, c in enumerate(CLASSES)}
STORED_K4 = ("000-000", "045-000", "066-117", "066-243")


def _splits() -> Dict:
    with open(os.path.join(ROOT, "Topology", "m57_splits.json")) as fh:
        return json.load(fh)


def split_queries(name: str) -> List[str]:
    return list(_splits()[name])


def gap_bins() -> Dict[str, str]:
    d = _splits()
    out = dict(d.get("dev_gap_bin") or {})
    out.update(d.get("fresh_gap_bin") or {})
    return out


def object_of(key: str) -> str:
    cls, rest = key.split("/")
    return "%s/%s" % (cls, rest.split("-")[0])


def view_of(key: str) -> Optional[str]:
    rest = key.split("/", 1)[1]
    return rest.split("-", 1)[1] if rest.count("-") >= 2 else None


def image_path(corpus: Path_or_str, key: str, view: Optional[str] = None) -> str:
    """The corpus's own file for an object at a view.

    `key` may be `class/instance` (then `view` is required) or `class/instance-view` (then
    `view` defaults to the one in the key).  The instance directory is used as given -- the
    corpus's numbering is not 1..10 -- and the class-name prefix is matched with a glob because
    the file names carry it (`car11-000-000.png` for instance `11`).
    """
    corpus = str(corpus)
    obj, v_in_key = key, view_of(key)
    v = view or v_in_key
    cls, inst = object_of(obj).split("/")
    if v is None:
        raise ValueError("no view for %r" % (key,))
    base = os.path.join(corpus, str(CLASS_ID[cls]), inst)
    hits = [h for h in glob.glob(os.path.join(base, "%s-%s.png" % ("*", v)))
            if not h.endswith("-map.png")]
    if not hits:
        raise FileNotFoundError(os.path.join(base, "*-%s.png" % v))
    return sorted(hits)[0]


Path_or_str = str


def stored_path(corpus, obj: str, view: str = "000-000") -> str:
    return image_path(corpus, obj, view=view)


#: the door's own query view: every one of the 80 FINAL queries was recorded here, and the
#: stored view is `000-000`, so `cow/1` means "cow/1 at 090-022" unless it says otherwise.
QUERY_VIEW = "090-022"


def query_path(corpus, q: str) -> str:
    return image_path(corpus, q, view=view_of(q) or QUERY_VIEW)


def shortlist(q: str, n: int = 8) -> List[str]:
    """The door's shortlist for an 80-object query, else the same-class construction.

    Kept identical to M57's rule so the two missions' numbers are comparable: a FRESH query has
    no row in the door file, and its candidates are its class's own objects, truth first.
    """
    path = os.path.join(ROOT, "Topology", "m54_k1_door_shortlists.json")
    with open(path) as fh:
        d = json.load(fh)
    for r in d["rows"]:
        if str(r["query"]) == q:
            return [str(c) for c in r["shortlist"]][:n]
    obj = object_of(q)
    cls, inst = obj.split("/")
    if cls not in CLASSES:
        raise KeyError(q)
    #: the corpus's own instance directories, so a class whose ids are not 1..10 still works
    ids = sorted(os.listdir(os.path.join(ROOT, "data", "ETH-80-master", str(CLASS_ID[cls]))),
                 key=lambda s: int(s) if s.isdigit() else 1 << 30)
    same = ["%s/%s" % (cls, i) for i in ids if "%s/%s" % (cls, i) != obj]
    return ([obj] + same)[:n]


def why_not_cached() -> str:
    return ("the dense layer's vectors are a function of the front-end switches, and the place "
            "term is being rewired in this mission (PART 3); no cached row in this tree was "
            "built under the post-fix switches, so a cache would answer a different question")


def view_gap(a: str, b: str) -> float:
    from matching.placement_views import distance
    return float(distance(a, b))


def view_at_gap_from(query_view: str, target_deg: float) -> str:
    """The stored view whose angular distance from `query_view` is closest to `target_deg`."""
    best = None
    for v in STORED_K4:
        g = view_gap(query_view, v)
        if best is None or abs(g - target_deg) < abs(best[1] - target_deg):
            best = (v, g)
    return best[0]
