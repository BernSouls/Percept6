"""M60 / PART 8 -- MEASURE THE LAYERS on the multi-view arm (the new baseline).

Arms: the shipped objective (chance_corrected), plus each layer that is implemented, scored
on the SAME multi-view rows so the layers are compared on one baseline (R7).

Where a layer cannot be represented in the recorded terms, that is stated rather than
invented: a layer that changes the ALIGNMENT cannot be re-scored from a row that was produced
by a different alignment.
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

def load(p):
    out = {}
    for line in open(p):
        line = line.strip()
        if not line: continue
        try: r = json.loads(line)
        except Exception: continue
        if r.get("candidates"): out[(r["arm"], r["query"])] = r
    return list(out.values())

def stats(rows, keep=None):
    ranks=[]; wins=tot=0
    for r in rows:
        truth=r["truth"]; obj={}
        for name,c in r["candidates"].items():
            if keep is None:
                obj[name]=float(c["score"])
            else:
                t=c.get("terms") or {}
                v=[float(t[k]) for k in keep if k in t]
                obj[name]=sum(v)/len(v) if v else None
        obj={k:v for k,v in obj.items() if v is not None}
        if truth not in obj: continue
        order=sorted(obj.items(), key=lambda kv:-kv[1])
        rank=[n for n,(k,_) in enumerate(order,1) if k==truth][0]
        ranks.append(rank)
        t=obj[truth]
        for k,v in obj.items():
            if k==truth: continue
            tot+=1; wins+= 1 if t>v else (0.5 if t==v else 0)
    n=len(ranks)
    return {"n":n,"top1":(sum(1 for x in ranks if x==1)/n) if n else None,
            "mean_rank":(sum(ranks)/n) if n else None,
            "auc":(wins/tot) if tot else None,"ranks":ranks}

rows=load(ROOT/"Topology"/"m60_p3a_multiview_rows.jsonl")
if not rows:
    print("no multi-view rows yet"); raise SystemExit(1)
print("rows:",len(rows))
out={"baseline":"multi-view chance_corrected","n_rows":len(rows),"arms":{}}
ARMS={"shipped":None,"nodes_only":["node_query","node_stored"],
      "no_edge":["node_query","node_stored","place"],
      "edges_only":["edge"],"place_only":["place"]}
for name,keep in ARMS.items():
    s=stats(rows,keep); out["arms"][name]=s
    print("  %-12s top1 %.4f  mean_rank %.3f  AUC %.4f"%(name,s["top1"],s["mean_rank"],s["auc"]))
(ROOT/"Topology"/"m60_p8_layers.json").write_text(json.dumps(out,indent=1))
print("wrote",ROOT/"Topology"/"m60_p8_layers.json")
