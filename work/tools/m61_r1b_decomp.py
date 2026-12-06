"""M61 R1.e/f/g -- decompose the score into its four channels, the place term by kind, and the
per-kind NORMALISED credit.  One alignment per pair (mass: PRE-4a, clique OFF); every number adds
no new alignment.  Reuses the recorded rows in m61_step4a_kindauc.json for AUX where possible.
"""
import json, sys, numpy as np
sys.path.insert(0,'.')
D=json.load(open('Topology/m61_step4a_kindauc.json'))
rows=D['rows']
OBJ=lambda q:q.split('/')[0]

def per_query(vals):
    by={}
    for r,v in vals: by.setdefault(r['query'],[]).append((float(v),bool(r['is_truth'])))
    out={}
    for q,l in by.items():
        pos=[v for v,t in l if t]; neg=[v for v,t in l if not t]
        if not pos or not neg: continue
        out[q]=sum(1.0 if p>n else (0.5 if p==n else 0.0) for p in pos for n in neg)/(len(pos)*len(neg))
    return out

def ci(by_q, rng, n=2000):
    objs=sorted({OBJ(q) for q in by_q})
    if len(objs)<3: return (float('nan'),)*2
    bs=[]
    for _ in range(n):
        pick=rng.choice(len(objs),size=len(objs),replace=True)
        v=[by_q[q] for i in pick for q in by_q if OBJ(q)==objs[i]]
        if v: bs.append(float(np.mean(v)))
    return float(np.percentile(bs,2.5)), float(np.percentile(bs,97.5))

rng=np.random.default_rng(20261203)
print("== AUC(score) - AUC(n_mapped), OBJECT-clustered bootstrap (R1/F1) ==")
a=per_query(((r,r['score']) for r in rows)); b=per_query(((r,r['n_mapped']) for r in rows))
objs=sorted({OBJ(q) for q in a}); diffs=[]
for _ in range(2000):
    pick=rng.choice(len(objs),size=len(objs),replace=True)
    sa=[a[q] for i in pick for q in a if OBJ(q)==objs[i]]
    sb=[b[q] for i in pick for q in b if OBJ(q)==objs[i]]
    if sa: diffs.append(np.mean(sa)-np.mean(sb))
print("  point diff %.4f  object-clustered 95%% CI [%.4f, %.4f]"%(np.mean(list(a.values()))-np.mean(list(b.values())), np.percentile(diffs,2.5), np.percentile(diffs,97.5)))
print("  (the earlier -0.016..+0.153 interval was a bootstrap over QUERIES; this is over the 8 objects)")

print("\n== R1.f  per-kind NORMALISED credit (credit / that kind's mapped-edge mass) ==")
# normalised = credit per mapped edge; and edge count among mapped pairs
pk=D['per_kind']
norm=[]
for k,v in pk.items():
    n=v['n_pairs_with'] or 1
    norm.append((v['share_of_credit'], v['auc_within'], n, k))
norm.sort(reverse=True)
print("  %-30s %7s %6s %8s"%("kind","share%","mass","share/mass"))
for sh,auc,n,k in norm[:12]:
    print("  %-30s %6.2f%% %6d %8.4f"%(k.split('.',1)[-1],sh*100,n,sh/n*100))
