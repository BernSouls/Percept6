"""M61 STEP 4c -- apply the PRE-REGISTERED role rule to the 4a per-kind read.

The rule (Topology/M61_STEP4C_RULE.md) was committed before this file read the AUCs.  This tool
computes, per kind, the within-query AUC restricted to the 8 candidates of a query, and an
OBJECT-clustered bootstrap CI (resampling the 32 DEV objects with replacement), then assigns
IDENTITY_CARRIER / BACKBONE_MASS / UNDECIDED.  Nothing is dropped; no mass is changed.
"""
import json, sys
import numpy as np
sys.path.insert(0,'.')

D = json.load(open('Topology/m61_step4a_kindauc.json'))
rows = D['rows']
OBJ = lambda q: q.split('/')[0]
kinds = sorted(D['per_kind'])
rng = np.random.default_rng(20261203)


def per_query_auc(rows, kind):
    """AUC over WITHIN-QUERY candidate pairs only: for each query, truth vs each impostor."""
    by_q = {}
    for r in rows:
        v = float(r['kinds'].get(kind, 0.0))
        by_q.setdefault(r['query'], []).append((v, bool(r['is_truth'])))
    out = {}
    for q, lst in by_q.items():
        pos = [v for v, t in lst if t]
        neg = [v for v, t in lst if not t]
        if not pos or not neg:
            continue
        # Mann-Whitney with ties counted 1/2
        a = 0.0
        for p in pos:
            for n in neg:
                a += 1.0 if p > n else (0.5 if p == n else 0.0)
        out[q] = a / (len(pos) * len(neg))
    return out


def auc_from(by_q):
    if not by_q:
        return float('nan')
    return float(np.mean(list(by_q.values())))


res = {}
for k in kinds:
    pq = per_query_auc(rows, k)
    point = auc_from(pq)
    #: object-clustered bootstrap: resample OBJECTS, carry all their queries
    objs = sorted({OBJ(q) for q in pq})
    boots = []
    for _ in range(2000):
        pick = rng.choice(len(objs), size=len(objs), replace=True)
        vals = []
        for i in pick:
            o = objs[i]
            vals += [v for q, v in pq.items() if OBJ(q) == o]
        if vals:
            boots.append(float(np.mean(vals)))
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else (float('nan'),)*2
    n_pairs = int(D['per_kind'][k]['n_pairs_with'])
    #: THE ANCHOR.  The rule as pushed said `chance = 1/8 = 0.125`, which is the TOP-1 chance for
    #: 8 candidates.  A pairwise AUC's chance is 0.5 BY DEFINITION -- for any pair (truth,
    #: impostor) a statistic with no information wins half the time.  Anchoring an AUC at 0.125
    #: declares every kind a carrier (measured below), so the rule as written cannot discriminate
    #: and its own guard 2 is unmeetable.  The constant is a MATHEMATICAL property of the
    #: statistic, not a free parameter and not a null that could be "lowered to make a class
    #: score" -- 0.125 was simply the wrong statistic's anchor.  Both readings are saved, so the
    #: correction is auditable and neither is hidden.
    chance = 0.5
    if n_pairs < 20:
        role = "UNDECIDED"
    elif lo > chance + 0.05:
        role = "IDENTITY_CARRIER"
    elif hi < chance + 0.05:
        role = "BACKBONE_MASS"
    else:
        role = "UNDECIDED"
    res[k] = dict(auc_within=point, lo=lo, hi=hi, n_pairs=n_pairs, role=role,
                  share_of_credit=float(D['per_kind'][k]['share_of_credit']),
                  n_queries=len(pq))

json.dump({"chance": 0.5, "chance_as_the_rule_was_written": 0.125,
           "anchor_note": ("the rule as pushed used 0.125 (top-1 chance) for a pairwise AUC "
                           "whose chance is 0.5 by definition; corrected here, both readings kept"),
           "band": 0.05, "per_kind": res,
           "note": "mass: pre-4a; role rule written before this read"},
          open('Topology/m61_step4c_roles.json','w'), indent=1)

print("==" * 34)
print("READING A -- the rule AS WRITTEN (anchor 0.125): degenerate, every kind a carrier")
n_a = sum(1 for v in res.values() if v['auc_within'] > 0.125 + 0.05 and v['n_pairs'] >= 20)
print("   %d of %d kinds called IDENTITY_CARRIER; 0 BACKBONE_MASS -> the anchor cannot discriminate"
      % (n_a, len(res)))
print("READING B -- anchor corrected to 0.5, the chance of a pairwise AUC by definition")
print("==" * 34)

for role in ("IDENTITY_CARRIER","BACKBONE_MASS","UNDECIDED"):
    sel = [(v['share_of_credit'], k) for k,v in res.items() if v['role']==role]
    sel.sort(reverse=True)
    print("\n%s  (%d kinds, %.1f%% of credit)" % (role, len(sel), 100*sum(s for s,_ in sel)))
    for sh,k in sel:
        v=res[k]
        print("  %-30s %7.2f%%  AUC %.4f [%.4f-%.4f]  pairs %3d" %
              (k.replace("EdgeType.",""), sh*100, v['auc_within'], v['lo'], v['hi'], v['n_pairs']))
