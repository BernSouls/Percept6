import sys, glob, pickle
sys.path.insert(0,'.')
import numpy as np
n_checked = 0
zero = 0
tot = 0
hist = []
for f in sorted(glob.glob('.cache/graphcache/*.pkl'))[:12]:
    g = pickle.load(open(f,'rb'))
    aof = g.subgraph.anchor_of_node
    DENSE = 1_000_000
    for k, v in list(aof.items())[:4000]:
        tot += 1
        if len(v) >= 4:
            hist.append(float(v[3]))
print('entries', tot, 'with 4 fields', len(hist))
h = np.asarray(hist)
print('scale: min %.4f p50 %.4f p90 %.4f max %.4f  frac==0 %.3f' % (
    h.min(), np.median(h), np.percentile(h,90), h.max(), float((h==0).mean())))
