import sys; sys.path.insert(0,'/home/user/Percept6')
import numpy as np
from PIL import Image
import lenses.v2 as V2
from eth80_frontend import build_graph

CAP=[]
_orig=V2.ContourLens.step
def patched(self,*a,**k):
    o=_orig(self,*a,**k)
    dets=a[5] if len(a)>5 else k.get('dets') or {}
    fam={kk:len((dets or {}).get(kk,[]) or []) for kk in
         ('Orientation','OrientationPol','BorderOwnership','PEAK_CHAIN')}
    reps=V2.orientation_representatives(dets or {})
    lenq=[len(d.sigma.quantized) for d in ((dets or {}).get('Orientation') or [])]
    lenqp=[len(d.sigma.quantized) for d in ((dets or {}).get('OrientationPol') or [])]
    CAP.append(dict(fam=fam,n_reps=len(reps),n_out=len(o),
                    orient_qlen=lenq, orientpol_qlen=lenqp,
                    classes=[getattr(d.sigma,'class_',None) for d in ((dets or {}).get('Orientation') or [])][:6]))
    return o
V2.ContourLens.step=patched

CAP2=[]
_oj=V2.JunctionLens.step
def pj(self,*a,**k):
    o=_oj(self,*a,**k)
    dets=a[4] if len(a)>4 else k.get('dets')
    CAP2.append(dict(n_out=len(o), nargs=len(a)))
    return o
V2.JunctionLens.step=pj

p='/home/user/Percept6/data/ETH-80-master/3/1/cow1-000-000.png'
g=build_graph(np.asarray(Image.open(p).convert('RGB'),dtype=np.uint8),'pc')
print("CONTOUR steps:",len(CAP))
for c in CAP[:3]: print("  ",c)
print("JUNCTION steps:",len(CAP2))
for c in CAP2[:3]: print("  ",c)
