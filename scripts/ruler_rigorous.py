"""Track A depth ruler: rigorous ortho-z vs metric-depth measurement.

Collects (raw ortho z, metric sensor depth_G) pairs across ALL strided steps
via dorsal.orbit_depth + bundle3d.reframe_depth + fuse_chained_points, then
reports BOTH raw correlation and best-fit linear scale metrics. Caches
place-maps to disk for fast re-runs.
"""
from __future__ import annotations

import json, math, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, "E:/Percept6/percept6_buildw")
from matching.m70 import frontend
from matching.m70.placemap import build_place_map
from matching.m70.correspondence import match_pair as _match_pair
from matching.m70 import dorsal as _DOR
from matching.m70 import bundle3d as _B3D

T_m = np.array([[1.0157,0.1828,-0.2389,0.0113],[0.0009,-0.8431,-0.6413,-0.0098],[-0.3009,0.6147,-0.8085,0.0111],[0,0,0,1.0]],float)
T_ROS=np.array([[-1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1.0]],float)
FX,FY=542.822841,542.576870; CX,CY=315.593520,237.756098
DIST=np.array([0.039903,-0.099343,-0.000730,-0.000144,0.0],float)

def _quat_to_R(qx,qy,qz,qw):
    x,y,z,w=qx,qy,qz,qw
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]],float)

def _nearest(ts,lst): return min(lst,key=lambda r:abs(r[0]-ts))
def _load_assoc(p):
    rows=[]
    for line in Path(p).read_text().splitlines():
        line=line.strip()
        if not line or line.startswith("#"): continue
        tok=line.split(); rows.append((float(tok[0]),tok[1]))
    return rows

def _slerp_q(q0,q1,alpha):
    q0=np.asarray(q0,float); q1=np.asarray(q1,float)
    n0=np.linalg.norm(q0); n1=np.linalg.norm(q1)
    if n0<=0 or n1<=0: return q0
    q0=q0/n0; q1=q1/n1
    d=float(np.dot(q0,q1))
    if d<0: q1=-q1; d=-d
    if d>0.9995:
        q=q0+alpha*(q1-q0); return q/np.linalg.norm(q)
    th=np.arccos(min(1.0,d)); s=np.sin(th)
    return (np.sin((1-alpha)*th)*q0+np.sin(alpha*th)*q1)/s

def _interp_gt(ts,gt):
    # [Build Y] linear-in-t + quaternion SLERP (max gap 0.05 s),
    # nearest-row fallback outside/across gaps.  (Was: nearest only.)
    if ts<=gt[0][0] or ts>=gt[-1][0]:
        return list(_nearest(ts,gt)[1])
    lo=max(i for i,(t,_v) in enumerate(gt) if t<=ts)
    hi=lo+1
    if hi>=len(gt): return list(gt[lo][1])
    t0,v0=gt[lo]; t1,v1=gt[hi]
    if t1-t0>0.05 or t1<=t0:
        return list(_nearest(ts,gt)[1])
    a=(ts-t0)/(t1-t0)
    out=[v0[i]+a*(v1[i]-v0[i]) for i in range(3)]
    out+=list(_slerp_q(v0[3:],v1[3:],a))
    return out

def load_bonn(stride,seq_dir=None):
    seq=Path(seq_dir) if seq_dir else Path("E:/Percept6/percept7/dataset/rgbd_bonn_balloon")
    rgb=_load_assoc(seq/"rgb.txt"); dep=_load_assoc(seq/"depth.txt")
    gt=[]
    for line in (seq/"groundtruth.txt").read_text().splitlines():
        line=line.strip()
        if not line or line.startswith("#"): continue
        tok=line.split(); gt.append((float(tok[0]),[float(v) for v in tok[1:]]))
    if stride>1: rgb=rgb[::stride]
    frames=[];recs=[];depth_m=[];first_wh=None
    _Um,_Sm,_Vtm=np.linalg.svd(T_m[:3,:3])
    _Tm=np.eye(4); _Tm[:3,:3]=_Um@_Vtm
    if float(np.linalg.det(_Tm[:3,:3]))<0:
        _Um[:,-1]*=-1; _Tm[:3,:3]=_Um@_Vtm
    _Tm[:3,3]=T_m[:3,3]/float(np.mean(_Sm))
    K640=np.array([[FX,0,CX],[0,FY,CY],[0,0,1]],float)
    _dmaps={}
    def _depth_maps(w0,h0):
        if (w0,h0) not in _dmaps:
            _dmaps[(w0,h0)]=cv2.initUndistortRectifyMap(K640,DIST,None,K640,(w0,h0),cv2.CV_32FC1)
        return _dmaps[(w0,h0)]
    for ts,name in rgb:
        v=_interp_gt(ts,gt)  # [Build Y] interpolated GT (was nearest)
        # [Build X] T_wc = T_ROS @ T_gt @ T_ROS @ Polar(T_m); store
        # R_wc = T_wc[:3,:3].T, C = T_wc[:3,3]. (Was: T_m dropped and
        # R_cw accumulated as R_wc -- optical +z ended up opposite
        # the camera direction.)
        T_gt=np.eye(4); T_gt[:3,:3]=_quat_to_R(*v[3:]); T_gt[:3,3]=v[:3]
        T_wc=T_ROS@T_gt@T_ROS@_Tm
        R=np.asarray(T_wc[:3,:3].T,float); C=np.asarray(T_wc[:3,3],float)
        im=Image.open(seq/name).convert("RGB")
        if first_wh is None: first_wh=im.size
        W0,H0=im.size; sx=128.0/float(W0); h=max(1,round(H0*sx))
        # [Build Y] undistort at FULL res before downscaling; depth
        # remapped NEAREST then resized (was: resize first, depth
        # never undistorted -- mirrors pc_eval_w_trackA_bonn).
        rgb_u=cv2.undistort(np.asarray(im,np.uint8),K640,DIST)
        fr=cv2.resize(rgb_u,(128,h),interpolation=cv2.INTER_LINEAR) \
            if (128,h)!=(W0,H0) else rgb_u
        frames.append(fr)
        recs.append(NS(R_wc=R,C=C))
        dts=_nearest(ts,dep); dimg=np.asarray(Image.open(seq/dts[1]))
        mx,my=_depth_maps(W0,H0)
        dep_u=cv2.remap(dimg,mx,my,cv2.INTER_NEAREST,borderValue=0)
        dep_s=cv2.resize(dep_u,(128,h),interpolation=cv2.INTER_NEAREST) \
            if (128,h)!=(W0,H0) else dep_u
        depth_m.append(dep_s.astype(np.float32)/5000.0)
    return frames,recs,depth_m,first_wh

def build_pm_cache(frames,cache_dir,tag):
    cache_dir=Path(cache_dir); cache_dir.mkdir(parents=True,exist_ok=True)
    out={}
    for i,fr in enumerate(frames):
        p=cache_dir/f"{tag}_{i}.png"
        if not p.exists(): Image.fromarray(fr.astype(np.uint8)).save(p)
        if p.exists():
            view=frontend.load_view(str(p))
            pm=build_place_map(str(p),view_id=f"{tag}:{i}",object_id=tag,
                               descriptor_version="v1",view_input=view)  # [Part 3] was "v2"
            out[i]=(pm,view)
    return out

def main():
    stride=20
    frames,recs,depth_m,first_wh=load_bonn(stride)
    n=len(frames)
    print(f"{n} strided frames stride={stride} {first_wh}",flush=True)
    cache=Path(tempfile.mkdtemp(prefix="bonn_ruler_cache"))
    pms=build_pm_cache(frames,cache,"ruler")
    print(f"built {len(pms)} place-maps in {cache}",flush=True)
    R_list=[r.R_wc for r in recs]; C_list=[r.C for r in recs]
    all_z=[];all_g=[];pair_info=[];n_total=0;n_lifted=0;n_pairs=0
    Ht,Wt=depth_m[0].shape
    for t in range(1,n):
        try: al=_match_pair(pms[t-1][0],pms[t][0])["alignment"]
        except Exception as e:
            print(f"t={t}: match_pair failed {e}",flush=True); continue
        if al is None:
            print(f"t={t}: no alignment",flush=True); continue
        n_pairs+=1
        try:
            _lift,depths,_=_DOR.orbit_depth(pms[t-1][0],pms[t][0],al,R_list[t-1],R_list[t],
                                            sigma_px=1.0,min_sin_angle=0.10,max_rigidity_px=3.0)
        except Exception as e:
            print(f"t={t}: orbit_depth failed {e}",flush=True); continue
        nobs=sum(1 for d in depths if d.observable)
        by={pl.place_id:pl for pl in pms[t-1][0].places}
        obs={}
        for d in depths:
            if not d.observable: continue
            o=_B3D.reframe_depth(d,by[d.place_id].anchor,pms[t-1][0].centroid,R_list[t-1],R_list[t-1],sigma_px=1.0)
            obs.setdefault(d.place_id,[]).append(o)
        fused={}
        for pid,ol in obs.items():
            try:
                pt,cov=_B3D.fuse_chained_points(ol); fused[pid]=(pt,cov)
            except: continue
        n_total+=len(pms[t-1][0].places); n_lifted+=len(fused)
        errs=[];compared=0;pz=[];pg=[]
        for pid,(pt,cov) in fused.items():
            z= float(pt[2])
            pl=by[pid]; u,v=pl.anchor; ui,vi=int(round(u)),int(round(v))
            if not(0<=ui<Wt and 0<=vi<Ht): continue
            g=float(depth_m[t-1][vi,ui])
            if not np.isfinite(g) or g<=0: continue
            all_z.append(z); all_g.append(g); compared+=1; pz.append(z); pg.append(g)
        if compared:
            # [Build Y] per-pair correlation alongside the pooled
            # stats: pooled signed orbit z cancels across handheld
            # steps whose translation flips the orbit-depth sign
            # (orbit_depth models pure centroid rotation and
            # ignores camera translation C -- audit Finding 2), so
            # pooled r2~0.01 is EXPECTED even when per-pair r is
            # healthy.  Read pair_info pearson_r/r2 per step.
            _pi={"t":t,"n_places":len(pms[t-1][0].places),"n_lifted":len(fused),"n_compared":compared}
            if len(pz)>=8 and float(np.std(pz))>0 and float(np.std(pg))>0:
                _r=float(np.corrcoef(np.array(pz,float),np.array(pg,float))[0,1])
                _pi["pearson_r"]=_r; _pi["r2"]=_r*_r
            pair_info.append(_pi)
        print(f"t={t}: observable={nobs} fused={len(fused)} compared={compared}",flush=True)
    Z=np.array(all_z,float); G=np.array(all_g,float)
    msk=np.isfinite(Z)&np.isfinite(G)&(G>0)&(Z!=0)
    print(f"\n=== RAW (ortho z vs metric G), n_compared={int(msk.sum())} ===",flush=True)
    if msk.sum()>=8:
        Zr,Gz=Z[msk],G[msk]
        print(f"z: min={float(Zr.min()):.3f} median={float(np.median(Zr)):.3f} max={float(Zr.max()):.3f}",flush=True)
        print(f"G: min={float(Gz.min()):.3f} median={float(np.median(Gz)):.3f} max={float(Gz.max()):.3f}",flush=True)
        r_raw=float(np.corrcoef(Zr,Gz)[0,1])
        A=np.vstack([Zr,np.ones_like(Zr)]).T
        coef,_=np.linalg.lstsq(A,Gz,rcond=None)[:2]
        pred=A@coef
        ss_res=float(np.sum((Gz-pred)**2)); ss_tot=float(np.sum((Gz-Gz.mean())**2))
        r2_raw=1-ss_res/max(ss_tot,1e-9)
        print(f"raw pearson_r={r_raw:.4f} raw r2={r2_raw:.4f} (z in pixel units, no scale)",flush=True)
        # [Build X] coef is [slope, intercept] for the A=[Zr,1] design;
        # print/apply in that order (was swapped -> intercept-scale fit).
        print(f"best linear fit G = {coef[1]:.6f} + {coef[0]:.6f} * z",flush=True)
        Zm=coef[1]+coef[0]*Zr
        err=Zm-Gz
        print(f"median abs err m={float(np.median(np.abs(err))):.4f}",flush=True)
        print(f"RMSE m={float(np.sqrt(np.mean(err**2))):.4f}",flush=True)
        print(f"median rel err={float(np.median(np.abs(err/Gz))):.4f}",flush=True)
        print(f"mean rel err={float(np.mean(np.abs(err/Gz))):.4f}",flush=True)
        print(f"pearson_r={float(np.corrcoef(Zm,Gz)[0,1]):.4f} r2={r2_raw:.4f}",flush=True)
    print(f"\nn_pairs_with_data={len(pair_info)} n_total_places={n_total} n_lifted={n_lifted} lifted_frac={n_lifted/max(n_total,1):.4f}",flush=True)
    out={"stride":stride,"n_frames":n,"first_wh":list(first_wh),
         "n_compared_raw":int(msk.sum()),"n_pairs_with_data":len(pair_info),
         "n_total_places":n_total,"n_lifted":n_lifted,
         "raw_pearson_r": (float(np.corrcoef(Z[msk],G[msk])[0,1]) if msk.sum()>=8 else None),
         "raw_r2": (r2_raw if msk.sum()>=8 else None),
         "z_min":float(Z[msk].min()) if msk.sum() else None,
         "z_median":float(np.median(Z[msk])) if msk.sum() else None,
         "z_max":float(Z[msk].max()) if msk.sum() else None,
         "G_min":float(G[msk].min()) if msk.sum() else None,
         "G_median":float(np.median(G[msk])) if msk.sum() else None,
         "G_max":float(G[msk].max()) if msk.sum() else None,
         "best_fit_a0":float(coef[1]) if msk.sum()>=8 else None,
         "best_fit_b0":float(coef[0]) if msk.sum()>=8 else None,
         "best_fit_slope":float(coef[0]) if msk.sum()>=8 else None,
         "best_fit_intercept":float(coef[1]) if msk.sum()>=8 else None,
         "fit_median_abs_err_m":float(np.median(np.abs(err))) if msk.sum()>=8 else None,
         "fit_rmse_m":float(np.sqrt(np.mean(err**2))) if msk.sum()>=8 else None,
         "fit_median_rel_err":float(np.median(np.abs(err/Gz))) if msk.sum()>=8 else None,
         "fit_pearson_r":float(np.corrcoef(Zm,Gz)[0,1]) if msk.sum()>=8 else None,
         "fit_r2":r2_raw if msk.sum()>=8 else None,
         "pair_info":pair_info,
         "cache_dir":str(cache)}
    Path("/tmp/percept6_w_probe/ruler_rigorous.json").write_text(json.dumps(out,indent=1,default=str))
    print("wrote /tmp/percept6_w_probe/ruler_rigorous.json",flush=True)

if __name__=="__main__":
    main()
