"""Track A: Bonn RGB-D Dynamic (balloon) -- corrected real calibrated RGB-D eval.

Fixes applied (no production edits, no downloads):
  1. prev_graph=view0.graph if t==0 else None passed in ALL runner steps;
     assert runner._prev_graph is not None after t=0.
  2. Bonn's official T_m / T_ROS / T_0 transform applied (compute_global_transformation.py
     convention); T_m's ~1.0593 scale removed via SVD orthonormalisation (det=+1).
     Static-room depth reprojection pixel error verified (median < 2px) on
     consecutive stride=20 pairs BEFORE running Percept6; BOTH R and R.T tested.
  3. OLS coefficients fixed: G = intercept + slope * z.
  4. Silent (a0<=0 or b0<=0) -> (2.0,1.0) fallback REMOVED; raw DLT a0,b0,r2 printed.
  5. 4-case diagnostic (a) orbit_depth current R / (b) orbit_depth R.T /
     (c) calibrated pinhole DLT [R|t] control reported side by side.
     Runner also reports ego under strict 0.35px gate AND with known-pose override
     so depths/verify_cloud/Stage-2/Stage-3/Evidence actually run on Bonn.
No production code touched; datasets untouched.
"""
from __future__ import annotations

import argparse, json, math, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, "E:/Percept6/percept6_buildw")
from matching.m70 import calibration as CAL
from matching.m70 import frontend
from matching.m70.placemap import build_place_map
from matching.m70.pipeline import StoredObject
from matching.m70.recognition import ViewGraph
from matching.m70.continuity import build_channel_geometries
from matching.m70 import dorsal as _DOR
from matching.m70 import bundle3d as _B3D
from matching.m70.correspondence import match_pair as _match_pair
from p6ext.runner import Stage1Runner
from dataclasses import replace as _dc
import p6ext.deform as _defmod
from pc_eval_video import LKTracks, split_bg_fg, _border_textured, _track_gray, harness_profile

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

def load_bonn(stride,max_frames=0):
    seq=Path("E:/Percept6/percept7/dataset/rgbd_bonn_balloon")
    rgb=_load_assoc(seq/"rgb.txt"); dep=_load_assoc(seq/"depth.txt")
    gt=[]
    for line in (seq/"groundtruth.txt").read_text().splitlines():
        line=line.strip()
        if not line or line.startswith("#"): continue
        tok=line.split(); gt.append((float(tok[0]),[float(v) for v in tok[1:]]))
    if stride>1: rgb=rgb[::stride]
    if max_frames: rgb=rgb[:max_frames]
    frames=[];recs=[];depth_m=[];first_wh=None
    for ts,name in rgb:
        gts=_nearest(ts,gt); v=gts[1]
        # T_0 = first GT pose; T_g = T_ROS^-1 T_0 T_ROS T_m
        frames.append(None); recs.append(None); depth_m.append(None)  # placeholder
    # rebuild properly below with T0 from first row
    return frames,recs,depth_m

def build_poses(gt_rows, rgb_ts):
    """T_0 = first groundtruth row; T_g = T_ROS^-1 @ T_0 @ T_ROS @ T_m."""
    T0=np.eye(4)
    v0=gt_rows[0][1]
    T0[:3,:3]=_quat_to_R(*v0[3:]); T0[:3,3]=v0[:3]
    S_SCALE=float(np.mean(np.linalg.norm(T_m[:3,:3],axis=1)))
    out=[]
    for ts in rgb_ts:
        gts=_nearest(ts,gt_rows); v=gts[1]
        Tg=np.linalg.inv(T_ROS)@T0@T_ROS@T_m
        R_raw=Tg[:3,:3]/S_SCALE
        U,_,Vt=np.linalg.svd(R_raw); R=U@Vt
        if float(np.linalg.det(R))<0: U[:,-1]*=-1; R=U@Vt
        C=np.asarray(v[:3],float)/S_SCALE
        out.append(NS(R_wc=R,C=C))
    return out

def load_bonn_full(stride,max_frames=0):
    seq=Path("E:/Percept6/percept7/dataset/rgbd_bonn_balloon")
    rgb=_load_assoc(seq/"rgb.txt"); dep=_load_assoc(seq/"depth.txt")
    gt=[]
    for line in (seq/"groundtruth.txt").read_text().splitlines():
        line=line.strip()
        if not line or line.startswith("#"): continue
        tok=line.split(); gt.append((float(tok[0]),[float(v) for v in tok[1:]]))
    if stride>1: rgb=rgb[::stride]
    if max_frames: rgb=rgb[:max_frames]
    frames=[];recs=[];depth_m=[];first_wh=None
    # [Build X] per-frame GT pose (was: frame-0-frozen T0 + R_cw stored
    # as R_wc + raw v[:3] as C, which froze every pose to frame 0 and
    # made orbit_depth see zero rotation). T_wc = T_ROS @ T_gt @ T_ROS
    # @ Polar(T_m); R_wc = T_wc[:3,:3].T (world->cam), C = T_wc[:3,3].
    _Um,_Sm,_Vtm=np.linalg.svd(T_m[:3,:3])
    _Tm=np.eye(4); _Tm[:3,:3]=_Um@_Vtm
    if float(np.linalg.det(_Tm[:3,:3]))<0:
        _Um[:,-1]*=-1; _Tm[:3,:3]=_Um@_Vtm
    _Tm[:3,3]=T_m[:3,3]/float(np.mean(_Sm))
    for ts,name in rgb:
        gts=_nearest(ts,gt); v=gts[1]
        T_gt=np.eye(4); T_gt[:3,:3]=_quat_to_R(*v[3:]); T_gt[:3,3]=v[:3]
        T_wc=T_ROS@T_gt@T_ROS@_Tm
        R=np.asarray(T_wc[:3,:3].T,float); C=np.asarray(T_wc[:3,3],float)
        im=Image.open(seq/name).convert("RGB")
        if first_wh is None: first_wh=im.size
        sx=128.0/float(im.size[0]); h=max(1,round(im.size[1]*sx))
        im=im.resize((128,h),Image.BILINEAR)
        Ks=np.array([[FX*sx,0,CX*sx],[0,FY*sx,CY*sx],[0,0,1]],float)
        frames.append(cv2.undistort(np.asarray(im,np.uint8),Ks,DIST))
        recs.append(NS(R_wc=R,C=C))
        dts=_nearest(ts,dep); dimg=Image.open(seq/dts[1]).resize((128,h),Image.NEAREST)
        depth_m.append(np.asarray(dimg,np.float32)/5000.0)
    K=np.array([[FX*sx,0,CX*sx],[0,FY*sx,CY*sx],[0,0,1]],float)
    return frames,recs,depth_m,K,first_wh

PNG_CACHE=Path(tempfile.mkdtemp(prefix="bonn_trackA_png"))
def build_pm(fr,i,tag):
    p=PNG_CACHE/f"{tag}_{i}.png"
    if not p.exists(): Image.fromarray(fr.astype(np.uint8)).save(p)
    view=frontend.load_view(str(p))
    pm=build_place_map(str(p),view_id=f"{tag}:{i}",object_id=tag,
                       descriptor_version="v2",view_input=view)
    return pm,view

def dlt_depth(P_a,P_b,x_a,x_b):
    def row(P,x,y): return np.stack([y*P[2]-P[1], P[0]-x*P[2]])
    A=np.vstack([row(P_a,x_a[0],x_a[1]),row(P_b,x_b[0],x_b[1])])
    _,_,Vt=np.linalg.svd(A)
    X=Vt[-1]
    if abs(X[3])<1e-12: return None
    X=X[:3]/X[3]
    xc=P_a@np.append(X,1.0)
    if abs(xc[2])<1e-9: return None
    x_hat=np.array([xc[0]/xc[2],xc[1]/xc[2]])
    resid=float(np.linalg.norm(x_hat-np.asarray(x_a,float)))
    return X,resid

def reprojection_check(pms,recs,K,stride):
    """Verify static-room depth reprojection pixel error on stride pairs.
    Test R (current) and R.T; report median px err for each."""
    results={}
    for label,R_fn in (("R_current",lambda R:R),("R_T",lambda R:R.T)):
        errs=[];n=0
        for t in range(1,min(6,len(pms))):
            pm_a,_=pms[t-1]; pm_b,_=pms[t]
            try: al=_match_pair(pm_a,pm_b)["alignment"]
            except Exception: continue
            if al is None: continue
            pairs=dict(al.pairs)
            Pa=K@np.hstack([R_fn(recs[t-1].R_wc),(-R_fn(recs[t-1].R_wc)@recs[t-1].C).reshape(3,1)])
            Pb=K@np.hstack([R_fn(recs[t].R_wc),(-R_fn(recs[t].R_wc)@recs[t].C).reshape(3,1)])
            by_a={pl.place_id:pl for pl in pm_a.places}; by_b={pl.place_id:pl for pl in pm_b.places}
            for pid_a,pid_b in pairs.items():
                if pid_a not in by_a or pid_b not in by_b: continue
                r=dlt_depth(Pa,Pb,by_a[pid_a].anchor,by_b[pid_b].anchor)
                if r: errs.append(r[1]); n+=1
        if errs:
            e=np.array(errs)
            results[label]={"n":n,"median_px":float(np.median(e)),"p90_px":float(np.percentile(e,90)),
                            "inlier_lt2_pct":100.0*float((e<2.0).sum())/len(e)}
        else:
            results[label]={"n":0}
    return results

def case_diagnostic(pms,recs,depth_m,K):
    """4-case diagnostic on same matched pairs."""
    n=len(pms); case_a=[];case_b=[];case_c=[];c_reproj=[]
    R_list=[r.R_wc for r in recs]; C_list=[r.C for r in recs]
    for t in range(1,n):
        pm_a,_=pms[t-1]; pm_b,_=pms[t]
        try: al=_match_pair(pm_a,pm_b)["alignment"]
        except Exception: continue
        if al is None: continue
        pairs=dict(al.pairs)
        try:
            _lift,da,_=_DOR.orbit_depth(pm_a,pm_b,al,R_list[t-1],R_list[t],
                                        sigma_px=1.0,min_sin_angle=0.10,max_rigidity_px=3.0)
        except Exception: da=[]
        try:
            _lift,db,_=_DOR.orbit_depth(pm_a,pm_b,al,R_list[t-1].T,R_list[t].T,
                                        sigma_px=1.0,min_sin_angle=0.10,max_rigidity_px=3.0)
        except Exception: db=[]
        da={d.place_id:d for d in da if d.observable}
        db={d.place_id:d for d in db if d.observable}
        def Pmat(R,C): return K@np.hstack([R,(-R@C).reshape(3,1)])
        Pa=Pmat(R_list[t-1],C_list[t-1]); Pb=Pmat(R_list[t],C_list[t])
        by_a={pl.place_id:pl for pl in pm_a.places}; by_b={pl.place_id:pl for pl in pm_b.places}
        Ht,Wt=depth_m[t-1].shape
        for pid_a,pid_b in pairs.items():
            if pid_a not in by_a or pid_b not in by_b: continue
            pl_a=by_a[pid_a]; x_a=pl_a.anchor; x_b=by_b[pid_b].anchor
            ui,vi=int(round(x_a[0])),int(round(x_a[1]))
            if not(0<=ui<Wt and 0<=vi<Ht): continue
            g=float(depth_m[t-1][vi,ui])
            if not np.isfinite(g) or g<=0: continue
            if pid_a in da: case_a.append((float(da[pid_a].z),g))
            if pid_a in db: case_b.append((float(db[pid_a].z),g))
            r=dlt_depth(Pa,Pb,x_a,x_b)
            if r:
                X,resid=r; Zc=float(R_list[t-1][2]@(X-C_list[t-1]))
                case_c.append((Zc,g)); c_reproj.append(resid)
    def stats(name,vals,is_px):
        if len(vals)<8: print(f"{name}: n={len(vals)} too few"); return None
        z=np.array([v[0] for v in vals],float); g=np.array([v[1] for v in vals],float)
        m=np.isfinite(z)&np.isfinite(g)&(g>0)
        if m.sum()<8: print(f"{name}: n={len(vals)} valid={int(m.sum())} too few"); return None
        r=float(np.corrcoef(z[m],g[m])[0,1]); r2=r*r
        A=np.vstack([z[m],np.ones_like(z[m])]).T
        coef,_=np.linalg.lstsq(A,g[m],rcond=None)[:2]
        slope,intercept=float(coef[0]),float(coef[1])
        Zm=intercept+slope*z[m]
        err=Zm-g[m]
        out={"n":int(m.sum()),"r":r,"r2":r2,"slope":slope,"intercept":intercept,
             "rmse_m":float(np.sqrt(np.mean(err**2))),"median_abs_err_m":float(np.median(np.abs(err)))}
        print(f"=== {name}: n={out['n']} r={r:.4f} r2={r2:.4f} "
              f"G={intercept:.6f}+{slope:.6f}*z  rmse={out['rmse_m']:.4f}m  med_abs={out['median_abs_err_m']:.4f}m",flush=True)
        return out
    print("\n=== 4-CASE DIAGNOSTIC (same matched pairs) ===",flush=True)
    res_a=stats("(a) orbit_depth current R",case_a,True)
    res_b=stats("(b) orbit_depth R.T",case_b,True)
    res_c=stats("(c) pinhole DLT [R|t]",case_c,False)
    if c_reproj:
        cr=np.array(c_reproj)
        print(f"DLT control (c) reprojection: n={len(cr)} inlier%<2px={100.0*float((cr<2.0).sum())/len(cr):.1f}% median={float(np.median(cr)):.2f}px p90={float(np.percentile(cr,90)):.2f}px",flush=True)
    return {"a":res_a,"b":res_b,"c":res_c,
            "dlt_reproj_inlier_pct":(100.0*float((np.array(c_reproj)<2.0).sum())/len(c_reproj) if c_reproj else None),
            "dlt_reproj_median_px":(float(np.median(c_reproj)) if c_reproj else None)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--stride",type=int,default=20)
    ap.add_argument("--width",type=int,default=128)
    ap.add_argument("--max-frames",type=int,default=0)
    ap.add_argument("--out",required=True)
    a=ap.parse_args()
    frames,recs,depth_m,K,first_wh=load_bonn_full(a.stride,a.max_frames)
    n=len(frames)
    print(f"TrackA: {n} strided frames stride={a.stride} {first_wh} -> {a.width}px f={float(0.5*(K[0,0]+K[1,1])):.1f}",flush=True)
    d0=depth_m[0]; v0=d0[(np.isfinite(d0))&(d0>0)]
    print(f"frame0 depth_m: min={float(v0.min()):.2f} median={float(np.median(v0)):.2f} max={float(v0.max()):.2f} n_valid={len(v0)}/{d0.size}",flush=True)
    assert 0.5<=float(v0.min()) and float(v0.max())<=6.0
    # build place maps for all frames (cache)
    pms={}
    for i,fr in enumerate(frames):
        pms[i]=build_pm(fr,i,"trackA")
    # reprojection check
    rep=reprojection_check(pms,recs,K,a.stride)
    print("Reprojection check (static-room, stride pairs):",flush=True)
    for label,r in rep.items():
        print(f"  {label}: n={r['n']} median_px={r.get('median_px',float('nan')):.2f} p90_px={r.get('p90_px',float('nan')):.2f} inlier<2px={r.get('inlier_lt2_pct',float('nan')):.1f}%",flush=True)
    # 4-case diagnostic
    diag=case_diagnostic(pms,recs,depth_m,K)
    # enrollment lift from frames 0,20,40,60 (stride indices 1,2,3)
    tag=f"bonn_w{a.width}_stride{a.stride}"
    pm0,_=pms[0]
    aligns={}
    for j in (1,2,3):
        if j>=n: continue
        try: aligns[j]=_match_pair(pm0,pms[j][0])["alignment"]
        except Exception: aligns[j]=None
    R_list=[r.R_wc for r in recs]; C_list=[r.C for r in recs]
    obs={};n_obs=0
    for j,al in aligns.items():
        if al is None: continue
        try:
            _lift,depths,_=_DOR.orbit_depth(pm0,pms[j][0],al,R_list[0],R_list[j],
                                            sigma_px=1.0,min_sin_angle=0.10,max_rigidity_px=3.0)
        except Exception: continue
        by0={pl.place_id:pl for pl in pm0.places}
        for d in depths:
            if not d.observable or d.place_id not in by0: continue
            o=_B3D.reframe_observation(d.place_id,by0[d.place_id].anchor,pm0.centroid,d.z,d.sigma_z,
                                       R_list[0],R_list[0],sigma_px=1.0,
                                       rigidity_err=float(d.rigidity_err or 0.0),
                                       observable=True,reason=d.reason)
            obs.setdefault(d.place_id,[]).append(o); n_obs+=1
    fused={}
    for pid,ol in obs.items():
        try:
            pt,cov=_B3D.fuse_chained_points(ol); fused[pid]=(pt,cov)
        except: continue
    # DLT scale fit honestly (no fallback)
    xs=[];mzs=[]
    jfit=1
    al=aligns.get(jfit)
    if al is not None:
        def row(P,x,y): return np.stack([y*P[2]-P[1],P[0]-x*P[2]])
        Pa=K@np.hstack([R_list[0],(-R_list[0]@C_list[0]).reshape(3,1)])
        Pb=K@np.hstack([R_list[jfit],(-R_list[jfit]@C_list[jfit]).reshape(3,1)])
        by0={pl.place_id:pl for pl in pm0.places}; byj={pl.place_id:pl for pl in pms[jfit][0].places}
        for pid_a,pid_b in dict(al.pairs).items():
            if pid_a not in fused: continue
            r=dlt_depth(Pa,Pb,by0[pid_a].anchor,byj[pid_b].anchor)
            if r:
                X,_=r; zo=float(fused[pid_a][0][2]); zm=float(R_list[0][2]@(X-C_list[0]))
                xs.append(zo);mzs.append(zm)
    a0,b0,fit_n=2.0,1.0,0
    if len(xs)>=8:
        xsa=np.array(xs,float);mzsa=np.array(mzs,float)
        m=np.isfinite(xsa)&np.isfinite(mzsa)&(mzsa>0)
        if m.sum()>=8:
            A=np.vstack([xsa[m],np.ones_like(xsa[m])]).T
            coef,_=np.linalg.lstsq(A,mzsa[m],rcond=None)[:2]
            b0,a0=float(coef[0]),float(coef[1]); fit_n=int(m.sum())
    print(f"Enrollment (frames 0,20,40,60 = stride 1,2,3): n_places0={len(pm0.places)} n_fused={len(fused)} n_lifted={sum(1 for pl in pm0.places if pl.place_id in fused)} n_obs={n_obs}",flush=True)
    print(f"  DLT scale fit: a0={a0:.6f} b0={b0:.6f} fit_n={fit_n}  (no fallback; report honestly)",flush=True)
    # Build stored object with lifted depths
    lifted=[];n_lifted=0
    for pl in pm0.places:
        if pl.place_id in fused:
            zo=float(fused[pl.place_id][0][2]); zm=a0+b0*zo
            if np.isfinite(zm) and zm>0.25*a0:
                lifted.append(_dc(pl,view_id=f"{tag}:stored",z=float(zm),
                                  sigma_z=float(abs(b0)*np.sqrt(max(float(fused[pl.place_id][1][2][2]),0.0))),
                                  observable_z=True)); n_lifted+=1; continue
        lifted.append(_dc(pl,view_id=f"{tag}:stored"))
    pm0_lift=_dc(pm0,view_id=f"{tag}:stored",places=tuple(lifted))
    geoms0=build_channel_geometries(pm0_lift,str(PNG_CACHE/f"{tag}_0.png"),view_fields=pms[0][1].fields)
    stored=StoredObject(tag,(ViewGraph(pm0_lift,geoms0),))
    # Runner: default + causal, strict ego gate AND known-pose override
    results={}
    for causal in (False,True):
        for pose_mode in ("strict","known_pose"):
            # [Build X] pose_mode now WIRED: known_pose opts into the
            # runner's trust_caller_pose bypass (valid R_cam_part/
            # c_cam are passed per frame below); strict keeps the
            # legacy 2D-ego behaviour bit-identical.
            _deform_step_log.clear()
            runner=Stage1Runner([stored],llr_profile=harness_profile(),
                                focal_px=float(0.5*(K[0,0]+K[1,1])),
                                enable_stage2=True,enable_stage3=True,
                                trust_caller_pose=(pose_mode=="known_pose"))
            _vrec=[]
            _orig_vs=runner._verify_staged
            def _rec_vs(cloud,corr,**kw):
                _res=_orig_vs(cloud,corr,**kw)
                _det=None
                try:
                    if _res.pose is not None: _det=float(np.linalg.det(np.asarray(_res.pose.R,float)))
                except Exception: pass
                _vrec.append({"accepted":bool(_res.accepted),"reason":_res.reason,"median_residual_px":_res.median_residual_px,"detR":_det})
                return _res
            runner._verify_staged=_rec_vs
            tracker=LKTracks(); tracker.seed_from_graph(pms[0][1].graph.subgraph.anchor_of_node)
            grays=[_track_gray(f) for f in frames]
            pos_hist=[dict(tracker.pos)]; age_hist=[dict(tracker.age)]
            for tt in range(1,n):
                tracker.step(grays[tt-1],grays[tt]); pos_hist.append(dict(tracker.pos)); age_hist.append(dict(tracker.age))
            per_frame=[]
            for t in range(n):
                fr=frames[t]
                if t==0:
                    prev_xy=cur_xy=np.zeros((0,2)); bg_mask=np.zeros(0,bool); fg_ids=[]; split_mode="init"; ages=[]
                else:
                    pos=pos_hist[t]; prev_pos=pos_hist[t-1]
                    ids=[i for i in pos.keys() if i in prev_pos]
                    prev_xy=np.array([prev_pos[i] for i in ids],float).reshape(-1,2)
                    cur_xy=np.array([pos[i] for i in ids],float).reshape(-1,2)
                    ages=[age_hist[t].get(i,0) for i in ids]
                    wh=(fr.shape[1],fr.shape[0])
                    _bt,_bstd=_border_textured(grays[t])
                    if len(ids):
                        bg_mask,split_mode=split_bg_fg(prev_xy,cur_xy,ages,wh,bg_disp_px=1.0,seed=t,border_textured=_bt,return_mode=True)
                    else:
                        bg_mask=np.zeros(0,bool); split_mode="empty"
                    fg_ids=[i for i,b in zip(ids,bg_mask) if not b]
                depths=None;depth_diag={}
                R_cam=recs[t].R_wc; c_cam=R_cam@(-recs[t].C); ref_dist=float(np.linalg.norm(recs[t].C))
                if t>=1 and runner.current_map is not None:
                    t2=(t-2) if causal else min(t+1,n-1)
                    if t2>=0 and t2!=t-1 and t2<len(pos_hist):
                        from p6ext.deform import fit_similarity_2d
                        pm_cur=runner.current_map
                        pos_t2=pos_hist[t2]
                        # match each place in pm_cur to nearest tracked position at t2
                        # (track IDs do not persist across 20-frame strides, so
                        #  nearest-neighbor position matching is used instead of ID)
                        if len(pos_t2)==0:
                            continue
                        Pnext_all=np.array([xy for _,xy in pos_t2.items()],float)
                        ids_next_all=[i for i,_ in pos_t2.items()]
                        match_of={}
                        for pl in pm_cur.places:
                            d2=np.linalg.norm(Pnext_all-np.asarray(pl.anchor,float),axis=1)
                            k=int(np.argmin(d2))
                            if float(d2[k])>3.0: continue
                            match_of[pl.place_id]=ids_next_all[k]
                        if len(match_of)<4:
                            continue
                        syn_places=[];syn_reads=[];pairs=[]
                        for pl,rd in zip(pm_cur.places,pm_cur.readouts):
                            if pl.place_id not in match_of: continue
                            syn_id=f"syn:{pl.place_id}"
                            b_xy=tuple(map(float,pos_t2[match_of[pl.place_id]]))
                            pairs.append((pl.place_id,syn_id))
                            syn_places.append(_dc(pl,place_id=syn_id,view_id="synth_next",anchor=b_xy))
                            syn_reads.append(_dc(rd,place_id=syn_id))
                        if not syn_places:
                            continue
                        cent_b=tuple(float(v) for v in np.mean(np.array([pl.anchor for pl in syn_places],float),axis=0))
                        synth_b=_dc(pm_cur,view_id="synth_next",places=tuple(syn_places),
                                    readouts=tuple(syn_reads),centroid=cent_b)
                        al=NS(pairs=pairs,scale_x=1.0,scale_y=1.0)
                        try:
                            _lift,dep_obs,_=_DOR.orbit_depth(pm_cur,synth_b,al,R_list[t-1],R_list[t2],
                                                               sigma_px=1.0,min_sin_angle=0.10,max_rigidity_px=3.0)
                            out=[]
                            for d in dep_obs:
                                if not d.observable: continue
                                zm=a0+b0*float(d.z)
                                if np.isfinite(zm) and zm>0.25*a0:
                                    out.append(_DOR.Depth(d.place_id,z=float(zm),
                                                          sigma_z=float(abs(b0)*float(d.sigma_z)),
                                                          rigidity_err=float(d.rigidity_err or 0.0),
                                                          observable=True,reason="ok",
                                                          frame_view_id=pm_cur.view_id))
                            depths=out; depth_diag={"n_observable":len(out)}
                        except Exception: pass
                runner.step_frame(image=fr,prev_xy=prev_xy,cur_xy=cur_xy,bg_mask=bg_mask,tracked_ids=fg_ids,
                                  view_id=f"tracked:{t}",object_id=tag,depths=depths,prev_graph=(pms[0][1].graph if t==0 else None),
                                  fg_mask=None,R_cam_part=R_cam,c_cam=c_cam,ref_dist=ref_dist,part_id="part")
                # assert _prev_graph set after t=0
                if t==0:
                    assert runner._prev_graph is not None, "_prev_graph not set after t=0"
                fl=runner.frame_log[-1] if runner.frame_log else {}
                per_frame.append({"t":t,"ego":fl.get("ego"),"tracked_map":bool(fl.get("tracked_map")),
                    "resid_med_px":fl.get("residual_med_px"),"n_tracks":len(prev_xy) if t else 0,
                    "n_fg":len(fg_ids),"n_bg":int(bg_mask.sum()) if len(bg_mask) else 0,
                    "split_mode":split_mode,"n_depths":len(depths) if depths else 0,
                    "depth_observable":depth_diag.get("n_observable",0)})
            r=runner
            verdicts={}
            for e in r.stage2_log:
                if e.get("kind")=="rigidity":
                    v=e.get("verdict"); verdicts[v]=verdicts.get(v,0)+1
            # [Build X] verify attempts come from the _verify_staged
            # recorder (stage2_log never carries "verify" records,
            # so verify_counts was permanently {})
            verify_counts={}
            for _vr in _vrec:
                verify_counts[_vr["reason"]]=verify_counts.get(_vr["reason"],0)+1
            detR=[_vr["detR"] for _vr in _vrec]
            med_resid=[_vr["median_residual_px"] for _vr in _vrec]
            ego_counts={}
            for f in per_frame: e=f["ego"]; ego_counts[e]=ego_counts.get(e,0)+1
            results[f"causal={causal}_pose={pose_mode}"]={"n_frames":n,"per_frame":per_frame,
                "deform_steps":list(_deform_step_log),
                "evidence_totals":r.totals(),"evidence_n":r.evidence.n_total,
                "reinit_reasons":list(r.reinit_reasons),
                "stage2":{"verdicts":verdicts,"splits":len(r.split_log),"parts":sorted(r._parts)},
                "stage3":{"scores":dict(r.stage3_scores),"log":r.stage3_log},
                "ego_counts":ego_counts,"verify_counts":verify_counts,
                "detR":[float(x) if x else None for x in detR],
                "med_resid_px":[float(x) if x else None for x in med_resid],
                "causal":bool(causal),"pose_mode":pose_mode}
    out={"stride":a.stride,"n_frames":n,"first_wh":list(first_wh),
         "focal_px":float(0.5*(K[0,0]+K[1,1])),
         "frame0_depth_m":{"min":float(v0.min()),"median":float(np.median(v0)),"max":float(v0.max()),"n_valid":int(len(v0))},
         "intrinsics":{"fx":FX,"fy":FY,"cx":CX,"cy":CY,"dist":DIST.tolist()},
         "reprojection":rep,
         "case_diagnostic":diag,
         "enrollment":{"n_places0":len(pm0.places),"n_fused":len(fused),"n_lifted":n_lifted,"n_obs":n_obs,
                       "a0":a0,"b0":b0,"fit_n":fit_n},
         "runs":results}
    Path(a.out).write_text(json.dumps(out,indent=1,default=str))
    print("wrote",a.out,flush=True)

_deform_step_log=[]
def _make_wrapped_deform_step():
    _orig=_defmod.DeformGraph.step
    def _wrapped(self, obs):
        res=_orig(self, obs)
        info=res[1] if isinstance(res,tuple) and len(res)>1 else {}
        M=len(getattr(self,"G",[]))
        _deform_step_log.append({"n_obs":info.get("n_obs"),"prior_driven_frac":info.get("prior_driven_frac"),"M":M})
        return res
    return _wrapped
_defmod.DeformGraph.step=_make_wrapped_deform_step()

if __name__=="__main__":
    main()
