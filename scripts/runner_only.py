"""Track A runner-only on strided Bonn (no depth block): ego/stage2/stage3/evidence."""
from __future__ import annotations

import argparse, json, sys, tempfile, time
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
from p6ext.runner import Stage1Runner
from dataclasses import replace as _dc
from pc_eval_video import LKTracks, split_bg_fg, _border_textured, _track_gray, harness_profile

T_m=np.array([[1.0157,0.1828,-0.2389,0.0113],[0.0009,-0.8431,-0.6413,-0.0098],[-0.3009,0.6147,-0.8085,0.0111],[0,0,0,1.0]],float)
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

def load_bonn(stride,max_frames=0):
    seq=Path("E:/Percept6/percept7/dataset/rgbd_bonn_balloon")
    rgb=_load_assoc(seq/"rgb.txt"); gt=[]
    for line in (seq/"groundtruth.txt").read_text().splitlines():
        line=line.strip()
        if not line or line.startswith("#"): continue
        tok=line.split(); gt.append((float(tok[0]),[float(v) for v in tok[1:]]))
    if stride>1: rgb=rgb[::stride]
    if max_frames: rgb=rgb[:max_frames]
    frames=[];recs=[];first_wh=None
    _Um,_Sm,_Vtm=np.linalg.svd(T_m[:3,:3])
    _Tm=np.eye(4); _Tm[:3,:3]=_Um@_Vtm
    if float(np.linalg.det(_Tm[:3,:3]))<0:
        _Um[:,-1]*=-1; _Tm[:3,:3]=_Um@_Vtm
    _Tm[:3,3]=T_m[:3,3]/float(np.mean(_Sm))
    K640=np.array([[FX,0,CX],[0,FY,CY],[0,0,1]],float)
    for ts,name in rgb:
        v=_interp_gt(ts,gt)  # [Build Y] interpolated GT (was nearest)
        # [Build X] T_wc = T_ROS @ T_gt @ T_ROS @ Polar(T_m); store
        # R_wc = T_wc[:3,:3].T, C = T_wc[:3,3]. (Was: T_m omitted
        # entirely and R_cw accumulated as R_wc.)
        T_gt=np.eye(4); T_gt[:3,:3]=_quat_to_R(*v[3:]); T_gt[:3,3]=v[:3]
        T_wc=T_ROS@T_gt@T_ROS@_Tm
        R=np.asarray(T_wc[:3,:3].T,float); C=np.asarray(T_wc[:3,3],float)
        im=Image.open(seq/name).convert("RGB")
        if first_wh is None: first_wh=im.size
        W0,H0=im.size; sx=128.0/float(W0); h=max(1,round(H0*sx))
        # [Build Y] undistort at FULL res before downscaling (was:
        # resize-then-undistort -- mirrors pc_eval_w_trackA_bonn).
        rgb_u=cv2.undistort(np.asarray(im,np.uint8),K640,DIST)
        fr=cv2.resize(rgb_u,(128,h),interpolation=cv2.INTER_LINEAR) \
            if (128,h)!=(W0,H0) else rgb_u
        frames.append(fr)
        recs.append(NS(R_wc=R,C=C))
    return frames,recs,first_wh

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--stride",type=int,default=20)
    ap.add_argument("--max-frames",type=int,default=0)
    ap.add_argument("--out",required=True)
    a=ap.parse_args()
    frames,recs,first_wh=load_bonn(a.stride,a.max_frames)
    n=len(frames)
    print(f"TrackA-runner: {n} strided frames stride={a.stride}",flush=True)
    K=np.array([[FX*128.0/first_wh[0],0,CX*128.0/first_wh[0]],[0,FY*128.0/first_wh[0],CY*128.0/first_wh[0]],[0,0,1]],float)
    tag=f"bonn_runner_stride{a.stride}"
    tmp=Path(tempfile.mkdtemp(prefix="bonn_runner_cache"))
    pth=tmp/f"{tag}_0.png"; Image.fromarray(frames[0].astype(np.uint8)).save(pth)
    view0=frontend.load_view(str(pth))
    pm0=build_place_map(str(pth),view_id=f"{tag}:0",object_id=tag,
                        descriptor_version="v1",view_input=view0)  # [Part 3] was "v2"
    geoms0=build_channel_geometries(pm0,str(pth),view_fields=view0.fields)
    stored=StoredObject(tag,(ViewGraph(pm0,geoms0),))
    results={}
    for causal in (False,True):
        runner=Stage1Runner([stored],llr_profile=harness_profile(),
                            focal_px=float(0.5*(K[0,0]+K[1,1])),
                            enable_stage2=True,enable_stage3=True)
        tracker=LKTracks()
        tracker.seed_from_graph(view0.graph.subgraph.anchor_of_node)
        grays=[_track_gray(f) for f in frames]
        pos_hist=[dict(tracker.pos)]; age_hist=[dict(tracker.age)]
        for tt in range(1,n):
            tracker.step(grays[tt-1],grays[tt])
            pos_hist.append(dict(tracker.pos)); age_hist.append(dict(tracker.age))
        per_frame=[]
        R_list=[r.R_wc for r in recs]; C_list=[r.C for r in recs]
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
                if isinstance(split_mode, str) and split_mode.startswith("abstain"): fg_ids = []  # [Z9.5 Bug A] abstain: honest unobservable ego, never fg = ~bg
            runner.step_frame(image=fr,prev_xy=prev_xy,cur_xy=cur_xy,bg_mask=bg_mask,tracked_ids=fg_ids,
                              view_id=f"tracked:{t}",object_id=tag,depths=None,prev_graph=None,fg_mask=None,
                              R_cam_part=R_list[t],c_cam=R_list[t]@(-C_list[t]),ref_dist=float(np.linalg.norm(C_list[t])),part_id="part")
            fl=runner.frame_log[-1] if runner.frame_log else {}
            per_frame.append({"t":t,"ego":fl.get("ego"),"tracked_map":bool(fl.get("tracked_map")),
                "resid_med_px":fl.get("residual_med_px"),"n_tracks":len(prev_xy) if t else 0,
                "n_fg":len(fg_ids),"n_bg":int(bg_mask.sum()) if len(bg_mask) else 0,"split_mode":split_mode})
        r=runner
        verdicts={}
        for e in r.stage2_log:
            if e.get("kind")=="rigidity":
                v=e.get("verdict"); verdicts[v]=verdicts.get(v,0)+1
        ego_counts={}
        for f in per_frame: e=f["ego"]; ego_counts[e]=ego_counts.get(e,0)+1
        results[f"causal={causal}"]={"n_frames":n,"per_frame":per_frame,
            "evidence_totals":r.totals(),"evidence_n":r.evidence.n_total,
            "reinit_reasons":list(r.reinit_reasons),
            "stage2":{"verdicts":verdicts,"splits":len(r.split_log),"parts":sorted(r._parts)},
            "stage3":{"scores":dict(r.stage3_scores),"log":r.stage3_log},
            "ego_counts":ego_counts,"causal":bool(causal)}
    out={"stride":a.stride,"n_frames":n,"first_wh":list(first_wh),"focal_px":float(0.5*(K[0,0]+K[1,1])),"runs":results}
    Path(a.out).write_text(json.dumps(out,indent=1,default=str))
    print("wrote",a.out,flush=True)
    for causal,res in results.items():
        print(f"=== {causal} ===",flush=True)
        print(" ego_counts:",res["ego_counts"],flush=True)
        print(" evidence:",res["evidence_totals"],"n=",res["evidence_n"],flush=True)
        print(" reinit:",res["reinit_reasons"],flush=True)
        print(" stage2:",res["stage2"],flush=True)
        print(" stage3:",res["stage3"]["scores"],[e["why"] for e in res["stage3"]["log"]],flush=True)

if __name__=="__main__":
    main()
