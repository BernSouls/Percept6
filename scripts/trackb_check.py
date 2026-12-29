"""Track B: SegTrack v2 masked-animal sanity check (monkeydog).

Fixes applied (no production edits):
  1. prev_graph=view0.graph if t==0 else None passed in ALL runner steps;
     assert runner._prev_graph is not None after t=0.
  2. Reports real tracked_map count, resid_med_px, fg_mask vs None comparison.
No production code touched; datasets untouched.
"""
from __future__ import annotations

import argparse, glob, json, sys, tempfile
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
from pc_eval_video import LKTracks, split_bg_fg, _border_textured, _track_gray, harness_profile


def load_frames(seq_dir,max_frames=0,stride=1):
    files=sorted(glob.glob(str(seq_dir/"*.*")))
    if stride>1: files=files[::stride]
    if max_frames: files=files[:max_frames]
    imgs=[np.asarray(Image.open(f).convert("RGB"),np.uint8) for f in files]
    return imgs,files

def load_gt_mask(gt_dir,idx,files,size):
    gt_files=sorted(glob.glob(str(gt_dir/"*.*")))
    if not gt_files: return None
    gf=gt_files[min(idx,len(gt_files)-1)]
    im=Image.open(gf).convert("L").resize((size[0],size[1]),Image.NEAREST)
    arr=np.asarray(im,np.uint8)
    return arr>0

def run_once(seq_dir,gt_dir,max_frames,stride,stage2,stage3,use_mask,tag):
    imgs,files=load_frames(Path(seq_dir),max_frames,stride)
    n=len(imgs); size=(imgs[0].shape[1],imgs[0].shape[0])
    tmp=Path(tempfile.mkdtemp(prefix=f"trackb_{tag}_"))
    pth0=tmp/f"{tag}_0.png"; Image.fromarray(imgs[0]).save(pth0)
    view0=frontend.load_view(str(pth0))
    pm0=build_place_map(str(pth0),view_id=f"{tag}:0",object_id=tag,
                        descriptor_version="v1",view_input=view0)  # [Part 3] was "v2"
    geoms0=build_channel_geometries(pm0,str(pth0),view_fields=view0.fields)
    stored=StoredObject(tag,(ViewGraph(pm0,geoms0),))
    runner=Stage1Runner([stored],llr_profile=harness_profile(),
                        enable_stage2=stage2,enable_stage3=stage3)
    tracker=LKTracks(); tracker.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    grays=[_track_gray(im) for im in imgs]
    pos_hist=[dict(tracker.pos)]; age_hist=[dict(tracker.age)]
    for tt in range(1,n):
        tracker.step(grays[tt-1],grays[tt]); pos_hist.append(dict(tracker.pos)); age_hist.append(dict(tracker.age))
    per_frame=[]
    for t in range(n):
        im=imgs[t]
        if t==0:
            prev_xy=cur_xy=np.zeros((0,2)); bg_mask=np.zeros(0,bool); fg_ids=[]; split_mode="init"; ages=[]
        else:
            pos=pos_hist[t]; prev_pos=pos_hist[t-1]
            ids=[i for i in pos.keys() if i in prev_pos]
            prev_xy=np.array([prev_pos[i] for i in ids],float).reshape(-1,2)
            cur_xy=np.array([pos[i] for i in ids],float).reshape(-1,2)
            ages=[age_hist[t].get(i,0) for i in ids]
            wh=size
            _bt,_bstd=_border_textured(grays[t])
            if len(ids):
                bg_mask,split_mode=split_bg_fg(prev_xy,cur_xy,ages,wh,bg_disp_px=1.0,seed=t,border_textured=_bt,return_mode=True)
            else:
                bg_mask=np.zeros(0,bool); split_mode="empty"
            fg_ids=[i for i,b in zip(ids,bg_mask) if not b]
            if isinstance(split_mode, str) and split_mode.startswith("abstain"): fg_ids = []  # [Z9.5 Bug A] abstain: honest unobservable ego, never fg = ~bg
        fg_mask=None; fg_frac=None
        if use_mask:
            m=load_gt_mask(Path(gt_dir),t,files,size)
            if m is not None:
                fg_mask=m; fg_frac=float(m.mean())
        runner.step_frame(image=im,prev_xy=prev_xy,cur_xy=cur_xy,bg_mask=bg_mask,tracked_ids=fg_ids,
                          view_id=f"tracked:{t}",object_id=tag,depths=None,prev_graph=(view0.graph if t==0 else None),
                          fg_mask=fg_mask,R_cam_part=None,c_cam=None,ref_dist=None,part_id="part")
        if t==0:
            assert runner._prev_graph is not None, "_prev_graph not set after t=0"
        fl=runner.frame_log[-1] if runner.frame_log else {}
        per_frame.append({"t":t,"ego":fl.get("ego"),"tracked_map":bool(fl.get("tracked_map")),
            "resid_med_px":fl.get("residual_med_px"),"n_tracks":len(prev_xy) if t else 0,
            "n_fg":len(fg_ids),"n_bg":int(bg_mask.sum()) if len(bg_mask) else 0,
            "split_mode":split_mode,"mask_used":fg_mask is not None,"fg_frac":fg_frac})
    r=runner
    verdicts={}
    for e in r.stage2_log:
        if e.get("kind")=="rigidity":
            v=e.get("verdict"); verdicts[v]=verdicts.get(v,0)+1
    ego_counts={}
    for f in per_frame: e=f["ego"]; ego_counts[e]=ego_counts.get(e,0)+1
    # [Build X] Fix #2 verification: capture refreshed map view_id and
    # STRUCTURE v2 readouts to confirm fg_mask is preserved and view_id
    # advances (masked vs unmasked STRUCTURE v2 should now differ).
    final_view_id=None; structure_sig=None
    try:
        cm=r.current_map
        if cm is not None:
            final_view_id=getattr(cm,"view_id",None)
            structure_sig=[list(getattr(ro,"structure",())) for ro in cm.readouts]
    except Exception:
        pass
    return {"tag":tag,"n_frames":n,"size":list(size),"mask":use_mask,
        "per_frame":per_frame,"evidence_totals":r.totals(),"evidence_n":r.evidence.n_total,
        "reinit_reasons":list(r.reinit_reasons),
        "stage2":{"verdicts":verdicts,"splits":len(r.split_log),"parts":sorted(r._parts)},
        "stage3":{"scores":dict(r.stage3_scores),"log":r.stage3_log},
        "ego_counts":ego_counts,"causal":None,
        "final_view_id":final_view_id,
        "structure_sig":structure_sig,
        "n_places_final": (len(cm.places) if (cm:=getattr(r,"current_map",None)) is not None else None)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seq-dir",required=True)
    ap.add_argument("--gt-dir",required=True)
    ap.add_argument("--max-frames",type=int,default=0)
    ap.add_argument("--stride",type=int,default=1)
    ap.add_argument("--stage2",action="store_true")
    ap.add_argument("--stage3",action="store_true")
    ap.add_argument("--out",required=True)
    a=ap.parse_args()
    import glob as gmod
    files=sorted(gmod.glob(str(Path(a.seq_dir)/"*.*")))
    if a.stride>1: files=files[::a.stride]
    if a.max_frames: files=files[:a.max_frames]
    n=len(files)
    # mask stats frame 0
    m0=None
    gt_files=sorted(gmod.glob(str(Path(a.gt_dir)/"*.*")))
    if gt_files:
        size0=(Image.open(files[0]).size[0],Image.open(files[0]).size[1])
        im=Image.open(gt_files[0]).convert("L").resize((size0[0],size0[1]),Image.NEAREST)
        arr=np.asarray(im,np.uint8); m0=arr>0
        vals,cnt=np.unique(m0,return_counts=True)
        ys,xs=np.where(m0); bbox=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())] if len(ys) else None
        print(f"TrackB: {Path(a.seq_dir).name} {n} frames {size0} mask frame0 unique={list(zip(vals.tolist(),cnt.tolist()))} frac>0={float((m0>0).mean()):.4f} bbox={bbox}",flush=True)
    res_masked=run_once(a.seq_dir,a.gt_dir,a.max_frames,a.stride,a.stage2,a.stage3,True,"masked")
    res_unmasked=run_once(a.seq_dir,a.gt_dir,a.max_frames,a.stride,a.stage2,a.stage3,False,"unmasked")
    out={"tag":Path(a.seq_dir).name,"n_frames":n,"size":[Image.open(files[0]).size[0],Image.open(files[0]).size[1]],
         "masked":res_masked,"unmasked":res_unmasked}
    Path(a.out).write_text(json.dumps(out,indent=1,default=str))
    print("wrote",a.out,flush=True)
    res_masked_dict=res_masked; res_unmasked_dict=res_unmasked
    for label,res in (("MASKED",res_masked_dict),("UNMASKED",res_unmasked_dict)):
        print(f"=== {label} ===",flush=True)
        print(" ego_counts:",res["ego_counts"],flush=True)
        print(" evidence:",res["evidence_totals"],"n=",res["evidence_n"],flush=True)
        print(" reinit:",res["reinit_reasons"],flush=True)
        print(" stage2:",res["stage2"],flush=True)
        print(" stage3:",res["stage3"]["scores"],[e["why"] for e in res["stage3"]["log"]],flush=True)
        print(" tracked_map frames:",sum(1 for f in res["per_frame"] if f["tracked_map"]),"/",res["n_frames"],flush=True)
        print(" resid all None:",all(f["resid_med_px"] is None for f in res["per_frame"]),flush=True)
        print(" n_tracks:",[f["n_tracks"] for f in res["per_frame"]],flush=True)
        print(" n_fg:",[f["n_fg"] for f in res["per_frame"]],flush=True)
        print(" n_bg:",[f["n_bg"] for f in res["per_frame"]],flush=True)
        print(" final_view_id:",res.get("final_view_id"),flush=True)
        print(" n_places_final:",res.get("n_places_final"),flush=True)
        ss=res.get("structure_sig")
        print(" structure_sig (first 3 places, len=%s):"% (len(ss) if ss else 0),
              [tuple(round(v,4) for v in s[:4]) for s in (ss[:3] if ss else [])],flush=True)
    # [Build X] Fix #2 comparison: masked vs unmasked STRUCTURE v2
    sm=res_masked_dict.get("structure_sig"); su=res_unmasked_dict.get("structure_sig")
    vm=res_masked_dict.get("final_view_id"); vu=res_unmasked_dict.get("final_view_id")
    struct_differs = (sm is not None and su is not None and sm!=su)
    print("\n=== Fix #2 (_refresh_2d preserves fg_mask + advances view_id) ===",flush=True)
    print(" masked view_id  :",vm,flush=True)
    print(" unmasked view_id:",vu,flush=True)
    print(" view_id advanced (masked!=unmasked):",vm!=vu,flush=True)
    print(" STRUCTURE v2 differs (masked vs unmasked):",struct_differs,flush=True)
    if struct_differs and sm and su:
        print("  masked  place0 structure[:4]:",[round(v,4) for v in sm[0][:4]],flush=True)
        print("  unmasked place0 structure[:4]:",[round(v,4) for v in su[0][:4]],flush=True)

if __name__=="__main__":
    main()
