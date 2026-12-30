### `scripts/trackb_check.py:1-187`

```python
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

```

### `scripts/trackb_unmasked.py:1-154`

```python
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
    return {"tag":tag,"n_frames":n,"size":list(size),"mask":use_mask,
        "per_frame":per_frame,"evidence_totals":r.totals(),"evidence_n":r.evidence.n_total,
        "reinit_reasons":list(r.reinit_reasons),
        "stage2":{"verdicts":verdicts,"splits":len(r.split_log),"parts":sorted(r._parts)},
        "stage3":{"scores":dict(r.stage3_scores),"log":r.stage3_log},
        "ego_counts":ego_counts,"causal":None}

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
    res_unmasked=run_once(a.seq_dir,a.gt_dir,a.max_frames,a.stride,a.stage2,a.stage3,False,"unmasked")
    out={"tag":Path(a.seq_dir).name,"n_frames":n,"size":[Image.open(files[0]).size[0],Image.open(files[0]).size[1]],
         "unmasked":res_unmasked}
    Path(a.out).write_text(json.dumps(out,indent=1,default=str))
    print("wrote",a.out,flush=True)
    for label,res in (("MASKED",res_masked),("UNMASKED",res_unmasked)):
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

if __name__=="__main__":
    main()

```

### `scripts/z9_grower_ablation.py:1-201`

```python
"""[Build Z9 Part 4] competing-label grower ablation (offline).

Compares the production grower (`p6ext/figure.py` build_figure,
masks taken from LIVE Part 3 traces) against GrabCut graph-cut
labelling seeded with the SAME real kept seed points the grower
received (trace `seed_info.seed_points`, rasterized identically
with radius 2).  Sure-bg for GrabCut: 4px frame border + pixels
>45px from every fg seed (no production prob map used -- no
leakage).  Oracle-seed GrabCut (points sampled inside the
corrected GT mask) is diagnostic only.

Primary rows are LIVE real seeds, unprompted and prompted kept
apart.  Production grower replacement requires a clear win on
real seeds across cat1/cat5 without hurting cat3*/white*; this
script only measures.  Outputs grower_ablation.json + overlay
sheets under docs/verification/xray_z9/.
"""
import json, os, pickle, sys
sys.path.insert(0, '/home/user/Percept6')
sys.path.insert(0, '/home/user/Percept6/scripts')
import cv2
cv2.setNumThreads(1)
import numpy as np
from inspect_channels import load_frames
from p6ext.figure import seeds_from_points

PATHS = {'cat1': 'cat1.mov', 'cat5': 'cat5.mov', 'cat3': 'cat3.mov',
         'white': 'zds_32c2f85789855cc883a8483279c75f99.mp4'}
GT_T = {'cat1': [26, 40, 48, 52, 53, 54, 56, 58],
        'cat5': [51, 100, 150, 180, 210, 236, 239, 244],
        'cat3': [50, 100], 'white': [60, 115]}
OUT = '/home/user/Percept6/docs/verification/xray_z9/grower_ablation'
os.makedirs(OUT, exist_ok=True)


def iou(a, b):
    u = a | b
    return float((a & b).sum() / u.sum()) if u.any() else 0.0


def grabcut(img_rgb, fg_seed_mask):
    h, w = fg_seed_mask.shape
    mask = np.full((h, w), cv2.GC_PR_FGD, np.uint8)
    # sure bg: border band + far from every fg seed
    dist = cv2.distanceTransform((~fg_seed_mask).astype(np.uint8),
                                 cv2.DIST_L2, 5)
    bg = dist > 45.0
    bg[:4, :] = bg[-4:, :] = True
    bg[:, :4] = bg[:, -4:] = True
    bg &= ~fg_seed_mask
    mask[bg] = cv2.GC_BGD
    mask[fg_seed_mask] = cv2.GC_FGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.grabCut(img_bgr, mask, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    return (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)


def oracle_seeds(gt, n):
    # deterministic interior points: stride over GT pixels whose
    # distance-to-background >= 3
    dist_in = cv2.distanceTransform(gt.astype(np.uint8), cv2.DIST_L2, 5)
    ys, xs = np.nonzero(gt & (dist_in >= 3.0))
    if len(ys) == 0:
        ys, xs = np.nonzero(gt)
    if len(ys) == 0:
        return np.zeros(gt.shape, bool)
    step = max(1, len(ys) // max(1, n))
    pts = list(zip(xs[::step].tolist(), ys[::step].tolist()))
    return seeds_from_points(pts, gt.shape, radius=2)


def sheet(tag, regime, t, img, gt, prod, gc):
    h, w = gt.shape

    def outline(base, m, color):
        cnts, _ = cv2.findContours(m.astype(np.uint8),
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(base, cnts, -1, color, 1)
        return base

    panels = []
    for name, m, col in (('GT', gt, (0, 255, 255)),
                         ('prod', prod, (0, 0, 255)),
                         ('grabcut', gc, (255, 0, 255))):
        p = cv2.cvtColor(img, cv2.COLOR_RGB2BGR).copy()
        if m is not None and m.any():
            p = outline(p, m, col)
        cv2.putText(p, f'{name} {t}', (4, 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        panels.append(p)
    out = np.hstack(panels)
    path = f'{OUT}/{tag}_{regime}_t{t:04d}_sheet.png'
    cv2.imwrite(path, out)
    return path


def lab_overlap(tag, frames):
    """Experiment (a) revisit under corrected masks (cat1/cat5)."""
    rows = []
    for t in GT_T[tag]:
        gt = cv2.imread(f'/home/user/Percept6/docs/verification/iou_masks/'
                        f'{tag}/t{t:04d}.png', cv2.IMREAD_GRAYSCALE) > 127
        lab = cv2.cvtColor(frames[t], cv2.COLOR_RGB2Lab).astype(float)
        # OpenCV Lab: L scaled 0-255; rescale L to 0-100 for comparability
        lab[..., 0] *= 100.0 / 255.0
        dil = cv2.dilate(gt.astype(np.uint8),
                         np.ones((31, 31), np.uint8)) > 0
        ring = dil & ~gt
        cat_px = lab[gt]
        ring_px = lab[ring]
        proto_cat = np.median(cat_px, axis=0)
        proto_ring = np.median(ring_px, axis=0)
        d_cat_self = np.linalg.norm(cat_px - proto_cat, axis=1)
        d_ring_to_cat = np.linalg.norm(ring_px - proto_cat, axis=1)
        rows.append({
            't': t,
            'proto_separation': float(np.linalg.norm(proto_cat - proto_ring)),
            'cat_within_22_of_catproto': float((d_cat_self <= 22).mean()),
            'cat_within_34_of_catproto': float((d_cat_self <= 34).mean()),
            'ring_within_22_of_catproto': float((d_ring_to_cat <= 22).mean()),
            'ring_within_34_of_catproto': float((d_ring_to_cat <= 34).mean()),
            'cat_self_spread_p90': float(np.percentile(d_cat_self, 90)),
        })
    return rows


def main():
    results = {'method': 'grabCut(5 iters), sure-fg = production kept '
                         'seeds (r=2), sure-bg = border band + >45px '
                         'from seeds; oracle diagnostic only',
               'lab_overlap_revisit': {}, 'runs': {}}
    frames_cache = {}
    for tag in ('cat1', 'cat5', 'cat3', 'white'):
        frames_cache[tag] = load_frames(PATHS[tag], stride=1, width=128)
    for tag in ('cat1', 'cat5'):
        results['lab_overlap_revisit'][tag] = lab_overlap(tag, frames_cache[tag])
    for tag in ('cat1', 'cat5', 'cat3', 'white'):
        frames = frames_cache[tag]
        for regime, pkl in (('unprompted', f'/tmp/z9_traces/z9_trace_{tag}.pkl'),
                            ('prompted', f'/tmp/z9_traces/prompted_trace_{tag}.pkl')):
            if not os.path.exists(pkl):
                continue
            d = pickle.load(open(pkl, 'rb'))
            rows = []
            for t in GT_T[tag]:
                gt = cv2.imread(f'/home/user/Percept6/docs/verification/'
                                f'iou_masks/{tag}/t{t:04d}.png',
                                cv2.IMREAD_GRAYSCALE) > 127
                fig = (d.get('figures') or {}).get(t) or {}
                prod = fig.get('mask')
                prod = np.asarray(prod, bool) if prod is not None else None
                si = fig.get('seed_info') or {}
                kept = si.get('seed_points') or []
                row = {'t': t, 'n_kept_seeds': int(len(kept)),
                       'prod_status': ('popped' if prod is not None and prod.any()
                                       else 'abstain')}
                row['prod_iou'] = iou(prod, gt) if prod is not None else 0.0
                gc_iou = None
                gc_mask = None
                if len(kept):
                    smask = seeds_from_points(
                        [(float(x), float(y)) for x, y in kept],
                        gt.shape, radius=2)
                    gc_mask = grabcut(frames[t], smask)
                    gc_iou = iou(gc_mask, gt)
                row['grabcut_real_iou'] = gc_iou
                # oracle diagnostic (same seed count budget)
                omask = oracle_seeds(gt, max(1, len(kept)))
                if omask.any():
                    row['grabcut_oracle_iou'] = iou(grabcut(frames[t], omask), gt)
                else:
                    row['grabcut_oracle_iou'] = None
                rows.append(row)
                if tag in ('cat1', 'cat5') and gc_mask is not None:
                    sheet(tag, regime, t, frames[t], gt,
                          prod if prod is not None else np.zeros_like(gt),
                          gc_mask)
            def agg(key):
                vals = [r[key] for r in rows if r.get(key) is not None]
                return (float(np.mean(vals)) if vals else None, len(vals))
            key = f'{tag}:{regime}'
            results['runs'][key] = {
                'rows': rows,
                'prod_all': agg('prod_iou'),
                'grabcut_real_all': agg('grabcut_real_iou'),
                'grabcut_oracle_all': agg('grabcut_oracle_iou'),
            }
            print(key, 'prod', results['runs'][key]['prod_all'],
                  'gc_real', results['runs'][key]['grabcut_real_all'],
                  'gc_oracle', results['runs'][key]['grabcut_oracle_all'],
                  flush=True)
    out_path = '/home/user/Percept6/docs/verification/xray_z9/grower_ablation.json'
    json.dump(results, open(out_path, 'w'), indent=1, default=float)
    print('wrote', out_path)


if __name__ == '__main__':
    main()

```

### `matching/m70/__init__.py:3-3` — const `CHANNELS`

```python
CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
```

### `matching/m70/calibration.py:251-382` — def `fit_evidence`

```python
def fit_evidence(values: Sequence[float], labels: Sequence[bool],
                 objs_a: Sequence[str], objs_b: Sequence[str],
                 channel: str, relation: str, *,
                 alpha: Optional[float] = None,
                 shrink: Optional[float] = None,
                 max_abs_llr: Optional[float] = None,
                 root: Optional[Path] = None) -> LLRCurve:
    """Fit one monotone LLR curve on fit32 values (P0-1 + P0-2).

    CURVE-LEVEL zero-signal guard: no positive pairs, no negative pairs,
    or < MIN_SUPPORT distinct objects overall -> exact neutral curve.
    Otherwise quantile bins; EVERY bin (including pure tails) gets a
    Jeffreys-smoothed log-odds; knots shrink by the bin's total distinct
    objects and PAVA is weighted by pair counts (n_same + n_cross).
    ``support`` = min(per-class distinct objects), audit-only.

    [Build K / L2-fix; Part 4] smoothing is the SOLE path: ``alpha``
    pseudo-count replacing ALPHA, ``shrink`` replacing SHRINK,
    ``max_abs_llr`` hard bound on |LLR| (applied after PAVA; clipping
    preserves monotonicity), and one monotone-preserving 3-tap
    ([0.25, 0.5, 0.25]) smoothing pass over the PAVA knots so a
    pure-tail jump ramps over neighbouring bins instead of stepping
    at a single knot.  (The ``smooth_knots`` opt-in is deleted.)
    """
    vals = np.asarray(values, dtype=np.float64)
    labs = np.asarray(labels, dtype=bool)
    #: [Audit] drop non-finite evidence rows (aligned across vals /
    #: labs / objs_a / objs_b) BEFORE the empty/single-class guard and
    #: the length assert, so a NaN/inf pair can neither poison the
    #: quantile bins nor masquerade as a class by itself.
    _keep = np.isfinite(vals)
    if not _keep.all():
        vals = vals[_keep]
        labs = labs[_keep]
        objs_a = [o for o, _k in zip(objs_a, _keep) if _k]
        objs_b = [o for o, _k in zip(objs_b, _keep) if _k]
    if vals.size == 0 or not np.any(labs) or not np.any(~labs):
        return LLRCurve.neutral(channel, relation)
    assert len(objs_a) == len(objs_b) == vals.size
    #: [P0-1 curve-level] too few distinct objects overall -> no evidence
    if len(set(objs_a) | set(objs_b)) < MIN_SUPPORT:
        return LLRCurve.neutral(channel, relation)

    #: quantile edges on the pooled fit values (deduped, rounded -- M15);
    #: [Part 2A1] FIT_NBINS levels warped toward 1 for tail resolution
    _u = np.linspace(0.0, 1.0, FIT_NBINS + 1)
    _levels = 1.0 - (1.0 - _u) ** 1.5
    q = np.quantile(vals, _levels)
    edges = np.unique(np.round(q, 10))
    if edges.size < 3:
        return LLRCurve.neutral(channel, relation)
    k = edges.size - 1

    n_same = np.zeros(k, dtype=np.int64)
    n_cross = np.zeros(k, dtype=np.int64)
    sup = np.zeros(k, dtype=np.int64)
    tot = np.zeros(k, dtype=np.int64)
    for b in range(k):
        lo, hi = float(edges[b]), float(edges[b + 1])
        #: outer bins are open-ended so M15's edge rounding can never drop
        #: the min/max value out of every bin (counts must sum to n)
        if k == 1:
            mask = np.ones(vals.size, dtype=bool)
        elif b == 0:
            mask = vals < hi
        elif b == k - 1:
            mask = vals >= lo
        else:
            mask = (vals >= lo) & (vals < hi)
        s_idx = np.flatnonzero(mask & labs)
        c_idx = np.flatnonzero(mask & ~labs)
        n_same[b] = s_idx.size
        n_cross[b] = c_idx.size
        #: [P0-1 audit] distinct objects per class (both endpoints count)
        s_objs = {objs_a[i] for i in s_idx} | {objs_b[i] for i in s_idx}
        c_objs = {objs_a[i] for i in c_idx} | {objs_b[i] for i in c_idx}
        sup[b] = min(len(s_objs), len(c_objs))
        #: [P0-2] TOTAL distinct objects in the bin -- the shrink weight
        tot[b] = len(s_objs | c_objs)

    a_s = ALPHA if alpha is None else float(alpha)
    s_k = SHRINK if shrink is None else float(shrink)
    if not (math.isfinite(a_s) and a_s > 0.0):
        raise ValueError("alpha must be finite > 0, got %r" % (alpha,))
    if not (math.isfinite(s_k) and s_k >= 0.0):
        raise ValueError("shrink must be finite >= 0, got %r" % (shrink,))
    cap = None
    if max_abs_llr is not None:
        cap = float(max_abs_llr)
        if not (math.isfinite(cap) and cap >= 0.0):
            raise ValueError("max_abs_llr must be finite >= 0, got %r"
                             % (max_abs_llr,))
    n_s = int(n_same.sum())
    n_c = int(n_cross.sum())
    raw = np.zeros(k, dtype=np.float64)
    w = np.zeros(k, dtype=np.float64)
    for b in range(k):
        #: [bugfix] Jeffreys-smoothed log-odds for EVERY bin, pure tails
        #: included (the old `continue` wiped exactly the most
        #: discriminative bins and their evidence)
        raw[b] = (math.log((n_same[b] + a_s) / (n_s + a_s * k))
                  - math.log((n_cross[b] + a_s) / (n_c + a_s * k)))
        #: PAVA weight = pair counts: empty/sparse knots never distort
        #: well-supported neighbours
        w[b] = float(n_same[b] + n_cross[b])
    #: [P0-2] shrink by TOTAL bin distinct objects BEFORE the isotonic fit
    #: (so PAVA's output stays non-decreasing; min(same,cross) here would
    #: zero every pure-tail bin -- the Phase-B floor bug)
    shrunk = [raw[b] * (tot[b] / (tot[b] + s_k)) for b in range(k)]
    llr_list = _pava_non_decreasing(shrunk, w)
    if len(llr_list) >= 3:  # [Part 4] knot smoothing sole path
        #: [Build K] 3-tap smoothing of a non-decreasing sequence stays
        #: non-decreasing (each output difference is a non-negative
        #: combination of input differences) while spreading a tail
        #: jump over the neighbouring knots.
        sm = list(llr_list)
        sm[0] = 0.75 * llr_list[0] + 0.25 * llr_list[1]
        sm[-1] = 0.25 * llr_list[-2] + 0.75 * llr_list[-1]
        for i in range(1, len(llr_list) - 1):
            sm[i] = (0.25 * llr_list[i - 1] + 0.5 * llr_list[i]
                     + 0.25 * llr_list[i + 1])
        llr_list = sm
    if cap is not None:
        llr_list = [min(cap, max(-cap, float(x))) for x in llr_list]
    llr = tuple(float(x) for x in llr_list)
    return LLRCurve(channel=channel, relation=relation,
                    edges=tuple(float(x) for x in edges),
                    llr=llr,
                    support=tuple(int(x) for x in sup),
                    n_same=tuple(int(x) for x in n_same),
                    n_cross=tuple(int(x) for x in n_cross),
                    chance=0.0)
```

### `matching/m70/camera_adapter.py:139-353` — class `CameraTable`

```python
class CameraTable:
    """Mapping of opaque ``view_id`` strings to :class:`CameraPose`."""

    def __init__(self, poses: Iterable[CameraPose] = ()):
        self._poses: Dict[str, CameraPose] = {}
        for p in poses:
            if not isinstance(p, CameraPose):
                raise ValueError("CameraTable entries must be CameraPose")
            if p.view_id in self._poses:
                raise ValueError("duplicate view_id %r" % (p.view_id,))
            self._poses[p.view_id] = p

    # -- mapping protocol -------------------------------------------------
    def __getitem__(self, view_id: str) -> CameraPose:
        return self._poses[view_id]

    def __contains__(self, view_id: str) -> bool:
        return view_id in self._poses

    def __iter__(self):
        return iter(self._poses)

    def __len__(self) -> int:
        return len(self._poses)

    def keys(self):
        return self._poses.keys()

    def items(self):
        return self._poses.items()

    def values(self):
        return self._poses.values()

    def get(self, view_id: str, default=None):
        return self._poses.get(view_id, default)

    @property
    def view_ids(self) -> List[str]:
        return sorted(self._poses.keys())

    def __repr__(self):
        return "CameraTable(%d views)" % len(self._poses)

    # -- loaders ------------------------------------------------------------
    @classmethod
    def from_colmap_txt(cls, images_path, cameras_path=None) -> "CameraTable":
        """Parse COLMAP sparse text format.

        ``images.txt``: ``#`` comment lines, then per image TWO lines:
        line 1 ``IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME`` and
        line 2 the 2D point observations (skipped here).  The
        quaternion/translation map world -> camera
        (``x_cam = R x_world + t``); the centre is ``C = -R^T t``.

        ``cameras.txt`` (optional): ``CAMERA_ID MODEL WIDTH HEIGHT
        PARAMS...`` -- intrinsics are attached to poses by camera id.
        Malformed headers, non-finite quaternions/translations and
        improper rotations raise ValueError.
        """
        intrinsics_by_cam: Dict[str, dict] = {}
        if cameras_path is not None:
            for line in Path(cameras_path).read_text("utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                tok = line.split()
                if len(tok) < 4:
                    raise ValueError("malformed cameras.txt line: %r" % line)
                cam_id, model = tok[0], tok[1]
                try:
                    width, height = int(tok[2]), int(tok[3])
                    params = [float(x) for x in tok[4:]]
                except ValueError as exc:
                    raise ValueError(
                        "malformed cameras.txt line: %r" % line) from exc
                if not all(math.isfinite(x) for x in params):
                    raise ValueError("non-finite camera params: %r" % line)
                intrinsics_by_cam[cam_id] = dict(
                    model=model, width=width, height=height, params=params)
        poses = []
        lines = Path(images_path).read_text("utf-8").splitlines()
        #: [Build O] explicit 2-line record state machine: a header
        #: line (IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME, >= 10
        #: tokens) is followed by exactly one 2D-points line (possibly
        #: blank).  The old int(tok[0]) heuristic misread long numeric
        #: points lines as headers and dropped images following a
        #: blank points line.
        expect_points = False
        for raw in lines:
            line = raw.strip()
            if line.startswith("#"):
                continue
            if expect_points:
                expect_points = False
                continue  # the 2D-points line (any content, incl. blank)
            if not line:
                continue  # blank separator before a header
            tok = line.split()
            if len(tok) < 10:
                raise ValueError("malformed images.txt header: %r" % line)
            try:
                int(tok[0])
                qw, qx, qy, qz = (float(tok[k]) for k in (1, 2, 3, 4))
                tx, ty, tz = (float(tok[k]) for k in (5, 6, 7))
            except ValueError as exc:
                raise ValueError(
                    "malformed images.txt header: %r" % line) from exc
            cam_id, name = tok[8], tok[9]
            if not all(math.isfinite(v)
                       for v in (qw, qx, qy, qz, tx, ty, tz)):
                raise ValueError("non-finite pose in images.txt: %r" % line)
            R = quaternion_to_R(qw, qx, qy, qz)
            t = np.array([tx, ty, tz], dtype=np.float64)
            centre = tuple(float(x) for x in (-(R.T @ t)))
            poses.append(CameraPose(
                view_id=name, R=tuple(map(tuple, R)), centre=centre,
                intrinsics=intrinsics_by_cam.get(cam_id)))
            expect_points = True
        if expect_points:
            raise ValueError(
                "images.txt ends after a header without its "
                "2D-points line: %r" % (lines[-1].strip(),))
        if not poses:
            raise ValueError("no images parsed from %s" % (images_path,))
        return cls(poses)

    @classmethod
    def from_co3d_annotations(cls, records_or_path, *,
                              convention: str = "colmap"
                              ) -> "CameraTable":
        """Parse CO3D annotations into a CameraTable.

        Accepted inputs: a path (``.json`` / ``.jsonl`` / ``.jgz``
        gzipped JSON), or a Python iterable of record dicts.  Records
        may be CO3D category documents (``{"frames": [...]}``) or flat
        per-frame dicts.  Per frame we read:

        - view id: ``view_id``, else ``image.path``, else
          ``image_name``/``image_id``;
        - rotation: ``viewpoint.R`` / ``viewpoint.camera_R`` /
          top-level ``camera_R`` / ``R`` (3x3 nested or flat-9);
        - translation: ``viewpoint.T`` / ``viewpoint.camera_t`` /
          top-level ``camera_t`` / ``T``;
        - intrinsics (optional): ``focal_length`` and
          ``principal_point`` as scalars or ``[fx, fy]`` / ``[px, py]``
          pairs (finite positive values required).

        CONVENTIONS (explicit, ``convention=`` parameter):

        - ``"colmap"`` (default): ``(R, T)`` is OpenCV/COLMAP
          world-to-camera, ``x_cam = R @ x_world + T`` (+x right,
          +y down, +z forward).  ``R_cv = R``, ``t_cv = T``,
          centre ``C = -R^T T``.
        - ``"pytorch3d"``: real CO3D v1/v2 annotations use the
          PyTorch3D convention ``X_cam = X_world @ R_p3d + T``
          (row-vector form; camera axes +x LEFT, +y UP, +z forward).
          With the proper rotation ``D = diag(-1, -1, 1)`` mapping
          p3d axes to OpenCV axes, ``R_cv = D @ R_p3d^T``,
          ``t_cv = D @ T``, centre ``C = -R_cv^T t_cv = -R_p3d @ T``.
          Use this for raw CO3D files.

        Either way the stored pose is OpenCV world-to-camera with
        det(R) = +1 validated.  Unknown conventions, missing keys,
        non-finite values and improper rotations raise ValueError.
        The unit tests pin both orientations by projecting known
        world points.
        """
        if convention not in ("colmap", "pytorch3d"):
            raise ValueError(
                "convention must be 'colmap' or 'pytorch3d' (got %r)"
                % (convention,))
        records = _co3d_records(records_or_path)
        poses = []
        for rec in records:
            if not isinstance(rec, Mapping):
                raise ValueError("CO3D record must be a mapping: %r"
                                 % (type(rec),))
            vid = (rec.get("view_id") or _dig(rec, "image", "path")
                   or rec.get("image_name") or rec.get("image_id"))
            if vid is None or str(vid) == "":
                raise ValueError("CO3D record missing view id: %r"
                                 % (sorted(rec.keys()),))
            vp = rec.get("viewpoint") or {}
            #: explicit None checks (never `or`): R/T may be np.ndarray
            #: values whose truthiness is ambiguous [Build N].
            Rraw = _first_present(vp, ("R", "camera_R"))
            if Rraw is None:
                Rraw = _first_present(rec, ("camera_R", "R"))
            Traw = _first_present(vp, ("T", "camera_t"))
            if Traw is None:
                Traw = _first_present(rec, ("camera_t", "T"))
            if Rraw is None or Traw is None:
                raise ValueError(
                    "CO3D record %r missing R/T (viewpoint.R/camera_R, "
                    "viewpoint.T/camera_t)" % (vid,))
            R_in = _as_rotation_3x3(Rraw, vid)
            t_in = np.asarray(Traw, dtype=np.float64)
            if t_in.shape != (3,) or not np.isfinite(t_in).all():
                raise ValueError("CO3D translation for %r must be 3 "
                                 "finite numbers" % (vid,))
            if convention == "pytorch3d":
                D = np.diag([-1.0, -1.0, 1.0])
                R = validate_rotation(D @ R_in.T)
                t = D @ t_in
            else:
                R, t = R_in, t_in
            centre = tuple(float(x) for x in (-(R.T @ t)))
            intr = _parse_co3d_intrinsics(vp, rec, vid)
            poses.append(CameraPose(
                view_id=str(vid), R=tuple(map(tuple, R)),
                centre=centre, intrinsics=intr))
        if not poses:
            raise ValueError("no CO3D frames parsed")
        return cls(poses)
```

### `matching/m70/camera_adapter.py:482-541` — def `build_frame_graph`

```python
def build_frame_graph(table: CameraTable, *, sin_min: float = 0.2,
                      sin_max: float = 0.6, max_neighbors=None
                      ) -> Dict[str, List[str]]:
    """Parallax-band neighbor graph (replaces ``CHAIN_SEGMENT``).

    For each ordered view pair (a, b): relative rotation
    ``R_b @ R_a^T`` with angle theta, and optical-axis angle phi
    between the cameras' world-frame z axes.  The edge a->b is kept
    when ALL of: ``theta <= 90deg``, the optical axes share a
    hemisphere (``dot(Ra[2], Rb[2]) > 0``),
    ``sin_min <= sin(theta) <= sin_max``, and
    ``sin(phi) >= sin_min``.  The angle cap + hemisphere clause are
    essential [Build N]: sin(150deg) = 0.5 lies inside the band, so
    a sin-only test admits 150-degree flips and opposite-hemisphere
    axis pairs.  The axis clause rejects roll-only pairs (pure
    rotation about the optical axis: theta can sit in-band while
    parallax is exactly zero) and duplicate views (theta = 0).

    Neighbors are sorted deterministically -- closest sin(theta) to
    the band midpoint first, ties by view_id -- and optionally
    truncated to ``max_neighbors``.  Every view appears as a key
    (possibly with an empty neighbor list).
    """
    if not (math.isfinite(sin_min) and math.isfinite(sin_max)
            and 0.0 <= sin_min <= sin_max <= 1.0):
        raise ValueError("require 0 <= sin_min <= sin_max <= 1 finite")
    if max_neighbors is not None and (not isinstance(max_neighbors, int)
                                      or max_neighbors < 0):
        raise ValueError("max_neighbors must be a non-negative int or None")
    mid = 0.5 * (sin_min + sin_max)
    ids = table.view_ids
    graph: Dict[str, List[str]] = {}
    for a in ids:
        Ra = table[a].R_array
        scored = []
        for b in ids:
            if b == a:
                continue
            Rb = table[b].R_array
            rel = Rb @ Ra.T
            theta = rotation_angle(rel)
            s_rel = math.sin(theta)
            axis_sin = float(np.linalg.norm(
                np.cross(Ra[2], Rb[2])))
            #: [Build N] sin alone is NOT enough: sin(150deg) = 0.5 sits
            #: inside the band, so cap the angle at <= 90deg and require
            #: the optical axes to share a hemisphere (dot > 0).  This
            #: rejects 150deg flips and opposite-hemisphere axis pairs
            #: (phi ~ 150deg, axis_sin = 0.5) that sin(theta) admits.
            if (theta <= math.pi / 2.0
                    and float(np.dot(Ra[2], Rb[2])) > 0.0
                    and sin_min <= s_rel <= sin_max
                    and axis_sin >= sin_min):
                scored.append((abs(s_rel - mid), b))
        scored.sort(key=lambda kv: (kv[0], kv[1]))
        nbrs = [b for _d, b in scored]
        if max_neighbors is not None:
            nbrs = nbrs[:max_neighbors]
        graph[a] = nbrs
    return graph
```

### `matching/m70/camera_adapter.py:439-479` — def `normalize_scale`

```python
def normalize_scale(table: CameraTable, *, pin_depths=None
                    ) -> Tuple[CameraTable, float]:
    """Divide camera centres by a robust per-sequence scale.

    Scale source (in order): the median of positive finite
    ``pin_depths`` when supplied, else the median distance of camera
    centres from their centroid.  Returns ``(new_table, scale)`` where
    every centre is ``C / scale`` (translations scale identically,
    ``t' = t / scale``).  Raises ValueError on non-finite/non-positive
    scale or when no centres are available -- a silent wrong scale is
    worse than a loud failure.
    """
    if pin_depths is not None:
        vals = [float(x) for x in pin_depths
                if x is not None and math.isfinite(float(x))
                and float(x) > 0]
        if not vals:
            raise ValueError("pin_depths contains no positive finite value")
        scale = float(np.median(vals))
    else:
        centres = [p.centre for p in table.values() if p.centre is not None]
        if len(centres) < 2:
            raise ValueError(
                "centre-based scale needs >= 2 poses with centres "
                "(or supply pin_depths)")
        C = np.asarray(centres, dtype=np.float64)
        d = np.linalg.norm(C - C.mean(axis=0), axis=1)
        d = d[d > _EPS]
        if d.size == 0:
            raise ValueError("all camera centres coincide; scale undefined")
        scale = float(np.median(d))
    if not math.isfinite(scale) or scale <= _EPS:
        raise ValueError("scale must be finite and > eps (got %r)" % scale)
    out = []
    for p in table.values():
        if p.centre is None:
            out.append(p)
        else:
            out.append(replace(p, centre=tuple(
                float(x) / scale for x in p.centre)))
    return CameraTable(out), scale
```

### `matching/m70/continuity.py:302-783` — def `build_channel_geometries`

```python
def build_channel_geometries(pm: PlaceMap, path: str, *,
                             top_k: int = TOP_K,
                             kernel_mode: str = KERNEL_MODE,
                             edge_graph_mode: str = "hybrid",
                             view_fields: Optional[frontend.ViewFields] = None
                             ) -> Dict[str, ChannelGeometry]:
    """The four typed continuity graphs for one view.

    [Part 4] ``emit_mode="top2"`` DELETED: each source Place keeps its
    ``top_k`` strongest edges (``"hard"`` sole path; the top-2-per-kind
    variant was never passed by the runner and only densified graphs).
    ``kernel_mode`` (default ``per_dim``) selects the agreement kernel.
    ``edge_graph_mode`` (default ``"hybrid"``): dense local spatial
    neighbours (LOCAL_K) plus sparse typed long-range links to feature-similar
    Places (LONG_RANGE_K); ``"all_pairs"`` scans every pair O(n^2) and
    ``"knn"`` restricts candidates to k=8 nearest spatial neighbors.
    [Part 4] STRUCTURE typing, additive-first BOUNDARY cue order and
    the local colour-step threshold are the SOLE path (the opt-in
    params and legacy fallbacks were deleted): typed STRUCTURE
    candidate enumeration + per-kind reserves, border_ownership /
    amodal_link evaluated before the collinear/parallel/cocircular
    early returns, contrast_step threshold capped at
    ``max(5.0, 3 * local-neighbour median dE)``.
    """
    if kernel_mode not in KERNEL_MODES:
        raise ValueError("unknown kernel_mode %r" % (kernel_mode,))
    if edge_graph_mode not in ("all_pairs", "knn", "hybrid"):
        raise ValueError("unknown edge_graph_mode %r" % (edge_graph_mode,))
    from matching.m70.placemap import (_polarity_and_coherence, _view_precompute,
                                       colour_fields, smoothed_grey_grad)

    fields = frontend.load_fields(path) if view_fields is None else view_fields
    img, field = fields.image, fields.dense
    #: [1A.2] DenseNode positions/theta no longer feed near_th/near_coh
    #: (chromatic-contaminated); the log-lum pair below replaces them.

    #: [AUDIT 3] tangents read the SAME scale-proportional smoothed grey the
    #: map builder's gradients/Hessians use (no 1-px noise).
    grey, _sm, gx, gy, _mag = smoothed_grey_grad(img, pm.support_radius)
    L_map, A_map, B_map = colour_fields(img, pm.colour_constancy)

    n = len(pm.places)
    ids = pm.place_ids
    anchors = np.asarray([p.anchor for p in pm.places], dtype=np.float64)
    extents = pm.extent
    supports = pm.support_radius
    frames = np.asarray([p.frame_angle for p in pm.places])
    rs = np.asarray([p.r_norm for p in pm.places])
    thetas = np.asarray([p.theta for p in pm.places])
    fams = [p.landmark for p in pm.places]

    #: per-place axial TANGENT: the image gradient at the anchor is the edge
    #: normal; its perpendicular is the tangent (axial [0, pi)).
    tang = np.zeros(n)
    gh, gw = grey.shape
    for i, (x, y) in enumerate(anchors):
        ix = int(round(np.clip(x, 0, gw - 1)))
        iy = int(round(np.clip(y, 0, gh - 1)))
        normal_ax = math.atan2(float(gy[iy, ix]), float(gx[iy, ix])) % math.pi
        tang[i] = (normal_ax + math.pi / 2.0) % math.pi

    #: [v2.1] per-Place gradient coherence + signed isophote curvature
    #: (from the Place contract) gate flat-patch tangents and tell a
    #: C-curve (same curvature sign) from an S-curve (opposite sign).
    coh_place = np.zeros(n)
    for i, (x, y) in enumerate(anchors):
        _pol, _coh = _polarity_and_coherence(gx, gy, float(x), float(y),
                                             supports)
        coh_place[i] = float(_coh)
    curv = np.asarray([float(p.curvature_norm) for p in pm.places],
                      dtype=np.float64)

    #: [1A.2 restore of 3290bcd's Part 2C-GEO] orientation sources are
    #: the per-view precompute fields: BOUNDARY tangents/coherence
    #: derive from the pooled support-disk Di Zenzo tensor over the
    #: log-luminance + log-opponent gradients (multi-channel
    #: outer-product sums), and near_th/near_coh are a matched
    #: LUMINANCE pair (direction from the log-lum gradient at the
    #: anchor, coherence windowed over the Place support).
    #: DenseNode theta/coh are NOT used: node theta still carries the
    #: chromatic bank contribution and is not luminance shading
    #: evidence (the old chromatic fallback is deleted).  The
    #: single-pixel grey values above remain only as the zero-signal
    #: fallback when the pooled gate finds no energy.
    near_th = np.zeros(n)
    near_coh = np.zeros(n)
    _pc = _view_precompute(grey, img, supports)
    _gx_lg, _gy_lg = _pc["gx_lg"], _pc["gy_lg"]
    for i, (x, y) in enumerate(anchors):
        ix = int(round(np.clip(x, 0, gw - 1)))
        iy = int(round(np.clip(y, 0, gh - 1)))
        gxv, gyv = float(_gx_lg[iy, ix]), float(_gy_lg[iy, ix])
        mag2_lum = gxv * gxv + gyv * gyv
        #: [Part 2C-GEO] pooled support-disk Di Zenzo tensor --
        #: replaces the single-pixel rank-1 tensor whose
        #: coherence was identically ~1 and whose tangent
        #: followed whichever channel dominated the anchor
        #: pixel.
        #: [S2.2-9] pooling is UNCONDITIONAL: the former
        #: single-pixel any-channel energy gate skipped pooling
        #: whenever the anchor pixel alone was flat, discarding
        #: valid disk structure (an edge beside the anchor).  The
        #: helper's own pooled-energy floor abstains instead.
        _pt, _pc_oh, _pe = _pooled_tensor_coherence(
            _gx_lg, _gy_lg, _pc["gx_o1"], _pc["gy_o1"],
            _pc["gx_o2"], _pc["gy_o2"], float(x), float(y),
            supports)
        if _pe > 1e-12:
            tang[i] = _pt
            coh_place[i] = _pc_oh
        #: [Build O] near_th/near_coh are a matched LUMINANCE pair:
        #: direction from the log-lum gradient, coherence windowed
        #: over the Place support.  The single-pixel Di Zenzo
        #: coherence is rank-1-degenerate for one gradient (== 1
        #: identically) and must not feed near_coh; the
        #: multi-channel coherence stays in coh_place (BOUNDARY).
        #: [S2.2-9] on a flat anchor pixel the direction falls back
        #: to the pooled window polarity (axial) instead of the
        #: fabricated 0.0 default, so a coherent window beside a
        #: flat anchor still carries its true normal.
        _pol_i, _coh_i = _polarity_and_coherence(
            _gx_lg, _gy_lg, float(x), float(y), supports)
        if mag2_lum > 1e-12:
            near_th[i] = math.atan2(gyv, gxv) % math.pi
        elif _pol_i is not None:
            near_th[i] = float(_pol_i) % math.pi
        near_coh[i] = float(_coh_i)

    from matching.m70 import contracts as CT
    descriptor_version = CT.descriptor_version_of_readouts(pm.readouts)
    #: [Part 3] v1-only: descriptor_version is validated by
    #: descriptor_version_of_readouts (v2 readouts now raise there).
    z_bnd = _normed(pm.readouts, "BOUNDARY", descriptor_version)
    z_col = _normed(pm.readouts, "COLOUR", descriptor_version)
    z_srf = _normed(pm.readouts, "SURFACE", descriptor_version)
    z_str = _normed(pm.readouts, "STRUCTURE", descriptor_version)
    #: [Part 3] v1-only: there is no COLOUR abstention (that was a v2
    #: mechanism); every Place carries colour.  `abst` stays as the
    #: all-False guard downstream consumers already accept.
    abst = np.zeros(n, dtype=bool)
    #: anchor Lab is [n48+3 : n48+6] = [51:54]; see _COLOUR_ANCHOR.
    labs = np.asarray([r.colour[_COLOUR_ANCHOR] for r in pm.readouts],
                      dtype=np.float64)
    #: [Part 2C-SRF] v1 SURFACE layout (contracts): 24 sector
    #: cells, then 24=roughness, 25=isotropy, 26=mean activity.
    rough = np.asarray([r.surface[24] for r in pm.readouts])
    act = np.asarray([r.surface[26] for r in pm.readouts])
    corner = np.asarray([r.boundary[24] for r in pm.readouts])
    junc = np.asarray([r.boundary[25] for r in pm.readouts])
    border_own = np.asarray([r.boundary[26] for r in pm.readouts],
                            dtype=np.float64)
    t_junc = np.asarray([r.boundary[28] if len(r.boundary) > 28 else 0.0
                         for r in pm.readouts], dtype=np.float64)
    vertex_junc = np.asarray([r.boundary[29] if len(r.boundary) > 29 else 0.0
                              for r in pm.readouts], dtype=np.float64)
    term = np.asarray([r.boundary[30] if len(r.boundary) > 30 else 0.0
                       for r in pm.readouts], dtype=np.float64)
    z_by_ch = {"BOUNDARY": z_bnd, "COLOUR": z_col,
                "SURFACE": z_srf, "STRUCTURE": z_str}
    #: [v2.2] true bilateral mirror axis of the view (principal axis of the
    #: object-centered Place cloud); used by STRUCTURE bilateral_symmetry.
    mirror_alpha = _estimate_mirror_axis(anchors, pm.centroid)

    #: [v2.1] step-branch thresholds: ABSOLUTE physical/noise-floor minimums
    #: (the view-internal 75th percentile is only an adaptive upper part).
    #: A uniform image therefore emits ZERO contrast_step / texture_boundary
    #: / fold_step edges instead of turning noise into ~25% of all pairs.
    pair_i, pair_j = np.triu_indices(n, k=1)
    if len(pair_i):
        #: [Part 3] v1 has no COLOUR abstention: every pair enters the
        #: percentile denominator (the v2 NaN-lab exclusion died with v2).
        dE = np.linalg.norm(labs[pair_i] - labs[pair_j], axis=1)
        med_dE = max(COLOUR_STEP_MIN_LAB,
                     float(np.percentile(dE, STEP_PERCENTILE))
                     if dE.size else COLOUR_STEP_MIN_LAB)
        rgh = np.abs(rough[pair_i] - rough[pair_j])
        acd = np.abs(act[pair_i] - act[pair_j])
        med_rgh = max(SURFACE_ROUGH_STEP_MIN,
                      float(np.percentile(rgh, STEP_PERCENTILE)))
        med_acd = max(SURFACE_ACT_STEP_MIN,
                      float(np.percentile(acd, STEP_PERCENTILE)))
    else:                                                     # pragma: no cover
        med_dE, med_rgh, med_acd = (COLOUR_STEP_MIN_LAB,
                                    SURFACE_ROUGH_STEP_MIN,
                                    SURFACE_ACT_STEP_MIN)
    if n > 1 and len(labs) == n:  # [Part 4] local threshold sole path
        #: [Build Z5] the legacy threshold is the view-global p75 of ALL
        #: pairwise chroma distances, but candidate pairs are local /
        #: feature-similar by construction, so genuine material steps
        #: (local dE ~5) sit far below it.  Cap the threshold at a
        #: LOCAL scale: 3x the median dE of spatial-neighbour pairs,
        #: floored at 5.0 (a clearly visible chroma shift; uniform
        #: views have local medians ~0 and still emit zero steps).
        _loc_d = []
        for _i in range(n):
            if len(abst) == n and bool(abst[_i]):
                continue
            _d = np.hypot(anchors[:, 0] - anchors[_i, 0],
                          anchors[:, 1] - anchors[_i, 1])
            for _j in np.argsort(_d, kind="stable")[1:1 + LOCAL_K]:
                _j = int(_j)
                if len(abst) == n and bool(abst[_j]):
                    continue
                _loc_d.append(float(np.linalg.norm(labs[_i] - labs[_j])))
        if _loc_d:
            med_dE = float(min(med_dE, max(5.0,
                                           3.0 * float(np.median(_loc_d)))))

    #: [Build A3 / Build F] sparse long-range feature-similar neighbours,
    #: computed INDEPENDENTLY PER CHANNEL from only that channel's normalized
    #: readouts (plus the shared spatial distance).  Concatenating all four
    #: channels here made shuffling COLOUR change STRUCTURE/SURFACE/BOUNDARY
    #: edges.  Each channel now has its own neighbour lists and its own
    #: long_range markers.
    feat_long: Dict[str, List[List[int]]] = {
        ch: [[] for _ in range(n)] for ch in CHANNELS}
    long_pairs_by_ch: Dict[str, set] = {ch: set() for ch in CHANNELS}
    if edge_graph_mode == "hybrid" and n > 1:
        d_xy = np.hypot(anchors[:, None, 0] - anchors[None, :, 0],
                        anchors[:, None, 1] - anchors[None, :, 1])
        for ch in CHANNELS:
            #: [1B.1] feature-dim slicing: metadata slots (BOUNDARY
            #: strength gate, COLOUR anchor/coarse) never enter the
            #: long-range feature distances.
            fv = _slice_feature_rows(
                np.asarray(z_by_ch[ch], dtype=np.float64))
            d_feat = np.sqrt(np.maximum(
                ((fv[:, None, :] - fv[None, :, :]) ** 2).sum(axis=2), 0.0))
            #: [Part 2C-IND] abstained COLOUR rows carry NO colour
            #: measurement: they must not enter the COLOUR long-range
            #: pool at all (neither as sources nor as neighbours --
            #: their zero rows would look like the perfect match).
            _ch_abst = abst if ch == "COLOUR" else None
            for ii in range(n):
                if _ch_abst is not None and len(_ch_abst) > ii \
                        and bool(_ch_abst[ii]):
                    feat_long[ch][ii] = []
                    continue
                order = np.argsort(d_feat[ii], kind="stable")
                picked: List[int] = []
                def _ok(j):
                    return _ch_abst is None or len(_ch_abst) <= j \
                        or not bool(_ch_abst[j])
                for jj in order:
                    j = int(jj)
                    if j == ii or not _ok(j):
                        continue
                    if d_xy[ii, j] >= supports:
                        picked.append(j)
                        if len(picked) >= LONG_RANGE_K:
                            break
                if len(picked) < LONG_RANGE_K:
                    for jj in order:
                        j = int(jj)
                        if j != ii and j not in picked and _ok(j):
                            picked.append(j)
                            if len(picked) >= LONG_RANGE_K:
                                break
                feat_long[ch][ii] = picked
                for j in picked:
                    long_pairs_by_ch[ch].add((ii, j))

    #: [Build Z5] typed STRUCTURE candidates (opt-in): containment pairs
    #: (centre place -> same-ray outer place) and bilateral mirror
    #: partners are far apart and feature-DISSIMILAR, so neither the
    #: local-KNN nor the feature-similar long-range lists ever contain
    #: them (measured 0/144 and 0/76 qualifying directed pairs in
    #: hybrid candidates).  Add bounded same-ray outward + mirror
    #: candidates per source for the STRUCTURE channel only.
    ray_cands: Optional[List[List[int]]] = None
    mirror_cands: Optional[List[List[int]]] = None
    if edge_graph_mode == "hybrid" and n > 1:  # [Part 4] typed sole path
        ray_cands = [[] for _ in range(n)]
        mirror_cands = [[] for _ in range(n)]
        for _i in range(n):
            _ray_far = []
            _ray_near = []
            _mir = []
            for _j in range(n):
                if _j == _i:
                    continue
                _dth = abs(_wrap_signed_pi(float(thetas[_i]),
                                           float(thetas[_j])))
                if _dth <= math.pi / 3.0 \
                        and float(rs[_j]) >= float(rs[_i]) + 0.25:
                    _ray_near.append((float(rs[_j]) - float(rs[_i]), _j))
                    if float(rs[_j]) >= 0.45:
                        #: far-outward same-ray: containment needs the
                        #: OUTER place at r >= 0.45, so nearest-outward
                        #: alone (r ~ 0.36) never qualifies.
                        _ray_far.append((_dth, float(rs[_j]) - float(rs[_i]),
                                         _j))
                _me = abs((float(thetas[_i]) + float(thetas[_j])
                           - 2.0 * float(mirror_alpha) + math.pi)
                          % TWO_PI - math.pi)
                if _me <= math.pi / 6.0:
                    _mir.append((_me, _j))
            _ray_far.sort()
            _ray_near.sort()
            _mir.sort()
            _picks = [j for _t, _d, j in _ray_far[:3]]
            for _d, j in _ray_near[:1]:
                if j not in _picks:
                    _picks.append(j)
            ray_cands[_i] = _picks
            mirror_cands[_i] = [j for _d, j in _mir[:3]]

    #: raw directed tuples per channel: (w, i, j, kind, bearing, dist, extra)
    out: Dict[str, List[Tuple[float, int, int, str, float, float,
                              Tuple[Tuple[str, float], ...]]]] = {
        ch: [] for ch in CHANNELS}
    for i in range(n):
        xi, yi = anchors[i]
        if edge_graph_mode == "knn":
            dists_i = np.hypot(anchors[:, 0] - xi, anchors[:, 1] - yi)
            base_cands = [int(j) for j in np.argsort(dists_i, kind="stable")
                          if int(j) != i][:8]
            hybrid_local = None
        elif edge_graph_mode == "hybrid":
            dists_i = np.hypot(anchors[:, 0] - xi, anchors[:, 1] - yi)
            hybrid_local = [int(j) for j in np.argsort(dists_i, kind="stable")
                            if int(j) != i][:LOCAL_K]
            base_cands = None
        else:
            base_cands = [j for j in range(n) if i != j]
            hybrid_local = None
        for ch in CHANNELS:
            if hybrid_local is not None:
                cands_j = sorted(set(hybrid_local) | set(feat_long[ch][i]))
                if ch == "STRUCTURE" and ray_cands is not None:
                    cands_j = sorted(set(cands_j) | set(ray_cands[i])
                                     | set(mirror_cands[i]))
            else:
                cands_j = base_cands
            for j in cands_j:
                xj, yj = anchors[j]
                dx, dy = xj - xi, yj - yi
                gap_px = math.hypot(dx, dy)
                if gap_px <= 0.0:                           # pragma: no cover
                    continue
                bearing = _wrap(math.atan2(dy, dx) - frames[i])
                dist = gap_px / extents
                gap_n = gap_px / supports
                chord = math.atan2(dy, dx)
                if ch == "BOUNDARY":
                    _emit_boundary(out[ch], i, j, gap_n, bearing, dist,
                                   chord, tang, coh_place, corner, junc, curv,
                                   z_bnd, kernel_mode, term=term, t_junc=t_junc,
                                   vertex_junc=vertex_junc,
                                   border_own=border_own)
                elif ch == "COLOUR":
                    _emit_colour(out[ch], i, j, gap_n, bearing, dist, anchors,
                                 labs, L_map, A_map, B_map, z_col, med_dE,
                                 kernel_mode, abstain=abst)
                elif ch == "SURFACE":
                    #: [Build O] NO abstain= here: `abst` is COLOUR's
                    #: mask (COLOUR slot 7) and must never suppress
                    #: SURFACE edges when RGB clips.  SURFACE abstains
                    #: only on its own non-finite readout data (_agr).
                    _emit_surface(out[ch], i, j, gap_n, bearing, dist, z_srf,
                                  rough, act, near_th, near_coh, med_rgh,
                                  med_acd, kernel_mode)
                else:
                    _emit_structure(out[ch], i, j, gap_n, bearing, dist, rs,
                                    thetas, z_str, kernel_mode,
                                    mirror_alpha=mirror_alpha,
                                    typed=True)

    #: [Build A3] store geometric continuity and photometric continuity
    #: SEPARATELY on every edge (extra fields), never only as one coupled
    #: weight.  The legacy ``weight`` remains for backward compatibility.
    for ch in CHANNELS:
        rows2 = []
        for w, i, j, kind, bearing, dist, extra in out[ch]:
            tmp_edge = GeometryEdge(a=ids[i], b=ids[j], kind=kind, weight=w,
                                    bearing=bearing, distance=dist, extra=extra)
            geom_c = geometry_only_weight(tmp_edge)
            photo_c = _agr(z_by_ch[ch], i, j,
                           READOUT_TEMPERATURE[ch], kernel_mode,
                           abstain=abst if ch == "COLOUR" else None)
            ex = tuple((k, v) for k, v in extra
                       if k not in ("geom_continuity", "photo_continuity",
                                    "long_range", "figure_weight"))
            #: [Build A3-patch] soft figure weight is stored separately as
            #: edge metadata.  [Build F] It NEVER overwrites the raw
            #: structural/geometric edge weight: colour-derived figure
            #: weighting is applied explicitly only by the pooling/scoring
            #: stages that opt in.
            fw_i = float(getattr(pm.places[i], "figure_weight", 1.0))
            fw_j = float(getattr(pm.places[j], "figure_weight", 1.0))
            fw_pair = min(max(fw_i, 0.0), max(fw_j, 0.0))
            ex = ex + (("figure_weight", fw_pair),)
            if (i, j) in long_pairs_by_ch[ch]:
                ex = ex + (("long_range", 1.0),)
            #: [Part 3] the v2-only BOUNDARY flag side-car extras died
            #: with the v2 descriptor (v1 flags live in the readouts).
            rows2.append((float(w), i, j, kind, bearing, dist,
                          ex + (("geom_continuity", float(geom_c)),
                                ("photo_continuity", float(photo_c)))))
        out[ch] = rows2

    geoms: Dict[str, ChannelGeometry] = {}
    for ch in CHANNELS:
        by_src: Dict[int, List[Tuple[float, int, int, str, float, float,
                                     Tuple[Tuple[str, float], ...]]]] = {}
        for row in out[ch]:
            if row[0] >= W_MIN:
                by_src.setdefault(row[1], []).append(row)
        kept: List[GeometryEdge] = []
        for a in sorted(by_src):
            #: [v2.2] channel-distinct neighbour priority: BOUNDARY prefers
            #: low-turn contour chains, COLOUR low-dE region links plus strong
            #: steps, SURFACE normal-consistent shading plus texture steps.
            rows = sorted(by_src[a],
                          key=lambda t: (-_row_priority(ch, t), -t[0],
                                         t[2], t[3]))
            if ch == "BOUNDARY":
                #: [Build A3] termination is a node property first: at most
                #: one termination edge per source, never a 45-78% swamp.
                term_seen = 0
                filtered = []
                for t in rows:
                    if t[3] == "termination":
                        if term_seen >= 1:
                            continue
                        term_seen += 1
                    filtered.append(t)
                rows = filtered
            cap = max(int(top_k), 1)
            #: [Build A3] reserve at most ONE sparse typed long-range link
            #: per source so feature-similar distant Places are not starved
            #: by dense local adjacency rows.
            long_rows = [r for r in rows
                         if dict(r[6]).get("long_range", 0.0) > 0.5]
            if long_rows:
                first_long = long_rows[0]
                rest = [r for r in rows if r is not first_long]
                if ch == "STRUCTURE":
                    rows = [first_long] + _select_structure_rows(
                        rest, cap - 1, typed=True)
                else:
                    rows = ([first_long] + rest[:max(cap - 1, 0)])
            elif ch == "STRUCTURE":
                rows = _select_structure_rows(rows, cap,
                                              typed=True)
            else:
                rows = rows[:cap]
            for w, ia, ib, kind, bearing, dist, extra in rows:
                kept.append(GeometryEdge(
                    a=ids[ia], b=ids[ib], kind=kind, weight=w, bearing=bearing,
                    distance=dist, extra=extra))
        if ch == "BOUNDARY" and kept:
            #: global cap: termination <= 15% of BOUNDARY edges (min 1).
            term_edges = [e for e in kept if e.kind == "termination"]
            max_term = max(1, int(0.15 * len(kept)))
            if len(term_edges) > max_term:
                term_edges.sort(key=lambda e: (-e.weight, e.a, e.b))
                drop = {id(e) for e in term_edges[max_term:]}
                kept = [e for e in kept if id(e) not in drop]
        kept.sort(key=lambda e: (e.a, e.b, e.kind))
        geoms[ch] = ChannelGeometry(channel=ch, view_id=pm.view_id,
                                    place_ids=ids, edges=tuple(kept))
    #: [v2.1] edge reciprocity flag: extra["reciprocal"] = 1.0 when the
    #: reverse edge b -> a (SAME channel and SAME kind) also survives, else
    #: 0.0.  Edges stay directed (frame-relative bearings); correspondence
    #: gets a clean reciprocity cue from the stored extra.
    for ch in CHANNELS:
        g = geoms[ch]
        present = {(e.b, e.a, e.kind) for e in g.edges}
        new_edges = []
        for e in g.edges:
            if any(k == "reciprocal" for k, _v in e.extra):
                new_edges.append(e)
                continue
            recip = 1.0 if (e.a, e.b, e.kind) in present else 0.0
            new_edges.append(GeometryEdge(
                a=e.a, b=e.b, kind=e.kind, weight=e.weight,
                bearing=e.bearing, distance=e.distance,
                extra=tuple(e.extra) + (("reciprocal", recip),)))
        geoms[ch] = ChannelGeometry(channel=ch, view_id=pm.view_id,
                                    place_ids=ids, edges=tuple(new_edges))
    return geoms
```

### `matching/m70/contracts.py:328-447` — class `Place`

```python
class Place:
    """One local Patch-Place in one view (Item 2's unit of shared identity)."""
    place_id: str
    view_id: str                    # f"{object_id}:{view_index}"
    object_id: str
    landmark: str                   # one of LANDMARK_FAMILIES
    anchor: Tuple[float, float]     # pixel (x, y) in the view image
    centroid: Tuple[float, float]   # perception-derived object centroid (pixel)
    extent: float                   # active-object extent scale (px), > 0
    frame_angle: float              # DIRECTED frame axis, canonical [0, 2*pi)
    r_norm: float                   # object-centered radius, r/extent, >= 0
    theta: float                    # object-centered angle in the directed frame, [0, 2*pi)
    curvature_norm: float           # scale-normalized supporting curvature
    n_rings: int                    # polar rings in the patch support
    n_sectors: int                  # angular sectors per ring
    #: [v2 / future fovea+3D hook] optional depth slot for the planned
    #: motion-grouped sparse constellation (x, y, z, sigma_z).  Defaults are
    #: inert 0.0: no 2D readout reads them yet, and no 3D machinery exists.
    #:
    #: [M70 Pack 1] ``observable_z`` is the observability gate for those
    #: slots.  HAZARD: ``z = 0.0`` alone is a SENTINEL for "never lifted",
    #: never a measurement of zero depth -- a reader MUST gate on
    #: ``observable_z`` (set True only by a lift whose Depth.observable was
    #: True) before trusting ``z`` / ``sigma_z``.  The default False keeps
    #: every pre-Pack-1 dict / JSON / frozen artifact loading unchanged
    #: (``from_dict`` reads the key with a False fallback, schema unchanged).
    z: float = 0.0
    sigma_z: float = 0.0
    observable_z: bool = False
    #: [Build A2] mask-free soft figure-ground weight in [0, 1].  1.0 means
    #: the figure gate abstained (cluttered / non-uniform backdrop) or the
    #: Place is fully figure; 0.0 means backdrop. Never a hard delete.
    figure_weight: float = 1.0
    #: [Build F2] boundary side-car flags carried on the Place for v2 edges
    #: (corner/junction/border_own/t_junction/vertex_junction/termination).
    #: Empty for v1 so the v1 serialized schema is byte-identical.
    edge_flags: Tuple[Tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        for name in ("place_id", "view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        if self.landmark not in LANDMARK_FAMILIES:
            raise ValueError("landmark %r not in %r" % (self.landmark, LANDMARK_FAMILIES))
        object.__setattr__(self, "anchor", _f2(self.anchor, "anchor"))
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        object.__setattr__(self, "frame_angle", _mod2pi(self.frame_angle, "frame_angle"))
        r = _finite(self.r_norm, "r_norm")
        if r < 0.0:
            raise ValueError("r_norm must be >= 0, got %r" % (r,))
        object.__setattr__(self, "r_norm", r)
        object.__setattr__(self, "theta", _mod2pi(self.theta, "theta"))
        object.__setattr__(self, "curvature_norm", _finite(self.curvature_norm,
                                                           "curvature_norm"))
        z = _finite(self.z, "z")
        sz = _finite(self.sigma_z, "sigma_z")
        if sz < 0.0:
            raise ValueError("sigma_z must be >= 0, got %r" % (sz,))
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "sigma_z", sz)
        if not isinstance(self.observable_z, bool):
            raise ValueError("observable_z must be a JSON boolean")
        if self.observable_z and (not math.isfinite(z) or not math.isfinite(sz)
                                  or sz <= 0.0):
            raise ValueError("observable depth requires finite z and sigma_z > 0")
        fw = _finite(self.figure_weight, "figure_weight")
        if fw < 0.0 or fw > 1.0:
            raise ValueError("figure_weight must be in [0, 1], got %r" % (fw,))
        object.__setattr__(self, "figure_weight", fw)
        flags = tuple((str(k), _finite(v, "edge_flags"))
                      for k, v in (self.edge_flags or ()))
        object.__setattr__(self, "edge_flags", flags)
        for name in ("n_rings", "n_sectors"):
            n = int(getattr(self, name))
            if n < 1:
                raise ValueError("%s must be >= 1, got %r" % (name, getattr(self, name)))
            object.__setattr__(self, name, n)

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "schema": SCHEMA_PLACE, "place_id": self.place_id, "view_id": self.view_id,
            "object_id": self.object_id, "landmark": self.landmark,
            "anchor": list(self.anchor), "centroid": list(self.centroid),
            "extent": self.extent, "frame_angle": self.frame_angle,
            "r_norm": self.r_norm, "theta": self.theta,
            "curvature_norm": self.curvature_norm,
            "n_rings": self.n_rings, "n_sectors": self.n_sectors,
            "z": self.z, "sigma_z": self.sigma_z,
            "observable_z": self.observable_z,
            "figure_weight": self.figure_weight,
        }
        #: v1 keeps the exact old serialization; v2 side-car flags are added
        #: only when present (atomic v2 metadata, no v1 schema break).
        if self.edge_flags:
            out["edge_flags"] = [[k, float(v)] for k, v in self.edge_flags]
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Place":
        _schema(d, SCHEMA_PLACE)
        return cls(place_id=d["place_id"], view_id=d["view_id"], object_id=d["object_id"],
                   landmark=d["landmark"], anchor=tuple(d["anchor"]),
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   frame_angle=d["frame_angle"], r_norm=d["r_norm"], theta=d["theta"],
                   curvature_norm=d["curvature_norm"], n_rings=int(d["n_rings"]),
                   n_sectors=int(d["n_sectors"]), z=float(d.get("z", 0.0)),
                   sigma_z=float(d.get("sigma_z", 0.0)),
                   #: Older schema-v3 artifacts may omit this field.
                   observable_z=(d.get("observable_z", False)
                                 if isinstance(d.get("observable_z", False), bool)
                                 else (_ for _ in ()).throw(ValueError(
                                     "observable_z must be a JSON boolean"))),
                   figure_weight=float(d.get("figure_weight", 1.0)),
                   edge_flags=tuple((str(k), float(v)) for k, v in
                                    (d.get("edge_flags") or ())))
```

### `matching/m70/contracts.py:770-856` — class `PlaceMap`

```python
class PlaceMap:
    """One view's shared Place map: Places + their four-slot readouts.

    ``centroid``/``extent`` are the perception-derived object frame the
    scale-normalized storage is measured against; ``support_radius`` is the
    patch disk (10-15% of the active object extent) every readout was pooled
    in.  ``places`` and ``readouts`` are parallel, canonical (sorted by
    place_id), and length-matched -- the shared identity Item 3's four
    geometries are keyed by.
    """
    view_id: str
    object_id: str
    centroid: Tuple[float, float]
    extent: float
    support_radius: float
    places: Tuple[Place, ...]
    readouts: Tuple[PlaceReadouts, ...]
    colour_constancy: str = "none"

    def __post_init__(self) -> None:
        if self.colour_constancy not in COLOUR_CONSTANCY_MODES:
            raise ValueError(f"unknown colour_constancy {self.colour_constancy!r}")
        for name in ("view_id", "object_id"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v:
                raise ValueError("%s must be a non-empty string" % name)
        object.__setattr__(self, "centroid", _f2(self.centroid, "centroid"))
        ext = _finite(self.extent, "extent")
        if ext <= 0.0:
            raise ValueError("extent must be > 0, got %r" % (ext,))
        object.__setattr__(self, "extent", ext)
        sr = _finite(self.support_radius, "support_radius")
        if sr <= 0.0:
            raise ValueError("support_radius must be > 0, got %r" % (sr,))
        object.__setattr__(self, "support_radius", sr)
        places = tuple(self.places)
        reads = tuple(self.readouts)
        if not places:
            raise ValueError("places must be non-empty")
        if len(places) != len(reads):
            raise ValueError("places/readouts length mismatch: %d vs %d"
                             % (len(places), len(reads)))
        order = sorted(range(len(places)), key=lambda i: places[i].place_id)
        p2 = tuple(places[i] for i in order)
        r2 = tuple(reads[i] for i in order)
        seen = set()
        for p, r in zip(p2, r2):
            if p.place_id in seen:
                raise ValueError("duplicate place_id %r" % (p.place_id,))
            seen.add(p.place_id)
            if r.place_id != p.place_id:
                raise ValueError("readouts %r misaligned with place %r"
                                 % (r.place_id, p.place_id))
            if p.view_id != self.view_id:
                raise ValueError("place %r belongs to %r, not this map's %r"
                                 % (p.place_id, p.view_id, self.view_id))
        object.__setattr__(self, "places", p2)
        object.__setattr__(self, "readouts", r2)

    @property
    def place_ids(self) -> Tuple[str, ...]:
        return tuple(p.place_id for p in self.places)

    @property
    def by_id(self) -> Dict[str, Place]:
        return {p.place_id: p for p in self.places}

    def readout_by_id(self) -> Dict[str, PlaceReadouts]:
        return {r.place_id: r for r in self.readouts}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_PLACEMAP, "view_id": self.view_id,
                "object_id": self.object_id, "centroid": list(self.centroid),
                "extent": self.extent, "support_radius": self.support_radius,
                "places": [p.to_dict() for p in self.places],
                "readouts": [r.to_dict() for r in self.readouts],
                "colour_constancy": self.colour_constancy}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceMap":
        _schema(d, SCHEMA_PLACEMAP)
        return cls(view_id=d["view_id"], object_id=d["object_id"],
                   centroid=tuple(d["centroid"]), extent=d["extent"],
                   support_radius=d["support_radius"],
                   places=tuple(Place.from_dict(p) for p in d["places"]),
                   readouts=tuple(PlaceReadouts.from_dict(r) for r in d["readouts"]),
                   colour_constancy=d.get("colour_constancy", "none"))
```

### `matching/m70/contracts.py:451-498` — class `PlaceReadouts`

```python
class PlaceReadouts:
    """The four separable per-Place channel readout vectors (Item 2 defines dims)."""
    place_id: str
    boundary: Tuple[float, ...]
    colour: Tuple[float, ...]
    surface: Tuple[float, ...]
    structure: Tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.place_id, str) or not self.place_id:
            raise ValueError("place_id must be a non-empty string")
        object.__setattr__(self, "boundary", _flist(self.boundary, "boundary"))
        object.__setattr__(self, "colour", _flist(self.colour, "colour"))
        object.__setattr__(self, "surface", _flist(self.surface, "surface"))
        object.__setattr__(self, "structure", _flist(self.structure, "structure"))

    def channel(self, name: str) -> Tuple[float, ...]:
        """The one separable readout vector for ``name`` (no cross-channel view)."""
        if name not in CHANNELS:
            raise KeyError("unknown channel %r" % (name,))
        return getattr(self, name.lower())

    @property
    def dims(self) -> Dict[str, int]:
        return {c: len(getattr(self, c.lower())) for c in CHANNELS}

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_READOUTS, "place_id": self.place_id,
                **{c.lower(): list(getattr(self, c.lower())) for c in CHANNELS}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PlaceReadouts":
        _schema(d, SCHEMA_READOUTS)
        out = cls(place_id=d["place_id"], boundary=tuple(d.get("boundary", ())),
                  colour=tuple(d.get("colour", ())), surface=tuple(d.get("surface", ())),
                  structure=tuple(d.get("structure", ())))
        #: [Finding B] deserialization must not silently default missing /
        #: short vectors to (): the channel contract is READOUT_DIMS and
        #: [Build F] also accepts the clean v2 descriptor layout.
        dims = {ch: len(getattr(out, ch.lower())) for ch in CHANNELS}
        try:
            descriptor_version_for_dims(dims)
        except ValueError:
            bad = {ch: dims[ch] for ch in CHANNELS
                   if dims[ch] != READOUT_DIMS[ch]}
            raise ValueError("PlaceReadouts dims violate v1/v2 contracts: %r "
                             "(v1 expected %r)" % (bad, READOUT_DIMS))
        return out
```

### `matching/m70/contracts.py:74-76` — const `READOUT_DIMS_V1`

```python
READOUT_DIMS_V1: Dict[str, int] = {
    "BOUNDARY": 58, "COLOUR": 61, "SURFACE": 33, "STRUCTURE": 29,
}
```

### `matching/m70/correspondence.py:175-176` — class `NoCorrespondence`

```python
class NoCorrespondence(ValueError):
    """No supported shared pose/assignment; no score is available."""
```
