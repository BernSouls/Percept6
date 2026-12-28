"""Build Z8b trace generator (committed): live runner (honest flags
+ figure gain + Z7g freeze floor/opt-ins via runner defaults) over
bounded windows.  Identical flags/windows to the Z7g/Z8a-fixed
captures; additionally stores the production enclosure map per
figure (Panel 4 renders the stored map) and the full seed_info
(incl. Z8a.1 #5/#6 seed_points / border_app / par_hard counters
when the running code records them).
Saves per-frame figure/verdict/freeze/snapshot captures to pkl.
Usage: python scripts/make_traces_z8b.py <tag> [<tag> ...]
Output prefix: $Z8B_TRACE_PREFIX (default /tmp/z8b_trace_)."""
import sys, os, pickle, tempfile, time, traceback
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, 'scripts'))
import cv2; cv2.setNumThreads(1)
import numpy as np
from inspect_channels import load_frames
import pc_eval_video as PEV
from p6ext.accumulate import Evidence
import p6ext.runner as R

T = {'t': -1}
SNAPS = {}
_orig_try = R.try_snapshot
def _try_wrap(pm, gated, cfg):
    snap = _orig_try(pm, gated, cfg)
    if snap is not None:
        SNAPS.setdefault(T['t'], []).append(snap)
    return snap
R.try_snapshot = _try_wrap

WINDOWS = {'cat1': 59, 'cat5': 245, 'cat3': 101, 'white': 121}
PATHS = {'cat1': 'cat1.mov', 'cat5': 'cat5.mov', 'cat3': 'cat3.mov',
         'white': 'zds_32c2f85789855cc883a8483279c75f99.mp4'}

def run(tag):
    frames = load_frames(PATHS[tag], stride=1, width=128)
    tmax = min(WINDOWS[tag], len(frames))
    tmp = tempfile.mkdtemp(prefix=f'z8af_trace_{tag}_')
    stored, view0 = PEV.enroll(frames, tag, tmp, coverage_fill=True,
                               typed_structure=True, additive_first=True,
                               colour_step_mode='local')
    from p6ext.runner import Stage1Runner
    r = Stage1Runner([stored], llr_profile=PEV.harness_profile(),
                     enable_ego_gate=True, enable_rigidity_2d=True,
                     allow_ordinal_depth_edges=True,
                     enable_top_down_feedback=True, enable_cf_smoothing=True,
                     enable_robust_belief_bbox=True, enable_local_ordinal=True,
                     enable_ref2d_population=True,
                     enable_motion_gated_places=True,
                     enable_z5_fixes=True, enable_figure_gain=True,
                     # [Build Z9 Part 0.1] production default: L10
                     # ego exclusion OFF (Stage1Runner default
                     # False).  Historical Z8d traces ran L10=on;
                     # reproduce ONLY via MAKE_TRACES_L10=1 and
                     # report those runs in a column labeled
                     # "L10=on", never mixed with defaults.
                     enable_persist_ego_exclusion=bool(
                         os.environ.get('MAKE_TRACES_L10') == '1'))
    r.controller.ports.accumulate_2d = Evidence(r._score)
    tr = PEV.LKTracks(); tr.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    figs, verdicts, freeze_log, places_log = {}, {}, {}, {}
    SNAPS.clear()
    crashes = 0; t0 = time.time()
    for t in range(tmax):
        T['t'] = t
        fr = frames[t]
        if t == 0:
            prev_xy = cur_xy = np.zeros((0,2)); bg = np.zeros(0, bool); fg = []
        else:
            ids, prev_xy, cur_xy, ages = tr.step(PEV._track_gray(frames[t-1]), PEV._track_gray(fr))
            bt, _ = PEV._border_textured(PEV._track_gray(fr))
            if len(ids):
                bg, _m = PEV.split_bg_fg(prev_xy, cur_xy, ages, (fr.shape[1], fr.shape[0]),
                                         bg_disp_px=1.0, seed=t, border_textured=bt, return_mode=True)
            else:
                bg = np.zeros(0, bool)
            fg = [i for i, b in zip(ids, bg) if not b]
            if isinstance(_m, str) and _m.startswith("abstain"): fg = []  # [Z9.5 Bug A] abstain: honest unobservable ego, never fg = ~bg
        try:
            r.step_frame(image=fr, prev_xy=prev_xy, cur_xy=cur_xy, bg_mask=bg,
                         tracked_ids=fg, view_id=f'tracked:{t}', object_id=tag,
                         depths=None, prev_graph=view0.graph if t == 0 else None,
                         fg_mask=None, R_cam_part=None, c_cam=None, ref_dist=None, part_id='part')
        except Exception:
            crashes += 1
            print(f'[{tag}] t={t} CRASH', flush=True); traceback.print_exc()
        reg = getattr(r, 'last_figure_region', None)
        if reg is not None:
            figs[t] = {'mask': np.asarray(reg.mask, bool),
                       'prob': np.asarray(reg.prob, np.float32),
                       'enclosure': (np.asarray(reg.enclosure, np.float32)
                                     if reg.enclosure is not None else None),
                       'ownership_present': reg.ownership is not None,
                       'seed_source': reg.seed_source,
                       'abstain_reason': reg.abstain_reason,
                       'seed_info': dict(reg.seed_info or {}),
                       'available': dict(reg.available or {}),
                       'depth_order_present': getattr(r, 'last_depth_order', None) is not None}
        v = getattr(r, 'last_attention_verdict', None)
        if v is not None:
            verdicts[t] = {'action': v.action, 'reason': v.reason,
                           'regime_guarded': bool(v.regime_guarded),
                           'median': v.median_score}
        attn = getattr(r, '_attn', None)
        freeze_log[t] = {'info': getattr(attn, 'last_freeze_info', None) if attn else None,
                         'deferred': int(getattr(attn, 'deferred_low_info', 0) or 0) if attn else 0,
                         'deferred_warmup': int(getattr(attn, 'deferred_warmup', 0) or 0) if attn else 0,
                         'streak': int(getattr(attn, 'freeze_streak', 0) or 0) if attn else 0,
                         'bank': int(attn.bank_size) if attn else 0}
        pm = getattr(r, 'current_map', None)
        if pm is not None:
            try:
                places_log[t] = np.asarray([tuple(map(float, p.anchor)) for p in pm.places], float)
            except Exception:
                pass
        if t % 20 == 0:
            print(f'[{tag}] t={t} elapsed={time.time()-t0:.0f}s crashes={crashes}', flush=True)
    bank = list(getattr(r._attn, '_bank', [])) if getattr(r, '_attn', None) else []
    freeze_frame = next((t for t in sorted(freeze_log) if freeze_log[t]['bank'] > 0), None)
    out = {'tag': tag, 'frames_run': tmax, 'crashes': crashes,
           'l10_enabled': bool(os.environ.get('MAKE_TRACES_L10') == '1'),
           'freeze_frame': freeze_frame, 'figures': figs, 'verdicts': verdicts,
           'freeze_log': freeze_log, 'places': places_log,
           'snapshots': {t: s for t, s in SNAPS.items()}, 'bank': bank}
    _pfx = os.environ.get('Z8B_TRACE_PREFIX', '/tmp/z8b_trace_')
    pkl = f'{_pfx}{tag}.pkl'
    pickle.dump(out, open(pkl, 'wb'))
    print(f'[{tag}] DONE snaps={len(SNAPS)} figs={len(figs)} bank={len(bank)} freeze={freeze_frame} crashes={crashes} total={time.time()-t0:.0f}s -> {pkl}', flush=True)

if __name__ == '__main__':
    for tag in sys.argv[1:]:
        run(tag)
    print('ALL TRACES DONE', flush=True)
