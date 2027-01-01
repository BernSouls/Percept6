"""Build Z8b X-Ray renderer (committed generator): sheets (7-panel)
+ clips + stats from Z8b trace pkls into docs/verification/xray_z8b/.
Panel-2 cause colours match scripts/inspect_channels.py legend;
pre-pool share counts pixels at/above the active tau (not >0);
sheet titles carry the per-gate survival chain with explicit pool
math; the title encΔ and Panel-4 μin/μout are ONE definition
(mask-pixel means, production contrib enclosure_contrast) [Z7h R4];
Panel 4 renders the stored production enclosure map.

[Build Z8a.1 #5] reporting separation: motion-parallax
observability is counted from the per-frame cue_edges provenance
(seed_info.cue_edges["motion_parallax"] > 0) and reported
SEPARATELY from dord_figs (depth_order_present) and
frames_with_any_depth_order; the Z8a generator conflated all
three into "parallax_observable_frames" (collapsed values
0/11/16/8).  Actual kept seed points (seed_info.seed_points)
are drawn in red on every sheet, distinct from the uniform
150-place coverage web (white dots, Panel 7).  par_hard
counters (par_hard_px / par_frontier_vetoes / par_stripped_px)
are aggregated per clip when the trace generation recorded
them (Z8a.1+ traces; earlier traces report 0 with
frames_with_par_report=0)."""
import sys, os, json, pickle, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO); sys.path.insert(0, os.path.join(_REPO, 'scripts'))
import cv2; cv2.setNumThreads(1)
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from inspect_channels import load_frames
from consensus.consensus import compute_boundary_layers
from collections import Counter
from enclosure.enclosure import _diffuse_enclosure, _enclosure_map
from channels_placemap.placemap_v2_precompute import _view_precompute

_ap = argparse.ArgumentParser()
_ap.add_argument('--trace-prefix', default='/tmp/z8b_trace_')
_ap.add_argument('--out', default=os.path.join(_REPO, 'docs/verification/xray_z8b'))
_ap.add_argument('--z7h-stats', default=os.path.join(_REPO, 'docs/verification/xray_z7h/stats.json'))
_args = _ap.parse_args()
OUT = _args.out
os.makedirs(OUT, exist_ok=True)
PATHS = {'cat1': 'cat1.mov', 'cat5': 'cat5.mov', 'cat3': 'cat3.mov',
         'white': 'zds_32c2f85789855cc883a8483279c75f99.mp4'}
SHEETS = {'cat1': [15,26,28,38,40,52,53,54], 'cat5': [51,236,239],
          'cat3': [100], 'white': [5,60,115]}
CLIPS = {'cat1': (12,58), 'cat5': (232,244), 'cat3': (90,100), 'white': (0,120)}
# [Build Z7g] colours match scripts/inspect_channels.py exactly:
# amber=luminance_only (1.0,0.65,0.17) cyan=colour_only (0,0.78,1.0)
# lime=texture_only (0.49,1.0,0.30) magenta=motion_only (1.0,0.30,1.0)
# white=multi_cue; shadow overlay is violet (distinct from white).
CAUSE_RGB = {0:(0,0,0), 1:(255,166,43), 2:(0,199,255), 3:(125,255,76),
             4:(255,77,255), 5:(255,255,255)}
LEGEND = ("legend: amber=luminance_only  cyan=colour_only  "
          "lime=texture_only  magenta=motion_only  white=multi_cue  "
          "violet=shadow(>0.5)")
try:
    z7g_stats = json.load(open(_args.z7h_stats))
except Exception:
    z7g_stats = {}

def flow_of(a, b):
    g0 = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY); g1 = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    return np.asarray(cv2.calcOpticalFlowFarneback(g0,g1,None,0.5,3,15,3,5,1.2,0), float)

def enc_stats(enc, mask):
    out = {'enc_p50': float(np.median(enc)), 'frac_at_1': float(np.mean(enc>=0.999)),
           'frac_ge_0.7': float(np.mean(enc>=0.7))}
    if mask is not None and mask.any() and (~mask).any():
        out['enc_contrast_in_minus_out'] = float(enc[mask].mean()-enc[~mask].mean())
        out['enc_mean_in_mask'] = float(enc[mask].mean())
        out['enc_mean_out_mask'] = float(enc[~mask].mean())
        out['frac_at_1_in_mask'] = float(np.mean(enc[mask]>=0.999))
        out['frac_at_1_out_mask'] = float(np.mean(enc[~mask]>=0.999))
        out['frac_ge_0.7_in_mask'] = float(np.mean(enc[mask]>=0.7))
        out['frac_ge_0.7_out_mask'] = float(np.mean(enc[~mask]>=0.7))
    else:
        out['enc_contrast_in_minus_out'] = None
        out['enc_mean_in_mask'] = None
        out['enc_mean_out_mask'] = None
        out['frac_at_1_in_mask'] = None
        out['frac_at_1_out_mask'] = out['frac_at_1']
        out['frac_ge_0.7_in_mask'] = None
        out['frac_ge_0.7_out_mask'] = out['frac_ge_0.7']
    at1 = enc>=0.999; H = enc.shape[0]
    out['at1_left_half_share'] = float(at1[:, :enc.shape[1]//2].sum()/max(at1.sum(),1))
    out['at1_top_half_share'] = float(at1[:H//2].sum()/max(at1.sum(),1))
    return out

def render(tag):
    d = pickle.load(open(f'{_args.trace_prefix}{tag}.pkl','rb'))
    frames = load_frames(PATHS[tag], stride=1, width=128)
    figs, places = d['figures'], d['places']
    stats = {}
    # freeze block
    fl = d['freeze_log']; ff = d['freeze_frame']
    stats[f'freeze_{tag}'] = {
        'freeze_frame': ff,
        'info_at_freeze': fl[ff]['info'] if ff is not None else None,
        'deferred_low_info_total': fl[max(fl)]['deferred'] if fl else 0,
        'bank_size_final': fl[max(fl)]['bank'] if fl else 0}
    # regime census
    acts = Counter(); reasons = Counter(); guarded = 0
    for v in d['verdicts'].values():
        acts[v['action']] += 1; reasons[v['reason']] += 1; guarded += int(v['regime_guarded'])
    stats[f'regime_{tag}'] = {'n_verdicts': len(d['verdicts']), 'actions': dict(acts),
                              'reasons': dict(reasons), 'n_regime_guarded': guarded,
                              'n_reason_regime_mismatch': reasons.get('regime_mismatch',0)}
    # [Build Z8a.1 #5] three SEPARATE counts (were collapsed):
    # motion-parallax observability from cue provenance, raster
    # presence (dord_figs), any-cue depth-order edges.
    def _mp_obs(_f):
        _ce = ((_f.get('seed_info') or {}).get('cue_edges', {}) or {})
        return int(_ce.get('motion_parallax', 0) or 0) > 0
    _n_mp = sum(1 for f in figs.values() if _mp_obs(f))
    _n_dord = sum(1 for f in figs.values() if f.get('depth_order_present'))
    _n_any = sum(1 for f in figs.values()
                 if any(((f.get('seed_info') or {}).get('cue_edges', {}) or {}).values()))
    stats[f'parallax_{tag}'] = {'motion_parallax_observable_frames': _n_mp,
                                'dord_figs': _n_dord,
                                'frames_with_any_depth_order': _n_any,
                                'total_frames': len(figs)}
    # [Build Z8a L2a] per-cue edge totals from seed_info provenance
    _ce = Counter()
    for _f in figs.values():
        for _k, _v in ((_f.get('seed_info') or {}).get('cue_edges', {}) or {}).items():
            _ce[_k] += int(_v)
    stats[f'cue_edges_{tag}'] = {'edge_totals': dict(_ce),
        'frames_with_any': sum(1 for _f in figs.values()
                               if any(((_f.get('seed_info') or {}).get('cue_edges', {}) or {}).values())),
        'frames': len(figs)}
    # sheets
    for t in SHEETS[tag]:
        f = figs.get(t)
        if f is None:
            print(f'  !! {tag} t{t} no figure'); continue
        img = frames[t]
        lay = compute_boundary_layers(img, flow=flow_of(frames[t-1], img) if t>0 else None)
        enc = f.get('enclosure')
        if enc is None:
            enc, _ = _enclosure_map(img, True, lay)
        enc = np.asarray(enc, float)
        mask = f['mask']; frac = float(mask.mean())
        pl = places.get(t)
        cap = float(np.mean(mask[pl[:,1].astype(int).clip(0,mask.shape[0]-1),
                                 pl[:,0].astype(int).clip(0,mask.shape[1]-1)])) if pl is not None and len(pl) else 0.0
        es = enc_stats(enc, mask if f['abstain_reason'] is None else None)
        si = f['seed_info'] or {}
        pooled = np.asarray(lay.colour, float) if getattr(lay,'colour',None) is not None else np.zeros(mask.shape)
        pre = np.asarray(lay.colour_pre, float) if getattr(lay,'colour_pre',None) is not None else np.zeros(mask.shape)
        # [Build Z7g] share at the ACTIVE threshold tau: fraction
        # of pooled-support pixels (colour >= tau) whose pre-pool
        # value also reaches tau.  (Z7f counted >0, which reads
        # ~1.00 everywhere because smoothed opponents are rarely
        # exactly zero.)
        _tau = 0.25
        supp = pooled >= _tau
        bleed = float(np.mean(pre[supp] >= _tau)) if supp.any() else 0.0
        cause = np.asarray(lay.cause)
        bimg = np.zeros((*mask.shape,3), np.uint8)
        for code, rgb in CAUSE_RGB.items():
            bimg[cause==code] = rgb
        sh = np.asarray(lay.shadow, float) if getattr(lay,'shadow',None) is not None else np.zeros(mask.shape)
        bimg = np.where((sh>0.5)[...,None], (bimg.astype(float)*0.4+np.array([176.,102.,255.])*0.6).astype(np.uint8), bimg)
        ncol = float(np.mean(cause==2)); multi = float(np.mean(cause==5))
        par_txt = 'present' if f.get('depth_order_present') else 'absent'
        _mp_txt = 'obs' if int(((si.get('cue_edges') or {}).get('motion_parallax', 0) or 0)) > 0 else 'abs'
        z7g = z7g_stats.get(f'{tag}_t{t:04d}')
        z7g_txt = f" | Z7h: frac={z7g['frac']:.3f} abst={z7g['abstain']}" if z7g else ''
        _sv = si.get('survival') or {}
        _pool = (_sv.get('fg_cold') + _sv.get('temporal_pool')) \
            if (_sv.get('fg_cold') is not None
                and _sv.get('temporal_pool') is not None) else 'n/a'
        _surv_txt = (f"surv matched={_sv.get('matched')} fg={_sv.get('fg_cold')} "
                     f"tmp={_sv.get('temporal_pool')} pool={_pool} app={_sv.get('n_app_ok')} "
                     f"enc={_sv.get('n_enc_ok')} lab={_sv.get('n_lab_ok')} "
                     f"clus={_sv.get('n_cluster_kept')} kept={_sv.get('kept')}"
                     f" empty_stage={si.get('empty_stage')}") if _sv else f"seeds={si.get('kept')}/{si.get('n_cand')} ({si.get('reason')})"
        d_txt = 'n/a' if es['enc_contrast_in_minus_out'] is None else f"{es['enc_contrast_in_minus_out']:.2f}"
        title = (f"{tag} t={t}: F seed_source={f['seed_source']} abstain={f['abstain_reason']} "
                 f"frac={frac:.3f} cap={cap:.3g} | encΔ(μin−μout)={d_txt} clip1={es['frac_at_1']:.2f} | dord={par_txt} mp={_mp_txt}{z7g_txt}\n"
                 f"{_surv_txt}")
        fig, axs = plt.subplots(1, 7, figsize=(15.5, 3.4))
        axs[0].imshow(img)
        _sp = si.get('seed_points') or []
        if _sp:
            _spa = np.asarray(_sp, float)
            axs[0].scatter(_spa[:,0], _spa[:,1], s=16, c='red', marker='x', linewidths=0.8)
        axs[0].set_title(f'RGB x=kept seeds ({len(_sp)})', fontsize=8)
        axs[1].imshow(bimg); axs[1].set_title(f"B pooled + shadow\nncol={ncol:.2f} multi={multi:.2f}", fontsize=8)
        p99 = np.percentile(pre, 99) if pre.size else 1.0
        axs[2].imshow(np.clip(pre/max(p99,1e-9),0,1), cmap='gray')
        axs[2].set_title(f"B colour_pre (display)\nshare@tau={bleed:.2f}", fontsize=8)
        axs[3].imshow(enc, cmap='inferno', vmin=0, vmax=1)
        _min = 'n/a' if es['enc_mean_in_mask'] is None else f"{es['enc_mean_in_mask']:.3f}"
        _mout = 'n/a' if es['enc_mean_out_mask'] is None else f"{es['enc_mean_out_mask']:.3f}"
        axs[3].set_title(f"enclosure\nμin={_min} μout={_mout} Δ=title encΔ", fontsize=8)
        axs[4].text(0.5,0.5, f"depth-order raster: {par_txt}\nmotion_parallax: {_mp_txt}", ha='center', va='center', fontsize=9)
        axs[4].set_title('real parallax raster', fontsize=8)
        ov = img.copy().astype(float)*0.45
        prob = np.asarray(f['prob'], float)
        ov[prob>0.5] = ov[prob>0.5]*0.4 + np.array([255,140,0])*0.6
        axs[5].imshow(ov.astype(np.uint8)); axs[5].set_title(f"F gain + contour\nsrc={f['seed_source']}", fontsize=8)
        ov2 = img.copy().astype(float)
        ov2[mask] = ov2[mask]*0.45 + np.array([0,180,180])*0.55
        axs[6].imshow(ov2.astype(np.uint8))
        if pl is not None and len(pl):
            axs[6].scatter(pl[:,0], pl[:,1], s=2, c='white')
        if _sp:
            _spa = np.asarray(_sp, float)
            axs[6].scatter(_spa[:,0], _spa[:,1], s=22, c='red', marker='x', linewidths=0.9)
        axs[6].set_title(f'mask+web+seeds x({len(_sp)})', fontsize=7)
        for ax in axs: ax.axis('off')
        fig.suptitle(title, fontsize=8.5)
        fig.text(0.5, 0.015, LEGEND, ha='center', fontsize=8, family='monospace')
        fig.tight_layout(rect=[0,0.05,1,0.88])
        sp = f'{OUT}/sheet_{tag}_t{t:04d}.png'
        fig.savefig(sp, dpi=100); plt.close(fig)
        stats[f'{tag}_t{t:04d}'] = {
            'seed_source': f['seed_source'], 'abstain': f['abstain_reason'],
            'frac': frac, 'capture': cap,
            'filter': {'kept': si.get('kept'), 'n_cand': si.get('n_cand'),
                       'n_enc_ok': si.get('n_enc_ok'), 'n_lab_ok': si.get('n_lab_ok'),
                       'n_app_ok': si.get('n_app_ok'), 'reason': si.get('reason')},
            'clip1_audit': es, 'dilation': {'tau': _tau, 'colour_bleed_frac_of_pooled_at_tau': bleed},
            'survival': si.get('survival'), 'empty_stage': si.get('empty_stage'),
            'parallax': {'depth_order_present': bool(f.get('depth_order_present')),
                         'motion_parallax_observable': bool(_mp_txt == 'obs')},
            'n_seed_points': len(_sp),
            # [Build Z8d Part 1 #5] per-sheet par_hard counters
            # (previously only clip-summed).
            'par_hard': {'par_hard_px': si.get('par_hard_px'),
                         'par_frontier_vetoes': si.get('par_frontier_vetoes'),
                         'par_stripped_px': si.get('par_stripped_px')},
            'border_app': si.get('border_app'),
            'n_border_app_rejected': si.get('n_border_app_rejected'),
            'border_stats': {'border_app': si.get('border_app'),
                             'n_border_app_rejected': si.get('n_border_app_rejected'),
                             'n_border_rejected': si.get('n_border_rejected')},
            'z7h_comparison': {'frac': z7g['frac'], 'abstain': z7g['abstain']} if z7g else None}
        if tag == 'white':
            _im = np.asarray(img).astype(int)
            _wall = (_im.min(axis=2) > 180) & ((_im.max(axis=2) - _im.min(axis=2)) < 25)
            if _wall.any():
                stats[f'{tag}_t{t:04d}']['white_wall'] = {
                    'wall_frac': float(_wall.mean()),
                    'ncol_wall': float(np.mean(cause[_wall] == 2)),
                    'multi_wall': float(np.mean(cause[_wall] == 5)),
                    'none_wall': float(np.mean(cause[_wall] == 0))}
        print(f'  sheet {tag} t{t}: src={f["seed_source"]} abst={f["abstain_reason"]} frac={frac:.3f} cap={cap:.3f}')
    # clip
    lo, hi = CLIPS[tag]
    h, w = frames[lo].shape[:2]
    vw = cv2.VideoWriter(f'{OUT}/clip_{tag}_F_t{lo}-{hi}.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 8, (w,h))
    src_c = Counter(); pop = 0; frs = []; caps = []; reasons = Counter(); empty_c = 0
    for t in range(lo, hi+1):
        f = figs.get(t)
        if f is None: continue
        fr = frames[t].copy().astype(float)
        prob = np.asarray(f['prob'], float)
        fr[prob>0.5] = fr[prob>0.5]*0.35 + np.array([255,140,0])*0.65
        m = f['mask']
        cont = m & ~cv2.erode(m.astype(np.uint8), np.ones((3,3),np.uint8)).astype(bool)
        fr[cont] = [0,220,220]
        fr = np.clip(fr, 0, 255).astype(np.uint8)
        lab = f"t={t} {f['seed_source']} " + (f"frac={float(m.mean()):.2f}" if f['abstain_reason'] is None else f"abstain={f['abstain_reason']}")
        cv2.putText(fr, lab, (6,16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,0), 1, cv2.LINE_AA)
        vw.write(cv2.cvtColor(np.clip(fr,0,255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        src_c[f['seed_source']] += 1
        r = (f['seed_info'] or {}).get('reason')
        reasons[r] += 1
        if r == 'empty_candidates': empty_c += 1
        if f['abstain_reason'] is None:
            pop += 1; frs.append(float(m.mean()))
            pl = places.get(t)
            if pl is not None and len(pl):
                caps.append(float(np.mean(m[pl[:,1].astype(int).clip(0,h-1), pl[:,0].astype(int).clip(0,w-1)])))
    vw.release()
    stats[f'clip_{tag}'] = {'range': [lo,hi], 'n_frames': hi-lo+1, 'popped': pop,
        'abstained': hi-lo+1-pop, 'seed_source_breakdown': dict(src_c),
        'filter_reasons': dict(reasons), 'empty_candidates': empty_c,
        'median_frac_popped': float(np.median(frs)) if frs else None,
        'median_capture_popped': float(np.median(caps)) if caps else None,
        'motion_parallax_observable_frames': sum(
            1 for t in range(lo,hi+1)
            if int((((figs.get(t,{}).get('seed_info') or {}).get('cue_edges', {}) or {}).get('motion_parallax', 0) or 0)) > 0),
        'dord_figs': sum(1 for t in range(lo,hi+1) if figs.get(t,{}).get('depth_order_present')),
        'par_hard': {
            'par_hard_px_total': sum(int((figs.get(t,{}).get('seed_info') or {}).get('par_hard_px', 0) or 0) for t in range(lo,hi+1)),
            'par_frontier_vetoes_total': sum(int((figs.get(t,{}).get('seed_info') or {}).get('par_frontier_vetoes', 0) or 0) for t in range(lo,hi+1)),
            'par_stripped_px_total': sum(int((figs.get(t,{}).get('seed_info') or {}).get('par_stripped_px', 0) or 0) for t in range(lo,hi+1)),
            'frames_with_par_report': sum(1 for t in range(lo,hi+1) if 'par_hard_px' in (figs.get(t,{}).get('seed_info') or {}))}}
    print(f'  clip {tag} t{lo}-{hi}: popped {pop}/{hi-lo+1} {dict(src_c)}')
    return stats

def render_parallax_strip():
    """[Build Z8a.1 #1] synthetic parallax honesty strip:
    (a) lateral two-plane pan + VERIFIED EgoObs -> parallel flow
    ABSTAINS yaw_translation_ambiguity, 0 edges (the Z8a shortcut
    is closed: ego fit alone cannot witness no-rotation);
    (b) same flow + independent gyro witness -> observable,
    near>far sign-correct (raster shown);
    (c) convergent radial two-plane flow -> observable sign-
    correct WITHOUT any gyro witness (FOE branch);
    (d) pure yaw -> ego PLANAR_2D, dorsal abstains (0 false edges)."""
    from contracts.contracts import Place, PlaceMap, PlaceReadouts
    from motion_ego_rigidity.dorsal import MotionField, Flow, GlobalMotion, motion_parallax_order, tracked
    from motion_ego_rigidity.ego import EgoRegime, classify_ego_regime
    from figure.figure import build_figure, rasterize_depth_order, seeds_from_points
    rng = np.random.default_rng(7)
    near = np.c_[rng.uniform(30, 610, 30), rng.uniform(30, 450, 30)]
    far = np.c_[rng.uniform(30, 610, 30), rng.uniform(30, 450, 30)]
    prev = np.vstack([near, far]); cur = prev.copy()
    cur[:30] += [12., 0.]; cur[30:] += [4., 0.]
    cur += rng.normal(0, 0.08, cur.shape)
    obs = classify_ego_regime(prev, cur, np.ones(len(prev), bool), (640, 480), noise_px=0.35)
    ids = [f"p{i}" for i in range(60)]
    places = tuple(Place(i, "v", "o", "sample", tuple(map(float, a)), (320., 240.), 200., 0., 0., 0., 0., 3, 8) for i, a in zip(ids, prev))
    ro = tuple(PlaceReadouts(i, (0.,)*17, (0.,)*8, (0.,)*10, (0.,)*24) for i in ids)
    pm = PlaceMap("v", "o", (320., 240.), 200., 30., places, ro)
    disp = {ids[i]: tuple(cur[i]-prev[i]) for i in range(60)}
    field = tracked(pm, disp)
    fw0 = {p: 0.0 for p in ids}
    cue_verified = motion_parallax_order(pm, field, GlobalMotion((320., 240.)), obs, fg_weights=fw0)
    cue_gyro = motion_parallax_order(pm, field, GlobalMotion((320., 240.)), obs, fg_weights=fw0, gyro_omega=(0.0, 0.0))
    cue_bare = motion_parallax_order(pm, field, GlobalMotion((320., 240.)), EgoRegime.TRANSLATION_PARALLAX, fg_weights=fw0)
    def _sign(cue):
        ok = tot = 0
        for e in cue.ordinal_edges:
            i, j = int(e.near_id[1:]), int(e.far_id[1:]); tot += 1; ok += int(i < 30 and j >= 30)
        return ok, tot
    ok_g, tot_g = _sign(cue_gyro)
    dord = rasterize_depth_order(cue_gyro, pm.places, (480, 640), support_radius=30.) if cue_gyro.observable else None
    # (c) convergent radial two-plane flow about the centre
    cen = np.array([320., 240.])
    cur_r = prev.copy()
    cur_r[:30] = cen + 1.05 * (prev[:30] - cen)
    cur_r[30:] = cen + 1.015 * (prev[30:] - cen)
    cur_r += rng.normal(0, 0.08, cur_r.shape)
    field_r = tracked(pm, {ids[i]: tuple(cur_r[i]-prev[i]) for i in range(60)})
    cue_rad = motion_parallax_order(pm, field_r, GlobalMotion((320., 240.)), obs, fg_weights=fw0)
    ok_r, tot_r = _sign(cue_rad)
    dord_r = rasterize_depth_order(cue_rad, pm.places, (480, 640), support_radius=30.) if cue_rad.observable else None
    # (d) pure yaw
    th = 0.02; Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    prev_y = prev[:40].copy()
    cur_y = (prev_y-cen)@Rm.T + cen + np.array([2., 0.]) + rng.normal(0, 0.08, prev_y.shape)
    obs_y = classify_ego_regime(prev_y, cur_y, np.ones(40, bool), (640, 480), noise_px=0.35)
    ids_y = [f"p{i}" for i in range(40)]
    pm_y = PlaceMap("v", "o", (320., 240.), 200., 30., places[:40], ro[:40])
    field_y = tracked(pm_y, {ids_y[i]: tuple(cur_y[i]-prev_y[i]) for i in range(40)})
    cue_y = motion_parallax_order(pm_y, field_y, GlobalMotion((320., 240.)), obs_y, fg_weights={p: 0.0 for p in ids_y})
    fig, axs = plt.subplots(1, 4, figsize=(19, 5))
    axs[0].set_facecolor("black")
    for i, a in enumerate(prev):
        c = "red" if i < 30 else "cyan"
        axs[0].plot(a[0], a[1], "o", color=c, ms=4)
        axs[0].arrow(a[0], a[1], (cur[i,0]-prev[i,0])/3, 0, color=c, head_width=3)
    axs[0].set_xlim(0, 640); axs[0].set_ylim(480, 0); axs[0].axis("off")
    axs[0].set_title(f"(a) lateral pan flow\nverified EgoObs: {cue_verified.abstain_reason} edges={len(cue_verified.ordinal_edges)}\nbare label: {cue_bare.abstain_reason}", fontsize=9)
    axs[1].imshow(dord, cmap="RdBu_r", vmin=-1, vmax=1) if dord is not None else axs[1].imshow(np.zeros((480,640)))
    axs[1].axis("off"); axs[1].set_title(f"(b) + gyro witness: observable={cue_gyro.observable}\nedges={len(cue_gyro.ordinal_edges)} sign={ok_g}/{tot_g}", fontsize=9)
    axs[2].imshow(dord_r, cmap="RdBu_r", vmin=-1, vmax=1) if dord_r is not None else axs[2].imshow(np.zeros((480,640)))
    axs[2].axis("off"); axs[2].set_title(f"(c) convergent radial, no gyro: {cue_rad.abstain_reason}\nobs={cue_rad.observable} edges={len(cue_rad.ordinal_edges)} sign={ok_r}/{tot_r}", fontsize=9)
    axs[3].set_facecolor("black")
    for i, a in enumerate(prev_y):
        axs[3].plot(a[0], a[1], "o", color="yellow", ms=4)
        v = cur_y[i]-prev_y[i]; axs[3].arrow(a[0], a[1], v[0]/3, v[1]/3, color="yellow", head_width=3)
    axs[3].set_xlim(0, 640); axs[3].set_ylim(480, 0); axs[3].axis("off")
    axs[3].set_title(f"(d) pure yaw -> ego {obs_y.regime.name}\ndorsal: {cue_y.abstain_reason} edges={len(cue_y.ordinal_edges)}", fontsize=9)
    fig.suptitle("Z8a.1 synthetic parallax honesty: parallel shortcut OFF (gyro witness only), convergent FOE branch live, pure yaw abstains (near != figure)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = f"{OUT}/synthetic_parallax_strip.png"
    fig.savefig(out, dpi=110); plt.close(fig)
    print(f"  parallax strip -> {out} verified_abstain={cue_verified.abstain_reason} gyro_edges={len(cue_gyro.ordinal_edges)} sign={ok_g}/{tot_g} radial_obs={cue_rad.observable} sign_r={ok_r}/{tot_r}")
    return {"verified_obs_abstain": cue_verified.abstain_reason,
            "verified_obs_edges": len(cue_verified.ordinal_edges),
            "bare_label_abstain": cue_bare.abstain_reason,
            "gyro_observable": bool(cue_gyro.observable),
            "gyro_n_edges": len(cue_gyro.ordinal_edges),
            "gyro_sign_correct": ok_g, "gyro_sign_total": tot_g,
            "radial_observable": bool(cue_rad.observable),
            "radial_abstain": cue_rad.abstain_reason,
            "radial_n_edges": len(cue_rad.ordinal_edges),
            "radial_sign_correct": ok_r, "radial_sign_total": tot_r,
            "yaw_ego_regime": obs_y.regime.name, "yaw_dorsal_abstain": cue_y.abstain_reason,
            "yaw_edges": len(cue_y.ordinal_edges)}

def render_l3_strip():
    """[Build Z8a L3] clipped-white readout: COLOUR blind at the paw
    (COLOUR[7]=1) while luminance validity keeps BOUNDARY[16]>0.05
    at the rim and STRUCTURE nonzero."""
    import types as _t
    import channels_placemap.placemap as PM
    import fixed_features.frontend as FE
    from fixed_features.filters import linear_grey
    h, w = 192, 256
    rng = np.random.default_rng(11)
    img = np.full((h, w, 3), 128, dtype=np.uint8)
    img = np.clip(img.astype(float) + rng.normal(0, 6, (h, w, 1)), 0, 255).astype(np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    blob = (xx-128)**2 + (yy-96)**2 <= 30**2
    img[blob] = (255, 255, 255)
    anchors, sigs, nodes = {}, {}, []; u = 0
    # [Stage7] grid step 8 -> 5: placemap place selection now
    # accepts only 57/713 anchors on this synthetic scene (< the
    # 100-place minimum, was passing when authored); step 5
    # accepts 141.  Synthetic probe only -- no production path.
    for y in range(8, h-4, 5):
        for x in range(8, w-4, 5):
            anchors[u] = (float(x), float(y)); cls = "Corner" if (x+y) % 2 == 0 else "Blob"
            sigs[u] = (cls, _t.SimpleNamespace(class_=cls.upper()))
            nodes.append(_t.SimpleNamespace(x=float(x), y=float(y), activity=0.5, theta=0.2, coh=0.7, scale_index=0, chroma=(0.0, 0.0))); u += 1
    field = _t.SimpleNamespace(nodes=tuple(nodes), maps={})
    graph = _t.SimpleNamespace(subgraph=_t.SimpleNamespace(anchor_of_node=anchors), sigs=sigs, node_positions={})
    pm = PM.build_place_map("unused", view_id="s:0", object_id="o/1", view_input=FE.ViewInput(FE.ViewFields(img, field), graph), descriptor_version="v1")  # [Part 3] was "v2"
    reads = {r.place_id: r for r in pm.readouts}
    rim_b16 = 0.0; centre_col7 = None; struct_rim = 0.0
    for p in pm.places:
        d = float(np.hypot(p.anchor[0]-128, p.anchor[1]-96)); r = reads[p.place_id]
        if d <= 10 and centre_col7 is None: centre_col7 = float(r.colour[7])
        if 20 <= d <= 42:
            rim_b16 = max(rim_b16, float(r.boundary[16])); struct_rim = max(struct_rim, float(np.linalg.norm(r.structure)))
    pc = _view_precompute(linear_grey(img), img, 8.0)  # [S2.2-4] bright_uniform_border kwarg removed
    fig, axs = plt.subplots(1, 4, figsize=(16, 4))
    axs[0].imshow(img); axs[0].set_title("clipped white paw on mid-grey", fontsize=9)
    axs[1].imshow(pc["valid"].astype(float), cmap="gray", vmin=0, vmax=1); axs[1].set_title(f"valid (luminance) centre={bool(pc['valid'][96,128])}", fontsize=9)
    axs[2].imshow(pc["valid_col"].astype(float), cmap="gray", vmin=0, vmax=1); axs[2].set_title(f"valid_col centre={bool(pc['valid_col'][96,128])}", fontsize=9)
    axs[3].imshow(pc["mag"], cmap="inferno"); axs[3].set_title(f"DiZenzo mag (lum grads on)\nrim BOUNDARY[16] max={rim_b16:.3f}", fontsize=9)
    for ax in axs: ax.axis("off")
    fig.suptitle(f"Z8b L3 decoupling: COLOUR[7]={centre_col7} (blind) | rim BOUNDARY[16]={rim_b16:.3f} | STRUCTURE norm={struct_rim:.3f}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    out = f"{OUT}/synthetic_l3_strip.png"
    fig.savefig(out, dpi=110); plt.close(fig)
    print(f"  L3 strip -> {out} col7={centre_col7} rimB16={rim_b16:.3f}")
    return {"centre_valid": bool(pc["valid"][96, 128]), "centre_valid_col": bool(pc["valid_col"][96, 128]),
            "centre_COLOUR7": centre_col7, "rim_BOUNDARY16_max": rim_b16, "rim_STRUCTURE_max": struct_rim}

def render_enclosure_strip():
    """[Build Z7h] synthetic screened-Poisson probe strip: edge map
    (top) and production _diffuse_enclosure output (bottom) for the
    calibration scenes.  Numbers in stats['synthetic_enclosure_probe']
    are computed through the production path."""
    HH, WW = 96, 128
    yy, xx = np.mgrid[0:HH, 0:WW]
    rC = np.sqrt((xx - 64) ** 2 + (yy - 48) ** 2)
    def ring(cx, cy, rad, val=1.0, gap=None):
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        e = np.zeros((HH, WW)); m = np.abs(rr - rad) <= 1.5
        if gap is not None:
            ang = np.degrees(np.arctan2(yy - cy, xx - cx))
            m &= ~((ang > gap[0]) & (ang < gap[1]))
        e[m] = val
        return e
    scenes = {}
    scenes['empty'] = np.zeros((HH, WW))
    b = np.zeros((HH, WW)); b[48, 40:89] = 1.0; scenes['bar_h'] = b
    b = np.zeros((HH, WW)); b[24:73, 64] = 1.0; scenes['bar_v'] = b
    scenes['ring_r6'] = ring(64, 48, 6)
    scenes['ring_r15'] = ring(64, 48, 15)
    scenes['ring_r28'] = ring(64, 48, 28)
    scenes['offcenter_r15'] = ring(32, 32, 15)
    scenes['open_C_r15'] = ring(64, 48, 15, gap=(-30, 30))
    scenes['soft_ring_0.5'] = ring(64, 48, 15, val=0.5)
    scenes['soft_ring_0.25'] = ring(64, 48, 15, val=0.25)
    e = ring(64, 48, 15); e[32:35, 63:66] = 0.0; scenes['ring_gap_3px'] = e
    scenes['border_touch_r18'] = ring(18, 18, 18)
    rng = np.random.default_rng(0)
    e = np.zeros((HH, WW))
    for _ in range(40):
        y, x = rng.integers(4, 92), rng.integers(4, 124)
        ln = int(rng.integers(2, 7)); v = float(rng.uniform(0.15, 0.30))
        if rng.random() < 0.5: e[y, x:x + ln] = v
        else: e[y:y + ln, x] = v
    scenes['clutter_speckles'] = e
    names = list(scenes)
    stats = {}
    fig, axs = plt.subplots(2, len(names), figsize=(2.1 * len(names), 4.6))
    for j, name in enumerate(names):
        edge = scenes[name]
        enc = _diffuse_enclosure((HH, WW), edge)
        axs[0][j].imshow(edge, cmap='gray', vmin=0, vmax=1)
        axs[0][j].set_title(name, fontsize=8)
        axs[1][j].imshow(enc, cmap='inferno', vmin=0, vmax=1)
        s = {}
        if name == 'empty':
            s['max'] = float(enc.max()); lab = f"max={s['max']:.3f}"
        elif name in ('bar_h', 'bar_v'):
            beh = enc[(yy >= 68) & (xx >= 40) & (xx < 89) & (yy < 88)] if name == 'bar_h' \
                else enc[(xx >= 84) & (yy >= 24) & (yy < 73) & (xx < 124)]
            s['p95_all'] = float(np.percentile(enc, 95))
            s['behind_p95'] = float(np.percentile(beh, 95))
            s['behind_max'] = float(beh.max())
            lab = f"beh p95={s['behind_p95']:.3f}"
        elif name.startswith('ring_r'):
            rad = int(name[6:]); inn = enc[rC <= rad * 0.5]
            s['in_mean'] = float(inn.mean())
            s['plateau_spread_p95_p5'] = float(np.percentile(inn, 95) - np.percentile(inn, 5))
            s['out_max'] = float(enc[rC >= rad + 8].max())
            lab = f"in={s['in_mean']:.2f} spr={s['plateau_spread_p95_p5']:.2f}"
        elif name == 'offcenter_r15':
            ro = np.sqrt((xx - 32) ** 2 + (yy - 32) ** 2)
            inn = enc[ro <= 7]; out = enc[ro >= 23]
            s['in_mean'] = float(inn.mean())
            s['plateau_spread_p95_p5'] = float(np.percentile(inn, 95) - np.percentile(inn, 5))
            s['out_mean'] = float(out.mean()); s['out_p95'] = float(np.percentile(out, 95))
            lab = f"in={s['in_mean']:.2f} outμ={s['out_mean']:.3f}"
        elif name == 'open_C_r15':
            s['in_mean'] = float(enc[rC <= 5].mean()); lab = f"in={s['in_mean']:.2f} (closed 0.83)"
        elif name.startswith('soft_ring'):
            s['contrast_in_minus_out'] = float(enc[rC <= 7].mean() - enc[rC >= 23].mean())
            lab = f"contrast={s['contrast_in_minus_out']:.2f}"
        elif name == 'ring_gap_3px':
            s['in_mean'] = float(enc[rC <= 7].mean()); lab = f"in={s['in_mean']:.2f}"
        elif name == 'border_touch_r18':
            rb = np.sqrt((xx - 18) ** 2 + (yy - 18) ** 2)
            s['in_mean'] = float(enc[rb <= 8].mean()); lab = f"in={s['in_mean']:.2f}"
        elif name == 'clutter_speckles':
            s['mean'] = float(enc.mean()); s['p95'] = float(np.percentile(enc, 95)); s['max'] = float(enc.max())
            lab = f"mean={s['mean']:.3f} p95={s['p95']:.2f}"
        axs[1][j].set_title(lab, fontsize=8)
        stats[name] = s
    for ax in axs.ravel(): ax.axis('off')
    fig.suptitle('synthetic screened-Poisson enclosure probe [Z7h]: edge (top) -> enclosure (bottom); '
                 'no box shadows / wakes; plateaus flat', fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = f"{OUT}/synthetic_enclosure_strip.png"
    fig.savefig(out, dpi=100); plt.close(fig)
    print(f"  enclosure strip -> {out}")
    return stats

allstats = {}
for tag in ('cat1','cat5','cat3','white'):
    print(f'== {tag}')
    allstats.update(render(tag))
allstats['synthetic_parallax'] = render_parallax_strip()
allstats['synthetic_l3_decoupling'] = render_l3_strip()
allstats['synthetic_enclosure_probe'] = render_enclosure_strip()
json.dump(allstats, open(f'{OUT}/stats.json','w'), indent=1)
print('ALL RENDER DONE ->', OUT)
