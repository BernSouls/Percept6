"""[Phase A2] Z9.5 scoreboard trace generator (reconstructed protocol).

Modeled on scripts/make_traces_z8b.py (identical runner flags,
windows, enrollment, LK/bg-fg split) with the Z9.5 stage variants:
  unp   unprompted (fg_mask=None)                      -> unp_{tag}.pkl
  pro   prompted: corrected GT mask (nearest sampled GT
        frame, docs/verification/iou_masks/<tag>/) as fg_mask
        from t0 until slot-0 freeze (bank non-empty),
        cap 60 frames, then unprompted                -> pro_{tag}.pkl
  boff  unprompted with border appearance modes
        monkeypatched OFF (witness absent)            -> boff_{tag}.pkl
Env: Z95_TRACE_PREFIX (default /tmp/z95_traces/),
     ABLATE=F1  legacy many-to-one unbounded nearest-place
     assignment replacing greedy_place_assignment (F1 site
     runner.py assignment only; lk prune kept -- see report).
Usage: python scripts/make_traces_z95.py <mode> <tag> [...]
"""
import os
import pickle
import sys
import tempfile
import time
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, 'scripts'))
import cv2  # noqa: E402
cv2.setNumThreads(1)
import numpy as np  # noqa: E402
from inspect_channels import load_frames  # noqa: E402
import pc_eval_video as PEV  # noqa: E402
from motion_ego_rigidity.accumulate import Evidence
import orchestrator.runner as R

MODE = os.environ.get('Z95_MODE', 'unp')
ABLATE = os.environ.get('ABLATE', '')

if MODE == 'boff':
    import figure.figure as _fig
    _fig.border_appearance_modes = lambda *a, **k: None

if ABLATE == 'F1':
    def _legacy_greedy(pred_pts, anchors, radius):
        """Pre-F1 assignment: nearest anchor per row, many-to-one,
        unbounded (radius ignored)."""
        out = {}
        if not len(anchors) or not len(pred_pts):
            return out
        A = np.asarray(anchors, float)
        for k, pp in enumerate(pred_pts):
            d = np.hypot(A[:, 0] - float(pp[0]), A[:, 1] - float(pp[1]))
            out[k] = int(np.argmin(d))
        return out
    R.greedy_place_assignment = _legacy_greedy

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
GT_DIR = os.path.join(_REPO, 'docs', 'verification', 'iou_masks')


def _gt_masks(tag, shape):
    """{frame: bool mask at frame shape} from sampled GT masks."""
    out = {}
    d = os.path.join(GT_DIR, tag)
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if not fn.lower().endswith('.png'):
            continue
        try:
            t = int(fn.rsplit('.', 1)[0].lstrip('t'))
        except ValueError:
            continue
        m = cv2.imread(os.path.join(d, fn), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        m = cv2.resize(m, (shape[1], shape[0]),
                       interpolation=cv2.INTER_NEAREST)
        out[t] = m > 127
    return out


def run(tag):
    frames = load_frames(PATHS[tag], stride=1, width=128)
    tmax = min(WINDOWS[tag], len(frames))
    gt = _gt_masks(tag, frames[0].shape[:2]) if MODE == 'pro' else {}
    gt_ts = sorted(gt)
    tmp = tempfile.mkdtemp(prefix=f'z95_trace_{MODE}_{tag}_')
    stored, view0 = PEV.enroll(frames, tag, tmp, )
    from orchestrator.runner import Stage1Runner
    r = Stage1Runner([stored], llr_profile=PEV.harness_profile(),
                     enable_ego_gate=True, enable_rigidity_2d=True,
                     allow_ordinal_depth_edges=True,
                     enable_top_down_feedback=True)
    r.controller.ports.accumulate_2d = Evidence(r._score)
    tr = PEV.LKTracks()
    tr.seed_from_graph(view0.graph.subgraph.anchor_of_node)
    figs, verdicts, freeze_log, places_log = {}, {}, {}, {}
    SNAPS.clear()
    crashes = 0
    t0 = time.time()
    frozen = False
    for t in range(tmax):
        T['t'] = t
        fr = frames[t]
        if t == 0:
            prev_xy = cur_xy = np.zeros((0, 2))
            bg = np.zeros(0, bool)
            fg = []
            ids = []
        else:
            ids, prev_xy, cur_xy, ages = tr.step(
                PEV._track_gray(frames[t - 1]), PEV._track_gray(fr))
            bt, _ = PEV._border_textured(PEV._track_gray(fr))
            if len(ids):
                bg, _m = PEV.split_bg_fg(
                    prev_xy, cur_xy, ages, (fr.shape[1], fr.shape[0]),
                    bg_disp_px=1.0, seed=t, border_textured=bt,
                    return_mode=True)
            else:
                bg = np.zeros(0, bool)
            fg = [i for i, b in zip(ids, bg) if not b]
            if isinstance(_m, str) and _m.startswith("abstain"):
                fg = []
        fg_mask = None
        if MODE == 'pro' and not frozen and t < 60 and gt_ts:
            nt = min(gt_ts, key=lambda g: (abs(g - t), g))
            fg_mask = gt[nt]
        try:
            r.step_frame(image=fr, prev_xy=prev_xy, cur_xy=cur_xy,
                         bg_mask=bg, tracked_ids=fg, bg_tracked_ids=ids,
                         view_id=f'tracked:{t}', object_id=tag,
                         depths=None,
                         prev_graph=view0.graph if t == 0 else None,
                         fg_mask=fg_mask, R_cam_part=None, c_cam=None,
                         ref_dist=None, part_id='part')
        except Exception:
            crashes += 1
            print(f'[{tag}] t={t} CRASH', flush=True)
            traceback.print_exc()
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
                       'depth_order_present':
                           getattr(r, 'last_depth_order', None) is not None}
        v = getattr(r, 'last_attention_verdict', None)
        if v is not None:
            verdicts[t] = {'action': v.action, 'reason': v.reason,
                           'regime_guarded': bool(v.regime_guarded),
                           'median': v.median_score}
        attn = getattr(r, '_attn', None)
        freeze_log[t] = {
            'info': getattr(attn, 'last_freeze_info', None) if attn else None,
            'deferred': int(getattr(attn, 'deferred_low_info', 0) or 0)
            if attn else 0,
            'deferred_warmup': int(getattr(attn, 'deferred_warmup', 0) or 0)
            if attn else 0,
            'streak': int(getattr(attn, 'freeze_streak', 0) or 0)
            if attn else 0,
            'bank': int(attn.bank_size) if attn else 0}
        if freeze_log[t]['bank'] > 0:
            frozen = True
        pm = getattr(r, 'current_map', None)
        if pm is not None:
            try:
                places_log[t] = np.asarray(
                    [tuple(map(float, p.anchor)) for p in pm.places], float)
            except Exception:
                pass
        if t % 20 == 0:
            print(f'[{tag}] t={t} elapsed={time.time() - t0:.0f}s '
                  f'crashes={crashes}', flush=True)
    bank = list(getattr(r._attn, '_bank', [])) \
        if getattr(r, '_attn', None) else []
    freeze_frame = next((t for t in sorted(freeze_log)
                         if freeze_log[t]['bank'] > 0), None)
    out = {'tag': tag, 'frames_run': tmax, 'crashes': crashes,
           'mode': MODE, 'ablate': ABLATE,
           # [Stage A] stats.json metadata provenance (was absent:
           # assembler defaults prompted=False/border=None/l10=None
           # on every row).  L10 ego-exclusion is the unconditional
           # sole path in runner.py ([Part 4] `if True:`), hence
           # True for every production trace this driver makes.
           'prompted': bool(MODE == 'pro'),
           'border_witness': bool(MODE != 'boff'),
           'l10_enabled': True,
           'freeze_frame': freeze_frame, 'figures': figs,
           'verdicts': verdicts, 'freeze_log': freeze_log,
           'places': places_log,
           'snapshots': {t: s for t, s in SNAPS.items()}, 'bank': bank}
    _pfx = os.environ.get('Z95_TRACE_PREFIX', '/tmp/z95_traces/')
    os.makedirs(_pfx, exist_ok=True)
    pkl = f'{_pfx}{MODE}_{tag}.pkl'
    pickle.dump(out, open(pkl, 'wb'))
    print(f'[{tag}] DONE mode={MODE} ablate={ABLATE} snaps={len(SNAPS)} '
          f'figs={len(figs)} bank={len(bank)} freeze={freeze_frame} '
          f'crashes={crashes} total={time.time() - t0:.0f}s -> {pkl}',
          flush=True)


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('usage: make_traces_z95.py <unp|pro|boff> <tag> [...]',
              file=sys.stderr)
        raise SystemExit(2)
    MODE = sys.argv[1]
    assert MODE in ('unp', 'pro', 'boff'), MODE
    # re-apply mode patches that depend on argv (boff) in-process
    if MODE == 'boff':
        import figure.figure as _fig
        _fig.border_appearance_modes = lambda *a, **k: None
    for tag in sys.argv[2:]:
        run(tag)
    print('ALL TRACES DONE', flush=True)
