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
