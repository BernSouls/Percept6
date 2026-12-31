"""Upgrade #3 harness v3: argv synthetic|video. Sub-pixel transforms,
position-match jumps + readout-NN TPR. dphi for rot25 = -25deg (cv2).
[Commit H note] the "tensor"/"tensor_pol" modes were removed when the
candidate was dropped (Upgrade #3), so this script now runs the radial
mode only unless the wiring is restored from commit 168efea^.
[Post-H fixup] docstring close repaired (a premature triple-quote
from the H-note insertion made lines 1-6 a SyntaxError); one valid
docstring now.
"""
import math, os, sys, tempfile
os.environ.setdefault("PERCEPT_GRAPH_CACHE", "/tmp/u3_cache")
import cv2
import numpy as np
sys.path.insert(0, "/home/user/Percept6")
from channels_placemap.placemap import build_place_map
import contracts.contracts as CT

TMP = os.environ.get("U3_TMP", tempfile.mkdtemp(prefix="u3c_"))
def build(img, view, mode):
    p = os.path.join(TMP, f"{view}_{mode}.png")
    if not os.path.exists(p):
        cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return build_place_map(p, view_id=view, object_id="o", frame_mode=mode)

def scene(seed):
    rng = np.random.default_rng(seed)
    img = np.full((240, 240, 3), 205, np.uint8)
    yy, xx = np.mgrid[0:240, 0:240]
    for _ in range(14):
        cx, cy = rng.uniform(30, 210, 2); rx, ry = rng.uniform(8, 34, 2)
        th = rng.uniform(0, math.pi)
        u = np.cos(th)*(xx-cx) + np.sin(th)*(yy-cy)
        v = -np.sin(th)*(xx-cx) + np.cos(th)*(yy-cy)
        img[(u/rx)**2 + (v/ry)**2 <= 1.0] = rng.integers(30, 200, 3)
    for _ in range(10):
        x0, y0 = rng.integers(10, 220, 2)
        img[y0:y0+3, x0:x0+rng.integers(8, 40)] = rng.integers(0, 255)
    return img

def wrap(d): return (d + math.pi) % (2*math.pi) - math.pi

def scaled_vec(r):
    out = []
    for ch, attr in (("BOUNDARY","boundary"), ("COLOUR","colour"),
                     ("SURFACE","surface"), ("STRUCTURE","structure")):
        v = np.asarray(getattr(r, attr), float)
        s = np.array(CT.READOUT_SCALES[ch][:len(v)])
        out.append(v / np.maximum(s, 1e-9))
    return np.concatenate(out)

def evaluate(pa, pb, tf_xy, dphi, tol):
    B = np.array([p.anchor for p in pb.places])
    VB = np.array([scaled_vec(r) for r in pb.readouts])
    devs, hits, tot = [], 0, 0
    for i, p in enumerate(pa.places):
        q = np.array(tf_xy(*p.anchor))
        d = np.hypot(B[:,0]-q[0], B[:,1]-q[1])
        k = int(np.argmin(d))
        if d[k] > tol: continue
        tot += 1
        devs.append(abs(wrap(pb.places[k].frame_angle - p.frame_angle - dphi)))
        va = scaled_vec(pa.readouts[i])
        j = int(np.argmin(np.sum((VB - va)**2, axis=1)))
        hits += int(j == k)
    if not tot: return None
    return tot, float(np.mean([x > math.radians(45) for x in devs])), hits/tot

MODES = ["radial", "tensor", "tensor_pol"]
if sys.argv[1] == "synthetic":
    H = W = 240
    def tf_subpix(im):
        M = np.float32([[1,0,2.3],[0,1,-1.7]])
        return cv2.warpAffine(im, M, (W,H), borderValue=(205,205,205))
    def tf_rot25(im):
        M = cv2.getRotationMatrix2D((W/2,H/2), 25, 1.0)
        return cv2.warpAffine(im, M, (W,H), borderValue=(205,205,205))
    c, s = math.cos(math.radians(25)), math.sin(math.radians(25))
    #: [Commit H correction] cv2.getRotationMatrix2D(+25deg) moves points
    #: by -25deg in atan2(dy,dx) image convention (verified by probe:
    #: (80,50)->(77,37) about (50,50)).  The original harness paired
    #: R(+25) tf_xy with dphi=+25 (self-consistent but mirrored vs cv2,
    #: so rot25 position matches were spurious).  Correct transform:
    #: R(-25) offsets, dphi=-25deg.
    TRANSFORMS = [
        ("subpix", tf_subpix, lambda x,y: (x+2.3, y-1.7), 0.0),
        ("rot25", tf_rot25, lambda x,y: (c*(x-W/2)+s*(y-H/2)+W/2, -s*(x-W/2)+c*(y-H/2)+H/2), -math.radians(25)),
        ("invert", lambda im: 255-im, lambda x,y: (x,y), 0.0),
    ]
    agg = {}
    for seed in (1, 2, 3):
        img = scene(seed)
        bases = {m: build(img, "a", m) for m in MODES}
        for tname, timg, txy, dphi in TRANSFORMS:
            img2 = timg(img)
            for mode in MODES:
                try:
                    pb = build(img2, "b", mode)
                except Exception as e:
                    print("FAIL", seed, tname, mode, type(e).__name__, str(e)[:70], flush=True); continue
                r = evaluate(bases[mode], pb, txy, dphi, tol=4.0)
                if r:
                    a = agg.setdefault((tname, mode), [0, 0.0, 0.0])
                    a[0] += r[0]; a[1] += r[1]*r[0]; a[2] += r[2]*r[0]
                    print(f"s{seed} {tname:7s} {mode:11s} n={r[0]:4d} jumps={r[1]:.3f} TPR={r[2]:.3f}", flush=True)
    print("\n=== AGG synthetic ===")
    for tname, *_ in TRANSFORMS:
        s_ = f"{tname:8s}"
        for mode in MODES:
            n, jw, tw = agg.get((tname, mode), [0,0,0])
            s_ += f" | {mode}: n={n} jumps={jw/max(n,1):.3f} TPR={tw/max(n,1):.3f}"
        print(s_)
else:
    cap = cv2.VideoCapture("/home/user/Percept6/cat1.mov")
    frames = []
    while len(frames) < 7:
        ok, fr = cap.read()
        if not ok: break
        fr = cv2.resize(fr, (480, 270))
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    print(f"video frames: {len(frames)}", flush=True)
    for mode in MODES:
        pms = []
        for i, fr in enumerate(frames):
            try: pms.append(build(fr, f"v{i}", mode))
            except Exception as e:
                print("VFAIL", mode, i, type(e).__name__, str(e)[:60], flush=True); pms.append(None)
        n = jw = tw = 0
        for i in range(len(pms)-1):
            if pms[i] is None or pms[i+1] is None: continue
            r = evaluate(pms[i], pms[i+1], lambda x,y: (x,y), 0.0, tol=12.0)
            if r: n += r[0]; jw += r[1]*r[0]; tw += r[2]*r[0]
        print(f"{mode:11s} n={n} jumps={jw/max(n,1):.3f} TPR={tw/max(n,1):.3f}", flush=True)
