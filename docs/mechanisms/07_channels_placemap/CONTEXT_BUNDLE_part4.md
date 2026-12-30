### caller `p6ext/runner.py:12-40` (references `build_channel_geometries`)

```python
from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import frontend
from matching.m70 import query_weighting as QW
from matching.m70.camera_adapter import validate_rotation
from matching.m70 import bundle3d as _bundle3d
from matching.m70 import dorsal as _dorsal
from matching.m70.continuity import build_channel_geometries, extract_form_cues
from matching.m70.contracts import CHANNELS, PlaceMap
from matching.m70.correspondence import NoCorrespondence, match_pair
from matching.m70.correspondence_score import _unified_channel_sum
from matching.m70.placemap import build_place_map
from matching.m70.verify3d import (cloud_depth_order_edges,
                                   depth_order_agreement, planar_twin,
                                   verify_cloud)
from perception.local_difference import DenseField

from .accumulate import Evidence
from .adapters import require_frame, verify_anchor
from .deform import DeformGraph, fit_similarity_2d
from .ego import EgoRegime, classify_ego_regime, estimate_ego
from .keyframe import (AnchorResult, KeyframeController, PartObs, Ports,
```

### caller `p6ext/runner.py:160-188` (references `PLACE_MIN`)

```python
    for ch in CHANNELS:
        g = prev_geoms.get(ch)
        if g is None or g.view_id != pm.view_id:
            return False
        if tuple(g.place_ids) != tuple(pm.place_ids):
            return False
    return True


def fg_mask_from_box(shape, box):
    """[Build Z9 Part 3] bool fg mask from an (x0, y0, x1, y1) box
    (half-open, clipped to the frame): the prompted-enrollment
    box helper.  An empty/out-of-frame box yields an all-False
    mask, which gated builds abstain on honestly (FgMaskAbstain
    below PLACE_MIN) rather than cropping or upsampling."""
    m = np.zeros(shape[:2], dtype=bool)
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    h, w = m.shape
    x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
    y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
    if x1 > x0 and y1 > y0:
        m[y0:y1, x0:x1] = True
    return m


def build_tracked_map(prev_graph: Any, image: np.ndarray,
                      positions: Mapping[Any, Sequence[float]], *,
                      view_id: str, object_id: str,
                      descriptor_version: str = "v1",  # [Part 3] was "v2"
```

### caller `p6ext/runner.py:199-227` (references `build_place_map`)

```python
    On the insufficient-candidates `ValueError` from
    `build_place_map` (zero-Gabor population too small) returns
    ``(None, prev_geoms, False)`` — an honest abstention the caller
    must fall back from (e.g. a full `build_place_map`/`load_view`),
    never a fabricated map.
    """
    view_input = tracked_view_input(prev_graph, image, positions,
                                    live_ids=live_ids,
                                    support_radius=support_radius,
                                    ego_sim=ego_sim)
    try:
        #: [Part 3] fg_mask/gate_candidates_by_fg_mask were v2-only
        #: placemap params, deleted with v2; candidate isolation is
        #: now the tracked graph's job (tracked_view_input keep_ids).
        pm = build_place_map(
            "unused", view_id=view_id, object_id=object_id,
            descriptor_version=descriptor_version,
            view_input=view_input,
            region=region, support_radius=support_radius,
            coverage_fill=bool(coverage_fill),
            interior_map=interior_map)
    except ValueError:
        return None, (dict(prev_geoms) if prev_geoms else None), False
    if _geoms_reusable(prev_geoms, pm):
        return pm, dict(prev_geoms), True
    #: [Part 4] typed STRUCTURE / additive-first / local colour step
    #: are the sole path in continuity (opt-in params deleted).
    geoms = build_channel_geometries(pm, "unused",
                                     view_fields=view_input.fields)
```

### caller `scripts/inspect_channels.py:1-22` (references `build_place_map`)

```python
#!/usr/bin/env python3
"""Build Z5 visual-layers audit (read-only): what the front-end lenses,
nodes and the four segregated channels actually produce on cat1/cat5,
and how zero-Gabor tracked rebuilds (t>0) differ from the full front-end
(t=0) on the exact same frame.  Mirrors scripts/inspect_memory.py's
runner setup exactly (enroll + Stage1Runner closed loop, strict 2D),
with the five Z4 flags ON; additionally builds, per target frame, the
FULL front-end place map (frontend.load_view + build_place_map) and a
legacy ungated zero-Gabor tracked map for drift isolation.

Outputs (docs/verification/xray_channels by default):
  lenses_<tag>_t*.png        every DenseField map, large, with stats
  nodes_<tag>_t*.png         dense/graph funnel + baseline-vs-Z4 places
  channel_<ch>_<tag>_t*.png  per-channel reconstructions on the real image
  t0_vs_tracked_<tag>_t*.png full vs zero-Gabor tracked, same frame
  channel_stats.json         dead/flat/saturated + separation + drift
  index.html
Nothing here feeds back into production; no numbers are hidden.
"""
import argparse
import datetime
import json
```

### caller `scripts/inspect_channels.py:250-278` (references `build_channel_geometries`)

```python
                    "mask_pixels": int(_fr.mask_pixels),
                }
            else:
                cap["figure_region"] = None
            cap["edges"], cap["kind_counts"] = geom_edges(
                r.current_geoms, cap.get("idx_of", {}))
        caps[t] = cap
        print(f"[{tag}] capture t={t} fresh={cap['tracked_fresh']} "
              f"belief={cap['belief']['active']}", flush=True)
    return caps, view0, r


def full_build(image, tag, t, tmpdir, z5=False):
    from matching.m70 import frontend
    from matching.m70.continuity import build_channel_geometries
    from matching.m70.placemap import build_place_map
    pth = Path(tmpdir) / f"{tag}_full_{t}.png"
    Image.fromarray(image).save(pth)
    view = frontend.load_view(str(pth))
    pm = build_place_map(str(pth), view_id=f"{tag}:full{t}", object_id=tag,
                         descriptor_version="v1", view_input=view,  # [Part 3] was "v2"
                         coverage_fill=bool(z5))
    #: [Part 4] sole path (z5 flag kept only for CLI compatibility).
    geoms = build_channel_geometries(pm, str(pth), view_fields=view.fields)
    return view, pm, geoms


_Z5_FLAG = False  # set by main() (--enable-z5); legacy_tracked honours it

```

### caller `scripts/inspect_channels.py:589-617` (references `OBJECT_CORE_FRAC`)

```python
                   f"mean={st['mean']} std={st['std']} %0={st['pct_zero']} %mode={st['pct_mode']}")
            if hi <= lo:
                ttl += "\nCONSTANT"
        ax.set_title(ttl, fontsize=9, family="monospace")
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = Path(outdir) / f"lenses_{tag}_t{t:04d}.png"
    fig.savefig(p); plt.close(fig)
    return p


def panel_nodes(view, pm_full, cap, stats_out, tag, t, outdir):
    from matching.m70.placemap_v2_precompute import OBJECT_CORE_FRAC
    from matching.m70.placemap_readouts import _sig_family
    img = cap["image"]
    field = view.fields.dense
    graph = view.graph
    sub = graph.subgraph
    anchors_map = dict(getattr(sub, "anchor_of_node", {}) or {})
    g_nodes = list(getattr(sub, "nodes", ()) or ())
    g_edges = list(getattr(sub, "edges", ()) or ())
    g_anch = np.array([anchors_map.get(u, anchors_map.get(str(u)))
                       for u in g_nodes if (u in anchors_map or str(u) in anchors_map)],
                      dtype=float).reshape(-1, 2) if g_nodes else np.zeros((0, 2))
    fam_counter = Counter()
    for u in g_nodes:
        s = graph.sigs.get(u) if hasattr(graph, "sigs") else None
```

### caller `scripts/build_atoms_fit.py:43-71` (references `smoothed_grey_grad`)

```python
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

import cv2  # scripts-only
cv2.setNumThreads(1)

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

from matching.atoms import fit_artifacts as FA  # noqa: E402
from matching.atoms import tracks, v3_basis as V3  # noqa: E402
from matching.m70 import placemap as PM  # noqa: E402
from matching.m70.placemap_readouts import smoothed_grey_grad
from matching.m70.placemap_v2_precompute import _view_precompute
from matching.m70.calibration import fit_evidence  # noqa: E402
#: [Part 3] Arm A (placemap v2 readouts + READOUT_SCALES_V2/
#: READOUT_TEMPERATURE_V2 agreement) deleted with the v2
#: descriptor; this script fits/evaluates the atoms v3
#: basis (Arm B) only.


# ------------------------------------------------------------------ io
def _load_pairs(mining_dir: str, stem: str) -> List[dict]:
    path = os.path.join(mining_dir, "%s_pairs.jsonl" % stem)
    if not os.path.exists(path):
        raise SystemExit("pairs file not found: %s" % path)
    with open(path) as f:
```

### caller `scripts/build_atoms_fit.py:163-191` (references `smoothed_grey_grad`)

```python
        frame_idx = -1
        while wanted:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            pts = wanted.pop(frame_idx, None)
            if pts is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            by_radius: Dict[float, List[Tuple[float, float]]] = {}
            for (x, y, rad) in pts:
                by_radius.setdefault(rad, []).append((x, y))
            for rad, xy_list in by_radius.items():
                grey, _s, _x, _y, _gm = smoothed_grey_grad(
                    rgb, rad)
                pre = _view_precompute(grey, rgb, rad)
                for (x, y) in xy_list:
                    forms = V3.extract_forms(pre, (x, y), rad)
                    key = data.key(frame_idx, x, y, rad)

                    data.endpoints[key] = (forms,)
    finally:
        cap.release()
    missing = sorted(wanted)
    if missing:
        raise SystemExit("video %r ended before frames %s"
                         % (video_path, missing[:5]))
    if _cache_file:
```

### caller `scripts/eval_figure_iou.py:56-84` (references `_rgb_to_lab`)

```python
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from p6ext.consensus import compute_boundary_layers          # noqa: E402
from p6ext.figure import (SeedFilterConfig,                   # noqa: E402
                          TemporalFigurePersistence, build_figure,
                          filter_seed_points, seeds_from_points)
from matching.m70.placemap_v2_precompute import _rgb_to_lab
from p6ext.enclosure import _enclosure_map


# ----------------------------------------------------------------------
# IoU core (pure functions -- unit tested exactly)
# ----------------------------------------------------------------------
def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection-over-union of two binary masks.  Two empty
    masks score 1.0 (perfect agreement on absence); empty vs
    non-empty scores 0.0."""
    p = np.asarray(pred, bool)
    g = np.asarray(gt, bool)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {g.shape}")
```

### caller `scripts/eval_figure_iou.py:126-154` (references `_rgb_to_lab`)

```python
    shape = image.shape[:2]
    kept = np.zeros((0, 2), float)
    finfo = {"reason": "empty_candidates"}
    if cand_pts is not None and len(cand_pts):
        # [Build Z9.5 F16] production parity: the runner's frame
        # enclosure is computed WITH the texture ridge
        # (runner._frame_enc_map); the eval previously used the
        # unridged map, so seed-filter enclosure gating replayed
        # a different F than production.
        enc_map, _ = _enclosure_map(image, image.ndim == 3, layers,
                                    texture_ridge=True)
        penc = _sample(enc_map, cand_pts, shape)
        plab = None
        if image.ndim == 3:
            # [Build Z7f audit fix] raw input to _rgb_to_lab
            # (uint8 preserved; _rgb01 owns scale normalisation).
            lab_img = np.stack(_rgb_to_lab(image), axis=-1)
            plab = _sample(lab_img, cand_pts, shape)
        # [Build Z7g] production parity: cold-origin candidates
        # carry is_cold into the filter (cold re-acquisition).
        _is_cold = None
        if origins is not None:
            _org_arr = np.asarray(origins, dtype=object)
            if len(_org_arr) == len(np.asarray(cand_pts)):
                _is_cold = np.asarray(_org_arr == "cold", bool)
        # [Build Z8a.1 #6] production parity: same dominant-border
        # appearance modes the runner feeds the seed filter.
        _bmodes = None
        if image.ndim == 3:
```

### caller `scripts/make_xray_z8b.py:21-49` (references `_view_precompute`)

```python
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
from p6ext.consensus import compute_boundary_layers
from collections import Counter
from p6ext.enclosure import _diffuse_enclosure, _enclosure_map
from matching.m70.placemap_v2_precompute import _view_precompute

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
```

### caller `scripts/make_xray_z8b.py:407-435` (references `_view_precompute`)

```python
        for x in range(8, w-4, 8):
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

```

### caller `scripts/pc_eval_build_f.py:45-73` (references `PLACE_MIN`)

```python
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matching.m70 import CHANNELS, contracts as CT                   # noqa: E402
from matching.m70 import calibration as CAL                          # noqa: E402
from matching.m70 import continuity as CON                           # noqa: E402
from matching.m70 import correspondence as COR                      # noqa: E402
from matching.m70 import diagnostics as DIAG                        # noqa: E402
from matching.m70 import evaluation as EV                           # noqa: E402
from matching.m70 import frontend                                   # noqa: E402
from matching.m70 import motifs as MO                               # noqa: E402
from matching.m70 import digests as DG                               # noqa: E402
from matching.m70 import placemap as PM                             # noqa: E402
from matching.m70.placemap_v2_precompute import PLACE_MIN
from matching.m70.recognition import ViewGraph                      # noqa: E402

FIT_FOLDER = "1"
CONFIRM_FOLDERS = ("2", "3", "4", "5", "6", "7", "8", "9", "10")
DEFAULT_SIZE = 128


# --------------------------------------------------------------- utilities
def _sha1(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()


def _json_write(path: Path, data: Any) -> None:
```

### caller `scripts/pc_eval_build_f.py:203-231` (references `PLACE_MIN`)

```python
def load_or_build_places(cache_dir: Path, path: Path, label: str,
                         variant: str, *, size: int,
                         colour_constancy: Optional[str] = None,
                         surface_lum_only: bool = True,
                         descriptor_version: str = "v1") -> PM.PlaceMap:
    key = _places_cache_key(label, variant, size, colour_constancy,
                            surface_lum_only, descriptor_version)
    fp = cache_dir / "maps" / (key + ".json")
    if fp.exists():
        return CT.PlaceMap.from_dict(json.loads(fp.read_text("utf-8")))
    view = frontend.load_view(str(path))
    pm = PM.build_place_map(
        str(path), view_id="%s:%s" % (label, variant),
        object_id="obj/%s" % label, view_input=view,
        target=PLACE_MIN, colour_constancy=colour_constancy,
        surface_lum_only=surface_lum_only,
        descriptor_version=descriptor_version)
    _json_write(fp, pm.to_dict())
    return pm


def load_or_build_view(cache_dir: Path, path: Path, label: str,
                       variant: str, *, size: int,
                       colour_constancy: Optional[str] = None,
                       surface_lum_only: bool = True,
                       descriptor_version: str = "v1") -> ViewGraph:
    pm = load_or_build_places(
        cache_dir, path, label, variant, size=size,
        colour_constancy=colour_constancy,
```

### caller `scripts/pc_eval_build_h.py:42-70` (references `PLACE_MIN`)

```python
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matching.m70 import CHANNELS, contracts as CT                   # noqa: E402
from matching.m70 import calibration as CAL                          # noqa: E402
from matching.m70 import continuity as CON                           # noqa: E402
from matching.m70 import correspondence as COR                      # noqa: E402
from matching.m70 import diagnostics as DIAG                        # noqa: E402
from matching.m70 import evaluation as EV                           # noqa: E402
from matching.m70 import frontend                                   # noqa: E402
from matching.m70 import motifs as MO                               # noqa: E402
from matching.m70 import digests as DG                               # noqa: E402
from matching.m70 import placemap as PM                             # noqa: E402
from matching.m70.placemap_v2_precompute import PLACE_MIN
from matching.m70.recognition import ViewGraph                      # noqa: E402

# [Build G] strictly disjoint multi-object split: FIT objects 1-3,
# CONFIRM objects 4-6 (per-category count still caps CONFIRM),
# objects 7-10 untouched.  "maps/" dirs are excluded by _category_folders.
FIT_FOLDERS = ("1", "2", "3")
CONFIRM_FOLDERS = ("4", "5", "6", "7", "8", "9", "10")
VARIANTS = ("base", "warm", "inplane", "oop")
DEFAULT_SIZE = 128


# --------------------------------------------------------------- utilities
def _sha1(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
```

### caller `scripts/pc_eval_build_h.py:233-261` (references `PLACE_MIN`)

```python
    #: [Build P] `load_size` (opt-in): resize pixels at load_view
    #: time.  Default None = historical native-res path, so ETH-80
    #: eval callers stay bit-identical; the CO3D adapter passes
    #: load_size=size to bound native-res memory.
    key = _places_cache_key(label, variant, size, colour_constancy,
                            surface_lum_only, descriptor_version,
                            load_size=load_size)
    fp = cache_dir / "maps" / (key + ".json")
    if fp.exists():
        return CT.PlaceMap.from_dict(json.loads(fp.read_text("utf-8")))
    view = frontend.load_view(str(path), size=load_size)
    pm = PM.build_place_map(
        str(path), view_id="%s:%s" % (label, variant),
        object_id="obj/%s" % label, view_input=view,
        target=PLACE_MIN, colour_constancy=colour_constancy,
        surface_lum_only=surface_lum_only,
        descriptor_version=descriptor_version)
    _json_write(fp, pm.to_dict())
    return pm


def load_or_build_view(cache_dir: Path, path: Path, label: str,
                       variant: str, *, size: int,
                       colour_constancy: Optional[str] = None,
                       surface_lum_only: bool = True,
                       descriptor_version: str = "v1",
                       load_size: Optional[int] = None) -> ViewGraph:
    pm = load_or_build_places(
        cache_dir, path, label, variant, size=size,
```

### caller `scripts/pc_eval_build_i.py:45-73` (references `PLACE_MIN`)

```python

_spec = importlib.util.spec_from_file_location(
    "pc_eval_build_h", ROOT / "scripts" / "pc_eval_build_h.py")
H = importlib.util.module_from_spec(_spec)
sys.modules["pc_eval_build_h"] = H   # so fork-pool pickling finds _score_one
_spec.loader.exec_module(H)

from matching.m70 import bundle3d as B3D                 # noqa: E402
from matching.m70 import correspondence as COR           # noqa: E402
from matching.m70 import dorsal as D                     # noqa: E402
from matching.m70 import evaluation as EV                # noqa: E402
from matching.m70 import placemap as PM                  # noqa: E402
from matching.m70 import verify3d as V                   # noqa: E402
from matching.m70.query_weighting import query_weights   # noqa: E402
from matching.m70.placemap_v2_precompute import PLACE_MIN

CHANNELS = ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")
RING_VIEWS = ["090-%03d" % a for a in
              (0, 22, 45, 68, 90, 112, 135, 158, 180, 202, 225, 248, 270,
               292, 315, 338)]
CHAIN_SEGMENT = ["000-000", "022-000", "045-000", "068-000", "090-000"]
# ^ azimuth-0 meridian, adjacent ~22deg elevation steps (parallax sin~0.37).
# Elevation-90 azimuth steps are roll-only under bundle3d._camera
# (sin_angle ~ 0, orbit_depth can never observe) -- not a usable orbit.
REF_TAG = CHAIN_SEGMENT[0]
HELD_OUT_TAG = "045-000"
WIDE_QUERY_TAG = "090-000"
GALLERY_TAGS = ["000-000", "022-000", "045-000", "068-000", "090-000",
                "022-090", "045-090", "068-090",
```

### caller `scripts/pc_eval_build_i.py:561-589` (references `PLACE_MIN`)

```python
                  for i in range(4) for j in range(4)]
        perm16 = rng.permutation(16)
        arr2 = np.zeros_like(arr)
        for dst, src_i in enumerate(perm16):
            dy, dx = divmod(int(dst), 4)
            arr2[dy * B:(dy + 1) * B, dx * B:(dx + 1) * B] = blocks[src_i]
        perm_path = cache_dir / "images" / (
            "eth_%s_%s_patchperm_128x128.png" % (cat, folder.name))
        Image.fromarray(arr2).save(perm_path)
        from matching.m70 import frontend as FE
        view = FE.load_view(str(perm_path))
        pm_img = PM.build_place_map(
            str(perm_path), view_id="%s:patchperm" % label,
            object_id="obj/%s" % label, view_input=view,
            target=PLACE_MIN, descriptor_version="v1",  # [Part 3] was "v2"
            surface_lum_only=True)
        pm_base = H.load_or_build_places(cache_dir, src_path, label,
                                         "base", size=128,
                                         descriptor_version="v1")  # [Part 3] was "v2"
        entry = dict(label=label,
                     bag=float(EV.bag_score(pm_base, pm_img)))
        try:
            res = COR.match_pair(pm_base, pm_img)
        except Exception as exc:
            entry.update(verify_accepted=False,
                         verify_reason=type(exc).__name__)
            out["image_level"].append(entry)
            continue
        cloud = {p.place_id: (p.anchor[0] - pm_base.centroid[0],
```

### caller `scripts/pc_eval_video.py:41-69` (references `build_place_map`)

```python
import tempfile
import time
from pathlib import Path

import cv2
cv2.setNumThreads(1)  # [Build Z7a determinism] threaded LK/flow reductions are scheduling-dependent; single-thread for reproducible traces
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matching.m70 import calibration as CAL  # noqa: E402
from matching.m70 import frontend  # noqa: E402
from matching.m70.placemap import build_place_map  # noqa: E402
from matching.m70.pipeline import StoredObject  # noqa: E402
from matching.m70.recognition import ViewGraph  # noqa: E402
from matching.m70.continuity import build_channel_geometries  # noqa: E402
from p6ext.deform import DeformGraph, fit_similarity_2d  # noqa: E402
from p6ext.fg_split import _spread_cells, split_bg_fg  # noqa: E402,F401  [Z9 Part 2] moved; re-exported for harness compatibility
import p6ext.runner as R  # noqa: E402
from p6ext.runner import Stage1Runner  # noqa: E402
from dataclasses import replace as _dc_replace  # noqa: E402
from types import SimpleNamespace as _NS  # noqa: E402
from matching.m70 import dorsal as _DOR  # noqa: E402
from matching.m70 import bundle3d as _B3D  # noqa: E402
from matching.m70 import camera_adapter as _CA  # noqa: E402
from matching.m70.correspondence import match_pair as _match_pair  # noqa: E402
from matching.m70.correspondence import NoCorrespondence as _NoCorr  # noqa: E402
```

### caller `scripts/pc_eval_video.py:375-403` (references `build_place_map`)

```python
    if abs(X[3]) < 1e-12:
        return None
    return X[:3] / X[3]


def _raw_place_maps(frames_sub, tag, tmp_root):
    """Full place maps for the enrollment subset (deterministic ids)."""
    d = Path(tmp_root) / f"{tag}_raw"
    d.mkdir(parents=True, exist_ok=True)
    pms, views = [], []
    for i, fr in enumerate(frames_sub):
        pth = d / f"raw{i}.png"
        Image.fromarray(fr).save(pth)
        view = frontend.load_view(str(pth))
        pm = build_place_map(str(pth), view_id=f"{tag}:raw{i}", object_id=tag,
                             descriptor_version="v1", view_input=view)  # [Part 3] was "v2"
        pms.append(pm); views.append(view)
    return pms, views


def enroll_lifted(frames_sub, tag, tmp_root, R_list, Ps_sub=None,
                  ring_dist=None, ring_focal=None, bsign=1.0,
                  sigma_px=1.0, min_sin=0.15):
    """Enroll frame0 with REAL orbit_depth depths fused into frame0.

    Observations: direct pairs (0,j) + sequential pairs (i,i+1)
    reframed to frame0 (bundle3d.reframe_depth) with identity chained
    via match_pair alignments, fused with fuse_chained_points.
    Ortho->metric conversion: DLT fit under real P matrices if given
```

### caller `scripts/pc_eval_video.py:525-553` (references `build_channel_geometries`)

```python
    for pl in pm0.places:
        if pl.place_id in fused:
            z_o, s_o = fused[pl.place_id]
            z_m = a0 + b0 * z_o
            if np.isfinite(z_m) and z_m > 0.25 * a0:
                lifted_places.append(_dc_replace(
                    pl, view_id=stored_vid, z=float(z_m),
                    sigma_z=float(abs(b0) * s_o), observable_z=True))
                n_lifted += 1
                continue
        lifted_places.append(_dc_replace(pl, view_id=stored_vid))
    diag["n_lifted"] = n_lifted
    pm0_lifted = _dc_replace(pm0, view_id=stored_vid,
                             places=tuple(lifted_places))
    geoms0 = build_channel_geometries(pm0_lifted, str(
        Path(tmp_root) / f"{tag}_raw" / "raw0.png"),
        view_fields=view0.fields)
    stored = StoredObject(tag, (ViewGraph(pm0_lifted, geoms0),))
    return stored, view0, (float(a0), float(b0)), diag


def _conv_for_frame(conv0, C_t, X_scene, ring_dist):
    a_t = float(np.linalg.norm(np.asarray(C_t, float) - np.asarray(X_scene, float))) \
        if X_scene is not None else float(ring_dist)
    return a_t, float(conv0[1] * a_t / conv0[0])


def _synth_map_b(pm_prev, pos_prev, pos_next, match_tol=3.0,
                 view_id="synth_next"):
```

### caller `matching/atoms/v3_basis.py:1-18` (references `_view_precompute`)

```python
"""Percept6 Learned Atoms - patch basis (spec v11.0; BASIS_VERSION below).

Six atom forms over the per-view v2 precompute (placemap
``_view_precompute``, which also exposes smoothed opponent planes).
Every block returns
``(vec, valid, valid_dims, dir_valid, coherence)`` plus
``basis_version="v7"`` (see :class:`V3Block`); LAYOUT blocks add
``polarity_valid`` / ``axial_valid`` / ``contrast``.

Forms (dims / min_dims frozen for Part 1):
  BOUNDARY-full      18 / 9   Di Zenzo tensor, 2 rings x 8 axial
                              soft bins relative to the pooled inner-disk
                              orientation + mean magnitude + [1D.5]
                              chroma log energy share.  Validity: mean
                              tensor trace over the valid disk
                              >= TRACE_FLOOR (total Di Zenzo trace,
                              so isoluminant chroma edges - zero
                              luminance gradient, nonzero opponent
```

### caller `matching/atoms/v3_basis.py:387-415` (references `V2_SHADOW_CONF`)

```python


def _colour_block(patch: _Patch):
    """COLOUR = luminance-normalized Lab opponents (2.5a audit).

    Raw log-opponent (o1_s/o2_s) chrominance lost ~30pts TPR@1%FPR
    to v2's Lab on real (dark/muted) fur under every combination
    rule: 8-bit quantization steps in log ratios are not compressed
    the way perceptual Lab compresses them.  We therefore measure
    smoothed a*/b* but divide by the patch's cube-root luminance
    factor (L̄*+16)/116 — under a global linear exposure scale s the
    Lab opponents scale by ~s^(1/3) exactly like that factor (in the
    cube-root regime), so the normalized dims keep Lab's
    discrimination AND exposure invariance.  The v2 SNR abstain is
    restored: disk-mean luminance confidence g/(g+V2_SHADOW_CONF)
    below V2_SNR_ABSTAIN (or valid fraction below V2_VALID_FRAC_MIN)
    invalidates every dim instead of emitting dark-noise chroma.
    """
    from matching.m70.placemap_v2_precompute import V2_SHADOW_CONF, V2_SNR_ABSTAIN, V2_VALID_FRAC_MIN
    valid_col = patch.plane("valid_col")
    a_s = patch.plane("a_s").astype(np.float64)
    b_s = patch.plane("b_s").astype(np.float64)
    l_s = patch.plane("l_s").astype(np.float64)
    vec = np.zeros(8, dtype=np.float64)
    mask_out = [False] * 8
    vm = patch.disk & valid_col
    frac = float(vm.sum()) / max(1, int(patch.disk.sum())) \
        if patch.disk.any() else 0.0
    g_lin = np.maximum(np.exp(patch.plane("log_raw").astype(np.float64))
```

### caller `matching/atoms/v3_basis.py:417-445` (references `V2_VALID_FRAC_MIN`)

```python
    conf_map = np.where(valid_col, g_lin / (g_lin + V2_SHADOW_CONF), 0.0)
    conf = float(conf_map[patch.disk].mean()) if patch.disk.any() else 0.0
    # block-level valid mirrors the v2 abstain (whole-vector);
    # per-dim masks gate each measurement region by its OWN mean
    # confidence, so a half-clipped patch keeps its measured ring
    # dims (phase-A per-dim honesty) instead of fabricating the rest.
    # [Audit C5] achromaticity is a PAIR-level rule, not a block
    # gate: a grey/white/black patch is a legitimate COLOUR
    # measurement against a chromatic one (grey vs orange must
    # count as a mismatch).  Only when BOTH sides are achromatic
    # does dz2_vector abstain (distance ~0 to every flat patch =
    # false-positive fuel).  Record the magnitude for that check.
    chroma_mean = float(np.sqrt(a_s[vm] ** 2 + b_s[vm] ** 2).mean()) \
        if vm.any() else 0.0
    valid = bool(patch.disk.any() and frac >= V2_VALID_FRAC_MIN
                 and conf >= V2_SNR_ABSTAIN)
    if vm.any():
        # [Part 2B3] per-region cube-root denominator with a floor:
        # in the dark linear toe (mean L* ~ 0-8) (L+16)/116 ~ 0.14
        # amplifies 8-bit shadow noise 3-7x vs bright patches and
        # couples dark/bright sides of straddling patches through
        # one global denom.  Floor 0.35 (~L*=25) per region.
        def _denom(region_mask):
            return max((float(l_s[region_mask].mean()) + 16.0) / 116.0,
                       COLOUR_DENOM_FLOOR)
        _ring_ab = {}
        _ring_l = {}
        for base, ring in ((0, patch.inner), (2, patch.outer)):
            rm = ring & valid_col
```

### caller `matching/m70/correspondence.py:15-43` (references `KIND_FAMILY`)

```python
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import contracts as CT
from matching.m70 import calibration as CAL
from matching.m70 import variable_similarity as VS
from matching.m70 import query_weighting as QW
from matching.m70.placemap import _in_region
from matching.m70.continuity import (KIND_FAMILY, _normed, _wrap,
                                     _wrap_signed_pi, W_MIN,
                                     dim_agreement, geometry_only_weight,
                                     kind_affinity)
from matching.m70.contracts import (CHANNELS, KERNEL_MODE, KERNEL_MODES,
                                    ChannelGeometry, GeometryEdge, PlaceMap,
                                    SharedAlignment)

# --- Stage 2 Step 4: pass decomposition behind this facade. ---
# proposals/assign/score/refine live in correspondence_*.py;
# match_pair + NoCorrespondence stay here.  Callers import pass
# helpers directly from the owning correspondence_* module
# (Phase 1 shim removal); no pipeline names are re-exported here.
from .correspondence_proposals import TWO_PI, ROT_BIN, TRANS_BIN_FRAC, TOP_FAMILIES, STRUCT_FLOOR, REL_POOLS, COARSE_KEEP, BRIDGE_SAMPLE, FEAT_LAMBDA
from .correspondence_proposals import _warp, _global_scale, _vote_conflict, _rot_scale, _place_feature, _proposal_matrix
```

### caller `matching/m70/correspondence.py:279-307` (references `_normed`)

```python
        raise ValueError("rel_max_pairs must be >= 2 or None, got %r"
                         % (rel_max_pairs,))
    if temperature_override is not None:
        bad = [ch for ch, t in temperature_override.items()
               if ch not in CHANNELS or not (math.isfinite(float(t)) and float(t) > 0.0)]
        if bad:
            raise ValueError("invalid temperature override: %r" % (bad,))
    descriptor_version = CT.descriptor_version_of_readouts(pm_a.readouts)
    if CT.descriptor_version_of_readouts(pm_b.readouts) != descriptor_version:
        raise ValueError("descriptor version mismatch between views")
    version_temps = CT.readout_temperature_for(descriptor_version)
    temps = {ch: float((temperature_override or {}).get(
        ch, version_temps[ch])) for ch in CHANNELS}
    t0 = time.perf_counter()
    za = {ch: _normed(pm_a.readouts, ch, descriptor_version)
          for ch in CHANNELS}
    zb = {ch: _normed(pm_b.readouts, ch, descriptor_version)
          for ch in CHANNELS}
    pa_xy = np.asarray([p.anchor for p in pm_a.places], dtype=np.float64)
    pb_xy = np.asarray([p.anchor for p in pm_b.places], dtype=np.float64)
    #: [Build O] `region` (fovea disk) restricts MATCHING to in-region
    #: places on both sides via index masks threaded into _refine
    #: (pm places/geoms are never sliced, so place_ids and geoms keys
    #: stay aligned with the full anchor arrays).  It previously only
    #: moved _global_scale's percentiles.
    #: [Build P] per-side region resolution (see docstring).
    _reg_a = region_a if region_a is not None else region
    _reg_b = region_b if region_b is not None else region
    keep_a = _in_region(pa_xy, _reg_a) if _reg_a is not None else None
```

### caller `matching/m70/correspondence.py:562-590` (references `_wrap`)

```python
    #: [Audit] levers gate B-frame offsets by B's scale (vb_o), A-frame
    #: offsets by A's scale (va_s): a single A-scale lever wrongly
    #: rejected near-centroid B partners on a much larger B map.
    lever_min_a = 0.15 * pm_a.support_radius
    lever_min_b = 0.15 * sr_b
    #: [v2 / section 4.2] JOINT vote (shipped) or PER-CHANNEL vote:
    #: each typed channel casts its own Hough votes over its own readout
    #: agreement, and the per-channel vote maps both seed candidate pose
    #: families AND measure cross-channel vote agreement/conflict.  Every
    #: surviving family is still refined into ONE SharedAlignment.
    def _cell_of(i: int, j: int) -> Optional[Tuple[int, int, int]]:
        if (float(np.hypot(va_s[i, 0], va_s[i, 1])) < lever_min_a
                or float(np.hypot(vb_o[j, 0], vb_o[j, 1])) < lever_min_b):
            return None
        rot = _wrap(float(ang_b[j] - ang_a[i]))
        r_bin = int(rot / ROT_BIN) % 24
        A0 = _rot_scale(float(rot), sx, sy)
        pred = _warp(pa_xy[i:i + 1], A0, np.zeros(2), ca)[0]
        tx, ty = pb_xy[j] - pred
        tb = (int(math.floor(tx / bin_t)), int(math.floor(ty / bin_t)))
        return (r_bin, tb[0], tb[1])

    cells: Dict[Tuple[int, int, int], float] = {}
    cells_ch: Dict[str, Dict[Tuple[int, int, int], float]] = {
        ch: {} for ch in CHANNELS}
    cells_all_ch: Dict[str, Dict[Tuple[int, int, int], float]] = {
        ch: {} for ch in CHANNELS}
    for coarse, i, j in prop:
        key = _cell_of(i, j)
```

### caller `matching/m70/correspondence_assign.py:7-35` (references `KIND_FAMILY`)

```python
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import contracts as CT
from matching.m70 import calibration as CAL
from matching.m70 import variable_similarity as VS
from matching.m70 import query_weighting as QW
from matching.m70.placemap import _in_region
from matching.m70.continuity import (KIND_FAMILY, _normed, _wrap,
                                     _wrap_signed_pi, W_MIN,
                                     dim_agreement, geometry_only_weight,
                                     kind_affinity)
from matching.m70.contracts import (CHANNELS, KERNEL_MODE, KERNEL_MODES,
                                    READOUT_TEMPERATURE,
                                    ChannelGeometry, GeometryEdge, PlaceMap,
                                    SharedAlignment)
from .correspondence_proposals import (TWO_PI, ROT_BIN, TRANS_BIN_FRAC, TOP_FAMILIES, STRUCT_FLOOR, REL_POOLS, REL_TRIM_FRAC, GATE_FRAC, REFINE_ROUNDS, TOPO_LAMBDA, EDGE_SMOOTH, COARSE_KEEP, BRIDGE_SAMPLE, BEARING_TOL, RATIO_TOL, FEAT_LAMBDA, TOPO_COST_LAMBDA, EXTRA_AGREEMENT_KEYS, _EXTRA_FLAG_KEYS, MAX_AFFINE_COND, MAX_SHEAR_DEG, IRLS_ITERS, IRLS_DELTA, SIGNED_EDGE_KEYS, _EXTRA_DICT_CACHE, EDGE_MAGNITUDE_TOLS, OPPONENT_DEADBAND)
def _decompose(A: np.ndarray) -> Tuple[float, float, float]:
    """(rotation, sx, sy) from a 2x2 affine via the polar decomposition.

    [audit 1C] the axis scales come from ``sqrt(A^T A)`` (the symmetric
    polar factor), whose diagonal is the scale along A's OWN x/y axes --
    no SVD-descending-order swap and NO 90-degree rotation jump when the
```

### caller `matching/m70/correspondence_proposals.py:7-35` (references `KIND_FAMILY`)

```python
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import contracts as CT
from matching.m70 import calibration as CAL
from matching.m70 import variable_similarity as VS
from matching.m70 import query_weighting as QW
from matching.m70.placemap import _in_region
from matching.m70.continuity import (KIND_FAMILY, _normed, _wrap,
                                     _wrap_signed_pi, W_MIN,
                                     dim_agreement, geometry_only_weight,
                                     kind_affinity)
from matching.m70.contracts import (CHANNELS, KERNEL_MODE, KERNEL_MODES,
                                    READOUT_TEMPERATURE,
                                    ChannelGeometry, GeometryEdge, PlaceMap,
                                    SharedAlignment)

TWO_PI = 2.0 * math.pi

#: pose-family voting.
ROT_BIN: float = TWO_PI / 24.0                 # 15 degrees
TRANS_BIN_FRAC: float = 0.5                    # of the map's support radius
#: [root-cause fix] more families evaluated + an always-included upright
```

### caller `matching/m70/correspondence_proposals.py:217-245` (references `dim_agreement`)

```python
        temps = CT.readout_temperature_for(version)
    except (ValueError, KeyError):
        temps = READOUT_TEMPERATURE
    #: [1B.1] feature-dim slicing: metadata slots never enter the
    #: refinement-cost distance (full-width rows sliced here;
    #: unknown widths pass through).
    _vals = []
    for ch in CHANNELS:
        _a = za[ch][int(i)]
        _b = zb[ch][int(j)]
        if _a.shape[0] == int(CT.READOUT_DIMS_V1[ch]):
            _fd = list(CT.feature_dims(ch))
            _a = _a[_fd]
            _b = _b[_fd]
        _vals.append(dim_agreement(_a, _b, temps[ch], kernel_mode))
    return float(np.mean(_vals))


def _proposal_matrix(channel_mats, comb_mat, proposal_pool):
    """Proposal-vote matrix; never mutates agreement matrices.

    [Build F] ``joint`` (legacy geometric mean) is opt-in only.  The default
    ``trimmed`` drops the single weakest channel per candidate pair, so one
    collapsed channel cannot poison proposals.  ``linear`` is the plain
    channel arithmetic mean.

    [Build F3b] NaN channel entries (abstained v2 COLOUR pairs, see
    :func:`_agreement_matrices`) are IGNORED per pair: ``linear`` averages
    the finite channels, ``trimmed`` drops the lowest FINITE channel and
```

### caller `matching/m70/correspondence_refine.py:6-34` (references `KIND_FAMILY`)

```python
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import contracts as CT
from matching.m70 import calibration as CAL
from matching.m70 import variable_similarity as VS
from matching.m70 import query_weighting as QW
from matching.m70.placemap import _in_region
from matching.m70.continuity import (KIND_FAMILY, _normed, _wrap,
                                     _wrap_signed_pi, W_MIN,
                                     dim_agreement, geometry_only_weight,
                                     kind_affinity)
from matching.m70.contracts import (CHANNELS, KERNEL_MODE, KERNEL_MODES,
                                    READOUT_TEMPERATURE,
                                    ChannelGeometry, GeometryEdge, PlaceMap,
                                    SharedAlignment)
from .correspondence_proposals import (TWO_PI, ROT_BIN, TRANS_BIN_FRAC, TOP_FAMILIES, STRUCT_FLOOR, REL_POOLS, REL_TRIM_FRAC, GATE_FRAC, REFINE_ROUNDS, TOPO_LAMBDA, EDGE_SMOOTH, COARSE_KEEP, BRIDGE_SAMPLE, BEARING_TOL, RATIO_TOL, FEAT_LAMBDA, TOPO_COST_LAMBDA, EXTRA_AGREEMENT_KEYS, _EXTRA_FLAG_KEYS, MAX_AFFINE_COND, MAX_SHEAR_DEG, IRLS_ITERS, IRLS_DELTA, SIGNED_EDGE_KEYS, _EXTRA_DICT_CACHE, EDGE_MAGNITUDE_TOLS, OPPONENT_DEADBAND)
from .correspondence_proposals import _warp
from .correspondence_assign import (_pose_ratio, _typed_indexes,
                                    _typed_target_indexes)
from .correspondence_score import _edge_agreement
def _aniso_params(meta):
    """[L11] Validate one anisotropy side-car tuple
```

### caller `matching/m70/correspondence_refine.py:375-403` (references `_normed`)

```python
            kp_meta_a=None
            ) -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
    """Greedy gated assignment <-> least-squares affine, REFINE_ROUNDS times.

    [v2.3 Block D] ``assign_mode="union_best"`` (default) adds each A
    Place's mutual best-by-feature partner to the candidate set even when
    it lies outside the geometric gate, so a feature-matched counterpart
    displaced by out-of-plane rotation is not silently dropped.
    ``assign_mode="local"`` preserves the old gate-only behavior.
    """
    if dustbin_llr is not None:
        #: calibrated dustbin LLR is always evaluated at its zero-crossing
        c_out = 0.0
    pa_xy = np.asarray([p.anchor for p in pm_a.places], dtype=np.float64)
    za = {ch: _normed(pm_a.readouts, ch) for ch in CHANNELS}
    zb = {ch: _normed(pm_b.readouts, ch) for ch in CHANNELS}
    if feature_mat is None:
        feature_mat = _feature_matrix(za, zb, kernel_mode)
    feat_mat = np.asarray(feature_mat, dtype=np.float64)
    if allowed is not None:
        #: [Build I] hard pose-known gate: out-of-band pairs are NaN here
        #: and explicitly skipped below (mutual-best, row candidates,
        #: local consistency, assignment) -- never finite-zero scored
        #: against the dustbin.
        allowed = np.asarray(allowed, dtype=bool)
        feat_mat = np.where(allowed, feat_mat, np.nan)
    if keep_a is not None and keep_b is not None:
        #: [Build O] region restriction composed with the pose gate:
        #: out-of-region pairs become NaN + allowed=False here, so
```

### caller `matching/m70/correspondence_score.py:6-34` (references `KIND_FAMILY`)

```python
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from matching.m70 import contracts as CT
from matching.m70 import calibration as CAL
from matching.m70 import variable_similarity as VS
from matching.m70 import query_weighting as QW
from matching.m70.placemap import _in_region
from matching.m70.continuity import (KIND_FAMILY, _normed, _wrap,
                                     _wrap_signed_pi, W_MIN,
                                     dim_agreement, geometry_only_weight,
                                     kind_affinity)
from matching.m70.contracts import (CHANNELS, KERNEL_MODE, KERNEL_MODES,
                                    READOUT_TEMPERATURE,
                                    ChannelGeometry, GeometryEdge, PlaceMap,
                                    SharedAlignment)
from .correspondence_proposals import (TWO_PI, ROT_BIN, TRANS_BIN_FRAC, TOP_FAMILIES, STRUCT_FLOOR, REL_POOLS, REL_TRIM_FRAC, GATE_FRAC, REFINE_ROUNDS, TOPO_LAMBDA, EDGE_SMOOTH, COARSE_KEEP, BRIDGE_SAMPLE, BEARING_TOL, RATIO_TOL, FEAT_LAMBDA, TOPO_COST_LAMBDA, EXTRA_AGREEMENT_KEYS, _EXTRA_FLAG_KEYS, MAX_AFFINE_COND, MAX_SHEAR_DEG, IRLS_ITERS, IRLS_DELTA, SIGNED_EDGE_KEYS, _EXTRA_DICT_CACHE, EDGE_MAGNITUDE_TOLS, OPPONENT_DEADBAND)
from .correspondence_proposals import _warp
from .correspondence_assign import (_decompose, _pose_ratio, _typed_indexes,
                                    _typed_target_indexes)
def _kinds_compatible(kind_a: str, kind_b: str) -> bool:
    if kind_a == kind_b:
        return True
```

### caller `matching/m70/correspondence_score.py:35-63` (references `_wrap_signed_pi`)

```python
    fa = KIND_FAMILY.get(kind_a)
    return fa is not None and fa == KIND_FAMILY.get(kind_b)


def _bearing_agreement(bearing_a: float, bearing_b: float) -> float:
    """Wrapped angular agreement of frame-relative bearings.

    [audit 1A] Place-frame bearings are already rotation-invariant (the
    frame rotates with the place under a global rotation), so only the
    direct wrapped difference is compared.  The old ``min(d1, d2)`` with a
    ``bearing_a + rot`` shift was a loophole: a wrong bearing could pass by
    matching under the shifted convention.  [M2] the vestigial ``rot``
    parameter (explicitly unused since that fix) is removed.
    """
    d = abs(_wrap_signed_pi(bearing_a, bearing_b))
    return float(math.exp(-((d / BEARING_TOL) ** 2)))


def _ratio_agreement(dist_a: float, dist_b: float, ratio: float) -> float:
    """Continuous distance-ratio agreement: under the anisotropic pose a
    corresponding edge's normalized length scales by `ratio`
    (= g * extent_a / extent_b)."""
    if dist_a <= 0.0 or ratio <= 0.0:
        return 1.0
    r = float(dist_b) / (float(dist_a) * float(ratio))
    if r <= 0.0:
        return 0.0
    return float(math.exp(-((math.log(r) / RATIO_TOL) ** 2)))

```

### caller `matching/m70/correspondence_score.py:113-141` (references `TWO_PI`)

```python
            #: border_own_i/j ownership sides just added above): 0.5
            #: instead of a hard sign verdict.
            if k in ("bend_sign", "border_own_i", "border_own_j") \
                    and (vf == 0.0 or wf == 0.0):
                vals.append(0.5)
            else:
                vals.append(1.0 if (vf >= 0.0) == (wf >= 0.0) else 0.0)
        else:
            tol = EDGE_MAGNITUDE_TOLS.get(k, 1.0)
            dv = vf - wf
            if k == "d_theta":
                #: [Audit] d_theta is an ANGLE (tol pi/4): wrap the
                #: difference circularly first, so -pi+eps vs pi-eps
                #: agree instead of reading as maximally different.
                dv = (dv + math.pi) % TWO_PI - math.pi
            vals.append(math.exp(-((dv / tol) ** 2)))
    if vals:
        return float(sum(vals) / len(vals))
    return 0.0


def _edge_affinity(kind_a: str, kind_b: str, kind_mode: str) -> float:
    if kind_mode == "soft":
        return float(kind_affinity(kind_a, kind_b))
    return 1.0 if _kinds_compatible(kind_a, kind_b) else 0.0


def _edge_agreement(ea: GeometryEdge, eb: GeometryEdge, *,
                    ratio: float, kind_mode: str = "strict") -> float:
```

### caller `matching/m70/evaluation.py:22-50` (references `PLACE_MIN`)

```python
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from matching.m70 import CHANNELS
from matching.m70 import contracts as CT
from matching.m70 import continuity as CON
from matching.m70 import correspondence as COR
from matching.m70 import frontend
from matching.m70 import motifs as MO
from matching.m70 import placemap as PM
from matching.m70 import retrieval as RT
from matching.m70 import variable_similarity as VS
from matching.m70.placemap_v2_precompute import PLACE_MIN

SIZE = 128
FIT_OBJECTS = ("fit_ellipse", "fit_oval", "fit_square", "fit_triangle",
               "fit_cross", "fit_tall")
CONFIRM_OBJECTS = ("confirm_triangle", "confirm_cross")
SPECS: Dict[str, dict] = {
    "fit_ellipse": dict(shape="ellipse", base=(62, 104, 188), spot=(214, 76, 48),
                        nspots=4, amp=15.0, phase=0.2, seed=11),
    "fit_oval": dict(shape="ellipse", base=(188, 112, 56), spot=(50, 190, 210),
                     nspots=3, amp=12.0, phase=1.1, seed=12),
    "fit_square": dict(shape="square", base=(70, 156, 82), spot=(232, 206, 62),
                       nspots=5, amp=18.0, phase=0.7, seed=13),
    "fit_triangle": dict(shape="triangle", base=(128, 76, 172), spot=(235, 236, 240),
                         nspots=3, amp=14.0, phase=1.8, seed=14),
```

### caller `matching/m70/evaluation.py:438-466` (references `PLACE_MIN`)

```python
    view = frontend.load_view(path)
    pm = PM.build_place_map(str(path), view_id=f"{label}:{vname}",
                            object_id=f"obj/{label}", view_input=view, target=target,
                            colour_constancy=colour_constancy,
                            surface_lum_only=surface_lum_only,
                            descriptor_version=descriptor_version)
    return ViewGraph(pm, CON.build_channel_geometries(
        pm, str(path), edge_graph_mode=edge_mode, view_fields=view.fields))


def _build_vg(root: Path, label: str, vname: str, img: np.ndarray,
              colour_constancy: Optional[str] = None,
              surface_lum_only: bool = True,
              descriptor_version: str = "v1") -> Any:
    return _cached_view(root, label, vname, img.shape, img.tobytes(), PLACE_MIN,
                        "hybrid", colour_constancy, surface_lum_only,
                        descriptor_version)


def build_eth80_views(root: Path, size: int = SIZE, *, fit_only: bool = False,
                      colour_constancy: Optional[str] = None,
                      confirm_variants: Optional[Sequence[str]] = None,
                      expanded: bool = False, surface_lum_only: bool = True,
                      descriptor_version: str = "v1") -> dict:
    """Load a deterministic object-level subset of real ETH-80 images."""
    eth = find_eth80()
    if eth is None:
        raise FileNotFoundError("ETH-80 directory not reachable")
    by_category: Dict[str, List[Path]] = {}
```

### caller `matching/m70/recognition.py:1-23` (references `build_channel_geometries`)

```python
"""Public single-view path into the graded structural matcher."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from matching.m70 import contracts as CT
from matching.m70 import frontend
from matching.m70.continuity import build_channel_geometries
from matching.m70.contracts import COLOUR_CONSTANCY_MODES, ChannelGeometry, PlaceMap
from matching.m70.correspondence import match_pair
from matching.m70.placemap import build_place_map


@dataclass(frozen=True)
class ViewConfig:
    """Settings for a view representation, not score or benchmark switches."""

    #: [Build F2] None resolves per descriptor version: v1 -> "none",
    #: v2 -> clutter-gated "border_illuminant".
    colour_constancy: Literal["none", "grey_world", "retinex",
                              "border_illuminant"] | None = None
    #: [Build B3] M70 active graph is hybrid local + sparse typed long-range.
```

### caller `matching/m70/recognition.py:41-69` (references `build_place_map`)

```python
        if self.edge_graph_mode not in ("all_pairs", "knn", "hybrid"):
            raise ValueError(f"unknown edge_graph_mode {self.edge_graph_mode!r}")


@dataclass(frozen=True)
class ViewGraph:
    places: PlaceMap
    channels: dict[str, ChannelGeometry]


def build_view(path: str, *, view_id: str, object_id: str,
               config: ViewConfig = ViewConfig()) -> ViewGraph:
    """Build shared Places and their four separate channel geometries."""
    view = frontend.load_view(path)
    places = build_place_map(path, view_id=view_id, object_id=object_id,
                             colour_constancy=config.colour_constancy,
                             surface_lum_only=config.surface_lum_only,
                             descriptor_version=config.descriptor_version,
                             view_input=view)
    channels = build_channel_geometries(places, path,
                                        edge_graph_mode=config.edge_graph_mode,
                                        view_fields=view.fields)
    return ViewGraph(places, channels)


def match_views(query: ViewGraph, candidate: ViewGraph, *, vsim=None,
                motif_model=None, motif_weight: float = 0.25,
                query_weighting: bool = False,
                query_self=None,
```

### caller `matching/m70/retrieval.py:21-49` (references `_in_region`)

```python
import numpy as np

from matching.m70 import contracts as CT
from matching.m70.contracts import (CHANNELS, KERNEL_MODE, KERNEL_MODES,
                                    READOUT_DIMS, READOUT_SCALES,
                                    READOUT_TEMPERATURE, PlaceMap)

def _version_from_width(width: int) -> str:
    """Recover descriptor version from the concatenated feature width."""
    for ver in CT.DESCRIPTOR_VERSIONS:
        dims = CT.readout_dims_for(ver)
        if sum(dims[ch] for ch in FEATURE_CHANNELS) == int(width):
            return ver
    raise ValueError("unknown feature width %r" % (width,))
from matching.m70.placemap_frame import _in_region

__all__ = ["global_summary", "divisive_normalize", "pre_gate", "soft_pool",
           "place_features", "chamfer_distance", "coarse_gate",
           "PRE_GATE_TOP_M", "POOL_TAU", "PRE_GATE_KQ",
           "STAGE1_CUTOFF", "STAGE1_KEEP"]

#: [Item 5 gate] top-M survivors of the coarse pre-gate (plan: top-3 on
#: 100% of FIT cohorts).
PRE_GATE_TOP_M: int = 3
#: [audit 2C / Finding T, RESOLVED on fit32 2026-12-18] the chamfer stage
#: scores ALL FOUR channels (V1: BOUNDARY + COLOUR + SURFACE + STRUCTURE,
#: each temp/dim balanced in :func:`place_features`).  Finding T said
#: STRUCTURE (r_norm, theta -- object-centered layout) cannot live in a
#: channel set that CLAIMS layout independence; the honest resolution is to
```

### caller `matching/m70/retrieval.py:101-129` (references `_in_region`)

```python
    6. texture hists: roughness (6 bins over [0, 50] -- the clip range of
       the std/mean activity ratio, audit 2D: the old (0, 3) range stuffed
       every value >= 3 into one bin) + activity (6 bins over [0, 3]).

    fam+shape blocks measurably hurt in the v2 ladder (13/32) and are gone.
    Each block is L2-normalized before concatenation so the readout
    blocks cannot drown the histograms; ranking then uses per-dim cohort
    z-scored cosine (pre_gate), which validated well above raw cosine.
    """
    places, readouts = list(pm.places), list(pm.readouts)
    version = CT.descriptor_version_of_readouts(readouts)
    if region is not None:
        #: [v2 / section 7 fovea] the descriptor reads ONLY Places inside
        #: the ROI; out-of-region anchors cannot shift the summary.
        keep = _in_region(np.asarray([p.anchor for p in places],
                                     dtype=np.float64), region)
        if not keep.any():
            raise ValueError("region contains no Places for %r"
                             % (pm.view_id,))
        places = [p for p, k in zip(places, keep) if k]
        readouts = [r for r, k in zip(readouts, keep) if k]
    mats = {ch: np.asarray([getattr(r, ch.lower()) for r in readouts],
                           dtype=np.float64) for ch in CHANNELS}
    #: [Build A2] soft figure_weight enters downstream scoring: Places that
    #: are mostly backdrop contribute less to the coarse descriptor; default
    #: 1.0 (uniform masks / cluttered-border abstention) leaves it unchanged.
    w_fig = np.asarray([float(getattr(p, "figure_weight", 1.0))
                        for p in places], dtype=np.float64)
    w_fig = np.clip(w_fig, 0.0, 1.0)
```

### caller `matching/m70/retrieval.py:304-332` (references `_in_region`)

```python
    ``mean_d exp(-dz_d^2 / T_ch)`` per channel (so one outlier dim cannot
    dominate the distance either); ``legacy`` keeps the L2 chamfer.

    [Finding T / V1] ``FEATURE_CHANNELS`` = all four channels (see the
    constant's ledger): STRUCTURE's object-centered polar descriptors are
    included, so this vector is NOT claimed to be layout-independent --
    the honest claim is narrower (bag of local readout vectors).
    """
    if kernel_mode not in KERNEL_MODES:
        raise ValueError("unknown kernel_mode %r" % (kernel_mode,))
    readouts = list(pm.readouts)
    version = CT.descriptor_version_of_readouts(readouts)
    if region is not None:
        #: [v2 fovea] restrict the query Places to the ROI.
        keep = _in_region(np.asarray([p.anchor for p in pm.places],
                                     dtype=np.float64), region)
        if not keep.any():
            raise ValueError("region contains no Places for %r"
                             % (pm.view_id,))
        readouts = [r for r, k in zip(readouts, keep) if k]
    scales = CT.readout_scales_for(version)
    temps = CT.readout_temperature_for(version)
    blocks = []
    for ch in FEATURE_CHANNELS:
        w_ch = 1.0
        if bag_channel_weights is not None:
            w_ch = float(bag_channel_weights.get(ch, 1.0))
            if w_ch <= 0.0:
                continue
```

### caller `p6ext/consensus.py:9-37` (references `_rgb_to_lab`)

```python

Measurement reuse (verified in code): Z7a used raw ``sigma=1.0`` Lab
gradients and typified ``colour_only`` at only 0.7–1.7% of pixels.
Build Z7b instead wires the front end's own multi-scale
centre-surround contrast maps from ``perception.local_difference``
— ``activity_col_2/4`` (signed opponent-plane DoG ratios: isoluminant
sign flips fire, luminance-only blanket stripes stay dark) and
``activity_lum_2/4`` (pooled Gabor-energy DoG ratios) — replicating
their exact formulas (same planes via ``planes_from_rgb``, same
pool/centre/surround fractions, same local-Weber denominators; the
colour replica is bit-comparable to the enrollment maps, max diff
~2e-7 = float32 rounding).  The Gabor bank is built once per frame
scale and cached; responses cost ~0.15 s on a 128×228 frame, and the
colour cue needs no bank at all.  Lab (placemap's single
``_rgb_to_lab``) still supplies the L* plane for the texture cue.

Typed physical causes (per pixel, inspectable thresholds in
:class:`ConsensusConfig`; cue values are centre-surround *ratios*,
so the defaults reuse the front end's own ``DENSE_TAU`` convention):

* ``luminance_only`` — luminance-energy contrast without chroma/
  texture change: shadow / specular / luminance-stripe candidate.
  Tagged separately and *weaker* than a multi-cue outline (no
  agreement bonus); never silently upgraded.
* ``colour_only`` — opponent-colour contrast step: reflectance
  discontinuity.  Isoluminant boundaries are preserved as
  first-class evidence (brown cat on blue blanket traces cleanly
  while horizontal luminance-only blanket stripes stay out).
* ``texture_only`` — two-sided local-std(L*) difference (material
```

### caller `p6ext/consensus.py:68-96` (references `_rgb_to_lab`)

```python

Honest abstention: the motion cue is ``None`` when no flow is given;
the colour cue is ``None`` for single-channel (greyscale) input.
Invalid inputs raise typed ``TypeError``/``ValueError`` — no bare
``except`` anywhere in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter

from matching.m70.placemap_v2_precompute import _rgb_to_lab
from perception.chain_flanks import planes_from_rgb
from perception.filters import GaborBank, compute_responses, opponent_channels
from perception.local_difference import (CENTRE_FRAC, DENOM_FLOOR_FRAC,
                                         POOL_FRAC, SURROUND_FRAC,
                                         bank_sigma)

CAUSE_NONE = 0
CAUSE_LUMINANCE_ONLY = 1
CAUSE_COLOUR_ONLY = 2
CAUSE_TEXTURE_ONLY = 3
CAUSE_MOTION_ONLY = 4
CAUSE_MULTI = 5

CAUSE_NAMES: Dict[int, str] = {
```

### caller `p6ext/consensus.py:634-662` (references `_rgb_to_lab`)

```python
    unverifiable at the border ([Phase B/Addendum-6]); when None
    the consistency check itself abstains (legacy behaviour).
    """
    cfg = cfg or ConsensusConfig()
    arr, is_colour = _validate_image(image)
    h, w = arr.shape[:2]
    scales = tuple(int(s) for s in cfg.activity_scales)
    lum01 = _lum01(arr, is_colour)
    g_lum, g_lum_pre = _activity_lum_both(
        lum01, scales, periodic_strength=float(cfg.periodic_strength),
        periodic_min_groups=int(cfg.periodic_min_groups))
    opp = None
    g_col_pre = None
    if is_colour:
        lab_l = np.asarray(_rgb_to_lab(arr)[0], float)
        opp = opponent_channels(arr, linear_chroma=True)
        g_col, g_col_pre = _activity_col_both(
            np.asarray(opp, np.float64), scales)
    else:
        # [p6ext audit] greyscale L* is CIE L* [0, 100], exactly as
        # the colour branch above -- raw [0, 1] grey kept the
        # texture/edge statistics ~100x too small (the Z7b
        # greyscale texture CAUSE misclassification).
        lab_l = np.asarray(
            _rgb_to_lab(np.repeat(arr[..., None], 3, axis=-1))[0], float)
        g_col = None
    # [Build Z7c] physical shadow tag (never alters causes above).
    shadow = _shadow_likelihood(lum01, opp, g_lum, cfg)

```

### caller `p6ext/figure.py:90-118` (references `_rgb_to_lab`)

```python
inside the figure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple
import warnings

import numpy as np
from scipy.ndimage import (binary_closing, binary_dilation,
                           binary_erosion, binary_fill_holes,
                           distance_transform_edt, gaussian_filter, label,
                           sobel, uniform_filter)

from matching.m70.placemap_v2_precompute import _rgb_to_lab
from p6ext.consensus import (CAUSE_COLOUR_ONLY, CAUSE_LUMINANCE_ONLY,
                             CAUSE_MOTION_ONLY, CAUSE_MULTI,
                             CAUSE_TEXTURE_ONLY, BoundaryLayers)
from p6ext.enclosure import _enclosure_map

# cause code -> reporting barrier weight multiplier (luminance down)
_CAUSE_W = {
    CAUSE_MULTI: 1.0,
    CAUSE_COLOUR_ONLY: 0.85,
    CAUSE_TEXTURE_ONLY: 0.85,
    CAUSE_MOTION_ONLY: 0.85,
    CAUSE_LUMINANCE_ONLY: 0.25,
}

```

### caller `p6ext/figure.py:820-848` (references `_rgb_to_lab`)

```python
            0.0)
    if depth_order is not None and "parallax" in wmap:
        lo = lo + np.where(
            gro > 0.05,
            float(wmap["parallax"])
            * np.clip(np.asarray(depth_order, np.float64), -1.0, 1.0),
            0.0)
    lo = np.clip(lo, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-lo))).astype(np.float32)


def _lab_of(image) -> Optional[np.ndarray]:
    """HxWx3 float Lab for an RGB/grey frame, mirroring
    :func:`build_figure`'s input handling exactly (grey enters as
    R=G=B through the same ``_rgb_to_lab`` normalisation).  None
    for any other shape."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        _g3 = np.stack([arr, arr, arr], axis=-1)
        lab_l = np.asarray(_rgb_to_lab(_g3)[0], float)
        return np.stack([lab_l, np.zeros_like(lab_l),
                         np.zeros_like(lab_l)], axis=-1)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return np.stack([np.asarray(c, float)
                         for c in _rgb_to_lab(arr)], axis=-1)
    return None


def _norm01_lum(a) -> Optional[np.ndarray]:
```

### caller `p6ext/figure.py:888-916` (references `_rgb_to_lab`)

```python
    ``enclosure``: optional precomputed [0,1] dense enclosure map
    (see :func:`_enclosure_map`); when given it is used verbatim
    (after validation) instead of recomputing -- the runner passes
    the map it already diffused this frame [Build Z7h].  None
    computes it internally.
    """
    cfg = cfg or FigureConfig()
    if layers is None:
        raise TypeError("layers is None")
    arr = np.asarray(image)
    is_colour = False
    if arr.ndim == 2:
        shape = arr.shape
        # [Build Z7f audit fix] greyscale enters in CIE L* [0,100]
        # through the SAME _rgb_to_lab normalisation as colour
        # frames (grey read as R=G=B): uint8 [0,255] and float
        # [0,1] inputs now agree, and a max=1 uint8 frame reads
        # near-black (L* < 1) instead of L=1.0 on a 0-255 scale
        # that silently loosened every L* gate by 2.55x.
        _grey3 = np.stack([arr, arr, arr], axis=-1)
        lab_l = np.asarray(_rgb_to_lab(_grey3)[0], float)
        lab_a = np.zeros(shape)
        lab_b = np.zeros(shape)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        is_colour = True
        shape = arr.shape[:2]
        # raw input (uint8 preserved where given): _rgb01 inside
        # _rgb_to_lab owns the single scale normalisation.
        lab_l, lab_a, lab_b = (np.asarray(c, float)
```

### caller `p6ext/tracking_view.py:99-127` (references `PLACE_MIN`)

```python
    and never feed back as motion evidence.  Ego abstain -> no
    proposal (legacy prune).

    ``keep_ids`` [Build S]: when given, non-kept nodes are PRUNED
    from the copied graph (child re-slicing), so the built map
    cannot carry parent/sibling Places.

    [Build Z9.5 F2] scene-graph population is now LIVE-tracking
    driven, decoupled from foreground identity: position entries
    for nodes absent from the previous graph (replenished
    ``nid < 0`` Shi-Tomasi tracks) are ADDED as live anchors at
    their current coordinates instead of being silently dropped, and
    when ``live_ids`` is given, previous-graph nodes explained by
    NO live track are pruned as genuinely dead -- floored so the
    remaining anchor count never drops below ``PLACE_MIN`` (an
    fg-only `positions` dict must never starve the scene graph).
    Callers that cannot enumerate every live track pass
    ``live_ids=None`` (legacy: update-only, no prune)."""
    graph = copy.deepcopy(prev_graph)
    anchors = getattr(graph.subgraph, "anchor_of_node", None)
    # [Build Z9.5 CP3 regression fix for CP1 F2] unseen ids are
    # ADDED only on the live-tracking path (live_ids given, int
    # track ids from step_frame).  The legacy path restores the
    # Z9 update-only guard: _reslice_child passes str(nid) keys
    # that must never be inserted alongside int node ids (mixed
    # types crashed downstream sorting in build_place_map --
    # test_build_s reslice regression).
    _add_new = live_ids is not None

```

### caller `p6ext/tracking_view.py:276-304` (references `PLACE_MIN`)

```python
                continue
            _ox, _oy = anchors[_nid]
            _e = _ego_xy(float(_ox), float(_oy))
            if _e is None:
                continue
            if not _in_frame(_e[0], _e[1]):
                _stale.add(_nid)
                continue
            anchors[_nid] = _e
            if node_positions is not None and _nid in node_positions:
                node_positions[_nid] = _e
    if live_ids is not None and anchors is not None:
        _live = set(live_ids)
        _n_keep = sum(1 for _n in anchors if _n in _live)
        from matching.m70.placemap_v2_precompute import PLACE_MIN as _PLACE_MIN
        if _n_keep >= int(_PLACE_MIN):
            _anchored = set(anchors)
            _dead = [n for n in anchors if n not in _live]
            # [Phase B/Addendum-2] motion no longer vetoes places:
            # an anchored-but-idle node (its track read as
            # background/still this frame) is KEPT when
            # colour/surface continuity PROPOSES it -- its current
            # patch colour matches (mean |dRGB| <= 20) a LIVE
            # anchor within 1 support radius, proposals capped
            # at 20% of the live count, best matches first
            # (single step; chained variants flooded ~2000
            # anchors/frame on cat1 and starved figure seeds --
            # measured, see commit).  The proposal is
            # recorded on the graph (b2_proposers); proposed
```

## Pin tests (index only — bodies live in tests/)

- `tests/dense_harness.py`: (helpers)
- `tests/test_atoms_part1.py`: `test_axial_contrast_independent_of_polarity`, `test_boundary_aligned_to_patch_ang0_invariance`, `test_boundary_chroma_share_isoluminant`, `test_boundary_collapsed_raw_mag_nonconstant`, `test_colour_centre_surround_dims`, `test_empty_disk_no_fabrication`, `test_flat_colour_valid`, `test_form_contracts_and_radii`, `test_golden_precompute_bit_identity`, `test_isoluminant_boundary_valid`, `test_layout_ax_sector_centered_on_ridge`, `test_layout_logcontrast_and_polarity_dims`, `test_layout_separates_junctions`, `test_polar_smooth_cached_per_precompute`, `test_surface_band_ratios_present_and_gated`, `test_tier_agreement_blocks`, `test_two_sided_form_selection`, `test_valid_mask_partial_clipping`, `test_zero_cv2_in_atoms_package`
- `tests/test_atoms_part2_5a.py`: `test_artifact_roundtrip_and_guards`, `test_blob_layout_abstains_low_coherence`, `test_boundary_collapsed_survives_partial_occlusion`, `test_compute_globals_mean_spread_and_floor`, `test_fit_form_curve_gate_and_neutral_abstain`, `test_fit_kernel_temperature_bisection`, `test_fit_temperature_bisection`, `test_flat_patch_colour_pair_level_abstain`, `test_invariance_gate_exposure_and_rotation`, `test_old_artifact_schema_raises`, `test_raw_distance_mask_overlap_and_value`, `test_split_isolation_and_unlabelled_guards`, `test_textured_patch_layout_valid_small_radius`
- `tests/test_build_a2_place.py`: `test_a2_canonical_frame_surface_and_colour_invariant_to_90deg`, `test_a2_cluttered_border_abstains_with_weight_one`, `test_a2_place_stability_under_rotation_and_brightness`, `test_a2_real_pipeline_place_stability`, `test_a2_uniform_border_soft_figure_weight_prefers_object`
- `tests/test_build_a3_edges_correspondence.py`: `test_a3_amodal_link_surface_fold_border_ownership_symmetry`, `test_a3_arc_with_20deg_tangents_emits_cocircular`, `test_a3_border_ownership_does_not_swallow_vertex_or_amodal_cues`, `test_a3_collinear_corner_junction_and_graded_single_flag`, `test_a3_default_is_hungarian_dustbin_occlusion`, `test_a3_figure_weight_modulates_edges_and_pair_score`, `test_a3_fit_block_sign_contract`, `test_a3_geometry_only_conf_is_rotation_tolerant_and_feature_independent`, `test_a3_local_consistency_beats_single_global_affine_on_piecewise_depth`, `test_a3_parallel_lines_emit_parallel_not_cocircular`, `test_a3_r_geom_drops_on_noisy_alignment_and_conf_is_independent`, `test_a3_sparse_long_range_edges_and_decoupled_geom_photo_fields`, `test_a3_structure_survives_90_degree_rotation`, `test_a3_t_junction_and_vertex_reach_place_flags_and_family`, `test_a3_termination_is_capped_and_part_offset_has_no_agr_gate`
- `tests/test_build_b1_variable_similarity.py`: `test_b1_conf_and_r_geom_do_not_depend_on_readout_weights`, `test_b1_fit_feature_and_edge_kind_sign_and_bounds`, `test_b1_structure_modulation_both_directions_and_support_shrink`
- `tests/test_build_b2_repetition_motifs_query.py`: `test_b2_motif_blend_raises_score_without_overwriting_raw_evidence`, `test_b2_query_weighting_uses_only_query_self_evidence`, `test_b2_repetition_sharing_does_not_inflate_ten_duplicates`, `test_b2_three_place_motif_recurrence_cross_channel_and_perturbation`
- `tests/test_build_b3_wiring_eval.py`: `test_b3_audit_checklist_typed_anchors_cache_and_narrow_excepts`, `test_b3_evaluation_is_explicit_disjoint_and_has_bag_baseline`, `test_b3_pipeline_wires_modules_in_order_and_gates_dorsal_for_stills`, `test_eth80_builder_split_and_view_cache`
- `tests/test_build_c1_real_stability.py`: `test_graph_flags_reads_junction_sidecar_within_support`, `test_real_128_place_stability_and_scale_normalized_drift`, `test_real_scene_t_and_vertex_junction_signals`, `test_vertex_detector_emits_y_l_and_arrow_subtypes`
- `tests/test_build_c2_structure.py`: `test_canonical_readout_quarter_turn`, `test_explicit_query_weights_change_fusion_not_channel_scores`, `test_motif_score_counts_distinct_query_centers`, `test_structure_relations_coexist_and_cover_middle_gap`
- `tests/test_build_f2_v2_invariants.py`: `test_border_gate_is_one_shared_cielab_rule`, `test_border_illuminant_beats_grey_world_and_clutter_abstains`, `test_border_illuminant_does_not_rescale_global_peak`, `test_pava_coverage_and_dustbin_llr_hooks`, `test_pc_motif_llr_is_real_same_vs_diff_fit_evidence`, `test_vote_mode_default_per_channel_and_vote_conflict`
- `tests/test_build_f3_audit_fixes.py`: `test_bent_beam_arc_not_beaten_by_s_bend`, `test_border_illuminant_abstains_on_black_border`, `test_bundle3d_accepts_v1_rejects_v2`, `test_color_constancy_linear_light_and_scale_unified`, `test_dense_field_luminance_orientation_is_chroma_free`, `test_extra_agreement_allowlist`, `test_f3b_proposal_matrix_ignores_masked_colour`, `test_f3b_vote_conflict_denominator_excludes_removed_colour`, `test_field_cache_key_uses_all_triple_components`, `test_motif_similarity_v1_and_fails_loud_on_mixed`, `test_pc_eval_motif_llr_symmetric_pairing`, `test_pc_eval_vote_conflict_raw_and_cache_keys`, `test_rgb_to_lab_scale_normalisation_is_unified`, `test_sample_lab_masks_invalid_pixels`, `test_selective_clip_thresholds_are_linear`, `test_surface_activity_is_pure_log_difference_no_floor`, `test_texture_barrier_absolute_floor`, `test_view_precompute_equivalence_and_speed`, `test_w_cross_has_no_w_th_factor`
- `tests/test_build_f_channel_independence.py`: `test_active_channels_gates_proposals_and_feature`, `test_build_place_map_v1_dims_and_gates`, `test_channel_independence_for_readouts_edges_and_repetition`, `test_collapsed_channel_does_not_collapse_default_proposals`, `test_colour_constancy_is_clutter_gated`, `test_descriptor_no_nan_on_flat_empty_and_tiny_patches`, `test_isoluminant_colour_stripes_do_not_change_non_colour_readouts`, `test_linear_fusion_keeps_dissenting_channel`, `test_match_pair_smoke_v1`, `test_retrieval_and_bag_work_for_v1`, `test_struct_floor_does_not_damp_other_channels_by_default`
- `tests/test_build_g_warp_orbit.py`: `test_binder_module_is_deleted_and_unimported`, `test_bounded_local_warp_deleted`, `test_build_graph_mints_without_binder_edges`, `test_folded_attribute_never_claims_a_position`, `test_match_pair_orbit_wiring_and_graceful_abstention`, `test_orbit_depth_abstains_on_degenerate_view_change`, `test_orbit_depth_abstains_on_rigidity_violation`, `test_orbit_depth_recovers_depth_on_v1`
- `tests/test_build_h.py`: `test_border_illuminant_applies_no_post_gain_clip`, `test_junction_grid_matches_bruteforce_including_borders`, `test_pose_known_invalid_views_fail_loudly_and_off_by_default`, `test_pose_known_orbit_still_abstains_on_degenerate_views`, `test_pose_known_restricts_candidates_upstream`, `test_query_weighting_prevents_corrupted_channel_dilution`
- `tests/test_build_i.py`: `test_bag_score_anchor_permutation_purity`, `test_canonical_frame_fusion_no_mixed_frames_overlap_inflation`, `test_chained_covariance_rotation_and_offdiagonals`, `test_depth_sign_resolved_by_depth_order_not_point_count`, `test_image_level_patch_permutation_bag_high_3d_rejects`, `test_orthographic_pose_det_plus_one_and_floors`, `test_place_bundle3d_separate_slots_and_summary`, `test_pose_known_llr_profile_no_out_of_band_leak`, `test_query_weights_agreement_scaled_all_collapse_abstains`, `test_query_weights_agreement_scaled_suppresses_babbling_channel`, `test_rigidity_split_hinged_two_part_splits`, `test_rigidity_split_rigid_object_no_split`, `test_verifier_rejects_descriptor_scrambled_correspondences`, `test_visibility_conditioned_dustbin_both_modes`
- `tests/test_build_l.py`: `test_chain_formation_type_hints_resolve`, `test_condition_confidence_finite_guards`, `test_decide_channel_scales_finite_filter`, `test_fit_channel_weights_default_mean_normalized`, `test_fit_combo_weights_bounded_lbfgsb`, `test_pose_known_diag_out_finite_and_efficient`, `test_query_self_weights_colour_view_guard`, `test_ring_order_cache_keys_link_order`, `test_run_query_single_pass_unified`, `test_unified_skips_coverage_multiply_and_modifiers`, `test_verify3d_planar_z0_recovers_and_depth_disambiguates`, `test_verify3d_rejects_nonfinite_cloud`, `test_verify3d_tilted_arbitrary_plane_recovers`
- `tests/test_build_m.py`: `test_camera_pose_validation`, `test_co3d_loader_dicts_and_gz`, `test_colmap_loader`, `test_end_to_end_synthetic_scene`, `test_filter_candidates_equivalence`, `test_frame_graph_band_and_determinism`, `test_fusion_gated_ranking_direction`, `test_fusion_helper_contract`, `test_hygiene_invariants`, `test_match_pair_pose_known_camera_pose_gate`, `test_normalize_scale_invariance`, `test_orbit_depth_equivalence_and_arbitrary_pose`, `test_resolve_camera_rejects_bad_inputs`, `test_tag_pose_equivalence_bundle3d`
- `tests/test_build_o.py`: `test_adapter_fit_view_pose_rotated_target`, `test_adapter_load_places_wires_geoms`, `test_chromatic_edge_opponent_signal_present`, `test_cohort_matrix_none_becomes_nan_rows_kept`, `test_colmap_txt_comments_blanks_nonmonotonic`, `test_colmap_txt_malformed_raises`, `test_fuse_chained_points_fallbacks`, `test_fuse_chained_points_information_form`, `test_mutual_feat_displacement_cap_rejects_far_identical`, `test_near_coherence_windowed_luminance`, `test_pooled_tensor_not_gated_by_flat_anchor_pixel`, `test_region_degenerate_fallback_keeps_matching_alive`, `test_region_mask_keeps_all_pairs_inside_disk`, `test_shading_continuity_abstains_on_zero_coherence`, `test_surface_edges_never_abstain`, `test_surface_step_floors_pinned_v1_only`, `test_tanh_enrollment_bounds_ordering_mean_one`, `test_tanh_enrollment_extreme_negative_gap_floored`, `test_verify3d_affine_tilt_candidates`, `test_verify3d_correct_and_empty_edges_never_reject`, `test_verify3d_gross_depth_inversion_rejected`, `test_view_precompute_surface_maps_masked_at_clipped_pixels`
- `tests/test_build_p.py`: `test_fit_view_pose_hint_beyond_30deg`, `test_load_view_resize_contract`, `test_match_pair_region_side_scoping`, `test_mutcap_refine_unit_affine_residual`, `test_mutcap_system_pan_survival`, `test_pipeline_no_correspondence_abstains_not_crashes`, `test_radial_relief_null_on_noise_and_shuffle`, `test_radial_relief_recovers_inverse_depth`
- `tests/test_build_q.py`: `test_deformgraph_all_edges_cut_and_add_after_tear`, `test_deformgraph_single_node_and_no_edges`, `test_eth80_sequential_residual_cached`, `test_fg_mask_kwarg_rejected`, `test_fit_pose_empty_input_safe`, `test_fit_pose_lam_clamp_terminates`, `test_fit_pose_rank_deficient_subset_safe`, `test_fit_pose_singular_whitener_safe`, `test_high_parallax_180_novel_bin_still_reaches_l5`, `test_ortho_from_pose_convention`, `test_partgraph_permutation_null_below_true`, `test_repeated_rejections_trigger_reinit_and_clear_evidence`, `test_require_frame_contract_direct`, `test_runner_depth_frame_mismatch_no_crash`, `test_runner_ego_unobservable_abstains`, `test_runner_reinit_archives_evidence_and_clears_tracks`, `test_runner_static_inplane_no_l5_spam`, `test_scorer_non_stacking`, `test_seam_test_rank_deficient_subsets_safe`, `test_synthetic_sequential_deform_residual`, `test_tracked_map_geom_reuse_guard`, `test_trackidmap_inherit_and_reset`, `test_verify_anchor_allow3d_enforced`, `test_viewbins_ref_dist_zero_is_not_missing`
- `tests/test_build_r.py`: `test_abstention_observable_z_false`, `test_abstention_ortho_relief_exceeds_sigma`, `test_drop_part_observable_exactly_once`, `test_hinge_split_clean`, `test_part_hull_mask_lowers_structure_drift`, `test_residual_table_dense_vs_coarse`, `test_rigid_orbit_zero_false_splits`
- `tests/test_build_s.py`: `test_affine_scale_none_tilted_plane`, `test_drift_uses_anchor_predicted_residuals`, `test_estimator_recovers_twin_depth_order`, `test_fuse_chained_points_drops_sentinel_and_validates`, `test_global_scale_regions_independent`, `test_keyframe_track_id_snapshot`, `test_partgraph_calibrate_permutation_null`, `test_partgraph_dustbin_4_vs_6`, `test_partgraph_legs_vs_spokes`, `test_partgraph_polarity_abstains_isotropic_top`, `test_planar_twin_proper_and_involution`, `test_ptp_per_axis_ortho_scale`, `test_reference_cov_frozen_baseline_and_z_guard`, `test_reinit_clears_all_stage2_state`, `test_require_frame_rejects_stale_despite_consistency`, `test_reslice_child_prunes_and_fallback`, `test_score_uses_child_place_map`, `test_seam_band_margin_classification`, `test_stage3_non_stacking_and_abstention`, `test_stage3_top_unambiguous_only`, `test_verify_staged_recovers_proper_pose`, `test_verify_staged_twin_branch_never_mirror`
- `tests/test_build_x.py`: `test_cov_ref_not_scaled_by_sigma`, `test_mask_place_map_helper_and_floor`, `test_phaseb_centered_depths_fall_back_to_ortho`, `test_refresh_2d_preserves_fg_mask_and_view_id`, `test_unobservable_hygiene_and_trust_bypass`
- `tests/test_extended_representations.py`: `test_append_only_old_slots_bit_identical`, `test_boundary_extended_coverage_abstention`, `test_boundary_extended_gabor_tied_to_support`, `test_boundary_extended_log_ratio_scale_invariant`, `test_boundary_extended_valid_col_gates_chroma_slots`, `test_boundary_log_ratio_matched_logopp_units`, `test_chroma_only_vs_lum_only_edge`, `test_chroma_share_material_vs_shadow`, `test_colour_axial_triple_fires_zero_gabor`, `test_colour_centre_surround_gated_by_valid_col`, `test_colour_dab_is_vector_norm_hue_rotation_counts`, `test_colour_edge_sided_contrast_slot60`, `test_colour_slot60_isoluminant_edge_fires`, `test_colour_slot60_lab_fallback_scaled`, `test_curvature_circle_vs_straight_edge`, `test_extended_slot_scale_floors`, `test_gabor_wavelengths_scale_below_r10`, `test_pooled_chroma_orientation_gates_invalid_sites`, `test_structure_annulus_valid_fraction_through_readouts_for`, `test_structure_extended_annulus_valid_fraction_counts_valid`, `test_structure_extended_histograms_sum_to_one`, `test_structure_extended_ring_landmark_floor`, `test_structure_extended_valid_col_gates_chroma_hists`, `test_structure_lum_hist_gates_by_valid`, `test_texture_phase_stripes_vs_ramp`
- `tests/test_l7_l8_l9_l15b_flags.py`: `test_all_new_flags_default_off`, `test_l15b_region_shape_shadow_attenuation`, `test_l15b_shadow_mean_accepts_array_points`, `test_l15b_surface_member_vertices_sampled`, `test_l15b_surface_shadow_attenuation`, `test_l7_age_once_per_call_and_permanence`, `test_l7_border_frac_veto_and_boundary`, `test_l7_enc_motion_or_rescue`, `test_l7_fg_motion_ego_compensation`, `test_l7_freeze_garbage_kwargs_never_raise`, `test_l7_frozen_guards_flagoff_freezes`, `test_l7_guard_parsers_reject_bool_and_inf`, `test_l7_hold_resets_veto_streak`, `test_l7_note_inert_when_flag_off`, `test_l7_periodic_reg_veto`, `test_l7_provisional_revocation_three_vetoes`, `test_l7_runner_freeze_helpers`, `test_l7_runner_tick_revokes_and_clears_z4_region`, `test_l7_static_tracks_do_not_rescue_low_enclosure`, `test_l7_step_frame_freeze_frame_not_aged`, `test_l8_build_place_map_descriptors_invariant`, `test_l8_interior_map_helper_contract`, `test_l8_nonfinite_interior_abstains`, `test_l8_place_figure_weight_cluttered`, `test_l8_reslice_child_passes_interior`, `test_l8_runner_info_floor`, `test_l8_step_frame_primary_build_passes_interior`, `test_l9_parts2d_live_resolution_in_motion_gate`, `test_l9_static_candidates_when_all_fg_lapsed`, `test_l9_static_readmit_blocked_unless_hold`, `test_l9_static_readmit_hold_admits_without_cold_effects`
- `tests/test_lenses_audit_fixes.py`: `test_anchor_polarity_clamps_to_declared_span`, `test_anchor_polarity_non_finite_split_abstains`, `test_chain_clip_bin_rejects_bool_and_degenerate_span`, `test_contour_tangent_hairpin_one_sided_fallback`, `test_contour_tangent_is_local_and_ring_aware`, `test_contour_tangent_malformed_ordinal_skipped`, `test_contour_tangent_ring_matches_travel_members`, `test_contourlens_fg_gate_drops_u_contradicted_edge`, `test_contourlens_fg_gate_drops_v_only_contradicted_edge`, `test_contourlens_fg_gate_measures_from_bo_anchor_position`, `test_endstopped_argmax_ignores_low_energy_channels`, `test_endstopped_flat_plateau_emits_nothing`, `test_illusory_strength_is_clamped_before_bin_and_population`, `test_junction_lens_rejects_two_slot_rows`, `test_keypoint_nms_matches_reference_algorithm`, `test_keypoint_nms_non_positive_scales_do_not_produce_nan`, `test_open_polyline_endpoints_do_not_pollute_curvature_histogram`, `test_ownership_contradiction_helper`, `test_region_shape_fold_population_uses_bin_centre`, `test_surface_degraded_fallback_abstains_flat_on_absent_slots`, `test_surface_flank_none_hue_abstains_on_both_paths`, `test_surface_full_pooled_unpopulated_colour_still_governs`, `test_surface_partial_pooled_falls_back_per_axis_to_colour`, `test_surface_partial_pooled_unpopulated_colour_agrees_with_bins`, `test_surface_pooled_material_overrides_colour_in_bins`
- `tests/test_m63_d15_curve_edge_strength.py`: `test_fresh_edge_with_pending_signal_links_the_chain`
- `tests/test_m70_audit_fixes.py`: `test_aniso_params_rejects_bool_components`, `test_batch3_bag_channel_weights`, `test_batch3_boundary_upgrades`, `test_batch3_build_place_map_hooks`, `test_batch3_continuity_and_correspondence_hooks`, `test_batch3_continuity_knn_and_missing_edges`, `test_batch3_retrieval_and_pooling`, `test_border_ownership_edge_emits_opposite_signs_only`, `test_calibration_profile_load_refuses_missing_stale_and_tampered_provenance`, `test_dense_field_cache_invalidates_same_path_rewrite`, `test_depth_frame_roundtrip_and_mixed_frame_rejection`, `test_epipolar_band_width_scales_to_map_b_pixels`, `test_estimate_orthographic_pose_tilted_planar_regression`, `test_estimate_orthographic_pose_vertical_plane_regression`, `test_extra_agreement_dtheta_wrap_and_signed_border_own`, `test_extract_motifs_frame_aligned_bearings`, `test_fit_evidence_drops_nonfinite_rows`, `test_item2_hungarian_c_out_validation_and_no_drop`, `test_item2_rel_holdout_guard`, `test_item4_continuity_knn_duplicate_anchors_zero_self_loops`, `test_item6_surface_lum_only_dark_background_guard`, `test_modulation_rejects_nonfinite_confidence`, `test_parallax_parallel_flow_admits_near_zero_negative_rho`, `test_place_bool_and_observable_depth_contract`, `test_place_bundles_falls_back_to_lifted_place_depth_and_rejects_conflicts`, `test_place_channel_scores_and_discrimination_run`, `test_refine_stable_ties_and_edge_denominators`, `test_reliability_rejects_nonfinite_auc`, `test_reliability_requires_every_channel`, `test_score_colour_query_weights_sliced_to_features`, `test_score_zero_agreement_edge_counts_evaluated`, `test_structure_mirror_sector_reflection_mapping`, `test_veto_weights_preserve_mean_and_all_veto_abstains`
- `tests/test_m70_continuity.py`: `test_kind_vocabularies_are_pairwise_disjoint`
- `tests/test_m70_contracts.py`: `test_channel_geometry_rejects_foreign_place_ids_and_channels`, `test_contract_round_trips_through_dict_and_json`, `test_contracts_are_frozen`, `test_evidence_contract_and_calibration_floor`, `test_geometry_edge_applies_the_directed_frame_rule_to_bearing`, `test_m70_code_digest_moves_with_package_bytes`, `test_map_provenance_is_narrow_and_kind_checked`, `test_place_normalizes_angles_without_folding_to_undirected_pi`, `test_provenance_carries_source_and_settings_digests_and_verify_refuses_stale`, `test_readouts_keep_four_separable_slots`, `test_schema_mismatch_is_refused`, `test_shared_alignment_contract`, `test_shared_place_ids_gate_accepts_identical_sets_and_names_the_diff`
- `tests/test_m70_correspondence.py`: `test_absolute_colour_shift_preserves_ranking`, `test_bearing_agreement_wraps_at_the_2pi_seam`, `test_coverage_penalty_caps_lucky_pairs`, `test_struct_floor_damps_the_collapse_but_not_a_mid_value`, `test_typed_edge_agreement_rules`
- `tests/test_m70_frontend_isolation.py`: `test_constancy_is_stored_and_used_by_colour_edges`, `test_dense_cache_keys_only_dense_settings`, `test_dense_frontend_uses_linear_opponents_and_reflected_borders`, `test_grey_world_keeps_linear_channel_ratios_at_highlights`, `test_image_to_segregated_structural_match_in_clean_process`
- `tests/test_m70_hygiene.py`: `test_agreement_matrices_match_scalar_kernel_both_modes`, `test_canonical_keys_are_pure_and_order_independent`, `test_m70_hot_path_never_imports_binder`, `test_median_nn_distance_and_effective_radius`, `test_relational_term_vectorized_matches_scalar_formula`, `test_size_ratio_absent_rules`, `test_symmetric_knn_filter_union_distance_and_identity`, `test_vote_conflict_is_none_for_non_per_channel_source_contract`
- `tests/test_m70_pack1_upgrades.py`: `test_conf_bit_identical_under_recomputed_readout_weights`, `test_conf_independent_of_edge_weight_mode`, `test_conf_neutral_without_edges`, `test_lift_sets_observable_z_only_when_measured`, `test_match_pair_conf_geometry_is_readout_independent_on_fixed_correspondence`, `test_match_pair_exports_raw_affine_and_uniqueness_margin`, `test_match_pair_rejects_bad_rel_knob_values`, `test_orbit_depth_alignment_scale_is_informational_only`, `test_orbit_depth_planar_foreshortening_adds_no_false_error`, `test_orbit_depth_rigidity_drift_widens_sigma_z`, `test_orbit_depth_sigma_z_uses_hypot_over_s_not_s_squared`, `test_place_observable_z_default_and_backward_roundtrip`, `test_query_weights_same_scheme_reliabilities_accepted`, `test_query_weights_uniform_reliability_isolates_spread`, `test_query_weights_veto_below_chance_is_experimental`, `test_relational_term_default_uses_full_pair_set`, `test_relational_term_pools_mean_trimmed_median`, `test_relational_term_use_warp_toggle`, `test_struct_floor_toggle`
- `tests/test_m70_part2c.py`: `test_agreement_matrices_metadata_never_enters_distance`, `test_bearing_tol_tightened`, `test_pair_topology_per_channel_averaging`, `test_place_channel_scores_and_place_feature_ignore_metadata`, `test_pooled_tensor_coherent_field`, `test_pooled_tensor_isotropic_noise_low_coherence`, `test_pooled_tensor_zero_field_and_edge_window`, `test_query_self_edge_weights_use_breadth_not_count`, `test_query_self_feat_weights_stop_rewarding_jitter_dims`, `test_query_self_weights_coherence_gate`, `test_slice_feature_rows_widths`, `test_typed_structure_is_continuity_only`, `test_vs_channel_similarity_ignores_metadata_slots`
- `tests/test_m70_placemap.py`: `test_bilinear_sample_is_exact_on_ramps_and_constants`, `test_border_illuminant_mask_excludes_saturated_dark`, `test_chroma_and_fold_slots_are_circularly_encoded`, `test_constancy_unified_m70_v3_clipped_border_robust`, `test_coverage_and_count_variation_math`, `test_directed_frame_is_radial_and_never_mod_pi`, `test_directed_frame_prefers_coherent_polarity_near_the_centroid`, `test_object_frame_is_median_based_and_robust`, `test_polar_offsets_are_rings_by_sectors_in_the_directed_frame`, `test_readout_dims_and_scales_are_pinned`, `test_rgb_to_lab_known_values`
- `tests/test_m70_v2_e2e_synthetic.py`: `test_e2e_synthetic_image_chain`
- `tests/test_m70_v2_synthetic.py`: `test_border_ownership_opposite_detections_cancel_to_zero`, `test_channel_similarity_and_modulation_are_bounded_and_monotone`, `test_coarse_gate_region_restricts_query_places`, `test_coarse_gate_ties_are_deterministic`, `test_continuity_emit_mode_validates_and_hard_is_default`, `test_edge_similarity_weights_and_co_present_signal`, `test_edge_terms_are_real_four_component_dict_not_composite_label`, `test_every_m70_module_is_covered_by_the_code_digest`, `test_explicit_vsim_mode_overrides_learned_static_profile_mode`, `test_fit_edge_parameters_loo_fold_does_not_leak_held_out_object`, `test_fit_edge_parameters_prefers_discriminative_term`, `test_fit_edge_parameters_zero_signal_and_low_support_uniform`, `test_fovea_region_isolates_frame_scale_and_summary`, `test_geometry_only_edge_weights_and_co_presence_are_selectable`, `test_geometry_only_weights_ignore_readout_swap_and_coupled_reacts`, `test_independent_per_channel_vote_unaffected_by_vetoing_channels`, `test_llr_curve_score_is_non_decreasing_on_dense_grid_synthetic`, `test_missing_edge_rows_do_not_poison_geometric_edge_terms`, `test_per_channel_voting_converges_to_one_shared_alignment`, `test_readouts_for_rejects_mismatched_nodes_and_dense_pts`, `test_refine_rollback_keeps_pairs_and_affine_in_sync`, `test_robust_affine_downweights_outliers_and_bounds_reject`, `test_signed_border_ownership_flips_with_figure_side`, `test_soft_edge_kind_compat_and_modes`, `test_structure_modulation_uses_tolerance_and_leaves_raw_node_intact`, `test_variable_similarity_is_bounded_and_shrinks_toward_uniform`, `test_variable_similarity_low_support_and_zero_signal_return_uniform`, `test_vote_conflict_metric_behaves_sensibly`, `test_vsim_outputs_exposed_separately_and_raw_node_untouched`
- `tests/test_m70_v2_v21_synthetic.py`: `test_bilateral_symmetry_fires_on_mirrored_points`, `test_chamfer_distance_per_dim_kernel_and_legacy_selectable`, `test_cocircular_curvature_sign_separates_c_and_s_curves`, `test_collinear_requires_both_endpoints_aligned`, `test_flat_patch_emits_no_spurious_boundary_edges`, `test_geometry_only_weight_corner_turn_keeps_half_weight_at_90deg`, `test_isophote_curvature_distinguishes_curved_contour_and_flat_ramp`, `test_opponent_deadband_and_part_offset_survival`, `test_roughness_floor_and_count_one_isotropy_shrink`, `test_single_outlier_dim_does_not_collapse_channel`, `test_uniform_tiny_noise_emits_zero_step_kinds`
- `tests/test_m70_v2_v21_upgrades_synthetic.py`: `test_bend_sign_zero_is_neutral_not_c_curve`, `test_coarse_colour_dims_are_written_for_low_frequency_stability`, `test_colour_anchor_lab_slice_excludes_coarse_dims`, `test_comb_geometric_mean_vetoes_one_collapsed_channel`, `test_edge_reciprocity_cue_is_soft_in_extra_agreement`, `test_frame_angle_blend_has_no_180_degree_jump_at_r_norm_012`, `test_junction_type_split_distinguishes_T_from_3d_vertices`
- `tests/test_m70_v2_v22_synthetic.py`: `test_bilateral_symmetry_accepts_mirror_and_rejects_point_reflection`, `test_channel_distinct_selection_priorities_and_jaccard_diagnostic`, `test_collinear_emitter_weight_matches_geometry_only_weight`, `test_curvature_is_gated_by_gradient_magnitude_floor`, `test_estimate_mirror_axis_prefers_vertical_on_wide_bilateral_shape`, `test_estimated_mirror_axis_reflects_principal_orientation`, `test_flags_use_saturated_presence_not_fraction_of_all_nodes`, `test_long_range_part_offset_survives_weight_floor_and_structure_bands`, `test_oriented_energy_histogram_bins_and_slots`, `test_sidecar_detections_feed_flags_in_readouts`, `test_sidecar_positions_are_read_without_touching_anchor_of_node`, `test_stale_sidecar_ids_without_signature_are_skipped`, `test_step_weights_use_strength_and_gap_not_endpoint_agreement`, `test_structure_slot3_is_local_landmark_density_not_local_extent`, `test_surface_shading_gradient_magnitude_and_directed_frame`, `test_termination_kind_is_in_disjoint_vocabulary_and_weight`, `test_v_shape_is_rejected_by_mutual_tangent_alignment`
- `tests/test_m70_wiring_smoke.py`: `test_adapter_foveated_center_and_channel_mask`, `test_dorsal_geometry_edge_schema_matches_repo`, `test_pack1_end_to_end_smoke`
- `tests/test_new_cues.py`: `test_build_2d`, `test_common_fate_pause_holds`, `test_ego_gate_unblocks_parallax_map_build`, `test_ego_regimes`, `test_form_cues_segregated`, `test_fusion_conflict_and_ablation`, `test_looming`, `test_occlusion_and_accretion`, `test_ordinal_pairs_populated_and_ablated`, `test_parallax_order_and_yaw_ambiguity`, `test_ref2d_refresh_on_overlap_drop`, `test_rigidity_2d`, `test_track_mask_and_split`
- `tests/test_phaseB_tracked_view.py`: `test_active_anchors_region_only_proposers_guarded`, `test_b2_proposal_cap_never_exceeds_live`, `test_distant_sidecar_follows_ego_not_neighbour_drag`, `test_distant_sidecar_stale_when_ego_abstains`, `test_freeze_enc_contrast_excludes_border_abstain`, `test_no_proposal_when_ego_abstains`, `test_out_of_frame_measured_anchor_dropped_not_clipped`, `test_provisional_motion_seeds_pre_bank`, `test_still_part_proposed_by_colour_continuity`
- `tests/test_wiring_contracts.py`: `test_bundle_check_exits_zero`, `test_every_live_py_owned_exactly_once`, `test_fourteen_folders_with_wiring_and_bundles`, `test_global_maps_exist`, `test_matching_has_zero_cv2_imports`, `test_no_new_forbidden_cross_folder_imports`
- `tests/test_z5_fixes.py`: `test_amodal_swallowed_legacy_fires_additive`, `test_bilateral_typed_suppresses_part_offset`, `test_colour_local_threshold_emits_steps`, `test_colour_local_threshold_uniform_view_stays_silent`, `test_colour_step_mode_validated`, `test_containment_typed_suppresses_part_offset`, `test_coverage_fill_reaches_low_texture_region`, `test_mem_coast_holds_when_memory_matches`, `test_mem_coast_relaxes_on_false_lock`, `test_mem_occlusion_relaxes_and_empty_abstains`, `test_mem_off_and_no_ref_abstain`, `test_mem_proposal_rejected_on_false_lock`, `test_mem_small_object_synthetic`, `test_structure_selection_reserves_typed_kinds`, `test_support_radius_pin_honored_and_validated`, `test_z5_flag_removed`
- `tests/test_z7a_consensus.py`: `test_consensus_bitwise_deterministic`, `test_eval_script_pins_cv2_single_thread`, `test_flat_frame_is_honest_zero`, `test_greyscale_abstains_on_colour`, `test_interior_reflectance_stripe_preserved_in_B`, `test_isoluminant_colour_only_preserved`, `test_motion_only_observable_and_honest_abstention`, `test_multi_cue_stronger_than_single_cue`, `test_shadow_not_upgraded_at_centreline`, `test_texture_only_at_matched_mean_and_hue`, `test_typed_errors_only`, `test_unscorable_anchor_weak_keyframe_abstains_not_relaxes`, `test_unseen_object_typed_ring_empty_interior`
- `tests/test_z7e_runner_persistence.py`: `test_cross_regime_verify_production_path`, `test_eval_figure_iou_exact`, `test_parallax_rasterizer_and_near_ne_figure`, `test_persistence_prototype_purity_from_seeds`, `test_runner_figure_gain_wiring`, `test_temporal_decay_and_prototype_freeze`, `test_temporal_persistence_recovers_still_frame`, `test_temporal_persistence_terminates_on_drift`
- `tests/test_z7f_info_consistency.py`: `test_cold_pool_abstains_without_fg_identity`, `test_colour_v2_metadata_excluded_neutrals_abstain`, `test_default_cfg_bit_identical_and_near_not_figure`, `test_eval_harness_persistence_wiring`, `test_freeze_anchor_default_is_legacy`, `test_freeze_anchor_defers_low_info_then_freezes_structured`, `test_freeze_warmup_resets_on_lowinfo_and_proto_jump`, `test_fuse_gain_exterior_plateau_no_glow_interior_no_holes`, `test_grey_normalization_float_uint8_and_dark`, `test_interior_stripe_holefill_survives_in_F_typed_in_B`, `test_orientation_gate_seals_stripes_control_unites`, `test_origin_lut_cold_priority_and_ttl_reset`, `test_pooling_ridges_stay_distinct`, `test_recall_coverage_asymmetric_cross_regime`, `test_regressions_bundle_rasterize_fingerprint_persist`, `test_richness_archetype_ordering`, `test_sample_bilinear_outside_domain_zero`, `test_shading_step_unites_and_hue_step_seals`, `test_shading_trio_audit_criteria`, `test_shadow_achroma_zero_warm_coloured_high`, `test_single_ridge_enclosure_no_clip1_ring_contrast_kept`, `test_slot0_veto_never_emits_verified`, `test_z7e_ttl_decay_guard_untouched`
- `tests/test_z7g_fixes.py`: `test_bilateral9_no_edge_hole_and_seam_recall`, `test_boundary_magnitude_weighted_richness`, `test_cold_reacquisition_filter`, `test_colour_pair_valid_outer_ring`, `test_colour_prototype_and_ungated_streak_reset`, `test_cumulative_chroma_bound_and_mean_neighbour`, `test_neutral_chroma_floor`, `test_runner_corroboration_trim_and_stale_clear`, `test_runner_ungated_frame_resets_freeze_streak`, `test_scale_normalised_probes_2x_and_thin_limb`, `test_screened_poisson_enclosure_no_midline_cliff`, `test_sideways_translation_parallax_observable`
- `tests/test_z8a_phase1.py`: `test_diffuse_enclosure_bounds_empty_and_ringed`, `test_l12_reinit_clears_witnesses`, `test_l12_score_softens_only_verified_object`, `test_l12_verify_caches_visibility_witness_post_twin`, `test_l14_fg_only_looming_not_drowned_by_background`, `test_l14_gate_cap_reads_tminus1_looming`, `test_l14_looming_subtracts_ego_exactly_once`, `test_l1_pan_sweep_observable_rate`, `test_l1_pure_yaw_abstains`, `test_l1_runner_bg_tracks_feed_parallax_static_set_only`, `test_l1_tilted_plane_preserves_planar_fallback`, `test_l1_two_plane_pan_abstains_without_gyro_witness`, `test_l2a_fuse_gain_gate_and_figure_mask_identity`, `test_l2a_resolved_dag_rasterizes_without_parallax`, `test_l3_clipped_white_paw_keeps_luminance_channels`, `test_sp_assemble_dirichlet_single_count`
- `tests/test_z8b_phase2a.py`: `test_l2b_moving_disk_sealed_same_appearance`, `test_l2b_moving_tail_same_fur_not_sliced`, `test_l4_cast_shadow_allowance_crosses_when_lstd_ablated`, `test_l4_neutral_and_material_steps_stay_sealed`, `test_l4_smooth_ramp_walks_with_widened_drift`, `test_l5a_ramp_and_step_own_side_not_vetoed`, `test_l6a_ridge_flag_augments_without_flooding`, `test_l8_stays_unwired_after_flood_measurement`, `test_raw_specialist_maps_unmodified_by_build_figure`
- `tests/test_z95_checkpoint1.py`: `test_f11_abstained_colour_rows_do_not_inflate_richness`, `test_f11_all_abstained_colour_term_zero`, `test_f14_cf_weights_keyed_by_track_id_bounded`, `test_f1_collision_nearest_wins_loser_unassigned`, `test_f1_far_tracks_never_claim_cat_places`, `test_f2_no_live_ids_legacy_update_only`, `test_f2_prune_floored_at_place_min`, `test_f2_replenished_added_dead_pruned`, `test_f4_hold_still_expands`, `test_f4_veto_relax_abstain_never_expand`, `test_f7_2d_only_valid_map_is_liveness`, `test_f7_reinit_clears_session_state`
- `tests/test_z95_checkpoint3.py`: `test_f16_link_radius_threaded_to_seed_filter`, `test_f16_synthetic_smoke_runs`, `test_f20_catchup_mint_when_texture_boundary_skipped`, `test_f21_nonplanar_inversion_not_twin_corrected`, `test_f21_planar_scene_still_verifies`, `test_f22_extra_dict_cache_bounded`, `test_f23_crop_translation_invariance`
- `tests/test_z9_phase3.py`: `test_fg_mask_from_box_clips_and_half_open`, `test_gate_caller_mask_gates_and_arms_seed`, `test_gate_caller_mask_gates_even_without_motion_flag`, `test_gate_no_mask_flag_off_legacy`, `test_prompted_box_converts_at_enrollment`, `test_prompted_mask_gates_build_and_freezes_inside_mask`, `test_unprompted_freeze_waits_for_fg_witness`
