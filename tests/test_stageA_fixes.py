"""Stage A (M1/M2/M3/M6 + stats metadata) targeted tests.

M1: _local_floor_map corner block recomputed valid-only when
    bh*block == h and bw*block > w (128x130 fixture).
M2 (REVERTED by Stage-1 bisect): strong_typed_wall's shadow<0.5
    term removed -- stamp clipping is not the in-loop growth
    gate; shadow edges still clip stamps (cat5 ablation proof
    in docs/verification/stage1_bisect.md).
M3: _stamp_wall_union = parallax-hard UNION strong typed wall
    (was mutually exclusive if/elif in the runner).
M6: resolve_store_mask contract (non-empty trim returned as-is)
    -- the runner's redundant re-assignment was removed.
Metadata: scoreboard assembler stats derive prompted /
    border_witness / l10_enabled honestly for traces without
    the keys (pre-Stage-A pkls), and honour recorded keys.
"""
import json
import pickle
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, "scripts")

from enclosure.interior_field import _local_floor_map
from figure.figure import clip_seed_stamp, resolve_store_mask, \
    strong_typed_wall


# ------------------------------------------------------------------- M1
def test_m1_corner_block_valid_only_when_rows_exact():
    # h=128 (bh*32 == h exactly), w=130 (bw*32 > w): corner block
    # (3, 4) is column-partial.  Valid slice rows96-127 x cols128-129
    # is half 100 (col128) / half 0 (col129) -> median 50.
    # Edge-replicated padding (30 extra copies of col129=0) would
    # give median 0.  Pre-fix the corner was skipped (range(bh-1)).
    mag = np.zeros((128, 130))
    mag[96:128, 128] = 100.0
    out = _local_floor_map(mag, k=0.0, abs_min=0.0, block=32)
    assert out[111, 129] > 15.0   # valid-only (~50 pre-smooth), not ~0
    assert out[127, 129] > 15.0


def test_m1_quiet_frame_floor_parity():
    q = _local_floor_map(np.zeros((128, 130)), k=2.0, abs_min=0.5,
                         block=32)
    assert q.max() <= 0.5 + 1e-9


# ------------------------------------------------------------------- M2
def _layers(cause, strength, shadow):
    return SimpleNamespace(
        cause=np.asarray(cause), strength=np.asarray(strength, float),
        cause_raw=None, strength_raw=None,
        shadow=None if shadow is None else np.asarray(shadow, float))


def test_m2res_shadow_edge_is_typed_wall_for_stamp_clip():
    # cause MULTI=5 (figure.CAUSE_MULTI), strength 5 >= 2.0.
    # Stamp-clip contract post-revert: shadow-consistent edges
    # ARE walls here (unlike the in-loop growth gate).
    lay = _layers([[5]], [[5.0]], [[0.9]])
    assert bool(strong_typed_wall(lay)[0, 0])     # cast shadow: wall
    lay2 = _layers([[5]], [[5.0]], [[0.1]])
    assert bool(strong_typed_wall(lay2)[0, 0])    # unshadowed: wall
    lay3 = _layers([[5]], [[5.0]], None)
    assert bool(strong_typed_wall(lay3)[0, 0])    # no shadow map: wall
    # shadow value must not change the helper output at all
    assert np.array_equal(strong_typed_wall(lay),
                          strong_typed_wall(lay2))


def test_m2res_cast_shadow_stamp_clipped():
    lay = _layers([[0, 5, 0]], [[0.0, 5.0, 0.0]], [[0.0, 0.9, 0.0]])
    wall = strong_typed_wall(lay)
    seeds = np.ones((1, 3), bool)
    out = clip_seed_stamp(seeds, [(0.0, 0.0)], wall)
    assert not out[0, 1]      # shadow-edge stamp pixel IS clipped
    lay2 = _layers([[0, 5, 0]], [[0.0, 5.0, 0.0]], [[0.0, 0.1, 0.0]])
    wall2 = strong_typed_wall(lay2)
    out2 = clip_seed_stamp(seeds, [(0.0, 0.0)], wall2)
    assert not out2[0, 1]     # unshadowed strong wall DOES clip


# ------------------------------------------------------------------- M3
def test_m3_stamp_wall_union_parallax_and_typed():
    import orchestrator.runner as R
    from figure.figure import FigureConfig
    cfg = FigureConfig()
    par = np.zeros((3, 5)); par[1, 1] = 1.0        # parallax-hard px
    lay = _layers([[0, 0, 0, 5, 0]] * 3,
                  [[0, 0, 0, 5.0, 0]] * 3,
                  [[0.0] * 5] * 3)
    wall = R._stamp_wall_union(par, lay, cfg)
    assert bool(wall[1, 1])     # parallax wall present
    assert bool(wall[0, 3])     # typed wall present TOO (union, was elif)
    # clipping with the union removes both non-centre pixels
    seeds = np.ones((3, 5), bool)
    out = clip_seed_stamp(seeds, [(0.0, 0.0)], wall)
    assert not out[1, 1] and not out[0, 3] and out[0, 0]
    # single-evidence fallbacks unchanged
    only_par = R._stamp_wall_union(par, None, cfg)
    assert bool(only_par[1, 1]) and not only_par[0, 3]
    only_typed = R._stamp_wall_union(None, lay, cfg)
    assert not only_typed[1, 1] and bool(only_typed[0, 3])
    assert R._stamp_wall_union(None, None, cfg) is None


# ------------------------------------------------------------------- M6
def test_m6_resolve_store_mask_returns_trim_itself():
    mask = np.ones((2, 2), bool)
    trim = np.array([[True, False], [False, False]])
    assert resolve_store_mask(mask, trim) is trim or \
        (resolve_store_mask(mask, trim) == trim).all()
    assert resolve_store_mask(mask, None).all()
    assert resolve_store_mask(
        mask, np.zeros((2, 2), bool)) is None


# ------------------------------------------------------------- metadata
def test_stats_metadata_fallback_and_recorded_keys(tmp_path):
    import make_z95_scoreboard as MS
    traces = tmp_path / "traces"
    traces.mkdir()
    # fake IoU json + plain-dict pkl WITHOUT metadata keys
    (traces / "iou_unp_cat1.json").write_text(json.dumps(
        {"rows": [{"t": 26, "iou": 0.5, "status": "popped",
                   "gt_frac": 0.3}]}))
    with open(traces / "unp_cat1.pkl", "wb") as f:
        pickle.dump({"freeze_frame": 3, "crashes": 0,
                     "frames_run": 59, "figures": {},
                     "bank": [1, 2]}, f)
    orig = MS.STAGES
    try:
        MS.STAGES = [("Z9.5_unprompted",
                      str(traces / "iou_unp_{tag}.json"),
                      str(traces / "unp_{tag}.pkl"))]
        MS.TAGS = ["cat1"]
        out = tmp_path / "scoreboard.json"
        MS.main(str(out))
        stats = json.loads((tmp_path / "stats.json").read_text())
    finally:
        MS.STAGES = orig
    row = stats["cat1"]["Z9.5_unprompted"]
    assert row["prompted"] is False
    assert row["border_witness"] is True
    assert row["l10_enabled"] is True
    assert row["freeze_frame"] == 3 and row["bank_size"] == 2
