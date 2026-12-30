from mechanisms.channels_placemap.placemap_frame import active_anchors
"""[Phase B / Addendum-1] tracked_view_input position validity.

- Measured updates landing out of frame are marked stale and
  removed (never clipped): no places at x<0.
- Sidecar displacement borrowing capped at 1 support radius;
  farther points follow ego only; ego abstain -> stale.
- Untracked anchored nodes ego-transform or go stale (never
  frozen at enrollment coords, never dragged).
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mechanisms.motion_ego_rigidity.tracking_view import tracked_view_input

IMG = np.zeros((128, 128, 3), np.uint8)
EGO_X5 = (1.0, np.eye(2), np.array([5.0, 0.0]))


def _graph():
    anch = {0: (10.0, 10.0), 1: (20.0, 10.0), 2: (60.0, 60.0)}
    npos = dict(anch)
    npos[8] = (13.0, 12.0)      # sidecar within cap of anchor 0
    npos[9] = (110.0, 10.0)     # sidecar 90px from nearest anchor
    return NS(subgraph=NS(nodes=frozenset({0, 1, 2}),
                          anchor_of_node=dict(anch)),
              node_positions=dict(npos),
              t_junction_positions=[(110.0, 10.0)],
              vertex_junction_positions=[])


def test_distant_sidecar_follows_ego_not_neighbour_drag():
    view = tracked_view_input(_graph(), IMG, {0: (12.0, 11.0),
                                              1: (22.0, 11.0)},
                              support_radius=16.0, ego_sim=EGO_X5)
    npos = view.graph.node_positions
    # within cap (dist ~4.2 <= 16): borrows anchor-0 displacement
    assert npos[8] == (15.0, 13.0)
    # beyond cap: ego only (+5, 0), NOT dragged (+2, +1)
    assert npos[9] == (115.0, 10.0)
    assert view.graph.t_junction_positions == [(115.0, 10.0)]
    # untracked anchor 2: ego-transformed, not frozen
    assert view.graph.subgraph.anchor_of_node[2] == (65.0, 60.0)


def test_distant_sidecar_stale_when_ego_abstains():
    view = tracked_view_input(_graph(), IMG, {0: (12.0, 11.0),
                                              1: (22.0, 11.0)},
                              support_radius=16.0, ego_sim=None)
    npos = view.graph.node_positions
    assert 9 not in npos                       # distant: stale
    assert view.graph.t_junction_positions == []
    # untracked anchor 2: ego abstains -> legacy keep (F2 contract)
    assert view.graph.subgraph.anchor_of_node[2] == (60.0, 60.0)
    assert npos[8] == (15.0, 13.0)             # within cap: borrows


def test_out_of_frame_measured_anchor_dropped_not_clipped():
    view = tracked_view_input(_graph(), IMG, {0: (-3.0, 10.0),
                                              1: (22.0, 11.0)},
                              support_radius=16.0, ego_sim=EGO_X5)
    anch = view.graph.subgraph.anchor_of_node
    assert 0 not in anch
    assert 0 not in view.graph.node_positions
    assert all(0.0 <= x < 128 and 0.0 <= y < 128
               for x, y in anch.values())
    assert 1 in anch


# ----------------------------------------------------------- Addendum-2

def _b2_graph():
    anch = {}
    for i in range(110):                    # live white-region grid
        anch[i] = (8.0 + (i % 13) * 4.0, 8.0 + (i // 13) * 12.0)
    anch[200] = (60.0, 10.0)                # dead, white, near live
    anch[201] = (70.0, 60.0)                # dead, black, near live
    anch[202] = (16.0, 124.0)               # dead, white, far (>cap)
    img = np.zeros((128, 128, 3), np.uint8)
    img[:, :64] = 240                       # BGR white; right black
    return NS(subgraph=NS(nodes=frozenset(anch), anchor_of_node=dict(anch)),
              node_positions=dict(anch),
              t_junction_positions=[], vertex_junction_positions=[]), img


_IDENT = (1.0, np.eye(2), np.zeros(2))


def test_still_part_proposed_by_colour_continuity():
    g, img = _b2_graph()
    live = {i: g.subgraph.anchor_of_node[i] for i in range(110)}
    view = tracked_view_input(g, img, live, live_ids=set(live),
                              support_radius=16.0, ego_sim=_IDENT)
    anch = view.graph.subgraph.anchor_of_node
    assert 200 in anch                      # still part kept
    assert view.graph.b2_proposers[200] == "colour_surface"
    assert 201 not in anch                  # colour disagrees: prune
    assert 202 not in anch                  # disconnected (>1 radius)
    assert 200 in view.graph.node_positions


def test_no_proposal_when_ego_abstains():
    g, img = _b2_graph()
    live = {i: g.subgraph.anchor_of_node[i] for i in range(110)}
    view = tracked_view_input(g, img, live, live_ids=set(live),
                              support_radius=16.0, ego_sim=None)
    anch = view.graph.subgraph.anchor_of_node
    assert 200 not in anch                  # abstain -> legacy prune


# ----------------------------------------------------------- Addendum-3

def test_provisional_motion_seeds_pre_bank():
    """[Phase B/Addendum-3] pre-bank (no frozen anchor) the figure
    cold-start abstains insufficient_seeds; motion-proposed
    provisional seeds (fg tracks with displacement residual vs the
    frame median) must pop a labelled provisional figure WITHOUT
    writing persist memory or its colour prototype."""
    from mechanisms.orchestrator.runner import Stage1Runner
    img, gt = _disk_scene()
    rnr = Stage1Runner([])
    rnr._z7e_prev_image = img.copy()
    # synthetic tracks: static bg grid + disk tracks displaced +4px
    gy, gx = np.mgrid[4:96:8, 4:128:8]
    base = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(float)
    on_disk = gt[np.clip(base[:, 1].astype(int), 0, 95),
                 np.clip(base[:, 0].astype(int), 0, 127)]
    disp = np.where(on_disk[:, None], [4.0, 0.0], [0.0, 0.0])
    cur = base + disp
    rnr._last_bg_tracks = (base.copy(), cur.copy(),
                           ~on_disk.copy())
    region = rnr._update_figure_gain(img)
    assert region is not None
    assert region.abstain_reason is None, region.abstain_reason
    assert region.mask.any()
    assert region.seed_source == "provisional"
    assert region.seed_info.get("provisional_no_store") is True
    # memory untouched: persist never stored, no prototype
    pers = rnr._fig_persist
    assert pers is not None
    assert not pers.active or getattr(pers, "mask", None) is None
    assert getattr(pers, "lab", None) is None
    # mask actually covers much of the disk
    inter = (region.mask & gt).sum()
    assert inter >= 0.4 * gt.sum()


def _disk_scene(seed=3, shape=(96, 128)):
    rng = np.random.default_rng(seed)
    h, w = shape
    from scipy.ndimage import uniform_filter as uf
    bg = (150 + 22 * rng.standard_normal((h, w, 3)))
    for c in range(3):
        bg[:, :, c] = uf(bg[:, :, c], size=3, mode="reflect")
    yy, xx = np.mgrid[0:h, 0:w]
    m = (xx - 64) ** 2 + (yy - 48) ** 2 <= 18 ** 2
    img = bg.copy()
    tex = 45 * rng.standard_normal((h, w))
    obj = np.stack([165.0 + tex, 65.0 + 0.7 * tex,
                    45.0 + 0.5 * tex], axis=-1)
    img[m] = obj[m]
    return img.clip(0, 255).astype(np.uint8), m


def test_active_anchors_region_only_proposers_guarded():
    """[Cleanup-3] active_anchors with a region containing ONLY
    b2_proposers: frame subset empties after _in_region ->
    fallback to graph_pts instead of object_frame(ValueError)."""
    import types
    import numpy as np
    import mechanisms.fixed_features.frontend as fe
    import mechanisms.channels_placemap.placemap as pm

    def _fake_load_view(path):
        g = types.SimpleNamespace(
            subgraph=types.SimpleNamespace(anchor_of_node={
                "live1": (10.0, 10.0), "prop1": (50.0, 50.0)}),
            b2_proposers={"prop1": "colour_surface"})
        fields = types.SimpleNamespace(
            dense=types.SimpleNamespace(nodes=()),
            image=np.full((64, 64, 3), 128, np.uint8))
        return types.SimpleNamespace(graph=g, fields=fields)

    orig = fe.load_view
    fe.load_view = _fake_load_view
    try:
        out = active_anchors("unused", region=(50.0, 50.0, 20.0))
    finally:
        fe.load_view = orig
    assert len(out) >= 1  # no ValueError; proposer-only region survives


def test_b2_proposal_cap_never_exceeds_live():
    """[Cleanup-3] max(8, live//5) floored proposal cap is bounded
    by the live count (tiny-live frames cannot propose >100%)."""
    import inspect
    import mechanisms.motion_ego_rigidity.tracking_view as _TV
    src = inspect.getsource(_TV)
    assert "min(len(_src_ids)" in src


def test_freeze_enc_contrast_excludes_border_abstain():
    """[Cleanup-5] _freeze_enc_contrast excludes B5 exact-0.5
    abstains from both medians.  Border sample (2px frame edge)
    abstain-dominated -> measured-only contrast; all-abstain
    border -> None (witness absent, never defer)."""
    import types
    import numpy as np
    import mechanisms.orchestrator.runner as R
    r = R.Stage1Runner.__new__(R.Stage1Runner)
    r._image = np.zeros((40, 40, 3), np.uint8)
    snap = types.SimpleNamespace(anchors=np.array([[20.0, 20.0],
                                                    [10.0, 30.0]]))
    # interior 0.9; 2px border 75% abstain 0.5 / 25% measured 0.1
    enc = np.full((40, 40), 0.9, np.float32)
    bmask = np.zeros((40, 40), bool)
    bmask[:2] = bmask[-2:] = True
    bmask[:, :2] = bmask[:, -2:] = True
    enc[bmask] = 0.5
    idx = np.argwhere(bmask)
    enc[tuple(idx[::4].T)] = 0.1          # 25% measured-open border
    r._frame_enc_map = lambda arr: enc
    c = r._freeze_enc_contrast(snap)
    assert c is not None and abs(c - 0.8) < 1e-6   # 0.9 - 0.1
    # all-abstain border -> witness absent (pre-fix returned 0.0,
    # which deferred the freeze forever: pro cat1 bank never formed)
    r._frame_enc_map = lambda arr: np.full((40, 40), 0.5, np.float32)
    assert r._freeze_enc_contrast(snap) is None
