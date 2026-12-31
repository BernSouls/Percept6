"""[Commit 2] persistent background track identity + LKTracks cap.

Behavioral A/B through the real Stage1Runner: background tracks
drift non-rigidly away from their frozen enrollment anchors.
With per-row ids (bg_tracked_ids) the tracked graph anchors follow
identity exactly; with ids omitted the KD-tree fallback against
the pinned enrollment graph misassigns/drops them once drift
exceeds tolerance.  Plus: LKTracks.seed_from_graph must raise the
replenishment cap to the enrollment size (was fixed 900, starving
a ~3,043-point enrollment), and source contracts for the glue.
"""
import importlib.util
import sys
import types as _types
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter as _gf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import channels_placemap.placemap as PM  # noqa: E402
import similarity_scoring.calibration as CAL  # noqa: E402
from channels_placemap.continuity import build_channel_geometries  # noqa: E402
from similarity_scoring.pipeline import StoredObject  # noqa: E402
from similarity_scoring.recognition import ViewGraph  # noqa: E402
from fixed_features import frontend as FE  # noqa: E402
from orchestrator.runner import Stage1Runner  # noqa: E402


def _textured(h=96, w=96, seed=3):
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 200, (h, w, 3)).astype(np.float64)
    return np.clip(_gf(base, sigma=(1, 1, 0)), 0, 255).astype(np.uint8)


def _fake_view(img, n_anchors=10000):
    h, w = img.shape[:2]
    anchors, sigs, u = {}, {}, 0
    for y in range(2, h - 1):
        for x in range(2, w - 1):
            if u >= n_anchors:
                break
            anchors[u] = (float(x), float(y))
            cls = "Corner" if (x + y) % 2 == 0 else "Blob"
            sigs[u] = (cls, _types.SimpleNamespace(class_=cls.upper()))
            u += 1
        if u >= n_anchors:
            break
    nodes = []
    for y in range(8, h - 4, 10):
        for x in range(8, w - 4, 10):
            nodes.append(_types.SimpleNamespace(
                x=float(x), y=float(y), activity=0.5, theta=0.2, coh=0.7,
                scale_index=0, chroma=(0.0, 0.0)))
    field = _types.SimpleNamespace(nodes=tuple(nodes), maps={})
    graph = _types.SimpleNamespace(
        subgraph=_types.SimpleNamespace(anchor_of_node=anchors),
        sigs=sigs, node_positions=dict(anchors))
    return FE.ViewInput(FE.ViewFields(img, field), graph)


@pytest.fixture(scope="module")
def scene():
    img = _textured()
    fv = _fake_view(img)
    pm_s = PM.build_place_map("unused", view_id="stored:0",
                              object_id="obj1", view_input=fv)
    geoms_s = build_channel_geometries(pm_s, "unused",
                                       view_fields=fv.fields)
    stored = StoredObject(
        "obj1", (ViewGraph(pm_s, geoms_s),),
        channel_weights={"BOUNDARY": 1.5, "COLOUR": 1.0,
                         "SURFACE": 1.0, "STRUCTURE": 1.0})

    def curve(ch):
        return CAL.LLRCurve(channel=ch, relation="agreement",
                            edges=(0.0, 0.5, 1.0), llr=(-0.5, 1.5),
                            support=(10, 10), chance=0.0)
    prof = CAL.CalibratedLLRProfile(
        coverage=CAL.LLRCurve.neutral(CAL.COVERAGE_CHANNEL,
                                      CAL.COVERAGE_RELATION),
        dustbin=CAL.LLRCurve.neutral(CAL.DUSTBIN_CHANNEL,
                                     CAL.DUSTBIN_RELATION),
        channels={ch: curve(ch) for ch in
                  ("BOUNDARY", "COLOUR", "SURFACE", "STRUCTURE")},
        combo_weights={"BOUNDARY": 1.0, "COLOUR": 1.0,
                       "SURFACE": 1.0, "STRUCTURE": 1.0})
    anch = fv.graph.subgraph.anchor_of_node

    def nid_at(x, y):
        return min(anch, key=lambda k: (anch[k][0] - x) ** 2
                   + (anch[k][1] - y) ** 2)

    bg_ids = [nid_at(x, y) for x in (14, 34, 54, 74)
              for y in (14, 34, 54)]
    fg_ids = [nid_at(x, y) for x in (16, 36, 56, 72)
              for y in (20, 44, 68, 84)]
    return dict(img=img, fv=fv, stored=stored, prof=prof,
                bg_ids=bg_ids, fg_ids=fg_ids,
                support=float(pm_s.support_radius))


def _run_drift(scene, use_ids):
    """6 frames: fg rigid (+3,+1)/frame (ego observable); bg drifts
    non-rigidly per-point (~3-4px/frame, cumulative >> KD tolerance
    vs the pinned enrollment graph).  Observes the tracked graph
    step_frame actually builds via a spy on tracked_view_input."""
    import orchestrator.runner as _R
    captured = []
    orig = _R.tracked_view_input

    def _spy(prev_graph, image, positions, **kw):
        view = orig(prev_graph, image, positions, **kw)
        captured.append((dict(positions), view.graph, dict(kw)))
        return view

    runner = Stage1Runner([scene["stored"]],
                          llr_profile=scene["prof"])
    anch = scene["fv"].graph.subgraph.anchor_of_node
    bg0 = np.array([anch[i] for i in scene["bg_ids"]], float)
    fg0 = np.array([anch[i] for i in scene["fg_ids"]], float)
    # common rigid camera pan (ego-observable) + fg object motion +
    # bg non-rigid excess the ego fit cannot explain away
    drift = np.array([[3.0 + 0.25 * (i % 3), 1.0 - 0.4 * (i % 4)]
                      for i in range(len(bg0))])
    prev_xy = np.vstack([bg0, fg0])
    bg_mask = np.array([True] * len(bg0) + [False] * len(fg0))
    all_ids = list(scene["bg_ids"]) + list(scene["fg_ids"])
    cur = prev_xy.copy()
    _R.tracked_view_input = _spy
    try:
        for _t in range(5):
            nxt = cur.copy()
            nxt[:len(bg0)] += drift
            nxt[len(bg0):] += [4.5, 1.5]
            kw = {}
            if use_ids:
                kw["bg_tracked_ids"] = all_ids
            runner.step_frame(
                image=scene["img"], prev_xy=cur, cur_xy=nxt, bg_mask=bg_mask,
                tracked_ids=list(scene["fg_ids"]),
                view_id="tracked", object_id="obj1",
                prev_graph=scene["fv"].graph, **kw)
            cur = nxt
    finally:
        _R.tracked_view_input = orig
    anch_out = {}
    if captured:
        anch_out = captured[-1][1].subgraph.anchor_of_node
    return anch_out, cur[:len(bg0)], scene


def test_bg_identity_persistent_ids_exact(scene):
    anch_out, bg_true, _sc = _run_drift(scene, use_ids=True)
    assert anch_out, "tracked map must build (ego observable)"
    for nid, xy in zip(scene["bg_ids"], bg_true):
        assert nid in anch_out, nid
        assert np.allclose(anch_out[nid], xy, atol=1e-6), (nid, anch_out[nid], xy)


def test_bg_identity_kd_fallback_degrades_with_drift(scene):
    anch_out, bg_true, sc = _run_drift(scene, use_ids=False)
    assert anch_out, "tracked map must build (ego observable) here too"
    tol = max(2.0, 0.25 * sc["support"])
    bad = 0
    for nid, xy in zip(sc["bg_ids"], bg_true):
        if nid not in anch_out:
            bad += 1
        elif np.hypot(*(np.asarray(anch_out[nid]) - xy)) > tol:
            bad += 1
    assert bad >= len(sc["bg_ids"]) // 2, (
        f"KD fallback should misassign/drop most drifted bg ids, "
        f"only {bad}/{len(sc['bg_ids'])} bad")


def test_runner_bg_ids_contract_and_glue():
    runner_src = (ROOT / "orchestrator" / "runner.py").read_text(
        encoding="utf-8")
    assert "bg_tracked_ids: Optional[Sequence[Any]] = None" in runner_src
    assert "not _bg_ids_given" in runner_src          # KD demoted to fallback
    assert "positions[_tid] = tuple(map(float, cur_xy[_gi]))" in runner_src
    for drv in ("scripts/pc_eval_video.py", "scripts/make_traces_z95.py"):
        assert "bg_tracked_ids=ids" in (ROOT / drv).read_text(
            encoding="utf-8"), drv


def _load_lktracks():
    spec = importlib.util.spec_from_file_location(
        "pc_eval_video_under_test", ROOT / "scripts" / "pc_eval_video.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.LKTracks


def test_lktracks_cap_raised_to_enrollment():
    LKTracks = _load_lktracks()
    tr = LKTracks()
    assert tr.cap == 900
    anchors = {i: (float(i % 100), float(i // 100)) for i in range(3043)}
    tr.seed_from_graph(anchors)
    assert len(tr.pos) == 3043
    assert tr.cap >= 3043
