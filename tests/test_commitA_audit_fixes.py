"""[Commit A] audit-flaw pins for Commits 1-3.

* All five step_frame drivers wire bg_tracked_ids (pc_eval_video
  and make_traces_z95 were wired in Commit 2; inspect_channels,
  inspect_memory, make_traces_z8b were missed).
* panel_surface labels SURFACE[26]/[27] by the recorded
  surface_lum_only build mode (lum-only: tensor trace/strength;
  else mean activity/mean coherence) -- never unconditional.
* provisional_seed_points computes the all-rows enclosure
  ranking once and dedupes the minority union.
* Test Gap #14: map_gates on a tracked build with a cropped +
  shifted region reports sane coverage/size/dims.
"""
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _src(p):
    return (ROOT / p).read_text(encoding="utf-8")


def test_all_step_frame_drivers_wire_bg_tracked_ids():
    for rel in ("scripts/pc_eval_video.py", "scripts/make_traces_z95.py",
                "scripts/inspect_channels.py", "scripts/inspect_memory.py",
                "scripts/make_traces_z8b.py"):
        s = _src(rel)
        assert "bg_tracked_ids=" in s and (
            "bg_tracked_ids=list(ids)" in s or "bg_tracked_ids=ids" in s), rel


def test_panel_surface_labels_follow_surface_lum_only_mode():
    s = _src("scripts/inspect_channels.py")
    body = s[s.index("def panel_surface"):]
    body = body[:body.index("\ndef ", 1)] if "\ndef " in body[1:] else body
    assert '"surface_lum_only"' in s           # recorded at build
    # [Commit C/F11] [26] is mean activity on BOTH paths now; only
    # [27] (tensor strength vs mean coherence) is mode-conditional.
    assert "[26] mean activity + [27] tensor strength " in body
    assert "tensor strength [27] (lum-only)" in body
    assert "mean activity [26]" in body
    assert "mean coherence [27]" in body
    # [27] label is conditional on the recorded mode:
    assert '"tensor strength [27] (lum-only)" if _lum else "mean coherence [27]"' in body


def test_provisional_ranking_once_and_union_deduped():
    from attention_memory.provisional_seeds import provisional_seed_points

    s = _src("attention_memory/provisional_seeds.py")
    body = s[s.index("def provisional_seed_points"):]
    # single _enc_ranked_rows call site (shared union + rescue)
    assert body.count("_enc_ranked_rows(") == 1

    W, H = 90, 40
    enc = np.zeros((H, W))
    enc[5:35, 5:30] = 0.9
    enc[5:35, 45:85] = 0.9
    xs = [10, 16, 22] + [46, 52, 58, 64, 70, 76, 82]
    prev = np.array([[float(x), 10.0] for x in xs])
    bgv = np.array([False] * 3 + [True] * 7)
    out = provisional_seed_points((prev, prev.copy(), bgv), enc, W, H)
    assert out is not None and len(out) >= 3
    keys = [tuple(np.round(r, 6)) for r in out]
    assert len(keys) == len(set(keys))          # no duplicate rows
    assert set(int(k[0]) for k in keys) >= {10, 46, 82}


def _fake_view(img, n_anchors=10000):
    import fixed_features.frontend as frontend

    h, w = img.shape[:2]
    anchors, sigs, u = {}, {}, 0
    for y in range(2, h - 1):
        for x in range(2, w - 1):
            if u >= n_anchors:
                break
            anchors[u] = (float(x), float(y))
            cls = "Corner" if (x + y) % 2 == 0 else "Blob"
            sigs[u] = (cls, types.SimpleNamespace(class_=cls.upper()))
            u += 1
    nodes = []
    for y in range(8, h - 4, 10):
        for x in range(8, w - 4, 10):
            nodes.append(types.SimpleNamespace(
                x=float(x), y=float(y), activity=0.5, theta=0.2, coh=0.7,
                scale_index=0, chroma=(0.0, 0.0)))
    field = types.SimpleNamespace(nodes=tuple(nodes), maps={})
    graph = types.SimpleNamespace(
        subgraph=types.SimpleNamespace(anchor_of_node=anchors),
        sigs=sigs, node_positions={})
    return frontend.ViewInput(frontend.ViewFields(img, field), graph)


def test_map_gates_tracked_cropped_shifted_region(monkeypatch):
    """Test Gap #14: coverage/size gates stay sane and honest on a
    tracked build whose region is cropped and whose anchors are
    shifted -- coverage must drop vs the uncropped tracked build
    (places restricted to the disk cannot cover the full frame)."""
    import channels_placemap.placemap as PM
    import orchestrator.runner as R
    from channels_placemap.placemap_frame import COVERAGE_GATE, map_gates
    from channels_placemap.placemap_v2_precompute import PLACE_MAX, PLACE_MIN

    yy, xx = np.mgrid[0:64, 0:64]
    img = np.stack([np.tile(np.linspace(30, 210, 64,
                                         dtype=np.uint8), (64, 1))] * 3,
                   axis=2)
    disk = ((xx - 20) ** 2 + (yy - 20) ** 2) <= 8 ** 2
    img[disk] = (60, 120, 180)
    view = _fake_view(img)
    anch_ids = list(view.graph.subgraph.anchor_of_node)
    positions = {i: (view.graph.subgraph.anchor_of_node[i][0] + 3.0,
                     view.graph.subgraph.anchor_of_node[i][1])
                 for i in anch_ids}
    captured = {}
    orig = R.tracked_view_input

    def spy(*a, **k):
        v = orig(*a, **k)
        captured["anchors"] = np.array(
            list(v.graph.subgraph.anchor_of_node.values()), float)
        return v

    monkeypatch.setattr(R, "tracked_view_input", spy)
    pm_full, _, _ = R.build_tracked_map(
        view.graph, img, positions, view_id="tracked:full",
        object_id="o/1")
    assert pm_full is not None
    gates_full = map_gates(pm_full, captured["anchors"])
    pm_crop, _, _ = R.build_tracked_map(
        view.graph, img, positions, view_id="tracked:crop",
        object_id="o/1", region=(32.0, 32.0, 40.0))
    assert pm_crop is not None
    gates_crop = map_gates(pm_crop, captured["anchors"])
    for g in (gates_full, gates_crop):
        assert g["dims_ok"] is True
        assert g["size_ok"] is True
        assert PLACE_MIN <= g["n_places"] <= PLACE_MAX
        assert 0.0 <= g["coverage"] <= 1.0
        assert g["coverage_ok"] == (g["coverage"] >= COVERAGE_GATE)
        assert g["frame_directed_ok"] is True
    # cropped disk (r=20 around centre): no place far outside it
    pa = np.array([p.anchor for p in pm_crop.places], float)
    d = np.hypot(pa[:, 0] - 32.0, pa[:, 1] - 32.0)
    assert float(d.max()) <= 20.0 + pm_crop.support_radius + 1e-6
    # and coverage honestly drops vs the uncropped tracked build
    assert gates_crop["coverage"] < gates_full["coverage"]
    assert gates_crop["n_places"] <= gates_full["n_places"]
