"""M64 / STAGE 3 -- the segregated-channel graph layer, pinned.

Fast, data-free checks over tiny synthetic graphs (the real signature kernel on identical
contexts), plus provenance pins on the stored channel-null profile when it is present.
"""
from __future__ import annotations

import math
import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

from core.graph_types import Subgraph                                              # noqa: E402
from core.schema import EdgeParams                                                # noqa: E402
from core.types import EdgeType, TypedSignature                                   # noqa: E402
from matching import channel_graphs as CG                                         # noqa: E402
import parameters as P                                                            # noqa: E402


def _sig(cls: str, rel: str = "CONTEXT", q: tuple = (0.0, 0.5), theta: float = 0.25):
    return TypedSignature(kind="CANONICAL", class_=cls, relation=rel, quantized=tuple(q),
                          population=((theta, 1.0 - theta),))


def _pair_sig(cls: str, rel: str = "CONTEXT", q: tuple = (0.0, 0.5), theta: float = 0.25):
    return (cls, _sig(cls, rel, q, theta))


def _sub(nodes, anchors=None, edges=(), params=None, classes=None):
    """A tiny Subgraph with optional anchors and signature classes."""
    nodes = frozenset(int(n) for n in nodes)
    s = Subgraph(nodes=nodes, edges=frozenset(edges), edge_params=dict(params or {}))
    if anchors:
        object.__setattr__(s, "anchor_of_node",
                           {int(k): tuple(v) for k, v in anchors.items()})
    if classes:
        object.__setattr__(s, "sigs",
                           {int(k): _pair_sig(c) for k, c in classes.items()})
    return s


# ---------------------------------------------------------------------------------------------
# the partition
# ---------------------------------------------------------------------------------------------
def test_partition_is_disjoint_and_covers_the_declared_classes():
    CG.assert_partition()
    seen = {}
    for ch, classes in CG.CHANNEL_CLASSES.items():
        assert ch in CG.CHANNELS
        for c in classes:
            assert c not in seen, "class %s in two channels" % c
            seen[c] = ch
    assert set(seen) == {c for cs in CG.CHANNEL_CLASSES.values() for c in cs}
    # the four declared-but-unpartitioned classes map to no channel
    for c in CG.UNPARTITIONED_CLASSES:
        assert CG.channel_of(c) is None
        assert c not in seen
    # every partitioned class maps to exactly its channel
    for c, ch in seen.items():
        assert CG.channel_of(c) == ch
    assert CG.channel_of("not-a-class") is None
    assert CG.channel_of(None) is None


def test_surface_ablations_are_views_of_surface_not_channels():
    assert set(CG.SURFACE_CORE) == set(CG.CHANNEL_CLASSES["SURFACE"]) - set(CG.SURFACE_ABLATED)
    assert "DENSE_FIELD" not in CG.SURFACE_NO_DENSE
    assert "TextureBoundary" not in CG.SURFACE_NO_TB
    assert "DENSE_FIELD" in CG.SURFACE_NO_TB
    for name in ("SURFACE_NO_DENSE", "SURFACE_NO_TB", "SURFACE_CORE"):
        assert name not in CG.CHANNEL_CLASSES


def test_partition_digest_is_stable_and_names_everything():
    d = CG.partition_digest()
    assert d["channels"] == list(CG.CHANNELS)
    for ch in CG.CHANNELS:
        assert d["channel_classes"][ch] == list(CG.CHANNEL_CLASSES[ch])
    assert d["unpartitioned"] == list(CG.UNPARTITIONED_CLASSES)
    assert d["binding_kinds"] == list(CG.BINDING_KINDS)
    assert set(d["surface_ablations"]) == {"SURFACE_NO_DENSE", "SURFACE_NO_TB", "SURFACE_CORE"}
    assert CG.partition_digest() == d


# ---------------------------------------------------------------------------------------------
# channel subgraphs: slicing, A3, native edges
# ---------------------------------------------------------------------------------------------
def test_channel_subgraphs_partition_nodes_and_keep_only_intra_channel_edges():
    # BOUNDARY nodes 1,2 (Boundary), SURFACE node 3 (Surface), COLOUR node 4 (Color),
    # STRUCTURE node 5 (Blob); one unpartitioned node 6.
    classes = {1: "Boundary", 2: "Contour", 3: "Surface", 4: "Color", 5: "Blob",
               6: "EffectPresent"}
    sigs = {n: _pair_sig(c) for n, c in classes.items()}
    e_in = (1, 2, EdgeType.CONTOUR_CONTINUITY)
    e_cross = (2, 3, EdgeType.BORDER_OWNERSHIP_EDGE)
    params = {e_in: EdgeParams(class_="CONTOUR_CONTINUITY", quantized=(0.0,)),
              e_cross: EdgeParams(class_="BORDER_OWNERSHIP_EDGE", quantized=(0.0,))}
    anchors = {n: (10.0 * n, 5.0 * n) for n in classes}
    sub = _sub(classes, anchors=anchors, edges=(e_in, e_cross), params=params,
               classes=classes)
    subs = CG.channel_subgraphs(sub, sigs, knn=False)
    assert set(subs) == set(CG.CHANNELS)
    assert subs["BOUNDARY"].nodes == frozenset({1, 2})
    assert subs["SURFACE"].nodes == frozenset({3})
    assert subs["COLOUR"].nodes == frozenset({4})
    assert subs["STRUCTURE"].nodes == frozenset({5})
    # the intra-channel edge is kept WITH its params; the cross-channel edge is in NO channel
    assert subs["BOUNDARY"].edges == frozenset({e_in})
    assert subs["BOUNDARY"].edge_params == {e_in: params[e_in]}
    for ch in CG.CHANNELS:
        for x, y, et in subs[ch].edges:
            assert (x, y) != (2, 3) and (x, y) != (3, 2)
    # node 6 (unpartitioned) is in no channel subgraph
    for ch in CG.CHANNELS:
        assert 6 not in subs[ch].nodes
    # anchors are filtered to the channel's own nodes
    assert set(subs["BOUNDARY"].anchor_of_node) == {1, 2}
    assert set(subs["SURFACE"].anchor_of_node) == {3}


def test_channel_subgraphs_never_invent_anchors_or_nodes():
    classes = {1: "Blob", 2: "Blob"}
    sigs = {n: _pair_sig("Blob") for n in classes}
    sub = _sub(classes, anchors={1: (0.0, 0.0)}, classes=classes)
    subs = CG.channel_subgraphs(sub, sigs, knn=False)
    st = subs["STRUCTURE"]
    assert st.nodes == frozenset({1, 2})
    # only the node the parent genuinely anchors keeps an anchor
    assert st.anchor_of_node == {1: (0.0, 0.0)}
    assert 2 not in st.anchor_of_node


def test_channel_subgraph_parent_graph_is_never_mutated():
    classes = {1: "Boundary", 2: "Boundary"}
    sigs = {n: _pair_sig("Boundary") for n in classes}
    anchors = {1: (0.0, 0.0), 2: (3.0, 4.0)}
    sub = _sub(classes, anchors=anchors, classes=classes)
    before = (frozenset(sub.nodes), frozenset(sub.edges), dict(sub.anchor_of_node),
              dict(getattr(sub, "sigs", {})), dict(sub.edge_params))
    CG.channel_subgraphs(sub, sigs, knn=True)
    after = (frozenset(sub.nodes), frozenset(sub.edges), dict(sub.anchor_of_node),
             dict(getattr(sub, "sigs", {})), dict(sub.edge_params))
    assert before == after


def test_dense_field_ablation_removes_dense_nodes_from_surface():
    classes = {1: "Surface", 2: "DENSE_FIELD"}
    sigs = {n: _pair_sig(c) for n, c in classes.items()}
    sub = _sub(classes, classes=classes)
    subs = CG.channel_subgraphs(sub, sigs, knn=False, dense_field=True)
    assert subs["SURFACE"].nodes == frozenset({1, 2})
    subs2 = CG.channel_subgraphs(sub, sigs, knn=False, dense_field=False)
    assert subs2["SURFACE"].nodes == frozenset({1})


# ---------------------------------------------------------------------------------------------
# channel-local k-NN: anchored only, native pairs win, source-frame vectors
# ---------------------------------------------------------------------------------------------
def test_channel_knn_edges_are_directed_from_anchored_sources_and_skip_native_pairs():
    # 4 Blob nodes on a line, all anchored; frames come from the join's own dense frames.
    classes = {1: "Blob", 2: "Blob", 3: "Blob", 4: "Blob"}
    sigs = {n: _pair_sig("Blob", rel="CONTEXT") for n in classes}
    anchors = {1: (0.0, 0.0), 2: (2.0, 0.0), 3: (4.0, 0.0), 4: (6.0, 0.0)}
    sub = _sub(classes, anchors=anchors, classes=classes)
    # the join's dense frames for all four nodes (theta, support_px)
    object.__setattr__(sub, "dense_own_frames",
                       {n: (0.0, 2.0) for n in classes})
    e_native = (1, 2, EdgeType.SOURCE_FRAME_PLACEMENT)
    sub.edges = frozenset({e_native})
    sub.edge_params = {e_native: EdgeParams(class_="EDGE_DENSE_PLACEMENT",
                                            quantized=(0.0, 0.0, 0.0))}
    sub.anchor_of_node = anchors
    knn = CG.channel_knn_edges(sub, sigs, sorted(classes), k=2, radius_scales=4.0)
    keys = set(knn)
    assert all(k[2] == EdgeType.SOURCE_FRAME_PLACEMENT for k in keys)
    # the native pair (1,2) in either orientation is never duplicated
    assert (1, 2, EdgeType.SOURCE_FRAME_PLACEMENT) not in keys
    assert (2, 1, EdgeType.SOURCE_FRAME_PLACEMENT) not in keys
    # a source with sources selected has the nearest neighbour first
    assert (1, 3, EdgeType.SOURCE_FRAME_PLACEMENT) in keys
    # every emitted vector is a PlacementVector in the SOURCE node's frame
    for key, (vec, ep) in knn.items():
        assert vec is not None and ep is not None
        assert getattr(ep, "class_", "") == "EDGE_DENSE_PLACEMENT"
    # an unanchored node cannot source any edge
    anchors2 = {1: (0.0, 0.0), 2: (2.0, 0.0)}
    sub2 = _sub(classes, anchors=anchors2, classes=classes)
    object.__setattr__(sub2, "dense_own_frames", {1: (0.0, 2.0), 2: (0.0, 2.0)})
    sub2.anchor_of_node = anchors2
    knn2 = CG.channel_knn_edges(sub2, sigs, sorted(classes), k=2, radius_scales=4.0)
    for key in knn2:
        assert key[0] in (1, 2)


def test_channel_knn_edges_need_a_measured_frame():
    # anchored positions, but no frame from any provider -> no node may source.
    # (Texture's signature carries no measured orientation; the keypoint classes DO -- slot 0
    # is their floored theta bin -- so this uses a non-keypoint class for the "no frame" case.)
    classes = {1: "Texture", 2: "Texture"}
    sigs = {n: _pair_sig("Texture") for n in classes}
    anchors = {1: (0.0, 0.0), 2: (2.0, 0.0)}
    sub = _sub(classes, anchors=anchors, classes=classes)
    sub.anchor_of_node = anchors
    # no dense_own_frames, no image, signature is the CONTEXT Blob (no measured theta slot)
    knn = CG.channel_knn_edges(sub, sigs, sorted(classes), k=2, radius_scales=4.0)
    assert knn == {}


def test_channel_frames_read_the_signature_orientation_when_no_pixels_or_dense_frames():
    # a keypoint-like signature: class CornerPoint, slot 0 = floored theta bin (12 bins)
    sig = TypedSignature(kind="CANONICAL", class_="CornerPoint", relation="KEYPOINT",
                         quantized=(3.0, 0.0, 2.0))
    sub = _sub({7: "Corner"}, anchors={7: (1.0, 1.0)})
    object.__setattr__(sub, "sigs", {7: ("Corner", sig)})
    sub.anchor_of_node = {7: (1.0, 1.0)}
    fr = CG.channel_frames(sub, image=None)
    assert 7 in fr
    assert math.isclose(fr[7], (3.0 + 0.5) * math.pi / 12.0, rel_tol=0, abs_tol=1e-12)
    # a GABOR_RESPONSE signature carries the bank index with step pi/12
    gs = TypedSignature(kind="CANONICAL", class_="Orientation", relation="GABOR_RESPONSE",
                        quantized=(4.0, 0.0))
    sub2 = _sub({8: "Orientation"}, anchors={8: (2.0, 2.0)})
    object.__setattr__(sub2, "sigs", {8: ("Orientation", gs)})
    sub2.anchor_of_node = {8: (2.0, 2.0)}
    fr2 = CG.channel_frames(sub2, image=None)
    assert math.isclose(fr2[8], 4.0 * math.pi / 12.0, rel_tol=0, abs_tol=1e-12)


def test_channel_subgraphs_knn_flag_controls_knn_edges():
    classes = {1: "Blob", 2: "Blob"}
    sigs = {n: _pair_sig("Blob") for n in classes}
    anchors = {1: (0.0, 0.0), 2: (2.0, 0.0)}
    sub = _sub(classes, anchors=anchors, classes=classes)
    object.__setattr__(sub, "dense_own_frames", {1: (0.0, 2.0), 2: (0.0, 2.0)})
    with_k = CG.channel_subgraphs(sub, sigs, knn=True)
    no_k = CG.channel_subgraphs(sub, sigs, knn=False)
    assert getattr(with_k["STRUCTURE"], "channel_knn_edges", 0) > 0
    assert getattr(no_k["STRUCTURE"], "channel_knn_edges", 0) == 0
    assert no_k["STRUCTURE"].edges == frozenset()


# ---------------------------------------------------------------------------------------------
# the cross-channel bridge
# ---------------------------------------------------------------------------------------------
def test_bridge_records_cross_channel_edges_only_for_binding_kinds():
    classes = {1: "Boundary", 3: "Surface", 2: "Boundary"}
    sigs = {n: _pair_sig(c) for n, c in classes.items()}
    e_bind = (1, 3, EdgeType.BORDER_OWNERSHIP_EDGE)
    e_other = (2, 3, EdgeType.CURVE_CONTAINMENT)       # in BINDING_KINDS
    e_ignore = (1, 3, EdgeType.CONTOUR_CONTINUITY)     # not a binding kind
    sub = _sub(classes, classes=classes, edges=(e_bind, e_other, e_ignore))
    br = CG.bridge_for(sub, sigs)
    names = {CG._edge_name(et) for _x, _y, et in br.cross_edges}
    assert "BORDER_OWNERSHIP_EDGE" in names
    assert "CURVE_CONTAINMENT" in names
    assert "CONTOUR_CONTINUITY" not in names
    assert br.kinds_present() == {"BORDER_OWNERSHIP_EDGE": 1, "CURVE_CONTAINMENT": 1}


def test_bridge_ignores_edges_touching_unpartitioned_nodes():
    """[Stage 4.1 fix 1.1] An edge to an unpartitioned class (EffectPresent, Keypoint,
    Motion, Size) is never aligned by any channel and must NOT enter CrossChannelBridge:
    it would inflate kind mass and drag bridge_kappa toward 0."""
    # node 1 Boundary (BOUNDARY), node 3 Surface (SURFACE), node 9 EffectPresent (no channel)
    classes = {1: "Boundary", 3: "Surface", 9: "EffectPresent"}
    sigs = {n: _pair_sig(c) for n, c in classes.items()}
    e_cross = (1, 3, EdgeType.BORDER_OWNERSHIP_EDGE)        # genuine cross-channel binding
    e_unpart_a = (1, 9, EdgeType.BORDER_OWNERSHIP_EDGE)     # touches unpartitioned node
    e_unpart_b = (9, 3, EdgeType.CURVE_CONTAINMENT)         # touches unpartitioned node
    sub = _sub(classes, classes=classes, edges=(e_cross, e_unpart_a, e_unpart_b))
    br = CG.bridge_for(sub, sigs)
    assert br.cross_edges == [(1, 3, EdgeType.BORDER_OWNERSHIP_EDGE)]
    assert br.kinds_present() == {"BORDER_OWNERSHIP_EDGE": 1}
    assert br.n_cross == 1
    # kappa over a mapping that preserves nothing: only the genuine crossing counts as mass
    k = CG.bridge_kappa({}, br, sub, br, sub)
    assert k["mass"] == 2                                 # 1 A side + 1 B side (same bridge)
    for name, rec in k["by_kind"].items():
        assert rec["mass"] == 2, name


def test_bridge_kappa_is_one_when_nothing_to_bind_and_zero_when_lost():
    # no cross edges on either side -> kappa 1.0 (nothing to bind, nothing lost)
    classes = {1: "Blob"}
    sub = _sub(classes, classes=classes)
    br = CG.bridge_for(sub)
    assert CG.bridge_kappa({}, br, sub, br, sub)["kappa"] == 1.0
    # a mapping that loses a cross edge gives kappa 0; one that preserves it gives 1
    ca = {1: "Boundary", 3: "Surface"}
    subs = {n: _pair_sig(c) for n, c in ca.items()}
    e = (1, 3, EdgeType.BORDER_OWNERSHIP_EDGE)
    ga = _sub(ca, classes=ca, edges=(e,),
              params={e: EdgeParams(class_="BORDER_OWNERSHIP_EDGE", quantized=(2.0,))})
    cb = {10: "Boundary", 30: "Surface"}
    subs_b = {n: _pair_sig(c) for n, c in cb.items()}
    eb = (10, 30, EdgeType.BORDER_OWNERSHIP_EDGE)
    gb = _sub(cb, classes=cb, edges=(eb,),
              params={eb: EdgeParams(class_="BORDER_OWNERSHIP_EDGE", quantized=(2.0,))})
    ba, bb = CG.bridge_for(ga, subs), CG.bridge_for(gb, subs_b)
    good = CG.bridge_kappa({1: 10, 3: 30}, ba, ga, bb, gb)
    assert good["kappa"] > 0.0
    bad = CG.bridge_kappa({1: 30, 3: 10}, ba, ga, bb, gb)       # swapped endpoints
    assert bad["kappa"] == 0.0


# ---------------------------------------------------------------------------------------------
# channel_score: clipped score vs pre-clip reading
# ---------------------------------------------------------------------------------------------
def test_channel_score_clips_and_reports_preclip_below_null():
    # two Boundary nodes each side, identical content: similarity 1.0 -> clipped score ~1.0
    sigs_a = {1: _pair_sig("Boundary", theta=0.2), 2: _pair_sig("Boundary", theta=0.2)}
    sigs_b = {10: _pair_sig("Boundary", theta=0.2), 20: _pair_sig("Boundary", theta=0.2)}
    a = _sub({1, 2}, classes={"1": "Boundary"})
    b = _sub({10, 20})
    object.__setattr__(b, "sigs", sigs_b)
    grid = CG._node_grid(a, b, [1, 2], [10, 20], sigs_a, sigs_b, "BOUNDARY")
    assert float(grid[0, 0]) > 0.99
    sc = CG.channel_score(a, b, sigs_a, sigs_b, {1: 10, 2: 20}, channel="BOUNDARY",
                          grid=grid, node_chance={"Boundary": 0.0})
    assert sc["score"] == pytest.approx(1.0, abs=1e-9)
    assert sc["preclip"] == pytest.approx(1.0, abs=1e-6)
    # an EMPTY channel returns score None, never a fabricated zero
    empty = CG.channel_score(CG._empty_channel_subgraph(), b, {}, sigs_b, {},
                             channel="BOUNDARY", node_chance={"Boundary": 0.0})
    assert empty["score"] is None and empty["preclip"] is None


def test_channel_score_preclip_is_different_from_clipped_under_negative_credit():
    # below-null pairs are clipped to 0 in score, but preclip keeps the unclipped negative
    sigs_a = {1: _pair_sig("Boundary", q=(0.0, 0.0), theta=0.0)}
    sigs_b = {10: _pair_sig("Boundary", q=(9.0, 9.0), theta=1.0)}
    a = _sub({1})
    b = _sub({10})
    grid = CG._node_grid(a, b, [1], [10], sigs_a, sigs_b, "BOUNDARY")
    raw = float(grid[0, 0])
    chance = max(0.0, raw + 0.0)           # set chance ABOVE the raw similarity
    sc = CG.channel_score(a, b, sigs_a, sigs_b, {1: 10}, channel="BOUNDARY",
                          grid=grid, node_chance={"Boundary": raw + 0.1})
    assert sc["score"] == 0.0
    assert sc["preclip"] is not None
    assert sc["preclip"] < 0.0


# ---------------------------------------------------------------------------------------------
# fusion / null profile loader contract
# ---------------------------------------------------------------------------------------------
def test_fused_pair_score_absent_channel_gets_zero_reliability():
    res = {
        "BOUNDARY": {"score": 0.5, "preclip": 0.5, "n_a": 3, "n_b": 3, "present": True},
        "COLOUR": {"score": None, "preclip": None, "n_a": 0, "n_b": 0, "present": False},
        "SURFACE": {"score": 0.4, "preclip": 0.4, "n_a": 2, "n_b": 2, "present": True},
        "STRUCTURE": {"score": 0.3, "preclip": 0.3, "n_a": 1, "n_b": 1, "present": True},
    }
    nulls = {c: 0.1 for c in CG.CHANNELS}
    out = CG.fused_pair_score(res, nulls=nulls, raw_nulls=nulls)
    assert out["reliabilities"]["COLOUR"] == 0.0
    assert out["reliabilities"]["BOUNDARY"] == 1.0
    assert "COLOUR" not in out["utilities"]
    assert 0.0 <= out["score"] <= 1.0


def test_channel_null_profile_loader_refuses_missing_file(tmp_path):
    p = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError):
        CG.load_channel_null_profile(path=p)


def test_channel_null_profile_loader_validates_schema_and_counts(tmp_path):
    import json
    good = {
        "schema": CG.CHANNEL_NULL_SCHEMA,
        "null_by_channel": {c: 0.25 for c in CG.CHANNELS},
        "samples_by_channel": {c: 7 for c in CG.CHANNELS},
        "uncalibrated_channels": [],
    }
    path = tmp_path / "good.json"
    path.write_text(json.dumps(good), encoding="utf-8")
    loaded = CG.load_channel_null_profile(path=path)
    assert loaded["schema"] == CG.CHANNEL_NULL_SCHEMA
    assert CG.channel_nulls(loaded) == {c: 0.25 for c in CG.CHANNELS}

    bad = dict(good, schema="wrong")
    p2 = tmp_path / "bad_schema.json"
    p2.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        CG.load_channel_null_profile(path=p2)

    bad2 = dict(good, uncalibrated_channels=["COLOUR"],
                null_by_channel={c: 0.25 for c in CG.CHANNELS if c != "COLOUR"},
                samples_by_channel={**{c: 7 for c in CG.CHANNELS if c != "COLOUR"},
                                    "COLOUR": 0})
    p3 = tmp_path / "uncal.json"
    p3.write_text(json.dumps(bad2), encoding="utf-8")
    loaded3 = CG.load_channel_null_profile(path=p3)
    assert CG.channel_nulls(loaded3)["COLOUR"] == 1.0


@pytest.mark.skipif(not CG.channel_null_profile_path().is_file(),
                    reason="channel null profile not calibrated yet")
def test_stored_channel_null_profile_is_present_and_consistent_when_installed():
    """The shipped profile: calibrated channels in [0,1) with positive samples; any
    uncalibrated channel has sample count 0; provenance digests are 64 hex chars."""
    import json
    path = CG.channel_null_profile_path()
    prof = CG.load_channel_null_profile(path=path)
    assert prof["schema"] == CG.CHANNEL_NULL_SCHEMA
    assert prof["aligner_view"] == "joined"
    assert prof["partition_digest"] == CG.partition_digest()
    vals = prof["null_by_channel"]
    counts = prof["samples_by_channel"]
    uncal = set(prof["uncalibrated_channels"])
    assert set(vals) | uncal == set(CG.CHANNELS)
    assert set(counts) == set(vals) | uncal
    for ch, v in vals.items():
        assert 0.0 <= float(v) < 1.0 and int(counts[ch]) > 0
    for ch in uncal:
        assert int(counts[ch]) == 0
    assert len(prof["flag_digest"]) == 64 and len(prof["kernel_digest"]) == 64
    assert len(prof.get("channel_kernel_digest", "")) == 64
    assert len(prof["reference_objects"]) == 16
    assert len(prof["reference_pairs"]) == 36


# ---------------------------------------------------------------------------------------------
# [Stage 4.1 fix 1.4] colour patch class gate + raw edge sum over the full mapping
# ---------------------------------------------------------------------------------------------
def test_colour_patch_is_class_gated_on_cross_class_cells():
    """The raw-CIELAB patch must respect the class kernel's gate: a `Color` vs
    `DENSE_FIELD_CHROMA` cell (different classes, same COLOUR channel) stays 0.0, only
    same-class cells take the ring similarity; and a same-class cell takes a value the
    class kernel would not have produced (proving the patch actually ran)."""
    import numpy as np
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    img[:, :, 0] = 180          # a flat reddish image -> a well-defined ring colour
    sigs_a = {1: _pair_sig("Color"), 2: _pair_sig("DENSE_FIELD_CHROMA")}
    sigs_b = {10: _pair_sig("Color"), 20: _pair_sig("DENSE_FIELD_CHROMA")}
    anchors_a = {1: (10.0, 10.0), 2: (25.0, 25.0)}
    anchors_b = {10: (12.0, 12.0), 20: (26.0, 26.0)}
    a = _sub({1, 2}, anchors=anchors_a, classes=None)
    object.__setattr__(a, "sigs", sigs_a)
    b = _sub({10, 20}, anchors=anchors_b, classes=None)
    object.__setattr__(b, "sigs", sigs_b)
    grid = np.zeros((2, 2), dtype=np.float64)
    out = CG._colour_patch(grid, a, b, [1, 2], [10, 20], sigs_a, sigs_b, (img, img))
    # same-class cells patched (the flat image gives a high ring similarity)
    assert float(out[0, 0]) > 0.0
    assert float(out[1, 1]) > 0.0
    # cross-class cells stay gated at 0.0
    assert float(out[0, 1]) == 0.0
    assert float(out[1, 0]) == 0.0


def test_channel_score_preclip_edge_sum_reads_the_full_mapping():
    """[Stage 4.1 fix 1.4b] The pre-clip edge sum reads the FULL mapping (like the node
    pre-clip sum), not only the pairs whose clipped node credit was positive.

    Two Boundary nodes each side with a below-null node similarity (clipped credit 0) and
    one preserved chargeable edge: the clipped score is 0, but the PRE-CLIP edge term must
    still count the edge ((raw - ch)/(1 - ch) over max(mass_a, mass_b)), so preclip > 0.
    The old code looked endpoints up in `kept` (empty here) and read 0 for the edge term.
    """
    sigs_a = {1: _pair_sig("Boundary", q=(0.0, 0.0), theta=0.2),
              2: _pair_sig("Boundary", q=(0.0, 0.0), theta=0.2)}
    sigs_b = {10: _pair_sig("Boundary", q=(2.0, 0.5), theta=0.9),
              20: _pair_sig("Boundary", q=(2.0, 0.5), theta=0.9)}
    e = (1, 2, EdgeType.BORDER_OWNERSHIP_EDGE)
    eb = (10, 20, EdgeType.BORDER_OWNERSHIP_EDGE)
    params_a = {e: EdgeParams(class_="BORDER_OWNERSHIP_EDGE", quantized=(2.0,))}
    params_b = {eb: EdgeParams(class_="BORDER_OWNERSHIP_EDGE", quantized=(2.0,))}
    a = _sub({1, 2}, edges=(e,), params=params_a, classes={1: "Boundary", 2: "Boundary"})
    b = _sub({10, 20}, edges=(eb,), params=params_b, classes={10: "Boundary", 20: "Boundary"})
    object.__setattr__(b, "sigs", sigs_b)
    grid = CG._node_grid(a, b, [1, 2], [10, 20], sigs_a, sigs_b, "BOUNDARY")
    assert float(grid[0, 0]) == 0.0                 # class kernel: below any chance
    from matching import objective as OBJ
    ekey = OBJ._edge_type_key(EdgeType.BORDER_OWNERSHIP_EDGE)
    sc = CG.channel_score(a, b, sigs_a, sigs_b, {1: 10, 2: 20}, channel="BOUNDARY",
                          grid=grid, node_chance={"Boundary": 0.05},
                          edge_chance={ekey: 0.2})
    assert sc["node_credit"] == 0.0
    assert sc["score"] == 0.0
    assert sc["edge_mass_a"] == 1 and sc["edge_mass_b"] == 1
    # node preclip terms are (0 - 0.05)/(1 - 0.05) = -0.0526 each side; the edge term is
    # (1.0 - 0.2)/(1 - 0.2) / 1 = 1.0 -> measured mean over 3 terms = 0.2982...
    node_term = -0.05 / 0.95
    assert sc["preclip"] == pytest.approx((node_term + node_term + 1.0) / 3.0, abs=1e-9)


def test_channel_nulls_select_the_colour_lab_null_when_the_lab_switch_is_on():
    """[Stage 4.1 fix 1.5] With MATCH_CHANNEL_COLOUR_LAB ON the COLOUR kernel is the
    raw-CIELAB grid, so channel_nulls()/channel_raw_nulls() must select the lab-calibrated
    COLOUR null (never evaluate the lab grid against the kernel null)."""
    prof = {
        "schema": CG.CHANNEL_NULL_SCHEMA,
        "null_by_channel": {c: 0.25 for c in CG.CHANNELS},
        "raw_null_by_channel": {c: 0.24 for c in CG.CHANNELS},
        "samples_by_channel": {c: 7 for c in CG.CHANNELS},
        "uncalibrated_channels": [],
        "null_colour_lab": 0.40,
        "raw_null_colour_lab": 0.39,
    }
    old = getattr(P, "MATCH_CHANNEL_COLOUR_LAB", False)
    try:
        P.MATCH_CHANNEL_COLOUR_LAB = False
        assert CG.channel_nulls(prof)["COLOUR"] == 0.25
        assert CG.channel_raw_nulls(prof)["COLOUR"] == 0.24
        P.MATCH_CHANNEL_COLOUR_LAB = True
        assert CG.channel_nulls(prof)["COLOUR"] == 0.40
        assert CG.channel_raw_nulls(prof)["COLOUR"] == 0.39
        assert CG.channel_nulls(prof)["BOUNDARY"] == 0.25       # other channels untouched
        # a profile without lab nulls must NOT reuse the kernel null for the lab grid
        nolab = {k: v for k, v in prof.items()
                 if k not in ("null_colour_lab", "raw_null_colour_lab")}
        assert CG.channel_nulls(nolab)["COLOUR"] == 1.0
        assert CG.channel_raw_nulls(nolab)["COLOUR"] == 1.0
    finally:
        P.MATCH_CHANNEL_COLOUR_LAB = old
