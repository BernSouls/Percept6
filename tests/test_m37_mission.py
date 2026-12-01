"""[MISSION 37] The builds, one destination each, labelled with the mission's own names.

D4  the descriptor reads the JOINED population      `test_d4_*`
D5  the product carries the layer, or refuses       `test_d5_*`
D6  no shipped behaviour is harness-only            `test_d6_*`
C2  places connect to places in the GRAPH           `test_c2_*`
A2  complexity = participation ratio, behind a flag `test_a2_*`
B7b the colour activity sees an isoluminant edge    `test_b7b_*`

Every test is RED on revert:
  D4  fails if `describe(population="joined")` stops reading the dense rows (the blocks stop
      changing) and if the places-only path moves by one bit (the digest pin);
  D5  fails if a shipped path silently drops the layer (the refusal is the only thing that
      catches a dropped block);
  D6  fails if a shipped entry point imports the harness;
  C2  fails if the place<->place payload stops entering the graph;
  A2  fails if the flag stop switching the measurement;
  B7b fails if the colour numerator goes back to |channel| (the isoluminant frame mints
      almost nothing).
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pytest

import parameters as P

IMG = "data/ETH-80-master/1/1/apple1-035-045.png"
IMG_B = "data/ETH-80-master/4/1/cup1-035-045.png"
AVAILABLE = os.path.exists(IMG) and os.path.exists(IMG_B)
needs_data = pytest.mark.skipif(not AVAILABLE, reason="ETH-80 mirror not present")

#: the places-only descriptor digests measured at commit 5bdf652 (before this mission's D4
#: change) from the COMMITTED records.  A pin, not a promise: if the places-only path moves by
#: one bit this fails, which is exactly what "bit for bit with the flag off" means.
PLACES_DIGEST = {
    "apple/1": "13518c0b9e59811d5713da97c8eb6c95abc9ddaeef10540163dae6c671a75289",
    "cup/1": "27bf6abe79ff6f521a1e787a14e482cdc13b7ea016d474e8427fba4c2a14b326",
    "car/8": "1e5dc2017785df477cfc946afa21b3946c35aed649824a3cfe9f194dd79d0d49",
}


@pytest.fixture()
def flags_off():
    names = ("PLACEMENT_DENSE_FIELD", "PLACEMENT_DENSE_JOIN")
    old = {n: getattr(P, n, None) for n in names}
    for n in names:
        setattr(P, n, False)
    from matching import placement_frontend as PF
    PF.clear_cells()
    yield
    for n, v in old.items():
        if v is None:
            try:
                delattr(P, n)
            except AttributeError:
                pass
        else:
            setattr(P, n, v)
    PF.clear_cells()


@pytest.fixture()
def flags_on(flags_off):
    P.PLACEMENT_DENSE_FIELD = True
    P.PLACEMENT_DENSE_JOIN = True
    from matching import placement_frontend as PF
    PF.clear_cells()
    yield
    PF.clear_cells()


def _record(path: str) -> dict:
    from matching import placement_frontend as PF
    from matching import placement_shape as PS
    rec = PF.place_record(path, content="colour_rings")
    PS.attach(rec, PF.load_image(path))
    return rec


def _digest(feat: dict) -> str:
    h = hashlib.sha256()
    for b in sorted(feat):
        h.update(b.encode())
        h.update(np.asarray(feat[b], dtype=np.float64).tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------------ D4
def test_d4_places_only_descriptor_is_bit_identical_to_the_committed_records():
    """D4, second half: with the flag off the descriptor is the descriptor it was."""
    from matching import placement_bag as BAG
    from matching import placement_records as PR
    cells = PR.load_cells(os.path.join("data", "placement_records_m32.npz"), ["035-045"])
    edges = BAG.load_edges()
    for key, want in PLACES_DIGEST.items():
        got = _digest(BAG.describe(cells[(key, "035-045")], edges))
        assert got == want, key
        # the switch is a no-op on a record that carries no dense layer
        assert _digest(BAG.describe(cells[(key, "035-045")], edges, population="places")) == want


@needs_data
def test_d4_joined_population_changes_the_blocks_that_read_nodes(flags_on):
    from matching import placement_bag as BAG
    edges = BAG.load_edges()
    rec = _record(IMG)
    assert rec["dense"], "the record carries no dense layer"
    f_places = BAG.describe(rec, edges)
    f_joined = BAG.describe(rec, edges, population="joined")
    for b in BAG.JOINED_BLOCKS:
        assert not np.array_equal(f_places[b], f_joined[b]), "block %r did not move" % b
    for b in BAG.PLACES_ONLY_BLOCKS:
        assert np.array_equal(f_places[b], f_joined[b]), "block %r must stay places-only" % b


@needs_data
def test_d4_corrupting_one_dense_node_changes_the_descriptor(flags_on):
    from matching import placement_bag as BAG
    edges = BAG.load_edges()
    rec = _record(IMG)
    base = BAG.describe(rec, edges, population="joined")
    for row in rec["dense"][:200]:
        c = list(row["content"])
        row["content"] = [0.02, 0.30, -0.30, 0.98, -0.30, 0.30]
        row["x"] = float(row["x"]) + 40.0
    after = BAG.describe(rec, edges, population="joined")
    moved = [b for b in BAG.JOINED_BLOCKS if not np.array_equal(base[b], after[b])]
    assert len(moved) >= 4, moved
    for b in BAG.PLACES_ONLY_BLOCKS:
        assert np.array_equal(base[b], after[b])


def test_d4_joined_reads_refuse_a_record_without_the_layer(flags_off):
    from matching import placement_bag as BAG
    from matching import placement_records as PR
    cells = PR.load_cells(os.path.join("data", "placement_records_m32.npz"), ["035-045"])
    with pytest.raises(BAG.BagRefusal):
        BAG.describe(cells[("apple/1", "035-045")], BAG.load_edges(), population="joined")
    with pytest.raises(BAG.BagRefusal):
        BAG.describe(cells[("apple/1", "035-045")], BAG.load_edges(), population="nonsense")


# ------------------------------------------------------------------------------------ D5
@needs_data
def test_d5_gallery_and_query_carry_the_layer(flags_on, tmp_path):
    from matching import placement_gallery as GL
    from matching import placement_joined as JN
    from matching import placement_records as PR
    jobs = [("apple/1", "035-045", IMG), ("cup/1", "035-045", IMG_B)]
    out = str(tmp_path / "two.npz")
    info = JN.build_cells(jobs, out, views_labels=["035-045"], cache_dir=str(tmp_path / "c"))
    assert info["cells_with_dense"] == 2
    objs = [{"key": "apple/1", "ref": IMG}, {"key": "cup/1", "ref": IMG_B}]
    gal = GL.from_records(out, objs, "035-045")
    assert gal.dense_census is not None and gal.dense_census["n_missing"] == 0
    assert gal.dense_census["n_dense"] > 0


@needs_data
def test_d5_a_silently_dropped_layer_is_refused(flags_on, tmp_path, monkeypatch):
    """The test the mission asks for: the shipped path must not drop the layer in silence."""
    from matching import placement_gallery as GL
    from matching import placement_join as PJ
    from matching import placement_records as PR
    from matching.placement_bundle import BundleRefusal
    rec = _record(IMG)
    plain = {k: v for k, v in rec.items() if k != "dense"}
    arr = PR.export([("apple/1", "035-045", plain)], ["apple/1"], ["035-045"])
    path = str(tmp_path / "dropped.npz")
    PR.save(path, arr)
    objs = [{"key": "apple/1", "ref": IMG}]
    with pytest.raises(BundleRefusal) as exc:
        GL.from_records(path, objs, "035-045")
    assert "PLACEMENT_DENSE_FIELD" in str(exc.value)
    assert "1 of 1" in str(exc.value)          # counted and named


# ------------------------------------------------------------------------------------ D6
def test_d6_no_shipped_module_imports_the_harness():
    """No module under matching/ or core/ or perception/ or lenses/ may import Topology."""
    import re
    roots = ("matching", "core", "perception", "lenses")
    bad = []
    pat = re.compile(r"^\s*(?:from|import)\s+Topology\b", re.MULTILINE)
    for root in roots:
        for dirpath, _d, files in os.walk(root):
            if "__pycache__" in dirpath:
                continue
            for f in files:
                if not f.endswith(".py"):
                    continue
                p = os.path.join(dirpath, f)
                with open(p, "r", errors="ignore") as fh:
                    txt = fh.read()
                if pat.search(txt):
                    bad.append(p)
    assert not bad, bad


def test_d6_the_record_path_the_door_needs_lives_in_matching():
    """The two behaviours that were harness-only must be importable from matching/."""
    from matching import placement_joined as JN
    assert callable(JN.enrich_shape) and callable(JN.build) and callable(JN.build_cells)
    import inspect
    import re
    src = inspect.getsource(JN)
    assert not re.search(r"^\s*(?:from|import)\s+Topology\b", src, re.MULTILINE)


def test_d6_a_moved_function_goes_red(tmp_path, monkeypatch):
    """The mechanism: if a shipped behaviour is only reachable from Topology, D6 must fail.

    Simulated by giving a shipped module a Topology import, exactly what a move into the
    harness would look like.
    """
    import re
    root = os.path.join("matching", "placement_bag.py")
    with open(root, "r") as fh:
        original = fh.read()
    try:
        with open(root, "w") as fh:
            fh.write(original + "\n\nfrom Topology import m26_records as _MOVED  # noqa\n")
        pat = re.compile(r"^\s*(?:from|import)\s+Topology\b", re.MULTILINE)
        assert pat.search(open(root).read())
        with pytest.raises(AssertionError):
            test_d6_no_shipped_module_imports_the_harness()
    finally:
        with open(root, "w") as fh:
            fh.write(original)


# ------------------------------------------------------------------------------------ C2
@needs_data
def test_c2_place_to_place_relations_are_in_the_graph(flags_on):
    from matching import placement_frontend as PF
    from matching import placement_join as PJ
    img, g, side = PF.cell(IMG)
    sub = g.subgraph
    n_place_place = sum(1 for e in sub.edges
                        if getattr(e[2], "name", "") == "SOURCE_FRAME_PLACEMENT")
    assert n_place_place == len(side.payload) > 100
    # every one of them carries its source-frame vector
    for e in list(sub.edges):
        if getattr(e[2], "name", "") != "SOURCE_FRAME_PLACEMENT":
            continue
        assert (e in getattr(sub, "dense_vectors", {}))
        v = sub.dense_vectors[e]
        assert v.source_scale > 0.0 and np.isfinite(v.direction)
    c = PJ.census(sub, g.sigs)
    assert c["by_edge_type"]["SOURCE_FRAME_PLACEMENT"] > 100


@needs_data
def test_c2_place_degree_is_split_and_no_payload_place_is_isolated(flags_on):
    from matching import placement_frontend as PF
    from matching import placement_join as PJ
    _img, g, side = PF.cell(IMG)
    places = sorted({int(k[0]) for k in side.payload} | {int(k[1]) for k in side.payload})
    deg = PJ._place_degree(g.subgraph, places)
    assert set(deg) >= {"place_place", "dense", "all"}
    assert deg["place_place"]["zero"] == 0.0     # every PAYLOAD place has a place neighbour
    assert deg["all"]["zero"] == 0.0
    assert deg["dense"]["mean"] > 1.0
    # ... and the place-lens nodes the payload never carried are named, not silently dropped
    all_places = PJ.place_nodes(g.subgraph, g.sigs)
    missing = sorted(set(all_places) - set(places))
    assert len(missing) > 0
    deg_all = PJ._place_degree(g.subgraph, all_places)
    #: [M39B / item 1] THE DENSE LAYER NOW FINDS THE PLACES THE PAYLOAD MISSED.  This used to be
    #: an EQUALITY: every place the payload never carried was isolated, because a dense node was
    #: only ever attached to a PAYLOAD place (457 of 1,607 on the audit frame, so the nearest owner
    #: was a median 10.06 px away and the join could barely attach anything).  With
    #: `PLACEMENT_DENSE_OWNER_PLACES="all"` the nodes attach to the whole place population: on this
    #: frame 22 of the 53 payload-missing places gained a dense neighbour (53 -> 31).  The claim
    #: that survives -- and is the one that matters -- is that NO place with a place neighbour is
    #: isolated, i.e. the isolated set is a SUBSET of the places the payload never carried.
    assert deg_all["all"]["zero"] <= float(len(missing)), (deg_all["all"]["zero"], len(missing))
    # any edge, of any kind, exactly as `_place_degree`'s "all" column counts it
    neighbours = set()
    for e in g.subgraph.edges:
        for side in (int(e[0]), int(e[1])):
            if side in all_places:
                neighbours.add(side)
    isolated = set(all_places) - neighbours
    assert isolated <= set(missing), sorted(isolated - set(missing))[:10]
    assert len(isolated) < len(missing), (
        "the dense layer closes none of the payload's gaps on this frame")


@needs_data
def test_c2_zero_dense_places_are_explained(flags_on):
    """Build 5: every place with no dense node has a NAMED reason, and they sum to the total."""
    from matching import placement_frontend as PF
    from matching import placement_join as PJ
    from matching import placement_edges as PE
    img, g, side = PF.cell(IMG)
    places = sorted({int(k[0]) for k in side.payload} | {int(k[1]) for k in side.payload})
    pos = {int(n): (float(a[0]), float(a[1])) for n, a in g.subgraph.anchor_of_node.items() if a}
    theta, _src = PE.node_frames_keypoint_then_field(g.subgraph, img)
    scales = PE.scale_map(g.subgraph)
    field = PF.cell_extra(IMG)["field"]
    ex = PJ.explain_zero_dense(g.subgraph, places, pos, list(field.nodes), dict(theta),
                              dict(scales))
    deg = PJ._place_degree(g.subgraph, places)
    assert ex["total"] == int(deg["dense"]["zero"])          # 100 % accounted for
    assert ex["other"] == 0
    assert set(ex) >= set(PJ.ZERO_REASONS) | {"total", "ids"}


# ------------------------------------------------------------------------------------ A2
def test_a2_participation_ratio_flag_switches_the_measure():
    from perception.observation_2d import _polyline_shape_invariants as SH
    circ = [(64 + 40 * np.cos(t), 64 + 40 * np.sin(t))
            for t in np.linspace(0, 2 * np.pi, 32, endpoint=False)]
    line = [(10 + 4 * i, 64) for i in range(30)]
    zig = [(10 + 20 * (i % 2), 10 + 8 * i) for i in range(30)]
    old = getattr(P, "BOUNDARY_COMPLEXITY_PARTICIPATION", None)
    try:
        P.BOUNDARY_COMPLEXITY_PARTICIPATION = False
        turn = {k: SH(p, True)["complexity"] for k, p in
                (("circle", circ), ("line", line), ("zigzag", zig))}
        P.BOUNDARY_COMPLEXITY_PARTICIPATION = True
        pr = {k: SH(p, True)["complexity"] for k, p in
              (("circle", circ), ("line", line), ("zigzag", zig))}
    finally:
        if old is None:
            delattr(P, "BOUNDARY_COMPLEXITY_PARTICIPATION")
        else:
            P.BOUNDARY_COMPLEXITY_PARTICIPATION = old
    # the turn total calls a doubled-back line as complex as a circle; the ratio does not
    assert turn["line"] > 0.9 and turn["circle"] > 0.9
    assert pr["line"] < 0.12 and pr["circle"] > 0.8
    assert pr["zigzag"] < pr["circle"]


# ----------------------------------------------------------------------------------- B7b
def test_b7b_colour_activity_sees_an_isoluminant_edge():
    """A red|green edge with IDENTICAL luminance must mint nodes, and so must blue|yellow."""
    import perception.local_difference as LD

    def lum(c):
        return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]

    def frame(a, b, n=128):
        img = np.zeros((n, n, 3), dtype=np.float64)
        img[:, :n // 2] = a
        img[:, n // 2:] = b
        return np.clip(np.round(img * 255), 0, 255).astype(np.uint8)

    rg = ((0.60, 0.30, 0.30), (0.20, 0.503, 0.296))
    L0 = 0.4658
    by = ((0.5, 0.5, 0.2), ((L0 - 0.114 * 0.3), (L0 - 0.114 * 0.3), 0.3 + (L0 - 0.114 * 0.3)))
    for name, (a, b) in (("rg", rg), ("by", by)):
        assert abs(lum(a) - lum(b)) < 0.005, name          # the frames are isoluminant
        n = len(LD.dense_field(frame(a, b)).nodes)
        assert n > 50, (name, n)                          # was 16 (rg) and 0 (by) before the fix
