"""[M70 / Item 1] Typed immutable contracts, round-trips, and cache digests.

Gates proved here:
  * every contract is frozen, tuple-coerced, finite-float (JSON-safe) and
    round-trips ``to_dict`` -> ``from_dict`` exactly (schema-keyed, wrong schema
    refuses);
  * the Directed Frame Rule: angles normalize to canonical [0, 2*pi) and never
    fold to an undirected mod-pi axis;
  * ``assert_shared_place_ids`` enforces the four geometries over one identical
    Place-ID set;
  * ``MATCH_M70_ENABLED`` defaults False, gates the package, and folds into
    ``m58_calibrate_null.flag_digest()``; M70 artifacts carry flag + kernel +
    M70-code digests and :func:`matching.m70.digests.verify` refuses stale ones.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import parameters as P                                                          # noqa: E402
from matching.m70 import CHANNELS, enabled                                      # noqa: E402
from matching.m70 import contracts as C                                         # noqa: E402
from matching.m70 import digests as D                                           # noqa: E402

TWO_PI = 2.0 * math.pi


def _place(**over):
    base = dict(place_id="v0:p7", view_id="apple/3:0", object_id="apple/3",
                landmark="corner", anchor=(12.5, 40.25), centroid=(16.0, 38.0),
                extent=64.0, frame_angle=-math.pi / 2, r_norm=0.31,
                theta=5.0 * math.pi, curvature_norm=-0.004, n_rings=3, n_sectors=8)
    base.update(over)
    return C.Place(**base)


def _readouts():
    #: contract-length vectors (from_dict enforces READOUT_DIMS -- Finding B)
    d = C.READOUT_DIMS
    return C.PlaceReadouts(place_id="v0:p7",
                           boundary=tuple(0.1 for _ in range(d["BOUNDARY"])),
                           colour=tuple(1.0 for _ in range(d["COLOUR"])),
                           surface=tuple(0.0 for _ in range(d["SURFACE"])),
                           structure=tuple(0.5 for _ in range(d["STRUCTURE"])))


def _edge(**over):
    base = dict(a="v0:p7", b="v0:p9", kind="collinear", weight=0.6,
                bearing=-0.1, distance=3.5,
                extra=(("gap", 2.0), ("turn_rad", 0.05)))
    base.update(over)
    return C.GeometryEdge(**base)


def _geom(channel="BOUNDARY", view="apple/3:0"):
    ids = ("v0:p7", "v0:p9", "v0:p11")
    kind = {"BOUNDARY": "collinear", "COLOUR": "contrast_step",
            "SURFACE": "fold", "STRUCTURE": "part_offset"}[channel]
    edges = ()
    if channel == "BOUNDARY":
        edges = (_edge(kind=kind),)
    return C.ChannelGeometry(channel=channel, view_id=view, place_ids=ids, edges=edges)


def _alignment():
    return C.SharedAlignment(
        query_view="apple/3:0", stored_view="car/1:0",
        pairs=(("v0:p1", "v1:p4"), ("v0:p7", "v1:p9")),
        rotation=0.0, scale_x=1.2, scale_y=0.9, translation=(3.0, -2.0),
        tilt_deg=-52.0, combined_score=7.25,
        channel_scores=(("SURFACE", 0.5), ("BOUNDARY", 1.5)))


def _evidence():
    return C.Evidence(channel="COLOUR", class_="Blob", relation="", log_lr=0.37,
                      chance=0.0, support=4, curve_digest="ab" * 32)


def test_flag_defaults_false_and_enabled_follows_it():
    env = dict(os.environ)
    env.pop("MATCH_M70_ENABLED", None)
    code = ("import parameters, sys; "
            "sys.exit(0 if parameters.MATCH_M70_ENABLED is False else 1)")
    assert subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env,
                          timeout=60).returncode == 0, "MATCH_M70_ENABLED must default False"
    old = P.MATCH_M70_ENABLED
    try:
        P.MATCH_M70_ENABLED = True
        assert enabled() is True
        P.MATCH_M70_ENABLED = False
        assert enabled() is False
    finally:
        P.MATCH_M70_ENABLED = old


def test_require_enabled_fails_closed_when_the_flag_is_off():
    from matching.m70 import _require_enabled
    old = P.MATCH_M70_ENABLED
    try:
        P.MATCH_M70_ENABLED = False
        with pytest.raises(RuntimeError, match="M70 is disabled"):
            _require_enabled("unit")
        P.MATCH_M70_ENABLED = True
        _require_enabled("unit")     # no raise
    finally:
        P.MATCH_M70_ENABLED = old


def test_flag_folds_into_flag_digest():
    old = P.MATCH_M70_ENABLED
    try:
        P.MATCH_M70_ENABLED = False
        off = D.flag_digest()
        P.MATCH_M70_ENABLED = True
        on = D.flag_digest()
        assert off != on, "MATCH_M70_ENABLED must fold into flag_digest"
        P.MATCH_M70_ENABLED = False
        assert D.flag_digest() == off
    finally:
        P.MATCH_M70_ENABLED = old


def test_m70_and_core_digests_have_no_topology_imports():
    """The recursive extension of m24's TestNoTopologyImport to matching/m70
    (that walker is non-recursive) -- core stays core."""
    import ast as _ast
    targets = sorted((Path(ROOT) / "matching" / "m70").glob("*.py")) + [
        Path(ROOT) / "matching" / "core_digests.py"]
    assert targets, "m70 package not found"
    for path in targets:
        tree = _ast.parse(path.read_text(encoding="utf-8"))
        for node in _ast.walk(tree):
            if isinstance(node, _ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, _ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                assert name != "Topology" and not name.startswith("Topology."), \
                    (path, name)


def test_core_digests_parity_with_the_m58_calibrator():
    """matching/ must never import Topology -- so the core digests are a
    byte-parity reimplementation, pinned here against the calibrator itself."""
    from matching.core_digests import flag_digest, kernel_digest
    from Topology import m58_calibrate_null as CAL
    assert flag_digest() == CAL.flag_digest()
    assert kernel_digest() == CAL.kernel_digest()


@pytest.mark.parametrize("fn", [lambda: _place(), lambda: _readouts(), lambda: _edge(),
                                lambda: _geom(), lambda: _alignment(), lambda: _evidence()])
def test_contract_round_trips_through_dict_and_json(fn):
    obj = fn()
    d = obj.to_dict()
    back = type(obj).from_dict(d)
    assert back == obj, type(obj).__name__
    assert type(obj).from_dict(json.loads(json.dumps(d))) == obj
    assert json.loads(json.dumps(back.to_dict())) == d


def test_place_normalizes_angles_without_folding_to_undirected_pi():
    p = _place()
    assert p.frame_angle == pytest.approx(TWO_PI - math.pi / 2)   # -90deg -> 270deg
    assert p.theta == pytest.approx(math.pi)                       # 5*pi -> pi (mod 2pi)
    q = _place(theta=-0.25)
    assert q.theta == pytest.approx(TWO_PI - 0.25)                 # signed -> [0, 2pi)


def test_geometry_edge_applies_the_directed_frame_rule_to_bearing():
    e = _edge(bearing=-0.1, distance=0.0)
    assert e.bearing == pytest.approx(TWO_PI - 0.1)                # signed mod 2pi
    with pytest.raises(ValueError):
        _edge(distance=-1.0)
    with pytest.raises(ValueError):
        _edge(weight=1.5)
    with pytest.raises(ValueError):
        _edge(extra=(("gap", float("nan")),))


def test_readouts_keep_four_separable_slots():
    r = _readouts()
    assert r.channel("BOUNDARY") == (0.1,) * C.READOUT_DIMS["BOUNDARY"]
    assert r.dims == dict(C.READOUT_DIMS)
    with pytest.raises(KeyError):
        r.channel("BRIDGE")
    with pytest.raises(ValueError):
        C.PlaceReadouts(place_id="", boundary=(), colour=(), surface=(), structure=())


def test_channel_geometry_rejects_foreign_place_ids_and_channels():
    with pytest.raises(ValueError, match="outside place_ids"):
        C.ChannelGeometry(channel="BOUNDARY", view_id="apple/3:0",
                          place_ids=("v0:p7",),
                          edges=(_edge(b="v0:p9"),))
    with pytest.raises(ValueError, match="not in"):
        C.ChannelGeometry(channel="BRIDGE", view_id="apple/3:0",
                          place_ids=("v0:p7",), edges=())
    g = _geom()
    assert g.place_ids == tuple(sorted(set(g.place_ids)))           # canonical
    assert g.edge_types == ("collinear",)


def test_shared_place_ids_gate_accepts_identical_sets_and_names_the_diff():
    same = {ch: _geom(channel=ch) for ch in CHANNELS}
    C.assert_shared_place_ids(same)                                 # no raise
    broken = dict(same)
    broken["COLOUR"] = C.ChannelGeometry(channel="COLOUR",
                                         view_id="apple/3:0",
                                         place_ids=("v0:p7", "v0:p9"), edges=())
    with pytest.raises(ValueError, match="Place-ID sets differ"):
        C.assert_shared_place_ids(broken)
    with pytest.raises(ValueError, match="exactly"):
        C.assert_shared_place_ids({k: same[k] for k in ("BOUNDARY", "COLOUR")})


def test_shared_alignment_contract():
    a = _alignment()
    assert a.pairs == tuple(sorted(a.pairs))
    assert [c for c, _ in a.channel_scores] == ["BOUNDARY", "SURFACE"]  # sorted
    with pytest.raises(ValueError, match="sorted by query place"):
        C.SharedAlignment(query_view="q", stored_view="s",
                          pairs=(("b", "x"), ("a", "y")), rotation=0.0,
                          scale_x=1.0, scale_y=1.0, translation=(0.0, 0.0),
                          tilt_deg=0.0, combined_score=0.0, channel_scores=())
    with pytest.raises(ValueError, match="duplicate"):
        C.SharedAlignment(query_view="q", stored_view="s",
                          pairs=(("a", "x"), ("a", "y")), rotation=0.0,
                          scale_x=1.0, scale_y=1.0, translation=(0.0, 0.0),
                          tilt_deg=0.0, combined_score=0.0, channel_scores=())
    with pytest.raises(ValueError, match="tilt_deg"):
        C.SharedAlignment(query_view="q", stored_view="s", pairs=(), rotation=0.0,
                          scale_x=1.0, scale_y=1.0, translation=(0.0, 0.0),
                          tilt_deg=91.0, combined_score=0.0, channel_scores=())


def test_evidence_contract_and_calibration_floor():
    e = _evidence()
    assert e.calibrated is True
    assert C.Evidence(channel="BOUNDARY", class_="Edge", relation="successor",
                      log_lr=0.0, chance=0.0, support=3,
                      curve_digest="").calibrated is False
    with pytest.raises(ValueError, match="exactly 0.0"):
        C.Evidence(channel="BOUNDARY", class_="Edge", relation="", log_lr=0.1,
                   chance=1e-9, support=4, curve_digest="")


def test_schema_mismatch_is_refused():
    for obj, cls in ((_place(), C.Place), (_readouts(), C.PlaceReadouts),
                     (_edge(), C.GeometryEdge), (_geom(), C.ChannelGeometry),
                     (_alignment(), C.SharedAlignment), (_evidence(), C.Evidence)):
        d = obj.to_dict()
        d["schema"] = d["schema"] + "-x"
        with pytest.raises(ValueError, match="schema mismatch"):
            cls.from_dict(d)


def test_m70_code_digest_moves_with_package_bytes(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    base = D.m70_code_digest(tmp_path)
    assert len(base) == 64
    (tmp_path / "a.py").write_text("x = 2\n")
    assert D.m70_code_digest(tmp_path) != base
    (tmp_path / "b.py").write_text("y = 1\n")
    assert D.m70_code_digest(tmp_path) != base


def test_provenance_carries_four_digests_and_verify_refuses_stale(tmp_path):
    prov = D.provenance()
    #: [Finding S] + frontend_digest: the perception/placement closure M70
    #: builds from, hashed WITHOUT touching the frozen kernel_digest.
    assert sorted(prov) == ["flag_digest", "frontend_digest", "kernel_digest",
                            "m70_code_digest"]
    assert all(len(v) == 64 for v in prov.values())
    #: [P0-9] pkg_root scopes the package code digest, repo_root the
    #: frontend closure -- the test exercises both against tmp_path.
    #: verify against the same roots it was stamped with -> passes
    (tmp_path / "m.py").write_text("v = 1\n")
    stamped = D.provenance(tmp_path, repo_root=tmp_path)
    D.verify(stamped, tmp_path, repo_root=tmp_path)
    #: a tampered code digest or changed package byte refuses
    with pytest.raises(ValueError, match="stale M70 payload"):
        D.verify(dict(stamped, m70_code_digest="0" * 64),
                 tmp_path, repo_root=tmp_path)
    (tmp_path / "m.py").write_text("v = 2\n")
    with pytest.raises(ValueError, match="stale M70 payload"):
        D.verify(stamped, tmp_path, repo_root=tmp_path)
    #: the frontend closure moves on its own source bytes too
    fe = tmp_path / "perception" / "local_difference.py"
    fe.parent.mkdir()
    fe.write_text("v = 1\n")
    stamped2 = D.provenance(tmp_path, repo_root=tmp_path)
    assert stamped2["frontend_digest"] != stamped["frontend_digest"]
    D.verify(stamped2, tmp_path, repo_root=tmp_path)


def test_contracts_are_frozen():
    p = _place()
    with pytest.raises(Exception):
        p.extent = 99.0
    e = _edge()
    with pytest.raises(Exception):
        e.kind = "other"


def test_map_provenance_is_narrow_and_kind_checked(tmp_path):
    """[bottleneck split] PlaceMap stamps key the placemap/contracts/
    digests closure ONLY, so retrieval/correspondence edits never force
    the ~70-minute map rebuild; geoms add continuity.py; kind confusion
    and tampered digests are refused (fail-closed both directions)."""
    for name in ("placemap.py", "contracts.py", "digests.py",
                 "retrieval.py", "correspondence.py", "continuity.py"):
        (tmp_path / name).write_text("# %s\n" % name)
    m0 = D.provenance(tmp_path, kind="map")
    g0 = D.provenance(tmp_path, kind="geoms")
    c0 = D.provenance(tmp_path, kind="code")
    assert "map_code_digest" in m0 and "geoms_code_digest" in g0
    assert "m70_code_digest" in c0
    #: retrieval/correspondence edits move ONLY the full code digest
    (tmp_path / "retrieval.py").write_text("# retrieval v2\n")
    (tmp_path / "correspondence.py").write_text("# correspondence v2\n")
    assert D.provenance(tmp_path, kind="map") == m0
    assert D.provenance(tmp_path, kind="geoms") == g0
    assert D.provenance(tmp_path, kind="code") != c0
    #: continuity edits move geoms but not maps
    (tmp_path / "continuity.py").write_text("# continuity v2\n")
    assert D.provenance(tmp_path, kind="map") == m0
    assert D.provenance(tmp_path, kind="geoms") != g0
    #: placemap edits move everything that builds from it
    (tmp_path / "placemap.py").write_text("# placemap v2\n")
    assert D.provenance(tmp_path, kind="map") != m0
    #: fail-closed: a map stamp verified under kind=code is refused
    with pytest.raises(ValueError, match="stale M70 payload"):
        D.verify(m0, tmp_path, kind="code")
    #: tampered digest is refused under its own kind
    bad = dict(m0)
    bad["map_code_digest"] = "0" * 64
    with pytest.raises(ValueError, match="stale M70 payload"):
        D.verify(bad, tmp_path, kind="map")
    #: an unknown kind fails loud at stamp time
    with pytest.raises(KeyError):
        D.provenance(tmp_path, kind="bogus")
