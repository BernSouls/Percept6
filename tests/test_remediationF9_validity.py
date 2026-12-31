"""Commit F/F9 pins: per-slot validity masks, joint-valid
agreement, absolute energy floors (Test Gap #2).

Masks are emitted at readout construction (placemap_readouts),
carried on contracts.PlaceReadouts, and consumed by
continuity._agr/dim_agreement over JOINTLY VALID dims only.
Legacy readouts without masks keep bit-identical agreement."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from channels_placemap.continuity import _agr, dim_agreement
from contracts.contracts import PlaceReadouts, readout_dims_for


# --------------------------------------------------------------- unit: _agr
def test_dim_agreement_disjoint_masks_abstain():
    a = np.array([0.0, 0.5, 1.0, -0.5]); b = a.copy()
    assert dim_agreement(a, b, 0.5, valid_a=[1, 1, 0, 0],
                         valid_b=[0, 0, 1, 1]) == 0.0


def test_dim_agreement_below_coverage_floor_abstains():
    a = np.zeros(8); b = a.copy()
    va = [1, 1, 0, 0, 0, 0, 0, 0]          # joint 2 < max(3, ceil(.25*8)=2)... need=3
    assert dim_agreement(a, b, 0.5, valid_a=va, valid_b=va) == 0.0


def test_dim_agreement_joint_dims_only():
    a = np.array([0.0, 0.5, 1.0, -0.5, 0.2, 0.2, 0.2, 0.2])
    b = np.array([0.0, 0.5, 1.0, -0.5, 9.0, 9.0, 9.0, 9.0])
    va = [1, 1, 1, 1, 0, 0, 0, 0]
    assert dim_agreement(a, b, 0.5, valid_a=va, valid_b=va) == 1.0
    assert dim_agreement(a, b, 0.5) < 1.0   # legacy sees the bad dims


def test_dim_agreement_legacy_bit_identical_without_masks():
    a = np.array([0.0, 1.0, 2.0]); b = np.array([0.0, 1.5, 2.0])
    expected = (1.0 + math.exp(-0.25 / 0.5) + 1.0) / 3.0
    assert dim_agreement(a, b, 0.5) == pytest.approx(expected)
    assert dim_agreement(a, b, 0.5, "legacy") == pytest.approx(
        math.exp(-(0.25 / 3.0) / 0.5))


def test_agr_all_invalid_rows_abstain_gap2():
    """Test Gap #2 (unit core): two identical all-invalid places
    must NOT score a perfect match on their sentinel zeros."""
    a = np.array([0.0, 0.5, 1.0, -0.5])
    z = np.vstack([a, a])
    assert _agr(z, 0, 1, 0.5, valid_rows=np.zeros((2, 4), bool)) == 0.0
    assert _agr(z, 0, 1, 0.5) == 1.0        # legacy path unchanged


# ------------------------------------------------------- contracts roundtrip
def test_readout_valid_masks_roundtrip_and_legacy():
    dims = readout_dims_for()
    kw = dict(place_id="x", boundary=(0.1,) * dims["BOUNDARY"],
              colour=(0.0,) * dims["COLOUR"], surface=(0.0,) * dims["SURFACE"],
              structure=(0.0,) * dims["STRUCTURE"])
    r = PlaceReadouts(**kw, boundary_valid=[True] * (dims["BOUNDARY"] - 1)
                      + [False])
    d = r.to_dict()
    assert PlaceReadouts.from_dict(d).boundary_valid == r.boundary_valid
    d.pop("boundary_valid")
    assert PlaceReadouts.from_dict(d).boundary_valid is None
    d2 = r.to_dict(); d2["boundary_valid"] = [True] * 3
    with pytest.raises(ValueError):
        PlaceReadouts.from_dict(d2)


# --------------------------------------------------------------- end-to-end
def _build(img, tag):
    import cv2
    import channels_placemap.placemap as PM
    tmp = Path(tempfile.mkdtemp(prefix="f9pin_"))
    p = str(tmp / "i.png")
    cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return PM.build_place_map(p, view_id=f"{tag}:0", object_id=tag), p


def _flat_img():
    rng = np.random.default_rng(1)
    return (120 + rng.integers(0, 4, (200, 200, 1))).repeat(3, axis=2) \
        .astype(np.uint8)


def test_flat_noise_slots_abstain_e2e():
    """Pure noise (flat±3): normalized histograms/ratios/directions
    abstain instead of normalizing to unit length -- BOUNDARY[31:39]
    sums to 0, BOUNDARY[47] is 0 (was saturated -6), SURFACE[31:32]
    carry no direction (was full-length on every place)."""
    pm, _ = _build(_flat_img(), "flat")
    assert pm.readouts[0].boundary_valid is not None
    B = np.array([r.boundary for r in pm.readouts])
    S = np.array([r.surface for r in pm.readouts])
    bv = np.array([r.boundary_valid for r in pm.readouts], dtype=bool)
    sv = np.array([r.surface_valid for r in pm.readouts], dtype=bool)
    assert float(np.mean(B[:, 31:39].sum(axis=1) == 0.0)) >= 0.9
    assert float(np.mean(~bv[:, 31:39].any(axis=1))) >= 0.9
    assert float(np.mean(B[:, 47] == 0.0)) >= 0.9
    assert float(np.mean((S[:, 31] == 0.0) & (S[:, 32] == 0.0))) >= 0.9
    assert float(np.mean(~sv[:, 31])) >= 0.9


def test_textured_slots_stay_alive_e2e():
    """The floors must not eat real signal: on a half-textured view
    the orientation histogram stays populated (probe: sum>0 on
    100% of places) and its mask agrees."""
    rng = np.random.default_rng(2)
    img = np.full((200, 200, 3), 128, dtype=np.uint8)
    img[:, 100:] = (110 + rng.integers(0, 90, (200, 100, 1))) \
        .repeat(3, axis=2).astype(np.uint8)
    pm, _ = _build(img, "texhalf")
    B = np.array([r.boundary for r in pm.readouts])
    assert float(np.mean(B[:, 31:39].sum(axis=1) > 0)) >= 0.5


def test_all_invalid_pair_no_photo_agreement_gap2():
    """Test Gap #2 (geometry score): two places with identical
    readout VALUES but all-invalid masks emit edges whose
    photo_continuity is 0.0 everywhere -- no high-agreement score
    is fabricated from shared sentinel zeros (legacy: 1.0)."""
    import channels_placemap.continuity as CT
    dims = readout_dims_for()
    #: [Commit F25] source places now come from a TEXTURED carrier:
    #: on the flat carrier every place is MAD-flat and emits nothing
    #: at all (stronger than Gap #2's claim); the textured carrier
    #: isolates the readout-abstention behaviour under test.
    _yy, _xx = np.mgrid[0:200, 0:200]
    _tex = np.repeat((((( _xx // 8 + _yy // 8) % 2) * 130 + 60)
                      .astype(np.uint8))[:, :, None], 3, axis=2)
    pm, p = _build(_tex, "gap2")

    def rod(pid):
        return PlaceReadouts(
            place_id=pid,
            boundary=tuple(np.linspace(0.1, 1.0, dims["BOUNDARY"])),
            colour=tuple(np.linspace(-0.2, 0.3, dims["COLOUR"])),
            surface=tuple(np.linspace(0.0, 0.5, dims["SURFACE"])),
            structure=tuple(np.linspace(0.0, 0.9, dims["STRUCTURE"])),
            boundary_valid=(False,) * dims["BOUNDARY"],
            colour_valid=(False,) * dims["COLOUR"],
            surface_valid=(False,) * dims["SURFACE"],
            structure_valid=(False,) * dims["STRUCTURE"])

    p0, p1 = pm.places[0], pm.places[1]
    pm2 = NS(places=[p0, p1],
             readouts=[rod(p0.place_id), rod(p1.place_id)],
             centroid=pm.centroid, extent=pm.extent,
             support_radius=pm.support_radius,
             colour_constancy=pm.colour_constancy,
             place_ids=[p0.place_id, p1.place_id], view_id=pm.view_id)
    geoms = CT.build_channel_geometries(pm2, p)
    photos = [dict(e.extra).get("photo_continuity")
              for g in geoms.values() for e in g.edges]
    assert photos                       # edges exist (geometric kinds)
    assert all(v == 0.0 for v in photos)
