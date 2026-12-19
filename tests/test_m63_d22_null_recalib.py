"""M63 / D22 -- recalibrate the ALIGNER-NULL profiles the scorer loads (not a per-slot diagnostic).

CORRECTION. The first D22 attempt recalibrated `Topology/m61_r1g_slots.json`, a per-slot
similarity diagnostic. The scorer loads `matching/objective_node_null_m58.json` (places_only)
and `matching/objective_node_null_m58_joined.json` (joined) -- the aligner-null profiles. Those
are what `m58_calibrate_null.py` writes, and they carry `kernel_digest` (M60-C C4) to catch
code-level kernel changes.

D15/D17/D19 changed the kernel (v4.py, base.py, binder.py). The profiles must be re-run with
`m58_calibrate_null.py` on BOTH views (--dense off and on), and the test must verify the
profile's `kernel_digest` matches the CURRENT kernel source -- the exact failure mode C4 was
built to prevent.

This test FAILS on the stale profiles (pre-D15/D17/D19 kernel_digest, stale nulls).
"""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Topology"))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import guard
guard.activate()
sys.path.insert(0, str(ROOT / "work" / "tools"))

PLACES = ROOT / "matching" / "objective_node_null_m58.json"
JOINED = ROOT / "matching" / "objective_node_null_m58_joined.json"


def _kernel_digest_from_source() -> str:
    """Recompute the kernel digest from the current source, exactly as the calibrator does."""
    here = ROOT
    rel = (
        "lenses/derived_common.py",
        "lenses/v2.py",
        "lenses/v4.py",
        "lenses/base.py",
        "orchestration/binder.py",
        "core/registries.py",
        "matching/structural_similarity.py",
    )
    h = hashlib.sha256()
    for r in rel:
        f = here / r
        data = f.read_bytes() if f.exists() else b"<missing>"
        h.update(r.encode())
        h.update(data.replace(b"\r\n", b"\n"))   # [P0-8] parity with hasher
    return h.hexdigest()


def test_places_profile_has_kernel_digest_matching_source():
    """The places_only profile must carry a kernel_digest that matches the current kernel source.

    FAILS on the stale profile: before the recalibration the places_only profile had NO
    kernel_digest field at all.
    """
    d = json.loads(PLACES.read_text())
    assert "kernel_digest" in d, (
        "places_only profile lacks kernel_digest (D22 -- was not recalibrated)")
    assert d["kernel_digest"] == _kernel_digest_from_source(), (
        "places_only kernel_digest is STALE (D22): profile has %s, source has %s"
        % (d["kernel_digest"][:16], _kernel_digest_from_source()[:16]))


def test_joined_profile_kernel_digest_matching_source():
    """The joined profile's kernel_digest must match the current kernel source.

    FAILS on the stale profile: D15 changed v4.py, so the old digest is stale.
    """
    d = json.loads(JOINED.read_text())
    assert "kernel_digest" in d, "joined profile lacks kernel_digest (D22)"
    assert d["kernel_digest"] == _kernel_digest_from_source(), (
        "joined kernel_digest is STALE (D22): profile has %s, source has %s"
        % (d["kernel_digest"][:16], _kernel_digest_from_source()[:16]))


def test_profiles_carry_contour_and_curvecomplex_nulls():
    """Both profiles must carry Contour and CurveComplex nulls (the two classes on record)."""
    for f in (PLACES, JOINED):
        d = json.loads(f.read_text())
        assert "Contour" in d["null_by_lens_class"], "%s missing Contour null (D22)" % f.name
        assert "CurveComplex" in d["null_by_lens_class"], "%s missing CurveComplex null (D22)" % f.name
        #: nulls must be in [0, 1]
        for cls in ("Contour", "CurveComplex"):
            v = d["null_by_lens_class"][cls]
            assert 0.0 <= v <= 1.0, "%s %s null out of range: %r" % (f.name, cls, v)


def test_orientationpol_reported_sparse():
    """OrientationPol is calibrated on 4 samples -- report it as sparse, not a firm null.

    The profile records the sample count; the test asserts it is present and small, so the
    sparsity is visible rather than hidden behind a single number.
    """
    for f in (PLACES, JOINED):
        d = json.loads(f.read_text())
        n = d["samples_by_lens_class"].get("OrientationPol")
        assert n is not None, "%s missing OrientationPol sample count (D22)" % f.name
        assert n <= 10, "OrientationPol should be reported as sparse (n=%d), not a firm null" % n
