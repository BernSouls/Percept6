"""[Learned Atoms Stage 0] live-basis pins.

Stage 0 inspection (2026-12-31): the master prompt's starred dims
are v3-spec numbers; the LIVE v7 basis differs deliberately.
These pins freeze the live values so Stages 1-4 build on measured
dims, never on downgraded spec numbers:

  form                live dim   master-spec   live min   spec min*
  BOUNDARY-full       18         17d           9          9
  BOUNDARY-collapsed  2          2d            1 ([1A.3]) 2*
  COLOUR              8          live v7       3          3*
  SURFACE             12         10d           5          5*
  LAYOUT-pol          35         17d           14         9*
  LAYOUT-ax           18         9d            1 ([1A.3]) 5*
  STRUCTURE           --         24 context    --         --
                      deliberately NOT built (v3_basis.py:67:
                      context-only, never enters an atom)

Phase-E STOPs resolved honestly in WIRING.md Stage 0 section:
BOUNDARY-collapsed STOP stands (coverage/dev-TPR, not flat-patch
collapse: test negatives frac d<1e-3 = 0.0); LAYOUT-ax STOP is a
small-sample artefact (test npos=30; dev TPR 0.599 @1%FPR);
tier_agreement stays report-only (v3_basis.py:879).
"""
import pathlib

import learned_atoms
import learned_atoms.v3_basis as V3

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_basis_version_live_v7():
    assert V3.BASIS_VERSION == "v7"


def test_form_dims_live():
    assert V3.FORM_DIMS == {
        "BOUNDARY-full": 18, "BOUNDARY-collapsed": 2, "COLOUR": 8,
        "SURFACE": 12, "LAYOUT-pol": 35, "LAYOUT-ax": 18,
    }


def test_min_dims_live():
    # [1A.3] collapsed/axial floors lowered to 1 by design (the
    # fallback forms exist to score on reduced dim sets).
    assert V3.MIN_DIMS == {
        "BOUNDARY-full": 9, "BOUNDARY-collapsed": 1, "COLOUR": 3,
        "SURFACE": 5, "LAYOUT-pol": 14, "LAYOUT-ax": 1,
    }


def test_radii_live():
    assert V3.RADII_DIVISORS == (32, 22, 16)


def test_structure_deliberately_absent():
    assert "STRUCTURE" not in V3.FORM_DIMS
    assert "STRUCTURE" not in V3.MIN_DIMS


def test_package_disabled_by_default():
    assert learned_atoms.learned_atoms is False


def test_tier_agreement_exists_report_only():
    # Exists on MultiScaleV3; wiring is a Stage-1 decision, the
    # Phase-E STOP review (WIRING.md Stage 0) keeps it unwired.
    assert callable(getattr(V3.MultiScaleV3, "tier_agreement"))


def test_no_cv2_in_package():
    for p in sorted((ROOT / "learned_atoms").glob("*.py")):
        src = p.read_text(encoding="utf-8")
        assert "import cv2" not in src, p.name
        assert "from cv2" not in src, p.name
