"""[Part 3 / Stage 1] hierarchical vocab + masked mixture metric pins.

The six spec unit tests (spec v11.0 Part 3):
  1. continuity at the alpha threshold (alpha=0 == B within 1e-12;
     forced blended alpha=1e-8 matches the short-circuit);
  2. mask & abstention invariants (masked-dim perturbation
     bit-identical; |V| < min_dims_c -> None; <200-pair curve ->
     None, never 0.0);
  3. low-self_disc wide atom -> alpha ~= 0, E_c ~= raw;
  4. coarse parent_id fallback keeps alpha > 0 when fine atoms
     disagree;
  5. wide atom typical member (d_mahal <= 1, m = 2g) -> u_k >= 0.6
     at tau = 1.0;
  6. monotonicity (fixed-assignment Delta sweep) & NaN safety
     (short-circuit finite with NaN in masked slots).
Plus hygiene: zero OpenCV substring in the package, *mask* kwarg
rejection, basis-version hard reject, instance_group OOF isolation,
vocab spread/identity-weight constraints, two-sided form selection.
"""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

import learned_atoms.fit_artifacts as FA
import learned_atoms.metric as ME
import learned_atoms.v3_basis as V3
import learned_atoms.vocab as VO
from similarity_scoring.calibration import LLRCurve

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(7)


def blk(form, vec, valid=True, valid_mask=None, dir_valid=True,
        polarity_valid=True, chroma=10.0, basis=None):
    vec = tuple(float(v) for v in vec)
    return V3.V3Block(
        vec=vec, valid=bool(valid),
        valid_mask=(tuple(valid_mask) if valid_mask is not None
                    else (True,) * len(vec)),
        dir_valid=bool(dir_valid), polarity_valid=bool(polarity_valid),
        axial_valid=True, coherence=0.9, chroma_mean=float(chroma),
        basis_version=basis or V3.BASIS_VERSION)


def curve(form, relation, llr=(-2.0, -0.5, 0.5, 2.0)):
    return LLRCurve(channel=form, relation=relation,
                    edges=(0.0, 0.25, 0.5, 0.75, 1.0),
                    llr=tuple(llr), support=(50, 50, 50, 50), chance=0.0,
                    n_same=(100, 100, 100, 100),
                    n_cross=(100, 100, 100, 100))


def make_fit(with_blend=True, raw_curve=False):
    curves_raw = {f: (curve(f, FA.RELATION_RAW) if raw_curve else None)
                  for f in FA.FORMS}
    bc = {f: (curve(f, FA.RELATION_BLEND_COARSE) if with_blend else None)
          for f in FA.FORMS}
    bf = {f: (curve(f, FA.RELATION_BLEND_FINE) if with_blend else None)
          for f in FA.FORMS}
    return FA.AtomsFit(
        basis_version=V3.BASIS_VERSION, mode="test",
        global_mean={f: (0.0,) * V3.FORM_DIMS[f] for f in FA.FORMS},
        global_spread={f: (1.0,) * V3.FORM_DIMS[f] for f in FA.FORMS},
        temperature_v3={f: 0.5 for f in FA.FORMS},
        kernel_temperature={f: 1.0 for f in FA.FORMS},
        min_dims=dict(V3.MIN_DIMS), curves_raw=curves_raw,
        curves_blend_coarse=bc, curves_blend_fine=bf)


def atom(form, level, aid, parent, center_val, spread_val, view_val,
         self_disc=0.8):
    d = V3.FORM_DIMS[form]
    return VO.Atom(atom_id=aid, form=form, level=level, parent_id=parent,
                   center=(float(center_val),) * d,
                   member_spread=(float(spread_val),) * d,
                   view_spread=(float(view_val),) * d,
                   self_disc=float(self_disc), identity_weight=1.0,
                   bg_share=0.0, n_support=10)


def surf_vocab(atoms):
    return VO.HierarchicalVocab(
        basis_version=V3.BASIS_VERSION,
        global_spread={f: (1.0,) * V3.FORM_DIMS[f] for f in FA.FORMS},
        atoms_by_form={"SURFACE": tuple(atoms)})


def surf_blocks(n=12):
    return blk("SURFACE", RNG.normal(0, 0.1, 12))


# --------------------------------------------------------------- spec test 1
def test_1_continuity_at_threshold():
    fit = make_fit()
    a = blk("SURFACE", RNG.normal(0, 0.1, 12))
    b = blk("SURFACE", np.asarray(a.vec) + RNG.normal(0, 0.05, 12))
    # alpha = 0 path (no vocab): distance/sim equal B within 1e-12
    m_raw = ME.MixtureMetric(fit, vocab=None)
    r0 = m_raw.compare_form(a, b, "SURFACE", "fine")
    assert r0 is not None and r0.alpha == 0.0 and r0.short_circuit
    d_b = FA.raw_distance(a, b, fit.global_spread["SURFACE"],
                          fit.min_dims["SURFACE"],
                          fit.kernel_temperature["SURFACE"])
    assert abs(r0.d_blend - d_b) <= 1e-12
    assert abs(r0.d_raw - d_b) <= 1e-12
    assert abs(r0.sim_cal - FA.sim_cal(d_b, 0.5)) <= 1e-12
    assert abs(r0.sim_inv - FA.sim_inv(d_b, 0.5)) <= 1e-12
    assert r0.llr == pytest.approx(
        fit.curves_blend_fine["SURFACE"].score(r0.sim_cal), rel=0, abs=0)
    # forced blended branch at alpha = 1e-8 matches short-circuit
    vocab = surf_vocab([
        atom("SURFACE", "coarse", 0, 0, 0.0, 1.0, 1.0),
        atom("SURFACE", "fine", 0, 0, 0.0, 1.0, 1.0)])
    m = ME.MixtureMetric(fit, vocab=vocab)
    r1 = m.compare_form(a, b, "SURFACE", "fine", alpha_override=1e-8)
    assert r1 is not None and not r1.short_circuit
    assert r1.d_atom is not None
    assert abs(r1.alpha - 1e-8) <= 1e-15
    assert abs(r1.d_blend - d_b) < 1e-6


# --------------------------------------------------------------- spec test 2
def test_2_mask_and_abstention_invariants():
    fit = make_fit()
    m = ME.MixtureMetric(fit, vocab=None)
    base = RNG.normal(0, 0.2, 12)
    mask = [True] * 12
    mask[0] = False
    a1 = blk("SURFACE", base, valid_mask=mask)
    b1v = base + RNG.normal(0, 0.05, 12)
    b1 = blk("SURFACE", b1v, valid_mask=mask)
    b2v = b1v.copy()
    b2v[0] = 9999.0                      # perturb a MASKED dim
    b2 = blk("SURFACE", b2v, valid_mask=mask)
    r1 = m.compare_form(a1, b1, "SURFACE", "coarse_only")
    r2 = m.compare_form(a1, b2, "SURFACE", "coarse_only")
    assert r1 == r2                      # bit-identical outputs
    # |V| < min_dims_c (SURFACE min 5) -> None
    few = [False] * 12
    few[1] = few[2] = few[3] = few[4] = True
    a3 = blk("SURFACE", base, valid_mask=few)
    assert m.compare_form(a3, a3, "SURFACE", "coarse_only") is None
    assert m.score_form(a3, a3, "SURFACE") is None
    # < 200-pair curve -> None, never 0.0
    fit_nc = make_fit(with_blend=False)
    m_nc = ME.MixtureMetric(fit_nc, vocab=None)
    r_nc = m_nc.compare_form(a1, b1, "SURFACE", "coarse_only")
    assert r_nc is not None and r_nc.llr is None
    assert m_nc.score_form(a1, b1, "SURFACE", "coarse_only") is None
    fa = {f: blk(f, np.zeros(V3.FORM_DIMS[f])) for f in FA.FORMS}
    assert m_nc.score("SURFACE", fa, fa, "coarse_only") is None
    assert m_nc.score2("SURFACE", fa, fa, "coarse_only") is None
    # curve fitter counts NON-None pairs (199 < 200 abstains)
    objs_p = [("p%d" % i, "p%d" % i) for i in range(300)]
    objs_n = [("n%d" % i, "m%d" % i) for i in range(300)]
    d_p = list(np.linspace(0.01, 0.2, 199)) + [None] * 101
    d_n = list(np.linspace(0.7, 1.5, 300))
    assert FA.fit_blend_form_curve(
        "SURFACE", d_p, objs_p, d_n, objs_n, 0.5, "coarse_only") is None
    d_p2 = list(np.linspace(0.01, 0.2, 300))
    c = FA.fit_blend_form_curve(
        "SURFACE", d_p2, objs_p, d_n, objs_n, 0.5, "coarse_only")
    assert c is not None and c.relation == FA.RELATION_BLEND_COARSE


# --------------------------------------------------------------- spec test 3
def test_3_low_self_disc_wide_atom():
    fit = make_fit(raw_curve=True)
    vocab = surf_vocab([
        atom("SURFACE", "coarse", 0, 0, 0.0, 2.0, 2.0, self_disc=0.0),
        atom("SURFACE", "fine", 0, 0, 0.0, 2.0, 2.0, self_disc=0.0)])
    m = ME.MixtureMetric(fit, vocab=vocab)
    a = blk("SURFACE", np.zeros(12))
    b = blk("SURFACE", RNG.normal(0, 0.3, 12))
    r = m.compare_form(a, b, "SURFACE", "fine")
    assert r is not None and r.alpha < 1e-12 and r.short_circuit
    d_b = FA.raw_distance(a, b, (1.0,) * 12, 5, 1.0)
    # E_c ~= raw: same curve knots over the raw sim_cal
    assert r.llr == pytest.approx(
        fit.curves_raw["SURFACE"].score(FA.sim_cal(d_b, 0.5)),
        rel=0, abs=1e-9)


# --------------------------------------------------------------- spec test 4
def test_4_coarse_parent_fallback():
    fit = make_fit()
    vocab = surf_vocab([
        atom("SURFACE", "coarse", 0, 0, 0.0, 2.0, 2.0, self_disc=0.9),
        atom("SURFACE", "fine", 0, 0, -2.0, 0.5, 0.5, self_disc=0.9),
        atom("SURFACE", "fine", 1, 0, 2.0, 0.5, 0.5, self_disc=0.9)])
    m = ME.MixtureMetric(fit, vocab=vocab)
    a = blk("SURFACE", np.full(12, -2.0))
    b = blk("SURFACE", np.full(12, 2.0))
    r = m.compare_form(a, b, "SURFACE", "fine")
    assert r is not None
    assert r.fine_top_a == 0 and r.fine_top_b == 1      # fine disagree
    assert r.alpha_fine == 0.0                          # no fine overlap
    assert r.alpha_coarse > 0.0                         # shared parent
    assert r.a_coarse > 0.0 and r.alpha > 0.0           # fallback alive
    assert not r.short_circuit and r.d_atom is not None


# --------------------------------------------------------------- spec test 5
def test_5_wide_atom_typical_member():
    vocab = surf_vocab([
        atom("SURFACE", "coarse", 0, 0, 0.0, 2.0, 2.0),
        atom("SURFACE", "fine", 0, 0, 0.0, 2.0, 2.0),
        atom("SURFACE", "fine", 1, 0, 10.0, 1.0, 1.0)])
    x = blk("SURFACE", np.zeros(12))       # exact wide-atom centre
    asg = vocab.assign(x, "SURFACE", "fine", tau=1.0)
    dm = dict(asg.d_mahal)
    assert dm[0] <= 1.0                    # typical member
    assert asg.get(0) >= 0.6


# --------------------------------------------------------------- spec test 6
def test_6_monotonicity_and_nan_safety():
    fit = make_fit()
    vocab = surf_vocab([
        atom("SURFACE", "coarse", 0, 0, 0.0, 1.0, 1.0),
        atom("SURFACE", "fine", 0, 0, 0.0, 1.0, 1.0)])
    m = ME.MixtureMetric(fit, vocab=vocab)
    a = blk("SURFACE", np.zeros(12))
    sims = []
    for delta in np.linspace(0.0, 3.0, 13):
        bv = np.zeros(12)
        bv[3] = float(delta)
        r = m.compare_form(a, blk("SURFACE", bv), "SURFACE", "fine")
        assert r is not None
        sims.append(r.sim_cal)
    assert all(b2 < a2 for a2, b2 in zip(sims, sims[1:]))  # strict decr.
    # NaN in masked/unused slots: short-circuit stays finite
    mask = [True] * 12
    mask[0] = False
    an = blk("SURFACE", [float("nan")] + [0.0] * 11, valid_mask=mask)
    bn = blk("SURFACE", [float("nan")] + [0.1] * 11, valid_mask=mask)
    m0 = ME.MixtureMetric(fit, vocab=None)
    r = m0.compare_form(an, bn, "SURFACE", "fine")
    assert r is not None and r.short_circuit
    for v in (r.d_raw, r.d_blend, r.sim_inv, r.sim_cal):
        assert math.isfinite(v)
    assert r.llr is not None and math.isfinite(r.llr)


# ------------------------------------------------------------------ hygiene
def test_zero_cv2_in_atoms_package():
    for p in sorted((ROOT / "learned_atoms").glob("*.py")):
        assert "cv2" not in p.read_text(), p


def test_mask_kwargs_rejected_and_basis_hard_reject():
    fit = make_fit()
    m = ME.MixtureMetric(fit, vocab=None)
    a = surf_blocks()
    with pytest.raises(ValueError):
        m.compare_form(a, a, "SURFACE", "fine", mask=True)
    with pytest.raises(ValueError):
        FA.fit_blend_form_curve("SURFACE", [], [], [], [], 0.5, "fine",
                                fg_mask=1)
    bad = blk("SURFACE", np.zeros(12), basis="v0")
    with pytest.raises(ValueError):
        m.compare_form(bad, a, "SURFACE", "fine")
    vocab = surf_vocab([
        atom("SURFACE", "coarse", 0, 0, 0.0, 1.0, 1.0),
        atom("SURFACE", "fine", 0, 0, 0.0, 1.0, 1.0)])
    with pytest.raises(ValueError):
        vocab.assign(bad, "SURFACE", "fine")
    with pytest.raises(ValueError):
        VO.HierarchicalVocab(
            basis_version=V3.BASIS_VERSION,
            global_spread={f: (1.0,) * V3.FORM_DIMS[f] for f in FA.FORMS},
            atoms_by_form={"SURFACE": (
                atom("SURFACE", "coarse", 0, 0, 0.0, 1.0, 1.0),)},
        ).assign(a, "SURFACE", "fine", mask=True)
    # atom carrying a foreign basis hard-rejects inside the vocab
    foreign = VO.Atom(atom_id=0, form="SURFACE", level="coarse",
                      parent_id=0, center=(0.0,) * 12,
                      member_spread=(1.0,) * 12, view_spread=(1.0,) * 12,
                      basis_version="v0")
    with pytest.raises(ValueError):
        VO.HierarchicalVocab(
            basis_version=V3.BASIS_VERSION,
            global_spread={f: (1.0,) * V3.FORM_DIMS[f] for f in FA.FORMS},
            atoms_by_form={"SURFACE": (foreign,)})


def test_instance_group_oof_isolation():
    fold_of = VO.crossfit_fold_of_group(["g2", "g1", "g4", "g3", None], K=2)
    assert fold_of == {"g1": 0, "g2": 1, "g3": 0, "g4": 1}
    assert VO.pair_oof_fold("g1", "g3", fold_of) == 0     # both in fold 0
    assert VO.pair_oof_fold("g1", "g2", fold_of) is None  # straddles folds
    assert VO.pair_oof_fold("g1", None, fold_of) is None  # unlabelled
    assert VO.pair_oof_fold(None, "g2", fold_of) is None
    assert VO.pair_oof_fold("g1", "gx", fold_of) is None  # unknown group


def test_two_sided_form_selection():
    fit = make_fit()
    m = ME.MixtureMetric(fit, vocab=None)
    fa = {f: blk(f, np.zeros(V3.FORM_DIMS[f])) for f in FA.FORMS}
    fb = {f: blk(f, np.zeros(V3.FORM_DIMS[f])) for f in FA.FORMS}
    fa["BOUNDARY-full"] = blk("BOUNDARY-full", np.zeros(18),
                              dir_valid=False)
    r = m.compare("BOUNDARY", fa, fb, "coarse_only")
    assert r is not None and r.form == "BOUNDARY-collapsed"
    fa2 = {f: blk(f, np.zeros(V3.FORM_DIMS[f])) for f in FA.FORMS}
    fa2["LAYOUT-pol"] = blk("LAYOUT-pol", np.zeros(35),
                            polarity_valid=False)
    r2 = m.compare("LAYOUT", fa2, fb, "coarse_only")
    assert r2 is not None and r2.form == "LAYOUT-ax"


def test_vocab_fit_constraints_and_carried_exclusion():
    blocks = [blk("SURFACE", RNG.normal(0, 0.5, 12)) for _ in range(40)]
    blocks += [blk("SURFACE", np.full(12, 100.0)) for _ in range(5)]
    ident = [True] * 40 + [True] * 5
    carr = [False] * 40 + [True] * 5
    zeros = {"SURFACE": (0.0,) * 12}
    v = VO.fit_hierarchical_vocab(
        {"SURFACE": blocks}, zeros, {"SURFACE": (1.0,) * 12},
        identity_by_form={"SURFACE": ident},
        carried_by_form={"SURFACE": carr},
        n_coarse=3, fine_per_coarse=2, subsample_cap=45)
    atoms = v.atoms("SURFACE")
    assert atoms
    for a in atoms:
        assert all(0.25 <= s <= 2.0 for s in a.member_spread)
        assert all(0.5 <= s <= 2.0 for s in a.view_spread)
        assert 0.0 <= a.identity_weight <= 4.0
        assert max(abs(c) for c in a.center) < 20.0   # carried excluded
    assert sum(a.n_support for a in v.coarse_atoms("SURFACE")) == 40
    w = [a.identity_weight for a in v.fine_atoms("SURFACE")]
    assert w and abs(float(np.mean(w)) - 1.0) < 1e-9
    # unlabelled-only fit: no fabricated identity_weight = 1.0
    v2 = VO.fit_hierarchical_vocab(
        {"SURFACE": blocks[:20]}, zeros, {"SURFACE": (1.0,) * 12},
        identity_by_form={"SURFACE": [False] * 20},
        n_coarse=2, fine_per_coarse=2, subsample_cap=20)
    assert all(a.identity_weight == 0.0 for a in v2.atoms("SURFACE"))


def test_vocab_and_fit_roundtrip(tmp_path):
    fit = make_fit()
    vocab = surf_vocab([
        atom("SURFACE", "coarse", 0, 0, 0.0, 1.0, 1.0),
        atom("SURFACE", "fine", 0, 0, 0.0, 1.0, 1.0)])
    p = tmp_path / "vocab.json"
    vocab.save(p)
    back = VO.HierarchicalVocab.load(p)
    assert back.to_dict() == vocab.to_dict()
    fit2 = FA.AtomsFit(
        basis_version=fit.basis_version, mode=fit.mode,
        global_mean=fit.global_mean, global_spread=fit.global_spread,
        temperature_v3=fit.temperature_v3,
        kernel_temperature=fit.kernel_temperature,
        min_dims=fit.min_dims, curves_raw=fit.curves_raw,
        curves_blend_coarse=fit.curves_blend_coarse,
        curves_blend_fine=fit.curves_blend_fine,
        vocab=vocab.to_dict())
    q = tmp_path / "fit.json"
    fit2.save(q)
    loaded = FA.AtomsFit.load(q)
    assert loaded.curves_blend_fine["SURFACE"] is not None
    assert loaded.curves_blend_fine["SURFACE"].llr == \
        fit.curves_blend_fine["SURFACE"].llr
    assert loaded.vocab == vocab.to_dict()


def _clip(path, seed):
    import cv2
    rng = np.random.default_rng(seed)
    w, h = 64, 48
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    base = (rng.random((h, w)) * 60 + 90).astype(np.float64)
    blob = np.exp(-((xx - 32) ** 2 + (yy - 24) ** 2) / (2 * 9.0 ** 2)) * 120
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                         10.0, (w, h), isColor=False)
    assert vw.isOpened()
    for t in range(3):
        vw.write(np.clip(base + blob * (0.7 + 0.15 * t) + t * 3.0, 0, 255)
                 .astype(np.uint8))
    vw.release()


def _pairs(path, stem, group):
    recs = []
    for pid, x in enumerate((14.0, 32.0, 50.0)):
        recs.append(dict(
            session_id=stem, instance_group=group, point_id=pid,
            frame_a=0, frame_b=2, x_a=x, y_a=24.0, x_b=x + 1.0, y_b=24.0,
            radius=6.0, is_grid=False, kind="track",
            channels=["BOUNDARY", "COLOUR"], step_fb_err=0.1,
            affine_keyframe_fb_err=0.2, geometric_change=False,
            photometric_change=True, photo_delta=0.05,
            use_for_identity=True, use_for_view_spread=False))
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return recs


def test_crossfit_two_groups_and_c0_underpowered_label(tmp_path):
    """Two FIT groups: whole-group folds {gA:0, gB:1}; tiny pair
    counts keep blend curves abstained (None, never 0.0) and the
    1-group dev gate reports UNDERPOWERED/EXPLORATORY, never PASS."""
    spec = importlib.util.spec_from_file_location(
        "build_atoms_fit", ROOT / "scripts" / "build_atoms_fit.py")
    BAF = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(BAF)
    videos = {}
    for stem, group, seed in (("clipA", "gA", 1), ("clipB", "gB", 2),
                              ("clipC", "gC", 3)):
        vp = tmp_path / ("%s.mp4" % stem)
        _clip(vp, seed)
        _pairs(tmp_path / ("%s_pairs.jsonl" % stem), stem, group)
        videos[stem] = str(vp)
    out = tmp_path / "atoms_fit_full.json"
    report_path = tmp_path / "report.json"
    artifact = BAF.build(
        str(tmp_path), videos, smoke=[], seed=0, out_path=str(out),
        split_overrides=["clipA=fit", "clipB=fit", "clipC=dev"],
        full=True, report_path=str(report_path))
    assert artifact.vocab is not None
    assert all(artifact.curves_blend_coarse[f] is None for f in FA.FORMS)
    assert all(artifact.curves_blend_fine[f] is None for f in FA.FORMS)
    report = json.loads(report_path.read_text())
    diag = report["blend_diagnostics"]
    assert diag["folds"] == {"gA": 0, "gB": 1}
    assert diag["blend_counts"]["SURFACE/coarse_only"]["fitted"] is False
    label = report["c0_gate"]["label"]
    assert label.startswith("UNDERPOWERED/EXPLORATORY")
    assert "n_dev_groups=1" in label
    loaded = FA.AtomsFit.load(str(out))
    assert loaded.vocab is not None
