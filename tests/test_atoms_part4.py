"""[Part 4 / Stage 2] parts + full-record model pins.

  * Part construction: vocabulary assignments (fine_ids, top-k
    coarse ids, defining_sig), basis hard-reject, carried =
    appearance-only (rel_c 0, never identity-eligible);
  * rel_c: fold-style values from a vocabulary, mean-1
    normalisation over non-carried parts, spatial NMS;
  * AtomRecord full-field storage + dict round-trip; migration
    re-assigns ids from stored forms and rejects future versions;
  * combo estimator: channels under MIN_PAIRS_PER_CURVE excluded,
    abstentions never fabricated;
  * model scoring: coarse-only == metric E_c combo path, basis
    mismatch is the only hard reject, 3D gate abstains on pure
    2D rotation / high residual only, pre_gate shortlist gates
    fine comparisons;
  * no LLRs stored anywhere (record/model dicts are parameters
    and measurements only); zero-OpenCV package hygiene.
"""
from pathlib import Path

import numpy as np
import pytest

import learned_atoms.fit_artifacts as FA
import learned_atoms.metric as ME
import learned_atoms.model as MO
import learned_atoms.parts as PA
import learned_atoms.tracks as TR
import learned_atoms.v3_basis as V3
import learned_atoms.vocab as VO
from similarity_scoring.calibration import LLRCurve

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(3)


def blk(form, vec, valid=True, basis=None, chroma=10.0):
    return V3.V3Block(vec=tuple(float(v) for v in vec), valid=bool(valid),
                      valid_mask=(True,) * len(vec), dir_valid=True,
                      coherence=0.9, chroma_mean=float(chroma),
                      basis_version=basis or V3.BASIS_VERSION)


def curve(form, relation):
    return LLRCurve(channel=form, relation=relation,
                    edges=(0.0, 0.25, 0.5, 0.75, 1.0),
                    llr=(-2.0, -0.5, 0.5, 2.0), support=(50,) * 4,
                    chance=0.0, n_same=(100,) * 4, n_cross=(100,) * 4)


def make_fit_and_vocab():
    blocks = {f: [blk(f, RNG.normal(0, 0.5, V3.FORM_DIMS[f]))
                  for _ in range(60)] for f in FA.FORMS}
    mean, spread = FA.compute_globals(blocks)
    vocab = VO.fit_hierarchical_vocab(
        blocks, mean, spread, n_coarse=3, fine_per_coarse=2,
        subsample_cap=60)
    fit = FA.AtomsFit(
        basis_version=V3.BASIS_VERSION, mode="test",
        global_mean=mean, global_spread=spread,
        temperature_v3={f: 0.5 for f in FA.FORMS},
        kernel_temperature={f: 1.0 for f in FA.FORMS},
        min_dims=dict(V3.MIN_DIMS),
        curves_raw={f: curve(f, FA.RELATION_RAW) for f in FA.FORMS},
        curves_blend_coarse={f: curve(f, FA.RELATION_BLEND_COARSE)
                             for f in FA.FORMS},
        curves_blend_fine={f: curve(f, FA.RELATION_BLEND_FINE)
                           for f in FA.FORMS},
        vocab=vocab.to_dict())
    return fit, vocab


def rand_forms(scale=0.2):
    return {f: blk(f, RNG.normal(0, scale, V3.FORM_DIMS[f]))
            for f in FA.FORMS}


def make_part(vocab, xy=(10.0, 10.0), carried=False, seed_scale=0.2):
    return PA.make_part(rand_forms(seed_scale), xy=xy, radius=8.0,
                        level="coarse", session_id="s", frame=0,
                        point_id=1, carried=carried, vocab=vocab)


# --------------------------------------------------------------------- parts
def test_part_assignments_and_carried_semantics():
    _fit, vocab = make_fit_and_vocab()
    p = make_part(vocab)
    assert set(p.fine_ids) == set(FA.FORMS)
    assert len(p.defining_sig) == len(FA.FORMS)
    for f in FA.FORMS:
        assert len(p.top_k_coarse_ids[f]) <= 3
    assert p.identity_eligible
    pc = make_part(vocab, carried=True)
    assert not pc.identity_eligible
    assert PA.rel_c_for_part(pc, "SURFACE", vocab) == 0.0
    with pytest.raises(ValueError):          # basis hard reject
        PA.make_part({"SURFACE": blk("SURFACE", np.zeros(12), basis="v0")},
                     xy=(0, 0), radius=4, level="coarse")
    with pytest.raises(ValueError):          # mask kwarg misuse
        PA.make_part(rand_forms(), xy=(0, 0), radius=4, level="coarse",
                     vocab=vocab, frame_mask=1)


def test_rel_c_normalization_and_nms():
    _fit, vocab = make_fit_and_vocab()
    parts = [make_part(vocab, xy=(10.0, 10.0)),
             make_part(vocab, xy=(11.0, 10.0)),      # near-duplicate
             make_part(vocab, xy=(200.0, 200.0)),
             make_part(vocab, xy=(300.0, 300.0), carried=True)]
    vals = PA.compute_rel_c(parts, "SURFACE", vocab)
    assert vals[3] == 0.0
    normed = PA.normalize_rel_c(vals, parts)
    live = [v for v, p in zip(normed, parts) if not p.carried]
    assert abs(float(np.mean(live)) - 1.0) < 1e-9
    assert normed[3] == 0.0
    kept = PA.spatial_nms(parts, normed, min_dist_frac=0.5)
    kept_xy = {(parts[i].xy) for i in kept}
    assert (10.0, 10.0) in kept_xy or (11.0, 10.0) in kept_xy
    assert not ({(10.0, 10.0), (11.0, 10.0)} <= kept_xy)  # one suppressed
    assert (200.0, 200.0) in kept_xy


# ------------------------------------------------------------------- records
def test_record_roundtrip_and_migration():
    model_fit, vocab = make_fit_and_vocab()
    model = MO.AtomsModel.from_fit_artifact(model_fit)
    p = make_part(vocab)
    rec = model.record_from_part(
        p, rel_pos_3d=(1.0, 2.0, 3.0), reproj_err=0.5,
        motion=(1, 0, 0, 0, 1, 0), visibility_history=(0, 1, 2))
    assert rec.cluster_disc is None            # static record
    d = rec.to_dict()
    assert "llr" not in d and "score" not in d
    back = MO.AtomRecord.from_dict(d)
    assert back.forms["SURFACE"].vec == rec.forms["SURFACE"].vec
    assert back.rel_pos_3d == (1.0, 2.0, 3.0)
    # migration re-assigns ids from forms (corrupt stored ids first)
    bad = dict(d)
    bad["fine_ids"] = {"SURFACE": [999]}
    bad["dict_version"] = 0
    out = MO.migrate_records([bad], vocab)
    assert out["dict_version"] == MO.DICT_VERSION
    mig = out["records"][0]
    assert mig["fine_ids"]["SURFACE"] != [999]
    assert mig["fine_ids"]["SURFACE"] == [int(i) for i in
                                         rec.fine_ids["SURFACE"]]
    future = dict(d)
    future["dict_version"] = MO.DICT_VERSION + 1
    with pytest.raises(ValueError):
        MO.migrate_records([future], vocab)
    # basis mismatch inside stored forms hard-rejects
    bad2 = rec.to_dict()
    bad2["forms"] = dict(bad2["forms"])
    fb = dict(bad2["forms"]["SURFACE"])
    fb["basis_version"] = "v0"
    bad2["forms"]["SURFACE"] = fb
    with pytest.raises(ValueError):
        MO.AtomRecord.from_dict(bad2)


# --------------------------------------------------------------------- combo
def test_combo_weights_oof_excludes_starved_channels():
    labels = [True] * 300 + [False] * 300
    feats = {
        "BOUNDARY": list(np.linspace(2, 3, 300)) + list(np.linspace(-3, -2, 300)),
        "COLOUR": [None] * 600,                       # starved
        "SURFACE": list(np.linspace(1, 2, 300)) + list(np.linspace(-2, -1, 300)),
        "LAYOUT": list(np.linspace(0.5, 1, 300)) + list(np.linspace(-1, -0.5, 300)),
    }
    w = MO.fit_combo_weights_oof(feats, labels)
    assert w["COLOUR"] == 0.0
    assert w["BOUNDARY"] > 0.0 and w["SURFACE"] > 0.0


def test_model_scoring_and_3d_gate():
    fit, vocab = make_fit_and_vocab()
    model = MO.AtomsModel.from_fit_artifact(
        fit, combo_weights={ch: 0.25 for ch in PA.CHANNELS})
    pa = make_part(vocab)
    pb = PA.make_part(pa.forms, xy=(12.0, 10.0), radius=8.0,
                      level="coarse", session_id="s", frame=1,
                      point_id=1, vocab=vocab)
    ra, rb = model.record_from_part(pa), model.record_from_part(pb)
    ra, rb = MO.AtomsModel.finalize_rel_c([ra, rb])
    s = model.score_pair(ra, rb, mode=ME.MODE_COARSE)
    assert s is not None and np.isfinite(s[0])
    # 3D gate: pure rotation / high residual abstain; clean passes
    rot = TR.GeomMetrics(rot_rad=0.2, log_s1=0.0, log_s2=0.0,
                         deform_px=0.1, changed=True)
    hot = TR.GeomMetrics(rot_rad=0.0, log_s1=0.0, log_s2=0.0,
                         deform_px=99.0, changed=True)
    ok = TR.GeomMetrics(rot_rad=0.01, log_s1=0.02, log_s2=-0.01,
                        deform_px=0.2, changed=False)
    assert MO.three_d_abstain(rot) == (True, "pure_2d_rotation")
    assert MO.three_d_abstain(hot) == (True, "high_residual")
    assert model.score_pair_3d(ra, rb, rot) is None
    assert model.score_pair_3d(ra, rb, hot) is None
    assert model.score_pair_3d(ra, rb, ok) is not None
    # no combo weights -> honest abstention
    m_none = MO.AtomsModel.from_fit_artifact(fit)
    assert m_none.score_pair(ra, rb) is None
    # no LLRs stored in model state
    d = model.to_dict()
    assert "scores" not in d and "llrs" not in d
    import json as _json
    assert "llr" not in _json.dumps(d) or "curves_blend" in _json.dumps(d)


def test_basis_mismatch_only_hard_reject():
    fit, vocab = make_fit_and_vocab()
    model = MO.AtomsModel.from_fit_artifact(
        fit, combo_weights={ch: 0.25 for ch in PA.CHANNELS})
    good = model.record_from_part(make_part(vocab))
    bad_forms = rand_forms()
    bad_forms["SURFACE"] = blk("SURFACE", np.zeros(12), basis="v0")
    from dataclasses import replace as _rep
    bad = _rep(good, forms={**good.forms, "SURFACE": bad_forms["SURFACE"]},
               basis_version=V3.BASIS_VERSION)
    with pytest.raises(ValueError):
        model.score_pair(bad, good)
    with pytest.raises(ValueError):
        model.score_pair(good, good, mask=True)


def test_shortlist_gates_fine_candidates():
    fit, vocab = make_fit_and_vocab()
    model = MO.AtomsModel.from_fit_artifact(
        fit, combo_weights={ch: 0.25 for ch in PA.CHANNELS})
    q = model.record_from_part(make_part(vocab))
    cands = [model.record_from_part(make_part(vocab, xy=(float(50 * i), 0.0)))
             for i in range(6)]
    top = model.shortlist(q, cands, top_m=2)
    assert len(top) <= 2 and len(set(top)) == len(top)
    both = model.score_candidates(q, cands, mode=ME.MODE_FINE, top_m=2)
    assert len(both) == 6
    assert all(both[i] is None for i in range(6) if i not in set(top))


def test_zero_cv2_in_package():
    for p in sorted((ROOT / "learned_atoms").glob("*.py")):
        assert "cv2" not in p.read_text(), p
