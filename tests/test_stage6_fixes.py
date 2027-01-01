"""Stage 6 (atoms deep bugs) targeted tests.

1. metric: d_atom+logdet term floored at 0 (kernel saturation +
   unbounded logdet drove d_blend negative for distinct points in
   tight atoms).
2. vocab.assign: penalty spread-ratio clipped to the documented
   MEMBER_SPREAD_RATIO band (unbounded -inf penalty for degenerate
   narrow atoms from stored/hand-built artifacts).
3. Arm D: uncovered fallback on the fitted w_C scale; combiner fit
   on covered rows only (None CONST no longer substituted as 0).
4. build_constellations: records deduped by identity key (pooled
   duplicates no longer anchor duplicate constellations or enter
   their own neighbour sets).
5. model._summary: categorical defining_sig ids excluded from the
   Euclidean/cosine retrieval summary (rel_c only).
6. eval bootstrap: session universe is the UNION of both arms.
7. eval _gather_entries: endpoint ident label accumulated (OR)
   across records sharing a key, not first-record-wins.
8. [Stage6b] linking.propose: keys registered only after the
   min_matches gate (rejected proposals leave group state pure).
9. [Stage6b] constellation_llr: any missing vertex abstains (None);
   the hardcoded -1.0/missing-vertex charge is gone.
10. [Stage6b] provisional seeds: dead strong-branch simplified --
    behaviour pins (strong subset wins; <3 strong falls through to
    the legacy motion last resort).
"""
import dataclasses
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, "scripts")

import learned_atoms.fit_artifacts as FA
import learned_atoms.metric as ME
import learned_atoms.v3_basis as V3
import learned_atoms.vocab as VO
import learned_atoms.constellations as CO
import learned_atoms.model as MO
from similarity_scoring.calibration import LLRCurve

RNG = np.random.default_rng(11)


def blk(form, vec):
    return V3.V3Block(vec=tuple(float(v) for v in vec), valid=True,
                      valid_mask=(True,) * len(vec), dir_valid=True,
                      coherence=0.9, chroma_mean=10.0,
                      basis_version=V3.BASIS_VERSION)


def curve(form, relation):
    return LLRCurve(channel=form, relation=relation,
                    edges=(0.0, 0.25, 0.5, 0.75, 1.0),
                    llr=(-2.0, -0.5, 0.5, 2.0), support=(50,) * 4,
                    chance=0.0, n_same=(100,) * 4, n_cross=(100,) * 4)


def _fit_and_tight_vocab():
    blocks = {f: [blk(f, RNG.normal(0, 0.5, V3.FORM_DIMS[f]))
                  for _ in range(60)] for f in FA.FORMS}
    mean, spread = FA.compute_globals(blocks)
    vocab = VO.fit_hierarchical_vocab(
        blocks, mean, spread, n_coarse=3, fine_per_coarse=2,
        subsample_cap=60)
    # Tighten every atom's spread to 1% of global and set
    # self_disc=1: blended path with sigma << g (logdet << 0).
    tight = {}
    for f, atoms in vocab.atoms_by_form.items():
        g = np.asarray(spread[f], float)
        tight[f] = tuple(
            dataclasses.replace(
                a, member_spread=tuple(0.01 * g),
                view_spread=tuple(0.05 * g), self_disc=1.0)
            for a in atoms)
    vocab = VO.HierarchicalVocab(
        basis_version=vocab.basis_version,
        global_spread={f: tuple(spread[f]) for f in spread},
        atoms_by_form=tight)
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


# --------------------------------------------------------------- 1. metric
def test_d_blend_never_negative_tight_atoms():
    fit, vocab = _fit_and_tight_vocab()
    metric = ME.MixtureMetric(fit, vocab=vocab)
    form = "SURFACE"
    d = V3.FORM_DIMS[form]
    a = blk(form, RNG.normal(0, 0.5, d))
    b = blk(form, RNG.normal(0, 0.5, d))  # distinct point
    r = metric.compare_form(a, b, form, mode=ME.MODE_COARSE,
                            alpha_override=0.9)
    assert r is not None and not r.short_circuit
    assert r.d_blend >= 0.0
    assert r.sim_cal <= 0.5 + 1e-9  # far pair must not read "same"


# ----------------------------------------------------------------- 2. vocab
def test_rank_cost_penalty_clipped_at_documented_ratio():
    d = V3.FORM_DIMS["SURFACE"]
    tight = VO.Atom(atom_id=0, form="SURFACE", level="coarse",
                    parent_id=0, center=(0.0,) * d,
                    member_spread=(1e-6,) * d, view_spread=(1.0,) * d)
    normal = VO.Atom(atom_id=1, form="SURFACE", level="coarse",
                     parent_id=1, center=(0.0,) * d,
                     member_spread=(1.0,) * d, view_spread=(1.0,) * d)
    asg = VO._assign_vec(np.zeros(d), tuple(range(d)), (tight, normal),
                         np.ones(d), "SURFACE", "coarse",
                         tau=1.0, gate=10.0, rank_cap=100.0, topk=2)
    costs = dict(asg.rank_cost)
    lo = VO.MEMBER_SPREAD_RATIO[0]
    # d_mahal == 0 for both (x == centre): cost is the penalty.
    # Clipped floor: mean(2*log(0.25)) = -2.77 (was -27.6 unclipped).
    assert costs[0] >= 2.0 * np.log(lo) - 1e-9
    assert costs[0] < costs[1]  # Occam preference survives the clip


# ------------------------------------------------------------ 3. Arm D
def test_apply_arm_d_fallback_on_fitted_scale():
    c_llrs = {"BOUNDARY": 1.0, "LAYOUT": 3.0}
    w = {"C": 0.8, "CONST": 0.6}
    uncovered = CO.apply_arm_d(c_llrs, 1.0, None, w)
    assert uncovered == pytest.approx(0.8 * (1.0 + 3.0))


def test_fit_arm_d_ignores_uncovered_rows():
    rng = np.random.default_rng(0)
    cwo = list(rng.normal(1.0, 0.5, 100)) + list(rng.normal(-1.0, 0.5, 100))
    const = list(rng.normal(2.0, 0.5, 100)) + list(rng.normal(-2.0, 0.5, 100))
    labels = [True] * 100 + [False] * 100
    w_covered = CO.fit_arm_d_combiner(cwo, const, labels)
    # Appending uncovered (const=None) rows must not move the fit.
    cwo2 = cwo + list(rng.normal(-2.0, 0.5, 200))
    const2 = const + [None] * 200
    labels2 = labels + [True] * 200
    w_mixed = CO.fit_arm_d_combiner(cwo2, const2, labels2)
    assert w_mixed["CONST"] == pytest.approx(w_covered["CONST"])
    assert w_mixed["CONST"] > 0.0


# ------------------------------------------------------- 4. constellations
def _crec(pid, xy):
    return SimpleNamespace(
        session_id="s", frame=0, point_id=pid, xy=xy,
        distinctiveness=1.0,
        top_k_coarse_ids={"SURFACE": (1, 2)},
        defining_sig=(1, 1, 1, 1, 1, 1))


def test_build_constellations_dedupes_records():
    recs = [_crec(0, (0.0, 0.0)), _crec(1, (10.0, 0.0)),
            _crec(2, (0.0, 10.0)), _crec(3, (10.0, 10.0)),
            _crec(0, (0.0, 0.0))]  # duplicate of anchor 0 (pooled)
    consts = CO.build_constellations(recs, form="SURFACE")
    anchor_keys = [c.anchor_key for c in consts]
    # at most one constellation per anchor instance
    assert len(anchor_keys) == len(set(anchor_keys)) == 4
    for c in consts:
        assert len(c.member_keys) == len(set(c.member_keys))


# --------------------------------------------------------------- 5. _summary
def test_summary_excludes_categorical_defining_sig():
    r1 = SimpleNamespace(defining_sig=(999.0,) * 6,
                         rel_c={"BOUNDARY": 1.0})
    r2 = SimpleNamespace(defining_sig=(0.0,) * 6,
                         rel_c={"BOUNDARY": 1.0})
    assert MO.AtomsModel._summary(r1) == MO.AtomsModel._summary(r2)


# ------------------------------------------------------------- 6. bootstrap
def test_boot_universe_is_union_of_arms():
    import eval_learned_atoms as EV
    by_session = {"C_coarse": {"a": 1, "b": 1}, "B_own": {"b": 1, "c": 1}}
    uni = EV._boot_universe(by_session, "C_coarse", "B_own")
    assert sorted(uni) == ["a", "b", "c"]


# ------------------------------------------------------- 7. _gather_entries
class _StubData:
    def forms(self, fr, x, y, r):
        return {f: (f, int(fr), float(x), float(y), float(r))
                for f in FA.FORMS}


def test_gather_entries_ident_or_across_records():
    import eval_learned_atoms as EV
    recs = [
        {"frame_a": 0, "x_a": 1.0, "y_a": 2.0, "frame_b": 1,
         "x_b": 3.0, "y_b": 4.0, "point_id": 7, "radius": 8.0,
         "instance_group": "G1", "use_for_identity": False},
        {"frame_a": 1, "x_a": 3.0, "y_a": 4.0, "frame_b": 2,
         "x_b": 5.0, "y_b": 6.0, "point_id": 7, "radius": 8.0,
         "instance_group": "G1", "use_for_identity": True},
    ]
    sessions = {"s1": (recs, _StubData())}
    entries = EV._gather_entries(sessions, ["s1"], "/nonexistent-dir")
    surf = entries["SURFACE"]
    # shared endpoint (frame 1, pid 7): ident upgraded by record 2.
    shared = [e for e in surf if e[0][1] == 1]
    assert len(shared) == 1
    assert shared[0][1] == "G1" and shared[0][2] is True
    # first endpoint (frame 0) seen only in the non-identity record.
    first = [e for e in surf if e[0][1] == 0]
    assert len(first) == 1 and first[0][2] is False


# ------------------------------------------------- 8. linking (Stage6b)
def test_linking_rejected_proposal_leaves_no_trace():
    import learned_atoms.linking as LI
    store = LI.LinkStore(min_matches=2)
    # only 1 good pair (< min_matches=2): rejected
    lid = store.propose(["a1", "a2"], ["b1", "b2"],
                        [LI.PairMatch("a1", "b1", 1.0)])
    assert lid is None
    assert store.groups() == []
    assert store.group_of("a1") is None
    assert store.group_of("b1") is None
    # a viable proposal still registers + merges
    lid = store.propose(["a1", "a2"], ["b1", "b2"],
                        [LI.PairMatch("a1", "b1", 1.0),
                         LI.PairMatch("a2", "b2", 1.0)])
    assert lid is not None
    assert store.group_of("a1") == frozenset({"a1", "a2", "b1", "b2"})


# ------------------------------------------ 9. constellation LLR (Stage6b)
def test_constellation_llr_any_missing_vertex_abstains():
    ca = SimpleNamespace(side_lens=(1.0, 1.0, 1.0))
    cb = SimpleNamespace(side_lens=(1.0, 1.0, 1.0))
    assert CO.constellation_llr(ca, cb, [2.0, 2.0, 2.0]) == pytest.approx(2.0)
    assert CO.constellation_llr(ca, cb, [2.0, None, 2.0]) is None
    assert CO.constellation_llr(ca, cb, []) is None


# ------------------------------------------- 10. provisional (Stage6b)
def _prov_tracks(motion_enc):
    """Static majority (disp 0, enc 0) + motion rows (disp +5px)."""
    prev, curr, bgv, encs = [], [], [], []
    for i in range(10):  # static rows
        prev.append((100.0 + i, 90.0)); curr.append((100.0 + i, 90.0))
        bgv.append(False); encs.append(0.0)
    pts = []
    for i, e in enumerate(motion_enc):
        p = (10.0 + 10 * i, 20.0)
        prev.append(p); curr.append((p[0] + 5.0, p[1]))
        bgv.append(False); encs.append(e); pts.append(curr[-1])
    enc_map = np.zeros((120, 160))
    for (x, y), e in zip(curr, encs):
        enc_map[int(y), int(x)] = e
    return (np.array(prev), np.array(curr), np.array(bgv)), enc_map, pts


def test_provisional_strong_subset_replaces_motion_set():
    from attention_memory.provisional_seeds import provisional_seed_points
    tracks, enc_map, pts = _prov_tracks([0.9, 0.9, 0.9, 0.5])
    out = provisional_seed_points(tracks, enc_map, 160, 120)
    # enc>0.5 strict: the 0.5 motion point is dropped
    assert [tuple(r) for r in out] == pts[:3]


def test_provisional_few_strong_falls_to_motion_last_resort():
    from attention_memory.provisional_seeds import provisional_seed_points
    tracks, enc_map, pts = _prov_tracks([0.9, 0.9, 0.5, 0.5])
    out = provisional_seed_points(tracks, enc_map, 160, 120)
    # <3 strong: fg/rescue paths also <3 -- legacy motion set wins
    assert [tuple(r) for r in out] == pts
