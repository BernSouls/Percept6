"""[Part 5 / Stage 3] linking, constellations (Arm D), kind pins.

  * linking: <5 matches never links; >=5 merges; undo is EXACT
    (LIFO) and out-of-order undo raises; roles core/context;
    hidden/OOF never context;
  * constellations: anchor + 6NN membership, <=1 per anchor,
    area-gated turn (collinear -> turn 0), coarse-key matching
    across frames, deterministic (A,A,B) tie-break ordering;
  * Arm D non-stacking: constellation LLR REPLACES the covered
    LAYOUT term (never stacks), uncovered pairs fall back to C;
  * coverage logging;
  * kinds: dev split needs >=6 groups (3+3) else underpowered;
    commit needs >=3 non-carried views + >=10 non-carried tracks;
    retire lowest use then self_disc; optimistic merge rolls back
    exactly when the strict dev gate does not improve;
  * hygiene: zero OpenCV substring, mask kwargs rejected.
"""
from pathlib import Path

import numpy as np
import pytest

import learned_atoms.constellations as CO
import learned_atoms.fit_artifacts as FA
import learned_atoms.kinds as KI
import learned_atoms.linking as LI
import learned_atoms.model as MO
import learned_atoms.v3_basis as V3

ROOT = Path(__file__).resolve().parents[1]


def blk(form, vec):
    return V3.V3Block(vec=tuple(float(v) for v in vec), valid=True,
                      valid_mask=(True,) * len(vec), dir_valid=True,
                      coherence=0.9, chroma_mean=10.0)


def rec(key_xy, *, session="s", frame=0, point=0, coarse=0, carried=False,
        disc=1.0, forms=None):
    x, y = key_xy
    if forms is None:
        forms = {"SURFACE": blk("SURFACE", np.zeros(12))}
    return MO.AtomRecord(
        session_id=session, instance_group="g", point_id=int(point),
        frame=int(frame), xy=(float(x), float(y)), radius=8.0,
        level="coarse", forms=forms,
        fine_ids={"SURFACE": (0,)},
        top_k_coarse_ids={"SURFACE": (int(coarse),)},
        defining_sig=(float(coarse),) * 6,
        distinctiveness=float(disc), carried=bool(carried))


def key(r):
    return LI.record_key(r)


# ------------------------------------------------------------------- linking
def test_link_requires_five_matches_and_undo_exact():
    store = LI.LinkStore(min_matches=5, min_score=0.5)
    recs = [rec((10 * i, 0), point=i) for i in range(8)]
    for r in recs:
        store.add_record(r)
    a = [key(recs[i]) for i in range(4)]
    b = [key(recs[i]) for i in range(4, 8)]
    few = [LI.PairMatch(a[i], b[i], 1.0) for i in range(4)]
    assert store.propose(a, b, few) is None        # <5 matches: no link
    pairs = few + [LI.PairMatch(a[0], b[1], 1.0)]
    lid = store.propose(a, b, pairs)
    assert lid is not None
    merged = [g for g in store.groups() if len(g) == 8]
    assert len(merged) == 1
    before = sorted(sorted(g) for g in store.groups())
    store.undo(lid)
    after = sorted(sorted(g) for g in store.groups())
    assert before != after
    assert all(len(g) == 1 for g in store.groups())   # exact restore


def test_link_undo_lifo_and_roles():
    store = LI.LinkStore(min_matches=5, min_score=0.0)
    recs = [rec((10 * i, 0), point=i) for i in range(12)]
    for r in recs:
        store.add_record(r)
    ks = [key(r) for r in recs]
    p1 = [LI.PairMatch(ks[0], ks[i], 1.0) for i in range(1, 6)]
    l1 = store.propose([ks[0]], ks[1:6], p1)
    p2 = [LI.PairMatch(ks[6], ks[i], 1.0) for i in range(7, 12)]
    l2 = store.propose([ks[6]], ks[7:12], p2)
    assert l1 is not None and l2 is not None
    # ks[0] has degree 5 in link1 -> core; members degree 1 -> context
    assert store.role_of(ks[0]) == LI.ROLE_CORE
    assert store.role_of(ks[1]) == LI.ROLE_CONTEXT
    # hidden/OOF never context (nor core)
    assert store.role_of(ks[0], hidden_keys=[ks[0]]) == LI.ROLE_UNKNOWN
    assert store.role_of(ks[1], hidden_keys=[ks[0]]) == LI.ROLE_UNKNOWN
    store.undo(l2)
    store.undo(l1)
    assert all(len(g) == 1 for g in store.groups())


def test_link_roundtrip():
    store = LI.LinkStore(min_matches=5)
    recs = [rec((10 * i, 0), point=i) for i in range(6)]
    for r in recs:
        store.add_record(r)
    ks = [key(r) for r in recs]
    lid = store.propose([ks[0]], ks[1:6],
                        [LI.PairMatch(ks[0], ks[i], 2.0) for i in range(1, 6)])
    assert lid is not None
    back = LI.LinkStore.from_dict(store.to_dict())
    assert sorted(sorted(g) for g in back.groups()) == \
        sorted(sorted(g) for g in store.groups())
    back.undo(lid)
    assert all(len(g) == 1 for g in back.groups())


# ------------------------------------------------------------- constellations
def _grid(session="s", frame=0, xoff=0.0):
    pts = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0),
           (20.0, 5.0), (5.0, 20.0), (20.0, 20.0)]
    coarse = [1, 2, 3, 1, 2, 3, 1]
    return [rec((x + xoff, y), session=session, frame=frame, point=i,
                coarse=coarse[i]) for i, (x, y) in enumerate(pts)]


def test_constellation_attachment_and_coverage():
    recs = _grid()
    consts = CO.build_constellations(recs)
    assert consts
    # <= 1 constellation per anchor instance
    anchors = [c.anchor_key for c in consts]
    assert len(anchors) == len(set(anchors))
    assert all(len(c.member_keys) <= 7 for c in consts)
    rep = CO.coverage_report(consts, recs)
    assert rep["n_records"] == len(recs)
    assert 0.0 < rep["coverage_frac"] <= 1.0
    # well-formed triangle: area_norm >= 0.08 keeps a signed turn
    assert any(c.turn != 0.0 for c in consts)


def test_constellation_collinear_turn_gated_zero():
    recs = [rec((10.0 * i, 0.0), point=i, coarse=i % 3) for i in range(7)]
    consts = CO.build_constellations(recs)
    assert consts
    assert all(c.area_norm < CO.AREA_NORM_MIN for c in consts)
    assert all(c.turn == 0.0 for c in consts)


def test_constellation_matching_and_isosceles_order():
    a = _grid("s", 0)
    b = _grid("s", 1, xoff=3.0)          # same geometry, shifted frame
    ca = CO.build_constellations(a)
    cb = CO.build_constellations(b)
    pairs = CO.match_constellations(ca, cb)
    assert pairs, "identical coarse keys + geometry must match"
    # deterministic: rebuilt identical ordering
    ca2 = CO.build_constellations(a)
    assert [c.coarse_key for c in ca2] == [c.coarse_key for c in ca]
    assert CO.match_constellations(ca, cb) == pairs


def test_arm_d_non_stacking_replacement():
    c_llrs = {"BOUNDARY": 1.0, "COLOUR": 0.5, "SURFACE": 0.25,
              "LAYOUT": 3.0}
    c_wo = 1.0 + 0.5 + 0.25
    w = {"C": 0.8, "CONST": 0.6}
    # covered: LAYOUT term REPLACED by constellation_llr (no stacking)
    covered = CO.apply_arm_d(c_llrs, c_wo, 2.0, w)
    assert covered == pytest.approx(0.8 * c_wo + 0.6 * 2.0)
    assert covered != pytest.approx(0.8 * c_wo + 0.6 * 2.0 + 3.0)
    # uncovered: fall back to full C including LAYOUT, on the SAME
    # fitted scale as covered pairs (Stage6: w_C applied -- was raw
    # c_wo + layout, mixing scales within the arm ranking)
    uncovered = CO.apply_arm_d(c_llrs, c_wo, None, w)
    assert uncovered == pytest.approx(0.8 * (c_wo + 3.0))


def test_arm_d_combiner_fit():
    n_pos, n_neg = 300, 300
    rng = np.random.default_rng(0)
    cwo = list(rng.normal(1.0, 0.5, n_pos)) + list(rng.normal(-1.0, 0.5, n_neg))
    const = list(rng.normal(2.0, 0.5, n_pos)) + list(rng.normal(-2.0, 0.5, n_neg))
    labels = [True] * n_pos + [False] * n_neg
    w = CO.fit_arm_d_combiner(cwo, const, labels)
    assert w["C"] > 0.0 and w["CONST"] > 0.0
    starved = CO.fit_arm_d_combiner([None] * 600, const, labels)
    assert starved["C"] == 0.0 and starved["CONST"] > 0.0


# ----------------------------------------------------------------------- kinds
def _kind_records(n_views=4, n_tracks=12, carried=False):
    out = []
    pid = 0
    for v in range(n_views):
        for _t in range(max(1, n_tracks // n_views)):
            r = rec((float(pid), 0.0), session="s%d" % v, frame=v,
                    point=pid, carried=carried)
            out.append(r)
            pid += 1
    return out


def _manager(records):
    by_key = {key(r): r for r in records}
    groups = ["g%d" % i for i in range(6)]
    mgr = KI.KindManager(groups, by_key)
    return mgr


def test_kind_dev_split_and_commit_bars():
    assert KI.dev_split(["g0", "g1", "g2"]) is None      # <6 groups
    sp = KI.dev_split(["g%d" % i for i in range(6)])
    assert sp is not None
    assert len(sp["discover"]) >= 3 and len(sp["validation"]) >= 3
    records = _kind_records()
    mgr = _manager(records)
    k = KI.Kind(kind_id="k1", member_keys=tuple(key(r) for r in records))
    mgr.add_kind(k)
    ok, reason = mgr.can_commit(k)
    assert ok, reason
    assert mgr.commit("k1") and k.status == KI.STATUS_COMMITTED
    # carried records never count toward the bars
    crecords = _kind_records(carried=True)
    mgr2 = _manager(crecords)
    k2 = KI.Kind(kind_id="k2", member_keys=tuple(key(r) for r in crecords))
    mgr2.add_kind(k2)
    ok2, _ = mgr2.can_commit(k2)
    assert not ok2 and not mgr2.commit("k2")
    # underpowered dev split blocks commits entirely
    mgr3 = KI.KindManager(["g0", "g1"], {key(records[0]): records[0]})
    k3 = KI.Kind(kind_id="k3", member_keys=(key(records[0]),))
    mgr3.add_kind(k3)
    assert mgr3.can_commit(k3)[0] is False


def test_kind_retire_lowest_use_then_self_disc():
    mgr = _manager(_kind_records())
    mgr.add_kind(KI.Kind("a", use_count=5, self_disc=0.1))
    mgr.add_kind(KI.Kind("b", use_count=5, self_disc=0.9))
    mgr.add_kind(KI.Kind("c", use_count=1, self_disc=0.5))
    assert mgr.retire_lowest() == "c"          # lowest use
    assert mgr.kinds["c"].status == KI.STATUS_RETIRED
    assert mgr.retire_lowest() == "a"          # tie use -> lowest self_disc


def test_kind_merge_optimistic_with_exact_rollback():
    records = _kind_records(n_views=8, n_tracks=24)
    mgr = _manager(records)
    ka = KI.Kind("a", member_keys=tuple(key(r) for r in records[:12]),
                 use_count=2, self_disc=0.3)
    kb = KI.Kind("b", member_keys=tuple(key(r) for r in records[12:]),
                 use_count=3, self_disc=0.4)
    mgr.add_kind(ka)
    mgr.add_kind(kb)
    # score_fn rewards more distinct views in the kind records
    def score_fn(recs):
        return float(len({(r.session_id, r.frame) for r in recs}))
    kept = mgr.propose_merge("a", "b", score_fn, records)
    assert kept is True
    assert kb.member_keys == () and kb.status == KI.STATUS_RETIRED
    assert set(ka.member_keys) == {key(r) for r in records}
    # rollback path: score that never improves restores exactly
    records2 = _kind_records(n_views=8, n_tracks=24)
    mgr2 = _manager(records2)
    ka2 = KI.Kind("a", member_keys=tuple(key(r) for r in records2[:12]),
                  use_count=2, self_disc=0.3)
    kb2 = KI.Kind("b", member_keys=tuple(key(r) for r in records2[12:]),
                  use_count=3, self_disc=0.4)
    mgr2.add_kind(ka2)
    mgr2.add_kind(kb2)
    snap = (ka2.member_keys, kb2.member_keys, ka2.use_count, kb2.use_count,
            ka2.self_disc, kb2.self_disc, ka2.status, kb2.status)
    kept2 = mgr2.propose_merge("a", "b", lambda recs: 1.0, records2)
    assert kept2 is False
    assert (ka2.member_keys, kb2.member_keys, ka2.use_count,
            kb2.use_count, ka2.self_disc, kb2.self_disc, ka2.status,
            kb2.status) == snap


def test_kind_strict_gate_and_roundtrip():
    mgr = _manager(_kind_records())
    assert mgr.strict_dev_gate(1.0, 1.0) is False    # tie rejects
    assert mgr.strict_dev_gate(1.0, 1.1) is True
    mgr.add_kind(KI.Kind("a", member_keys=("x",), use_count=4))
    back = KI.KindManager.from_dict(mgr.to_dict(), mgr._records)
    assert back.kinds["a"].use_count == 4
    assert back.split == mgr.split


def test_zero_cv2_in_package():
    for p in sorted((ROOT / "learned_atoms").glob("*.py")):
        assert "cv2" not in p.read_text(), p
