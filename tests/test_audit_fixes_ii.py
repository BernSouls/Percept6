"""[Audit fixes Part II] Learned Atoms audit regression tests.

High: OOF fold self_disc (blend calibrated at alpha=0), Arm D
scale/matching, hardcoded Kind ARI, propose_merge validation
bypass, eval carr_map/radius/rel_c/BAG plumbing.
Medium: fit_artifacts NameError, metric _sigma zero-overlap
shrink, constellation form/top_k contract, LinkStore dedup.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import learned_atoms.constellations as CO
import learned_atoms.fit_artifacts as FA
import learned_atoms.kinds as KI
import learned_atoms.linking as LI
import learned_atoms.metric as ME
import learned_atoms.model as MO
import learned_atoms.v3_basis as V3


def _spec(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


BAF = _spec("build_atoms_fit", "scripts/build_atoms_fit.py")
EV = _spec("eval_learned_atoms", "scripts/eval_learned_atoms.py")


# ------------------------------------------------------------- fit_artifacts
def test_fit_blend_curve_length_mismatch_raises_valueerror():
    with pytest.raises(ValueError):
        FA.fit_blend_form_curve(
            "SURFACE", [0.1], [("a", "a")], [0.2, 0.3],
            [("b", "c")], 1.0, "coarse_only")


# ------------------------------------------------------------------- _sigma
def test_sigma_no_overlap_no_shrink_under_override():
    g = np.array([2.0, 3.0])
    s = ME._sigma((0, 1), g, 0.5, 0.5, 0.0, None, "SURFACE", {}, {})
    assert np.allclose(s, g)      # zero overlap evidence: no shrink


# ------------------------------------------------------------------- linking
def _lrec(i):
    return MO.AtomRecord(
        session_id="s", instance_group="g", point_id=i, frame=0,
        xy=(10.0 * i, 0.0), radius=8.0, level="coarse",
        forms={"SURFACE": V3.V3Block(
            vec=tuple([0.0] * 12), valid=True,
            valid_mask=(True,) * 12, dir_valid=True,
            coherence=0.9, chroma_mean=10.0)},
        fine_ids={"SURFACE": (0,)}, top_k_coarse_ids={"SURFACE": (0,)},
        defining_sig=(0.0,) * 6, distinctiveness=1.0, carried=False)


def test_linkstore_dedup_repeated_pairs():
    store = LI.LinkStore(min_matches=5, min_score=0.5)
    recs = [_lrec(i) for i in range(4)]
    for r in recs:
        store.add_record(r)
    ks = [LI.record_key(r) for r in recs]
    dup = [LI.PairMatch(ks[0], ks[2], 1.0)] * 5
    assert store.propose([ks[0]], [ks[2]], dup) is None


def test_linkstore_membership_filter():
    store = LI.LinkStore(min_matches=5, min_score=0.5)
    recs = [_lrec(i) for i in range(6)]
    for r in recs:
        store.add_record(r)
    ks = [LI.record_key(r) for r in recs]
    outsiders = [LI.PairMatch(ks[0], ks[i], 1.0) for i in range(1, 6)]
    assert store.propose([ks[0]], [ks[5]], outsiders) is None


# ---------------------------------------------------------------------- kinds
def _kind_records():
    recs = []
    pid = 0
    for si in range(2):
        for fr in range(4):
            for _ in range(3):
                r = _lrec(pid)
                object.__setattr__(r, "session_id", f"s{si}")
                object.__setattr__(r, "frame", fr)
                object.__setattr__(r, "point_id", pid)
                recs.append(r)
                pid += 1
    return recs


def test_propose_merge_scores_validation_records_only():
    records = _kind_records()
    keys = [LI.record_key(r) for r in records]
    mgr = KI.KindManager(["g%d" % i for i in range(6)],
                         {k: r for k, r in zip(keys, records)})
    ka = KI.Kind("a", member_keys=tuple(keys[:12]))
    kb = KI.Kind("b", member_keys=tuple(keys[12:]))
    mgr.add_kind(ka); mgr.add_kind(kb)
    validation = records[:12]

    def score_fn(recs):
        return float(len({(r.session_id, r.frame) for r in recs}))

    kept = mgr.propose_merge("a", "b", score_fn, validation)
    assert kept is False
    assert ka.member_keys == tuple(keys[:12])
    assert kb.member_keys == tuple(keys[12:])
    assert kb.status == KI.STATUS_CANDIDATE


# -------------------------------------------------------------- constellations
def _const(form="SURFACE", coarse=(1, 2, 3), cid=0):
    return CO.Constellation(
        const_id=cid, session_id="s", frame=0, anchor_key="a",
        member_keys=("a", "b", "c"), vertex_keys=("a", "b", "c"),
        coarse_key=tuple(coarse), side_lens=(1.0, 1.0, 1.0),
        area_norm=0.5, turn=0.3, axis_rel={}, form=form)


def test_match_constellations_requires_same_form():
    ca = _const(form="SURFACE")
    cb = _const(form="COLOUR")
    assert CO.match_constellations([ca], [cb]) == []
    cb2 = _const(form="SURFACE", cid=7)
    assert len(CO.match_constellations([ca], [cb2])) == 1


def test_constellation_llr_missing_vertex_abstains():
    # [Stage6b] was: missing vertices charged a hardcoded -1.0
    # each ("penalty" pin: full 2.0 vs part 0.0).  A missing vertex
    # now ABSTAINS the whole constellation LLR (None) -- callers
    # treat that as uncovered (Arm D fallback / fit exclusion)
    # instead of inventing uncalibrated evidence.
    ca = _const(); cb = _const(cid=1)
    full = CO.constellation_llr(ca, cb, [2.0, 2.0, 2.0])
    part = CO.constellation_llr(ca, cb, [2.0, None, None])
    assert full == pytest.approx(2.0)
    assert part is None


def test_build_constellations_topk_shapes_coarse_key():
    recs = []
    for i in range(7):
        r = _lrec(i)
        object.__setattr__(r, "top_k_coarse_ids",
                           {"SURFACE": (i % 3, (i + 1) % 3)})
        object.__setattr__(r, "xy", (10.0 * (i % 3), 10.0 * (i // 3)))
        recs.append(r)
    consts = CO.build_constellations(recs, top_k=2)
    assert consts
    assert all(len(c.coarse_key) == 6 for c in consts)


# ------------------------------------------------------------------ eval bits
def test_carr_lookup_stem_keyed_and_flat():
    flat = {(0, 1, 6.0): True}
    assert EV._carr_lookup(flat, "any", (0, 1, 6.0)) is True
    assert EV._carr_lookup(flat, "any", (0, 2, 6.0)) is False
    keyed = {"s1": {(0, 1, 6.0): True}}
    assert EV._carr_lookup(keyed, "s1", (0, 1, 6.0)) is True
    assert EV._carr_lookup(keyed, "s2", (0, 1, 6.0)) is False
    assert EV._carr_lookup(None, "s1", (0, 1, 6.0)) is False


def _ari_records(group_ids, coarse):
    recs, groups = [], []
    pid = 0
    for gi, g in enumerate(group_ids):
        for si in range(2):
            for fr in range(3):
                for _ in range(2):
                    r = _lrec(pid)
                    object.__setattr__(r, "session_id", f"s{si}")
                    object.__setattr__(r, "frame", fr)
                    object.__setattr__(r, "point_id", pid)
                    object.__setattr__(
                        r, "top_k_coarse_ids",
                        {"SURFACE": (int(coarse[gi]),)})
                    object.__setattr__(r, "instance_group", g)
                    recs.append(r); groups.append(g)
                    pid += 1
    return recs, groups


def test_kind_ari_entry_is_computed_not_hardcoded():
    recs, groups = _ari_records(["ga", "gb", "gc", "gd", "ge", "gf"],
                                coarse=[0, 1, 2, 3, 4, 5])
    entry = EV._kind_ari_entry(recs, groups)
    assert entry["ari"] == pytest.approx(1.0)
    assert entry.get("n_kinds_committed", 0) >= 1
    recs2, groups2 = _ari_records(["ga", "gb", "gc", "gd", "ge", "gf"],
                                  coarse=[0, 0, 1, 2, 3, 4])
    entry2 = EV._kind_ari_entry(recs2, groups2)
    assert entry2["ari"] < 0.9


def test_adjusted_rand_index_basics():
    assert EV._adjusted_rand_index([0, 0, 1, 1], [0, 0, 1, 1]) == \
        pytest.approx(1.0)
    # fully crossed pairing: sum_ij=0, expected=2/3, max=2 -> -0.5
    assert EV._adjusted_rand_index([0, 0, 1, 1], [0, 1, 0, 1]) == \
        pytest.approx(-0.5)


# ------------------------------------------------------- inner-OOF self_disc
def test_inner_oof_self_disc_populates_fold_vocab(tmp_path):
    import cv2
    import json as _json

    def clip(path, seed):
        rng = np.random.default_rng(seed)
        w, h = 64, 48
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        base = (rng.random((h, w)) * 60 + 90).astype(np.float64)
        blob = np.exp(-((xx - 32) ** 2 + (yy - 24) ** 2)
                      / (2 * 9.0 ** 2)) * 120
        vw = cv2.VideoWriter(str(path),
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             10.0, (w, h), isColor=False)
        assert vw.isOpened()
        for t in range(3):
            vw.write(np.clip(base + blob * (0.7 + 0.15 * t) + t * 3.0,
                             0, 255).astype(np.uint8))
        vw.release()

    def pairs(path, stem, group):
        recs = []
        for pid, x in enumerate((14.0, 32.0, 50.0)):
            recs.append(dict(
                session_id=stem, instance_group=group, point_id=pid,
                frame_a=0, frame_b=2, x_a=x, y_a=24.0, x_b=x + 1.0,
                y_b=24.0, radius=6.0, is_grid=False, kind="track",
                channels=["BOUNDARY", "COLOUR"], step_fb_err=0.1,
                affine_keyframe_fb_err=0.2, geometric_change=False,
                photometric_change=True, photo_delta=0.05,
                use_for_identity=True, use_for_view_spread=False))
        path.write_text("\n".join(_json.dumps(r) for r in recs) + "\n")
        return recs

    videos, sessions, negs, rows = {}, {}, {}, []
    stems = []
    for k, g in enumerate(("g1", "g2", "g3", "g4")):
        stem = f"clip{k}"
        vp = tmp_path / f"{stem}.mp4"
        clip(vp, k + 1)
        recs = pairs(tmp_path / f"{stem}_pairs.jsonl", stem, g)
        videos[stem] = str(vp)
        stems.append(stem)
        sessions[stem] = (recs, BAF._extract_session(str(vp), recs))
        negs[stem] = BAF._make_negatives(
            recs, np.random.default_rng(0))
        rows += [(stem, i) for i in range(len(recs))]
    artifact = BAF.build(str(tmp_path), videos, smoke=[], seed=0,
                         out_path=str(tmp_path / "fit.npz"),
                         split_overrides=[f"{s}=fit" for s in stems],
                         full=False)
    mean = {f: tuple(artifact.global_mean[f]) for f in FA.FORMS}
    spread = {f: tuple(artifact.global_spread[f]) for f in FA.FORMS}
    entries = {f: [] for f in FA.FORMS}
    for stem in stems:
        recs, data = sessions[stem]
        carr = BAF._carried_map(str(tmp_path), stem)
        seen = set()
        for r in recs:
            gid = r.get("instance_group")
            ident = bool(r.get("use_for_identity") and gid is not None)
            for (fr, x, y) in ((r["frame_a"], r["x_a"], r["y_a"]),
                               (r["frame_b"], r["x_b"], r["y_b"])):
                key = (int(fr), int(r["point_id"]), float(r["radius"]))
                if key in seen:
                    continue
                seen.add(key)
                forms = data.forms(fr, x, y, float(r["radius"]))
                is_carr = bool(carr.get(key, False))
                for f in FA.FORMS:
                    entries[f].append((forms[f], gid, ident, is_carr))
    train_groups = {"g1", "g2", "g3"}
    fold_entries = {f: [e for e in entries[f] if e[1] in train_groups]
                    for f in FA.FORMS}
    fold_vocab = BAF._fit_vocab_from_entries(fold_entries, mean, spread)
    assert all(a.self_disc == 0.0 for f in FA.FORMS
               for a in fold_vocab.fine_atoms(f))
    out_vocab = BAF._apply_inner_oof_self_disc(
        fold_vocab, fold_entries, train_groups, sessions, negs, rows,
        artifact, mean, spread)
    discs = [a.self_disc for f in FA.FORMS
             for a in out_vocab.fine_atoms(f)]
    assert discs and max(discs) > 0.0
