#!/usr/bin/env python3
"""[Part 2.5b diagnostic (a)] Curve-variant comparison on ONE mined
corpus.  Variants: sim_cal (current) vs d-space (-d/T) vs sim_inv
(exp(-d/T)).  Per form x split (dev/test) prints raw TPR@1%FPR
(score-only on -d/T), post-curve score-only, post-curve tie-broken
(production score2 semantics), coverage.  FIT split only for curves;
globals/temps mirror build_atoms_fit.build() exactly.
"""
import sys, os, math
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)
sys.path.insert(0, _HERE)

import numpy as np
import build_atoms_fit as BAF
import mechanisms.learned_atoms.fit_artifacts as FA
import mechanisms.learned_atoms.tracks as TR
import mechanisms.learned_atoms.v3_basis as V3
from mechanisms.similarity_scoring.calibration import fit_evidence


def _collect(stems, sessions, negs, split_map, split, spread):
    """dz2 vectors per form for one split (mirror build() FIT loop)."""
    dz_pos = {f: [] for f in FA.FORMS}
    dz_neg = {f: [] for f in FA.FORMS}
    o_pos = {f: [] for f in FA.FORMS}
    o_neg = {f: [] for f in FA.FORMS}
    tot = {f: [0, 0] for f in FA.FORMS}
    for stem in stems:
        if split_map[stem] != split:
            continue
        recs, data = sessions[stem]
        for i, r in enumerate(recs):
            if not r.get('use_for_identity'):
                continue
            for ch in (r.get('channels') or ()):
                fa, fb = BAF._endpoints_of(data, r, None, recs)
                form = FA.select_form(ch, fa, fb)
                z = FA.dz2_vector(fa[form], fb[form], spread[form],
                                  V3.MIN_DIMS[form])
                tot[form][0] += 1
                dz_pos[form].append(z)
                o_pos[form].append((BAF._obj(stem, r['point_id']),
                                    BAF._obj(stem, r['point_id'])))
                j = negs[stem].get(i)
                if j is not None:
                    fa2, fb2 = BAF._endpoints_of(data, r, j, recs)
                    form2 = FA.select_form(ch, fa2, fb2)
                    z2 = FA.dz2_vector(fa2[form2], fb2[form2],
                                       spread[form2], V3.MIN_DIMS[form2])
                    tot[form2][1] += 1
                    dz_neg[form2].append(z2)
                    o_neg[form2].append(
                        (BAF._obj(stem, r['point_id']),
                         BAF._obj(stem, recs[j]['point_id'])))
                else:
                    dz_neg[form].append(None)
                    o_neg[form].append((BAF._obj(stem, r['point_id']),
                                        BAF._obj(stem, r['point_id'])))
    return dz_pos, dz_neg, o_pos, o_neg, tot


def _xforms(T):
    return {
        'sim_cal': lambda d: FA.sim_cal(d, T),
        'dspace': lambda d: -float(d) / T,
        'sim_inv': lambda d: FA.sim_inv(d, T),
    }


def _fit_variant(form, d_pos, o_pos, d_neg, o_neg, xf):
    vp = [(xf(d), o) for d, o in zip(d_pos, o_pos)
          if d is not None and math.isfinite(float(d))]
    vn = [(xf(d), o) for d, o in zip(d_neg, o_neg)
          if d is not None and math.isfinite(float(d))]
    if len(vp) < FA.MIN_PAIRS_PER_CURVE or len(vn) < FA.MIN_PAIRS_PER_CURVE:
        return None
    curve = fit_evidence([v for v, _ in vp + vn],
                         [True] * len(vp) + [False] * len(vn),
                         [o for _, o in vp + vn], [o for _, o in vp + vn],
                         form, FA.RELATION_RAW)
    if int(sum(curve.n_same)) == 0 and int(sum(curve.n_cross)) == 0:
        return None
    return curve


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--mining', required=True)
    ap.add_argument('--video', action='append', default=[])
    ap.add_argument('--split-override', action='append', default=[])
    ap.add_argument('--seed', type=int, default=20261223)
    args = ap.parse_args()
    videos = {}
    for item in args.video:
        k, v = item.split('=', 1)
        videos[k.strip()] = v.strip()
    stems = sorted(videos)
    rng = np.random.default_rng(int(args.seed))
    sessions, negs, metas, all_records, pair_sizes = {}, {}, [], [], {}
    for stem in stems:
        recs = BAF._load_pairs(args.mining, stem)
        if not recs:
            raise SystemExit('no pairs in %s' % stem)
        metas.append((stem, recs[0].get('instance_group')))
        all_records.extend(BAF._pair_records(recs))
        negs[stem] = BAF._make_negatives(recs, rng)
        pair_sizes[stem] = len(recs)
        sessions[stem] = (recs, BAF._extract_session(
            videos[stem], recs, cache_dir='/tmp/atoms_endpoints_cache'))
        print('[%s] %d pairs' % (stem, len(recs)), file=sys.stderr)
    split_map = TR.assign_splits(metas, sizes=pair_sizes)
    for ov in args.split_override:
        _stem, _eq, _sp = ov.partition('=')
        if not _eq or _sp not in ('fit', 'dev', 'test') or _stem not in split_map:
            raise SystemExit('bad --split-override %r' % ov)
        split_map[_stem] = _sp
    TR.assert_session_hygiene(metas, split_map)
    TR.assert_split_hygiene(all_records, split_map)
    _sess_ct, _pair_ct = {}, {}
    for _stem, _sp in split_map.items():
        _sess_ct[_sp] = _sess_ct.get(_sp, 0) + 1
    for _r in all_records:
        _sp = split_map.get(getattr(_r, 'session_id', None))
        if _sp:
            _pair_ct[_sp] = _pair_ct.get(_sp, 0) + 1
    print('SPLIT BALANCE sessions=%s pairs=%s map=%s'
          % (_sess_ct, _pair_ct, split_map))

    blocks_by_form = {f: [] for f in FA.FORMS}
    for stem in stems:
        if split_map[stem] != 'fit':
            continue
        recs, data = sessions[stem]
        for r in recs:
            for (fr, x, y) in ((r['frame_a'], r['x_a'], r['y_a']),
                               (r['frame_b'], r['x_b'], r['y_b'])):
                forms = data.forms(fr, x, y, float(r['radius']))
                for f in FA.FORMS:
                    blocks_by_form[f].append(forms[f])
    _mean, spread = FA.compute_globals(blocks_by_form)

    dzp, dzn, op, on, _tot = _collect(stems, sessions, negs, split_map,
                                      'fit', spread)
    kernel_temp = {f: FA.fit_kernel_temperature(
        [z for z in dzn[f] if z is not None]) for f in FA.FORMS}
    d_pos = {f: [FA.kernel_distance(z, kernel_temp[f]) if z is not None
                 else None for z in dzp[f]] for f in FA.FORMS}
    d_neg = {f: [FA.kernel_distance(z, kernel_temp[f]) if z is not None
                 else None for z in dzn[f]] for f in FA.FORMS}
    temperature = {f: FA.fit_temperature(
        [d for d in d_neg[f] if d is not None]) for f in FA.FORMS}

    variants = {}
    for f in FA.FORMS:
        variants[f] = {}
        for name, xf in _xforms(temperature[f]).items():
            variants[f][name] = _fit_variant(f, d_pos[f], op[f],
                                             d_neg[f], on[f], xf)
        print('%-18s Tk=%.4f T=%.4f npos=%d nneg=%d curves=%s' % (
            f, kernel_temp[f], temperature[f],
            sum(1 for d in d_pos[f] if d is not None),
            sum(1 for d in d_neg[f] if d is not None),
            {k: (len(v.edges) - 1 if v is not None else None)
             for k, v in variants[f].items()}))

    for split in ('dev', 'test'):
        dzp_s, dzn_s, _op, _on, tot_s = _collect(
            stems, sessions, negs, split_map, split, spread)
        print('\n=== %s ===' % split.upper())
        for f in FA.FORMS:
            T = temperature[f]
            dp = [FA.kernel_distance(z, kernel_temp[f])
                  for z in dzp_s[f] if z is not None]
            dn = [FA.kernel_distance(z, kernel_temp[f])
                  for z in dzn_s[f] if z is not None]
            tp, tn = tot_s[f]
            cov = len(dp) / tp if tp else float('nan')
            if not dp or not dn:
                print('%-18s no scored pairs (tot %d/%d)' % (f, tp, tn))
                continue
            raw_p = [-d / T for d in dp]
            raw_n = [-d / T for d in dn]
            tpr_raw = FA.tpr_at_fpr(raw_p, raw_n)
            line = ('%-18s cov=%.3f raw=%.4f' % (f, cov, tpr_raw))
            for name, xf in _xforms(T).items():
                curve = variants[f][name]
                if curve is None:
                    line += ' | %s ABSTAIN' % name
                    continue
                sp = [float(curve.score(xf(d))) for d in dp]
                sn = [float(curve.score(xf(d))) for d in dn]
                so = FA.tpr_at_fpr(sp, sn)
                tb = FA.tpr_at_fpr(sp, sn, pos_tie=raw_p, neg_tie=raw_n)
                line += ' | %s %.4f/%.4f' % (name, so, tb)
            print(line)


if __name__ == '__main__':
    main()
