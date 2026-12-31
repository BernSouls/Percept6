"""[H3c] provisional-seed minority-union trigger must measure the
minority against ALL enclosure-strong rows, not the capped sample.

Live mechanism (cat3 t25 replay): 171 fg tracks have motion residual
>=1.5px, concentrated in the top rug/floor band (LK residuals on
camera pan); the still torso's fg tracks sit at residual p50 0.73px.
The motion selection (132 pts after the enc filter) is 12% of the
1129 enclosure-strong rows -- a clear minority under the documented
[Commit 3] rule ("<1/3 of ALL enclosure-strong rows") -- but the
trigger compared len(_pts_p)*3 against the top-150-CAPPED ranking
(132*3 !< 150), so the enclosure-strong union never fired and all
kept seeds stayed on the rug.  Measuring against the uncapped count
fires the union; torso points then win downstream dominance
(kept torso fraction 0.00 -> 0.92 on recorded cat3 t25 inputs).
"""
import numpy as np

from attention_memory.provisional_seeds import provisional_seed_points


def test_minority_union_fires_against_uncapped_strong_count():
    W, H = 120, 160
    enc = np.zeros((H, W), np.float32)
    enc[10:50, 80:120] = 0.9    # decoy corner (moving texture)
    enc[60:120, 30:90] = 0.9    # enclosed subject region
    rng = np.random.default_rng(7)

    def jitter(n, x0, x1, y0, y1):
        return np.stack([rng.uniform(x0, x1, n),
                         rng.uniform(y0, y1, n)], axis=1)

    subj = jitter(200, 35, 85, 65, 115)     # still subject tracks
    decoy = jitter(60, 85, 115, 15, 45)     # moving decoy tracks
    filler = jitter(300, 0, W - 1, 0, H - 1)  # open-background tracks
    enc[filler[:, 1].astype(int), filler[:, 0].astype(int)] = 0.0
    # re-assert regions after filler zeroing collisions
    enc[10:50, 80:120] = 0.9
    enc[60:120, 30:90] = 0.9

    cur = np.vstack([subj, decoy, filler])
    prev = cur.copy()
    prev[len(subj):len(subj) + len(decoy)] += np.array([-2.0, 0.0])
    bgv = np.array([False] * (len(subj) + len(decoy))
                   + [True] * len(filler))
    out = provisional_seed_points((prev, cur, bgv), enc, W, H)
    assert out is not None and len(out) >= 3
    in_subject = (out[:, 0] >= 30) & (out[:, 0] < 90) \
        & (out[:, 1] >= 60) & (out[:, 1] < 120)
    in_decoy = (out[:, 0] >= 80) & (out[:, 1] < 50)
    # union fired: still-subject points join the motion selection
    assert int(in_subject.sum()) >= 20
    assert int(in_decoy.sum()) >= 20
