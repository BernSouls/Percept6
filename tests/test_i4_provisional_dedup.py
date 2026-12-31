"""[I4] provisional seed dedup (raw-count wart).

Live measurement (I4 probes, production captures): bg_tracks rows
contain duplicated (prev, curr) pairs.  Two consumers counted
rows instead of points:
  * provisional_seeds._n_strong (H3c minority-union trigger)
    counts raw `_cv[_fin]` rows -- raw/dedup measured 1.44-1.65x
    on cat5 frames (e.g. 1158 raw vs 807 unique), so the trigger
    compared a point count against a row count;
  * the returned point set itself carried duplicates on the
    fg-fallback / starve-rescue paths (cat5 ret_dup 23-50,
    cat3 36-40), which survived the seed filter: cat3 t15 kept
    51 seed points of which only 21 are unique.  Multiplicity
    then inflates cluster sizes in the cold-start dominance test
    (figure.py filter_seed_points) without adding geometry
    (seed discs union identically).

Fix under test: provisional_seed_points counts UNIQUE enclosure-
strong rows for the minority trigger and returns an
order-preserving deduplicated point set.  Pins:
A. fg-fallback path returns no duplicate points.
B. minority trigger uses the unique strong count: 4 motion pts
   vs 9 unique strong rows (34 raw) does NOT fire the union.
"""
import numpy as np

from attention_memory.provisional_seeds import provisional_seed_points

H = W = 64


def _tracks(prev, curr, bg):
    return (np.asarray(prev, float), np.asarray(curr, float),
            np.asarray(bg, bool))


def _uniq(pts):
    return len({(round(float(a), 6), round(float(b), 6)) for a, b in pts})


def test_fallback_return_has_no_duplicates():
    # All rows at the median displacement (no motion selection);
    # fg fallback ranks rows by enclosure.  Rows duplicated x3.
    base = [(8.0 + 4 * i, 20.0 + 3 * i) for i in range(12)]
    prev = base * 3
    curr = [(x + 0.1, y) for (x, y) in base] * 3
    enc = np.full((H, W), 0.9)
    out = provisional_seed_points(_tracks(prev, curr, [False] * len(prev)),
                                  enc, W, H)
    assert out is not None
    assert len(out) == _uniq(out) == 12


def test_minority_trigger_uses_unique_strong_count():
    # 4 motion rows (residual 3px) + 5 quiet rows duplicated x6:
    # raw strong = 34, unique strong = 9.  Motion selection (4)
    # is >= 1/3 of unique strong (9) -> union must NOT fire.
    motion_curr = [(8.0 + 4 * i, 12.0) for i in range(4)]
    motion_prev = [(x - 3.0, y) for (x, y) in motion_curr]
    quiet_curr = [(10.0 + 6 * i, 40.0) for i in range(5)]
    quiet_prev = list(quiet_curr)  # zero displacement = median
    prev = motion_prev + quiet_prev * 6
    curr = motion_curr + quiet_curr * 6
    bg = [False] * len(prev)
    enc = np.full((H, W), 0.9)
    out = provisional_seed_points(_tracks(prev, curr, bg), enc, W, H)
    assert out is not None
    # Union would add the 5 quiet uniques -> 9 points.  No union -> 4.
    assert len(out) == 4
    assert len(out) == _uniq(out)
