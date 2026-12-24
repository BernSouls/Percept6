import numpy as np


class Evidence:
    """score(part_id, {track_id: quality}) -> {object_id: llr or None}.
    Your scorer applies model_prior and condition_confidence, once."""

    def __init__(self, score):
        self.score, self.log = score, []

    def __call__(self, part_id, bin_key, info):
        for obj, llr in self.score(part_id, info).items():
            if llr is not None and np.isfinite(llr):
                self.log.append((part_id, bin_key, obj, float(llr)))

    def totals(self):
        out = {}
        for _, _, obj, llr in self.log:
            out[obj] = out.get(obj, 0.0) + llr
        return out

    def drop_part(self, part_id):          # before re-slicing after a split
        self.log = [e for e in self.log if e[0] != part_id]

    def reset(self):
        self.log.clear()