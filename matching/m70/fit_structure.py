"""Recompute STRUCTURE constants from the ETH-80 FIT split only."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import brentq

from matching.m70 import contracts as C
from matching.m70.evaluation import build_eth80_views


def fit_structure(views):
    """Population SD with physical floors and seeded cross-view calibration."""
    values = [np.asarray([r.structure for r in vg.places.readouts])
              for obj in views.values() for vg in obj.values()]
    pooled = np.concatenate(values)
    floors = [C.READOUT_SCALE_FLOORS['STRUCTURE'].get(i, C.SD_FLOOR)
              for i in range(C.READOUT_DIMS['STRUCTURE'])]
    scales = np.maximum(pooled.std(axis=0), floors)
    rng = np.random.default_rng(0)
    distances = []
    for obj in views.values():
        a, b = (np.asarray([r.structure for r in obj[v].places.readouts])
                for v in ('base', 'rot90'))
        a = a[rng.integers(len(a), size=400)]
        b = b[rng.integers(len(b), size=400)]
        distances.append(((a - b) / scales) ** 2)
    sq = np.concatenate(distances)
    temperature = brentq(lambda t: np.exp(-sq / t).mean() - np.exp(-1), 1e-10, 100.0)
    return scales, temperature, len(pooled)


def main():
    with TemporaryDirectory() as directory:
        bench = build_eth80_views(Path(directory), fit_only=True)
        scales, temperature, count = fit_structure(bench['views']['fit'])
    print('FIT objects:', ', '.join(bench['fit_ids']))
    print('Places:', count)
    print('STRUCTURE scales:', tuple(map(float, scales)))
    print('STRUCTURE temperature:', temperature)


if __name__ == '__main__':
    main()
