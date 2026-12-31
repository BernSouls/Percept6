"""Dense-field registration, reproducibility, and content-driven sampling."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np


def test_d3_class_is_registered_everywhere():
    import contracts.registries as R
    from contracts.slots import SLOT_NAMES
    from contracts.types import _UNDIRECTED_EDGE_TYPES_BASE
    cls = "DENSE_FIELD"
    assert cls in R.POPULATION_SLOTS
    assert cls in R.POPULATION_AXES
    assert cls in R.CONSTITUTIONAL_RANGES
    slots = R.POPULATION_SLOTS[cls]
    assert len(slots) == len(R.CONSTITUTIONAL_RANGES[cls]) == len(R.POPULATION_AXES[cls])
    assert [s.name for s in slots] == list(SLOT_NAMES[cls])
    # every slot pairs with a same-named axis
    assert len(R.slot_axes(cls)) == len(slots)
    # the circular slot's declared cycle equals its emitted bins
    assert R.CIRCULAR_CYCLE_LENGTHS[cls][0] == slots[0].n_bins
    assert slots[0].circular


def _digest_of_one(path: str) -> str:
    import hashlib
    import fixed_features.local_difference as LD
    from PIL import Image
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    f = LD.dense_field(rgb)
    h = hashlib.sha256()
    for n in f.nodes:
        h.update(("%.3f %.3f %d %s\n" % (n.x, n.y, n.scale_index,
                                         ",".join("%.6f" % v for v in n.values))).encode())
    return h.hexdigest()


def test_d5_determinism_at_1_2_4_workers(tmp_path):
    from PIL import Image

    paths = []
    for i, background in enumerate(((30, 80, 90), (125, 80, 55))):
        rgb = np.full((32, 32, 3), background, dtype=np.uint8)
        rgb[6:20, 8:25] = (220, 105, 80)
        rgb[12:25, 10:22] = (20, 30, 200)
        path = tmp_path / f"fixture{i}.png"
        Image.fromarray(rgb).save(path)
        paths.append(str(path))
    ref = [_digest_of_one(p) for p in paths]
    for workers in (1, 2, 4):
        with ThreadPoolExecutor(max_workers=workers) as ex:
            got = list(ex.map(_digest_of_one, paths))
        assert got == ref, workers
    with ProcessPoolExecutor(max_workers=2) as ex:
        got = list(ex.map(_digest_of_one, paths))
    assert got == ref


# ------------------------------------------------------------------------------ B4 / B5
def test_b4_content_driven_on_fixtures():
    import fixed_features.local_difference as LD
    fixtures = LD.selftest_contrast()
    assert fixtures["uniform"]["n_nodes"] == 0
    assert fixtures["noise"]["n_nodes"] > 100
    # [H5a] a pure smooth gradient is weak content: with the physical
    # Weber floor (0.02) it mints 29 nodes (was 975 at eps=1e-3, when
    # smooth ramps fired like texture -- the behaviour H5a removes).
    # The B4 ordering (uniform < gradient << noise) is the contract.
    assert 0 < fixtures["gradient"]["n_nodes"] \
        < fixtures["noise"]["n_nodes"]
    assert fixtures["noise"]["coverage"] > 0.2


def test_textured_region_beats_smooth_in_one_image():
    from fixed_features.local_difference import dense_field

    rng = np.random.default_rng(12)
    grey = np.full((96, 96), 128, dtype=np.uint8)
    grey[22:74, 60:88] = rng.integers(20, 236, (52, 28), dtype=np.uint8)
    field = dense_field(np.repeat(grey[..., None], 3, axis=2))
    smooth = sum(8 <= n.x < 48 and 8 <= n.y < 88 for n in field.nodes)
    textured = sum(48 <= n.x < 88 and 8 <= n.y < 88 for n in field.nodes)
    assert textured > 0 and textured > 2 * smooth
