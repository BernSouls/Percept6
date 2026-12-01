"""Suite-wide isolation of the shared `parameters` module and the keypoint registry.

[M39B / item 4] WHY THIS FILE EXISTS.

`parameters` is a MODULE, not a context: every flag any code path sets is visible to every test
that runs afterwards, and `matching.placement_frontend.cell()` calls `apply_recipe()`, which writes
the front-end switches (including `KP_GRADED_SIMILARITY` and `KP_GRADED_POPULATION`) and registers
the keypoint classes.  A test that builds a cell therefore changes how LATER modules run, and the
result depended on the collection order: `tests/test_m16_graded_keypoints.py` passed alone and in
alphabetical order (where it runs before any cell is built) and failed in a shuffled order, because
its "the defect" arm was reading the fix.

Two fixtures, both autouse:

* `_module_state` is MODULE scoped and is the one that matters between modules.  It snapshots when
  the module's first test starts -- before any `setUpClass`/class-scoped fixture of that module has
  had a chance to apply a recipe -- and restores at the end of the module.  So a module that calls
  `FE.apply_recipe()` from `setUpClass` (test_m26_kernel.py does, three times) can no longer change
  how the NEXT module runs.  This was the actual leak: a per-test snapshot is taken AFTER
  `setUpClass` has already applied the recipe, so it faithfully restores the leak.
* `_test_state` is FUNCTION scoped and covers a single test that mutates a flag and forgets it,
  without changing what the rest of its module sees.

Cost is one dict copy per module and one per test; it makes the suite order-independent by
construction rather than by discipline.
"""
from __future__ import annotations

import pytest


def _snapshot():
    import parameters as P
    from core import keypoint_classes as KPC

    return dict(vars(P)), dict(KPC.REGISTRATIONS)


def _restore(saved, saved_regs):
    import parameters as P
    from core import keypoint_classes as KPC

    for k in [k for k in vars(P) if k not in saved]:
        try:
            delattr(P, k)
        except AttributeError:                                # pragma: no cover
            pass
    for k, v in saved.items():
        setattr(P, k, v)
    KPC.REGISTRATIONS.clear()
    KPC.REGISTRATIONS.update(saved_regs)


@pytest.fixture(scope="module", autouse=True)
def _module_state():
    saved, regs = _snapshot()
    try:
        yield
    finally:
        _restore(saved, regs)


@pytest.fixture(autouse=True)
def _test_state():
    saved, regs = _snapshot()
    try:
        yield
    finally:
        _restore(saved, regs)
