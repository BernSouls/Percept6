"""Isolate mutable runtime parameters and graph recipe registration across tests."""
from __future__ import annotations

import pytest


def _snapshot():
    import mechanisms.contracts._text as P
    import mechanisms.contracts.keypoint_classes as KPC

    import mechanisms.fixed_features.recipe as recipe

    return dict(vars(P)), dict(KPC.REGISTRATIONS), recipe._RECIPE_COOKED


def _restore(saved, saved_regs, recipe_cooked):
    import mechanisms.contracts._text as P
    import mechanisms.contracts.keypoint_classes as KPC

    for k in [k for k in vars(P) if k not in saved]:
        try:
            delattr(P, k)
        except AttributeError:                                # pragma: no cover
            pass
    for k, v in saved.items():
        setattr(P, k, v)
    KPC.REGISTRATIONS.clear()
    KPC.REGISTRATIONS.update(saved_regs)
    import mechanisms.fixed_features.recipe as recipe

    recipe._RECIPE_COOKED = recipe_cooked


@pytest.fixture(scope="module", autouse=True)
def _module_state():
    state = _snapshot()
    try:
        yield
    finally:
        _restore(*state)


@pytest.fixture(autouse=True)
def _test_state():
    state = _snapshot()
    try:
        yield
    finally:
        _restore(*state)
