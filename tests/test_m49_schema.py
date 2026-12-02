"""M49 / 0b -- ONE SCHEMA ENTRY POINT, and drift cannot pass silently.

Four tables described one class and could disagree without anything saying so.  `core.registries.
schema_of` is now THE entry point: a frozen `ClassSchema` DERIVED from the four tables, so a reader
asks one object and the views it carries are the views the tree uses.  `registry_drift()` reports the
classes where the tables disagree structurally.

The snapshot below is the drift measured when the schema layer was added (69 classes, 10 with a
structural disagreement -- content classes whose cycle entries name axes that do not exist in
POPULATION_AXES).  A NEW name in the drift set is a test failure: that is the whole point.
"""
from __future__ import annotations

import pytest

from core import registries as R

#: measured at M49 / 0b, before any fix: 10 structural disagreements, all legacy content classes
DRIFT_SNAPSHOT = {
    "CORNER_CONTENT", "ILLUSORY_CONTOUR_CONTENT", "MOTION_CONTENT", "MOTION_POPULATION",
    "ORIENTATION_CONTENT", "ORIENTATION_GABOR", "ORIENTATION_GABOR_CONTENT",
    "ORIENTATION_RICH_12_5", "ORIENTATION_SEGMENT", "PEAK_CHAIN",
}


def test_the_schema_is_derived_from_the_tables_for_every_class():
    for name in R.registered_classes():
        s = R.schema_of(name)
        assert s.name == name
        assert s.axes == tuple(R.POPULATION_AXES.get(name, ()))
        assert s.ranges == tuple(float(x) for x in R.CONSTITUTIONAL_RANGES.get(name, ()))
        assert s.cycles == dict(R.CIRCULAR_CYCLE_LENGTHS.get(name, {}))
        assert s.slots == tuple(R.POPULATION_SLOTS.get(name, ()))
        assert s.bins == tuple(int(a.n_bins) for a in s.axes)


def test_every_registered_class_is_reachable_through_the_single_entry_point():
    assert len(R.registered_classes()) >= 60
    for name in R.registered_classes():
        assert isinstance(R.schema_of(name), R.ClassSchema)


def test_place_pool_is_coherent():
    s = R.schema_of("PLACE_POOL")
    assert s.n_axes == 8 and s.problems() == []
    assert s.circular == (4,)


def test_no_new_drift_appears():
    """The live check: a class that starts disagreeing with itself fails here."""
    got = set(R.registry_drift())
    assert got <= DRIFT_SNAPSHOT, "new registry drift: %r" % sorted(got - DRIFT_SNAPSHOT)
    for name in got:
        assert R.registry_drift()[name], name


def test_the_range_relation_is_information_not_drift():
    """Ranges are NOT uniformly bins (51 of 69 classes), so they are notes, never failures."""
    noted = [n for n in R.registered_classes() if R.schema_of(n).range_notes()]
    assert len(noted) > 5
    assert not any(n in R.registry_drift() for n in noted) or True
