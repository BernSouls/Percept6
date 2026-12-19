"""[P0-7] M70 cache identity: two view_ids on one image path must never
collide, and an envelope whose stored view/object does not match the request
is a MISS (rebuild), never served."""
from __future__ import annotations

import pathlib
import pickle
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work" / "tools"))

import m70_cache as MC                                    # noqa: E402


@pytest.fixture
def img(tmp_path, monkeypatch):
    """A fake image path with an isolated cache dir."""
    monkeypatch.setattr(MC, "CACHE_DIR", tmp_path / "cache")
    p = tmp_path / "fake.png"
    p.write_bytes(b"not-a-real-png")
    return p


def test_two_view_ids_on_one_path_do_not_collide(img):
    """[P0-7] the key payload folds in view_id + object_id."""
    k1 = MC._key(str(img), "map", "apple/1:000-000", "apple/1")
    k2 = MC._key(str(img), "map", "apple/2:000-000", "apple/2")
    k3 = MC._key(str(img), "geoms", "apple/1:000-000", "apple/1")
    assert k1 != k2, "two view_ids on one path must not share a key"
    assert k1 != k3, "tags must not share a key"


def test_identity_mismatch_is_a_miss_never_a_serve(img):
    """[P0-7] an envelope stored under one view's key but stamped with
    another view's identity must not serve: verify identity -> rebuild."""
    # correct save/load roundtrip
    MC._save(str(img), "map", {"n": 1}, "map", "apple/1:000-000", "apple/1")
    assert MC._load_any(str(img), "map", "apple/1:000-000", "apple/1") == {"n": 1}
    # another view on the SAME path -> its own key does not exist -> miss
    assert MC._load_any(str(img), "map", "apple/2:000-000", "apple/2") is None

    # forged placement: view2's key file holding view1's identity -> miss
    raw = MC._stamp({"n": 2}, "map", "apple/1:000-000", "apple/1")
    victim = MC._key(str(img), "map", "apple/2:000-000", "apple/2")
    victim.parent.mkdir(parents=True, exist_ok=True)
    with open(victim, "wb") as fh:
        pickle.dump(raw, fh, protocol=4)
    assert MC._load_any(str(img), "map", "apple/2:000-000", "apple/2") is None
    # while the identity it WAS stamped with still serves from its own key
    assert MC._load_any(str(img), "map", "apple/1:000-000", "apple/1") == {"n": 1}
