"""Content-addressed manifests for M70 tool caches.

A cache payload is reusable only when its sidecar matches the current code,
profile, configuration, and pair identity. Missing or stale manifests fail
closed rather than silently accepting legacy JSON.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional

SCHEMA = "m70-cache-manifest-v1"


def _hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def manifest(*, code_digest: str, profile_sha: Optional[str],
             config: Any, pair_set: Any) -> dict[str, str]:
    """Construct the canonical cache identity; profile_sha may be None."""
    return {"schema": SCHEMA, "code_digest": str(code_digest),
            "profile_sha": str(profile_sha or ""),
            "config_hash": _hash(config), "pair_set_hash": _hash(pair_set)}


def sidecar_path(cache_path: Path) -> Path:
    p = Path(cache_path)
    return p.with_suffix(p.suffix + ".manifest.json")


def write_manifest(cache_path: Path, expected: Mapping[str, str]) -> None:
    p = sidecar_path(Path(cache_path))
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(expected), sort_keys=True, indent=2) + "\n")
    tmp.replace(p)


def verify_manifest(cache_path: Path, expected: Mapping[str, str]) -> None:
    """Raise ValueError for missing, malformed, or stale cache identities."""
    p = sidecar_path(Path(cache_path))
    if not p.is_file():
        raise ValueError("cache manifest missing for %s" % cache_path)
    try:
        got = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("invalid cache manifest for %s" % cache_path) from exc
    if got != dict(expected):
        changed = sorted(k for k in set(got) | set(expected)
                         if got.get(k) != expected.get(k))
        raise ValueError("stale cache manifest for %s: %s" %
                         (cache_path, ", ".join(changed)))
