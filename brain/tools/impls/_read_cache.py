"""Within-invocation read dedup. Keyed on the caller's normcase(realpath) so the
same file isn't re-emitted (and re-billed) repeatedly inside one reply — this is
platform-correct (macOS realpath canonicalises case; Linux keeps distinct files
distinct; Windows normcase lowercases). TTL-scoped so a legitimate re-read in a
later reply still returns content.

Scoping note: no per-turn correlation ID is available in the tool dispatch
path (dispatch() receives store/hebbian/persona_dir but no request/turn ID).
TTL fallback (_DEDUP_TTL_S=90) is used instead. Residual: a re-read >90s
later re-bills (rare, accepted); a re-read <90s in a new reply is wrongly
deduped (rare + low-harm since the dedup note points to prior content).
"""
from __future__ import annotations

import time

_DEDUP_TTL_S = 90.0
_seen: dict[str, float] = {}


def seen_recently(key: str, *, now: float | None = None) -> bool:
    now = time.monotonic() if now is None else now
    ts = _seen.get(key)
    return ts is not None and (now - ts) < _DEDUP_TTL_S


def mark(key: str, *, now: float | None = None) -> None:
    now = time.monotonic() if now is None else now
    # Ranged reads add one key per range (#590), so drop expired entries instead of keeping them forever.
    for stale in [k for k, ts in _seen.items() if (now - ts) >= _DEDUP_TTL_S]:
        del _seen[stale]
    _seen[key] = now


def forget(path_key: str) -> None:
    """Drop the keys of one path (a whole read and its ranges), for a read that returned nothing of a file that can now be read."""
    for key in [k for k in _seen if k.startswith(path_key)]:
        del _seen[key]


def reset() -> None:
    _seen.clear()
