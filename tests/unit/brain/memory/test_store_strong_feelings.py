"""`MemoryStore.list_active_with_strong_feelings` (#784 A4 item 4): the vocabulary crystallizer's narrower read.

It returns the active rows holding at least `min_count` numeric stored feelings at or above `min_value`, read in SQL through
`json_each`, so the crystallizer no longer loads every active memory. Synthetic in-memory stores only.
"""

from __future__ import annotations

import pytest

from brain.memory.store import Memory, MemoryStore


@pytest.mark.no_base_failure(reason="a platform guard: it checks the SQLite under the test run, not the brain's code, so it passes on any code")
def test_this_pythons_sqlite_has_json_each_in_the_core() -> None:
    """The read needs SQLite 3.38 or later (JSON functions built in). CI runs this on Linux, macOS and Windows; the bundled runtime's
    smoke step in `runtime-build.yml` checks the shipped one."""
    import sqlite3

    assert sqlite3.sqlite_version_info >= (3, 38)


def _add(store: MemoryStore, emotions: dict[str, float]) -> Memory:
    mem = Memory.create_new(content="x", memory_type="conversation", domain="us", emotions=emotions)
    store.create(mem, fold=False, check_names=False)
    return mem


def test_two_values_at_the_floor_are_in_and_one_strong_value_beside_a_weak_one_is_not() -> None:
    store = MemoryStore(":memory:")
    try:
        both = _add(store, {"ache": 6.0, "drift": 6.0})
        _add(store, {"ache": 9.0, "drift": 5.0})
        assert [m.id for m in store.list_active_with_strong_feelings(6.0)] == [both.id]
    finally:
        store.close()


def test_malformed_rows_arrays_strings_nested_values_and_inactive_rows_are_left_out_without_an_error() -> None:
    store = MemoryStore(":memory:")
    try:
        kept = _add(store, {"ache": 7.0, "drift": 8.0})
        for raw in ("{not json", "[7, 8]", '{"ache": "7", "drift": "8"}', '{"ache": {"x": 7}, "drift": [8, 9]}'):
            mem = _add(store, {"placeholder": 1.0})
            store._conn.execute("UPDATE memories SET emotions_json = ? WHERE id = ?", (raw, mem.id))
        inactive = _add(store, {"ache": 9.0, "drift": 9.0})
        store._conn.execute("UPDATE memories SET active = 0 WHERE id = ?", (inactive.id,))
        store._conn.commit()
        assert [m.id for m in store.list_active_with_strong_feelings(6.0)] == [kept.id]
    finally:
        store.close()


def test_rows_come_back_oldest_first_and_tied_times_by_id() -> None:
    """#786 hit a Windows-only order bug on tied timestamps: the read orders by `created_at`, then `id`, on every platform."""
    store = MemoryStore(":memory:")
    try:
        mems = [_add(store, {"ache": 7.0, "drift": 7.0}) for _ in range(4)]
        times = ["2026-01-02T00:00:00+00:00", "2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00", "2026-01-01T00:00:00+00:00"]
        for mem, when in zip(mems, times, strict=True):
            store._conn.execute("UPDATE memories SET created_at = ? WHERE id = ?", (when, mem.id))
        store._conn.commit()
        early = sorted(m.id for m, t in zip(mems, times, strict=True) if t.startswith("2026-01-01"))
        late = sorted(m.id for m, t in zip(mems, times, strict=True) if t.startswith("2026-01-02"))
        assert [m.id for m in store.list_active_with_strong_feelings(6.0)] == early + late
    finally:
        store.close()
