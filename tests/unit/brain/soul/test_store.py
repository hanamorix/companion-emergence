"""Tests for brain.soul.store.SoulStore."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain.soul.crystallization import Crystallization
from brain.soul.store import SoulStore


def _make_crystal(
    love_type: str = "romantic",
    resonance: int = 9,
    moment: str = "a test moment",
) -> Crystallization:
    return Crystallization(
        id=str(uuid.uuid4()),
        moment=moment,
        love_type=love_type,
        why_it_matters="because it matters",
        crystallized_at=datetime.now(UTC),
        who_or_what="hana",
        resonance=resonance,
    )


def _make_store() -> SoulStore:
    return SoulStore(":memory:")


def test_create_and_get_roundtrip() -> None:
    """create + get returns the same crystallization."""
    store = _make_store()
    c = _make_crystal()
    store.create(c)

    fetched = store.get(c.id)
    assert fetched is not None
    assert fetched.id == c.id
    assert fetched.moment == c.moment
    assert fetched.love_type == c.love_type
    assert fetched.resonance == c.resonance
    assert fetched.revoked_at is None
    store.close()


def test_list_active_excludes_revoked() -> None:
    """list_active does not include revoked crystallizations."""
    store = _make_store()
    active = _make_crystal(moment="active moment")
    revoked = _make_crystal(moment="revoked moment")
    store.create(active)
    store.create(revoked)
    store.mark_revoked(revoked.id, "test revocation")

    active_list = store.list_active()
    ids = [c.id for c in active_list]
    assert active.id in ids
    assert revoked.id not in ids
    store.close()


def test_list_revoked_includes_only_revoked() -> None:
    """list_revoked returns only the revoked crystallization."""
    store = _make_store()
    active = _make_crystal(moment="still active")
    revoked = _make_crystal(moment="was revoked")
    store.create(active)
    store.create(revoked)
    store.mark_revoked(revoked.id, "reason")

    revoked_list = store.list_revoked()
    ids = [c.id for c in revoked_list]
    assert revoked.id in ids
    assert active.id not in ids
    store.close()


def test_mark_revoked_moves_entry() -> None:
    """mark_revoked sets revoked_at and moves entry out of active list."""
    store = _make_store()
    c = _make_crystal()
    store.create(c)

    result = store.mark_revoked(c.id, "no longer relevant")
    assert result is not None
    assert result.revoked_at is not None
    assert result.revoked_reason == "no longer relevant"

    # Subsequent list_active should not return it
    active = store.list_active()
    assert all(x.id != c.id for x in active)
    store.close()


def test_count_returns_active_only() -> None:
    """count() reflects only active (non-revoked) crystallizations."""
    store = _make_store()
    c1 = _make_crystal(moment="one")
    c2 = _make_crystal(moment="two")
    c3 = _make_crystal(moment="three")
    for c in (c1, c2, c3):
        store.create(c)
    store.mark_revoked(c3.id, "test")

    assert store.count() == 2
    store.close()


def test_integrity_check_raises_on_corrupt_db(tmp_path: Path) -> None:
    """SoulStore raises BrainIntegrityError on corrupt SQLite file,
    immediately (no retry) — "this is not a sqlite file at all" produces
    SQLite's real "file is not a database" message, which is NOT on the
    shared transient allowlist (brain.health.integrity_retry)."""
    from brain.health.anomaly import BrainIntegrityError

    corrupt_path = tmp_path / "corrupt.db"
    corrupt_path.write_bytes(b"this is not a sqlite file at all")

    with pytest.raises(BrainIntegrityError):
        SoulStore(str(corrupt_path))


def test_soul_store_transient_disk_io_error_retries_then_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SoulStore routes through the SAME shared
    `brain.health.integrity_retry` helper as MemoryStore/HebbianMatrix/
    KindledLinkStore (orchestrator directive 2026-09-28: one shared helper so
    the allowlist can't drift between stores)."""
    import sqlite3

    from brain import dev_constants

    calls = {"n": 0}
    real_connect = sqlite3.connect

    class _FlakyConn(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):  # type: ignore[override]
            if isinstance(sql, str) and sql.strip() == "PRAGMA main.integrity_check":
                calls["n"] += 1
                if calls["n"] < dev_constants.SQLITE_INTEGRITY_CHECK_RETRY_ATTEMPTS:
                    raise sqlite3.OperationalError("disk I/O error")
            return super().execute(sql, *args, **kwargs)

    def _connect(*args, **kwargs):
        kwargs.setdefault("factory", _FlakyConn)
        return real_connect(*args, **kwargs)

    sleeps: list[float] = []
    monkeypatch.setattr("brain.health.integrity_retry.time", SimpleNamespace(sleep=sleeps.append))
    monkeypatch.setattr("brain.soul.store.sqlite3.connect", _connect)
    store = SoulStore(str(tmp_path / "soul.db"))
    store.close()
    assert calls["n"] == dev_constants.SQLITE_INTEGRITY_CHECK_RETRY_ATTEMPTS
    # one pause per failed attempt, each the configured delay (nothing really slept)
    assert sleeps == [dev_constants.SQLITE_INTEGRITY_CHECK_RETRY_DELAY_S] * (
        dev_constants.SQLITE_INTEGRITY_CHECK_RETRY_ATTEMPTS - 1
    )


def test_save_and_list_voice_evolution(tmp_path: Path) -> None:
    """save_voice_evolution persists a record; list_voice_evolution returns it."""
    from brain.soul.store import VoiceEvolution

    store = SoulStore(str(tmp_path / "crystallizations.db"))
    try:
        evolution = VoiceEvolution(
            id="ve_001",
            accepted_at="2026-05-11T14:32:04+00:00",
            diff="- old\n+ new",
            old_text="old",
            new_text="new",
            rationale="feels truer",
            evidence=["dream_a", "cryst_b"],
            audit_id="ia_001",
            user_modified=False,
        )
        store.save_voice_evolution(evolution)
        retrieved = store.list_voice_evolution()
        assert len(retrieved) == 1
        assert retrieved[0].id == "ve_001"
        assert retrieved[0].evidence == ["dream_a", "cryst_b"]
    finally:
        store.close()


def test_list_voice_evolution_chronological_order(tmp_path: Path) -> None:
    """list_voice_evolution returns records ordered by accepted_at ascending."""
    from brain.soul.store import VoiceEvolution

    store = SoulStore(str(tmp_path / "crystallizations.db"))
    try:
        for i, ts in enumerate(
            [
                "2026-01-01T00:00:00+00:00",
                "2026-03-15T00:00:00+00:00",
                "2026-05-11T00:00:00+00:00",
            ]
        ):
            store.save_voice_evolution(
                VoiceEvolution(
                    id=f"ve_{i}",
                    accepted_at=ts,
                    diff="",
                    old_text="",
                    new_text="",
                    rationale="",
                    evidence=[],
                    audit_id=f"ia_{i}",
                    user_modified=False,
                )
            )
        retrieved = store.list_voice_evolution()
        assert [v.id for v in retrieved] == ["ve_0", "ve_1", "ve_2"]
    finally:
        store.close()


def _schema_objects(db_path: Path) -> list[tuple]:
    """Every object in the database file, read through a separate connection."""
    import sqlite3

    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute("SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY name").fetchall()
    finally:
        conn.close()


def test_source_memory_reader_on_a_base_database_reads_nothing_and_writes_nothing(tmp_path: Path) -> None:
    """#371 C4(c): a database that never had a link has no side table. Opening it and asking for
    the linked memory ids returns [] and must NOT create the table, so no opener ever writes."""
    db = tmp_path / "crystallizations.db"
    store = SoulStore(db)
    store.create(_make_crystal())
    store.close()
    before = _schema_objects(db)
    # Positive precondition (stage-6 F4): merely opening a SoulStore must not create the side table. If the
    # DDL ever moved into _SCHEMA, `before` would already contain it and the equality below would pass blind.
    assert "crystallization_sources" not in {row[1] for row in before}

    store = SoulStore(db)
    try:
        assert store.list_active_source_memory_ids() == []
    finally:
        store.close()

    assert _schema_objects(db) == before


def test_link_source_memory_round_trip_is_idempotent_and_follows_revoke(tmp_path: Path) -> None:
    """#371: a link survives while ANY crystallization naming the memory is active, linking twice is
    harmless, and the read is sorted by memory id."""
    store = SoulStore(tmp_path / "crystallizations.db")
    try:
        a, b = _make_crystal(), _make_crystal()
        store.create(a)
        store.create(b)

        store.link_source_memory(a.id, "m-2")
        store.link_source_memory(a.id, "m-2")  # idempotent
        store.link_source_memory(b.id, "m-1")
        store.link_source_memory(b.id, "m-2")  # same memory, second crystallization
        assert store.list_active_source_memory_ids() == ["m-1", "m-2"]

        store.mark_revoked(a.id, "test")
        assert store.list_active_source_memory_ids() == ["m-1", "m-2"]  # m-2 is still linked via b

        store.mark_revoked(b.id, "test")
        assert store.list_active_source_memory_ids() == []
    finally:
        store.close()


def test_two_first_time_linkers_with_stale_schema_caches_both_succeed(tmp_path: Path) -> None:
    """#371 C5 (concurrency): both stores are opened BEFORE either links, so each holds a schema cache
    that does not contain the side table. A creates it; B (stale cache) then creates it again. With
    ``CREATE TABLE IF NOT EXISTS`` both links land. A plain ``CREATE TABLE`` would raise on B."""
    db = tmp_path / "crystallizations.db"
    store_a, store_b = SoulStore(db), SoulStore(db)
    try:
        a, b = _make_crystal(), _make_crystal()
        store_a.create(a)
        store_b.create(b)

        store_a.link_source_memory(a.id, "m-a")
        store_b.link_source_memory(b.id, "m-b")

        assert store_a.list_active_source_memory_ids() == ["m-a", "m-b"]
        assert store_b.list_active_source_memory_ids() == ["m-a", "m-b"]
    finally:
        store_a.close()
        store_b.close()


# The crystallizations DDL exactly as shipped before #371. An older brain only knows this table.
_BASE_CRYSTALLIZATIONS_DDL = """
CREATE TABLE crystallizations (
    id              TEXT PRIMARY KEY,
    moment          TEXT NOT NULL,
    love_type       TEXT NOT NULL,
    why_it_matters  TEXT NOT NULL,
    who_or_what     TEXT NOT NULL DEFAULT '',
    resonance       INTEGER NOT NULL DEFAULT 8,
    crystallized_at TEXT NOT NULL,
    permanent       INTEGER NOT NULL DEFAULT 1,
    revoked_at      TEXT,
    revoked_reason  TEXT NOT NULL DEFAULT ''
)
"""


def test_a_link_leaves_the_crystallizations_table_readable_by_an_older_brain(tmp_path: Path) -> None:
    """#371 C4(a)(b): linking must not change ``crystallizations`` at all. (a) its columns equal the
    pre-#371 DDL, compared against a reference table built from that literal DDL; (b) the pre-#371
    ``create()`` INSERT (explicit column list) and row mapper still work on a database that has a link."""
    import sqlite3

    db = tmp_path / "crystallizations.db"
    store = SoulStore(db)
    try:
        c = _make_crystal()
        store.create(c)
        store.link_source_memory(c.id, "m-1")
    finally:
        store.close()

    ref = sqlite3.connect(":memory:")
    ref.execute(_BASE_CRYSTALLIZATIONS_DDL)
    expected_columns = ref.execute("PRAGMA table_info(crystallizations)").fetchall()
    ref.close()

    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        actual_columns = [tuple(r) for r in conn.execute("PRAGMA table_info(crystallizations)")]
        assert actual_columns == expected_columns

        # the pre-#371 create() statement, verbatim
        conn.execute(
            """
            INSERT INTO crystallizations (
                id, moment, love_type, why_it_matters, who_or_what,
                resonance, crystallized_at, permanent, revoked_at, revoked_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("old-brain-row", "m", "craft", "w", "", 8, "2026-01-01T00:00:00+00:00", 1, None, ""),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM crystallizations WHERE id = ?", ("old-brain-row",)).fetchone()
        old = _pre_371_row_to_crystal(row)
        assert (old.id, old.moment, old.love_type, old.why_it_matters) == ("old-brain-row", "m", "craft", "w")
        assert (old.who_or_what, old.resonance, old.permanent, old.revoked_at, old.revoked_reason) == ("", 8, True, None, "")
    finally:
        conn.close()


def _pre_371_row_to_crystal(row) -> Crystallization:
    """``brain.soul.store._row_to_crystal`` exactly as shipped before #371 (named columns only)."""
    from brain.soul.crystallization import _coerce_utc

    crystallized_at = _coerce_utc(row["crystallized_at"])
    revoked_at = _coerce_utc(row["revoked_at"]) if row["revoked_at"] else None

    return Crystallization(
        id=row["id"],
        moment=row["moment"],
        love_type=row["love_type"],
        why_it_matters=row["why_it_matters"],
        crystallized_at=crystallized_at,
        who_or_what=row["who_or_what"] or "",
        resonance=int(row["resonance"]),
        permanent=bool(row["permanent"]),
        revoked_at=revoked_at,
        revoked_reason=row["revoked_reason"] or "",
    )


def test_list_active_page_is_newest_first_with_a_total_order() -> None:
    """#596: pages walk every active row exactly once, even on shared timestamps."""
    store = _make_store()
    same = datetime(2026, 1, 1, tzinfo=UTC)
    crystals = [
        Crystallization(
            id=str(uuid.uuid4()),
            moment=f"m{i}",
            love_type="craft",
            why_it_matters="w",
            crystallized_at=same if i < 6 else datetime(2026, 2, i, tzinfo=UTC),
        )
        for i in range(10)
    ]
    for c in crystals:
        store.create(c)
    store.mark_revoked(crystals[0].id, "test")

    pages = [store.list_active_page(offset=o, limit=3) for o in range(0, 12, 3)]
    seen = [c.id for page in pages for c in page]
    assert len(seen) == len(set(seen)) == 9
    assert set(seen) == {c.id for c in crystals[1:]}
    stamps = [c.crystallized_at for page in pages for c in page]
    assert stamps == sorted(stamps, reverse=True)
    store.close()
