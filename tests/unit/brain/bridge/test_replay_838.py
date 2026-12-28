"""#838 step 24b (spec 8.7 step 3, A-12; build answers B15LOG, B17, B18): the repair replays the pair's change logs onto the
verified copies.

Synthetic persona "bob" only, built with the real stores and the real hourly copy. The start of the bridge is recorded, never
run.
"""

from __future__ import annotations

import contextlib
import errno
import json
import random
import shutil
import sqlite3
import sys
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain import dev_constants
from brain.bridge import db_repair
from brain.engines import dedup_sweep
from brain.forgetting import graveyard
from brain.forgetting.salience import SalienceInputs
from brain.health import damage_note, db_copy, question_notice, unreadable
from brain.health.anomaly import BrainIntegrityError
from brain.health.sidecar_sweep import kept_until, sweep_stale_sidecars
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import Memory, MemoryStore
from brain.recovery import engine as recovery
from brain.recovery import source_reader
from brain.utils import sqlite_open
from brain.utils.time import _filename_safe_timestamp, local_display, to_local
from tests.unit.brain.bridge.test_db_repair_838 import (
    PAIR,
    RECORD,
    Killed,
    _damage,
    _fail_nth,
    _kept,
    _killed_at_the_question,
    _new_process,
    _no_sleep,
    _note,
    _remember,
    _rows,
    _stage,
    _write_note,
    persona,
    starts,
)

__all__ = ["persona", "starts"]  # the fixtures

LOGS = {"memories.db": "memories_changes", "hebbian.db": "hebbian_changes"}
NOT_COMPARED = {"cluster_id", "cluster_model_id"}  # the clustering is the copy's after a restore (8.4)
_INPUTS = SalienceInputs(emotion=0.0, hebbian=0.0, recall=0.0, soul=0.0, freshness=0.0)
_HELD_MOVE = pytest.mark.skipif(sys.platform == "win32", reason="a held file cannot be moved on Windows, so the log stays")


def _log_path(persona: Path, name: str) -> Path:
    return persona / dev_constants.CHANGE_LOG_DIRNAME / f"{LOGS[name]}.db"


def _sql(path: Path, *statements: str) -> list[tuple]:
    """Statements through a plain connection (nothing is recorded); the last one's rows."""
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        rows: list[tuple] = []
        for statement in statements:
            rows = conn.execute(statement).fetchall()
        return rows


def _state(persona: Path) -> dict:
    """Every recorded row of the pair as (storage class, bytes or number) pairs, the rowid included."""
    state = {}
    for name in PAIR:
        with closing(sqlite3.connect(persona / name)) as conn:
            tables = [
                row[1]
                for row in conn.execute("PRAGMA main.table_list").fetchall()
                if row[2] == "table" and not row[1].startswith("sqlite_") and row[1] != "cluster_centroids"
            ]
            columns = {
                table: [c[1] for c in conn.execute(f'PRAGMA table_info("{table}")') if c[1] not in NOT_COMPARED]
                for table in tables
            }
            conn.text_factory = bytes
            for table in tables:
                picked = ", ".join(f'typeof("{c}"), "{c}"' for c in columns[table])
                # INSERT OR REPLACE replays as a delete and an insert, which can take another rowid; nothing reads this one
                rowid = "0" if table == "cost_series_verdicts" else "rowid"
                found = conn.execute(f'SELECT {rowid}, {picked} FROM "{table}"').fetchall()
                state[(name, table)] = sorted(found, key=repr)
    return state


def _copy(persona: Path) -> dict:
    """Publish the hourly copy of the pair and return what it holds."""
    assert db_copy.copy_databases(persona)
    return _state(persona)


def _repair(persona: Path) -> None:
    _new_process()
    db_repair.run_repair(persona, sleep=_no_sleep)


def _actions(persona: Path) -> set[str]:
    return {r["action"] for r in _rows(persona) if r["file"] in PAIR}


def _assert_replayed(persona: Path, expected: dict, starts: list) -> None:
    assert _note(persona) is None and len(starts) == 1
    assert _state(persona) == expected
    assert "database_restored" in _actions(persona) and "restored_without_replay" not in _actions(persona)
    for name in PAIR:
        assert _log_path(persona, name).exists() and not _kept(persona, f"change_log/{LOGS[name]}.db"), "the logs stay"
    _assert_usable(persona)


def _assert_usable(persona: Path, stops: list | None = None) -> None:
    """The next process's opens find nothing lost and can write."""
    _new_process()
    before = len(_rows(persona))
    _remember(persona, "after the repair")
    assert _note(persona) is None, "the log and the counter agree"
    assert [r for r in _rows(persona)[before:] if r["action"] != "kept_aside"] == []


def _walk(persona: Path, seed: int, steps: int) -> None:
    """Every kind of write the two stores make, in random order (A-12)."""
    rng = random.Random(seed)
    with closing(MemoryStore(persona / "memories.db")) as store, closing(HebbianMatrix(persona / "hebbian.db")) as links:

        def ids(state: str | None = None) -> list[str]:
            where = f" WHERE state = '{state}'" if state else ""
            return [row[0] for row in store._conn.execute(f"SELECT id FROM memories{where} ORDER BY rowid")]

        def create() -> None:
            memory = Memory.create_new(
                content=f"m{rng.random()}", memory_type="event", domain="d", emotions={"joy": rng.random() * 9}
            )
            store.create(memory)

        def update() -> None:
            store.update(rng.choice(ids()), content=f"u{rng.random()}", importance=rng.random())

        def fade() -> None:
            if active := ids("active"):
                store.fade(rng.choice(active), summary="faded")

        def unfade() -> None:
            if fading := ids("fading"):
                store.unfade(rng.choice(fading))

        def hard_delete() -> None:
            gone = rng.choice(ids())
            store.hard_delete(gone)
            links.remove_memory(gone)

        def link() -> None:
            a, b = rng.sample(ids(), 2)
            links.strengthen(a, b, delta=rng.random())

        def cost() -> None:
            now = 1000.0 + rng.random()
            samples = [(rng.randrange(1, 9), rng.random(), now)]
            store.record_cost_samples("s", "h", "k", samples, now=now, window_seconds=0.5)

        def verdict() -> None:
            store.save_cost_verdict("s", "h", f"k{rng.randrange(2)}", 5.0 + rng.random(), 1, now=6.0, window_seconds=100.0)

        def calibration() -> None:
            store.log_calibration_sample("q", ["a"], [rng.random()], "model")

        acts = [
            update,
            fade,
            unfade,
            hard_delete,
            link,
            cost,
            verdict,
            calibration,
            lambda: store.bump_recall(rng.choice(ids()), 0.5),
            lambda: store.get(rng.choice(ids()), bump=True),
            lambda: links.decay_all(0.05),
            lambda: links.garbage_collect(0.1),
        ]
        for _ in range(steps):
            if len(ids()) < 3 or rng.random() < 0.2:
                create()
            else:
                rng.choice(acts)()


def _zero_a_table_page(path: Path, table: str = "memories") -> None:
    _sql(path, "PRAGMA wal_checkpoint(TRUNCATE)")  # so that nothing is lost with the files beside it
    for suffix in ("-wal", "-shm"):
        path.with_name(path.name + suffix).unlink(missing_ok=True)
    root = _sql(path, f"SELECT rootpage FROM sqlite_master WHERE name = '{table}'")[0][0]
    size = _sql(path, "PRAGMA page_size")[0][0]
    data = bytearray(path.read_bytes())
    data[(root - 1) * size : root * size] = b"\xa5" * size
    path.write_bytes(data)


@pytest.mark.parametrize("how", [_damage, _zero_a_table_page], ids=["no-database", "table-page"])
def test_a_restore_with_replay_equals_the_database_that_was_never_damaged(persona, starts, monkeypatch, how):
    _walk(persona, 1, 40)
    _copy(persona)
    _walk(persona, 2, 150)
    expected = _state(persona)
    assert expected != _state_of_copies(persona)
    how(persona / "memories.db")
    _write_note(persona)
    for owner, methods in ((MemoryStore, "create update fade unfade hard_delete bump_recall get"), (HebbianMatrix, "strengthen")):
        for method in methods.split():
            monkeypatch.setattr(owner, method, _no_store_method)

    _repair(persona)

    monkeypatch.undo()
    monkeypatch.setenv("KINDLED_HOME", str(persona.parent.parent))
    _assert_replayed(persona, expected, starts)


def _no_store_method(*args, **kwargs):
    raise AssertionError("the replay is plain SQL")


def test_a_new_log_beside_a_counter_that_can_be_read_is_replayed(persona, starts):
    """#838 B99 row 22: the damaged file's counter says that nothing changed since the copy."""
    _remember(persona, "old")
    expected = _copy(persona)
    shutil.rmtree(persona / dev_constants.CHANGE_LOG_DIRNAME)
    MemoryStore(persona / "memories.db").close()  # an open makes the logs anew
    HebbianMatrix(persona / "hebbian.db").close()
    _zero_a_table_page(persona / "memories.db")
    _write_note(persona)
    _repair(persona)
    _assert_replayed(persona, expected, starts)


def _open(persona: Path, name: str) -> None:
    (MemoryStore if name == "memories.db" else HebbianMatrix)(persona / name).close()


def _info(persona: Path, name: str) -> list[str]:
    return [entry["why"] for entry in question_notice.read(persona)["info"] if entry["file"] == name]


@pytest.mark.parametrize(
    ("name", "log_kept", "killed"),
    [
        ("memories.db", True, None),
        ("memories.db", False, None),
        ("hebbian.db", True, None),
        ("memories.db", True, (db_repair, "_report")),
        ("memories.db", True, (damage_note, "remove_note")),
    ],
    ids=[
        "behind-its-log",
        "behind-the-newest-copy",
        "hebbian",
        "repair-killed-after-the-swap",
        "repair-killed-after-the-notice",
    ],
)
def test_an_older_database_put_back_by_hand_is_restored_over_and_the_row_says_so(
    persona, starts, _no_real_stop, monkeypatch, name, log_kept, killed
):
    """And the window's notice (S205): once, with the kept file's place and day and the way back, until it is closed."""
    _remember(persona, "old")
    _new_process()
    older = (persona / name).read_bytes()
    _remember(persona, "newer")
    expected = _copy(persona)
    for suffix in ("-wal", "-shm"):
        (persona / f"{name}{suffix}").unlink(missing_ok=True)
    (persona / name).write_bytes(older)
    if not log_kept:
        shutil.rmtree(persona / dev_constants.CHANGE_LOG_DIRNAME)
    _new_process()

    with pytest.raises(BrainIntegrityError):
        _open(persona, name)
    assert _note(persona)["older"] == name
    if killed:  # the run that follows keeps the restored file aside too, and must still name the older one
        with monkeypatch.context() as patch:
            _stage(patch, *killed, 1, Killed())
            with pytest.raises(Killed):
                _repair(persona)
    _repair(persona)

    action = "database_restored" if log_kept else "restored_without_replay"
    details = {r["file"]: r["detail"] for r in _rows(persona) if r["action"] == action}
    head = "the database was older than the app's own records of it; the older file is kept at "
    assert details[name].startswith(head)
    assert "; restored from the backup of " in details[name]
    assert (", with the changes recorded after it" in details[name]) == log_kept
    kept = details[name].removeprefix(head).split(";")[0]
    assert (persona / kept).read_bytes() == older
    assert details["hebbian.db" if name == "memories.db" else "memories.db"].startswith("restored from the backup of ")
    assert _state(persona) == expected

    (why,) = _info(persona, name)
    copied = json.loads((persona / RECORD).read_text(encoding="utf-8"))[name]["copied_at"]
    deleted_after = kept_until(Path(kept).parts[1])
    assert "older than the app's own records of it" in why
    assert f"replaced it with the hourly copy of {local_display(copied)}" in why
    assert ("redid the changes saved since then" in why) == log_kept
    assert ("could not be redone" in why) != log_kept
    assert f"kept at {persona / kept} until {to_local(deleted_after).date().isoformat()}, then deleted." in why
    assert "quit the app" in why and "Make an empty folder" in why
    offers = [e["question"] for e in question_notice.read(persona)["files"].values()]
    assert offers == ([] if log_kept else [question_notice.ADD_BACK])
    # the day is the sweep's
    sweep_stale_sidecars(persona, now=deleted_after - timedelta(hours=1))
    assert (persona / kept).exists()
    sweep_stale_sidecars(persona, now=deleted_after + timedelta(hours=1))
    assert not (persona / kept).exists()

    question_notice.add_info(persona, name, "could not")
    assert _info(persona, name) == [why, "could not"]
    request = persona / f"{dev_constants.QUESTION_REQUEST_PREFIX}1000000000000.json"
    request.write_text(json.dumps({"question": "replace", "answer": "close", "files": [name]}), encoding="utf-8")
    unreadable.answer_requests(persona)
    assert _info(persona, name) == []


def _record_unreadable(monkeypatch) -> None:
    def refused(db_path, dry_reads=None):
        raise PermissionError("no right to read the pair record")

    monkeypatch.setattr(sqlite_open, "newest_copy_counter", refused)


def _log_held_on_windows(monkeypatch) -> None:
    held = sqlite3.OperationalError("unable to open database file")
    held.sqlite_errorcode = sqlite3.SQLITE_CANTOPEN
    real, calls = sqlite_open._log_high_water, []

    def refused(conn, log):
        calls.append(log)
        if len(calls) == 1:
            raise held
        return real(conn, log)

    monkeypatch.setattr(sqlite_open, "_log_high_water", refused)
    monkeypatch.setattr(unreadable, "read_fault", lambda path: OSError(errno.EBUSY, "in use"))


@pytest.mark.parametrize(
    ("spoil", "behind"),
    [
        pytest.param(_record_unreadable, True, id="record-unreadable-log-ahead"),
        pytest.param(_record_unreadable, False, id="record-unreadable-sound"),
        pytest.param(_log_held_on_windows, True, id="log-held"),
    ],
)
def test_a_comparison_that_cannot_be_made_never_passes(persona, starts, _no_real_stop, monkeypatch, spoil, behind):
    """An unreadable pair record, or a held change log, is a failed attempt, whatever the database then turns out to be."""
    _remember(persona, "old")
    _new_process()
    older = (persona / "memories.db").read_bytes()
    _remember(persona, "newer")
    _copy(persona)
    if behind:
        for suffix in ("-wal", "-shm"):
            (persona / f"memories.db{suffix}").unlink(missing_ok=True)
        (persona / "memories.db").write_bytes(older)
    _write_note(persona)
    waited: list = []

    with monkeypatch.context() as patch:

        def sleep(seconds: float) -> None:
            waited.append(_note(persona)["state"])
            assert len(waited) < 3, "still failing"
            patch.undo()  # the fault passes

        spoil(patch)
        _new_process()
        db_repair.run_repair(persona, sleep=sleep)

    assert waited == ["failed"] and _note(persona) is None
    assert ("damage_not_found" in [r["action"] for r in _rows(persona)]) == (not behind)
    with closing(sqlite3.connect(persona / "memories.db")) as conn:
        assert sorted(row[0] for row in conn.execute("SELECT content FROM memories")) == ["newer", "old"]


@pytest.mark.parametrize(
    ("noted", "damaged", "said"),
    [
        pytest.param(None, False, "memories.db", id="found-by-the-look"),
        pytest.param("hebbian.db", True, None, id="not-found-again"),
    ],
)
def test_the_note_s_older_is_what_the_look_finds(persona, starts, _no_real_stop, noted, damaged, said):
    _remember(persona, "old")
    _new_process()
    older = (persona / "memories.db").read_bytes()
    _remember(persona, "newer")
    _copy(persona)
    if damaged:
        _damage(persona / "memories.db")
    else:
        for suffix in ("-wal", "-shm"):
            (persona / f"memories.db{suffix}").unlink(missing_ok=True)
        (persona / "memories.db").write_bytes(older)
    damage_note.write_note(persona, list(PAIR), "test", older=noted)

    _repair(persona)

    told = [r["file"] for r in _rows(persona) if r["detail"].startswith("the database was older")]
    assert told == ([said] if said else [])


def test_a_notice_without_the_kept_place_names_the_folder_and_no_day(persona, starts, _no_real_stop, monkeypatch):
    _remember(persona, "old")
    _copy(persona)
    _damage(persona / "memories.db")  # not compared, so the finder's "older" stays
    damage_note.write_note(persona, list(PAIR), "test", older="memories.db")
    monkeypatch.setattr(damage_note, "set_older_kept", lambda *args: None)  # as a note that cannot be written leaves it

    _repair(persona)

    (why,) = _info(persona, "memories.db")
    assert f"kept at {persona / dev_constants.DAMAGED_FILES_DIRNAME} for 14 days" in why


@pytest.mark.parametrize("cause", ["another-finder-wrote-the-note", "the-notice-cannot-be-written"])
def test_a_repair_without_a_notice_still_ends(persona, starts, _no_real_stop, monkeypatch, caplog, cause):
    _remember(persona, "old")
    _copy(persona)
    unwritable = cause == "the-notice-cannot-be-written"
    _damage(persona / "memories.db")
    damage_note.write_note(persona, list(PAIR), "test", older="memories.db" if unwritable else None)
    if unwritable:

        def full_disk(*args, **kwargs):
            raise OSError("no space left")

        monkeypatch.setattr(question_notice, "add_info", full_disk)

    _repair(persona)

    assert _note(persona) is None and len(starts) == 1
    assert question_notice.read(persona)["info"] == []
    assert ("could not tell the user that memories.db of bob was older" in caplog.text) == unwritable


def test_what_an_older_version_changed_is_lost_and_nothing_is_offered(persona, starts, _no_real_stop):
    """S196, what stays lost: a change of a memory both files hold, by a version without the change log."""
    _remember(persona, "old")
    expected = _copy(persona)
    _sql(persona / "memories.db", "UPDATE memories SET content = 'written by the older version'")
    _new_process()
    MemoryStore(persona / "memories.db").close()
    assert _note(persona) is None, "nothing is seen"
    _damage(persona / "memories.db")
    _write_note(persona)

    _repair(persona)

    assert _state(persona) == expected
    assert "database_restored" in _actions(persona) and "restored_without_replay" not in _actions(persona)
    assert not _offers(persona)


@pytest.mark.skipif(sys.platform == "win32", reason="a held file cannot be moved on Windows, so the log is not set aside")
def test_changes_written_into_a_moved_log_are_undone_and_nothing_is_offered(persona, starts, _no_real_stop):
    """S191, what stays lost: a change of a memory both files hold, by a process that held the damaged log and goes on writing
    into the moved file, in turns with the app."""
    _remember(persona, "held")
    _remember(persona, "app")
    _copy(persona)
    _new_process()

    def write(store: MemoryStore, content: str, value: float) -> None:
        store._conn.execute("UPDATE memories SET importance = ? WHERE content = ?", (value, content))  # one row change
        store._conn.commit()

    with closing(MemoryStore(persona / "memories.db")) as held:
        stamp = _filename_safe_timestamp(datetime.now(UTC))
        sqlite_open.set_change_log_aside(persona / "memories.db", persona, stamp)
        with closing(MemoryStore(persona / "memories.db")) as app:
            for value in (0.25, 0.75):
                write(app, "app", value)
                write(held, "held", value)
    before = _sql(persona / "memories.db", "SELECT importance FROM memories WHERE content = 'held'")
    assert before == [(0.75,)]
    _damage(persona / "memories.db")
    _write_note(persona)

    _repair(persona)

    assert "database_restored" in _actions(persona) and "restored_without_replay" not in _actions(persona)
    found = dict(_sql(persona / "memories.db", "SELECT content, importance FROM memories"))
    assert found["app"] == 0.75 and found["held"] != 0.75
    assert not _offers(persona)


# --- The comparison before a restore (B65) ---------------------------------------------------------------------------


def _offers(persona: Path) -> dict:
    files = question_notice.read(persona)["files"]
    return {name: entry for name, entry in files.items() if entry["question"] == question_notice.ADD_BACK}


def _memory_rows_row(persona: Path) -> str:
    (detail,) = [r["detail"] for r in _rows(persona) if r["action"] == "database_restored" and r["file"] == "memories.db"]
    return detail


def _ids(persona: Path) -> dict[str, str]:
    """Content to id of the memories in place."""
    return {content: mid for mid, content in _sql(persona / "memories.db", "SELECT id, content FROM memories")}


def _links(persona: Path) -> set[tuple]:
    return set(_sql(persona / "hebbian.db", "SELECT memory_a, memory_b FROM hebbian_edges"))


def _pair_of(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def _new(persona: Path, content: str) -> str:
    """A memory made by the app, recorded."""
    with closing(MemoryStore(persona / "memories.db")) as store:
        return store.create(Memory.create_new(content=content, memory_type="event", domain="d"))


def _link(persona: Path, a: str, b: str) -> None:
    with closing(HebbianMatrix(persona / "hebbian.db")) as links:
        links.strengthen(a, b, delta=0.2)


def _forget(persona: Path, mid: str) -> None:
    """As the forgetting pass does: the line first, then the row and its links."""
    with closing(MemoryStore(persona / "memories.db")) as store, closing(HebbianMatrix(persona / "hebbian.db")) as links:
        graveyard.append(persona, memory=store.get(mid, bump=False), salience_at_drop=0.0, inputs=_INPUTS,
                         lived_age_hours=1.0, reason="test")  # fmt: skip
        store.hard_delete(mid)
        links.remove_memory(mid)


def _merge_away(persona: Path, keep: str, drop: str) -> None:
    """As the dedup sweep does."""
    with closing(MemoryStore(persona / "memories.db")) as store:
        dedup_sweep._merge_pair(
            store, persona, dedup_sweep.Report(), keep=store.get(keep, bump=False), drop=store.get(drop, bump=False)
        )


def _plain_insert(persona: Path, mid: str, content: str) -> None:
    """A memory written with no record of it, as an older version of the app writes."""
    with closing(sqlite3.connect(persona / "memories.db", isolation_level=None)) as conn:
        conn.execute(
            "INSERT INTO memories (id, content, memory_type, domain, emotions_json, tags_json, created_at) "
            "VALUES (?, ?, 'event', 'd', '{}', '[]', ?)",
            (mid, content, datetime.now(UTC).isoformat()),
        )


def _older_version_wrote(persona: Path, old: str) -> tuple[set, set]:
    _plain_insert(persona, "by-older", "by the older version")
    _sql(persona / "hebbian.db", f"INSERT INTO hebbian_edges (memory_a, memory_b, weight) VALUES "
         f"('{_pair_of(old, 'by-older')[0]}', '{_pair_of(old, 'by-older')[1]}', 0.5)")  # fmt: skip
    return {"by the older version"}, {_pair_of(old, "by-older")}


def _into_a_moved_memories_log(persona: Path, old: str) -> tuple[set, set]:
    _new_process()
    with closing(MemoryStore(persona / "memories.db")) as held:
        stamp = _filename_safe_timestamp(datetime.now(UTC))
        sqlite_open.set_change_log_aside(persona / "memories.db", persona, stamp)
        _new(persona, "app before")
        held.create(Memory.create_new(content="held", memory_type="event", domain="d"))
        _new(persona, "app after")
    return {"held"}, set()


def _into_a_moved_links_log(persona: Path, old: str) -> tuple[set, set]:
    one, two, three = _ids(persona)["old"], _ids(persona)["second"], _ids(persona)["third"]
    _new_process()
    with closing(HebbianMatrix(persona / "hebbian.db")) as held:
        stamp = _filename_safe_timestamp(datetime.now(UTC))
        sqlite_open.set_change_log_aside(persona / "hebbian.db", persona, stamp)
        _link(persona, one, two)
        held.strengthen(two, three, delta=0.2)
        _link(persona, one, two)
    return set(), {_pair_of(two, three)}


def _brought_back_by_an_older_recover(persona: Path, old: str) -> tuple[set, set]:
    """A forgotten memory, back under its id with its last access set, written with no record; the other forgotten one, back as
    it was before it was forgotten, stays out."""
    second, third = _ids(persona)["second"], _ids(persona)["third"]
    rows = {mid: _sql(persona / "memories.db", f"SELECT * FROM memories WHERE id = '{mid}'")[0] for mid in (second, third)}
    for mid in rows:
        _forget(persona, mid)
    with closing(sqlite3.connect(persona / "memories.db", isolation_level=None)) as conn:
        for row in rows.values():
            conn.execute(f"INSERT INTO memories VALUES ({', '.join('?' * len(row))})", row)
        conn.execute("UPDATE memories SET last_accessed_at = ? WHERE id = ?", (datetime.now(UTC).isoformat(), second))
    return {"second"}, set()


@pytest.mark.parametrize(
    "unrecorded",
    [
        _older_version_wrote,
        pytest.param(_into_a_moved_memories_log, marks=_HELD_MOVE),
        pytest.param(_into_a_moved_links_log, marks=_HELD_MOVE),
        _brought_back_by_an_older_recover,
    ],
)
def test_what_no_record_holds_is_found_offered_and_brought_back(persona, starts, _no_real_stop, unrecorded):
    """A-31: a full replay leaves these out; the damaged file still shows them."""
    old = _new(persona, "old")
    second = _new(persona, "second")
    _new(persona, "third")
    _link(persona, old, second)
    _copy(persona)
    memories, links = unrecorded(persona, old)
    # damaged in a table the comparison does not read, so the links in place still pass their look
    _zero_a_table_page(persona / "memories.db", "cluster_centroids")
    _write_note(persona)

    _repair(persona)

    assert memories.isdisjoint(_ids(persona)) and links.isdisjoint(_links(persona)), "the replay did not have them"
    held = f"{len(memories)} {'memory' if len(memories) == 1 else 'memories'} and {len(links)} {'link' if len(links) == 1 else 'links'}"
    assert f"only the replaced file holds {held}" in _memory_rows_row(persona)
    assert "cannot be told" not in _memory_rows_row(persona)
    ((name, entry),) = _offers(persona).items()
    assert entry["compared"] == "yes"
    before = set(_ids(persona))
    words = recovery.add_back(persona, name)
    assert set(_ids(persona)) - before == memories and links <= _links(persona)
    for count, one, many in ((len(memories), "memory", "memories"), (len(links), "link between memories", "links between memories")):
        assert (f"{count} {one if count == 1 else many}" in words) == bool(count)
    assert "added back." in words


def _with_an_older_memories_file(persona: Path, mids: dict) -> None:
    """An older ``memories.db`` put back by hand: it holds what was forgotten and merged away since."""
    older = (persona / "memories.db").read_bytes()
    _copy(persona)
    _forget(persona, mids["second"])
    _merge_away(persona, mids["old"], mids["third"])
    _copy(persona)
    for suffix in ("-wal", "-shm"):
        (persona / f"memories.db{suffix}").unlink(missing_ok=True)
    (persona / "memories.db").write_bytes(older)


def _with_an_older_page(persona: Path, mids: dict) -> None:
    """A lost write brings the memories' table page back to before the deletions."""
    path = persona / "memories.db"
    _sql(path, "PRAGMA wal_checkpoint(TRUNCATE)")
    root = _sql(path, "SELECT rootpage FROM sqlite_master WHERE name = 'memories'")[0][0]
    size = _sql(path, "PRAGMA page_size")[0][0]
    page = path.read_bytes()[(root - 1) * size : root * size]
    _copy(persona)
    _forget(persona, mids["second"])
    _merge_away(persona, mids["old"], mids["third"])
    _sql(path, "PRAGMA wal_checkpoint(TRUNCATE)")
    data = bytearray(path.read_bytes())
    data[(root - 1) * size : root * size] = page
    path.write_bytes(data)


def _with_ordinary_deletions(persona: Path, mids: dict) -> None:
    _link(persona, mids["old"], mids["third"])
    _copy(persona)
    with closing(HebbianMatrix(persona / "hebbian.db")) as links:
        links.decay_all(0.1)  # one row of the log for every link (B64)
        links.garbage_collect(0.15)
    _forget(persona, mids["second"])
    _merge_away(persona, mids["old"], mids["third"])
    _zero_a_table_page(persona / "memories.db", "cluster_centroids")


def _with_a_changed_id(persona: Path, mids: dict) -> None:
    _copy(persona)
    _sql(persona / "memories.db", f"UPDATE memories SET id = 'changed by the fault' WHERE id = '{mids['second']}'")
    _zero_a_table_page(persona / "memories.db", "cluster_centroids")


def _with_an_older_links_file(persona: Path, mids: dict) -> None:
    """An older ``hebbian.db`` put back by hand shows a link that has weakened away since: links are not counted."""
    _link(persona, mids["second"], mids["third"])
    _sql(persona / "hebbian.db", "PRAGMA wal_checkpoint(TRUNCATE)")
    older = (persona / "hebbian.db").read_bytes()
    _copy(persona)
    with closing(HebbianMatrix(persona / "hebbian.db")) as links:
        links.decay_all(1.0)
        assert links.garbage_collect(0.01)
    _copy(persona)
    for suffix in ("-wal", "-shm"):
        (persona / f"hebbian.db{suffix}").unlink(missing_ok=True)
    (persona / "hebbian.db").write_bytes(older)


@pytest.mark.parametrize(
    ("life", "sure"),
    [
        (_with_an_older_memories_file, False),  # its counter is behind: it cannot be told apart from a cut -wal
        (_with_an_older_page, True),
        (_with_ordinary_deletions, True),
        (_with_a_changed_id, True),
        (_with_an_older_links_file, False),
    ],
)
def test_a_healthy_life_is_offered_nothing(persona, starts, _no_real_stop, life, sure):
    mids = {content: _new(persona, content) for content in ("old", "second", "third")}
    _link(persona, mids["old"], mids["second"])
    with closing(MemoryStore(persona / "memories.db")) as store:
        store.get(mids["second"])  # recalled; "third" never is
    life(persona, mids)
    _write_note(persona)

    _repair(persona)

    assert _note(persona) is None and not _offers(persona)
    row = _memory_rows_row(persona)
    assert ("only the replaced file holds 0 memories and 0 links" in row) is sure
    assert ("cannot be told" in row) is not sure


def test_a_cut_write_ahead_log_is_not_counted_as_nothing(persona, starts, _no_real_stop):
    """The ``-wal`` holds a write made after the copy and its header is damaged: SQLite drops it without a word."""
    _remember(persona, "old")
    _copy(persona)
    with closing(MemoryStore(persona / "memories.db")) as store:
        store.create(Memory.create_new(content="in the wal", memory_type="event", domain="d"))
        main = (persona / "memories.db").read_bytes()
        wal = (persona / "memories.db-wal").read_bytes()
    (persona / "memories.db").write_bytes(main)
    (persona / "memories.db-wal").write_bytes(bytes(32) + wal[32:])
    (persona / "memories.db-shm").unlink(missing_ok=True)
    _write_note(persona)

    _repair(persona)

    assert "in the wal" in _ids(persona), "the replay has it"
    assert "it cannot be told whether changes that were never recorded are lost" in _memory_rows_row(persona)
    assert not _offers(persona)


def _page_of_zeros(persona: Path, monkeypatch) -> None:
    _zero_a_table_page(persona / "memories.db")


def _cannot_be_opened(persona: Path, monkeypatch) -> None:
    _damage(persona / "memories.db")


def _comparison_raises(persona: Path, monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise RuntimeError("no")

    monkeypatch.setattr(recovery, "read_source_memories", fail)
    _zero_a_table_page(persona / "memories.db", "cluster_centroids")


def _already_begun(persona: Path, monkeypatch) -> None:
    """A repair process that was killed after it had begun: what lies in place can be its own copy."""
    _zero_a_table_page(persona / "memories.db", "cluster_centroids")
    _write_note(persona)
    damage_note.set_begun(persona, PAIR)


@pytest.mark.parametrize("damage", [_page_of_zeros, _cannot_be_opened, _comparison_raises, _already_begun])
def test_a_comparison_that_tells_nothing_says_so_and_the_repair_ends(persona, starts, _no_real_stop, monkeypatch, damage):
    _remember(persona, "old")
    expected = _copy(persona)
    damage(persona, monkeypatch)
    if _note(persona) is None:
        _write_note(persona)

    _repair(persona)

    assert _note(persona) is None and len(starts) == 1 and _state(persona) == expected
    row = _memory_rows_row(persona)
    assert "it cannot be told whether changes that were never recorded are lost" in row and "replaced file holds" not in row
    assert not _offers(persona)


@pytest.mark.large_grid(reason="A-12: each kind of old file, put back before and after the first hourly copy", ids=8)
@pytest.mark.parametrize("copied", [False, True], ids=["before-the-first-copy", "after-it"])
@pytest.mark.parametrize(
    "spoil",
    [
        pytest.param(lambda db: None, id="sound"),
        pytest.param(lambda db: _zero_a_table_page(db, "cluster_centroids"), id="damaged"),
        pytest.param(lambda db: _sql(db, "DROP TABLE change_counter"), id="no-counter"),
        pytest.param(lambda db: _sql(db, "UPDATE change_counter SET seq = 'x'"), id="unreadable-counter"),
    ],
)
def test_an_old_memories_file_put_back_is_in_use_or_asked_about(persona, starts, _no_real_stop, spoil, copied):
    """A-12, B61: moved away, a new one made in its place and used, then put back by the notice's steps."""
    db, aside = persona / "memories.db", persona / "moved-away"
    _new(persona, "the old one")
    _link(persona, "x", "y")
    spoil(db)
    db.rename(aside)
    shutil.rmtree(persona / dev_constants.CHANGE_LOG_DIRNAME)
    _write_note(persona)
    _repair(persona)
    _new_process()
    _new(persona, "since")
    _new(persona, "since too")
    if copied:
        _copy(persona)
    for suffix in ("", "-wal", "-shm"):
        (persona / f"memories.db{suffix}").unlink(missing_ok=True)
    aside.rename(db)

    _new_process()
    with contextlib.suppress(BrainIntegrityError):
        MemoryStore(db).close()
    if _note(persona) is not None:
        with contextlib.suppress(Killed):
            db_repair.run_repair(persona, sleep=_killed_at_the_question)

    note = _note(persona)
    if note is not None:  # asked: the salvage of what reads of the old file
        assert "This can still be read: 1 memories" in note["words"]
        return
    for name in _offers(persona):
        recovery.add_back(persona, name)
    assert "the old one" in _ids(persona)


_EARLIER, _AT, _LATER = "2026-01-01T00:00:00+00:00", "2026-02-01T00:00:00+00:00", "2026-03-01T00:00:00+00:00"


@pytest.mark.parametrize(
    ("accessed", "lines", "deleted"),
    [
        (_EARLIER, [("forgotten", _AT)], True),
        (_EARLIER, [("dedup_sweep", _AT)], True),
        (_LATER, [("forgotten", _AT), ("dedup_sweep", _AT)], False),
        (None, [("forgotten", _AT)], True),
        ("", [("dedup_sweep", _AT)], True),
        ("2026-01-01T00:00:00", [("forgotten", _AT)], True),  # no time zone
        ("no date", [("forgotten", _AT)], False),
        (7, [("forgotten", _AT)], False),
        (_EARLIER, [("forgotten", "no date")], False),
        (None, [("forgotten", None)], False),
        (_EARLIER, [("merged_at_the_gate", _AT)], False),
        (_EARLIER, [], False),
        (_EARLIER, [("unreadable", _AT)], False),
    ],
)
def test_what_counts_as_deleted(persona, accessed, lines, deleted):
    for kind, when in lines:
        if kind in ("forgotten", "unreadable"):
            line = {"memory_id": "m", "forgotten_at_iso": when}
            path = persona / graveyard.GRAVEYARD_FILENAME
        else:
            line = {"reason": kind, "archived_at": when, "target": {"id": "m"}}
            path = persona / "consolidation_archive.jsonl"
        if kind == "unreadable":
            path.mkdir()  # a folder where the list belongs: it counts as empty
        else:
            with path.open("a", encoding="utf-8") as out:
                out.write(json.dumps(line) + "\n")
    plan = recovery.RestorePlan(missing={"m": None}, accessed={"m": accessed})

    recovery._leave_out_deleted(persona, plan)

    assert ("m" not in plan.missing) is deleted


@pytest.mark.parametrize("comparing", [True, False], ids=["comparison", "add-back"])
def test_the_comparison_gives_up_at_the_first_disk_fault(monkeypatch, comparing):
    """A disk error is not met again row by row (B65); the add-back reads on as before."""
    told: list = []

    def rows(conn, table, on_fault, columns):
        for _ in range(3):
            fault = sqlite3.OperationalError("disk I/O error")
            fault.sqlite_errorcode = sqlite3.SQLITE_IOERR
            told.append(fault)
            on_fault(fault)
        return iter(())

    monkeypatch.setattr(source_reader, "readable_rows", rows)
    unread: list[str] = []
    if comparing:
        with pytest.raises(sqlite3.OperationalError):
            source_reader._readable_rows(None, "memories", "*", unread, comparing, None)
    else:
        source_reader._readable_rows(None, "memories", "*", unread, comparing, None)
    assert (len(told), len(unread)) == ((1, 0) if comparing else (3, 3))


def _state_of_copies(persona: Path) -> dict:
    scratch = persona / "scratch"
    scratch.mkdir(exist_ok=True)
    for name in PAIR:
        shutil.copyfile(persona / f"{name}.bak1", scratch / name)
    state = _state(scratch)
    shutil.rmtree(scratch)
    return state


def _twenty_links_and_a_copy(persona: Path) -> None:
    _remember(persona, "seed")  # the pair: memories.db too
    with closing(HebbianMatrix(persona / "hebbian.db")) as links:
        for i in range(20):
            links.set_edge_weight(f"a{i:02}", "b", 0.5 + i / 7)
    _copy(persona)


def test_a_replay_over_decays_among_other_changes_gives_the_same_weights(persona, starts):
    _twenty_links_and_a_copy(persona)
    with closing(HebbianMatrix(persona / "hebbian.db")) as links:
        links.strengthen("a00", "b", delta=0.3)
        links.decay_all(0.001)
        assert links.garbage_collect(0.7) > 0
        links.decay_all(1 / 7)
        links.ensure_edge("new", "b", 0.25)
        links.set_edge_weight("a05", "b", 9.0)
        links.remove_memory("a06")
        links.decay_all(0.05)
    assert [op for _, op in _log_rows(persona, "hebbian.db")].count("decay") == 3
    expected = _state(persona)
    _damage(persona / "hebbian.db")
    _write_note(persona)

    _repair(persona)

    _assert_replayed(persona, expected, starts)


# The log after the copy: two changes, a decay, a change, two decays.
@pytest.mark.parametrize(
    ("lost", "replayed"),
    [((1,), True), ((3,), True), ((0, 1), False), ((2,), False), ((4,), False), ((5,), False)],
    ids=["one-before", "one-between", "two-before", "a-decay", "first-of-two-decays", "the-last-decay"],
)
def test_a_lost_change_beside_a_decay_is_gone_over_and_a_lost_decay_is_not(persona, starts, lost, replayed):
    _twenty_links_and_a_copy(persona)
    with closing(HebbianMatrix(persona / "hebbian.db")) as links:
        links.strengthen("a01", "b", delta=0.3)
        links.strengthen("a02", "b", delta=0.3)
        links.decay_all(0.001)
        links.strengthen("a03", "b", delta=0.3)
        links.decay_all(0.002)
        links.decay_all(0.003)
        untouched = links.weight("a19", "b")
    rows = _log_rows(persona, "hebbian.db")
    assert [op for _, op in rows] == ["update", "update", "decay", "update", "decay", "decay"]
    _drop_log_rows(persona, "hebbian.db", *[rows[i][0] for i in lost])
    _damage(persona / "hebbian.db")
    _write_note(persona)

    _repair(persona)

    assert ("restored_without_replay" not in _actions(persona)) == replayed
    with closing(HebbianMatrix(persona / "hebbian.db")) as links:
        assert links.weight("a19", "b") == (untouched if replayed else 0.5 + 19 / 7)


@pytest.mark.parametrize("readable", [True, False], ids=["counter-readable", "counter-unreadable"])
def test_a_decay_that_never_reached_the_log_stops_the_replay_while_the_counter_is_readable(persona, starts, readable):
    _twenty_links_and_a_copy(persona)
    with closing(HebbianMatrix(persona / "hebbian.db")) as links:
        links.strengthen("a01", "b", delta=0.3)
        links.decay_all(0.001)
    (before, _), (decay, _) = _log_rows(persona, "hebbian.db")[-2:]
    _drop_log_rows(persona, "hebbian.db", decay)
    _sql(_log_path(persona, "hebbian.db"), f"UPDATE sqlite_sequence SET seq = {before}")  # as if it was never written
    if readable:
        _zero_a_table_page(persona / "hebbian.db", "hebbian_edges")
    else:
        _damage(persona / "hebbian.db")
    _write_note(persona)

    _repair(persona)

    assert ("restored_without_replay" in _actions(persona)) == readable
    with closing(HebbianMatrix(persona / "hebbian.db")) as links:
        assert links.weight("a19", "b") == 0.5 + 19 / 7  # the span's weakening is left out either way


@pytest.mark.parametrize("amount", ["-0.5", "9e999", "'0.001x'", "NULL"], ids=["negative", "infinite", "text", "null"])
def test_a_decay_row_with_an_amount_no_decay_has_stops_the_replay(persona, starts, amount):
    _twenty_links_and_a_copy(persona)
    with closing(HebbianMatrix(persona / "hebbian.db")) as links:
        links.decay_all(0.001)
    _sql(_log_path(persona, "hebbian.db"), f"UPDATE hebbian_changes SET k0 = {amount} WHERE op = 'decay'")
    _damage(persona / "hebbian.db")
    _write_note(persona)

    _repair(persona)

    assert "restored_without_replay" in _actions(persona)
    with closing(HebbianMatrix(persona / "hebbian.db")) as links:
        assert links.weight("a19", "b") == 0.5 + 19 / 7


# Every value the log can hold, and keys of every kind (B15LOG).
_ODD = [
    "0.1 + 0.2",
    "1e-300",
    "1.7976931348623157e308",
    "3.0",
    "9e999",
    "4611686018427387905",
    "'a' || char(0) || 'b'",
    "CAST(x'ff00fe' AS TEXT)",
    "x''",
    "NULL",
    "x'00ff'",
    "'12'",
]


def test_the_replay_keeps_every_storage_class_and_value_whatever_the_key(persona, starts):
    _remember(persona, "old")
    db = persona / "memories.db"
    tables = (
        "CREATE TABLE odd (id INTEGER PRIMARY KEY, t TEXT, n INTEGER, x)",
        "CREATE TABLE pairs (a BLOB, b TEXT, w REAL, PRIMARY KEY (a, b))",
        "CREATE TABLE bare (x)",
    )
    _sql(db, *tables)
    _new_process()
    _copy(persona)
    profile = sqlite_open.OpenProfile(5.0, record_changes=True)
    with closing(sqlite_open.open_store_connection(db, caller="test", integrity_check=False, profile=profile)) as conn:
        for value in _ODD:
            conn.execute(f"INSERT INTO odd (t, n, x) VALUES ({value}, {value}, {value})")
            conn.execute(f"INSERT INTO bare VALUES ({value})")
        conn.execute("INSERT INTO pairs VALUES (x'01', NULL, 0.5), (x'02', 'q', 1.5)")
        conn.execute("UPDATE pairs SET w = 2.5 WHERE b IS NULL")
        conn.execute("UPDATE pairs SET a = x'03' WHERE b = 'q'")  # a changed key
        conn.execute("UPDATE bare SET x = 'two' WHERE x IS NULL")
        conn.execute("DELETE FROM bare WHERE rowid = 1")
        conn.execute("INSERT OR REPLACE INTO odd (id, t) VALUES (2, 'replaced')")
        conn.commit()
    expected = _state(persona)
    _damage(db)
    _write_note(persona)

    _repair(persona)

    _assert_replayed(persona, expected, starts)


def test_a_column_a_newer_version_added_is_there_for_the_replay(persona, starts):
    _remember(persona, "old")
    _copy(persona)
    _remember(persona, "newer")
    expected = _state(persona)
    # the copy as an older version would have made it, without the column; the record follows its size
    _sql(persona / "memories.db.bak1", "ALTER TABLE memories DROP COLUMN content_snapshot", "VACUUM")
    record = json.loads((persona / dev_constants.DB_PAIR_RECORD_FILENAME).read_text(encoding="utf-8"))
    record["memories.db"]["size"] = (persona / "memories.db.bak1").stat().st_size
    (persona / dev_constants.DB_PAIR_RECORD_FILENAME).write_text(json.dumps(record), encoding="utf-8")
    _damage(persona / "memories.db")
    _write_note(persona)

    _repair(persona)

    assert "restored_without_replay" not in _actions(persona)
    assert _state(persona)[("memories.db", "memories")][-1][:3] == expected[("memories.db", "memories")][-1][:3]
    assert len(_state(persona)[("memories.db", "memories")]) == 2


def _log_rows(persona: Path, name: str) -> list[tuple]:
    return _sql(_log_path(persona, name), f"SELECT seq, op FROM {LOGS[name]} ORDER BY seq")


def _drop_log_rows(persona: Path, name: str, *seqs: int) -> None:
    _sql(_log_path(persona, name), f"DELETE FROM {LOGS[name]} WHERE seq IN ({', '.join(map(str, seqs))})")


@pytest.mark.parametrize("lost", ["the-insert-of-a-memory-updated-later", "an-update-in-the-middle", "the-last"])
def test_one_lost_change_is_gone_over(persona, starts, lost):
    _remember(persona, "old")
    _copy(persona)
    with closing(MemoryStore(persona / "memories.db")) as store:
        store.create(Memory.create_new(content="first", memory_type="event", domain="d"))
    profile = sqlite_open.OpenProfile(5.0, record_changes=True)
    db = persona / "memories.db"
    with closing(sqlite_open.open_store_connection(db, caller="test", integrity_check=False, profile=profile)) as conn:
        for change in ("importance = 0.25", "content = 'second'"):
            conn.execute(f"UPDATE memories SET {change} WHERE content = 'first'")
        conn.commit()
    seqs = [seq for seq, _ in _log_rows(persona, "memories.db")]
    expected = _state(persona)
    at = ["the-insert-of-a-memory-updated-later", "an-update-in-the-middle", "the-last"].index(lost)
    _drop_log_rows(persona, "memories.db", seqs[-3:][at])
    _damage(db)
    _write_note(persona)

    _repair(persona)

    found = _sql(db, "SELECT content, importance FROM memories ORDER BY rowid")
    assert found[-1][0] == ("first" if lost == "the-last" else "second") and found[-1][1] == 0.25
    assert "restored_without_replay" not in _actions(persona)
    if lost != "the-last":
        assert _state(persona) == expected
    _assert_usable(persona)


def _two_in_a_row(persona: Path) -> None:
    seqs = [seq for seq, _ in _log_rows(persona, "hebbian.db")]
    _drop_log_rows(persona, "hebbian.db", *seqs[-3:-1])


def _the_last_two(persona: Path) -> None:
    seqs = [seq for seq, _ in _log_rows(persona, "hebbian.db")]
    _drop_log_rows(persona, "hebbian.db", *seqs[-2:])


def _the_damaged_file_is_ahead(persona: Path) -> None:
    _sql(persona / "memories.db", "UPDATE change_counter SET seq = seq + 2")


def _no_log(persona: Path) -> None:
    _log_path(persona, "hebbian.db").unlink()


def _log_that_is_no_database(persona: Path) -> None:
    _damage(_log_path(persona, "hebbian.db"))


def _empty_log(persona: Path) -> None:
    _log_path(persona, "hebbian.db").write_bytes(b"")


def _a_file_where_the_log_folder_belongs(persona: Path) -> None:
    shutil.rmtree(persona / dev_constants.CHANGE_LOG_DIRNAME)
    (persona / dev_constants.CHANGE_LOG_DIRNAME).write_bytes(b"")


def _a_folder_where_a_log_belongs(persona: Path) -> None:
    _log_path(persona, "hebbian.db").unlink()
    _log_path(persona, "hebbian.db").mkdir()


def _row_that_cannot_be_applied(persona: Path) -> None:
    """The last row of the second file, so that the first has applied in full and the second in part: the replay fails halfway."""
    _sql(_log_path(persona, "hebbian.db"), "UPDATE hebbian_changes SET op = 'bogus' WHERE seq = (SELECT max(seq) FROM hebbian_changes)")


def _column_the_copy_does_not_have(persona: Path) -> None:
    _sql(_log_path(persona, "hebbian.db"), "UPDATE hebbian_layouts SET cols = json_insert(cols, '$[#]', 'unknown')")


def _a_row_twice(persona: Path) -> None:
    """A second insert of a row that is there under another layout key cannot break anything; a NULL where none is allowed can."""
    _sql(_log_path(persona, "memories.db"), "UPDATE memories_changes SET v1 = NULL WHERE op = 'insert'")


@pytest.mark.parametrize(
    "spoil",
    [
        _two_in_a_row,
        _the_last_two,
        _the_damaged_file_is_ahead,
        _no_log,
        _log_that_is_no_database,
        _empty_log,
        _a_file_where_the_log_folder_belongs,
        _a_folder_where_a_log_belongs,
        _row_that_cannot_be_applied,
        _column_the_copy_does_not_have,
        _a_row_twice,
    ],
    ids=lambda spoil: spoil.__name__.strip("_"),
)
def test_a_replay_that_cannot_run_in_full_restores_the_copy_alone(persona, starts, spoil):
    _remember(persona, "old")
    _copy(persona)
    for text in ("newer", "newest", "latest"):  # three log rows after the copy in each file
        _remember(persona, text)
    copies = _state_of_copies(persona)
    spoil(persona)
    _damage(persona / "hebbian.db")  # memories.db stays readable, so its counter is
    _write_note(persona)

    _repair(persona)

    assert _note(persona) is None and len(starts) == 1
    assert _state(persona) == copies, "nothing of either log is in"
    assert "restored_without_replay" in _actions(persona)
    detail = [r["detail"] for r in _rows(persona) if r["action"] == "restored_without_replay"]
    assert all("could not be redone" in text for text in detail)
    if spoil is not _a_file_where_the_log_folder_belongs:  # no log there: the app runs without recording until it is gone
        assert _kept(persona, f"change_log/{LOGS['memories.db']}.db"), "the log is made anew"
        _assert_usable(persona)


@pytest.mark.parametrize("wal_damage", ["middle", "zeroed-header"])
def test_damage_to_the_write_ahead_log_is_found_by_the_open_and_repaired_in_full(persona, starts, wal_damage):
    """A-12: the lost commits make the database read behind its log, the open hands it over and the replay brings them back."""
    _remember(persona, "old")
    _copy(persona)
    db, wal = persona / "memories.db", persona / "memories.db-wal"
    with closing(sqlite3.connect(db)) as holder:  # keeps the write-ahead log from being written back into the database
        holder.execute("SELECT count(*) FROM memories").fetchone()
        _remember(persona, "newer")
        first = wal.stat().st_size  # the frames of the later commits start here
        for text in ("newest", "latest"):
            _remember(persona, text)
        expected, main, frames = _state(persona), db.read_bytes(), bytearray(wal.read_bytes())
    at = (first + len(frames)) // 2 if wal_damage == "middle" else 0
    frames[at : at + 32] = bytes(32)
    db.write_bytes(main)
    wal.write_bytes(frames)
    (persona / "memories.db-shm").unlink(missing_ok=True)
    _new_process()
    with pytest.raises(db_repair.BrainIntegrityError):
        MemoryStore(db)
    assert _note(persona) is not None

    _repair(persona)

    _assert_replayed(persona, expected, starts)


def _fails_its_check(monkeypatch) -> None:
    real = db_repair.check_database_file

    def failing(path, *, caller, **kwargs):
        if caller == "replay":
            raise db_repair.BrainIntegrityError(str(path), "row 1 missing from index x")
        real(path, caller=caller, **kwargs)

    monkeypatch.setattr(db_repair, "check_database_file", failing)


def _meets_error_text_that_is_not_utf8(monkeypatch) -> None:
    """At the layout step: the replay's own statements report theirs as a log that cannot be applied."""

    def step(conn) -> None:
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    monkeypatch.setattr(db_repair.MemoryStore, "layout_setup", lambda path: step)


@pytest.mark.parametrize("spoil", [_fails_its_check, _meets_error_text_that_is_not_utf8], ids=["check", "not-utf8"])
def test_a_replayed_copy_that_fails_is_restored_without_the_replay(persona, starts, monkeypatch, spoil):
    _remember(persona, "old")
    _copy(persona)
    _remember(persona, "newer")
    copies = _state_of_copies(persona)
    spoil(monkeypatch)
    _damage(persona / "memories.db")
    _write_note(persona)

    _repair(persona)

    assert _state(persona) == copies and _note(persona) is None
    assert "restored_without_replay" in _actions(persona)


@pytest.mark.parametrize("fault", ["full-disk", "failed-look-at-the-log", "cannot-open-the-log"])
def test_a_fault_that_may_pass_during_the_replay_swaps_nothing_and_is_tried_again(persona, starts, monkeypatch, fault):
    _remember(persona, "old")
    _copy(persona)
    _remember(persona, "newer")
    expected = _state(persona)
    _damage(persona / "memories.db")
    damaged = (persona / "memories.db").read_bytes()
    _write_note(persona)
    real = db_repair.replay_change_log
    calls = []

    def full(conn, db, counter):
        calls.append(db.name)
        if len(calls) == 2:  # the second of the pair, the first applied and not committed
            if fault == "failed-look-at-the-log":
                monkeypatch.setattr(sqlite_open, "stat_path", stat_fails_once)  # its first stat is of the change log
            else:
                error = sqlite3.OperationalError("injected")
                error.sqlite_errorcode = sqlite3.SQLITE_FULL if fault == "full-disk" else sqlite3.SQLITE_CANTOPEN
                if fault == "full-disk":
                    raise error
                monkeypatch.setattr(sqlite3, "connect", _fail_nth(sqlite3.connect, 1, error))  # the next is the log's
        real(conn, db, counter)

    real_stat = sqlite_open.stat_path
    failed = []

    def stat_fails_once(path):
        if not failed:
            failed.append(path)
            raise OSError(errno.EIO, "injected")
        return real_stat(path)

    monkeypatch.setattr(db_repair, "replay_change_log", full)
    waits = []

    def sleep(seconds):
        waits.append((persona / "memories.db").read_bytes() == damaged)

    _new_process()
    db_repair.run_repair(persona, sleep=sleep)

    assert waits == [True], "nothing was swapped by the failed attempt"
    _assert_replayed(persona, expected, starts)


def _replayable(persona: Path) -> None:
    pass


@pytest.mark.parametrize(
    ("spoil", "module", "name", "nth"),
    [
        pytest.param(_replayable, db_repair, "replace_file", 3, id="replayed-before-the-first-rename"),
        pytest.param(_replayable, db_repair, "replace_file", 4, id="replayed-between-the-renames"),
        pytest.param(_replayable, db_repair.damage_note, "remove_note", 1, id="replayed-before-the-note-goes"),
        pytest.param(_two_in_a_row, db_repair, "replace_file", 6, id="copy-only-between-the-renames"),
        pytest.param(_two_in_a_row, db_repair, "set_change_log_aside", 1, id="copy-only-before-the-logs"),
        pytest.param(_two_in_a_row, db_repair, "set_change_log_aside", 2, id="copy-only-between-the-logs"),
        pytest.param(_two_in_a_row, db_repair.damage_note, "remove_note", 1, id="copy-only-before-the-note-goes"),
        pytest.param(_the_damaged_file_is_ahead, db_repair, "set_change_log_aside", 1, id="evidence-gone-with-the-swap"),
    ],
)
def test_a_repair_killed_at_any_step_is_finished_by_the_next_and_leaves_no_loop(
    persona, starts, _no_real_stop, monkeypatch, spoil, module, name, nth
):
    _remember(persona, "old")
    _copy(persona)
    for text in ("newer", "newest", "latest"):
        _remember(persona, text)
    before, copies = _state(persona), _state_of_copies(persona)
    spoil(persona)
    _damage(persona / "hebbian.db")
    _write_note(persona)
    _stage(monkeypatch, module, name, nth, Killed())
    with pytest.raises(Killed):
        _repair(persona)
    assert _note(persona) is not None

    _repair(persona)

    assert _note(persona) is None
    # the damaged file's counter is gone with the swap: the next run replays what the log holds (an accepted edge)
    expected = before if spoil in (_replayable, _the_damaged_file_is_ahead) else copies
    found = _state(persona)
    assert found[("memories.db", "memories")] == expected[("memories.db", "memories")]
    _assert_usable(persona)
    assert not [call for call in _no_real_stop if call[0] == "spawn_repair"], "no damage is found again"


def test_a_linked_member_of_the_pair_is_restored_and_its_outside_file_left(persona, starts, tmp_path, requires_symlinks):
    _remember(persona, "old")
    outside = tmp_path / "outside.db"
    (persona / "hebbian.db").rename(outside)
    (persona / "hebbian.db").symlink_to(outside)
    _copy(persona)
    _remember(persona, "newer")
    expected = _state(persona)
    held = outside.read_bytes()
    _damage(persona / "memories.db")
    _write_note(persona)  # what a yes for memories.db writes: both of the pair

    _repair(persona)

    assert not (persona / "hebbian.db").is_symlink() and outside.read_bytes() == held
    assert _state(persona) == expected
