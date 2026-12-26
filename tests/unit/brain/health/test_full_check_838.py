"""#838 B100: the integrity check also sees the list of free pages of a file whose layout makes SQLite leave it out."""

import sqlite3
from contextlib import closing

import pytest

from brain.health import db_copy
from brain.health.anomaly import BrainIntegrityError
from brain.health.integrity_retry import is_damage
from brain.utils import sqlite_open
from brain.utils.sqlite_open import check_database_file, open_store_connection

# The layout of the shipped app's memories.db, as far as SQLite's check goes: three tables of ours and fewer than ten in all.
_SHIPPED = """
CREATE TABLE memories(content TEXT);
CREATE VIRTUAL TABLE memories_fts USING fts5(content, content='memories', content_rowid='rowid');
CREATE VIRTUAL TABLE memories_vocab USING fts5vocab('memories_fts', 'row');
"""


# our store's counter, with a virtual table still the last one made, so that the plain check stays partial
_SET_UP = """
DROP TABLE memories_vocab;
CREATE TABLE change_counter(seq);
CREATE VIRTUAL TABLE memories_vocab USING fts5vocab('memories_fts', 'row');
"""


def _shipped(folder, *, free_list_names_memories=True, extra=""):
    folder.mkdir(parents=True, exist_ok=True)
    db = folder / "memories.db"
    with closing(sqlite3.connect(db, isolation_level=None)) as conn:
        conn.executescript("PRAGMA journal_mode=WAL;" + _SHIPPED)
        conn.executemany("INSERT INTO memories VALUES (?)", [(f"apple {i} " + "x" * 300,) for i in range(400)])
        conn.executescript("CREATE TABLE junk(b); " + "INSERT INTO junk VALUES(zeroblob(3000));" * 60 + "DROP TABLE junk;")
        conn.executescript(extra)
        leaves = "SELECT pageno FROM dbstat WHERE name = 'memories' AND pagetype = 'leaf' ORDER BY pageno"
        pages = [row[0] for row in conn.execute(leaves)]
    if free_list_names_memories:
        data = bytearray(db.read_bytes())
        size, trunk = int.from_bytes(data[16:18], "big"), int.from_bytes(data[32:36], "big")
        at = (trunk - 1) * size + 4  # the first free-list page: how many it lists, then their numbers
        for i, page in enumerate(pages[3 : 3 + int.from_bytes(data[at : at + 4], "big")]):
            data[at + 4 + 4 * i : at + 8 + 4 * i] = page.to_bytes(4, "big")
        db.write_bytes(bytes(data))
        with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:  # the plain check does not see it
            assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    return db


def _setup_must_not_run(conn):
    raise AssertionError("the store's setup ran on a file that has not passed")


def _first_open(db):
    open_store_connection(db, caller="test", integrity_check=False, setup=_setup_must_not_run).close()


def _later_open(db):
    sqlite_open._checked.add(str(db.absolute()))
    open_store_connection(db, caller="test", integrity_check=True).close()


def _tool_server_open(db):
    sqlite_open.mark_tool_server()
    open_store_connection(db, caller="test", integrity_check=False).close()


@pytest.mark.parametrize(
    ("way", "extra", "found"),
    [
        pytest.param(_first_open, "", True, id="first-open"),
        pytest.param(_first_open, "DROP TABLE memories_fts_idx;", True, id="beside-a-plain-error"),
        pytest.param(lambda db: check_database_file(db, caller="t", read_only=True), "", True, id="read-only-look"),
        pytest.param(lambda db: check_database_file(db, caller="t"), "", True, id="new-or-restored-file"),
        pytest.param(_tool_server_open, "", True, id="tool-server-shipped-file"),
        pytest.param(_tool_server_open, _SET_UP, False, id="tool-server-set-up-file"),
        pytest.param(_later_open, "", False, id="later-open"),
        pytest.param(
            lambda db: sqlite_open.copy_holds_its_table(db, db.name, "&immutable=1", full=False),
            "",
            False,
            id="accepted-copy",
        ),
    ],
)
def test_where_a_damaged_list_of_free_pages_is_seen(tmp_path, monkeypatch, way, extra, found):
    db = _shipped(tmp_path, extra=extra)
    before = db.read_bytes()
    stopped = []
    monkeypatch.setattr(sqlite_open, "check_failed", lambda path, exc, **_: stopped.append(exc))

    if found:
        with pytest.raises(BrainIntegrityError) as caught:
            way(db)
        assert is_damage(caught.value) and "2nd reference" in caught.value.detail
    else:
        way(db)

    assert db.read_bytes() == before


def test_a_first_open_that_cannot_make_the_full_check_writes_nothing(tmp_path):
    db = _shipped(tmp_path, free_list_names_memories=False)
    with closing(sqlite3.connect(db, isolation_level=None)) as writer:
        writer.execute("BEGIN IMMEDIATE")  # the plain check reads beside it, the full check cannot begin
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            open_store_connection(
                db, caller="test", integrity_check=False, profile=sqlite_open.OpenProfile(0.1), setup=_setup_must_not_run
            )
    assert sqlite_open.first_open_is_due(db)


def test_the_rows_of_one_index_hide_no_other_damage(tmp_path):
    db = tmp_path / "many.db"
    with closing(sqlite3.connect(db, isolation_level=None)) as conn:  # an index 199 entries short, then a NULL not allowed
        conn.executescript(
            f"CREATE TABLE many(a); INSERT INTO many VALUES {'(1),' * 199}(NULL); CREATE INDEX i ON many(a) WHERE 0;"
            "PRAGMA writable_schema = ON; UPDATE sqlite_master SET sql = 'CREATE INDEX i ON many(a)' WHERE name = 'i';"
            "UPDATE sqlite_master SET sql = 'CREATE TABLE many(a NOT NULL)' WHERE name = 'many'"
        )
    with closing(sqlite3.connect(db)) as conn, pytest.raises(BrainIntegrityError) as caught:
        sqlite_open.check_integrity(conn, db, caller="test", full=True)
    assert "NULL value in many.a" in caught.value.detail


def _bad_bytes(conn):
    raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")


@pytest.mark.parametrize(
    ("full", "error"),
    [
        pytest.param(_bad_bytes, BrainIntegrityError, id="error-text-not-utf8-is-damage"),
        pytest.param(lambda conn: ["failed to get page 9"], sqlite3.OperationalError, id="unread-page-rows"),
    ],
)
def test_what_a_first_open_makes_of_the_full_checks_fault(tmp_path, monkeypatch, full, error):
    db = _shipped(tmp_path, free_list_names_memories=False)
    monkeypatch.setattr(sqlite_open, "full_check_rows", full)
    monkeypatch.setattr(sqlite_open, "check_failed", lambda *a, **k: None)

    with pytest.raises(error):
        _first_open(db)


@pytest.mark.parametrize("damaged", [True, False])
def test_a_mend_is_kept_only_when_the_full_check_passes_too(tmp_path, damaged):
    db = _shipped(tmp_path, free_list_names_memories=damaged)
    with closing(sqlite3.connect(db, isolation_level=None)) as conn:
        conn.setconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE, True)  # as some builds have it
        conn.execute("CREATE TEMP TRIGGER kept AFTER INSERT ON memories BEGIN SELECT 1; END")
        try:
            with sqlite_open.mend_transaction(conn):
                conn.execute("PRAGMA user_version = 7")  # a change that takes no page off the list
        except sqlite3.DatabaseError as exc:
            assert damaged and "not kept" in str(exc)
        with pytest.raises(sqlite3.OperationalError, match="no such table"):  # a fault inside the check
            sqlite_open._check_without_virtual_tables(conn, "SELECT * FROM nowhere")

        assert not conn.in_transaction
        names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master UNION SELECT name FROM temp.sqlite_master")}
        assert {"memories_fts", "memories_vocab", "kept"} <= names
        assert conn.execute("PRAGMA user_version").fetchone() == (0 if damaged else 7,)


def test_a_new_copy_that_names_damage_hands_the_live_file_to_the_repair(tmp_path, monkeypatch):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    persona = tmp_path / "personas" / "bob"
    db = _shipped(persona)
    with closing(sqlite3.connect(persona / "hebbian.db")) as conn:
        conn.execute("CREATE TABLE t(a)")
    handed = []  # the stop may not return: by then no temporary copy takes the repair's room
    monkeypatch.setattr(sqlite_open, "check_failed", lambda path, exc, **_: handed.append((path, list(persona.glob("*.tmp")))))

    db_copy._copy_pair(persona, [db, persona / "hebbian.db"], lambda: False, lambda: False)

    assert handed == [(db, [])] and not sqlite_open.database_copy_path(db).exists()
