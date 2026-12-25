"""Tests for brain.memory.hebbian — connection matrix + spreading."""

from __future__ import annotations

import logging
import os
import signal
import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager
from pathlib import Path

import pytest

import brain
from brain import dev_constants
from brain.bridge import persisted_cadence
from brain.memory.hebbian import MAX_WEIGHT, HebbianMatrix
from brain.utils import log_throttle, sqlite_open

HEBB_LOG = "brain.memory.hebbian"


RATE = 0.001


def _links(folder) -> HebbianMatrix:
    """A recorded store with unlike weights, gaps in the key and one weight under ``RATE``."""
    matrix = HebbianMatrix(folder / "hebbian.db", integrity_check=False)
    for i in range(30):
        matrix.set_edge_weight(f"a{i:02}", "b", 0.0005 + i / 7)
    for i in range(1, 30, 3):
        matrix.remove_memory(f"a{i:02}")
    return matrix


def _weights(matrix: HebbianMatrix) -> dict[str, float]:
    return dict(matrix._conn.execute("SELECT memory_a, weight FROM hebbian_edges ORDER BY rowid").fetchall())


def _lowered(before: dict[str, float]) -> dict[str, float]:
    """``before`` after the one statement the decay was before the change log."""
    with closing(sqlite3.connect(":memory:")) as twin:
        twin.execute("CREATE TABLE t (k TEXT, weight REAL)")
        twin.executemany("INSERT INTO t VALUES (?, ?)", before.items())
        twin.execute("UPDATE t SET weight = MAX(weight - ?, 0.0)", (RATE,))
        return dict(twin.execute("SELECT k, weight FROM t").fetchall())


def _log_rows(folder) -> list[tuple]:
    with closing(sqlite3.connect(folder / "change_log" / "hebbian_changes.db")) as log_db:
        return log_db.execute("SELECT seq, op, k0 FROM hebbian_changes ORDER BY seq").fetchall()


def _counter(matrix: HebbianMatrix) -> int:
    return sqlite_open.database_counter(matrix._conn)


def test_a_decay_is_one_log_row_and_gives_each_link_the_weight_one_statement_gives(tmp_path) -> None:
    with closing(_links(tmp_path)) as matrix:
        before, counter, rows = _weights(matrix), _counter(matrix), _log_rows(tmp_path)
        matrix.decay_all(RATE)
        assert _weights(matrix) == _lowered(before)
        assert _counter(matrix) == counter + 2
        assert _log_rows(tmp_path) == rows + [(counter + 2, "decay", RATE)]
        matrix.strengthen("a00", "b", delta=1.0)  # the trigger is there again
        assert _log_rows(tmp_path)[-1][:2] == (counter + 3, "update")


@pytest.mark.parametrize("case", ["amount-zero", "no-links"])
def test_a_decay_that_changes_nothing_writes_nothing(tmp_path, case) -> None:
    with closing(_links(tmp_path)) as matrix:
        if case == "no-links":
            matrix.garbage_collect(100.0)
        before, counter, rows = _weights(matrix), _counter(matrix), _log_rows(tmp_path)
        matrix.decay_all(0.0 if case == "amount-zero" else RATE)
        assert (_weights(matrix), _counter(matrix), _log_rows(tmp_path)) == (before, counter, rows)


@pytest.mark.parametrize("rate", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_a_decay_of_no_finite_amount_is_refused(tmp_path, rate) -> None:
    with closing(_links(tmp_path)) as matrix:
        before = _weights(matrix)
        with pytest.raises(ValueError, match="finite"):
            matrix.decay_all(rate)
        assert _weights(matrix) == before and not matrix._conn.in_transaction


def test_a_decay_on_a_connection_that_only_counts_moves_the_counter_by_two(tmp_path) -> None:
    (tmp_path / "change_log").write_bytes(b"")  # a file where the log's folder belongs
    with closing(_links(tmp_path)) as matrix:
        before, counter = _weights(matrix), _counter(matrix)
        matrix.decay_all(RATE)
        assert _weights(matrix) == _lowered(before)
        assert _counter(matrix) == counter + 2
        matrix.strengthen("a00", "b", delta=1.0)  # its counting trigger is there again
        assert _counter(matrix) == counter + 4


# The start of each statement of a decay, in order, and its commit.
_STEPS = [
    "DROP TRIGGER",
    "UPDATE main.hebbian_edges",
    "CREATE TEMP TRIGGER",
    "UPDATE change_counter",
    "INSERT INTO chg_log",
    "COMMIT",
]
_STEP_IDS = ["drop", "lower", "remake", "count", "row", "commit"]


@pytest.mark.parametrize("step", _STEPS, ids=_STEP_IDS)
def test_a_decay_interrupted_before_its_commit_keeps_nothing(tmp_path, step) -> None:
    with closing(_links(tmp_path)) as matrix:
        before, counter, rows = _weights(matrix), _counter(matrix), _log_rows(tmp_path)

        def interrupt(sql: str = "COMMIT") -> None:
            if sql.startswith(step):
                raise KeyboardInterrupt

        real = matrix._conn
        matrix._conn = _ConnProxy(real, on_execute=interrupt, on_commit=interrupt)
        with pytest.raises(KeyboardInterrupt):
            matrix.decay_all(RATE)
        matrix._conn = real
        assert not real.in_transaction
        assert (_weights(matrix), _counter(matrix), _log_rows(tmp_path)) == (before, counter, rows)
        matrix.strengthen("a00", "b", delta=1.0)  # the trigger came back with the rollback
        assert _log_rows(tmp_path)[-1][:2] == (counter + 1, "update")


@pytest.mark.parametrize(
    "case",
    [
        "refused-row",
        "interrupted",
        pytest.param(
            "succeeds",
            marks=pytest.mark.no_base_failure(reason="a guard of the new rule: a decay that works leaves no savepoint behind"),
        ),
        pytest.param(
            "going-back-fails",
            marks=pytest.mark.no_base_failure(reason="a guard of the new rule: the first error is raised, as it was before"),
        ),
    ],
)
def test_a_decay_in_a_callers_transaction_is_whole_or_not_there_when_the_caller_commits(tmp_path, case) -> None:
    with closing(_links(tmp_path)) as matrix:
        before, counter, rows, real = _weights(matrix), _counter(matrix), _log_rows(tmp_path), matrix._conn
        error = KeyboardInterrupt() if case == "interrupted" else sqlite3.OperationalError("refused at the row")

        def fail(sql: str) -> None:
            if case != "succeeds" and sql.startswith("INSERT INTO chg_log"):
                raise error
            if case == "going-back-fails" and sql.startswith("ROLLBACK TO"):
                raise sqlite3.OperationalError("cannot go back")

        real.execute("BEGIN")
        real.execute("UPDATE hebbian_edges SET weight = 5.0 WHERE memory_a = 'a00'")  # the caller's own change
        matrix._conn = _ConnProxy(real, on_execute=fail)
        if case == "succeeds":
            sqlite_open.decay_links(real, RATE)  # not decay_all, whose commit would end the savepoint by itself
        else:
            with pytest.raises(type(error)) as raised:
                matrix.decay_all(RATE)
            assert raised.value is error
        matrix._conn = real
        if case == "going-back-fails":
            real.rollback()
            return
        with pytest.raises(sqlite3.OperationalError, match="no such savepoint"):
            real.execute("RELEASE links_decay")
        real.commit()
        if case == "succeeds":
            assert _counter(matrix) == counter + 3
            return
        assert _weights(matrix) == before | {"a00": 5.0}
        assert _counter(matrix) == counter + 1
        assert _log_rows(tmp_path)[:-1] == rows and _log_rows(tmp_path)[-1][:2] == (counter + 1, "update")
        matrix.strengthen("a00", "b", delta=1.0)  # the trigger is there
        assert _log_rows(tmp_path)[-1][:2] == (counter + 2, "update")


def _in_a_child(code: str, *args: str) -> int:
    env = os.environ | {"PYTHONPATH": str(Path(brain.__file__).parents[1])}
    return subprocess.run([sys.executable, "-c", code, *args], env=env, check=False).returncode


_KILLED_DECAY = """
import os, sys
from brain.memory.hebbian import HebbianMatrix

matrix = HebbianMatrix(sys.argv[1], integrity_check=False)
matrix._conn.set_trace_callback(lambda sql: os._exit(7) if sql.startswith(sys.argv[2]) else None)
matrix.decay_all(0.001)
os._exit(7)
"""


@pytest.mark.parametrize("step", [*_STEPS, "never"], ids=[*_STEP_IDS, "after"])
def test_a_process_killed_during_a_decay_keeps_all_of_it_or_nothing(tmp_path, step) -> None:
    with closing(_links(tmp_path)) as matrix:
        before, counter, rows = _weights(matrix), _counter(matrix), _log_rows(tmp_path)
    assert _in_a_child(_KILLED_DECAY, str(tmp_path / "hebbian.db"), step) == 7
    with closing(HebbianMatrix(tmp_path / "hebbian.db")) as matrix:
        kept = (_weights(matrix), _counter(matrix), _log_rows(tmp_path))
    if step == "never":
        assert kept == (_lowered(before), counter + 2, rows + [(counter + 2, "decay", RATE)])
    else:
        assert kept == (before, counter, rows)


# No file may grow past the log's write-ahead log: a commit writes the links' file, then is refused at the log (POSIX).
_NO_ROOM_IN_LOG = """
import os, resource

def no_room_in_log(matrix):
    matrix._conn.execute("PRAGMA wal_autocheckpoint = 0")
    matrix._conn.execute("CREATE TABLE IF NOT EXISTS chg_log.ballast (x)")
    matrix._conn.execute("INSERT INTO chg_log.ballast VALUES (zeroblob(2000000))")
    matrix._conn.commit()
    log_wal = next(row[2] for row in matrix._conn.execute("PRAGMA database_list") if row[1] == "chg_log") + "-wal"
    hard = resource.getrlimit(resource.RLIMIT_FSIZE)[1]
    resource.setrlimit(resource.RLIMIT_FSIZE, (os.path.getsize(log_wal), hard))
"""

_KILLED_IN_THE_COMMIT = (
    _NO_ROOM_IN_LOG
    + """
import signal, sys
from brain.memory.hebbian import HebbianMatrix

matrix = HebbianMatrix(sys.argv[1], integrity_check=False)
no_room_in_log(matrix)
signal.signal(signal.SIGXFSZ, signal.SIG_DFL)  # Python ignores it, which would only refuse the write
matrix.decay_all(0.001)
"""
)


@contextmanager
def _log_without_room(matrix: HebbianMatrix):
    resource = pytest.importorskip("resource")
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    helper: dict = {}
    exec(_NO_ROOM_IN_LOG, helper)  # noqa: S102 (this module's own text, shared with the child process)
    try:
        helper["no_room_in_log"](matrix)
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)


@pytest.mark.skipif(os.name == "nt", reason="no file-size limit on Windows")
def test_a_process_killed_between_the_two_files_of_the_commit_leaves_a_break_that_is_reported(tmp_path, caplog) -> None:
    with closing(_links(tmp_path)) as matrix:
        before, counter, rows = _weights(matrix), _counter(matrix), _log_rows(tmp_path)
    assert _in_a_child(_KILLED_IN_THE_COMMIT, str(tmp_path / "hebbian.db")) == -signal.SIGXFSZ
    with closing(HebbianMatrix(tmp_path / "hebbian.db")) as matrix:
        assert (_weights(matrix), _counter(matrix), _log_rows(tmp_path)) == (_lowered(before), counter + 2, rows)
    assert any("log_behind" in r.getMessage() for r in caplog.records)  # the next open reports the short log
    due =persisted_cadence.load_cadence(tmp_path, dev_constants.DB_COPY_CADENCE_FILE)
    assert due.next_at is not None  # the short log makes the copy due


@pytest.mark.skipif(os.name == "nt", reason="no file-size limit on Windows")
@pytest.mark.parametrize("write", ["decay", "clean-up"])
def test_a_commit_the_log_refuses_counts_as_done_when_the_change_stands(tmp_path, caplog, write) -> None:
    with closing(_links(tmp_path)) as matrix:
        before, counter, rows = _weights(matrix), _counter(matrix), _log_rows(tmp_path)
        with caplog.at_level(logging.DEBUG, logger=HEBB_LOG), _log_without_room(matrix):
            if write == "decay":
                matrix.decay_all(RATE)
                expected, moved = _lowered(before), 2
            else:
                assert matrix.garbage_collect(1.0) > 0
                expected = {k: w for k, w in before.items() if w >= 1.0}
                moved = len(before) - len(expected)
        assert not matrix._conn.in_transaction
        assert (_weights(matrix), _counter(matrix), _log_rows(tmp_path)) == (expected, counter + moved, rows)
        assert any("change log" in r.getMessage() for r in caplog.records if r.name == HEBB_LOG)
        matrix.decay_all(RATE)  # with room again it is logged
        assert _log_rows(tmp_path)[-1] == (counter + moved + 2, "decay", RATE)


_RAISED_AS_BEFORE = pytest.mark.no_base_failure(reason="a guard of the new rule: the error is raised, as it was before")


@pytest.mark.parametrize(
    "case",
    [
        "landed",
        *(
            pytest.param(name, marks=_RAISED_AS_BEFORE)
            for name in ("nothing-landed", "interrupt", "counter-unreadable", "callers-transaction")
        ),
    ],
)
def test_a_refused_commit_is_raised_unless_the_change_is_seen_to_stand(tmp_path, case) -> None:
    with closing(_links(tmp_path)) as matrix:
        before, real = _weights(matrix), matrix._conn
        refused = [False]
        error = KeyboardInterrupt() if case == "interrupt" else sqlite3.OperationalError("refused at the commit")

        def commit() -> None:
            refused[0] = True
            if case in ("landed", "interrupt", "counter-unreadable"):
                real.commit()
            raise error

        def read(sql: str) -> None:
            if case == "counter-unreadable" and refused[0] and "FROM main.change_counter" in sql:
                raise sqlite3.OperationalError("cannot read the counter")

        if case == "callers-transaction":
            real.execute("BEGIN")
        matrix._conn = _ConnProxy(real, on_execute=read, on_commit=commit)
        if case == "landed":
            matrix.decay_all(RATE)
        else:
            with pytest.raises(type(error)) as raised:
                matrix.decay_all(RATE)
            assert raised.value is error
        matrix._conn = real
        assert real.in_transaction == (case == "callers-transaction")
        if case != "callers-transaction":
            assert _weights(matrix) == (before if case == "nothing-landed" else _lowered(before))
        real.rollback()


@pytest.fixture
def matrix() -> HebbianMatrix:
    return HebbianMatrix(db_path=":memory:")


def test_strengthen_caps_single_large_delta_at_max(matrix: HebbianMatrix) -> None:
    matrix.strengthen("a", "b", delta=MAX_WEIGHT + 5.0)
    assert matrix.weight("a", "b") == MAX_WEIGHT


def test_strengthen_repeated_plateaus_at_max(matrix: HebbianMatrix) -> None:
    # 25 * 0.5 = 12.5 uncapped; must plateau at the ceiling.
    for _ in range(25):
        matrix.strengthen("a", "b", delta=0.5)
    assert matrix.weight("a", "b") == MAX_WEIGHT


def test_strengthen_below_cap_adds_exact_delta(matrix: HebbianMatrix) -> None:
    matrix.strengthen("a", "b", delta=0.5)
    matrix.strengthen("a", "b", delta=0.25)
    # Well below MAX_WEIGHT — exact sum, no behavior change.
    assert matrix.weight("a", "b") == 0.75


def test_matrix_init_creates_schema(matrix: HebbianMatrix) -> None:
    """Fresh matrix has an edges table."""
    cursor = matrix._conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='hebbian_edges'"
    )
    assert cursor.fetchone() is not None


def test_strengthen_creates_edge_with_weight(matrix: HebbianMatrix) -> None:
    """strengthen() on a new pair creates an edge with the given delta."""
    matrix.strengthen("a", "b", delta=0.3)
    assert matrix.weight("a", "b") == pytest.approx(0.3)


def test_strengthen_adds_to_existing_weight(matrix: HebbianMatrix) -> None:
    """Repeated strengthen() adds incrementally."""
    matrix.strengthen("a", "b", delta=0.3)
    matrix.strengthen("a", "b", delta=0.2)
    assert matrix.weight("a", "b") == pytest.approx(0.5)


def test_weight_undirected(matrix: HebbianMatrix) -> None:
    """Edge is undirected — weight(a, b) == weight(b, a)."""
    matrix.strengthen("a", "b", delta=0.4)
    assert matrix.weight("a", "b") == matrix.weight("b", "a")


def test_weight_missing_pair_returns_zero(matrix: HebbianMatrix) -> None:
    """Pair with no recorded edge returns weight 0."""
    assert matrix.weight("x", "y") == 0.0


def test_neighbors_returns_connected_ids_with_weights(matrix: HebbianMatrix) -> None:
    """neighbors(id) returns (other_id, weight) for every edge touching id."""
    matrix.strengthen("a", "b", delta=0.3)
    matrix.strengthen("a", "c", delta=0.5)
    matrix.strengthen("d", "e", delta=0.2)

    a_neighbors = matrix.neighbors("a")
    assert sorted(a_neighbors) == [("b", pytest.approx(0.3)), ("c", pytest.approx(0.5))]


def test_neighbors_empty_when_no_edges(matrix: HebbianMatrix) -> None:
    """neighbors of an isolated id returns empty list."""
    assert matrix.neighbors("lonely") == []


def test_decay_all_reduces_every_weight(matrix: HebbianMatrix) -> None:
    """decay_all(rate) subtracts `rate` from every weight (floored at 0)."""
    matrix.strengthen("a", "b", delta=0.5)
    matrix.strengthen("c", "d", delta=0.1)
    matrix.decay_all(rate=0.05)

    assert matrix.weight("a", "b") == pytest.approx(0.45)
    assert matrix.weight("c", "d") == pytest.approx(0.05)


def test_decay_all_floors_at_zero(matrix: HebbianMatrix) -> None:
    """Decay cannot produce negative weights."""
    matrix.strengthen("a", "b", delta=0.05)
    matrix.decay_all(rate=0.1)
    assert matrix.weight("a", "b") == 0.0


def test_garbage_collect_removes_weak_edges(matrix: HebbianMatrix) -> None:
    """garbage_collect deletes edges below the threshold and reports count."""
    matrix.strengthen("a", "b", delta=0.5)
    matrix.strengthen("c", "d", delta=0.005)
    matrix.strengthen("e", "f", delta=0.02)

    removed = matrix.garbage_collect(threshold=0.01)
    assert removed == 1  # only c-d was below 0.01
    assert matrix.weight("c", "d") == 0.0
    assert matrix.weight("a", "b") == pytest.approx(0.5)
    assert matrix.weight("e", "f") == pytest.approx(0.02)


def test_spreading_activation_seeds_at_one(matrix: HebbianMatrix) -> None:
    """Seed nodes have activation 1.0 (baseline)."""
    matrix.strengthen("a", "b", delta=0.5)
    act = matrix.spreading_activation(["a"], depth=1, decay_per_hop=0.5)
    assert act["a"] == pytest.approx(1.0)


def test_spreading_activation_propagates_by_weight(matrix: HebbianMatrix) -> None:
    """Activation propagates to neighbours proportional to edge weight × decay."""
    matrix.strengthen("a", "b", delta=0.8)
    act = matrix.spreading_activation(["a"], depth=1, decay_per_hop=0.5)
    # b's activation = 1.0 * 0.8 * 0.5 = 0.4
    assert act["b"] == pytest.approx(0.4)


def test_spreading_activation_respects_depth(matrix: HebbianMatrix) -> None:
    """depth=1 stops at immediate neighbours; no 2-hop activation."""
    matrix.strengthen("a", "b", delta=0.8)
    matrix.strengthen("b", "c", delta=0.8)
    act = matrix.spreading_activation(["a"], depth=1, decay_per_hop=0.5)
    assert "c" not in act


def test_spreading_activation_two_hop(matrix: HebbianMatrix) -> None:
    """depth=2 reaches 2-hop neighbours with compounded decay."""
    matrix.strengthen("a", "b", delta=0.8)
    matrix.strengthen("b", "c", delta=0.8)
    act = matrix.spreading_activation(["a"], depth=2, decay_per_hop=0.5)
    # c via b: b's act = 0.4; c = 0.4 * 0.8 * 0.5 = 0.16
    assert act["c"] == pytest.approx(0.16)


def test_spreading_activation_aggregates_multi_path(matrix: HebbianMatrix) -> None:
    """Node reached from multiple seeds accumulates activation (max, not sum)."""
    matrix.strengthen("a", "x", delta=0.6)
    matrix.strengthen("b", "x", delta=0.8)
    act = matrix.spreading_activation(["a", "b"], depth=1, decay_per_hop=0.5)
    # x's activation: max(1.0*0.6*0.5, 1.0*0.8*0.5) = max(0.3, 0.4) = 0.4
    assert act["x"] == pytest.approx(0.4)


def test_strengthen_self_edge_is_noop(matrix: HebbianMatrix) -> None:
    """strengthen(x, x) is silently ignored — self-edges aren't tracked."""
    matrix.strengthen("x", "x", delta=0.5)
    assert matrix.weight("x", "x") == 0.0
    assert matrix.neighbors("x") == []


def test_strengthen_rejects_non_positive_delta(matrix: HebbianMatrix) -> None:
    """Weights must stay non-negative by module contract; negative delta raises."""
    with pytest.raises(ValueError, match="delta must be positive"):
        matrix.strengthen("a", "b", delta=-0.1)
    with pytest.raises(ValueError, match="delta must be positive"):
        matrix.strengthen("a", "b", delta=0.0)


def test_decay_all_rejects_negative_rate(matrix: HebbianMatrix) -> None:
    """Negative rate would inflate every weight — a sign error in a scheduled
    dream/heartbeat call would silently corrupt the graph. Guard forbids it.
    """
    matrix.strengthen("a", "b", delta=0.3)
    with pytest.raises(ValueError, match="non-negative"):
        matrix.decay_all(rate=-0.1)


def test_decay_all_zero_rate_is_noop(matrix: HebbianMatrix) -> None:
    """rate=0.0 leaves weights untouched."""
    matrix.strengthen("a", "b", delta=0.3)
    matrix.decay_all(rate=0.0)
    assert matrix.weight("a", "b") == pytest.approx(0.3)


def test_spreading_activation_depth_zero_returns_seeds_only(
    matrix: HebbianMatrix,
) -> None:
    """depth=0 skips propagation entirely — only the seeds appear."""
    matrix.strengthen("a", "b", delta=0.8)
    act = matrix.spreading_activation(["a"], depth=0, decay_per_hop=0.5)
    assert act == {"a": 1.0}


def test_spreading_activation_zero_decay_blocks_propagation(
    matrix: HebbianMatrix,
) -> None:
    """decay_per_hop=0 → propagated=0 → nothing beats the default 0.0 guard."""
    matrix.strengthen("a", "b", delta=0.8)
    act = matrix.spreading_activation(["a"], depth=2, decay_per_hop=0.0)
    assert "b" not in act
    assert act["a"] == pytest.approx(1.0)


def test_remove_memory_deletes_all_incident_edges(tmp_path):
    from brain.memory.hebbian import HebbianMatrix
    h = HebbianMatrix(tmp_path / "h.db")
    try:
        h.strengthen("a", "b", delta=0.5)
        h.strengthen("a", "c", delta=0.7)
        h.strengthen("b", "c", delta=0.3)
        removed = h.remove_memory("a")
        assert removed == 2
        assert h.neighbors("a") == []
        assert h.weight("b", "c") == 0.3
    finally:
        h.close()


def test_remove_memory_no_edges_is_zero(tmp_path):
    from brain.memory.hebbian import HebbianMatrix
    h = HebbianMatrix(tmp_path / "h.db")
    try:
        assert h.remove_memory("ghost") == 0
    finally:
        h.close()


def test_ensure_edge_inserts_once_no_weight_inflation(tmp_path):
    from brain.memory.hebbian import HebbianMatrix
    h = HebbianMatrix(tmp_path / "h.db")
    try:
        assert h.ensure_edge("a", "b", 0.4) is True
        assert h.ensure_edge("a", "b", 0.9) is False   # already exists; no change
        assert h.weight("a", "b") == 0.4
        assert h.ensure_edge("b", "a", 0.1) is False    # canonical: same edge
        assert h.ensure_edge("x", "x", 0.5) is False     # self-edge ignored
        assert h.neighbors("x") == []
    finally:
        h.close()


@pytest.fixture
def fresh_throttle(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})
    monkeypatch.setattr(log_throttle, "_counts", {}, raising=False)


def _cap_records(caplog):
    return [r for r in caplog.records if r.name == HEBB_LOG and "MAX_WEIGHT" in r.getMessage()]


def test_strengthen_records_when_the_cap_binds(matrix, caplog, fresh_throttle) -> None:
    # #368: the cap used to bind silently. It only bites a pathological edge,
    # so the first firing warns; later ones log at DEBUG with the count.
    with caplog.at_level(logging.DEBUG, logger=HEBB_LOG):
        matrix.strengthen("a", "b", delta=9.5)  # 9.5: below the cap, no record
        assert _cap_records(caplog) == []
        matrix.strengthen("a", "b", delta=0.5)  # exactly 10.0: reaches, does not exceed
        assert _cap_records(caplog) == []
        matrix.strengthen("b", "a", delta=0.5)  # 10.5 -> 10.0: binds
        matrix.strengthen("x", "y", delta=MAX_WEIGHT + 5.0)  # fresh edge, binds on INSERT
    recs = _cap_records(caplog)
    assert [r.levelno for r in recs] == [logging.WARNING, logging.DEBUG]
    assert "a-b" in recs[0].getMessage() and "10.500" in recs[0].getMessage()
    assert "2 since start" in recs[1].getMessage()
    # Behaviour unchanged: stored weights still saturate at the cap.
    assert matrix.weight("a", "b") == MAX_WEIGHT
    assert matrix.weight("x", "y") == MAX_WEIGHT


def test_set_edge_weight_records_when_the_cap_binds(matrix, caplog, fresh_throttle) -> None:
    with caplog.at_level(logging.DEBUG, logger=HEBB_LOG):
        matrix.set_edge_weight("a", "b", MAX_WEIGHT)  # at the cap: no record
        assert _cap_records(caplog) == []
        matrix.set_edge_weight("d", "c", MAX_WEIGHT + 2.0)  # binds
    (rec,) = _cap_records(caplog)
    assert rec.levelno == logging.WARNING
    assert "c-d" in rec.getMessage() and "12.000" in rec.getMessage() and "set_edge_weight" in rec.getMessage()
    # Behaviour unchanged.
    assert matrix.weight("a", "b") == MAX_WEIGHT
    assert matrix.weight("c", "d") == MAX_WEIGHT


_WRITES = {
    "strengthen": lambda m: m.strengthen("p", "q", delta=0.5),
    "set_edge_weight": lambda m: m.set_edge_weight("p", "q", 1.0),
    "ensure_edge": lambda m: m.ensure_edge("p", "q", 1.0),
    "decay_all": lambda m: m.decay_all(0.1),
    "garbage_collect": lambda m: m.garbage_collect(5.0),
    "remove_memory": lambda m: m.remove_memory("a"),
}


@pytest.mark.parametrize("write", sorted(_WRITES))
def test_a_failed_write_releases_the_write_lock(tmp_path, write) -> None:
    """Regression (found during #368): a HebbianMatrix write that raised left its
    transaction open, holding the SQLite write lock. search_memories swallows the
    error, so every other writer then failed with "database is locked" until this
    connection committed or closed. Every write must roll back what it opened."""
    import sqlite3

    db = tmp_path / "h.db"
    m = HebbianMatrix(db, integrity_check=False)
    m.strengthen("a", "b", delta=1.0)
    m._conn.executescript(
        """
        CREATE TABLE probe (x INTEGER);
        CREATE TRIGGER no_ins BEFORE INSERT ON hebbian_edges BEGIN SELECT RAISE(ABORT, 'boom'); END;
        CREATE TRIGGER no_upd BEFORE UPDATE ON hebbian_edges BEGIN SELECT RAISE(ABORT, 'boom'); END;
        CREATE TRIGGER no_del BEFORE DELETE ON hebbian_edges BEGIN SELECT RAISE(ABORT, 'boom'); END;
        """
    )
    with pytest.raises(sqlite3.DatabaseError, match="boom"):
        _WRITES[write](m)
    assert not m._conn.in_transaction
    other = sqlite3.connect(db, timeout=0.2)
    try:
        other.execute("INSERT INTO probe VALUES (1)")  # fails fast if still locked
        other.commit()
    finally:
        other.close()
    assert m.weight("a", "b") == 1.0  # the failed write changed nothing
    m.close()


def test_a_failed_commit_releases_the_write_lock(tmp_path) -> None:
    """Regression (#368 review): _write() committed outside its try, so a COMMIT
    that raised (a full disk in WAL mode most likely surfaces there; here a
    deferred foreign-key violation) left the transaction open, holding the write
    lock, and every other writer got "database is locked"."""
    import sqlite3

    db = tmp_path / "h.db"
    m = HebbianMatrix(db, integrity_check=False)
    m._conn.execute("PRAGMA foreign_keys = ON")
    m._conn.executescript(
        """
        CREATE TABLE parent (id TEXT PRIMARY KEY);
        CREATE TABLE child (pid TEXT REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED);
        CREATE TRIGGER orphan AFTER INSERT ON hebbian_edges BEGIN INSERT INTO child VALUES ('nope'); END;
        """
    )
    with pytest.raises(sqlite3.IntegrityError):
        m.strengthen("a", "b", delta=0.5)  # the FK check fails at COMMIT
    assert not m._conn.in_transaction
    other = sqlite3.connect(db, timeout=0.2)
    try:
        other.execute("CREATE TABLE probe (x INTEGER)")  # fails fast if still locked
        other.commit()
    finally:
        other.close()
    assert m.weight("a", "b") == 0.0  # the failed write was rolled back
    m.close()


class _ConnProxy:
    """Delegates to a real sqlite3 connection (whose methods cannot be patched)
    so a test can intercept execute() or rollback()."""

    def __init__(self, conn, *, on_execute=None, on_commit=None, rollback_error=None) -> None:
        self._c = conn
        self._on_execute = on_execute
        self._on_commit = on_commit
        self._rollback_error = rollback_error

    def commit(self):
        return self._c.commit() if self._on_commit is None else self._on_commit()

    def __getattr__(self, name):
        return getattr(self._c, name)

    def execute(self, sql, *args):
        if self._on_execute is not None:
            self._on_execute(sql)
        return self._c.execute(sql, *args)

    def rollback(self):
        if self._rollback_error is not None:
            raise self._rollback_error
        return self._c.rollback()


def test_a_failed_rollback_does_not_mask_the_write_error(tmp_path, caplog) -> None:
    """Regression (#368 review): if the rollback after a failed write also raised,
    the rollback's error replaced the write's, hiding the real cause. The write's
    own error must propagate and the rollback failure must be logged."""
    import sqlite3

    m = HebbianMatrix(tmp_path / "h.db", integrity_check=False)
    real = m._conn
    real.execute("CREATE TRIGGER no_ins BEFORE INSERT ON hebbian_edges BEGIN SELECT RAISE(ABORT, 'boom'); END")
    real.commit()
    m._conn = _ConnProxy(real, rollback_error=sqlite3.OperationalError("rollback broke"))
    with caplog.at_level(logging.WARNING, logger=HEBB_LOG):
        with pytest.raises(sqlite3.DatabaseError, match="boom"):
            m.strengthen("a", "b", delta=0.5)
    assert any("rollback" in r.getMessage() and r.exc_info for r in caplog.records if r.name == HEBB_LOG)
    real.rollback()
    real.close()


def test_strengthen_holds_the_write_lock_across_its_pre_read(tmp_path) -> None:
    """Regression (#368): strengthen's cap check compares the pre-read weight plus
    delta against MAX_WEIGHT. If the pre-read ran outside the UPSERT's write
    transaction (a plain or deferred BEGIN), another writer could change the edge
    in between and the cap record would be wrong. While the pre-read runs, no
    other connection may take the write lock."""
    import sqlite3

    db = tmp_path / "h.db"
    m = HebbianMatrix(db, integrity_check=False)
    outcome: list[str] = []

    def _try_other_writer(sql: str) -> None:
        if sql.lstrip().startswith("SELECT weight FROM hebbian_edges"):
            other = sqlite3.connect(db, timeout=0, isolation_level=None)
            try:
                other.execute("BEGIN IMMEDIATE")
                other.execute("ROLLBACK")
                outcome.append("other writer got the lock")
            except sqlite3.OperationalError as exc:
                outcome.append(str(exc))
            finally:
                other.close()

    real = m._conn
    m._conn = _ConnProxy(real, on_execute=_try_other_writer)
    try:
        m.strengthen("a", "b", delta=0.5)
    finally:
        m._conn = real
    try:
        assert outcome == ["database is locked"]
        assert m.weight("a", "b") == 0.5
    finally:
        m.close()
