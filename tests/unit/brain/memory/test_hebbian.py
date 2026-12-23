"""Tests for brain.memory.hebbian — connection matrix + spreading."""

from __future__ import annotations

import logging
import sqlite3
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

from brain.memory.hebbian import MAX_WEIGHT, HebbianMatrix
from brain.utils import log_throttle, sqlite_open

HEBB_LOG = "brain.memory.hebbian"


def _many_links(path) -> HebbianMatrix:
    """40 links with unlike weights, every third key gone. Long ids, so that a change-log row soon needs a new page."""
    matrix = HebbianMatrix(path, integrity_check=False)
    ids = [f"a{i:02}" + "x" * 1500 for i in range(60)]
    for i, memory_id in enumerate(ids):
        matrix.set_edge_weight(memory_id, "b", 0.0005 + i / 7)
    for memory_id in ids[1::3]:  # the first link stays: its weight is under the rate, so the floor is met too
        matrix.remove_memory(memory_id)
    return matrix


def _weights(matrix: HebbianMatrix) -> dict[str, float]:
    return dict(matrix._conn.execute("SELECT memory_a, weight FROM hebbian_edges ORDER BY rowid").fetchall())


def _autocheckpoint(matrix: HebbianMatrix) -> int:
    return matrix._conn.execute("PRAGMA wal_autocheckpoint").fetchone()[0]


def _decay_with(monkeypatch, matrix: HebbianMatrix, rate: float, in_pause) -> None:
    """Decay, calling ``in_pause`` at each pause between two pieces."""
    with monkeypatch.context() as patch:
        patch.setattr(sqlite_open, "time", SimpleNamespace(monotonic=time.monotonic, sleep=lambda _s: in_pause()))
        matrix.decay_all(rate)


def test_a_decay_in_pieces_lets_a_writer_in_and_lowers_each_link_as_one_statement_would(tmp_path, monkeypatch) -> None:
    with closing(_many_links(tmp_path / "hebbian.db")) as matrix:
        before = _weights(matrix)
        with closing(sqlite3.connect(":memory:")) as twin:
            twin.execute("CREATE TABLE t (k TEXT, weight REAL)")
            twin.executemany("INSERT INTO t VALUES (?, ?)", before.items())
            twin.execute("UPDATE t SET weight = MAX(weight - ?, 0.0)", (0.001,))
            expected = dict(twin.execute("SELECT k, weight FROM t").fetchall())
        setting = _autocheckpoint(matrix)
        pauses = []

        def reply() -> None:
            with closing(sqlite3.connect(tmp_path / "hebbian.db", timeout=0, isolation_level=None)) as writer:
                writer.execute("BEGIN IMMEDIATE")  # raises "database is locked" if the decay still held the lock
                writer.execute("ROLLBACK")
            if not pauses:  # a link made after the decay began is past its end
                matrix.strengthen("new", "z", delta=1.0)
            pauses.append(True)

        _decay_with(monkeypatch, matrix, 0.001, reply)
        assert pauses
        assert _weights(matrix) == expected | {"new": 1.0}
        assert _autocheckpoint(matrix) == setting


@pytest.mark.parametrize("failure", ["lock-held", "disk-full"])
def test_a_piece_that_cannot_be_written_ends_the_decay_with_one_warning(tmp_path, monkeypatch, caplog, failure) -> None:
    with closing(_many_links(tmp_path / "hebbian.db")) as matrix:
        matrix._conn.execute("PRAGMA busy_timeout = 0")
        before, setting = _weights(matrix), _autocheckpoint(matrix)
        with closing(sqlite3.connect(tmp_path / "hebbian.db", isolation_level=None)) as holder:

            def fail_from_here() -> None:
                if holder.in_transaction:
                    return
                if failure == "lock-held":
                    holder.execute("BEGIN IMMEDIATE")
                else:  # the change log may take no further page
                    pages = matrix._conn.execute("PRAGMA chg_log.page_count").fetchone()[0]
                    matrix._conn.execute(f"PRAGMA chg_log.max_page_count = {pages}")

            with caplog.at_level(logging.WARNING, logger=HEBB_LOG):
                _decay_with(monkeypatch, matrix, 0.001, fail_from_here)
        (record,) = [r for r in caplog.records if r.name == HEBB_LOG]
        assert ("locked" if failure == "lock-held" else "full") in record.getMessage()
        lowered = [k for k, weight in _weights(matrix).items() if weight != before[k]]
        assert lowered == list(before)[: len(lowered)] and 0 < len(lowered) < len(before)
        assert not matrix._conn.in_transaction
        assert _autocheckpoint(matrix) == setting


def _disk_error() -> sqlite3.OperationalError:
    error = sqlite3.OperationalError("disk I/O error")
    error.sqlite_errorcode = sqlite3.SQLITE_IOERR
    return error


@pytest.mark.parametrize("error", [KeyboardInterrupt(), _disk_error()], ids=["killed", "disk-error"])
def test_any_other_end_of_a_decay_is_raised_and_the_next_one_lowers_the_finished_pieces_again(
    tmp_path, monkeypatch, error
) -> None:
    with closing(_many_links(tmp_path / "hebbian.db")) as matrix:
        before, setting = _weights(matrix), _autocheckpoint(matrix)

        def end() -> None:
            raise error

        with pytest.raises(type(error)):
            _decay_with(monkeypatch, matrix, 0.001, end)
        first = next(iter(before))
        assert _weights(matrix) == before | {first: max(before[first] - 0.001, 0.0)}  # the first piece is one link
        assert _autocheckpoint(matrix) == setting
        _decay_with(monkeypatch, matrix, 0.001, lambda: None)
        twice =max(max(before[first] - 0.001, 0.0) - 0.001, 0.0)
        assert _weights(matrix) == {k: max(w - 0.001, 0.0) for k, w in before.items()} | {first: twice}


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

    def __init__(self, conn, *, on_execute=None, rollback_error=None) -> None:
        self._c = conn
        self._on_execute = on_execute
        self._rollback_error = rollback_error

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
