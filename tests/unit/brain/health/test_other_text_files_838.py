"""The text files no earlier step moved, on the shared text read (#838 3.10, row 11b, A-80 and the notes' part of A-74).

A works page, the session cursor (also read by the extraction backfill), the archive marker, the judge pointer and a research
note. Synthetic persona and texts only.
"""

from __future__ import annotations

import errno
import json
import os
import sqlite3
import sys
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain import dev_constants
from brain.bridge import central_cadence, provider_auth, supervisor
from brain.bridge.central_cadence import JobOutcome
from brain.bridge.model_tier import MODEL_RELEVANCE_JUDGE
from brain.engines import research_notes, research_recovery
from brain.health import json_io, question_notice, sidecar_sweep, unreadable
from brain.health.json_io import DryRunReads
from brain.ingest import buffer, extraction_backfill
from brain.memory import floor_calibration, judge_lora, judge_selftune, relevance_judge
from brain.memory.store import MemoryStore
from brain.tools.impls.read_work import read_work
from brain.utils import damaged_files, file_ops
from brain.utils.time import _filename_safe_timestamp
from brain.works import Work, storage
from brain.works.location import works_db_path
from brain.works.store import WorksStore
from tests.judge_checkpoint import safetensors_bytes, write_checkpoint
from tests.unit.brain.bridge.test_central_cadence import _granting_slot, _real_jobs

SID = "sess_bob"
WORK_ID = "0123456789ab"
TS = "2026-09-01T10:00:00+00:00"
BAD = b"\xff\x00 broken"


@pytest.fixture
def persona(tmp_path: Path) -> Path:
    path = tmp_path / "Bob"
    path.mkdir()
    return path


def _rows(persona: Path) -> list[dict]:
    log = persona / "heartbeats.log.jsonl"
    if not log.exists():
        return []
    return [a for line in log.read_text(encoding="utf-8").splitlines() for a in json.loads(line)["anomalies"]]


def _kept(persona: Path) -> list[bytes]:
    return [p.read_bytes() for p in (persona / "damaged_files").rglob("*") if p.is_file() and not p.name.endswith(".lock")]


def _work(content: str) -> Work:
    return Work(
        id=WORK_ID, title="Poem", type="poem", created_at=datetime(2026, 9, 1, tzinfo=UTC), session_id=SID, word_count=1,
        summary="short",
    )


# ---- a missing file gets no default written, and a healthy one reads as before -----------------------------------------------

_READS = {
    "cursor": (lambda p: buffer._cursor_path(p, SID), lambda p: buffer.read_cursor(p, SID), TS, TS, None),
    "backfill": (
        lambda p: buffer._cursor_path(p, SID), lambda p: extraction_backfill._read_cursor(p, SID), TS,
        datetime(2026, 9, 1, 10, tzinfo=UTC), None,
    ),
    "marker": (
        lambda p: buffer._archive_marker_path(p, SID), lambda p: buffer.read_archive_marker(p, SID), "abc", "abc", None,
    ),
    "pointer": (
        lambda p: judge_lora.pointer_file(judge_lora.champion_dir(p)),
        lambda p: judge_lora.resolve_current_checkpoint(p), None, None, None,
    ),
    "note": (
        lambda p: research_notes.notes_path(p, "tides"), lambda p: research_notes.read_notes_tail(p, "tides"),
        "## Session 2026-09-01\n\nhigh water\n", "## Session 2026-09-01\n\nhigh water", "",
    ),
    "work": (lambda p: storage._work_path(p, WORK_ID), lambda p: _page_or_none(p), None, None, None),
}


def _page_or_none(persona: Path):
    try:
        return storage.read_markdown(persona, WORK_ID)
    except FileNotFoundError:
        return None


@pytest.mark.parametrize("name", list(_READS))
def test_missing_gets_no_default_and_healthy_reads_as_before(persona: Path, name: str) -> None:
    where, read, text, value, absent = _READS[name]
    path = where(persona)
    path.parent.mkdir(parents=True, exist_ok=True)  # so a default could be written if a read tried to
    assert read(persona) == absent
    assert not path.exists()
    if text is not None:
        path.write_bytes(text.encode("utf-8"))
        assert read(persona) == value
        assert path.read_bytes() == text.encode("utf-8") and _rows(persona) == []


# ---- the cursors and the archive marker --------------------------------------------------------------------------------------


@pytest.mark.large_grid(reason="A-80 (1): each of the three reads of these files, damaged and empty", ids=6)
@pytest.mark.parametrize("name", ["cursor", "backfill", "marker"])
@pytest.mark.parametrize("damage", [BAD, b""], ids=["bad-bytes", "empty"])
def test_a_damaged_cursor_or_marker_starts_over_and_an_empty_one_reads_as_before(persona: Path, name: str, damage: bytes) -> None:
    where, read, *_ = _READS[name]
    path = where(persona)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(damage)
    assert read(persona) is None
    assert path.read_bytes() == b""
    assert _kept(persona) == ([damage] if damage else [])
    assert [r["action"] for r in _rows(persona)] == (["reset_to_default"] if damage else [])


def test_the_backfill_dry_run_writes_nothing_for_a_damaged_cursor(persona: Path) -> None:
    path = buffer._cursor_path(persona, SID)
    path.write_bytes(BAD)
    reads = DryRunReads(persona)
    assert extraction_backfill._read_cursor(persona, SID, reads) is None
    assert path.read_bytes() == BAD and _kept(persona) == [] and _rows(persona) == []
    assert [found.path for found in reads.damaged] == [path]


def test_the_backfill_dry_run_writes_no_row_and_no_notice_for_an_unreadable_cursor(
    persona: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = buffer._cursor_path(persona, SID)
    path.write_text(TS, encoding="utf-8")
    real = json_io.read_bytes_stat

    def refuse(found):
        if found == path:
            raise PermissionError(errno.EACCES, "locked")
        return real(found)

    monkeypatch.setattr(json_io, "read_bytes_stat", refuse)
    reads = DryRunReads(persona)
    assert extraction_backfill._read_cursor(persona, SID, reads) is None
    assert _rows(persona) == [] and question_notice.noted(persona) == []
    assert [found.path for found in reads.damaged] == [path]


@pytest.mark.parametrize("name", ["cursor", "work", "backfill", "marker"])
def test_an_io_fault_is_not_taken_for_damage(persona: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """The session cursor and a page raise it; the backfill and the archive marker read it as none, as they did."""
    if name == "work":
        path = _saved_page(persona, "words")
        read = lambda: read_work(WORK_ID, persona_dir=persona)  # noqa: E731
    else:
        where, one, *_ = _READS[name]
        path = where(persona)
        read = lambda: one(persona)  # noqa: E731
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(BAD)

    def refuse(_path):
        raise PermissionError(errno.EACCES, "locked")

    monkeypatch.setattr(json_io, "read_bytes_stat", refuse)
    if name in ("cursor", "work"):
        with pytest.raises(OSError):
            read()
    else:
        assert read() is None
    assert path.read_bytes() == BAD and _kept(persona) == []


# ---- the works page ----------------------------------------------------------------------------------------------------------


def _saved_page(persona: Path, *versions: str) -> Path:
    for content in versions:
        path = storage.write_markdown(persona, _work(content), content=content)
    WorksStore(works_db_path(persona)).insert(_work(versions[-1]), content=versions[-1])
    return path


_HEADERLESS = b"words with no header\n"  # it reads as text, and its header cannot be read


@pytest.mark.large_grid(reason="A-80 (1): a damaged, empty or headerless page, with a backup and without one", ids=6)
@pytest.mark.parametrize("damage", [BAD, b"", _HEADERLESS], ids=["bad-bytes", "empty", "headerless"])
@pytest.mark.parametrize("versions", [("only words",), ("old words", "new words")], ids=["no-backup", "backup"])
def test_a_damaged_page_comes_from_its_backup_or_the_database(persona: Path, damage: bytes, versions: tuple[str, ...]) -> None:
    path = _saved_page(persona, *versions)
    path.write_bytes(damage)
    words = "only words" if len(versions) == 1 else "old words"
    assert [read_work(WORK_ID, persona_dir=persona)["content"] for _ in range(2)] == [words] * 2
    assert _kept(persona) == [damage]  # once: the second read finds a sound page
    assert not path.with_name(f"{path.name}.bak1").exists()  # the damaged page is never a backup


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # the older database that cannot be merged
@pytest.mark.parametrize(
    ("damage", "database", "stays"),
    [
        (BAD, "no-row", False),
        (_HEADERLESS, "no-row", True),
        (BAD, "missing", True),
        (BAD, "broken", True),
        (BAD, "old-not-merged", True),
        (BAD, "text-with-nul", True),
    ],
)
def test_a_page_that_cannot_be_written_anew(persona: Path, damage: bytes, database: str, stays: bool) -> None:
    path = _saved_page(persona, "only words")
    db = works_db_path(persona)
    if database in ("no-row", "old-not-merged"):
        WorksStore(db).delete(WORK_ID)
    if database == "old-not-merged":
        (persona / "data" / "works.db").write_bytes(b"not a database " * 100)
    elif database == "missing":
        for part in persona.glob("works.db*"):
            part.unlink()
    elif database == "broken":
        db.write_bytes(b"not a database " * 1000)
    elif database == "text-with-nul":
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("UPDATE works_fts SET content = ?", ("a\x00b",))
    path.write_bytes(damage)
    with pytest.raises(ValueError):
        storage.read_markdown(persona, WORK_ID)
    assert (path.read_bytes() == damage) if stays else (not path.exists())
    assert _kept(persona) == ([] if stays else [damage])
    assert db.exists() == (database != "missing")


def test_a_page_whose_write_stops_is_written_at_the_next_read(persona: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _saved_page(persona, "only words")
    path.write_bytes(BAD)

    def stop(*_a, **_k):
        raise OSError(errno.ENOSPC, "stopped")

    with monkeypatch.context() as stopped:
        stopped.setattr(storage, "write_markdown", stop)
        with pytest.raises(OSError):
            storage.read_markdown(persona, WORK_ID)
    assert path.read_bytes() == BAD
    assert storage.read_markdown(persona, WORK_ID)[1] == "only words"


# ---- the judge pointer -------------------------------------------------------------------------------------------------------


@pytest.fixture
def store(persona: Path, monkeypatch: pytest.MonkeyPatch):
    # these tests are about files; every judge step ends by freeing a model's memory, and in a CI process that has trained one
    # that garbage collection alone costs most of a test's CPU budget
    monkeypatch.setattr(relevance_judge, "release_judge", lambda: None)
    s = MemoryStore(persona / "memories.db", integrity_check=False)
    yield s
    s.close()


def _weekly(store: MemoryStore, persona: Path) -> None:
    judge_selftune._run_judge_selftune_tick(store=store, now=datetime.now(UTC), persona_dir=persona)


def _key(name: str) -> str:
    return relevance_judge.judge_knob_key(MODEL_RELEVANCE_JUDGE, name)


def _layout(store: MemoryStore, persona: Path, pointer: bytes, stored: str) -> Path:
    """``stored`` has one letter per checkpoint dir: ``u`` was in use (has its knob row), ``r`` rejected (none)."""
    root = judge_lora.champion_dir(persona)
    root.mkdir(parents=True)
    for n, kind in enumerate(stored):
        write_checkpoint(root / f"adapter-{n}")
        if kind == "u":
            store.write_judge_knob_calibration(_key(f"adapter-{n}"), slope=1.0, intercept=0.0)
    store.write_judge_knob_calibration(_key("adapter-gone"), slope=1.0, intercept=0.0)
    (root / "current").write_bytes(pointer)
    return root


_POINTERS = [BAD, b"", b"adapter-gone"]
_POINTER_IDS = ["bad-bytes", "empty", "names-nothing"]


@pytest.mark.large_grid(reason="A-80 (2): each way a pointer is damaged, against each stored layout that rebuilds it", ids=6)
@pytest.mark.parametrize("pointer", _POINTERS, ids=_POINTER_IDS)
@pytest.mark.parametrize("stored", ["u", "ur"], ids=["one-in-use", "beside-a-rejected-one"])
def test_a_damaged_pointer_is_rebuilt_before_the_clean_up(
    persona: Path, store: MemoryStore, pointer: bytes, stored: str
) -> None:
    root = _layout(store, persona, pointer, stored)
    assert judge_lora.resolve_current_checkpoint(persona) is None  # the base judge until then
    _weekly(store, persona)
    assert judge_lora.resolve_current_checkpoint(persona) == root / "adapter-0"
    assert [p.name for p in root.glob("adapter-*")] == ["adapter-0"]
    assert store.list_judge_knob_keys() == [_key("adapter-0")]
    assert pointer in _kept(persona)


@pytest.mark.large_grid(reason="A-80 (2): nothing may be deleted, for each way a pointer is damaged and each layout set aside", ids=6)
@pytest.mark.parametrize("pointer", _POINTERS, ids=_POINTER_IDS)
@pytest.mark.parametrize("stored", ["rr", "uu"], ids=["none-in-use", "two-in-use"])
def test_a_pointer_that_cannot_be_written_anew_sets_the_judge_aside(
    persona: Path, store: MemoryStore, pointer: bytes, stored: str
) -> None:
    root = _layout(store, persona, pointer, stored)
    _weekly(store, persona)
    assert not root.exists()
    [aside] = (persona / "damaged_files").glob("*/models/relevance_judge")
    assert (aside / "current").read_bytes() == pointer
    assert sorted(p.name for p in aside.glob("adapter-*")) == ["adapter-0", "adapter-1"]
    [row] = [r for r in _rows(persona) if r["action"] == "kept_aside"]
    assert row["kind"] == "json_parse_error" and "was damaged (current)" in row["detail"]


def test_a_damaged_pointer_in_a_linked_judge_folder_is_left(persona: Path, store: MemoryStore, requires_symlinks) -> None:
    root = _layout(store, persona, BAD, "uu")
    root.rename(persona / "elsewhere")
    root.symlink_to(persona / "elsewhere", target_is_directory=True)
    _weekly(store, persona)
    assert root.is_symlink() and (root / "current").read_bytes() == BAD
    assert sorted(p.name for p in root.glob("adapter-*")) == ["adapter-0", "adapter-1"]
    assert [r["action"] for r in _rows(persona)] == ["alarmed_unrecoverable"]


@pytest.mark.parametrize("pointer", _POINTERS, ids=_POINTER_IDS)
def test_a_damaged_pointer_with_no_checkpoint_is_kept_aside_and_removed(persona: Path, store: MemoryStore, pointer: bytes) -> None:
    root = _layout(store, persona, pointer, "")
    judge_selftune.repair_judge_pointer(store, persona)
    assert not (root / "current").exists()
    assert _kept(persona) == [pointer]


def _decisions(store: MemoryStore) -> None:
    """Enough new Haiku decisions for the weekly step to train. Too few to retrain weights, so on any machine it refits the knob."""
    for i in range(dev_constants.JUDGE_SELFTUNE_GATE_HANDFUL_DECISIONS + 1):
        store.log_calibration_sample(query=f"q{i}", candidate_ids=["m"], reranker_scores=[1.0], reranker_model_id="m")
        row = store._conn.execute("SELECT max(id) FROM calibration_log").fetchone()[0]
        store.write_calibration_labels(row, ["relevant"], ["relevant"], local_judge_raw_score=[2.0])


def _untrained(store: MemoryStore) -> int:
    return store.count_new_haiku_decisions(now=datetime.now(UTC))[0]


def _refuse(monkeypatch: pytest.MonkeyPatch, fault: str, after: int = 0) -> None:
    """An I/O fault on reading or looking at the pointer, on listing its folder, or on looking at the checkpoint it names or into
    it, from the call after the first ``after``."""
    module, name, hit = {
        "read": (json_io, "read_bytes_stat", "current"),
        "stat": (file_ops.os, "stat", "current"),
        "list": (file_ops.os, "listdir", "relevance_judge"),
        "checkpoint": (file_ops.os, "stat", "adapter_config.json"),
        "checkpoint-folder": (file_ops.os, "stat", "adapter-0"),
    }[fault]
    real = getattr(module, name)
    calls = []

    def refuse(path, *args, **kwargs):
        if Path(path).name == hit:
            calls.append(path)
            if len(calls) > after:
                raise OSError(errno.EIO, "bad sector", str(path))  # a failed stat or listing names its path
        return real(path, *args, **kwargs)

    monkeypatch.setattr(module, name, refuse)


@pytest.mark.large_grid(
    reason="A-80 (2): each way the pointer or its checkpoint cannot be read, and a folder that cannot be listed", ids=8
)
@pytest.mark.parametrize(
    ("fault", "pointer"),
    [
        ("read", b"adapter-0"), ("stat", b"adapter-0"), ("list", b"adapter-0"), ("list", None), ("list", b""), ("list", BAD),
        ("checkpoint", b"adapter-0"), ("checkpoint-folder", b"adapter-0"),
    ],
    ids=["read", "stat", "list", "list-no-pointer", "list-empty", "list-bad-bytes", "checkpoint", "checkpoint-folder"],
)
def test_while_the_pointer_cannot_be_read_the_weekly_job_is_skipped_and_then_trains(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    fault: str, pointer: bytes | None,
) -> None:
    root = _layout(store, persona, pointer or b"", "ur")
    if pointer is None:
        (root / "current").unlink()
    _decisions(store)
    rows = store.list_judge_knob_keys()
    monkeypatch.setattr(supervisor.cli_throttle, "background_slot", _granting_slot)
    job = next(j for j in _real_jobs(persona) if j.name == "weekly_selftune")

    def opened(*_a, **_k):
        raise AssertionError("memories.db was opened for a skipped step")

    with monkeypatch.context() as faulty:  # its own context: undoing it leaves the suite's own patches in place
        _refuse(faulty, fault)
        faulty.setattr(supervisor, "MemoryStore", opened)
        assert [job.run(), job.run()] == [JobOutcome.SKIPPED] * 2
        assert judge_lora.resolve_current_checkpoint(persona) is None  # the base judge serves meanwhile
    named = "adapter-0" if fault.startswith("checkpoint") else "current"
    warned = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and "read_pointer" in r.getMessage()]
    assert len(warned) == 1 and warned[0].endswith(named)
    assert [r["file"] for r in _rows(persona) if r["kind"] == "io_fault"] == [named]
    assert ((root / "current").read_bytes() if pointer is not None else None) == pointer
    assert sorted(p.name for p in root.glob("adapter-*")) == ["adapter-0", "adapter-1"]
    assert store.list_judge_knob_keys() == rows and _untrained(store) > 0

    if pointer == b"adapter-0":  # there is a checkpoint to read: held until the maintenance pass has read it (B51)
        assert job.run() == JobOutcome.SKIPPED
        unreadable.run_unreadable_pass(persona)
    assert job.run() == JobOutcome.COMPLETED
    if pointer in (b"", BAD):  # damaged once it reads: rebuilt from the one checkpoint that was in use
        assert (root / "current").read_bytes() == b"adapter-0"
    assert _untrained(store) == 0


def test_the_skip_and_the_current_checkpoint_come_from_one_read(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fault that starts right after the job's look: the step still tunes the checkpoint that look named, not the base."""
    _layout(store, persona, b"adapter-0", "r")
    _decisions(store)
    monkeypatch.setattr(supervisor.cli_throttle, "background_slot", _granting_slot)
    job = next(j for j in _real_jobs(persona) if j.name == "weekly_selftune")
    _refuse(monkeypatch, "read", after=1)
    assert job.run() == JobOutcome.COMPLETED
    assert _key("adapter-0") in store.list_judge_knob_keys()
    assert _key(None) not in store.list_judge_knob_keys()


def test_the_daily_step_rebuilds_the_pointer(persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _layout(store, persona, b"", "u")
    monkeypatch.setattr(relevance_judge, "label_calibration_sample", lambda *a, **k: 0)
    supervisor._run_calibration_tick(persona, provider=object())
    assert (root / "current").read_text(encoding="utf-8") == "adapter-0"


# ---- a fault on the judge that lasts (#838 build answer B45) -----------------------------------------------------------------

_ENTRY = "models/relevance_judge/current"


class _Stop(BaseException):
    """The process is killed here."""


def _entry(persona: Path) -> str | None:
    found = question_notice.read(persona)["files"]
    assert set(found) <= {_ENTRY}  # one entry for the judge, whatever met the fault
    return found[_ENTRY]["state"] if found else None


def _judge(store: MemoryStore, persona: Path, stored: str) -> tuple[Path, dict[str, bytes]]:
    """A pointer naming adapter-0 and ``_layout``'s checkpoints, each with weights. Returns the root and the trained weights."""
    root = _layout(store, persona, b"adapter-0", stored)
    trained = {}
    for n, kind in enumerate(stored):
        data = safetensors_bytes(f"weights of adapter-{n}".encode())
        (root / f"adapter-{n}" / "model.safetensors").write_bytes(data)
        if kind == "u":
            trained[f"adapter-{n}"] = data
    return root, trained


def _weights(persona: Path) -> set[bytes]:
    return {p.read_bytes() for p in persona.rglob("model.safetensors")}


def _weekly_job(persona: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(supervisor.cli_throttle, "background_slot", _granting_slot)
    return next(j for j in _real_jobs(persona) if j.name == "weekly_selftune")


def _fail_reads(monkeypatch: pytest.MonkeyPatch, file_name: str) -> None:
    """Both ways a file of the judge is read fail for ``file_name``."""
    for module, attribute in ((json_io, "read_bytes_stat"), (unreadable, "open_read")):
        real = getattr(module, attribute)

        def refuse(path, *args, _real=real, **kwargs):
            if Path(path).name == file_name:
                raise OSError(errno.EIO, "bad sector", str(path))
            return _real(path, *args, **kwargs)

        monkeypatch.setattr(module, attribute, refuse)


def _make_lasting(persona: Path) -> None:
    """The look of a judge step meets the fault, and the pass's second look finds it still there."""
    assert judge_lora.resolve_current_checkpoint(persona) is None
    assert _entry(persona) == "found_once"
    unreadable.run_unreadable_pass(persona)
    assert _entry(persona) == "lasting"


def _open_up(folder: Path) -> None:
    folder.chmod(0o700)
    for child in folder.iterdir():
        if child.is_dir():
            _open_up(child)
        else:
            child.chmod(0o600)


def _train_stub_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """The weekly step picks a weight retrain, and it fails where the checkpoint is loaded. No model is involved."""

    def fail(*_a, **_k):
        raise OSError(errno.EACCES, "cannot load")

    monkeypatch.setattr(judge_selftune, "_select_tune_grade_by_ram", lambda _ram: dev_constants.JUDGE_TUNE_GRADE_LORA)
    monkeypatch.setattr(judge_selftune, "_downgrade_for_oom_safety", lambda grade, _headroom: grade)
    monkeypatch.setattr(judge_selftune, "_run_weight_retrain", fail)


@pytest.mark.skipif(
    sys.platform == "win32" or getattr(os, "geteuid", lambda: 0)() == 0, reason="needs POSIX rights that are enforced"
)
@pytest.mark.parametrize(
    ("taken", "stored", "outcome"),
    [
        (f"{_ENTRY}", "ur", "pointer-rewritten"),
        (f"{_ENTRY}", "uu", "set-aside"),
        ("models/relevance_judge/adapter-0/model.safetensors", "ur", "set-aside"),
        ("models/relevance_judge/adapter-0", "ur", "set-aside"),
        ("models/relevance_judge", "ur", "renamed-beside"),
    ],
    ids=["pointer", "pointer-two-in-use", "file-in-checkpoint", "checkpoint-folder", "judge-folder"],
)
def test_a_right_taken_for_good_rebuilds_the_judge_and_deletes_nothing(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, taken: str, stored: str, outcome: str
) -> None:
    root, trained = _judge(store, persona, stored)
    _decisions(store)
    job = _weekly_job(persona, monkeypatch)
    (persona / taken).chmod(0)
    try:
        if taken.endswith("safetensors"):  # the look does not open it: the training meets it
            with monkeypatch.context() as training:
                _train_stub_fails(training)
                assert job.run() == JobOutcome.COMPLETED
        else:
            assert job.run() == JobOutcome.SKIPPED
        assert _entry(persona) == "found_once"
        unreadable.run_unreadable_pass(persona, at_start=True)  # a restart between the two looks: its look marks nothing
        assert _entry(persona) == "found_once"
        unreadable.run_unreadable_pass(persona)
        assert _entry(persona) == "lasting" and _untrained(store) > 0

        assert job.run() == JobOutcome.COMPLETED
        assert _entry(persona) is None and _untrained(store) == 0  # the week trains again
    finally:
        _open_up(persona)
    assert set(trained.values()) <= _weights(persona)
    [row] = [r for r in _rows(persona) if r["action"] == "kept_aside"]
    if outcome == "pointer-rewritten":
        assert (root / "current").read_bytes() == b"adapter-0" and row["quarantine_path"] is None
        return
    aside = persona / row["quarantine_path"]
    assert not root.exists() and (aside / "current").read_bytes() == b"adapter-0"
    assert "earlier weeks" in row["detail"] and row["quarantine_path"] in row["detail"]
    assert (aside.parent == root.parent) == (outcome == "renamed-beside")
    assert store.list_judge_knob_keys() == [_key(None)]  # as when no judge was ever trained


@pytest.mark.parametrize("case", ["gone-at-the-second-look", "gone-before-the-rebuild", "start-look"])
def test_a_fault_that_does_not_last_changes_nothing(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    root, trained = _judge(store, persona, "uu")
    with monkeypatch.context() as faulty:
        _fail_reads(faulty, "current")
        if case == "gone-before-the-rebuild":
            _make_lasting(persona)
        else:
            assert judge_lora.resolve_current_checkpoint(persona) is None
        if case == "start-look":
            unreadable.run_unreadable_pass(persona, at_start=True)
            assert _entry(persona) == "found_once"
            return
    if case == "gone-at-the-second-look":
        unreadable.run_unreadable_pass(persona)
    else:  # the step's look still meets it, and it has passed when the rebuild reads the pointer
        _refuse_once(monkeypatch)
        judge_selftune.repair_judge_pointer(store, persona)
    assert judge_lora.resolve_current_checkpoint(persona) == root / "adapter-0"
    assert _entry(persona) is None and not (persona / "damaged_files").exists()
    assert set(trained.values()) <= _weights(persona)


def _refuse_once(monkeypatch: pytest.MonkeyPatch) -> None:
    real, calls = json_io.read_bytes_stat, []

    def refuse(path, *args, **kwargs):
        if Path(path).name == "current" and not calls:
            calls.append(path)
            raise OSError(errno.EIO, "bad sector", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(json_io, "read_bytes_stat", refuse)


@pytest.mark.parametrize("named", [True, False], ids=["the-named-one", "one-not-named"])
def test_only_a_fault_on_the_named_checkpoint_skips_the_step(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, named: bool
) -> None:
    _judge(store, persona, "uu")
    _decisions(store)
    job = _weekly_job(persona, monkeypatch)
    _refuse(monkeypatch, "checkpoint-folder") if named else _fail_stat(monkeypatch, "adapter-1")
    assert job.run() == (JobOutcome.SKIPPED if named else JobOutcome.COMPLETED)
    assert _entry(persona) == ("found_once" if named else None)


def _fail_stat(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    real = file_ops.os.stat

    def refuse(path, *args, **kwargs):
        if Path(path).name == name:
            raise OSError(errno.EIO, "bad sector", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(file_ops.os, "stat", refuse)


@pytest.mark.parametrize("loads", [True, False], ids=["files-read", "a-file-does-not"])
def test_a_failed_training_is_the_judges_fault_only_when_the_checkpoint_does_not_read(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, loads: bool
) -> None:
    root, _trained = _judge(store, persona, "u")
    (root / "adapter-0" / "modules").mkdir()
    (root / "adapter-0" / "modules" / "deep.bin").write_bytes(b"deep")
    _decisions(store)
    _train_stub_fails(monkeypatch)
    if not loads:
        _fail_reads(monkeypatch, "deep.bin")  # a file in a folder inside the checkpoint
    _weekly(store, persona)
    assert _entry(persona) == (None if loads else "found_once")
    if not loads:  # found once: the step serves the base judge, though the pointer reads, and the pass looks
        assert judge_lora.resolve_current_checkpoint(persona) is None
        unreadable.run_unreadable_pass(persona)
        assert _entry(persona) == "lasting"


#: what is linked, and where to: the judge folder inside and outside the persona folder, and ``models/`` outside
_LINKS = {
    "linked-inside": ("models/relevance_judge", "Bob/judge-moved"),
    "linked-outside": ("models/relevance_judge", "elsewhere"),
    "models-linked-outside": ("models", "elsewhere"),
}


def _unbuilt_rows(persona: Path) -> list[dict]:
    return [r for r in _rows(persona) if "could not be rebuilt" in r["detail"]]


@pytest.mark.parametrize("blocked", ["move", "move-and-rename", "pointer-write", "knob-rows", *_LINKS])
def test_what_cannot_be_rebuilt_is_left_reported_and_counts_as_run(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, blocked: str
) -> None:
    root, trained = _judge(store, persona, "u" if blocked == "pointer-write" else "uu")
    if blocked in _LINKS:
        request.getfixturevalue("requires_symlinks")
        linked, target = (persona / _LINKS[blocked][0], persona.parent / _LINKS[blocked][1])
        linked.rename(target)
        linked.symlink_to(target, target_is_directory=True)
    job = _weekly_job(persona, monkeypatch)

    def refuse(*_a, **_k):
        raise PermissionError(errno.EACCES, "held by another program")

    with monkeypatch.context() as faulty:
        _fail_reads(faulty, "current")
        _make_lasting(persona)
        if blocked.startswith("move"):
            faulty.setattr(damaged_files, "replace_file", refuse)
        if blocked == "move-and-rename":
            faulty.setattr(judge_selftune, "replace_file", refuse)
        if blocked == "pointer-write":
            faulty.setattr(judge_lora, "save_with_backup_text", refuse)
        if blocked == "knob-rows":  # an error of another kind stops the rebuild all the same

            def locked(*_a, **_k):
                raise sqlite3.OperationalError("database is locked")

            faulty.setattr(MemoryStore, "list_judge_knob_keys", locked)
        outcomes = [job.run(), job.run()]
    if blocked == "move":
        assert outcomes[0] == JobOutcome.COMPLETED and not root.exists()
        [beside] = root.parent.glob("relevance_judge.*")
        assert (beside / "adapter-0" / "model.safetensors").read_bytes() == trained["adapter-0"]
        return
    assert outcomes == [JobOutcome.COMPLETED] * 2 and _entry(persona) == "lasting"
    [row] = _unbuilt_rows(persona)  # one inside the throttle's interval, beside the read's own
    assert "models/relevance_judge" in row["detail"]
    assert (root / "current").read_bytes() == b"adapter-0"
    if blocked in _LINKS:
        assert (persona / _LINKS[blocked][0]).is_symlink()
    assert set(trained.values()) <= _weights(root) and list(root.parent.glob("relevance_judge.*")) == []
    assert [p for p in (persona / "damaged_files").rglob("*") if p.is_file()] == []


@pytest.mark.parametrize(
    ("stored", "stop_at"),
    [("uu", "before-the-move"), ("uu", "after-the-move"), ("u", "before-the-pointer-write"), ("u", "after-the-pointer-write")],
)
def test_a_rebuild_stopped_in_the_middle_loses_nothing(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, stored: str, stop_at: str
) -> None:
    _root, trained = _judge(store, persona, stored)
    current = trained["adapter-0"]  # the other one is a superseded checkpoint, which the weekly reap takes once all reads
    job = _weekly_job(persona, monkeypatch)

    def stop(*_a, **_k):
        raise _Stop

    with monkeypatch.context() as faulty:
        _fail_reads(faulty, "current")
        _make_lasting(persona)
        module, attribute = {
            "before-the-move": (damaged_files, "replace_file"),
            "before-the-pointer-write": (judge_lora, "save_with_backup_text"),
        }.get(stop_at, (judge_selftune, "report_anomaly"))
        faulty.setattr(module, attribute, stop)
        with pytest.raises(_Stop):
            judge_selftune.repair_judge_pointer(store, persona)
        assert set(trained.values()) <= _weights(persona)
    assert job.run() == JobOutcome.COMPLETED
    assert _entry(persona) is None and current in _weights(persona)


@pytest.mark.parametrize(
    ("stored", "files"),
    [("uu", ["current"]), ("ur", ["current", "model.safetensors"])],
    ids=["two-in-use", "the-one-in-use-does-not-read"],
)
def test_the_daily_step_sets_aside_a_judge_whose_pointer_cannot_be_written_anew(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, stored: str, files: list[str]
) -> None:
    root, trained = _judge(store, persona, stored)
    monkeypatch.setattr(relevance_judge, "label_calibration_sample", lambda *a, **k: 0)
    for name in files:
        _fail_reads(monkeypatch, name)
    _make_lasting(persona)
    supervisor._run_calibration_tick(persona, provider=object())
    assert not root.exists() and set(trained.values()) <= _weights(persona / "damaged_files")


def test_a_checkpoint_that_cannot_be_looked_at_is_not_taken_for_none_stored(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _layout(store, persona, b"", "u")
    _fail_stat(monkeypatch, "adapter-0")
    judge_selftune.repair_judge_pointer(store, persona)
    assert (root / "current").read_bytes() == b"adapter-0"  # not removed, which would let the clean-up delete it


@pytest.mark.parametrize("case", ["files-read", "a-file-does-not", "the-report-fails"])
def test_the_daily_step_that_cannot_load_the_checkpoint_looks_at_its_files(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    root, _trained = _judge(store, persona, "uu")
    store.log_calibration_sample(query="q", candidate_ids=["m"], reranker_scores=[0.5], reranker_model_id="m")
    asked = []

    def no_load(full_model_dir: str | None = None):
        asked.append(full_model_dir)
        (root / "current").write_bytes(b"adapter-1")  # the report names what was loaded, whatever the pointer says by now
        raise RuntimeError("cannot load")

    monkeypatch.setattr(relevance_judge, "build_judge_provider", no_load)
    if case != "files-read":
        _fail_reads(monkeypatch, "model.safetensors")
    if case == "the-report-fails":
        monkeypatch.setattr(judge_lora, "report_io_fault", lambda *_a: 1 / 0)
    assert supervisor._run_calibration_tick(persona, provider=object()) is True
    assert asked == [str(root / "adapter-0")]
    assert len(store.sample_unlabeled_calibration_rows(limit=5, cosine=False)) == 1
    assert _entry(persona) == ("found_once" if case == "a-file-does-not" else None)
    assert [r["file"] for r in _rows(persona) if r["kind"] == "io_fault"] == (["adapter-0"] if case == "a-file-does-not" else [])


# ---- a checkpoint that reads but is damaged (#838 build answer B50) -----------------------------------------------------------

_NAMED_JSON = (
    "config.json", "tokenizer.json", "tokenizer_config.json", "modules.json", "sentence_bert_config.json",
    "config_sentence_transformers.json",
)
_BREAKS = {"cut": lambda good: good[:-2], "empty": lambda _good: b"", "zeroed": lambda good: b"\0" * len(good)}
_DAMAGED = [(name, "missing") for name in ("config.json", "model.safetensors", "tokenizer.json")] + [
    (name, how) for name in (*_NAMED_JSON, "model.safetensors") for how in _BREAKS
]


def _todays_checkpoint(folder: Path) -> None:
    """Every named file beside the three needed ones."""
    for name in _NAMED_JSON[2:]:
        (folder / name).write_bytes(b'[{"idx": 0}]' if name == "modules.json" else b'{"a": 1}')


def _damage(folder: Path, name: str, how: str) -> None:
    path = folder / name
    if how == "missing":
        path.unlink()
    else:
        path.write_bytes(_BREAKS[how](path.read_bytes()))


def _tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _daily_loads(store: MemoryStore, monkeypatch: pytest.MonkeyPatch, error: type[BaseException] = RuntimeError) -> list:
    """The daily step's load: what it was asked for, and it fails with ``error``. No model is involved."""
    store.log_calibration_sample(query="q", candidate_ids=["m"], reranker_scores=[0.5], reranker_model_id="m")
    asked: list[str | None] = []

    def no_load(full_model_dir: str | None = None):
        asked.append(full_model_dir)
        raise error("cannot load")

    monkeypatch.setattr(relevance_judge, "build_judge_provider", no_load)
    return asked


def _set_aside(persona: Path, root: Path, found: str) -> Path:
    """The judge folder was set aside whole for the damaged file ``found``; returns where it is."""
    [row] = [r for r in _rows(persona) if r["action"] == "kept_aside"]
    assert row["kind"] == "json_parse_error" and not root.exists()
    for words in (f"was damaged ({found})", "earlier weeks", row["quarantine_path"]):
        assert words in row["detail"]
    return persona / row["quarantine_path"]


@pytest.mark.large_grid(reason="A-80: each needed file missing, each named JSON file and the weights cut, empty and zeroed", ids=24)
@pytest.mark.parametrize(("name", "how"), _DAMAGED, ids=[f"{name}-{how}" for name, how in _DAMAGED])
def test_a_damaged_checkpoint_is_set_aside_and_never_loaded_again(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, name: str, how: str
) -> None:
    root, _trained = _judge(store, persona, "uu")
    _todays_checkpoint(root / "adapter-0")
    _damage(root / "adapter-0", name, how)
    before = _tree(root)
    asked = _daily_loads(store, monkeypatch)
    supervisor._run_calibration_tick(persona, provider=object())
    if how != "missing":  # found when the load fails; the next step rebuilds, with no second look
        assert asked == [str(root / "adapter-0")] and _entry(persona) == "lasting" and _tree(root) == before
        supervisor._run_calibration_tick(persona, provider=object())
    assert asked[-1] is None and len(asked) == (1 if how == "missing" else 2)  # the base judge
    assert _tree(_set_aside(persona, root, f"adapter-0/{name}")) == before
    assert _entry(persona) is None


#: nothing here is damage
_SOUND = [
    "no-memory", "no-library", "safetensors-not-importable", "safetensors-no-memory", "json-no-memory", "fewer-files",
    "several-weight-files", "bin-weights", "other-broken-files", "adapter-layout",
]


@pytest.mark.large_grid(reason="A-80, B50: every way a load fails, or a layout differs, that must set nothing aside", ids=10)
@pytest.mark.parametrize("case", _SOUND)
def test_a_sound_judge_is_never_set_aside(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    root, _trained = _judge(store, persona, "uu")
    folder = root / "adapter-0"
    if case != "fewer-files":  # what an older library saved: the three needed files alone
        _todays_checkpoint(folder)
    weights = folder / "model.safetensors"
    if case == "several-weight-files":
        (folder / "model-00002-of-00002.safetensors").write_bytes(weights.read_bytes())
        weights.rename(folder / "model-00001-of-00002.safetensors")
    elif case == "bin-weights":
        weights.rename(folder / "pytorch_model.bin")
    elif case == "other-broken-files":
        (folder / "trainer_state.json").write_bytes(b"{")
        (folder / "optimizer.safetensors").write_bytes(b"")
    elif case == "adapter-layout":
        (folder / "adapter_config.json").write_bytes(b"{}")
        (folder / "tokenizer.json").unlink()
        question_notice.note(judge_lora.pointer_file(root), persona)  # an entry left by an I/O fault that has passed
        unreadable.run_unreadable_pass(persona)
    elif case == "safetensors-not-importable":
        monkeypatch.setitem(sys.modules, "safetensors", None)

    def no_memory(*_a, **_k):
        raise MemoryError

    if case == "safetensors-no-memory":
        monkeypatch.setattr(judge_lora, "safetensors_damage", no_memory)
    elif case == "json-no-memory":
        monkeypatch.setattr(judge_lora, "parse_json_bytes", no_memory)
    before = _tree(root)
    _daily_loads(store, monkeypatch, {"no-memory": MemoryError, "no-library": ImportError}.get(case, RuntimeError))
    for _step in range(2):
        supervisor._run_calibration_tick(persona, provider=object())
    assert _tree(root) == before and _entry(persona) is None
    assert not (persona / "damaged_files").exists()


@pytest.mark.parametrize(
    ("name", "how", "movable"),
    [("tokenizer.json", "missing", True), ("tokenizer.json", "missing", False), ("config.json", "cut", False)],
    ids=["rebuilt", "missing-cannot-move", "damaged-cannot-move"],
)
def test_a_damaged_checkpoint_is_not_trained_from(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, name: str, how: str, movable: bool
) -> None:
    root, _trained = _judge(store, persona, "uu")
    _decisions(store)
    _damage(root / "adapter-0", name, how)
    if how != "missing":  # a load has failed
        judge_lora.report_load_fault(persona, judge_lora.read_pointer(root, persona_dir=persona))
    before = _tree(root)
    trained_from: list[Path | None] = []

    def train(_store, _now, persona_dir, _row_ids, _grade, _info, pointer):
        trained_from.append(judge_lora.resolve_current_checkpoint(persona_dir, read=pointer))
        return False, False

    monkeypatch.setattr(judge_selftune, "_select_tune_grade_by_ram", lambda _ram: dev_constants.JUDGE_TUNE_GRADE_LORA)
    monkeypatch.setattr(judge_selftune, "_downgrade_for_oom_safety", lambda grade, _headroom: grade)
    monkeypatch.setattr(judge_selftune, "_run_weight_retrain", train)
    if not movable:

        def refuse(*_a, **_k):
            raise PermissionError(errno.EACCES, "held by another program")

        monkeypatch.setattr(damaged_files, "replace_file", refuse)
        monkeypatch.setattr(judge_selftune, "replace_file", refuse)
    job = _weekly_job(persona, monkeypatch)
    if movable:
        assert job.run() == JobOutcome.COMPLETED and trained_from == [None]  # as when no judge was ever trained
        assert _tree(_set_aside(persona, root, f"adapter-0/{name}")) == before
        return
    assert job.run() == JobOutcome.COMPLETED and trained_from == []  # counts as run, and trains nothing
    asked = _daily_loads(store, monkeypatch)
    supervisor._run_calibration_tick(persona, provider=object())
    assert asked == [None] and _tree(root) == before
    assert len(_unbuilt_rows(persona)) == 1


# ---- how often the checkpoint is read (#838 build answer B51) ----------------------------------------------------------------


def _count_opens(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Every open of a file of a stored checkpoint, by the three ways the judge's code opens one, and every slot taken."""
    seen: list[tuple[str, str]] = []

    def count(module: object, attribute: str, kind: str) -> None:
        real = getattr(module, attribute)

        def counted(path, *args, **kwargs):
            if Path(path).parent.name.startswith("adapter-"):
                seen.append((kind, Path(path).name))
            return real(path, *args, **kwargs)

        monkeypatch.setattr(module, attribute, counted)

    count(unreadable, "open_read", "read")
    count(judge_lora, "read_bytes_stat", "json")
    count(judge_lora, "safetensors_damage", "header")

    @contextmanager
    def slot(*, now=None):  # noqa: ARG001
        seen.append(("slot", ""))
        yield True

    monkeypatch.setattr(supervisor.cli_throttle, "background_slot", slot)
    return seen


def _idle_passes(persona: Path, job_name: str, passes: int = 60) -> int:
    """``passes`` idle passes of the supervisor's loop over one gated job, the job due at the first; how often it ran."""
    jobs = [j for j in _real_jobs(persona) if j.name == job_name]

    def one(now: datetime) -> list:
        return central_cadence.run_central_pass(
            persona, jobs, is_idle=lambda: True, slot_available=lambda: True, now_wall=lambda: now
        )

    one(datetime.now(UTC))  # writes the job's cadence
    later = datetime.now(UTC) + timedelta(days=30)
    return sum(d.action == "run" for _ in range(passes) for d in one(later))


_STATES = ["no-entry", "found-once", "sound", "damaged", "does-not-read", "cannot-move", "pointer-written-anew"]


@pytest.mark.large_grid(reason="B51: the reads counted for each state of the entry, in the weekly and the daily step", ids=14)
@pytest.mark.parametrize("state", _STATES)
@pytest.mark.parametrize("job_name", ["weekly_selftune", "daily_calibration"])
def test_the_checkpoint_is_read_once_in_a_run_and_not_at_all_while_found_once(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, job_name: str, state: str
) -> None:
    root, _trained = _judge(store, persona, "u" if state == "pointer-written-anew" else "uu")
    files = sorted(p.name for p in (root / "adapter-0").iterdir())
    _decisions(store)
    loaded: list[str | None] = []
    monkeypatch.setattr(relevance_judge, "label_calibration_sample", lambda *a, **k: loaded.append(k["full_model_dir"]) or 0)
    faulty = pytest.MonkeyPatch()
    if state in ("found-once", "sound"):  # a read fault that has passed
        with monkeypatch.context() as passing:
            _fail_reads(passing, "current")
            if state == "sound":
                _make_lasting(persona)
            else:
                assert judge_lora.resolve_current_checkpoint(persona) is None
    elif state == "damaged":
        _damage(root / "adapter-0", "config.json", "cut")
        judge_lora.report_load_fault(persona, judge_lora.read_pointer(root, persona_dir=persona))
    elif state in ("does-not-read", "cannot-move"):
        _fail_reads(monkeypatch, "model.safetensors")
        judge_lora.report_load_fault(persona, judge_lora.read_pointer(root, persona_dir=persona))
        unreadable.run_unreadable_pass(persona)
    if state == "cannot-move":

        def refuse(*_a, **_k):
            raise PermissionError(errno.EACCES, "held by another program")

        monkeypatch.setattr(damaged_files, "replace_file", refuse)
        monkeypatch.setattr(judge_selftune, "replace_file", refuse)
    seen = _count_opens(monkeypatch)
    if state == "pointer-written-anew":  # the pointer does not read until it is written
        _fail_reads(faulty, "current")
        _make_lasting(persona)
        real = judge_lora.save_with_backup_text

        def save(*args, **kwargs):
            faulty.undo()
            return real(*args, **kwargs)

        monkeypatch.setattr(judge_lora, "save_with_backup_text", save)
    try:
        ran = _idle_passes(persona, job_name)
    finally:
        faulty.undo()

    opens = [o for o in seen if o[0] != "slot"]
    assert len(opens) == len(set(opens))  # one read in a run is handed on and never made again
    read = sorted(name for kind, name in opens if kind == "read")
    if state in ("no-entry", "found-once"):
        assert opens == []
    elif state in ("does-not-read", "cannot-move"):  # the read stops at the file that fails
        assert set(read) < set(files)
    else:
        assert read == files and seen[0] == ("slot", "")  # asked for before the read
    skipped = state == "found-once" and job_name == "weekly_selftune"
    assert ran == (60 if skipped else 1)
    assert _entry(persona) == {"found-once": "found_once", "cannot-move": "lasting"}.get(state)
    if job_name == "daily_calibration":
        serves = state in ("no-entry", "sound", "pointer-written-anew")
        assert loaded == [str(root / "adapter-0") if serves else None]
    else:
        assert (_untrained(store) == 0) == (state not in ("found-once", "cannot-move"))


@pytest.mark.parametrize("at_start", [False, True], ids=["pass", "start-look"])
def test_the_pass_reads_the_checkpoint_once_and_a_start_look_not_at_all(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, at_start: bool
) -> None:
    root, _trained = _judge(store, persona, "uu")
    question_notice.note(judge_lora.pointer_file(root), persona)
    seen = _count_opens(monkeypatch)
    unreadable.run_unreadable_pass(persona, at_start=at_start)
    read = sorted(name for kind, name in seen if kind == "read")
    assert read == ([] if at_start else sorted(p.name for p in (root / "adapter-0").iterdir()))
    assert _entry(persona) == ("found_once" if at_start else None)


# ---- an expired login, and the pass over a "lasting" entry (#838 build answer B56) --------------------------------------------


@pytest.fixture
def _login():
    provider_auth.reset()
    yield
    provider_auth.reset()


def _old_log_rows(store: MemoryStore) -> int:
    return store._conn.execute("SELECT COUNT(*) FROM calibration_log WHERE day_bucket = '2000-01-01'").fetchone()[0]


_HELD = {  # entry, provider, pointer bytes (None: sound), whether the run is held
    "lasting": ("lasting", "claude-cli", None, True),
    "lasting-pointer-bytes-damaged": ("lasting", "claude-cli", BAD, True),
    "lasting-pointer-names-nothing": ("lasting", "claude-cli", b"adapter-gone", True),
    "lasting-a-needed-file-missing": ("lasting", "claude-cli", None, True),  # its rebuild waits
    "lasting-provider-without-a-login": ("lasting", "ollama", None, False),
    "found-once": ("found_once", "claude-cli", None, False),
    "no-entry": (None, "claude-cli", None, False),
}


@pytest.mark.parametrize("case", list(_HELD))
def test_with_an_expired_login_a_lasting_judge_is_left_unread(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, _login, case: str
) -> None:
    entry, provider, pointer, held = _HELD[case]
    # one checkpoint in use, so that a damaged pointer can be written anew
    root, _trained = _judge(store, persona, "ur")
    files = sorted(p.name for p in (root / "adapter-0").iterdir())
    (persona / "persona_config.json").write_text(json.dumps({"provider": provider}), encoding="utf-8")
    if entry is not None:
        question_notice.note(judge_lora.pointer_file(root), persona)
    if entry == "lasting":
        judge_lora._mark_lasting(persona)
    if pointer is not None:
        (root / "current").write_bytes(pointer)
    missing = case == "lasting-a-needed-file-missing"
    if missing:
        _damage(root / "adapter-0", "config.json", "missing")
    store.log_calibration_sample("q", ["m"], [0.5], "model")
    store._conn.execute("UPDATE calibration_log SET day_bucket = '2000-01-01'")
    store._conn.commit()
    loaded: list[str | None] = []
    fitted: list[str] = []
    monkeypatch.setattr(relevance_judge, "label_calibration_sample", lambda *a, **k: loaded.append(k["full_model_dir"]) or 0)
    for name in ("derive_and_persist_floor", "derive_and_persist_cosine_floor"):
        monkeypatch.setattr(floor_calibration, name, lambda *a, _name=name, **k: fitted.append(_name))
    provider_auth.note_cli_failure("OAuth session expired")
    seen = _count_opens(monkeypatch)

    ran = _idle_passes(persona, "daily_calibration", passes=3)

    read = sorted(name for kind, name in seen if kind == "read")
    assert _old_log_rows(store) == 0
    if held:
        assert ran == 3  # never done, so it stays due
        assert [o for o in seen if o[0] != "slot"] == [] and loaded == [] and fitted == []
        assert _entry(persona) == "lasting"
        assert (root / "current").read_bytes() == b"adapter-0"
        provider_auth.reset()  # the login is back: the files are read, or the judge rebuilt, and the entry goes
        _idle_passes(persona, "daily_calibration")
        assert _entry(persona) is None and loaded == [None if missing else str(root / "adapter-0")]
    else:
        assert ran == 1 and len(loaded) == 1 and fitted
        assert read == (files if entry == "lasting" else [])
        assert _entry(persona) == ("found_once" if entry == "found_once" else None)


@pytest.mark.parametrize("pointer", [None, BAD], ids=["sound", "pointer-damaged"])
def test_the_pass_leaves_a_lasting_entry_to_the_judge_steps(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, pointer: bytes | None
) -> None:
    root, _trained = _judge(store, persona, "uu")
    question_notice.note(judge_lora.pointer_file(root), persona)
    judge_lora._mark_lasting(persona)
    if pointer is not None:
        (root / "current").write_bytes(pointer)
    seen = _count_opens(monkeypatch)
    unreadable.run_unreadable_pass(persona)
    assert seen == []
    assert _entry(persona) == "lasting"


@pytest.mark.parametrize("found_by", ["a-look-missing-a-file", "a-failed-load", "the-pass"])
def test_damage_is_lasting_at_once_and_a_later_read_fault_does_not_lower_it(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, found_by: str
) -> None:
    root, _trained = _judge(store, persona, "uu")
    question_notice.note(judge_lora.pointer_file(root), persona)  # found once
    if found_by == "a-look-missing-a-file":
        _damage(root / "adapter-0", "tokenizer.json", "missing")
        assert judge_lora.read_pointer(root, persona_dir=persona).state == "bad_checkpoint"
    else:
        _damage(root / "adapter-0", "config.json", "cut")
        if found_by == "the-pass":
            unreadable.run_unreadable_pass(persona)
        else:  # the step loaded before the entry was written
            judge_lora.report_load_fault(persona, judge_lora.PointerRead("ok", "adapter-0"))
    assert _entry(persona) == "lasting"
    _fail_reads(monkeypatch, "current")
    assert judge_lora.read_pointer(root, persona_dir=persona).state == "unreadable"
    assert _entry(persona) == "lasting"


@pytest.mark.parametrize(("name", "how"), [("tokenizer.json", "missing"), ("config.json", "cut")])
def test_the_pointer_is_not_written_anew_with_a_damaged_checkpoint(
    persona: Path, store: MemoryStore, monkeypatch: pytest.MonkeyPatch, name: str, how: str
) -> None:
    root, _trained = _judge(store, persona, "ur")
    monkeypatch.setattr(relevance_judge, "label_calibration_sample", lambda *a, **k: 0)
    _fail_reads(monkeypatch, "current")
    _make_lasting(persona)
    _damage(root / "adapter-0", name, how)
    supervisor._run_calibration_tick(persona, provider=object())
    aside = _set_aside(persona, root, f"adapter-0/{name}")
    assert (aside / "current").read_bytes() == b"adapter-0"


def test_a_judge_folder_renamed_beside_itself_is_deleted_after_14_days_or_reported(
    persona: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 9, 30, tzinfo=UTC)
    models = persona / "models"
    young, old, held = (
        models / f"relevance_judge.{_filename_safe_timestamp(now - timedelta(days=days))}" for days in (13, 15, 16)
    )
    for folder in (young, old, held, models / "relevance_judge"):
        folder.mkdir(parents=True)
    real = sidecar_sweep.delete_tree

    def delete(path):
        if Path(path) == held:
            raise PermissionError(errno.EACCES, "no right")
        real(path)

    monkeypatch.setattr(sidecar_sweep, "delete_tree", delete)
    assert sidecar_sweep.sweep_stale_sidecars(persona, now=now) == [old]
    assert sorted(models.iterdir()) == sorted([held, young, models / "relevance_judge"])
    assert [(r["kind"], r["file"]) for r in _rows(persona)] == [("io_fault", held.name)]


# ---- research notes, block by block ------------------------------------------------------------------------------------------

_BLOCKS = [
    "intro written by hand\n\n",
    "## Session 2026-09-01\n\nfirst notes, café\n\n## Findings\n\n- a\n\n",
    "## Session 2026-09-01\n\nthe same day, second\n\n",
    "## Session 2026-09-04\n\nnewest notes\n\n",
]
_FULL = "".join(_BLOCKS).encode("utf-8")
_STARTS = [len("".join(_BLOCKS[:n]).encode("utf-8")) for n in range(len(_BLOCKS))]
#: (first damaged byte, how many, the byte used, the blocks left out when no backup has them)
_DAMAGE = {
    "in-a-middle-block": (_STARTS[1] + 30, 1, b"\xff", {1}),
    "in-a-heading": (_STARTS[2] + 5, 1, b"\xff", {2}),
    "at-a-headings-start": (_STARTS[2], 1, b"\xff", {2}),
    "twice-in-a-heading-whose-sign-and-digits-show": (_STARTS[2] + 10, 2, b"\xff", {2}),  # the space and the date's first digit
    "twice-over-the-sign-of-a-heading-whose-date-stands": (_STARTS[2], 2, b"\0", {2}),
    "before-the-first-block": (3, 1, b"\0", {0}),
    "right-after-a-block": (_STARTS[2] - 2, 1, b"\0", {1}),  # the block's very next byte: accepted
    "over-a-start-line": (_STARTS[2], 21, b"\0", {1, 2}),  # the start is not certain: one damaged block with the one before
    "over-the-empty-lines-before-one": (_STARTS[2] - 2, 2, b"\0", {1}),
    "inside-a-body": (_STARTS[2] + 25, 8, b"\0", {2}),
}


def _note(persona: Path, live: bytes, backup: str | None) -> str:
    path = research_notes.notes_path(persona, "tides")
    path.parent.mkdir(parents=True)
    path.write_bytes(live)
    if backup is not None:
        path.with_name(path.name + ".bak1").write_text(backup, encoding="utf-8")
    return research_notes.read_notes(path, persona)


@pytest.mark.large_grid(reason="A-74 and A-80 (3): each damage position, with a backup and without one", ids=20)
@pytest.mark.parametrize("backup", [True, False], ids=["backup", "no-backup"])
@pytest.mark.parametrize("case", list(_DAMAGE))
def test_a_damaged_note_keeps_its_good_blocks_and_takes_the_rest_from_the_backup(persona: Path, case: str, backup: bool) -> None:
    at, width, byte, hurt = _DAMAGE[case]
    live = _FULL[:at] + byte * width + _FULL[at + width:]
    older = "".join(_BLOCKS[:-1])  # the chain holds the notes as they were before the newest block
    got = _note(persona, live, older if backup else None)
    expected = [b for n, b in enumerate(_BLOCKS) if backup and n < 3 or n not in hurt]
    assert got == "".join(expected)
    assert _kept(persona) == [live]


#: the notes' blocks each copy holds with a damaged byte (``backups`` newest first), and what the row says was put back
_PLACES = {
    "leading-text-is-block-1": ({0}, [set()], "put back: block 1 (bak1)"),
    "two-blocks": ({1, 2}, [set()], "put back: block 2 (bak1), block 3 (bak1)"),
    # the older backup's block goes in ahead of the newest one's: the numbers are counted after both are back
    "from-two-backups": ({1, 2}, [{1}, set()], "put back: block 3 (bak1), block 2 (bak2)"),
}


@pytest.mark.large_grid(reason="B37 Q2: the number a row gives, for leading text, two blocks and two backups", ids=3)
@pytest.mark.parametrize("case", list(_PLACES))
def test_a_repair_row_names_a_block_by_its_place_and_never_its_words(
    persona: Path, caplog: pytest.LogCaptureFixture, case: str
) -> None:
    hurt, backups, said = _PLACES[case]

    def damaged(blocks: set[int]) -> bytes:
        return b"".join(b.encode("utf-8")[:-6] + (b"\xff" if n in blocks else b"") + b.encode("utf-8")[-6:] for n, b in enumerate(_BLOCKS))

    path = research_notes.notes_path(persona, "tides")
    path.parent.mkdir(parents=True)
    path.write_bytes(damaged(hurt))
    for n, theirs in enumerate(backups, 1):
        path.with_name(f"{path.name}.bak{n}").write_bytes(damaged(theirs))
    caplog.set_level("DEBUG")
    assert research_notes.read_notes(path, persona) == "".join(_BLOCKS)
    row = json.dumps(_rows(persona), ensure_ascii=False)
    assert said in row
    for words in ("intro written", "first notes", "the same day", "newest notes", "## Session"):
        assert words not in row and words not in caplog.text


def test_a_note_in_which_nothing_reads_is_restored_whole_or_emptied(persona: Path) -> None:
    assert _note(persona, b"\0\0\0", _BLOCKS[1]) == _BLOCKS[1]
    path = research_notes.notes_path(persona, "tides")
    path.write_bytes(b"\0")
    path.with_name(path.name + ".bak1").unlink(missing_ok=True)
    assert research_notes.read_notes(path, persona) == ""


def test_a_block_is_taken_from_an_older_backup_when_the_newest_has_it_damaged(persona: Path) -> None:
    path = research_notes.notes_path(persona, "tides")
    path.parent.mkdir(parents=True)
    older = "".join(_BLOCKS[:-1]).encode("utf-8")
    newest = older.replace(b"first notes", b"first\xffnotes")
    path.with_name(path.name + ".bak1").write_bytes(newest)
    path.with_name(path.name + ".bak2").write_bytes(older)
    path.write_bytes(_FULL.replace(b"first notes", b"first\0notes"))
    assert research_notes.read_notes(path, persona) == "".join(_BLOCKS)
    assert not path.with_name(path.name + ".bak1").exists() and newest in _kept(persona)  # the damaged backup is set aside


@pytest.mark.parametrize("read", ["tail", "append", "recovery"])
def test_each_read_of_the_notes_repairs_them(persona: Path, read: str) -> None:
    path = research_notes.notes_path(persona, "tides")
    path.parent.mkdir(parents=True)
    path.write_bytes(("".join(_BLOCKS[1:3])).encode("utf-8").replace(b"second", b"sec\xffnd"))
    if read == "tail":
        assert research_notes.read_notes_tail(persona, "tides") == _BLOCKS[1].strip()
    elif read == "recovery":
        research_recovery._recoverable_blocks(persona, "tides")
        assert path.read_text(encoding="utf-8") == _BLOCKS[1]
    else:
        research_notes.append_session_notes(persona, "tides", "more", now=datetime(2026, 9, 5, tzinfo=UTC))
        assert path.read_text(encoding="utf-8") == _BLOCKS[1] + "## Session 2026-09-05\n\nmore\n\n"
    assert len(_kept(persona)) == 1


def test_an_empty_note_is_not_damaged(persona: Path) -> None:
    path = research_notes.notes_path(persona, "tides")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")
    assert research_notes.read_notes(path, persona) == ""
    assert _kept(persona) == [] and _rows(persona) == []
