"""The text files no earlier step moved, on the shared text read (#838 3.10, row 11b, A-80 and the notes' part of A-74).

A works page, the session cursor (also read by the extraction backfill), the archive marker, the judge pointer and a research
note. Synthetic persona and texts only.
"""

from __future__ import annotations

import errno
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain import dev_constants
from brain.bridge import supervisor
from brain.bridge.central_cadence import JobOutcome
from brain.bridge.model_tier import MODEL_RELEVANCE_JUDGE
from brain.engines import research_notes, research_recovery
from brain.health import json_io, question_notice
from brain.health.json_io import DryRunReads
from brain.ingest import buffer, extraction_backfill
from brain.memory import judge_lora, judge_selftune, relevance_judge
from brain.memory.store import MemoryStore
from brain.tools.impls.read_work import read_work
from brain.utils import file_ops
from brain.works import Work, storage
from brain.works.location import works_db_path
from brain.works.store import WorksStore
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


@pytest.mark.large_grid(reason="A-80 (1): a damaged or empty page, with a backup and without one", ids=6)
@pytest.mark.parametrize("damage", [BAD, b"", b" \n"], ids=["bad-bytes", "empty", "blank"])
@pytest.mark.parametrize("versions", [("only words",), ("old words", "new words")], ids=["no-backup", "backup"])
def test_a_damaged_page_comes_from_its_backup_or_is_left(persona: Path, damage: bytes, versions: tuple[str, ...]) -> None:
    path = _saved_page(persona, *versions)
    path.write_bytes(damage)
    result = read_work(WORK_ID, persona_dir=persona)
    if len(versions) > 1:
        assert result["content"] == "old words" and _kept(persona) == [damage]
    else:
        assert path.name in result["error"] and path.read_bytes() == damage and _kept(persona) == []
        assert [r["action"] for r in _rows(persona)] == ["alarmed_unrecoverable"]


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
        (root / f"adapter-{n}").mkdir()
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


@pytest.mark.large_grid(reason="A-80 (2): nothing may be deleted, for each way a pointer is damaged and each layout left as it is", ids=6)
@pytest.mark.parametrize("pointer", _POINTERS, ids=_POINTER_IDS)
@pytest.mark.parametrize("stored", ["rr", "uu"], ids=["none-in-use", "two-in-use"])
def test_a_pointer_that_cannot_be_rebuilt_is_left_and_nothing_is_deleted(
    persona: Path, store: MemoryStore, pointer: bytes, stored: str
) -> None:
    root = _layout(store, persona, pointer, stored)
    rows = store.list_judge_knob_keys()
    _weekly(store, persona)
    _weekly(store, persona)
    assert (root / "current").read_bytes() == pointer
    assert sorted(p.name for p in root.glob("adapter-*")) == ["adapter-0", "adapter-1"]
    assert store.list_judge_knob_keys() == rows
    assert [r["action"] for r in _rows(persona)] == ["alarmed_unrecoverable"]  # reported, once per interval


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
