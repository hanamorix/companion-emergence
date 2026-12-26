"""The pass 2 queue when its file cannot be read or saved (#838 2.3, build answer B72).

A queue that cannot be read is moved into ``damaged_files/`` and nothing is saved over a failed read; a later drain runs the
entries from the set-aside file; no fault of the queue or its lock reaches a reply.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from brain import cli as brain_cli
from brain import dev_constants
from brain.bridge import cli_throttle
from brain.chat import pass2_queue, tool_loop
from brain.health import json_io, unreadable
from brain.health.sidecar_sweep import sweep_stale_sidecars

_OLD = "pass2_queue.json.2026-01-01T00-00-00Z"
_NEW = "pass2_queue.json.2026-01-02T00-00-00Z"


def _record(label: str) -> dict:
    return {"id": label, "kind": "test_probe"}


def _probe(label: str, ran: list[str], then: Callable[[], object] | None = None) -> dict:
    """A record whose run notes ``label`` in ``ran``, then calls ``then``."""

    def run() -> None:
        ran.append(label)
        if then is not None:
            then()

    pass2_queue.register_test_side_effect(label, run)
    return _record(label)


def _queue(persona: Path) -> Path:
    return persona / "pass2_queue.json"


def _write(path: Path, *records: dict) -> Path:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(list(records)), encoding="utf-8")
    return path


def _ids(path: Path) -> list[str]:
    return [record["id"] for record in json.loads(path.read_bytes())]


def _set_aside(persona: Path) -> dict[str, list[str]]:
    """The entries of each set-aside queue file."""
    return {p.name: _ids(p) for p in sorted((persona / "damaged_files").glob("pass2_queue.json.*Z"))}


def _rows(persona: Path) -> set[str]:
    """The files the alarm log names."""
    log = persona / dev_constants.HEARTBEAT_LOG_NAME
    if not log.exists():
        return set()
    return {a["file"] for line in log.read_text(encoding="utf-8").splitlines() for a in json.loads(line)["anomalies"]}


def _refuse(*_args, **_kwargs):
    raise PermissionError("held by another program")


@pytest.fixture
def held(monkeypatch: pytest.MonkeyPatch):
    """``held(path, reads=n)``: the file now at ``path`` refuses its next ``reads`` reads (all of them by default), under
    whatever name it has later, as a file another program holds does."""
    holds: dict[int, float] = {}

    def refusing(real):
        def read(path, *args, **kwargs):
            try:
                inode = os.stat(path).st_ino
            except FileNotFoundError:
                return real(path, *args, **kwargs)
            if holds.get(inode, 0) > 0:
                holds[inode] -= 1
                _refuse()
            return real(path, *args, **kwargs)

        return read

    monkeypatch.setattr(json_io, "read_bytes_stat", refusing(json_io.read_bytes_stat))
    monkeypatch.setattr(unreadable, "open_read", refusing(unreadable.open_read))

    def hold(path: Path, reads: float = float("inf")) -> None:
        holds[os.stat(path).st_ino] = reads

    return hold


def _refusing_writes(monkeypatch: pytest.MonkeyPatch, refused: Callable[[Path], bool]) -> None:
    real = pass2_queue.write_json

    def write(path, *args, **kwargs):
        if refused(Path(path)):
            _refuse()
        real(path, *args, **kwargs)

    monkeypatch.setattr(pass2_queue, "write_json", write)


# ---- the queue ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("step", "live", "aside"),
    [
        (lambda persona: pass2_queue.enqueue(_record("new"), persona_dir=persona), ["new"], ["old"]),
        (lambda persona: pass2_queue.drain_pending(persona), None, ["old"]),
    ],
    ids=["write", "drain"],
)
def test_a_queue_that_cannot_be_read_is_moved_aside_at_once(tmp_path, held, step, live, aside) -> None:
    held(_write(_queue(tmp_path), _record("old")))
    step(tmp_path)
    assert (_ids(_queue(tmp_path)) if _queue(tmp_path).exists() else None) == live
    [moved] = (tmp_path / "damaged_files").glob("pass2_queue.json.*")
    assert json.loads(moved.read_text()) == [_record(label) for label in aside]
    assert "pass2_queue.json" in _rows(tmp_path)


@pytest.mark.parametrize(
    ("step", "left"),
    [
        (lambda persona: pass2_queue.enqueue(_record("new"), persona_dir=persona), ["old", "new"]),
        (lambda persona: pass2_queue._pop_by_id_locked(persona, "old"), []),
        (lambda persona: pass2_queue._peek_head_locked(persona), ["old"]),
    ],
    ids=["write", "removal", "look"],
)
def test_a_queue_held_for_one_read_loses_nothing(tmp_path, held, step, left) -> None:
    held(_write(_queue(tmp_path), _record("old")), reads=1)
    step(tmp_path)
    assert _ids(_queue(tmp_path)) == left
    assert _set_aside(tmp_path) == {}


def test_a_queue_moved_aside_while_an_entry_ran_runs_it_once_more(tmp_path, held) -> None:
    ran: list[str] = []
    pass2_queue.enqueue(_probe("a", ran, lambda: held(_queue(tmp_path), reads=2)), persona_dir=tmp_path)
    pass2_queue.drain_pending(tmp_path)
    assert list(_set_aside(tmp_path).values()) == [["a"]]
    _probe("a", ran)
    pass2_queue.enqueue(_probe("b", ran), persona_dir=tmp_path)
    pass2_queue.drain_pending(tmp_path)
    assert ran == ["a", "a", "b"]
    assert _set_aside(tmp_path) == {}


def test_a_queue_that_cannot_be_moved_is_not_saved_over(tmp_path, held, monkeypatch) -> None:
    before = _write(_queue(tmp_path), _record("old")).read_bytes()
    held(_queue(tmp_path))
    monkeypatch.setattr(unreadable, "move_aside", _refuse)

    pass2_queue.enqueue(_record("new"), persona_dir=tmp_path)
    assert pass2_queue.drain_pending(tmp_path) == 0
    assert pass2_queue.queue_length(tmp_path) == 0

    assert _queue(tmp_path).read_bytes() == before
    assert "pass2_queue.json" in _rows(tmp_path)


@pytest.mark.parametrize("exit_drain", [True, False], ids=["exit-drain", "direct"])
def test_a_removal_from_a_queue_that_cannot_be_read_or_moved_saves_nothing(tmp_path, held, monkeypatch, exit_drain) -> None:
    """The entry ran and cannot be taken out: the queue keeps what it holds, and the --no-bridge exit does not crash."""
    ran: list[str] = []
    pass2_queue.enqueue(_probe("a", ran, lambda: held(_queue(tmp_path))), persona_dir=tmp_path)
    pass2_queue.enqueue(_probe("b", ran), persona_dir=tmp_path)
    monkeypatch.setattr(unreadable, "move_aside", _refuse)
    if exit_drain:
        brain_cli._drain_pass2_at_exit(tmp_path)
    else:
        with pytest.raises(OSError):
            pass2_queue.drain_all_locked(tmp_path)
    assert ran == ["a"]
    assert _ids(_queue(tmp_path)) == ["a", "b"]


def _no_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pass2_queue, "file_lock", _refuse)


def _no_save(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pass2_queue, "write_json", _refuse)


def _no_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(json_io, "read_bytes_stat", _refuse)
    monkeypatch.setattr(unreadable, "open_read", _refuse)
    monkeypatch.setattr(unreadable, "move_aside", _refuse)


@pytest.mark.parametrize("fault", [_no_read, _no_save, _no_lock], ids=["read", "save", "lock"])
def test_no_queue_fault_reaches_the_reply(tmp_path, monkeypatch, fault) -> None:
    """``enqueue`` runs on the reply path and ``queue_length`` right after it: neither raises, and the file is named."""
    _write(_queue(tmp_path), _record("old"))
    fault(monkeypatch)
    pass2_queue.enqueue(_record("new"), persona_dir=tmp_path)
    pass2_queue.queue_length(tmp_path)
    assert "pass2_queue.json" in _rows(tmp_path)
    assert _ids(_queue(tmp_path)) == ["old"]


@pytest.mark.parametrize("own_thread", [True, False], ids=["thread", "direct"])
def test_a_drain_that_cannot_take_an_entry_out_stops(tmp_path, monkeypatch, own_thread) -> None:
    ran: list[str] = []
    for label in ("a", "b"):
        pass2_queue.enqueue(_probe(label, ran), persona_dir=tmp_path)
    _no_save(monkeypatch)
    if own_thread:
        pass2_queue.drain_in_own_thread(tmp_path)  # ends, and raises nothing
    else:
        with pytest.raises(PermissionError):
            pass2_queue.drain_all_locked(tmp_path)
    assert ran == ["a"]
    assert _ids(_queue(tmp_path)) == ["a", "b"]


# ---- the set-aside files --------------------------------------------------------------------------------------------


def test_set_aside_entries_run_first_oldest_file_first_and_leave_their_files(tmp_path) -> None:
    ran: list[str] = []
    steps: list[tuple[int, int]] = []
    _write(tmp_path / "damaged_files" / _NEW, _probe("c", ran))
    _write(tmp_path / "damaged_files" / _OLD, _probe("a", ran), _probe("b", ran))
    pass2_queue.enqueue(_probe("d", ran), persona_dir=tmp_path)

    done = pass2_queue.drain_all_locked(tmp_path, on_progress=lambda n, total: steps.append((n, total)))

    assert (ran, done, steps) == (["a", "b", "c", "d"], 4, [(1, 4), (2, 4), (3, 4), (4, 4)])
    assert list((tmp_path / "damaged_files").glob("pass2_queue.json.*")) == []


@pytest.mark.parametrize(("from_file", "written"), [(False, True), (True, False)], ids=["queued", "set-aside"])
def test_only_a_queued_entry_writes_the_current_read(tmp_path, from_file, written) -> None:
    from brain.attunement.schemas import CurrentRead, DetectorOutput

    read = CurrentRead(
        ts="2026-06-02T10:00:00Z",
        source_turn_id="t1",
        tone_label="warm",
        tone_justification="open",
        cadence_label="flowing",
        cadence_justification="long",
        mood_valence=0.5,
        mood_intensity=0.5,
        predicted_arc_shape="steady",
        schema_version=dev_constants.ATTUNEMENT_SCHEMA_VERSION,
    )
    record = {
        "id": "a1", "kind": "attunement", "turn_id": "t1", "user_message": "I had a long day.",
        "reply_text": "Tell me.", "buffer_slice": [{"id": "m0", "content": "I had a long day."}],
    }
    path = tmp_path / "damaged_files" / _OLD if from_file else _queue(tmp_path)
    _write(path, record)
    output = DetectorOutput(current_read=read, pattern_candidates=[], addressed_pattern_ids=[])
    with patch.object(tool_loop, "run_detector", return_value=output):
        assert pass2_queue.drain_pending(tmp_path) == 1
    assert (tmp_path / "attunement" / "current_read.json").exists() is written


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b'[{"id": "a", "kind": "test_probe"}, {"id": 7}]', ["a", "q"]),
        (b"[", ["q"]),
        (b"[]", ["q"]),
    ],
    ids=["one-bad-entry", "nothing-readable", "empty"],
)
def test_a_set_aside_file_that_reads_gives_its_good_entries_and_goes(tmp_path, content, expected) -> None:
    ran: list[str] = []
    _probe("a", ran)
    folder = tmp_path / "damaged_files"
    folder.mkdir()
    (folder / _OLD).write_bytes(content)
    pass2_queue.enqueue(_probe("q", ran), persona_dir=tmp_path)

    pass2_queue.drain_pending(tmp_path)
    pass2_queue.enqueue(_probe("q2", ran), persona_dir=tmp_path)
    pass2_queue.drain_pending(tmp_path)

    assert ran == [*expected, "q2"]
    assert not (folder / _OLD).exists()
    if content != b"[]":  # the damaged bytes are kept, as for the queue
        assert [p.read_bytes() for p in folder.glob(f"*/damaged_files/{_OLD}")] == [content]


def _hold_the_file(monkeypatch, held, path: Path) -> None:
    held(path)


def _refuse_its_saves(monkeypatch, held, path: Path) -> None:
    _refusing_writes(monkeypatch, lambda p: p == path)


def _no_listing(monkeypatch, held, path: Path) -> None:
    monkeypatch.setattr(unreadable, "list_dir", _refuse)


@pytest.mark.parametrize(
    "fault", [_hold_the_file, _refuse_its_saves, _no_listing], ids=["unreadable", "unrewritable", "unlistable-folder"]
)
def test_a_set_aside_file_that_cannot_be_used_runs_nothing_and_the_queue_goes_on(tmp_path, held, monkeypatch, fault) -> None:
    ran: list[str] = []
    path = _write(tmp_path / "damaged_files" / _OLD, _probe("a", ran))
    fault(monkeypatch, held, path)
    for label in ("q", "q2"):  # two drains: nothing from the file runs at either
        pass2_queue.enqueue(_probe(label, ran), persona_dir=tmp_path)
        pass2_queue.drain_pending(tmp_path)
    assert ran == ["q", "q2"]
    assert path.exists()


@pytest.mark.parametrize("fault", [_hold_the_file, _refuse_its_saves], ids=["read", "save"])
def test_a_removal_that_fails_leaves_the_file_whole_and_the_queue_goes_on(tmp_path, held, monkeypatch, fault) -> None:
    ran: list[str] = []
    path = tmp_path / "damaged_files" / _OLD
    _write(path, _probe("a", ran, lambda: fault(monkeypatch, held, path)), _probe("b", ran))
    pass2_queue.enqueue(_probe("q", ran), persona_dir=tmp_path)

    pass2_queue.drain_pending(tmp_path)

    assert ran == ["a", "q"]
    assert _ids(path) == ["a", "b"]


def test_a_set_aside_file_that_cannot_be_deleted_stays_empty_and_nothing_runs_twice(tmp_path, monkeypatch) -> None:
    ran: list[str] = []
    path = _write(tmp_path / "damaged_files" / _OLD, _probe("a", ran))
    monkeypatch.setattr(pass2_queue, "delete_file", _refuse)
    pass2_queue.drain_pending(tmp_path)
    _probe("a", ran)
    pass2_queue.drain_pending(tmp_path)
    assert (ran, _ids(path)) == (["a"], [])


def test_a_stop_between_a_run_and_its_removal_runs_the_entry_once_more(tmp_path, monkeypatch) -> None:
    ran: list[str] = []
    _write(tmp_path / "damaged_files" / _OLD, _probe("a", ran))

    def killed(*_args):
        raise KeyboardInterrupt

    with monkeypatch.context() as kill:
        kill.setattr(pass2_queue, "_take_out_of_set_aside", killed)
        with pytest.raises(KeyboardInterrupt):
            pass2_queue.drain_pending(tmp_path)
    _probe("a", ran)
    pass2_queue.drain_pending(tmp_path)
    assert ran == ["a", "a"]
    assert _set_aside(tmp_path) == {}


@contextmanager
def _refused_call(monkeypatch: pytest.MonkeyPatch):
    def refuse(**_kwargs):
        raise cli_throttle.ThrottleDeferred("expired login")

    monkeypatch.setattr(tool_loop, "run_pass2_monologue", refuse)
    with pytest.raises(cli_throttle.ThrottleDeferred):
        yield


def test_a_refused_set_aside_entry_stays_in_its_file_and_ends_the_drain(tmp_path, monkeypatch) -> None:
    ran: list[str] = []
    record = {"id": "m", "kind": "monologue", "monologue_text": "t", "visible_reply": "r"}
    path = _write(tmp_path / "damaged_files" / _OLD, record)
    pass2_queue.enqueue(_probe("q", ran), persona_dir=tmp_path)
    with _refused_call(monkeypatch):
        pass2_queue.drain_all_locked(tmp_path)
    assert (ran, _ids(path), _ids(_queue(tmp_path))) == ([], ["m"], ["q"])


def test_a_pause_after_a_set_aside_entry_runs_nothing_more(tmp_path) -> None:
    ran: list[str] = []
    path = _write(tmp_path / "damaged_files" / _OLD, _probe("a", ran), _probe("b", ran))
    pass2_queue.enqueue(_probe("q", ran), persona_dir=tmp_path)
    assert pass2_queue.drain_all_locked(tmp_path, should_pause=lambda: True) == 1
    assert (ran, _ids(path), _ids(_queue(tmp_path))) == (["a"], ["b"], ["q"])


@pytest.mark.parametrize(("days", "kept"), [(13, True), (15, False)], ids=["within", "past"])
def test_the_clean_up_takes_a_set_aside_file_that_stays_unreadable(tmp_path, held, days, kept) -> None:
    path = _write(tmp_path / "damaged_files" / _OLD, _record("a"))
    held(path)
    sweep_stale_sidecars(tmp_path, now=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=days))
    assert path.exists() is kept


def test_a_save_temp_or_a_lock_beside_a_set_aside_file_is_not_read_as_one(tmp_path) -> None:
    folder = tmp_path / "damaged_files"
    folder.mkdir()
    others = [folder / f"{_OLD}.heal.lock", folder / f"{_OLD}.t1-kabc-0123.new"]
    for path in others:
        path.write_bytes(b"")
    assert pass2_queue.drain_pending(tmp_path) == 0
    assert [p.read_bytes() for p in others] == [b"", b""]
    assert _rows(tmp_path) == set()
