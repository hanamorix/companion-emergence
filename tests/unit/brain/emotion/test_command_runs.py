"""Engine 6, S107 step (b), HS3 (a) and (b): the run record of a command and the reader that finds the live ones.

`register_command_run(persona_dir)` writes `<persona_dir>/command_runs/<pid>.json` and removes it at exit with `atexit`, only
when the record names this process; a failed write is logged and the command goes on. `live_command_runs(persona_dir)` lists the
records of other commands that may be alive: only `<pid>.json` names count (digits that parse as a pid), a record named for this
process is left out by its name before it is read, a readable record with a dead writer is deleted, a record that cannot be read
(an I/O fault, not a JSON object, no usable pid) is decided by the pid in its file name (dead: deleted; alive or undecidable: kept
and returned marked unreadable with pid and path; an empty file is deleted either way), a failed delete is logged and that record skipped, and an unlistable folder
raises (B58 HQB Q1). Nothing calls `register_command_run` in production yet (a later step). Synthetic personas only.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from brain import dev_constants, process_identity
from brain.emotion import engine_files
from brain.utils import file_ops

REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def persona(tmp_path: Path) -> Path:
    path = tmp_path / "nell"
    path.mkdir()
    return path


@pytest.fixture
def exit_steps(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Callable[..., object], tuple[object, ...]]]:
    """The `atexit` registrations `engine_files` makes, kept instead of left on the test run's exit."""
    steps: list[tuple[Callable[..., object], tuple[object, ...]]] = []
    monkeypatch.setattr(engine_files.atexit, "register", lambda func, *args, **kwargs: steps.append((func, args)))
    return steps


@pytest.fixture
def live_other() -> Iterator[subprocess.Popen]:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        yield child
    finally:
        child.kill()
        child.wait()


def _gone_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def _put(persona: Path, pid: int, record: object, *, name: str | None = None) -> Path:
    path = engine_files.command_runs_dir(persona) / (name or f"{pid}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record if isinstance(record, str) else json.dumps(record), encoding="utf-8")
    return path


def _record_of(proc: subprocess.Popen, persona: Path) -> dict:
    return engine_files.command_run_record(pid=proc.pid, pid_token=process_identity.token_of(proc.pid), persona=persona.name)


def _logged(caplog: pytest.LogCaptureFixture, text: str) -> list[logging.LogRecord]:
    return [r for r in caplog.records if text in r.getMessage()]


# --- the record and register_command_run ---------------------------------------------------------------------------------


def test_the_folder_name_is_the_dev_constant_beside_the_progress_filename(persona: Path) -> None:
    assert dev_constants.COMMAND_RUNS_DIRNAME == "command_runs"
    assert engine_files.command_runs_dir(persona) == persona / "command_runs"
    assert engine_files.command_run_path(persona, 77) == persona / "command_runs" / "77.json"


@pytest.mark.real_rebuild_step(reason="calls the real register_command_run, which the conftest otherwise makes a no-op")
def test_register_writes_this_processs_record_and_registers_one_exit_step(
    persona: Path, exit_steps: list[tuple[Callable[..., object], tuple[object, ...]]]
) -> None:
    engine_files.register_command_run(persona)
    path = engine_files.command_run_path(persona, os.getpid())
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "version": 1,
        "pid": os.getpid(),
        "pid_token": process_identity.own_token(),
        "persona": "nell",
    }
    assert exit_steps == [(engine_files._remove_own_command_run, (persona,))]


@pytest.mark.real_rebuild_step(reason="calls the real register_command_run, which the conftest otherwise makes a no-op")
def test_the_exit_step_removes_only_a_record_that_names_this_process(
    persona: Path, live_other: subprocess.Popen, exit_steps: list[tuple[Callable[..., object], tuple[object, ...]]]
) -> None:
    other = _put(persona, live_other.pid, _record_of(live_other, persona))
    engine_files.register_command_run(persona)
    own = engine_files.command_run_path(persona, os.getpid())
    assert own.exists()

    # The record at this process's path now names another process's identity (a pid reused after a crash): it is not ours.
    own.write_text(
        json.dumps(engine_files.command_run_record(pid=os.getpid(), pid_token="linux:other:1:1", persona="nell")), encoding="utf-8"
    )
    func, args = exit_steps[0]
    func(*args)
    assert own.exists() and other.exists()

    engine_files.register_command_run(persona)  # a fresh record of ours
    func, args = exit_steps[1]
    func(*args)
    assert not own.exists()  # removed
    assert other.exists()  # another process's record is never touched


def test_the_exit_step_with_no_record_does_nothing_and_never_raises(persona: Path) -> None:
    engine_files._remove_own_command_run(persona)
    assert not engine_files.command_runs_dir(persona).exists()


@pytest.mark.real_rebuild_step(reason="calls the real register_command_run, which the conftest otherwise makes a no-op")
def test_a_failed_register_goes_on_unregistered_and_is_logged_once(
    persona: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    exit_steps: list[tuple[Callable[..., object], tuple[object, ...]]],
) -> None:
    def refuse(*args: object, **kwargs: object) -> bool:
        raise OSError("disk full")

    monkeypatch.setattr(engine_files, "write_json", refuse)
    with caplog.at_level(logging.WARNING, logger=engine_files.logger.name):
        engine_files.register_command_run(persona)
        engine_files.register_command_run(persona)  # the second failure is throttled
    assert exit_steps == []  # nothing was written, so nothing is removed at exit
    assert len(_logged(caplog, "could not write this command's run record")) == 1
    assert engine_files.live_command_runs(persona) == []


# --- live_command_runs ------------------------------------------------------------------------------------------------------


def test_a_missing_folder_reads_as_no_records_and_is_not_created(persona: Path) -> None:
    assert engine_files.live_command_runs(persona) == []
    assert not engine_files.command_runs_dir(persona).exists()


@pytest.mark.real_rebuild_step(reason="calls the real register_command_run, which the conftest otherwise makes a no-op")
def test_a_live_other_command_is_listed_and_this_processs_own_record_is_left_out(
    persona: Path, live_other: subprocess.Popen, exit_steps: list[tuple[Callable[..., object], tuple[object, ...]]]
) -> None:
    record = _record_of(live_other, persona)
    path = _put(persona, live_other.pid, record)
    engine_files.register_command_run(persona)
    assert engine_files.live_command_runs(persona) == [record]
    assert path.exists() and engine_files.command_run_path(persona, os.getpid()).exists()  # neither was deleted


def test_a_record_whose_writer_is_dead_is_deleted_and_not_listed(persona: Path) -> None:
    pid = _gone_pid()
    record = engine_files.command_run_record(pid=pid, pid_token=process_identity.own_token(), persona="nell")
    path = _put(persona, pid, record)
    assert engine_files.live_command_runs(persona) == []
    assert not path.exists()


def test_a_record_whose_pid_now_carries_another_token_is_deleted(persona: Path, live_other: subprocess.Popen) -> None:
    record = engine_files.command_run_record(pid=live_other.pid, pid_token="linux:not-this-one:1:1", persona="nell")
    path = _put(persona, live_other.pid, record)
    if not process_identity.is_token(process_identity.token_of(live_other.pid)):
        pytest.skip("this system gives no readable identity token, so a reused pid cannot be told apart")
    assert engine_files.live_command_runs(persona) == []
    assert not path.exists()


@pytest.mark.parametrize(
    "content",
    [
        "this is not json {",
        "",
        "[1, 2, 3]",
        '"a string"',
        {"version": 1, "pid_token": "t", "persona": "nell"},
        {"version": 1, "pid": "123", "pid_token": "t"},
        {"version": 1, "pid": True, "pid_token": "t"},
        {"version": 1, "pid": 0, "pid_token": "t"},
        {"version": 1, "pid": -5, "pid_token": "t"},
        {"version": 1, "pid": None},
    ],
)
@pytest.mark.no_base_failure(
    reason="the old test of this behaviour (deleted whatever the writer) is renamed because only the dead-writer half survives; base deletes these too"
)
def test_an_unreadable_record_or_one_with_no_usable_pid_of_a_dead_writer_is_deleted(persona: Path, content: object) -> None:
    """Decided by the pid in the FILE NAME: a gone pid, so the record is deleted."""
    path = _put(persona, _gone_pid(), content)
    assert engine_files.live_command_runs(persona) == []
    assert not path.exists()


def test_an_empty_record_whose_file_name_pid_is_alive_is_deleted(
    persona: Path, live_other: subprocess.Popen, caplog: pytest.LogCaptureFixture
) -> None:
    path = _put(persona, live_other.pid, "")
    assert engine_files.live_command_runs(persona) == []
    assert not path.exists()
    assert len(_logged(caplog, "empty command run record")) == 1


@pytest.mark.parametrize(
    "content",
    [
        "this is not json {",
        "[1, 2, 3]",
        '"a string"',
        {"version": 1, "pid_token": "t", "persona": "nell"},
        {"version": 1, "pid": "123", "pid_token": "t"},
        {"version": 1, "pid": True, "pid_token": "t"},
        {"version": 1, "pid": 0, "pid_token": "t"},
        {"version": 1, "pid": None},
    ],
)
@pytest.mark.no_base_failure(reason="behaviour unchanged: dropping the empty row only renumbered an id")
def test_an_unreadable_record_or_one_with_no_usable_pid_whose_file_name_pid_is_alive_is_kept_and_returned_marked_unreadable(
    persona: Path, live_other: subprocess.Popen, content: object
) -> None:
    path = _put(persona, live_other.pid, content)
    assert engine_files.live_command_runs(persona) == [{engine_files.UNREADABLE_RUN_KEY: True, "pid": live_other.pid, "path": str(path)}]
    assert path.exists()  # it may name a live command: never deleted


def test_a_record_whose_body_pid_differs_from_its_file_name_pid_is_decided_by_the_file_name_pid(
    persona: Path, live_other: subprocess.Popen
) -> None:
    """The file name is the record's identity (B58 HQB Q1): a hand-edited body pid never makes the caller name another file."""
    other_body_pid = live_other.pid + 1 if live_other.pid + 1 != os.getpid() else live_other.pid + 2
    record = engine_files.command_run_record(pid=other_body_pid, pid_token="t", persona="nell")
    path = _put(persona, live_other.pid, record)
    assert engine_files.live_command_runs(persona) == [{engine_files.UNREADABLE_RUN_KEY: True, "pid": live_other.pid, "path": str(path)}]


def test_a_record_named_for_this_process_is_left_out_by_its_name_before_it_is_read(
    persona: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    own = _put(persona, os.getpid(), "this is not json {")
    asked: list[Path] = []
    real = engine_files._read_command_run
    monkeypatch.setattr(engine_files, "_read_command_run", lambda path: asked.append(path) or real(path))
    assert engine_files.live_command_runs(persona) == []
    assert asked == [] and own.exists()  # not read, not deleted, not returned as unreadable


@pytest.mark.no_base_failure(reason="pins that HQB's 'no usable token' does not make a token-less record unreadable; base returns it as written too")
def test_a_record_with_no_token_is_a_valid_record_and_is_returned_as_written(persona: Path, live_other: subprocess.Popen) -> None:
    record = engine_files.command_run_record(pid=live_other.pid, pid_token=None, persona="nell")
    _put(persona, live_other.pid, record)
    assert engine_files.live_command_runs(persona) == [record]  # kill_command answers unknown_identity for it (HS3 (c))


def test_a_folder_with_a_records_name_is_an_unreadable_record_decided_by_its_name_pid(
    persona: Path, live_other: subprocess.Popen
) -> None:
    folder = engine_files.command_runs_dir(persona) / f"{live_other.pid}.json"
    folder.mkdir(parents=True)
    assert engine_files.live_command_runs(persona) == [
        {engine_files.UNREADABLE_RUN_KEY: True, "pid": live_other.pid, "path": str(folder)}
    ]
    assert folder.is_dir()


def test_a_name_whose_digits_do_not_parse_as_a_pid_is_ignored() -> None:
    assert engine_files._run_record_pid("123.json") == 123
    assert engine_files._run_record_pid(("9" * 5000) + ".json") is None  # more digits than Python converts
    assert engine_files._run_record_pid("12a.json") is None
    assert engine_files._run_record_pid("12.json.tmp") is None
    assert engine_files._run_record_pid("٣.json") is None  # not ASCII digits


def test_a_name_whose_number_the_platform_cannot_hold_as_a_pid_is_ignored() -> None:
    """B58 HQB: a name whose digits do not parse as a pid is ignored; a number beyond the platform's pid range is not a pid either."""
    assert engine_files._run_record_pid("99999999999999999999.json") is None
    assert engine_files._run_record_pid("0.json") is None
    assert engine_files._run_record_pid("4242.json") == 4242


def test_a_record_named_for_a_pid_the_platform_cannot_hold_is_not_listed_and_is_left_alone(persona: Path) -> None:
    """On base it read as alive (the liveness check raised, which counts as alive) and blocked every start."""
    path = _put(persona, 0, "this is not json {", name="99999999999999999999.json")
    assert engine_files.live_command_runs(persona) == []
    assert path.exists()


def test_a_record_that_holds_a_pid_the_platform_cannot_hold_is_decided_by_its_file_name(
    persona: Path, live_other: subprocess.Popen
) -> None:
    path = _put(persona, live_other.pid, {"version": 1, "pid": 99999999999999999999, "pid_token": None})
    assert engine_files.live_command_runs(persona) == [{engine_files.UNREADABLE_RUN_KEY: True, "pid": live_other.pid, "path": str(path)}]


def test_only_names_of_the_form_pid_dot_json_are_records_and_other_entries_are_left_alone(
    persona: Path, live_other: subprocess.Popen
) -> None:
    record = _record_of(live_other, persona)
    kept = [
        _put(persona, 0, record, name="notes.txt"),
        _put(persona, 0, record, name="abc.json"),
        _put(persona, 0, record, name=f"{live_other.pid}.json.tmp"),
        _put(persona, 0, record, name=f"{live_other.pid}.json.bak1"),
        _put(persona, 0, record, name=f"x{live_other.pid}.json"),
        _put(persona, 0, "garbage", name=".json"),
        _put(persona, 0, "garbage", name="1.2.json"),
    ]
    folder = engine_files.command_runs_dir(persona) / f"{_gone_pid()}.json"  # a folder with a dead writer's record name
    folder.mkdir()
    assert engine_files.live_command_runs(persona) == []  # not deletable as a file: logged and left, naming nothing alive
    assert all(path.exists() for path in kept)
    assert folder.is_dir()


def test_a_failed_delete_is_logged_and_that_record_skipped_without_failing_the_read(
    persona: Path, live_other: subprocess.Popen, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    dead = _put(persona, _gone_pid(), "this is not json {")
    live = _record_of(live_other, persona)
    _put(persona, live_other.pid, live)

    def refuse(path: object) -> None:
        raise PermissionError("held open")

    monkeypatch.setattr(file_ops, "delete_file", refuse)
    with caplog.at_level(logging.WARNING, logger=engine_files.logger.name):
        runs = engine_files.live_command_runs(persona)
    assert runs == [live]  # the live record is still returned
    assert dead.exists()
    assert len(_logged(caplog, "could not delete the command run record")) == 1


def test_a_record_that_cannot_be_read_because_of_an_io_fault_is_decided_by_its_name_pid_and_returned_unreadable_when_alive(
    persona: Path, live_other: subprocess.Popen, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = _put(persona, live_other.pid, _record_of(live_other, persona))

    def broken(*args: object, **kwargs: object) -> object:
        raise OSError("input/output error")

    monkeypatch.setattr(engine_files, "read_json", broken)
    with caplog.at_level(logging.WARNING, logger=engine_files.logger.name):
        runs = engine_files.live_command_runs(persona)
    assert runs == [{engine_files.UNREADABLE_RUN_KEY: True, "pid": live_other.pid, "path": str(path)}]
    assert path.exists()  # it may name a live command: never deleted for a read fault
    assert len(_logged(caplog, "could not read the command run record")) == 1


def test_a_record_that_cannot_be_read_because_of_an_io_fault_is_deleted_when_its_name_pid_is_dead(
    persona: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = _gone_pid()
    path = _put(persona, pid, engine_files.command_run_record(pid=pid, pid_token=None, persona="nell"))

    def broken(*args: object, **kwargs: object) -> object:
        raise OSError("input/output error")

    monkeypatch.setattr(engine_files, "read_json", broken)
    assert engine_files.live_command_runs(persona) == []
    assert not path.exists()


@pytest.mark.no_base_failure(reason="pins the gone-file skip: base reaches the same answer by deleting a file that is not there")
def test_a_record_that_is_gone_when_it_is_checked_is_skipped_not_returned_as_unreadable(
    persona: Path, live_other: subprocess.Popen, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _put(persona, live_other.pid, "this is not json {")

    def removed_by_its_own_command(p: Path, **kw: object) -> None:
        p.unlink()  # the command ended and removed its record between the listing and the read
        return None

    monkeypatch.setattr(engine_files, "_read_command_run", removed_by_its_own_command)
    assert engine_files.live_command_runs(persona) == []
    assert not path.exists()


def test_a_record_whose_existence_cannot_be_checked_is_decided_by_its_name_pid(
    persona: Path, live_other: subprocess.Popen, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _put(persona, live_other.pid, "this is not json {")

    def broken(p: object) -> object:
        raise PermissionError("no access")

    monkeypatch.setattr(file_ops, "stat_path", broken)
    assert engine_files.live_command_runs(persona) == [{engine_files.UNREADABLE_RUN_KEY: True, "pid": live_other.pid, "path": str(path)}]
    assert path.exists()


def test_a_liveness_check_that_fails_reads_as_alive_and_the_record_is_kept(
    persona: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = _put(persona, 987654, "this is not json {")

    def broken(pid: object, recorded: object) -> bool:
        raise OverflowError("Python int too large to convert to C int")

    monkeypatch.setattr(process_identity, "holder_alive", broken)
    with caplog.at_level(logging.WARNING, logger=engine_files.logger.name):
        assert engine_files.live_command_runs(persona) == [{engine_files.UNREADABLE_RUN_KEY: True, "pid": 987654, "path": str(path)}]
    assert path.exists()
    assert len(_logged(caplog, "read as alive")) == 1


def test_a_list_dir_error_is_raised_out_of_the_reader_and_nothing_is_deleted(
    persona: Path, live_other: subprocess.Popen, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _put(persona, live_other.pid, _record_of(live_other, persona))

    def refuse(folder: object) -> list[str]:
        raise PermissionError("no access")

    monkeypatch.setattr(file_ops, "list_dir", refuse)
    with pytest.raises(PermissionError):
        engine_files.live_command_runs(persona)
    assert path.exists()


def test_records_come_back_in_file_name_order(persona: Path, live_other: subprocess.Popen) -> None:
    second = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        records = [_record_of(live_other, persona), _record_of(second, persona)]
        for record in records:
            _put(persona, record["pid"], record)
        names = sorted(str(r["pid"]) + ".json" for r in records)
        assert [f"{r['pid']}.json" for r in engine_files.live_command_runs(persona)] == names
    finally:
        second.kill()
        second.wait()


# --- the real process: atexit runs for a normal exit and a killed one leaves the record for the next reader ----------------


def _run_child(persona: Path, exit_with: str) -> None:
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from brain.emotion import engine_files\n"
        "engine_files.register_command_run(Path(sys.argv[1]))\n"
        "assert engine_files.command_run_path(Path(sys.argv[1]), __import__('os').getpid()).exists()\n"
        + exit_with
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH", "")]))
    result = subprocess.run(
        [sys.executable, "-P", "-c", code, str(persona)], capture_output=True, text=True, env=env, cwd=str(REPO_ROOT), timeout=300, check=False
    )
    assert result.returncode == 0, result.stderr


def test_a_command_that_exits_normally_removes_its_record_at_exit(persona: Path) -> None:
    _run_child(persona, "sys.exit(0)\n")
    assert list(engine_files.command_runs_dir(persona).iterdir()) == []


def test_a_command_that_dies_without_running_exit_steps_leaves_a_record_the_next_read_deletes(persona: Path) -> None:
    _run_child(persona, "__import__('os')._exit(0)\n")
    left = list(engine_files.command_runs_dir(persona).iterdir())
    assert len(left) == 1  # no atexit ran
    assert engine_files.live_command_runs(persona) == []  # its writer is dead
    assert not left[0].exists()
