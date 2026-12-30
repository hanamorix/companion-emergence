"""#838 step 23 (spec 8.5, 8.3, 2.3; A-42, A-43, A-62; build answers B14, B22): the damage note, the refusal in the shared open,
the stop with its spawn of the repair process, the run records and the detectors.

Synthetic persona "bob" only. The stop's three acts are recorded by ``tests/conftest.py::_no_real_stop``: no test starts a repair,
ends another process or exits.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from brain import cli, dev_constants
from brain.bridge import daemon, shutdown_progress, stop_everything
from brain.bridge.stop_everything import _stop_is_off as real_stop_is_off
from brain.bridge.stop_everything import spawn_repair as real_spawn_repair
from brain.emotion import engine_files
from brain.emotion.engine_files import register_command_run as real_register
from brain.health import damage_note, db_copy, integrity_retry, unreadable, walker
from brain.health.anomaly import BrainIntegrityError
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.utils import log_throttle, sqlite_open
from brain.utils.sqlite_open import OpenProfile, open_store_connection

NOTE = dev_constants.DAMAGE_NOTE_FILENAME
PAIR = ["memories.db", "hebbian.db"]


@pytest.fixture(autouse=True)
def _fresh_throttle(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})


@pytest.fixture
def persona(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    folder = tmp_path / "personas" / "bob"
    folder.mkdir(parents=True)
    return folder


def _make(path: Path, rows: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS t(x TEXT)")
        conn.executemany("INSERT INTO t VALUES (?)", [("x" * 500,)] * rows)
        conn.commit()


def _not_a_database(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not a database " * 400)


def _bad_page(path: Path) -> None:
    """A real database with one of its table pages overwritten."""
    _make(path, rows=200)
    with path.open("r+b") as fh:
        fh.seek(4096 * 3)
        fh.write(b"\xff" * 4096)


def _open(path: Path, *, check: bool = True, profile: OpenProfile | None = None) -> None:
    open_store_connection(path, caller="test", integrity_check=check, profile=profile).close()


def _note(persona: Path) -> dict | None:
    path = persona / NOTE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _rows(persona: Path) -> list[dict]:
    log = persona / dev_constants.HEARTBEAT_LOG_NAME
    if not log.exists():
        return []
    return [a for line in log.read_text(encoding="utf-8").splitlines() for a in json.loads(line)["anomalies"]]


def _write_note(persona: Path, text: str = '{"databases": ["memories.db", "hebbian.db"]}') -> None:
    (persona / NOTE).write_text(text, encoding="utf-8")


# ---- the refusal -------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "opener"),
    [
        pytest.param("memories.db", lambda p: MemoryStore(p), id="memory-checked"),
        pytest.param("memories.db", lambda p: MemoryStore(p, integrity_check=False), id="memory-unchecked"),
        pytest.param("hebbian.db", lambda p: HebbianMatrix(p), id="hebbian"),
        pytest.param("kindled_link/kindled_link.db", _open, id="subfolder-with-memories-missing"),
        pytest.param("memory_activation_baseline.db", _open, id="baseline"),
    ],
)
def test_no_database_opens_while_there_is_a_note(persona, _no_real_stop, name, opener):
    (persona / "kindled_link").mkdir()
    _write_note(persona)
    for _ in range(2):
        with pytest.raises(BrainIntegrityError, match=r"the app has stopped: memories\.db, hebbian\.db"):
            opener(persona / name)
    assert not (persona / name).exists(), "nothing connected"
    assert _no_real_stop == [("spawn", persona, [])], "one spawn per process"


def test_a_note_that_cannot_be_read_counts_as_a_note(persona):
    _write_note(persona, "{ not json")
    with pytest.raises(BrainIntegrityError, match="The app cannot tell which database it is"):
        _open(persona / "memories.db")


@pytest.fixture
def unseen(persona, monkeypatch) -> Path:
    """The note's file cannot be looked at; returns its path."""
    path = persona / NOTE
    real = damage_note.stat_path

    def look(target):
        if Path(target) == path:
            raise PermissionError(13, "Permission denied", str(target))
        return real(target)

    monkeypatch.setattr(damage_note, "stat_path", look)
    return path


def _says_unseen(said: str, path: Path) -> None:
    assert said.count(str(path)) == 1 and "Permission denied" in said and "then try again" in said
    assert said.count(path.name) == 1, "no second, quoted copy of the path (its backslashes doubled on Windows)"
    assert "so the app has stopped" not in said


@pytest.mark.parametrize("check", [True, False], ids=["checked", "unchecked"])
def test_an_open_that_cannot_tell_whether_there_is_a_note_is_refused_with_no_repair(persona, unseen, _no_real_stop, check):
    for _ in range(2):
        with pytest.raises(damage_note.NoteUnseenError) as refused:
            _open(persona / "memories.db", check=check)
    _says_unseen(str(refused.value), unseen)
    assert not integrity_retry.is_damage(refused.value) and not sqlite_open.is_lock_error(refused.value)
    assert not (persona / "memories.db").exists() and _no_real_stop == []
    assert [(r["kind"], r["file"]) for r in _rows(persona)] == [("io_fault", NOTE)]
    detail = _rows(persona)[0]["detail"]  # the row names the file in `file`
    assert "can go on once" in detail and "Permission denied" in detail and unseen.name not in detail


@pytest.mark.parametrize(("command", "code"), [("start", 2), ("run", 0)])
def test_a_start_that_cannot_tell_whether_there_is_a_note_waits_with_no_repair(
    persona, unseen, monkeypatch, _no_real_stop, capsys, command, code
):
    def never(*args, **kwargs):
        raise AssertionError("no lock is taken and no bridge started")

    for name in ("acquire_lock", "spawn_detached"):
        monkeypatch.setattr(daemon, name, never)

    assert cli.main(["supervisor", command, "--persona", "bob"]) == code

    _says_unseen(capsys.readouterr().err, unseen)
    assert _no_real_stop == [] and [r["file"] for r in _rows(persona)] == [NOTE]
    assert daemon._noted(persona) is True, "a restart waits for no service start, and no brain update is taken back"


@pytest.mark.parametrize("command", [["dream"], ["recover"]], ids=lambda c: c[0])
def test_a_dry_run_that_cannot_tell_whether_there_is_a_note_says_so_and_writes_no_row(
    persona, unseen, _no_real_stop, capsys, command
):
    _make(persona / "memories.db")

    assert cli.main([*command, "--persona", "bob", "--dry-run"]) == 1

    _says_unseen(capsys.readouterr().err, unseen)
    assert _rows(persona) == [] and _no_real_stop == []


def test_the_health_walker_takes_a_note_that_cannot_be_looked_at_for_a_disk_fault(persona, unseen, _no_real_stop):
    _make(persona / "memories.db")

    found = [a for a in walker.walk_persona(persona) if a.file == "memories.db"]

    assert [a.kind for a in found] == ["io_fault"] and _no_real_stop == []


def test_the_pass_over_unreadable_files_does_not_take_an_unlookable_note_for_a_note(persona, unseen, _no_real_stop):
    _make(persona / "memories.db")

    assert unreadable._handle(persona, persona / "memories.db", False) is False  # noqa: SLF001 - one path of the pass

    assert _rows(persona) == [] and _no_real_stop == []


def test_damage_found_while_the_note_cannot_be_looked_at_writes_no_note_and_still_stops(persona, unseen, _no_real_stop):
    with pytest.raises(OSError, match="Permission denied"):
        damage_note.write_note_once(persona, PAIR, "test")

    stop_everything.stop_for_damage(persona, PAIR, "test")

    assert not unseen.exists() and _no_real_stop == [], "no note, so no repair is started"
    assert [r["file"] for r in _rows(persona) if r["action"] == "app_stopped"] == PAIR


@pytest.mark.parametrize(
    ("holder", "spawns"),
    [(None, 1), ("own", 1), ("bridge", 1), ("another", 0)],
)
def test_a_refused_open_spawns_unless_a_repair_holds_the_start_lock(persona, monkeypatch, _no_real_stop, holder, spawns):
    pids = {None: None, "own": os.getpid(), "bridge": 111, "another": 222}
    monkeypatch.setattr(daemon, "lock_holder", lambda persona_dir: pids[holder])
    monkeypatch.setattr(stop_everything, "_bridge", lambda persona_dir: SimpleNamespace(pid=111, pid_token=None))
    _write_note(persona)
    with pytest.raises(BrainIntegrityError):
        _open(persona / "memories.db")
    assert len(_no_real_stop) == spawns


def test_the_repair_subcommand(persona, monkeypatch, _no_real_stop):
    """It asks the bridge to exit, ends every command and repairs; with no copy to restore and nothing to read the note stays."""
    monkeypatch.setattr(stop_everything, "_bridge", lambda persona_dir: SimpleNamespace(pid=111, pid_token="t"))
    monkeypatch.setattr(stop_everything.state_file, "bridge_liveness", lambda state, persona_dir: "alive")
    monkeypatch.setattr(
        stop_everything,
        "_records",
        lambda persona_dir, told=None: [  # an ended command's record is gone at the next look
            {"pid": pid, "pid_token": token} for pid, token in ((7, "a"), (8, "b")) if ("kill", pid, token) not in _no_real_stop
        ],
    )
    (persona / "memories.db").write_bytes(b"not a database " * 400)  # still damaged when the repair looks
    _write_note(persona)

    assert cli.main(["supervisor", "repair", "--persona", "bob"]) == 0

    assert _note(persona)["state"] == "cannot_be_read_or_fixed" and _note(persona)["repair"], "the finder waits for this mark"
    assert _no_real_stop == [("kill", 7, "a"), ("kill", 8, "b")], "no spawn"
    assert shutdown_progress.read_record(persona, shutdown_progress.REQUEST_FILENAME)["pid"] == 111


@pytest.mark.parametrize("found_in", ["stop-for-rebuild", "rebuild"])
def test_damage_found_on_the_way_to_a_rebuild_ends_the_start_for_the_repair(persona, monkeypatch, _no_real_stop, found_in):
    running = found_in == "stop-for-rebuild"
    looks: list = []
    monkeypatch.setattr(daemon.state_file, "is_running", lambda persona_dir: running)
    monkeypatch.setattr(daemon, "_look_before_start", lambda persona_dir: looks.append(persona_dir) or False)
    monkeypatch.setattr(daemon, "_rebuild_needed", lambda persona_dir, bridge_running: True)
    monkeypatch.setattr(daemon, "_stop_for_rebuild", lambda persona_dir, args: _write_note(persona) or 0)
    monkeypatch.setattr(daemon, "_rebuild_under_lock", lambda persona_dir: _write_note(persona))

    def never(*args, **kwargs):
        raise AssertionError("the start goes no further")

    monkeypatch.setattr(daemon, "spawn_detached", never)
    if running:
        monkeypatch.setattr(daemon, "acquire_lock", never)

    assert cli.main(["supervisor", "start", "--persona", "bob"]) == 2
    assert [call[0] for call in _no_real_stop] == ["spawn"]
    assert len(looks) == (0 if running else 1), "nothing of the kindled's is read under the note"


def test_the_stop_goes_on_when_the_commands_cannot_be_listed(persona, monkeypatch, _no_real_stop):
    def unlistable(persona_dir):
        raise OSError("fault")

    monkeypatch.setattr(engine_files, "live_command_runs", unlistable)

    stop_everything.stop_for_damage(persona, PAIR, "test")

    assert [call[0] for call in _no_real_stop] == ["spawn"]


# ---- the stop ----------------------------------------------------------------------------------------------------------------


@pytest.fixture
def stop(persona, monkeypatch, _no_real_stop):
    """A bridge (pid 111) and three running commands: 5 is the bridge's own record, 7 another, 9 an ancestor of the finder."""
    calls = _no_real_stop
    state = SimpleNamespace(bridge=111, chain={os.getpid(), 9})
    monkeypatch.setattr(stop_everything, "_bridge", lambda persona_dir: SimpleNamespace(pid=state.bridge, pid_token=None))
    monkeypatch.setattr(stop_everything, "_own_chain", lambda: state.chain)
    monkeypatch.setattr(
        stop_everything,
        "_records",
        lambda persona_dir, told=None: [
            {"pid": state.bridge, "pid_token": "b"},
            {"pid": 7, "pid_token": "a"},
            {"pid": 9, "pid_token": "c"},
        ],
    )
    monkeypatch.setattr(
        stop_everything, "_end_bridge", lambda persona_dir, bridge, *, under_bridge: calls.append(("ask_bridge", bridge.pid))
    )
    return SimpleNamespace(persona=persona, calls=calls, state=state, names=lambda: [call[0] for call in calls])


@pytest.mark.parametrize(
    ("finder", "order"),
    [
        pytest.param("outside", ["ask_bridge", "kill", "spawn"], id="outside-the-bridge"),
        pytest.param("under", ["kill", "spawn", "ask_bridge"], id="under-the-bridge"),
        pytest.param("bridge", ["kill", "spawn", "hard_exit"], id="the-bridge"),
    ],
)
def test_the_stop_ends_everything_and_spawns_the_repair(stop, finder, order):
    if finder == "under":
        stop.state.chain = {os.getpid(), 9, 111}
    elif finder == "bridge":
        stop.state.bridge = os.getpid()

    stop_everything.stop_for_damage(stop.persona, PAIR, "test")

    note = _note(stop.persona)
    assert (note["databases"], note["finder"], note["state"]) == (PAIR, "test", "waiting")
    assert stop.names() == order
    assert ("kill", 7, "a") in stop.calls and ("spawn", stop.persona, []) in stop.calls
    assert [(r["action"], r["file"]) for r in _rows(stop.persona)] == [("app_stopped", name) for name in PAIR]


@pytest.mark.parametrize(
    ("repair_holds_the_lock", "second"),
    [(True, []), (False, ["ask_bridge", "kill"])],
)
def test_a_second_finder_writes_nothing_and_ends_only_what_no_repair_is_waiting_for(stop, monkeypatch, repair_holds_the_lock, second):
    stop_everything.stop_for_damage(stop.persona, PAIR, "first")
    before, rows = _note(stop.persona), _rows(stop.persona)
    stop.calls.clear()
    monkeypatch.setattr(stop_everything, "_repair_running", lambda persona_dir: repair_holds_the_lock)

    stop_everything.stop_for_damage(stop.persona, ["works.db"], "second")

    assert (_note(stop.persona), _rows(stop.persona)) == (before, rows)
    assert stop.names() == second, "the repair was spawned once already"


@pytest.mark.parametrize(
    ("under", "acts"),
    [
        pytest.param(False, [("kill", 111, "t"), ("kill", 7, "a"), ("kill_process", 9, "c")], id="outside"),
        pytest.param(True, [("kill", 7, "a"), ("kill_process", 9, "c"), ("kill_process", 111, "t")], id="under"),
    ],
)
def test_on_a_full_disk_the_stop_still_ends_everything(persona, monkeypatch, _no_real_stop, under, acts):
    """Neither the note nor the hard-exit request can be written: the bridge is ended by its process, and with no repair to
    start, the finder ends its parents itself."""

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(damage_note, "write_json", full)
    monkeypatch.setattr(shutdown_progress, "write_record", full)
    monkeypatch.setattr(stop_everything, "_bridge", lambda persona_dir: SimpleNamespace(pid=111, pid_token="t"))
    monkeypatch.setattr(stop_everything, "_own_chain", lambda: {os.getpid(), 9, *([111] if under else [])})
    monkeypatch.setattr(
        stop_everything, "_records", lambda persona_dir, told=None: [{"pid": 7, "pid_token": "a"}, {"pid": 9, "pid_token": "c"}]
    )
    monkeypatch.setattr(stop_everything, "_kill_process", lambda pid, token: _no_real_stop.append(("kill_process", pid, token)))

    stop_everything.stop_for_damage(persona, PAIR, "test")

    assert _no_real_stop == acts
    assert _note(persona) is None


@pytest.mark.parametrize("outcome", ["refused", "never-ran"])
def test_the_finder_ends_its_parents_when_no_repair_starts(persona, monkeypatch, _no_real_stop, outcome):
    """A spawn that fails, and one that reports success while no repair process ever marks the note: each parent is ended alone,
    after everything else and before the bridge it runs under."""
    monkeypatch.setattr(stop_everything, "spawn_repair", lambda persona_dir: outcome == "never-ran")
    monkeypatch.setattr(stop_everything.kill, "MANAGER_CAP_S", 0.05)
    monkeypatch.setattr(stop_everything, "_bridge", lambda persona_dir: SimpleNamespace(pid=111, pid_token="t"))
    monkeypatch.setattr(stop_everything, "_own_chain", lambda: {os.getpid(), 9, 111})
    monkeypatch.setattr(stop_everything, "_records", lambda persona_dir, told=None: [{"pid": 9, "pid_token": "c"}])
    monkeypatch.setattr(stop_everything, "_kill_process", lambda pid, token: _no_real_stop.append(("kill_process", pid, token)))
    monkeypatch.setattr(
        shutdown_progress, "write_record", lambda *args: _no_real_stop.append(("ask_bridge",))
    )

    stop_everything.stop_for_damage(persona, PAIR, "test")

    assert _no_real_stop == [("kill_process", 9, "c"), ("ask_bridge",)]


# ---- a start that finds a note, and the refusal's row (build answer B27) ----------------------------------------------------


@pytest.mark.parametrize(("command", "code"), [("start", 2), ("run", 0)])
def test_a_start_that_finds_a_note_starts_the_repair_and_nothing_else(persona, monkeypatch, _no_real_stop, capsys, command, code):
    def never(*args, **kwargs):
        raise AssertionError("a start that finds a note takes no lock and starts no bridge")

    for name in ("acquire_lock", "spawn_detached"):
        monkeypatch.setattr(daemon, name, never)
    _write_note(persona)

    assert cli.main(["supervisor", command, "--persona", "bob"]) == code

    assert [call[0] for call in _no_real_stop] == ["spawn"]
    assert "the app has stopped: memories.db, hebbian.db" in capsys.readouterr().err
    assert daemon.status_dict(persona)["repair_pending"] is True


@pytest.mark.parametrize("name", ["works.db", "memory_activation_baseline.db"])
def test_the_shared_open_reports_a_refused_open_once(persona, _no_real_stop, name):
    if name == "works.db":
        _write_note(persona)
    else:
        sqlite_open.refuse_until_put_back(persona / name)

    for _ in range(3):
        with pytest.raises(BrainIntegrityError):
            _open(persona / name)

    assert [(r["kind"], r["file"]) for r in _rows(persona)] == [("sqlite_integrity_fail", name)]


@pytest.mark.parametrize(
    "command",
    [
        ["dream"],
        ["heartbeat"],
        ["reflex"],
        ["research"],
        ["soul", "review"],
        ["recover"],
    ],
    ids=lambda c: "-".join(c),
)
def test_a_dry_run_under_a_note_writes_no_row_and_names_the_database(persona, _no_real_stop, capsys, command):
    _make(persona / "memories.db")
    _write_note(persona)

    try:
        cli.main([*command, "--persona", "bob", "--dry-run"])
        said = capsys.readouterr().err
    except BrainIntegrityError as exc:
        said = str(exc)

    assert "the app has stopped: memories.db, hebbian.db" in said
    assert _rows(persona) == []


@pytest.mark.parametrize(
    ("database", "folder"),
    [
        pytest.param("personas/data/works.db", "personas/data", id="a-kindled-named-data"),
        pytest.param("personas/bob/data/works.db", "personas/bob", id="the-legacy-works-file"),
        pytest.param("personas/bob/kindled_link/kindled_link.db", "personas/bob", id="the-link-store"),
        pytest.param("personas/kindled_link/kindled_link.db", "personas/kindled_link", id="a-kindled-named-kindled_link"),
        pytest.param("personas/bob/attunement/patterns.db", "personas/bob", id="the-pattern-store"),
    ],
)
def test_the_persona_folder_of_a_database(persona, database, folder):
    home = persona.parent.parent
    assert damage_note.persona_dir_of(home / database) == home / folder


@pytest.mark.parametrize("state", [None, SimpleNamespace(pid=None, pid_token=None)], ids=["no-file", "healed-file"])
def test_a_bridge_that_finds_damage_ends_itself_without_a_readable_bridge_file(persona, monkeypatch, _no_real_stop, state):
    """The bridge holds the start lock all its life: that says who it is."""
    monkeypatch.setattr(stop_everything, "_bridge", lambda persona_dir: state)
    fd = daemon.acquire_lock(persona)
    try:
        stop_everything.stop_for_damage(persona, PAIR, "test")
    finally:
        daemon.release_lock(persona, fd)
    assert [call[0] for call in _no_real_stop] == ["spawn", "hard_exit"]


def test_a_database_in_a_linked_subfolder_is_still_found_damaged(persona, tmp_path, requires_symlinks):
    (tmp_path / "moved").mkdir()
    (persona / "kindled_link").symlink_to(tmp_path / "moved", target_is_directory=True)
    path = persona / "kindled_link" / "kindled_link.db"
    _not_a_database(path)
    with pytest.raises(BrainIntegrityError):
        _open(path)
    assert _note(persona)["databases"] == ["kindled_link/kindled_link.db"]


@pytest.mark.parametrize(
    ("folder", "unit", "expected"),
    [
        pytest.param("personas/bob", None, ["launcher"], id="detached"),
        pytest.param("personas/bob", 0, ["systemd-run"], id="systemd-unit"),
        pytest.param("personas/bob", 1, ["systemd-run", "systemd-run", "launcher"], id="systemd-refused"),
        pytest.param("elsewhere/bob", None, [], id="not-a-persona-folder"),
    ],
)
def test_how_the_repair_is_spawned(persona, tmp_path, monkeypatch, folder, unit, expected):
    ran: list[list[str]] = []

    def run(argv, **kwargs):
        ran.append(argv)
        return SimpleNamespace(returncode=unit if argv[0] == "systemd-run" else 0)

    monkeypatch.setattr(stop_everything.subprocess, "run", run)
    monkeypatch.setattr(stop_everything.shutil, "which", lambda name: None if unit is None else name)
    monkeypatch.setattr(stop_everything, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setenv("INVOCATION_ID", "1")

    real_spawn_repair(tmp_path / folder)

    assert ["systemd-run" if argv[0] == "systemd-run" else "launcher" for argv in ran] == expected
    for argv in ran:
        assert argv[-3:] == ["repair", "--persona", "bob"]
    units = [argv for argv in ran if argv[0] == "systemd-run"]
    if units:
        # the bridge the repair starts must outlive the unit, with the finder's environment and no value on the command line
        assert all("--property=KillMode=process" in argv for argv in units)
        assert "--setenv=KINDLED_HOME" in units[0] and "--setenv=INVOCATION_ID" in units[0]
        assert not any(str(tmp_path) in part for part in units[0] if part.startswith("--setenv"))
    for argv in units[1:]:  # an older systemd takes no bare name
        assert f"--setenv=KINDLED_HOME={tmp_path}" in argv


def test_the_launched_process_is_no_descendant_of_the_one_that_spawned_it(tmp_path):
    """The bridge's hard exit kills its descendants: the repair must not be one. A Windows venv's interpreter setting, which
    CPython drops at its start, is handed on to it."""
    out = tmp_path / "pid"
    child = f"import os,time,pathlib;pathlib.Path({str(out)!r}).write_text(f'{{os.getpid()}} ');time.sleep(20)"
    argv = [sys.executable, "-c", stop_everything._LAUNCHER, "0", sys.executable, sys.executable, "-c", child]
    subprocess.run(argv, check=True, timeout=20)
    deadline = time.monotonic() + 20
    while not (out.exists() and " " in out.read_text()) and time.monotonic() < deadline:
        time.sleep(0.02)
    launched = psutil.Process(int(out.read_text()))
    try:
        assert launched.pid not in {p.pid for p in psutil.Process().children(recursive=True)}
        if sys.platform == "linux":  # the environment the process was started with; CPython drops the entry as it starts
            assert launched.environ()["__PYVENV_LAUNCHER__"] == sys.executable
    finally:
        launched.kill()


# ---- the test session's switch -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "off"),
    [pytest.param("the-test-suite", True, id="set"), pytest.param("1", False, id="any-other-value"), pytest.param(None, False)],
)
def test_the_test_sessions_switch_stops_nothing_and_says_so(persona, monkeypatch, _no_real_stop, caplog, value, off):
    """A real child process of the suite inherits the switch: its stop must end nothing, or it ends the test runner."""
    monkeypatch.setattr(stop_everything, "_stop_is_off", real_stop_is_off)
    monkeypatch.setattr(stop_everything, "spawn_repair", real_spawn_repair)
    monkeypatch.setattr(stop_everything, "_records", lambda persona_dir, told=None: [{"pid": 7, "pid_token": "a"}])
    spawned: list = []
    monkeypatch.setattr(stop_everything.subprocess, "run", lambda argv, **kw: spawned.append(argv) or SimpleNamespace(returncode=0))
    if value is None:
        monkeypatch.delenv("KINDLED_TEST_STOP_OFF", raising=False)
    else:
        monkeypatch.setenv("KINDLED_TEST_STOP_OFF", value)

    stop_everything.stop_for_damage(persona, PAIR, "test")
    stop_everything.end_for_repair(persona, set())

    assert _note(persona)["databases"] == PAIR, "the note is written either way: every open is refused"
    assert (not _no_real_stop and not spawned) is off
    assert ("KINDLED_TEST_STOP_OFF" in caplog.text) is off


# ---- the run record ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "repair", "recorded"),
    [
        ("works.db", False, True),
        ("crystallizations.db", False, True),
        ("kindled_link/kindled_link.db", False, True),
        ("memory_activation_baseline.db", False, False),
        ("works.db", True, False),
    ],
)
def test_the_shared_open_writes_one_run_record(persona, monkeypatch, name, repair, recorded):
    registered: list[Path] = []
    monkeypatch.setattr(engine_files, "register_command_run", lambda d: (registered.append(d), real_register(d)))
    if repair:
        sqlite_open.mark_repair_process()
    (persona / name).parent.mkdir(exist_ok=True)
    _open(persona / name)
    _open(persona / name)
    assert registered == ([persona] if recorded else [])
    assert engine_files.command_run_path(persona, os.getpid()).exists() is recorded


# ---- the detectors -----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "damage", "noted"),
    [
        pytest.param("memories.db", _not_a_database, PAIR, id="not-a-database"),
        pytest.param("hebbian.db", _bad_page, PAIR, id="bad-page"),
        pytest.param("kindled_link/kindled_link.db", _not_a_database, ["kindled_link/kindled_link.db"], id="subfolder"),
    ],
)
def test_damage_found_at_an_open_stops(persona, _no_real_stop, name, damage, noted):
    damage(persona / name)
    with pytest.raises(BrainIntegrityError):
        _open(persona / name)
    assert _note(persona)["databases"] == noted
    assert _no_real_stop == [("spawn", persona, [])]


def test_the_health_walker_finds_a_damaged_works_database(persona):
    _not_a_database(persona / "works.db")
    found = walker.walk_persona(persona)
    assert "works.db" in [anomaly.file for anomaly in found]
    assert _note(persona)["databases"] == ["works.db"]


def _raising(code: int, message: str):
    def check(conn, db_path, **_):
        cause = sqlite3.OperationalError(message)
        cause.sqlite_errorcode = code
        raise BrainIntegrityError(str(db_path), message) from cause

    return check


def _rows_of(*rows: str):
    return lambda conn, db_path, **_: [(row,) for row in rows]


@pytest.mark.parametrize(
    ("check", "reported"),
    [
        pytest.param(_raising(sqlite3.SQLITE_IOERR | (1 << 8), "disk I/O error"), ["io_fault"], id="read-fault"),
        pytest.param(_raising(sqlite3.SQLITE_FULL, "database or disk is full"), ["io_fault"], id="full-disk"),
        pytest.param(_raising(sqlite3.SQLITE_CANTOPEN, "unable to open database file"), ["io_fault"], id="cannot-open"),
        pytest.param(_raising(sqlite3.SQLITE_BUSY, "database is locked"), [], id="busy"),
        pytest.param(_rows_of("Tree 2 page 3: unable to get the page. error code=266"), ["io_fault"], id="read-fault-in-a-row"),
        pytest.param(_rows_of("row 1 missing from index i", "failed to get page 9"), ["io_fault"], id="unread-page-row"),
        pytest.param(_rows_of("unable to validate the inverted index for FTS5 table main.f: x"), ["io_fault"], id="fts"),
    ],
)
def test_a_check_that_could_not_be_made_is_no_damage(persona, monkeypatch, _no_real_stop, check, reported):
    _make(persona / "memories.db")
    monkeypatch.setattr(integrity_retry, "run_integrity_check_with_retry", check)
    with pytest.raises(BrainIntegrityError):
        _open(persona / "memories.db")
    assert _note(persona) is None and _no_real_stop == []
    assert [(r["kind"], r["file"]) for r in _rows(persona)] == [(kind, "memories.db") for kind in reported]


@pytest.mark.parametrize(
    "prepare",
    [
        pytest.param(_make, id="healthy"),
        pytest.param(lambda path: None, id="new"),
        pytest.param(lambda path: path.write_bytes(b""), id="empty-no-copy"),
    ],
)
def test_a_healthy_or_new_database_opens_without_a_stop(persona, _no_real_stop, prepare):
    prepare(persona / "memories.db")
    _open(persona / "memories.db")
    assert (_note(persona), _no_real_stop, _rows(persona)) == (None, [], [])


@pytest.mark.parametrize("made", [True, False], ids=["locked", "being-created"])
def test_a_database_another_connection_holds_is_no_damage(persona, _no_real_stop, made):
    path = persona / "hebbian.db"  # not memories.db, whose search-index check first waits out the store's own long busy wait
    if made:
        _make(path)
    with closing(sqlite3.connect(path, isolation_level=None)) as other:
        other.execute("BEGIN EXCLUSIVE")
        other.execute("CREATE TABLE u(x)")
        with pytest.raises(BrainIntegrityError, match="locked"):
            _open(path, profile=OpenProfile(0.0, journal_mode=None, wal_fallback=False))
    assert (_note(persona), _no_real_stop, _rows(persona)) == (None, [], [])


def test_damage_outside_the_set_and_in_a_copy_stops_nothing(persona, _no_real_stop):
    for path in (persona / "scratch.db", persona / "sub" / "other.db", persona / "memories.db.bak1.tmp"):
        _not_a_database(path)
    for path in (persona / "scratch.db", persona / "sub" / "other.db"):
        with pytest.raises(BrainIntegrityError):
            _open(path)
    with pytest.raises(BrainIntegrityError):
        sqlite_open.check_database_file(persona / "memories.db.bak1.tmp", caller="test")
    assert _note(persona) is None and _note(persona / "sub") is None and _no_real_stop == []


def test_a_damaged_baseline_is_refused_and_stops_nothing(persona, _no_real_stop):
    path = persona / "memory_activation_baseline.db"
    _not_a_database(path)
    with pytest.raises(BrainIntegrityError, match="replaces it while it is running"):
        _open(path)
    assert _note(persona) is None and _no_real_stop == []


@pytest.mark.parametrize(
    ("name", "noted"),
    [("memories.db", PAIR), ("known_names.db", ["known_names.db"]), ("memory_activation_baseline.db", None)],
)
def test_the_copy_jobs_finding(persona, _no_real_stop, name, noted):
    _make(persona / name)
    _make(persona / f"{name}.bak1")
    (persona / name).unlink()

    db_copy.copy_databases(persona)

    if noted is None:
        assert _note(persona) is None and _no_real_stop == []
        with pytest.raises(BrainIntegrityError, match="replaces it while it is running"):
            _open(persona / name, check=False)
    else:
        assert _note(persona)["databases"] == noted
        assert [call[0] for call in _no_real_stop] == ["spawn"]


@pytest.mark.parametrize(("code", "rows"), [(sqlite3.SQLITE_IOERR, ["memories.db"]), (sqlite3.SQLITE_BUSY, [])])
def test_a_disk_fault_at_an_open_is_reported(persona, monkeypatch, code, rows):
    def fail(*args, **kwargs):
        exc = sqlite3.OperationalError("fault")
        exc.sqlite_errorcode = code
        raise exc

    monkeypatch.setattr(sqlite_open, "_set_up", fail)
    with pytest.raises(sqlite3.OperationalError):
        _open(persona / "memories.db")
    assert [r["file"] for r in _rows(persona)] == rows


def test_every_database_of_the_set_stops_the_app_or_is_rebuildable():
    from tests.unit.brain.health.test_db_copy_838 import EVERY_DATABASE

    assert set(EVERY_DATABASE) == damage_note.STOPPING_DATABASES | damage_note.REBUILDABLE_DATABASES
    assert damage_note.REBUILDABLE_DATABASES == {"memory_activation_baseline.db"}
