"""The stop that damage in a database causes, and the spawn of the repair process (#838 spec 8.5).

:func:`stop_for_damage` is what a finder calls: it writes the damage note, ends the bridge and every other running command, and
spawns ``nell supervisor repair`` as a process of its own. Every finder runs the ending, which changes nothing the second time;
the note and its report rows are written once, and one process spawns the repair at most once.

Order. A finder that is neither the bridge nor under it ends the bridge first. A finder that is the bridge, or under it, ends it
last, because ending the bridge ends the finder; until then the bridge can still write, for the time it takes to end the other
commands and to start the repair (accepted, P4). A command that is a parent of the finder cannot be ended from inside its own
tree, so the finder does not try: the spawned process ends it, as it ends every command with a run record for as long as it
waits (:func:`end_for_repair`); when no repair process could be started, the finder ends its parents itself, each alone, as its
last act before the bridge.

Accepted edges (#838 step 23, P4): a note that cannot be written (a full or read-only disk) still ends everything, but no repair
follows and the next open meets the damage again; a command whose run record could not be written is missed, and one whose
record cannot be read is not ended by the finder; two commands that find damage in the same instant can each freeze the other
while ending it, and stay so until ended by hand; a process that is killed part way leaves the rest running until the next
finder.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from brain import process_identity
from brain.bridge import daemon, kill, shutdown, shutdown_progress, state_file
from brain.health import damage_note
from brain.health.anomaly import BrainAnomaly
from brain.health.json_io import system_error
from brain.health.report import report_anomaly, report_io_fault

logger = logging.getLogger(__name__)

# What a repair's unit needs to find the same home and code, for a systemd that must be told the values.
_UNIT_ENV = ("KINDLED_HOME", "NELLBRAIN_HOME", "XDG_DATA_HOME", "PATH", "PYTHONPATH")
# A variable name a transient systemd unit can be given.
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# The intermediate that starts the repair and exits, so that the repair is nobody's descendant: `hard_exit` kills the bridge's.
_LAUNCHER = (
    "import os,subprocess,sys;n=subprocess.DEVNULL;"
    "os.environ.update({'__PYVENV_LAUNCHER__':sys.argv[2]} if sys.argv[2] else {});"  # CPython drops it at its own start
    "s=lambda f:subprocess.Popen(sys.argv[3:],stdin=n,stdout=n,stderr=n,start_new_session=True,creationflags=f)\n"
    "f=int(sys.argv[1])\n"
    # Windows: out of the job object of the process that started this, or its end takes the repair. A job that allows no
    # breakaway refuses the flag, and the repair then starts inside it.
    "try:s(f|getattr(subprocess,'CREATE_BREAKAWAY_FROM_JOB',0))\n"
    "except PermissionError:s(f)\n"
)
# The persona folders this process has already spawned a repair for.
_spawned: set[str] = set()
# Set by the test session alone (tests/conftest.py), and inherited by the real child processes the tests start: a child that
# meets a damaged database must not end processes, start a repair or ask a bridge to exit, because the process it would end is
# the test runner. Read in `_stop_is_off` and nowhere else; every time it takes effect the log says so.
STOP_OFF_ENV = "KINDLED_TEST_STOP_OFF"
STOP_OFF_VALUE = "the-test-suite"


def _stop_is_off(persona_dir: Path) -> bool:
    """True in a test session: what the stop would have done is logged instead of done."""
    if os.environ.get(STOP_OFF_ENV) != STOP_OFF_VALUE:
        return False
    logger.error(
        "%s is set: the app is NOT stopped and no repair is started for the damaged database of %s. This setting is only for "
        "the test suite; remove it.",
        STOP_OFF_ENV,
        persona_dir,
    )
    return True


def stop_for_damage(persona_dir: Path, databases: list[str], finder: str, *, older: str | None = None) -> None:
    """Turn the whole app off for damage in ``databases`` (persona-relative names). Does not return when this is the bridge.
    ``older`` names the one that was older than the app's own records of it (spec 8.6), for the note."""
    writer: bool | None
    try:
        writer = damage_note.write_note_once(persona_dir, databases, finder, older=older)
    except (OSError, ValueError) as exc:
        logger.error("could not write the damage note in %s (%s); stopping without it", persona_dir, exc)
        # The note or its temp file: the row names the note, so neither needs its path in the error.
        report_io_fault(persona_dir, damage_note.note_path(persona_dir), system_error(exc))
        writer = None
    if writer is False and _repair_running(persona_dir):
        return
    logger.error("damage found in %s by %s: stopping", ", ".join(databases), finder)
    if writer is not False:
        for name in databases:
            report_anomaly(
                persona_dir,
                BrainAnomaly(
                    timestamp=datetime.now(UTC),
                    file=name,
                    kind="sqlite_integrity_fail",
                    action="app_stopped",
                    quarantine_path=None,
                    likely_cause="unknown",
                    detail="the database is damaged: the app is stopped until it is repaired",  # wording: owner, end of build
                ),
            )
    if _stop_is_off(persona_dir):
        return
    bridge = _bridge_to_end(persona_dir)
    chain = _own_chain()
    under_bridge = bridge is not None and bridge.pid in chain
    if bridge is None:
        logger.warning("no bridge of %s is known: ending the other commands only", persona_dir)
    elif not under_bridge:
        _end_bridge(persona_dir, bridge, under_bridge=False)
    _, parents = _end_commands(persona_dir, bridge_pid=None if bridge is None else bridge.pid, chain=chain)
    mark = damage_note.repair_mark(persona_dir)  # before the spawn: the repair's own mark is a new one
    started = False  # with no note (writer is None) a repair has nothing to repair by
    if writer:
        started = _spawn_once(persona_dir)
    elif writer is False:
        started = spawn_repair_if_needed(persona_dir)
    if parents and not (started and _repair_marked(persona_dir, mark)):
        # No repair process could be started: this process ends its own parents itself, each alone, as its very last act
        # (spec 8.5), because one of them, such as a chat in the terminal, can go on writing to the damaged database.
        for record in parents:
            _kill_process(record["pid"], record.get("pid_token"))
    if under_bridge:
        if bridge.pid == os.getpid() and bridge.pid_token in (None, process_identity.own_token()):
            _hard_exit(persona_dir)
        else:
            _end_bridge(persona_dir, bridge, under_bridge=True)


def spawn_repair_if_needed(persona_dir: Path) -> bool:
    """Spawn the repair for a note that is already there, once per process, unless a repair is running (spec 8.5, S81). True
    when this call started one."""
    if str(persona_dir) not in _spawned and not _repair_running(persona_dir):
        return _spawn_once(persona_dir)
    return False


def _repair_marked(persona_dir: Path, before: object) -> bool:
    """Wait for the repair process's mark in the note; a spawn that reported success does not prove that the repair runs."""
    deadline = time.monotonic() + kill.MANAGER_CAP_S
    while time.monotonic() < deadline:
        if damage_note.repair_mark(persona_dir) != before:
            return True
        time.sleep(shutdown.POLL_S)
    logger.error("the repair process of %s did not start", persona_dir.name)
    return False


def end_for_repair(persona_dir: Path, told: set[object]) -> bool:
    """One look of the repair's wait (spec 8.7 (a), S180): ask the bridge for its hard exit when there is one, end every other
    command with a run record, and return True while any run record is left.

    The bridge is the one ``bridge.json`` names, else the holder of the start lock when its command line proves it is this
    persona's bridge: a command or another repair that holds the lock is not taken for it. The bridge is asked before any
    command is ended, and again when the request is no longer on the disk. A bridge or a command that this process runs under
    is left alone: ending it would end the repair. ``told`` is the caller's memory of what it has already logged."""
    if _stop_is_off(persona_dir):
        return _records(persona_dir, told) != []
    chain = _own_chain()
    bridge = _bridge(persona_dir)
    if bridge is None or state_file.bridge_liveness(bridge, persona_dir) == state_file.GONE:
        holder = daemon.lock_holder(persona_dir)
        bridge = _process(holder) if state_file.prove_bridge_cmdline(holder, persona_dir, persona_dir.name) else None
    if bridge is not None and bridge.pid in chain:
        _log_once(told, ("parent", bridge.pid), "repair: the bridge (pid %s) runs this repair; waiting for it", bridge.pid)
    elif bridge is not None:
        key = ("bridge", bridge.pid, bridge.pid_token)
        request = shutdown_progress.read_record(persona_dir, shutdown_progress.REQUEST_FILENAME)
        lost = bridge.pid_token and not process_identity.names_this_bridge(request, bridge.pid, bridge.pid_token)
        if key not in told or lost:
            _log_once(told, key, "repair: asking the bridge (pid %s) to exit, and waiting for it", bridge.pid)
            _end_bridge(persona_dir, bridge, under_bridge=False, told=told)
    left, ancestors = _end_commands(persona_dir, bridge_pid=None if bridge is None else bridge.pid, chain=chain, told=told)
    for record in ancestors:
        pid = record.get("pid")
        _log_once(told, ("parent", pid), "repair: command %s runs this repair and cannot be ended by it; waiting", pid)
    return left


def spawn_repair(persona_dir: Path) -> bool:
    """Start ``nell supervisor repair`` for ``persona_dir`` as a process that is not a descendant of this one and survives it.

    Under a systemd service on Linux the unit's ``KillMode=mixed`` ends every process of the unit when the bridge exits, so the
    repair gets a unit of its own (``systemd-run``), with ``KillMode=process`` so that the bridge the repair starts is not ended
    with that unit, and with this process's environment, which that bridge inherits (only the names are on the command line:
    ``systemd-run`` takes each value from its own environment). A failed spawn is logged and False; the next start or open that
    finds the note spawns again.
    The repair names the persona, so a folder that is not that persona's (a migration's work folder) spawns nothing.

    Accepted edge (P4): on Windows, inside a job object that allows no breakaway the repair ends with the job; the next start or
    open that finds the note spawns again.
    """
    from brain.paths import get_persona_dir

    if _stop_is_off(persona_dir):
        return False
    try:
        is_persona = get_persona_dir(persona_dir.name).resolve() == persona_dir.resolve()
    except (ValueError, OSError):
        is_persona = False
    if not is_persona:
        logger.warning("%s is not a persona folder: no repair process is started for it", persona_dir)
        return False
    python, env = daemon.bridge_python()
    env = dict(os.environ if env is None else env)
    argv = [python, "-P", "-m", "brain.cli", "supervisor", "repair", "--persona", persona_dir.name]
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    quiet = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "env": env}
    try:
        tool = shutil.which("systemd-run") if sys.platform == "linux" and "INVOCATION_ID" in os.environ else None
        if tool is not None:
            names = [f"--setenv={name}" for name, value in env.items() if _unit_takes(name, value)]
            # systemd before 250 takes no name without a value: then only what finds the same home and code, with values
            valued = [f"--setenv={name}={env[name]}" for name in _UNIT_ENV if name in env]
            for settings in (names, valued):
                unit = [tool, "--user", "--collect", "--quiet", "--property=KillMode=process", *settings, "--", *argv]
                if subprocess.run(unit, check=False, timeout=kill.MANAGER_CAP_S, **quiet).returncode == 0:
                    return True
            logger.warning("systemd-run could not start the repair process; starting it directly")
        launcher = [python, "-P", "-c", _LAUNCHER, str(flags), env.get("__PYVENV_LAUNCHER__", ""), *argv]
        subprocess.run(launcher, check=True, timeout=kill.MANAGER_CAP_S, **quiet)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.error("could not start the repair process for %s (%s)", persona_dir.name, exc)
        return False
    return True


def _unit_takes(name: str, value: str) -> bool:
    """True for a variable systemd accepts: one it does not (an exported shell function, a control character) would fail the
    whole launch."""
    return bool(_ENV_NAME.fullmatch(name)) and all(char.isprintable() or char in "\t\n" for char in value)


def _spawn_once(persona_dir: Path) -> bool:
    if str(persona_dir) in _spawned:
        return False
    _spawned.add(str(persona_dir))
    return spawn_repair(persona_dir)


def _bridge(persona_dir: Path) -> state_file.BridgeState | None:
    try:
        return state_file.read(persona_dir)
    except (OSError, ValueError) as exc:
        logger.warning("could not read the bridge state in %s (%s)", persona_dir, exc)
        return None


def _bridge_to_end(persona_dir: Path) -> state_file.BridgeState | SimpleNamespace | None:
    """The bridge to end: the one ``bridge.json`` names, else (the file damaged or gone) whoever holds the start lock, which the
    bridge holds all its life."""
    bridge = _bridge(persona_dir)
    if bridge is not None and bridge.pid is not None:
        return bridge
    holder = daemon.lock_holder(persona_dir)
    return None if holder is None else _process(holder)


def _process(pid: int) -> SimpleNamespace:
    """A bridge known by its process alone."""
    token = process_identity.token_of(pid)
    return SimpleNamespace(pid=pid, pid_token=token if process_identity.is_token(token) else None)


def _own_chain() -> set[int]:
    """This process's pid and its ancestors'."""
    import psutil

    try:
        return {os.getpid(), *(parent.pid for parent in psutil.Process().parents())}
    except psutil.Error:
        return {os.getpid(), os.getppid()}


def _repair_running(persona_dir: Path) -> bool:
    """True when the start lock is held by something that can be a repair: not this process and not the bridge, which holds that
    lock all its life."""
    holder = daemon.lock_holder(persona_dir)
    if holder is None or holder == os.getpid():
        return False
    bridge = _bridge(persona_dir)
    return bridge is None or holder != bridge.pid


def _end_bridge(
    persona_dir: Path,
    bridge: state_file.BridgeState | SimpleNamespace,
    *,
    under_bridge: bool,
    told: set[object] | None = None,
) -> None:
    """Ask the bridge for its hard exit. When the request cannot be written (a full or read-only disk), end it by its process:
    its whole tree from outside, only itself from inside its tree (ending the tree would freeze this process in it)."""
    try:
        shutdown_progress.write_record(
            persona_dir,
            shutdown_progress.REQUEST_FILENAME,
            shutdown_progress.hard_exit_request(
                pid=bridge.pid, pid_token=bridge.pid_token, requested_at=datetime.now(UTC).isoformat()
            ),
        )
    except OSError as exc:
        _log_once(told, ("ask", bridge.pid), "could not ask the bridge (pid %s) to exit (%s); ending its process", bridge.pid, exc)
        if under_bridge:
            _kill_process(bridge.pid, bridge.pid_token)
        else:
            _end_command({"pid": bridge.pid, "pid_token": bridge.pid_token}, told)


def _kill_process(pid: int, token: str | None) -> None:
    """Kill the one process ``pid`` if it still carries ``token``."""
    import psutil

    if token is None or process_identity.matches(pid, token) != "alive":
        logger.error("the identity of process %s could not be confirmed; it is not killed", pid)
        return
    try:
        psutil.Process(pid).kill()
    except psutil.Error as exc:
        logger.error("could not kill process %s (%s)", pid, exc)


def _log_once(told: set[object] | None, key: object, message: str, *args: object) -> None:
    """Log ``message`` at error level, once per ``key`` for a caller that keeps ``told`` (a wait that looks again and again)."""
    if told is not None:
        if key in told:
            return
        told.add(key)
    logger.error(message, *args)


def _records(persona_dir: Path, told: set[object] | None = None) -> list[dict] | None:
    """The live run records; None when they cannot be listed."""
    from brain.emotion import engine_files

    try:
        return engine_files.live_command_runs(persona_dir)
    except OSError as exc:
        _log_once(told, "list", "could not list the running commands of %s (%s); none is ended", persona_dir, exc)
        return None


def _end_commands(
    persona_dir: Path, *, bridge_pid: int | None, chain: set[int], told: set[object] | None = None
) -> tuple[bool, list[dict]]:
    """End every live run record but the bridge's and this process's chain. Returns whether any record was there (True also
    when they cannot be listed) and the chain's records (its parents')."""
    records = _records(persona_dir, told)
    ancestors = []
    for record in records or []:
        pid = record.get("pid")
        if pid == bridge_pid:
            continue
        if pid in chain:
            if pid != os.getpid():
                ancestors.append(record)
            continue
        _end_command(record, told)
    return records != [], ancestors


def _end_command(record: dict, told: set[object] | None = None) -> None:
    pid, token = record.get("pid"), record.get("pid_token")
    try:
        result = _kill_command(pid, token if isinstance(token, str) else None)
    except Exception as exc:  # noqa: BLE001 - one command that cannot be ended must not keep the others running
        failure = f"{type(exc).__name__}: {exc}"
    else:
        if result.succeeded:
            return
        failure = result.message
    _log_once(told, (pid, token), "could not end the running command %s (record command_runs/%s.json): %s", pid, pid, failure)


def _kill_command(pid: int, token: str | None) -> kill.KillResult:
    return kill.kill_command(pid, token)


def _hard_exit(persona_dir: Path) -> None:
    shutdown.hard_exit(persona_dir)
