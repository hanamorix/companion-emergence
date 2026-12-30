"""#838 (spec 8.5, 8.7; A-50): the repair process outlives the process that found the damage, and the bridge it starts outlives it.

Real processes on a made-up persona in a temporary home, on every CI system. A finder opens a damaged ``memories.db``: the open's
own stop and spawn run. The finder then ends, is killed, or loses its process group (POSIX, a session of its own), its job object
or its console (Windows). The repair must restore from the verified copy and start the bridge, which must answer once the repair
is gone. Another process of the test holds the start lock meanwhile, so the repair is certainly still running when the finder goes.
On Windows a finder in a job that allows no breakaway still starts its repair, which then lives as long as the job.

Every Python process of the tree records its pid, start-time token and command line through a ``sitecustomize.py`` that only this
test puts on their path; by those records they are all ended. In the bridge it installs the hooks of ``_hooked_bridge`` (the real
bridge, no background threads, no model). No service is installed, started or asked: the home is temporary and ``INVOCATION_ID``
is removed, so the repair is never given a systemd unit.
"""

from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import psutil
import pytest

from brain import dev_constants, process_identity
from brain.bridge import daemon, state_file, stop_everything
from brain.emotion import engine_files
from brain.paths import get_persona_dir

REPO_ROOT = Path(__file__).resolve().parents[2]
NAME = "bobrepair839"  # no persona of anyone's, so that no installed service has this name
LIMIT_S = 60.0
CASES = ["ends", "killed", "group"] + (["console", "sealed job"] if sys.platform == "win32" else [])
_LAUNCHER_MARK = stop_everything._LAUNCHER  # noqa: SLF001 - the launcher of the repair, which carries the repair's own command line

# In every Python process of the tree. Anything that goes wrong here ends the process: a bridge without the hooks would run the
# supervisor and its models. The timer ends what a killed test run would otherwise leave behind.
SHIM = """
import os, sys
_work = os.environ.get("REPAIR839_PROCS")
if _work:
    try:
        import json, logging, threading
        _timer = threading.Timer(150, os._exit, (71,))
        _timer.daemon = True
        _timer.start()
        from brain import process_identity
        _pid = os.getpid()
        _log = logging.FileHandler(os.path.join(_work, f"{_pid}.log"), encoding="utf-8")
        logging.getLogger().addHandler(_log)
        logging.getLogger().setLevel(logging.INFO)
        _part = os.path.join(_work, f"{_pid}.part")
        with open(_part, "w", encoding="utf-8") as _fh:
            json.dump({"pid": _pid, "token": process_identity.own_token(), "argv": list(sys.orig_argv)}, _fh)
        os.replace(_part, os.path.join(_work, f"{_pid}.json"))
        if "brain.bridge.runner" in sys.orig_argv:
            from tests.bridge import _hooked_bridge
            _hooked_bridge.install()
            open(os.path.join(_work, f"{_pid}.hooked"), "w").close()
    except BaseException:
        import traceback
        with open(os.path.join(_work, f"{os.getpid()}.shim-error"), "w", encoding="utf-8") as _fh:
            traceback.print_exc(file=_fh)
        os._exit(70)
"""

SETUP = """
import sys
from contextlib import closing
from pathlib import Path
from brain.health import db_copy
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import Memory, MemoryStore

persona = Path(sys.argv[1])
(persona / "active_conversations").mkdir(parents=True)
(persona / "persona_config.json").write_text('{"provider": "fake", "searcher": "fake"}', encoding="utf-8")
with closing(MemoryStore(persona / "memories.db")) as store:
    store.create(Memory.create_new(content="old", memory_type="event", domain="d"))
with closing(HebbianMatrix(persona / "hebbian.db")) as links:
    links.strengthen("old", "other", delta=0.2)
assert db_copy.copy_databases(persona)
for suffix in ("-wal", "-shm"):
    (persona / f"memories.db{suffix}").unlink(missing_ok=True)
(persona / "memories.db").write_bytes(b"not a database " * 400)
"""

HOLDER = """
import sys, time
from pathlib import Path
from brain.bridge import daemon

persona, work = Path(sys.argv[1]), Path(sys.argv[2])
fd = daemon.acquire_lock(persona)
assert fd is not None
(work / "held").touch()
while not (work / "release").exists():
    time.sleep(0.02)
daemon.release_lock(persona, fd)
"""

# The sentinel is started through a process that ends at once: it shares the finder's group, job and console and is nobody's
# descendant, so only what takes those away ends it.
SENTINEL = """
import os, subprocess, sys
quiet = subprocess.DEVNULL
env = dict(os.environ)
if sys.argv[2]:
    env["__PYVENV_LAUNCHER__"] = sys.argv[2]  # CPython drops it at its own start
argv = [sys.argv[1], "-c", "import time; time.sleep(120)  # sentinel839"]
subprocess.Popen(argv, env=env, stdin=quiet, stdout=quiet, stderr=quiet)
"""

FINDER = """
import os, subprocess, sys, time
from pathlib import Path
from brain.bridge import daemon
from brain.emotion import engine_files
from brain.health.anomaly import BrainIntegrityError
from brain.memory.store import MemoryStore

persona, work, mode, sentinel = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
assert persona.resolve().is_relative_to(Path(os.environ["KINDLED_HOME"]).resolve())
while not (work / "go").exists():
    time.sleep(0.02)
python, env = daemon.bridge_python()  # on Windows the interpreter itself: no venv redirector stays behind
launcher = "" if env is None else env["__PYVENV_LAUNCHER__"]
subprocess.run([python, "-c", sentinel, python, launcher], env=env, check=True)
try:
    MemoryStore(persona / "memories.db")  # the finding: the open itself stops the app and starts the repair
except BrainIntegrityError:
    pass
else:
    sys.exit(3)
if mode != "ends":
    # Without its run record the repair leaves this process alone, so that the test alone decides how it ends.
    engine_files.command_run_path(persona, os.getpid()).unlink(missing_ok=True)
(work / "stopped").touch()
while mode != "ends":
    time.sleep(0.02)
"""

CLOSE_CONSOLE = """
import ctypes, json, sys
from ctypes import wintypes
from pathlib import Path

kernel32, user32 = ctypes.WinDLL("kernel32"), ctypes.WinDLL("user32")
kernel32.GetConsoleWindow.restype = wintypes.HWND
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
kernel32.FreeConsole()
if not kernel32.AttachConsole(int(sys.argv[1])):
    sys.exit(3)
ids = (wintypes.DWORD * 64)()
count = kernel32.GetConsoleProcessList(ids, 64)
mine = {json.loads(p.read_text(encoding="utf-8"))["pid"] for p in Path(sys.argv[2]).glob("*.json")}
print("on the console:", list(ids[:count]), flush=True)
if not 0 < count <= 64 or set(ids[:count]) - mine:
    sys.exit(4)  # a process the test did not start is on this console: it is not closed
window = kernel32.GetConsoleWindow()
if not window or not user32.PostMessageW(window, 0x0010, 0, 0):  # WM_CLOSE
    sys.exit(5)
kernel32.FreeConsole()
"""


def _kill_on_close_job(handle: int, *, breakaway: bool) -> tuple[Callable[[], None], Callable[[int], bool]]:
    """Put the process of ``handle`` in a new job that dies with its handle, which lets a child leave it only with
    ``breakaway``; returns the job's end and the test whether a process is in it."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [
            ("per_process_time", ctypes.c_int64),
            ("per_job_time", ctypes.c_int64),
            ("flags", wintypes.DWORD),
            ("min_working_set", ctypes.c_size_t),
            ("max_working_set", ctypes.c_size_t),
            ("active_processes", wintypes.DWORD),
            ("affinity", ctypes.c_size_t),
            ("priority", wintypes.DWORD),
            ("scheduling", wintypes.DWORD),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    job = kernel32.CreateJobObjectW(None, None)
    assert job, ctypes.get_last_error()  # type: ignore[attr-defined]
    limits = Extended()
    limits.basic.flags = 0x2000 | (0x0800 if breakaway else 0)  # KILL_ON_JOB_CLOSE, BREAKAWAY_OK
    assert kernel32.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)), ctypes.get_last_error()  # type: ignore[attr-defined]
    assert kernel32.AssignProcessToJobObject(job, handle), ctypes.get_last_error()  # type: ignore[attr-defined]
    open_job = [job]

    def end() -> None:
        if open_job:
            kernel32.TerminateJobObject(job, 1)
            kernel32.CloseHandle(open_job.pop())

    def holds(pid: int) -> bool:
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
        process = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        assert process, ctypes.get_last_error()  # type: ignore[attr-defined]
        inside = wintypes.BOOL()
        try:
            assert kernel32.IsProcessInJob(process, job, ctypes.byref(inside)), ctypes.get_last_error()  # type: ignore[attr-defined]
        finally:
            kernel32.CloseHandle(process)
        return bool(inside.value)

    return end, holds


class Tree:
    """The processes of one case and what they leave on the disk; every wait shares one limit."""

    def __init__(self, root: Path) -> None:
        self.work = root / "work"
        self.work.mkdir()
        shim = root / "shim"
        shim.mkdir()
        (shim / "sitecustomize.py").write_text(SHIM, encoding="utf-8")
        self.home = root / "home"
        self.persona = self.home / "personas" / NAME
        self.persona.mkdir(parents=True)
        self.persona.rmdir()  # the setup makes it
        self.python, extra = daemon.bridge_python()  # on Windows the interpreter itself, so that a pid is the process's own
        env = dict(os.environ)
        for name in (stop_everything.STOP_OFF_ENV, "INVOCATION_ID", "NELLBRAIN_HOME"):
            env.pop(name, None)
        if extra is not None:
            env["__PYVENV_LAUNCHER__"] = extra["__PYVENV_LAUNCHER__"]
        if sys.platform != "win32":
            env["HOME"] = str(root / "user")  # where an installed service would be looked for
        env["KINDLED_HOME"] = str(self.home)
        env["REPAIR839_PROCS"] = str(self.work)
        env["HF_HUB_OFFLINE"] = "1"
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(shim), str(REPO_ROOT), env.get("PYTHONPATH", "")]))
        self.env = env
        self.started: list[subprocess.Popen] = []
        self.jobs: list[tuple[Callable[[], None], Callable[[int], bool]]] = []  # the Windows job: its end (once), membership
        self.deadline = time.monotonic() + LIMIT_S

    def start(self, label: str, code: str, *args: object, **kwargs: Any) -> subprocess.Popen:
        with open(self.work / f"{label}.out", "wb") as out:
            child = subprocess.Popen(
                [self.python, "-P", "-c", code, *map(str, args)],
                env=self.env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                **kwargs,
            )
        self.started.append(child)
        return child

    def wait_for(self, what: str, found: Callable[[], Any]) -> Any:
        while True:
            value = found()
            if value:
                return value
            if time.monotonic() > self.deadline or list(self.work.glob("*.shim-error")):
                pytest.fail(f"waited in vain for: {what}\n{self.report()}")
            time.sleep(0.02)

    def records(self) -> list[dict]:
        return [json.loads(path.read_text(encoding="utf-8")) for path in self.work.glob("*.json")]

    def role(self, word: str) -> dict | None:
        """The process run with ``word`` as a whole argument of its own, not the launcher that only passes it on."""
        return next((one for one in self.records() if word in one["argv"] and _LAUNCHER_MARK not in one["argv"]), None)

    def report(self) -> str:
        parts = [f"{one['pid']} alive={alive(one)} {[arg[:60] for arg in one['argv']]}" for one in self.records()]
        logs = [*self.work.glob("*.out"), *self.work.glob("*.log"), *self.work.glob("*.shim-error")]
        for path in logs + list((self.home / "logs").glob("*.log")):
            parts.append(f"--- {path.name}\n{path.read_text(encoding='utf-8', errors='replace')[-3000:]}")
        return "\n".join(parts)

    def end_all(self) -> None:
        """Kill every recorded process that is still itself, the repair before what it could start, until none is left."""
        for end_job, _holds in self.jobs:
            end_job()
        quiet, deadline = 0, time.monotonic() + 30
        while quiet < 3 and time.monotonic() < deadline:
            live = sorted((one for one in self.records() if alive(one)), key=lambda one: "repair" not in one["argv"])
            for one in live:
                if alive(one):
                    try:
                        psutil.Process(one["pid"]).kill()
                    except psutil.NoSuchProcess:
                        pass
            quiet = 0 if live else quiet + 1
            time.sleep(0.3)
        for child in self.started:
            if child.poll() is None:  # not reaped, so the pid is still this child's
                child.kill()
            child.wait(timeout=10)
        left = [one for one in self.records() if alive(one)]
        assert not left, f"processes left running: {left}"


def alive(record: dict) -> bool:
    return process_identity.matches(record["pid"], record["token"]) == "alive"


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    one = Tree(tmp_path)
    monkeypatch.setenv("KINDLED_HOME", str(one.home))
    try:
        yield one
    finally:
        one.end_all()


@pytest.mark.parametrize("case", CASES)
def test_the_repair_and_its_bridge_outlive_the_process_that_found_the_damage(tree: Tree, tmp_path: Path, case: str) -> None:
    persona, work = tree.persona, tree.work
    setup = tree.start("setup", SETUP, persona)
    assert setup.wait(timeout=LIMIT_S) == 0, tree.report()
    assert tree.records(), "the sitecustomize did not load: nothing more is started, it could not be hooked or ended"
    holder = tree.start("holder", HOLDER, persona, work)
    tree.wait_for("the start lock to be held", (work / "held").exists)

    # What the stop may reach is the test's own, and only that.
    assert persona.resolve().is_relative_to(tmp_path.resolve())
    assert get_persona_dir(NAME).resolve() == persona.resolve()
    assert engine_files.live_command_runs(persona) == []
    assert not engine_files.command_run_path(persona, os.getpid()).exists()
    assert state_file.read(persona) is None
    assert daemon.lock_holder(persona) == holder.pid

    options: dict[str, Any] = {}
    if sys.platform != "win32":
        options["start_new_session"] = True
    elif case == "console":
        hidden = subprocess.STARTUPINFO()
        hidden.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        hidden.wShowWindow = 0
        options.update(creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=hidden)
    ends_by_itself = case in ("ends", "sealed job")
    finder = tree.start("finder", FINDER, persona, work, "ends" if ends_by_itself else "waits", SENTINEL, **options)
    if sys.platform == "win32" and case in ("group", "sealed job"):
        tree.jobs.append(_kill_on_close_job(int(finder._handle), breakaway=case == "group"))  # noqa: SLF001
    (work / "go").touch()
    tree.wait_for("the finder's stop to return", (work / "stopped").exists)
    sentinel = tree.wait_for("the sentinel", lambda: tree.role("import time; time.sleep(120)  # sentinel839"))
    repair = tree.wait_for("the repair process", lambda: tree.role("repair"))
    for _end, holds in tree.jobs:  # it left the job that lets it, and stayed in the one that does not
        assert holds(repair["pid"]) == (case == "sealed job"), tree.report()

    if ends_by_itself:
        assert finder.wait(timeout=LIMIT_S) == 0, tree.report()
    else:
        assert finder.poll() is None and alive(sentinel) and alive(repair), tree.report()
        if case == "killed":
            finder.kill()
        elif case == "console":
            closer = tree.start("closer", CLOSE_CONSOLE, finder.pid, work)
            assert closer.wait(timeout=LIMIT_S) not in (1, 3, 4, 5), tree.report()
        elif tree.jobs:
            tree.jobs[0][0]()
        else:
            assert os.getpgid(finder.pid) == finder.pid != os.getpgrp()
            os.killpg(finder.pid, signal.SIGKILL)
        finder.wait(timeout=LIMIT_S)
        if case != "killed":
            tree.wait_for("the sentinel to die with the finder's group, job or console", lambda: not alive(sentinel))

    time.sleep(1.0)  # time for what took the finder to take the repair too
    assert alive(repair), f"the repair went with the finder\n{tree.report()}"
    assert (persona / dev_constants.DAMAGE_NOTE_FILENAME).exists()
    (work / "release").touch()
    tree.wait_for("the repair to end", lambda: not alive(repair))

    assert not (persona / dev_constants.DAMAGE_NOTE_FILENAME).exists(), tree.report()
    with closing(sqlite3.connect(persona / "memories.db")) as conn:
        assert ("old",) in conn.execute("SELECT content FROM memories").fetchall()
    bridge = state_file.read(persona)
    assert bridge is not None and bridge.pid is not None and bridge.port, tree.report()
    runner = next((one for one in tree.records() if one["pid"] == bridge.pid), None)
    assert runner is not None and "brain.bridge.runner" in runner["argv"], tree.report()
    assert (work / f"{bridge.pid}.hooked").exists()
    time.sleep(1.0)  # time for what ended the repair to take the bridge too
    assert alive(runner), f"the bridge went with the repair\n{tree.report()}"
    headers = {"Authorization": f"Bearer {bridge.auth_token}"}
    response = httpx.get(f"http://127.0.0.1:{bridge.port}/health", headers=headers, timeout=10.0, trust_env=False)
    assert response.status_code == 200, tree.report()
