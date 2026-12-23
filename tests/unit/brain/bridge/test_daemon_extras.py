"""Unit tests for cmd_restart and cmd_tail_log — the two new daemon handlers
added with the `nell supervisor` rename. The four existing handlers
(cmd_start/stop/status/tail) are covered by tests/bridge/test_lifecycle.py
at the integration layer; we don't duplicate that here."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from brain.bridge import daemon
from tests.thread_support import finish_threads


@pytest.fixture(autouse=True)
def _isolated_spawned_children(monkeypatch: pytest.MonkeyPatch) -> None:
    """spawn_detached records each Popen in a module dict; keep fakes from
    leaking across tests."""
    monkeypatch.setattr(daemon, "_spawned_children", {})


@pytest.fixture(autouse=True)
def _records_here_prove_they_are_bridges(monkeypatch):
    """#456 (D22): a token-less bridge.json counts as a live bridge only when the pid's command line proves it is a
    bridge for the persona. The records in this file stand for live bridges through a patched pid_is_alive, so the
    command-line proof is patched to match; the identity rules themselves are tested in test_identity_readers.py."""
    from brain.bridge import state_file

    monkeypatch.setattr(state_file, "prove_bridge_cmdline", lambda *a, **k: True)
    # #456: a record with an identity token stands for a NEW bridge; its liveness follows the patched pid_is_alive.
    from brain import process_identity as _pi

    monkeypatch.setattr(_pi, "matches", lambda pid, tok: "alive" if state_file.pid_is_alive(pid) else "gone")


def _new(pid: int) -> dict:
    """The identity fields of a NEW bridge's record (#456: the stop paths below are the new bridge's)."""
    return {"pid_token": f"linux:test:{pid}:1", "identity": "token"}

def _args(persona: str, **kw) -> argparse.Namespace:
    ns = argparse.Namespace(persona=persona, idle_shutdown=30, client_origin="cli", timeout=180.0)
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


# ---------- cmd_restart ----------


def test_cmd_restart_calls_stop_then_start_when_running(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Happy path: stop returns 0, start returns 0, restart returns 0 with two-phase output."""
    calls: list[str] = []

    def fake_stop(args, **_kw):
        calls.append("stop")
        return 0

    def fake_start(args):
        calls.append("start")
        return 0

    monkeypatch.setattr(daemon, "cmd_stop", fake_stop)
    monkeypatch.setattr(daemon, "cmd_start", fake_start)

    rc = daemon.cmd_restart(_args("nell"))
    assert rc == 0
    assert calls == ["stop", "start"]
    out = capsys.readouterr().out
    assert "stopping bridge" in out
    assert "starting bridge" in out


def test_cmd_restart_bails_when_stop_timed_out_on_wedged_bridge(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Stop returns 1 (SIGTERM timeout / wedged bridge) — restart must NOT call start.

    cmd_stop returns 0 for clean-stop AND no-bridge-running, so the only way
    to see stop=1 is a wedge. Spawning a second bridge over a wedged first
    one is the exact footgun the supervisor exists to prevent.
    """
    calls: list[str] = []

    def fake_stop(args, **_kw):
        calls.append("stop")
        return 1

    def fake_start(args):
        calls.append("start")
        return 0

    monkeypatch.setattr(daemon, "cmd_stop", fake_stop)
    monkeypatch.setattr(daemon, "cmd_start", fake_start)

    rc = daemon.cmd_restart(_args("nell"))
    assert rc == 1
    assert calls == ["stop"]
    err = capsys.readouterr().err
    assert "restart aborted" in err
    assert "stop failed" in err


def test_cmd_restart_bails_when_stop_returns_unexpected_high_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Stop returns 2 (lock held) — restart must NOT call start; returns stop's code."""
    calls: list[str] = []

    def fake_stop(args, **_kw):
        calls.append("stop")
        return 2

    def fake_start(args):
        calls.append("start")
        return 0

    monkeypatch.setattr(daemon, "cmd_stop", fake_stop)
    monkeypatch.setattr(daemon, "cmd_start", fake_start)

    rc = daemon.cmd_restart(_args("nell"))
    assert rc == 2
    assert calls == ["stop"]
    err = capsys.readouterr().err
    assert "restart aborted" in err
    assert "stop failed" in err


def test_cmd_restart_propagates_start_failure_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop succeeds but start returns 1 — restart returns 1, not coerced."""
    monkeypatch.setattr(daemon, "cmd_stop", lambda a, **_kw: 0)
    monkeypatch.setattr(daemon, "cmd_start", lambda a: 1)
    assert daemon.cmd_restart(_args("nell")) == 1


@pytest.mark.parametrize(("ready_rc", "expected"), [(0, 0), (1, 1)])
def test_cmd_restart_waits_for_a_start_already_under_way(
    monkeypatch: pytest.MonkeyPatch, tmp_path, ready_rc: int, expected: int
) -> None:
    """Review of #458 (S3): start returns 2 (a queued service run woke at the old bridge's death and holds the lock,
    so its bridge is coming up). Restart waits for that bridge, as the app does, and returns the wait's result."""
    persona_dir = tmp_path / "personas" / "nell"
    persona_dir.mkdir(parents=True)
    monkeypatch.setattr("brain.paths.get_persona_dir", lambda name: persona_dir)
    waited: list = []
    monkeypatch.setattr(daemon, "cmd_stop", lambda a, **_kw: 0)
    monkeypatch.setattr(daemon, "cmd_start", lambda a: 2)
    monkeypatch.setattr(
        daemon, "_await_service_readiness", lambda pd, budget, out: waited.append((pd, budget)) or ready_rc
    )
    assert daemon.cmd_restart(_args("nell")) == expected
    assert waited == [(persona_dir, daemon._READINESS_BUDGET_S)]


# ---------- cmd_tail_log ----------


def _make_persona(tmp_path: Path, name: str = "nell") -> Path:
    home = tmp_path / "home"
    persona_dir = home / "personas" / name
    persona_dir.mkdir(parents=True)
    return persona_dir


def _patch_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, persona: str = "nell") -> Path:
    """Wire NELLBRAIN_HOME so get_persona_dir AND get_log_dir resolve under tmp_path/home.

    get_log_dir() honors NELLBRAIN_HOME (returning <HOME>/logs) since the
    paths.py override fix; setting the env var is sufficient.
    """
    home = tmp_path / "home"
    log_dir = home / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    _make_persona(tmp_path, persona)
    monkeypatch.setenv("NELLBRAIN_HOME", str(home))
    return log_dir


# ---------- cmd_run ----------


def test_cmd_run_calls_foreground_runner_without_detaching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Foreground service mode runs in-process; launchd must own this process."""
    _patch_paths(monkeypatch, tmp_path)
    persona_dir = tmp_path / "home" / "personas" / "nell"
    calls: dict[str, object] = {}

    def fail_detach(*args, **kwargs):
        pytest.fail("cmd_run must not call spawn_detached")

    def fake_foreground(persona_dir_arg, *, client_origin, idle_shutdown_seconds):
        calls["persona_dir"] = persona_dir_arg
        calls["client_origin"] = client_origin
        calls["idle_shutdown_seconds"] = idle_shutdown_seconds
        return 0

    monkeypatch.setattr(daemon, "spawn_detached", fail_detach)
    monkeypatch.setattr("brain.bridge.runner.run_bridge_foreground", fake_foreground)

    rc = daemon.cmd_run(_args("nell", idle_shutdown=0, client_origin="launchd"))

    assert rc == 0
    assert calls == {
        "persona_dir": persona_dir,
        "client_origin": "launchd",
        "idle_shutdown_seconds": None,
    }
    # S56: release_lock never unlinks — the lock file persists after release,
    # only the OS-level lock on it is dropped (a fresh acquire must succeed).
    assert (persona_dir / daemon.LOCKFILE).exists()
    fd = daemon.acquire_lock(persona_dir)
    assert fd is not None
    daemon.release_lock(persona_dir, fd)


def test_cmd_run_converts_idle_shutdown_minutes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_paths(monkeypatch, tmp_path)
    calls: dict[str, object] = {}

    def fake_foreground(persona_dir_arg, *, client_origin, idle_shutdown_seconds):
        calls["idle_shutdown_seconds"] = idle_shutdown_seconds
        return 0

    monkeypatch.setattr("brain.bridge.runner.run_bridge_foreground", fake_foreground)

    rc = daemon.cmd_run(_args("nell", idle_shutdown=2.5, client_origin="cli"))

    assert rc == 0
    assert calls["idle_shutdown_seconds"] == 150.0


def test_cmd_run_lets_the_os_lock_decide_over_a_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """#177 S3 / D4 (C27): cmd_run no longer exits 2 on a record. A live bridge holds the lock (that case waits, see
    tests/bridge/test_cmd_run_lock_wait.py); a record whose process does not hold the lock is not a running bridge."""
    from brain.bridge import state_file

    _patch_paths(monkeypatch, tmp_path)
    persona_dir = tmp_path / "home" / "personas" / "nell"
    state_file.write(
        persona_dir,
        state_file.BridgeState(
            persona="nell",
            pid=os.getpid(),
            port=51234,
            started_at="2026-05-08T00:00:00+00:00",
            stopped_at=None,
            shutdown_clean=False,
            client_origin="launchd",
        ),
    )
    ran: list[bool] = []
    monkeypatch.setattr("brain.bridge.runner.run_bridge_foreground", lambda *a, **k: ran.append(True) or 0)

    rc = daemon.cmd_run(_args("nell", idle_shutdown=0, client_origin="launchd"))

    assert rc == 0 and ran == [True]


def _tail_args(persona: str, **kw) -> argparse.Namespace:
    ns = argparse.Namespace(persona=persona, lines=50, follow=False)
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def test_cmd_tail_log_reads_the_runtime_log_where_warnings_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """#558: logging goes to runtime-<persona>.log; bridge-<persona>.log only holds the child's raw stdout/stderr,
    which is empty on a healthy install, so tailing it showed nothing."""
    log_dir = _patch_paths(monkeypatch, tmp_path)
    (log_dir / "bridge-nell.log").write_text("", encoding="utf-8")
    (log_dir / "runtime-nell.log").write_text("2026-10-29 21:44:00 WARNING brain.x: something wedged\n", encoding="utf-8")

    rc = daemon.cmd_tail_log(_tail_args("nell", lines=5))
    assert rc == 0
    assert "WARNING brain.x: something wedged" in capsys.readouterr().out


def test_cmd_tail_log_prints_last_n_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    log_dir = _patch_paths(monkeypatch, tmp_path)
    log_path = log_dir / "runtime-nell.log"
    log_path.write_text("\n".join(f"line {i}" for i in range(1, 101)) + "\n")

    rc = daemon.cmd_tail_log(_tail_args("nell", lines=3))
    assert rc == 0
    out = capsys.readouterr().out
    assert "line 98" in out
    assert "line 99" in out
    assert "line 100" in out
    assert "line 97" not in out


def test_cmd_tail_log_default_50_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    log_dir = _patch_paths(monkeypatch, tmp_path)
    log_path = log_dir / "runtime-nell.log"
    log_path.write_text("\n".join(f"line {i}" for i in range(1, 101)) + "\n")

    rc = daemon.cmd_tail_log(_tail_args("nell"))  # lines=50 default
    assert rc == 0
    out = capsys.readouterr().out
    assert "line 51" in out
    assert "line 50" not in out


def test_cmd_tail_log_n_zero_prints_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    log_dir = _patch_paths(monkeypatch, tmp_path)
    log_path = log_dir / "runtime-nell.log"
    log_path.write_text("alpha\nbeta\n")

    rc = daemon.cmd_tail_log(_tail_args("nell", lines=0))
    assert rc == 0
    out = capsys.readouterr().out
    assert out == ""


def test_cmd_tail_log_missing_file_returns_1_with_helpful_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _patch_paths(monkeypatch, tmp_path)  # log dir exists; log file does not

    rc = daemon.cmd_tail_log(_tail_args("nell"))
    assert rc == 1
    err = capsys.readouterr().err
    assert "bridge log not found" in err
    assert "supervisor ever started" in err


def test_cmd_tail_log_persona_not_found_returns_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("NELLBRAIN_HOME", str(home))

    rc = daemon.cmd_tail_log(_tail_args("ghost"))
    assert rc == 1
    err = capsys.readouterr().err
    assert "persona directory not found" in err


def test_cmd_tail_log_follow_mode_emits_new_lines_then_exits_on_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Follow mode polls the log; KeyboardInterrupt exits cleanly with code 0.

    Timing: the writer thread sleeps 350ms, appends two lines, sleeps
    another 350ms, then sets the stop_event. The daemon polls every
    200ms. Widened from 150ms on 2026-05-08 — the macOS CI runner
    started flaking under the bigger workspace, the writer's first
    sleep needs to be greater than the daemon's poll interval to avoid
    the daemon checking stop_event before the writer has flushed.
    """
    import threading

    log_dir = _patch_paths(monkeypatch, tmp_path)
    log_path = log_dir / "runtime-nell.log"
    log_path.write_text("seed\n")

    stop_event = threading.Event()
    monkeypatch.setattr(daemon, "_follow_should_stop", stop_event)

    # writer thread appends two lines after a short delay, then signals interrupt
    def writer():
        time.sleep(0.35)
        with log_path.open("a") as f:
            f.write("new1\n")
            f.write("new2\n")
            f.flush()
        time.sleep(0.35)
        stop_event.set()

    t = threading.Thread(target=writer, daemon=True)
    t.start()

    rc = daemon.cmd_tail_log(_tail_args("nell", lines=1, follow=True))
    finish_threads(t)
    assert rc == 0
    out = capsys.readouterr().out
    assert "seed" in out
    assert "new1" in out
    assert "new2" in out


def test_cmd_tail_log_follow_mode_keeps_following_across_a_rollover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review of #613: the runtime log rolls over by rename (RotatingFileHandler). Follow mode must pick up the new file
    at the same path, not keep reading the renamed one; and it must not hold the file open between polls, which on
    Windows would make that rename fail."""
    import threading

    log_dir = _patch_paths(monkeypatch, tmp_path)
    log_path = log_dir / "runtime-nell.log"
    log_path.write_text("seed\n")
    stop_event = threading.Event()
    monkeypatch.setattr(daemon, "_follow_should_stop", stop_event)

    def writer():
        time.sleep(0.35)
        with log_path.open("a") as f:
            f.write("before\n")
        time.sleep(0.35)
        for _ in range(50):  # a poll may have the file open for an instant
            try:
                os.replace(log_path, log_dir / "runtime-nell.log.1")
                break
            except PermissionError:
                time.sleep(0.02)
        log_path.write_text("after\n")
        time.sleep(0.6)
        stop_event.set()

    t = threading.Thread(target=writer, daemon=True)
    t.start()
    rc = daemon.cmd_tail_log(_tail_args("nell", lines=1, follow=True))
    finish_threads(t)
    assert rc == 0
    out = capsys.readouterr().out
    assert "before" in out and "after" in out


# ---------- cmd_tail (I-1 follow-up audit: subprotocol auth, no ?token=) ----------


def test_cmd_tail_uses_subprotocol_auth_not_url_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """cmd_tail must authenticate via Sec-WebSocket-Protocol (subprotocols
    arg), NOT via ?token=<...> URL query string.

    Pre-fix (I-1 in 2026-05-05 follow-up audit): cmd_tail built
    'ws://...?token=<token>'. The server only reads the bearer token from
    Sec-WebSocket-Protocol so tail was silently broken under auth, AND
    the token leaked into URL space (process listing, proxy logs).
    """
    from contextlib import contextmanager

    from brain.bridge import state_file

    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    monkeypatch.setattr("brain.paths.get_persona_dir", lambda name: persona_dir)

    s = state_file.BridgeState(
        persona="nell",
        pid=12345,
        port=50000,
        started_at="2026-05-05T00:00:00+00:00",
        stopped_at=None,
        shutdown_clean=False,
        client_origin="cli",
        auth_token="secret-token-aaa",
    )
    state_file.write(persona_dir, s)
    monkeypatch.setattr(state_file, "is_running", lambda _p: True)

    captured: dict[str, object] = {}

    @contextmanager
    def fake_connect(url, *, subprotocols=None, **kw):
        captured["url"] = url
        captured["subprotocols"] = subprotocols

        # Raise KeyboardInterrupt immediately to bail out of the recv loop
        class _WS:
            def recv(self):
                raise KeyboardInterrupt()

        yield _WS()

    monkeypatch.setattr("websockets.sync.client.connect", fake_connect)

    rc = daemon.cmd_tail(_args("nell"))
    assert rc == 0
    assert captured["url"] == "ws://127.0.0.1:50000/events"
    assert "?token=" not in captured["url"]
    assert "secret-token-aaa" not in captured["url"]
    # Auth via subprotocols ["bearer", "<token>"]
    assert captured["subprotocols"] == ["bearer", "secret-token-aaa"]


def test_cmd_tail_no_subprotocols_when_token_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """If auth_token is None (auth-disabled config), pass subprotocols=None."""
    from contextlib import contextmanager

    from brain.bridge import state_file

    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    monkeypatch.setattr("brain.paths.get_persona_dir", lambda name: persona_dir)

    s = state_file.BridgeState(
        persona="nell",
        pid=12345,
        port=50000,
        started_at="2026-05-05T00:00:00+00:00",
        stopped_at=None,
        shutdown_clean=False,
        client_origin="cli",
        auth_token=None,
    )
    state_file.write(persona_dir, s)
    monkeypatch.setattr(state_file, "is_running", lambda _p: True)

    captured: dict[str, object] = {}

    @contextmanager
    def fake_connect(url, *, subprotocols=None, **kw):
        captured["subprotocols"] = subprotocols

        class _WS:
            def recv(self):
                raise KeyboardInterrupt()

        yield _WS()

    monkeypatch.setattr("websockets.sync.client.connect", fake_connect)
    rc = daemon.cmd_tail(_args("nell"))
    assert rc == 0
    assert captured["subprotocols"] is None


# ---- Bug B (audit-3): readiness handoff via cmd_start out= dict ----


def test_cmd_start_populates_readiness_when_already_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """When the bridge is already running, cmd_start returns 2 AND populates
    out['readiness'] with the live BridgeReadiness so callers can connect
    without re-reading state_file (which would race against state_file
    rewrites by the supervisor). Bug B from the 2026-05-05 audit-3."""
    from brain.bridge import daemon, state_file

    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    monkeypatch.setattr("brain.paths.get_persona_dir", lambda name: persona_dir)

    s = state_file.BridgeState(
        persona="nell",
        pid=4321,
        port=51234,
        started_at="2026-05-05T00:00:00+00:00",
        stopped_at=None,
        shutdown_clean=False,
        client_origin="cli",
        auth_token="tok-aaa",
    )
    state_file.write(persona_dir, s)
    monkeypatch.setattr(state_file, "is_running", lambda _p: True)

    out: dict = {}
    rc = daemon.cmd_start(_args("nell"), out=out)
    assert rc == 2  # already-running
    assert "readiness" in out
    r = out["readiness"]
    assert r.pid == 4321
    assert r.port == 51234
    assert r.auth_token == "tok-aaa"


def test_cmd_start_readiness_is_optional_for_legacy_callers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """cmd_start without out= behaves exactly as before (argparse handlers
    don't pass out=). The new readiness handoff is purely additive."""
    from brain.bridge import daemon, state_file

    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    monkeypatch.setattr("brain.paths.get_persona_dir", lambda name: persona_dir)

    s = state_file.BridgeState(
        persona="nell",
        pid=4321,
        port=51234,
        started_at="2026-05-05T00:00:00+00:00",
        stopped_at=None,
        shutdown_clean=False,
        client_origin="cli",
        auth_token=None,
    )
    state_file.write(persona_dir, s)
    monkeypatch.setattr(state_file, "is_running", lambda _p: True)

    rc = daemon.cmd_start(_args("nell"))  # no out=
    assert rc == 2


# ============================================================================
# F-005 sweep — daemon.py coverage 54% → ~95%
#
# 23-test sweep covering recovery triggers, lock acquire/release round-trips,
# spawn_detached wiring, cmd_start orphan-drain + readiness verify + child-kill,
# cmd_stop signal handling, cmd_status health-probe, cmd_run persona validation,
# cmd_tail not-running + KeyboardInterrupt, cmd_tail_log OSError path.
# ============================================================================


def _seed_persona_config(persona_dir: Path) -> None:
    """Write a minimal persona_config.json so PersonaConfig.load returns
    something non-default (helps recovery exercise its full path)."""
    from brain.persona_config import PersonaConfig

    PersonaConfig(
        provider="echo",
        searcher="fake",
        mcp_audit_log_level="info",
        user_name="Hana",
    ).save(persona_dir / "persona_config.json")


# ---------- acquire_lock / release_lock (lines 81-114) ----------


def test_acquire_lock_succeeds_on_fresh_persona_dir(tmp_path: Path) -> None:
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    fd = daemon.acquire_lock(persona_dir)
    assert fd is not None
    assert (persona_dir / daemon.LOCKFILE).exists()
    daemon.release_lock(persona_dir, fd)
    # S56: release_lock NEVER unlinks — the file persists, only the OS lock
    # on it is dropped.
    assert (persona_dir / daemon.LOCKFILE).exists()


def test_a_pid_that_cannot_be_written_leaves_no_lock_held(tmp_path: Path, monkeypatch) -> None:
    def full_disk(*args):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(daemon.os, "write", full_disk)
        with pytest.raises(OSError, match="No space left"):
            daemon.acquire_lock(tmp_path)

    fd = daemon.acquire_lock(tmp_path)
    assert fd is not None
    daemon.release_lock(tmp_path, fd)


def test_acquire_lock_content_is_irrelevant_only_the_os_lock_matters(
    tmp_path: Path,
) -> None:
    """A pre-existing lockfile with arbitrary/garbage content (a leftover pid,
    non-integer garbage, or nothing at all) does not itself block a fresh
    acquire — S50 removed all pid/content-based staleness guessing. The ONLY
    thing that can refuse an acquire is another process actually holding the
    OS-level lock right now (covered by the contention tests below)."""
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    (persona_dir / daemon.LOCKFILE).write_text("not-a-pid", encoding="utf-8")

    fd = daemon.acquire_lock(persona_dir)
    assert fd is not None
    # Content is truncated and replaced with our own pid on success.
    assert (persona_dir / daemon.LOCKFILE).read_bytes().count(str(os.getpid()).encode()) == 1
    daemon.release_lock(persona_dir, fd)


def test_acquire_lock_c18a_kill_then_restart_acquires_immediately_no_archive(
    tmp_path: Path,
) -> None:
    """C18(a): kill -9 the bridge (simulated: the OS drops the flock/msvcrt
    lock the instant the holding fd is closed, exactly what happens when a
    process is SIGKILLed — no cleanup code runs either way); the next start
    acquires the lock immediately (far under the old 120 s wait), with no
    `.stale-*` archive file created (that whole mechanism, and the file it
    used to write, no longer exists)."""
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()

    fd1 = daemon.acquire_lock(persona_dir)
    assert fd1 is not None
    # Simulate a SIGKILL: the process dies without running release_lock, but
    # the kernel still releases the OS-level lock on fd close. Closing the
    # bare fd (bypassing release_lock's unlock+close) reproduces exactly that.
    os.close(fd1)

    started = time.time()
    fd2 = daemon.acquire_lock(persona_dir)
    elapsed = time.time() - started

    assert fd2 is not None
    assert elapsed < 10  # the old behaviour was a 120 s wait; this bound is loose enough for a loaded host
    assert list(persona_dir.glob("bridge.json.lock.stale-*")) == []
    daemon.release_lock(persona_dir, fd2)


def test_acquire_lock_c18b_reboot_with_pid_reuse_acquires_immediately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C18(b): simulated reboot with pid reuse — the lock file's leftover
    content names the pid of a live, unrelated process (a reboot clears all
    OS locks but the lock FILE itself, being on disk, survives with its old
    content). No process holds the OS lock. A start must still acquire
    immediately: pid liveness is never consulted."""
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    # Leftover content names a pid that IS alive (this test process itself)
    # but is unrelated to any bridge — the reboot dropped the real lock.
    (persona_dir / daemon.LOCKFILE).write_text(str(os.getpid()), encoding="utf-8")
    # Even if something still consulted liveness, it would say "alive" here —
    # proving the acquire below does NOT consult it at all.
    monkeypatch.setattr(daemon.state_file, "pid_is_alive", lambda _pid: True)

    started = time.time()
    fd = daemon.acquire_lock(persona_dir)
    elapsed = time.time() - started

    assert fd is not None
    assert elapsed < 10  # the old behaviour was a wait; this bound is loose enough for a loaded host
    daemon.release_lock(persona_dir, fd)


def test_acquire_lock_c18c_pid_readable_by_another_reader_while_held(
    tmp_path: Path,
) -> None:
    """C18(c): while a bridge holds the lock, a second process can still read
    the pid from the lock file. On POSIX the pid sits at offset 0 (flock is
    advisory; reads are never blocked). On Windows the pid ALSO sits at
    offset 0 — the locked byte is at a far offset instead (see
    `_WINDOWS_LOCK_OFFSET`'s own comment: an earlier layout locked byte 0
    and pushed the pid to offset 1, which windows-latest CI caught as a
    real `PermissionError` here, since a whole-file read still overlaps a
    locked byte 0 even though the pid itself sat past it) — this assertion
    is offset-agnostic (it just looks for the pid's digits anywhere in the
    file) so it holds unmodified on a real Windows CI runner too."""
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    fd = daemon.acquire_lock(persona_dir)
    assert fd is not None
    try:
        raw = (persona_dir / daemon.LOCKFILE).read_bytes()
        assert str(os.getpid()).encode() in raw
    finally:
        daemon.release_lock(persona_dir, fd)


def test_acquire_lock_c19_two_racing_acquires_exactly_one_wins(tmp_path: Path) -> None:
    """C19(b)-equivalent at the acquire_lock layer (the exclusive point
    runner.main relies on, S57): two threads racing acquire_lock on the same
    persona dir at once — exactly one gets a live fd, the other gets None.
    A real two-child-process race (tests/bridge/test_runner_mutual_exclusion.py)
    exercises the same guarantee through runner.main end to end; this proves
    the exclusion itself, at the primitive the plan names as the one
    exclusive point."""
    import threading

    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    barrier = threading.Barrier(2)
    results: list[int | None] = [None, None]

    def _race(i: int) -> None:
        barrier.wait()
        results[i] = daemon.acquire_lock(persona_dir)

    threads = [threading.Thread(target=_race, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        finish_threads(t)

    winners = [fd for fd in results if fd is not None]
    losers = [fd for fd in results if fd is None]
    assert len(winners) == 1
    assert len(losers) == 1
    daemon.release_lock(persona_dir, winners[0])


def test_release_lock_never_unlinks_and_inode_is_stable(tmp_path: Path) -> None:
    """C19(c): the lock file's inode is the same before and after acquire +
    release, and release never unlinks it — spied via os.unlink."""
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    fd = daemon.acquire_lock(persona_dir)
    assert fd is not None
    lock_path = persona_dir / daemon.LOCKFILE
    inode_before = lock_path.stat().st_ino

    unlink_calls: list[Path] = []
    real_unlink = os.unlink

    def spy_unlink(path, *a, **kw):
        unlink_calls.append(Path(str(path)))
        return real_unlink(path, *a, **kw)

    import unittest.mock

    with unittest.mock.patch("os.unlink", side_effect=spy_unlink):
        daemon.release_lock(persona_dir, fd)

    assert unlink_calls == []
    assert lock_path.exists()
    assert lock_path.stat().st_ino == inode_before


def test_release_lock_is_idempotent_after_external_unlink(
    tmp_path: Path,
) -> None:
    """release_lock must not raise if the lockfile was already removed.

    POSIX permits unlinking a file while its fd is still open, but Windows
    raises WinError 32. Close the fd first so the test exercises the same
    release_lock idempotence contract without relying on POSIX-only semantics.
    """
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    fd = daemon.acquire_lock(persona_dir)
    assert fd is not None
    os.close(fd)
    (persona_dir / daemon.LOCKFILE).unlink()  # simulate external removal
    daemon.release_lock(persona_dir, fd)  # must not raise on closed fd + missing path


# ---------- spawn_detached (lines 117-148) ----------


def test_a_start_rotates_an_oversize_bridge_log(tmp_path: Path) -> None:
    """#559: outside launchd nothing else bounds bridge-<persona>.log; each start rotates it past the runtime log's cap."""
    log_path = tmp_path / "logs" / "bridge-nell.log"
    log_path.parent.mkdir()
    log_path.write_bytes(b"x" * (6 * 1024 * 1024))

    daemon._rotate_bridge_log(log_path)

    assert (tmp_path / "logs" / "bridge-nell.log.1.gz").exists()
    assert log_path.stat().st_size == 0


def test_cmd_start_rotates_the_bridge_log_before_handing_the_lock_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review of #613: the rotation is only safe while this starter holds the bridge lock (no other starter's child is
    writing the log), so it must happen before cmd_start releases the lock to its own child."""
    from brain.bridge import state_file

    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(state_file, "is_running", lambda _p: False)
    monkeypatch.setattr(daemon, "_service_installed", lambda _p: False)
    order: list[str] = []
    monkeypatch.setattr(daemon, "rotate_rolling_size", lambda *a, **k: order.append("rotate"))
    real_release = daemon.release_lock
    monkeypatch.setattr(daemon, "release_lock", lambda *a: (order.append("release"), real_release(*a)))

    class _StopAtSpawnError(Exception):
        pass

    def stop_at_spawn(*a, **k):
        raise _StopAtSpawnError

    monkeypatch.setattr("subprocess.Popen", stop_at_spawn)
    with pytest.raises(_StopAtSpawnError):
        daemon.cmd_start(_args("nell"))
    # the first release is the look at the question notice, before the start's own hold of the lock
    assert order == ["release", "rotate", "release"]


def test_a_failed_rotation_never_blocks_a_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(daemon, "rotate_rolling_size", boom)
    with caplog.at_level("WARNING", logger=daemon.logger.name):
        daemon._rotate_bridge_log(tmp_path / "bridge-nell.log")  # must not raise
    assert "starting the bridge anyway" in caplog.text


def test_spawn_detached_invokes_popen_with_detach_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    log_path = tmp_path / "logs" / "bridge-nell.log"

    captured: dict[str, object] = {}

    class FakeProc:
        pid = 4242

    def fake_popen(cmd, *, stdout, stderr, stdin, start_new_session, **_kw):
        # **_kw: `env` is passed on a Windows venv (see bridge_python).
        captured["cmd"] = cmd
        captured["start_new_session"] = start_new_session
        captured["stderr"] = stderr
        captured["stdin"] = stdin
        # stdout is a file handle — confirm it's not a TTY
        captured["stdout_is_file"] = hasattr(stdout, "write")
        return FakeProc()

    monkeypatch.setattr("subprocess.Popen", fake_popen)

    pid = daemon.spawn_detached(
        persona_dir,
        idle_shutdown_seconds=300.0,
        client_origin="cli",
        log_path=log_path,
    )
    assert pid == 4242
    assert captured["start_new_session"] is True
    assert captured["stderr"] is subprocess.STDOUT
    assert captured["stdin"] is subprocess.DEVNULL
    assert captured["stdout_is_file"] is True
    cmd = captured["cmd"]
    assert cmd[0] == daemon.bridge_python()[0]
    assert "-m" in cmd and "brain.bridge.runner" in cmd
    assert "--persona-dir" in cmd
    assert "--client-origin" in cmd and "cli" in cmd
    assert "--idle-shutdown-seconds" in cmd and "300.0" in cmd
    # Log directory was auto-created.
    assert log_path.parent.exists()


def test_spawn_detached_isolates_the_bridge_from_the_callers_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`-m` puts the cwd on sys.path, and the bridge inherits the caller's cwd: run
    `nell supervisor start` from a checkout and the runtime's python would import
    the checkout's brain/. -P, like the MCP server spawn in provider.py (#285)."""
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    captured: dict[str, object] = {}

    class FakeProc:
        pid = 1

    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        return FakeProc()

    monkeypatch.setattr("subprocess.Popen", fake_popen)
    daemon.spawn_detached(persona_dir, None, "cli", tmp_path / "bridge.log")
    assert captured["cmd"][:4] == [daemon.bridge_python()[0], "-P", "-m", "brain.bridge.runner"]


def _capture_spawn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    captured: dict[str, object] = {}

    class FakeProc:
        pid = 7

    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        captured["kw"] = kw
        return FakeProc()

    monkeypatch.setattr("subprocess.Popen", fake_popen)
    daemon.spawn_detached(persona_dir, None, "cli", tmp_path / "bridge.log")
    return captured


def test_spawn_detached_windows_venv_launches_base_interpreter_not_the_redirector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows venv: sys.executable is the venv redirector, which runs the real
    interpreter as a SECOND process, so Popen.pid != the runner's os.getpid()
    and cmd_start's `s.pid == pid` readiness match could never succeed (the
    C19(a) windows-latest failure). Spawn the base interpreter directly with
    __PYVENV_LAUNCHER__, like multiprocessing.popen_spawn_win32 does."""
    venv_py = str(tmp_path / "venv" / "Scripts" / "python.exe")
    base_py = str(tmp_path / "base" / "python.exe")
    monkeypatch.setattr(daemon, "_IS_WINDOWS", True)
    monkeypatch.setattr(sys, "executable", venv_py)
    monkeypatch.setattr(sys, "_base_executable", base_py, raising=False)
    monkeypatch.setenv("KEEP_ME", "1")

    captured = _capture_spawn(tmp_path, monkeypatch)
    assert captured["cmd"][:4] == [base_py, "-P", "-m", "brain.bridge.runner"]
    env = captured["kw"]["env"]
    assert env["__PYVENV_LAUNCHER__"] == venv_py
    assert env["KEEP_ME"] == "1"  # rest of the environment still inherited


def test_spawn_detached_windows_non_venv_uses_sys_executable_and_inherits_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bundled python-build-standalone runtime (no venv): no redirector, so
    nothing changes — sys.executable, env inherited."""
    py = str(tmp_path / "python-runtime" / "python.exe")
    monkeypatch.setattr(daemon, "_IS_WINDOWS", True)
    monkeypatch.setattr(sys, "executable", py)
    monkeypatch.setattr(sys, "_base_executable", py, raising=False)

    captured = _capture_spawn(tmp_path, monkeypatch)
    assert captured["cmd"][0] == py
    assert "env" not in captured["kw"]


def test_spawn_detached_posix_venv_uses_sys_executable_and_inherits_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POSIX venv python is a symlink/copy, not a redirector: spawning
    sys._base_executable there would LOSE the venv, so it must not."""
    monkeypatch.setattr(daemon, "_IS_WINDOWS", False)
    monkeypatch.setattr(sys, "executable", "/v/bin/python")
    monkeypatch.setattr(sys, "_base_executable", "/usr/bin/python3", raising=False)

    captured = _capture_spawn(tmp_path, monkeypatch)
    assert captured["cmd"][0] == "/v/bin/python"
    assert "env" not in captured["kw"]


def test_spawn_detached_omits_idle_arg_when_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    log_path = tmp_path / "logs" / "bridge-nell.log"
    captured: dict[str, object] = {}

    class FakeProc:
        pid = 5555

    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        return FakeProc()

    monkeypatch.setattr("subprocess.Popen", fake_popen)
    pid = daemon.spawn_detached(persona_dir, None, "launchd", log_path)
    assert pid == 5555
    assert "--idle-shutdown-seconds" not in captured["cmd"]


# ---------- cmd_start (lines 169-253) ----------


def test_cmd_start_returns_1_when_persona_dir_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("NELLBRAIN_HOME", str(home))
    rc = daemon.cmd_start(_args("ghost"))
    assert rc == 1
    err = capsys.readouterr().err
    assert "persona directory not found" in err


def test_cmd_start_returns_2_when_lock_held(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """is_running=False but acquire_lock returns None — another starter is
    mid-flight. Must surface code 2, not spawn."""
    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(daemon.state_file, "is_running", lambda _p: False)
    monkeypatch.setattr(daemon, "acquire_lock", lambda _p: None)

    def fail_spawn(*a, **kw):
        pytest.fail("cmd_start must not spawn when lock is held")

    monkeypatch.setattr(daemon, "spawn_detached", fail_spawn)
    rc = daemon.cmd_start(_args("nell"))
    assert rc == 2
    assert "lockfile held" in capsys.readouterr().err


def test_cmd_start_kills_orphan_child_when_health_never_responds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """H-D regression: bridge spawned, /health never came up — must SIGTERM
    the orphan child and return 1 with a "killed orphan child" message."""
    import httpx

    from brain.bridge import state_file

    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(state_file, "is_running", lambda _p: False)

    orphan_pid = 9090

    def fake_spawn(persona_dir_arg, idle, client_origin, log_path):
        # Write state_file but health never comes up.
        state_file.write(
            persona_dir_arg,
            state_file.BridgeState(
                persona="nell",
                pid=orphan_pid,
                port=51003,
                started_at="2026-05-08T00:00:00+00:00",
                stopped_at=None,
                shutdown_clean=False,
                client_origin=client_origin,
            ),
        )
        return orphan_pid

    monkeypatch.setattr(daemon, "spawn_detached", fake_spawn)

    # /health always raises ConnectError so we run the full deadline loop.
    def fake_get(*a, **kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr("httpx.get", fake_get)
    # Short-circuit the 50s readiness deadline (Bug 2b widened it from 5s).
    _scoped_daemon_module(monkeypatch, "time", sleep=lambda _s: None)
    fake_now = iter([0.0, 1.0, 2.0, 51.0])
    _scoped_daemon_module(monkeypatch, "time", time=lambda: next(fake_now))

    killed: dict[str, object] = {}

    def fake_kill(pid, sig):
        killed["pid"] = pid
        killed["sig"] = sig

    _scoped_daemon_module(monkeypatch, "os", kill=fake_kill)

    rc = daemon.cmd_start(_args("nell"))
    assert rc == 1
    assert killed["pid"] == orphan_pid
    import signal as _signal

    assert killed["sig"] == _signal.SIGTERM
    err = capsys.readouterr().err
    assert "killed orphan child" in err
    assert "Inspect log at" in err


# ---------- cmd_run (lines 256-307) ----------


def test_cmd_run_persona_not_found_returns_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Bonus test: cmd_run mirrors cmd_start's persona-not-found path."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("NELLBRAIN_HOME", str(home))
    rc = daemon.cmd_run(_args("ghost", idle_shutdown=0, client_origin="launchd"))
    assert rc == 1
    err = capsys.readouterr().err
    assert "persona directory not found" in err


def test_cmd_run_waits_for_a_held_lock_instead_of_returning_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """#177 S3 / D4 (C27): the lock is held (a starter, no live record): cmd_run says so and waits (blocking acquire),
    then runs; it never exits 2, which an OS service would respawn forever."""
    _patch_paths(monkeypatch, tmp_path)
    calls: list[bool] = []

    def fake_acquire(_p, *, blocking=False):
        calls.append(blocking)
        return 99 if blocking else None

    monkeypatch.setattr(daemon, "acquire_lock", fake_acquire)
    monkeypatch.setattr(daemon, "release_lock", lambda _p, _fd: None)
    ran: list[bool] = []
    monkeypatch.setattr("brain.bridge.runner.run_bridge_foreground", lambda *a, **k: ran.append(True) or 0)
    rc = daemon.cmd_run(_args("nell", idle_shutdown=0, client_origin="launchd"))
    assert rc == 0 and ran == [True]
    assert calls == [False, True]
    assert "waiting for the bridge lock" in capsys.readouterr().err


# ---------- cmd_stop (lines 310-331) ----------


def test_cmd_stop_returns_0_when_no_state_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _patch_paths(monkeypatch, tmp_path)
    rc = daemon.cmd_stop(_args("nell"))
    assert rc == 0
    assert "bridge not running" in capsys.readouterr().out


def test_cmd_stop_returns_0_when_pid_already_dead(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """State file present but pid is dead → no-op clean exit."""
    from brain.bridge import state_file

    _patch_paths(monkeypatch, tmp_path)
    persona_dir = tmp_path / "home" / "personas" / "nell"
    state_file.write(
        persona_dir,
        state_file.BridgeState(
            persona="nell",
            pid=99999,
            port=51000,
            started_at="2026-05-08T00:00:00+00:00",
            stopped_at=None,
            shutdown_clean=False,
            client_origin="cli",
        ),
    )
    monkeypatch.setattr(state_file, "pid_is_alive", lambda _pid: False)
    rc = daemon.cmd_stop(_args("nell"))
    assert rc == 0
    assert "bridge not running" in capsys.readouterr().out


def _scoped_daemon_module(monkeypatch: pytest.MonkeyPatch, module: str, /, **overrides) -> None:
    """Give the daemon module its OWN copy of ``os`` or ``time`` (``module``) with ``overrides`` applied.

    Patching an attribute THROUGH the daemon module (its ``time.sleep``, ``time.time``, ``os.kill``,
    ``os.name``) patches the real module for the whole process: every other thread (logging, a leaked
    background thread) and every later test on the same pytest-xdist worker sees the fake clock
    or the fake ``os.name``. A copy bound to ``daemon.<module>`` is seen by the daemon alone. The
    copy is taken from the CURRENT ``daemon.<module>``, so calls stack (``name="nt"`` then ``kill=``)."""
    import types

    current = getattr(daemon, module)
    scoped = {attr: getattr(current, attr) for attr in dir(current)}
    scoped.update(overrides)
    monkeypatch.setattr(daemon, module, types.SimpleNamespace(**scoped))


def _pin_daemon_posix(monkeypatch: pytest.MonkeyPatch, kill) -> None:
    """Pin the daemon module's ``os`` to posix with ``kill`` faked (see ``_scoped_daemon_module``).

    Patching the GLOBAL ``os.name`` breaks platform code in both directions —
    pathlib explodes on macOS when pinned to "nt" and ``os.O_DIRECTORY`` doesn't
    exist on Windows when pinned to "posix" (state_file's fsync path; broke
    windows-latest CI). So the pin is scoped to ``brain.bridge.daemon`` alone."""
    _scoped_daemon_module(monkeypatch, "os", name="posix", kill=kill)


@pytest.mark.no_base_failure(reason='test-suite machinery (#540): checks how the suite itself runs, which the product code does not affect, so it passes on the old code')
def test_a_scoped_daemon_patch_leaves_the_real_time_and_os_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """The point of ``_scoped_daemon_module``: the daemon sees the fakes, nothing else does."""
    real = (time.time, time.sleep, os.kill, os.name)
    fake_kill = lambda pid, sig: None  # noqa: E731
    _scoped_daemon_module(monkeypatch, "time", time=lambda: 123.0, sleep=lambda _s: None)
    _scoped_daemon_module(monkeypatch, "os", name="nt")  # stacks on the same copy chain
    _scoped_daemon_module(monkeypatch, "os", kill=fake_kill)
    assert daemon.time.time() == 123.0
    assert daemon.os.name == "nt" and daemon.os.kill is fake_kill  # the second call kept name="nt"
    assert daemon.os.path is os.path and daemon.time.monotonic is time.monotonic  # everything else is copied
    assert (time.time, time.sleep, os.kill, os.name) == real
    assert sys.modules["time"] is time and sys.modules["os"] is os


def test_cmd_stop_falls_back_to_sigterm_on_posix_when_http_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """HTTP shutdown attempt fails (ConnectError), so cmd_stop falls back to
    POSIX SIGTERM. pid_is_alive returns True initially, False after SIGTERM.
    cmd_stop polls and exits 0. No real subprocess or network call made.

    The daemon's os is pinned posix-shaped (via _pin_daemon_posix) so this
    exercises the POSIX branch on every platform — on real Windows cmd_stop
    deliberately refuses the kill (see the windows-branch tests below)."""
    from brain.bridge import state_file

    _patch_paths(monkeypatch, tmp_path)
    persona_dir = tmp_path / "home" / "personas" / "nell"
    state_file.write(
        persona_dir,
        state_file.BridgeState(
            persona="nell",
            pid=33333,
            port=51000,
            started_at="2026-05-08T00:00:00+00:00",
            stopped_at=None,
            shutdown_clean=False,
            client_origin="cli",
            **_new(33333),
        ),
    )

    monkeypatch.setattr(
        "brain.bridge.daemon.httpx.post",
        lambda *_a, **_kw: (_ for _ in ()).throw(httpx.ConnectError("no route")),
    )

    alive_state = {"alive": True}
    monkeypatch.setattr(state_file, "pid_is_alive", lambda _pid: alive_state["alive"])

    killed: dict[str, object] = {}

    def fake_kill(pid, sig):
        killed["pid"] = pid
        killed["sig"] = sig
        # Simulate the child dying after SIGTERM.
        alive_state["alive"] = False

    _pin_daemon_posix(monkeypatch, fake_kill)

    rc = daemon.cmd_stop(_args("nell", timeout=5.0))
    import signal as _signal

    assert killed["pid"] == 33333
    assert killed["sig"] == _signal.SIGTERM
    assert rc == 0
    assert "Everything has stopped." in capsys.readouterr().out  # #456: the stop watcher's words


def test_cmd_stop_returns_1_when_timeout_exceeded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """SIGTERM sent but pid never dies within timeout → return 1.

    Daemon os pinned posix-shaped — the SIGTERM fallback only exists there."""
    from brain.bridge import state_file

    _patch_paths(monkeypatch, tmp_path)
    persona_dir = tmp_path / "home" / "personas" / "nell"
    state_file.write(
        persona_dir,
        state_file.BridgeState(
            persona="nell",
            pid=44444,
            port=51000,
            started_at="2026-05-08T00:00:00+00:00",
            stopped_at=None,
            shutdown_clean=False,
            client_origin="cli",
            **_new(44444),
        ),
    )

    # Stays alive forever.
    monkeypatch.setattr(state_file, "pid_is_alive", lambda _pid: True)
    _pin_daemon_posix(monkeypatch, lambda pid, sig: None)
    # #456: the stop watcher's clock, advanced 10 s per poll so the --timeout passes at once (no terminal: no prompt).
    from brain.bridge import stop_watch

    class _FastClock:
        t = 0.0

        def now(self):
            return self.t

        def sleep(self, dt):
            self.t += 10.0

    monkeypatch.setattr(stop_watch, "_clock", _FastClock())
    monkeypatch.setattr(stop_watch, "_interactive", lambda: False)

    rc = daemon.cmd_stop(_args("nell", timeout=1.0))
    assert rc == 1
    assert "still stopping after" in capsys.readouterr().out


def test_cmd_stop_handles_processlookuperror_during_kill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """If the process dies between liveness probe and SIGTERM, os.kill raises
    ProcessLookupError — cmd_stop must catch and report no-op.

    Daemon os pinned posix-shaped — the SIGTERM fallback only exists there."""
    from brain.bridge import state_file

    _patch_paths(monkeypatch, tmp_path)
    persona_dir = tmp_path / "home" / "personas" / "nell"
    state_file.write(
        persona_dir,
        state_file.BridgeState(
            persona="nell",
            pid=55555,
            port=51000,
            started_at="2026-05-08T00:00:00+00:00",
            stopped_at=None,
            shutdown_clean=False,
            client_origin="cli",
            **_new(55555),
        ),
    )
    monkeypatch.setattr(state_file, "pid_is_alive", lambda _pid: True)

    def fake_kill(pid, sig):
        raise ProcessLookupError()

    _pin_daemon_posix(monkeypatch, fake_kill)

    rc = daemon.cmd_stop(_args("nell"))
    assert rc == 0
    assert "bridge not running" in capsys.readouterr().out


# ---------- cmd_status (lines 334-361) ----------


def test_cmd_status_no_state_file_prints_not_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _patch_paths(monkeypatch, tmp_path)
    rc = daemon.cmd_status(_args("nell"))
    assert rc == 0
    assert "not running (no state file)" in capsys.readouterr().out


def test_cmd_status_running_prints_health_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Live bridge: /health succeeds, status prints pid/port + health fields."""
    from brain.bridge import state_file

    _patch_paths(monkeypatch, tmp_path)
    persona_dir = tmp_path / "home" / "personas" / "nell"
    state_file.write(
        persona_dir,
        state_file.BridgeState(
            persona="nell",
            pid=11111,
            port=52000,
            started_at="2026-05-08T00:00:00+00:00",
            stopped_at=None,
            shutdown_clean=False,
            client_origin="cli",
            auth_token="tok-status",
        ),
    )
    monkeypatch.setattr(state_file, "is_running", lambda _p: True)

    captured: dict[str, object] = {}

    class FakeResp:
        status_code = 200

        def json(self):
            return {
                "uptime_s": 42,
                "sessions_active": 3,
                "supervisor_thread": "alive",
                "pending_alarms": 1,
            }

    def fake_get(url, *, headers=None, timeout=None, trust_env=True):
        captured["url"] = url
        captured["headers"] = headers
        captured["trust_env"] = trust_env
        return FakeResp()

    monkeypatch.setattr("httpx.get", fake_get)
    rc = daemon.cmd_status(_args("nell"))
    assert rc == 0
    out = capsys.readouterr().out
    assert "pid=11111" in out
    assert "port=52000" in out
    assert "uptime_s: 42" in out
    assert "sessions_active: 3" in out
    assert "supervisor: alive" in out
    assert "pending_alarms: 1" in out
    assert captured["headers"] == {"Authorization": "Bearer tok-status"}
    assert captured["trust_env"] is False  # the loopback bridge is never reached through a proxy (#475)


def test_cmd_status_returns_1_when_health_unreachable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """is_running=True but /health raises → return 1 + stderr."""
    import httpx

    from brain.bridge import state_file

    _patch_paths(monkeypatch, tmp_path)
    persona_dir = tmp_path / "home" / "personas" / "nell"
    state_file.write(
        persona_dir,
        state_file.BridgeState(
            persona="nell",
            pid=11111,
            port=52000,
            started_at="2026-05-08T00:00:00+00:00",
            stopped_at=None,
            shutdown_clean=False,
            client_origin="cli",
        ),
    )
    monkeypatch.setattr(state_file, "is_running", lambda _p: True)

    def fake_get(*a, **kw):
        raise httpx.ConnectError("nope")

    monkeypatch.setattr("httpx.get", fake_get)
    rc = daemon.cmd_status(_args("nell"))
    assert rc == 1
    assert "/health unreachable" in capsys.readouterr().err


def test_cmd_status_reports_dirty_crash_when_recovery_needed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """State file present, not running, recovery_needed=True → dirty-crash message."""
    from brain.bridge import state_file

    _patch_paths(monkeypatch, tmp_path)
    persona_dir = tmp_path / "home" / "personas" / "nell"
    state_file.write(
        persona_dir,
        state_file.BridgeState(
            persona="nell",
            pid=66666,
            port=53000,
            started_at="2026-05-08T00:00:00+00:00",
            stopped_at=None,
            shutdown_clean=False,
            client_origin="cli",
        ),
    )
    monkeypatch.setattr(state_file, "is_running", lambda _p: False)
    monkeypatch.setattr(state_file, "recovery_needed", lambda _p: True)
    rc = daemon.cmd_status(_args("nell"))
    assert rc == 0
    assert "previous process crashed dirty" in capsys.readouterr().out


def test_cmd_status_reports_clean_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """State file present, not running, recovery_needed=False → clean stop message."""
    from brain.bridge import state_file

    _patch_paths(monkeypatch, tmp_path)
    persona_dir = tmp_path / "home" / "personas" / "nell"
    state_file.write(
        persona_dir,
        state_file.BridgeState(
            persona="nell",
            pid=77777,
            port=53000,
            started_at="2026-05-08T00:00:00+00:00",
            stopped_at="2026-05-08T01:00:00+00:00",
            shutdown_clean=True,
            client_origin="cli",
        ),
    )
    monkeypatch.setattr(state_file, "is_running", lambda _p: False)
    monkeypatch.setattr(state_file, "recovery_needed", lambda _p: False)
    rc = daemon.cmd_status(_args("nell"))
    assert rc == 0
    out = capsys.readouterr().out
    assert "stopped cleanly at 2026-05-08T01:00:00+00:00" in out


# ---------- cmd_tail (lines 364-390) ----------


def test_cmd_tail_returns_1_when_bridge_not_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """No state file → cmd_tail prints "bridge not running" to stderr, returns 1."""
    _patch_paths(monkeypatch, tmp_path)
    rc = daemon.cmd_tail(_args("nell"))
    assert rc == 1
    assert "bridge not running" in capsys.readouterr().err


# ---------- Task 4: cmd_stop uses /supervisor/shutdown endpoint ----------


def test_cmd_stop_posts_shutdown_endpoint_instead_of_sigterm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from brain.bridge import state_file

    _patch_paths(monkeypatch, tmp_path)
    persona_dir = tmp_path / "home" / "personas" / "nell"
    state_file.write(
        persona_dir,
        state_file.BridgeState(
            persona="nell",
            pid=33333,
            port=51000,
            started_at="2026-05-08T00:00:00+00:00",
            stopped_at=None,
            shutdown_clean=False,
            client_origin="cli",
            auth_token="secret",
            **_new(33333),
        ),
    )

    alive = {"value": True}
    calls: list[tuple[str, dict]] = []

    def fake_post(url, *, headers, timeout, json=None, trust_env=True):
        calls.append((url, {"headers": headers, "timeout": timeout, "json": json, "trust_env": trust_env}))
        alive["value"] = False

        class Response:
            status_code = 202

            def raise_for_status(self):
                return None

        return Response()

    monkeypatch.setattr(state_file, "pid_is_alive", lambda _pid: alive["value"])
    monkeypatch.setattr("brain.bridge.daemon.httpx.post", fake_post)
    _scoped_daemon_module(monkeypatch, "os", kill=lambda *_a: (_ for _ in ()).throw(AssertionError("must not signal")))

    rc = daemon.cmd_stop(_args("nell", timeout=5.0))

    assert rc == 0
    assert calls == [
        (
            "http://127.0.0.1:51000/supervisor/shutdown",
            {"headers": {"Authorization": "Bearer secret"}, "timeout": 3.0, "json": {"reason": "user_stop"},
             "trust_env": False},
        )
    ]
    assert "Everything has stopped." in capsys.readouterr().out  # #456: the stop watcher's words


def test_cmd_stop_on_windows_does_not_fallback_to_sigterm_when_http_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from brain.bridge import state_file

    _patch_paths(monkeypatch, tmp_path)
    persona_dir = tmp_path / "home" / "personas" / "nell"
    state_file.write(
        persona_dir,
        state_file.BridgeState(
            persona="nell",
            pid=44444,
            port=51000,
            started_at="2026-05-08T00:00:00+00:00",
            stopped_at=None,
            shutdown_clean=False,
            client_origin="task-scheduler",
            auth_token="secret",
            **_new(44444),
        ),
    )

    # Only the daemon module sees os.name == "nt" (a scoped copy); pathlib and brain.paths keep the real one.
    _scoped_daemon_module(monkeypatch, "os", name="nt")
    monkeypatch.setattr(state_file, "pid_is_alive", lambda _pid: True)
    monkeypatch.setattr("brain.bridge.daemon.httpx.post", lambda *_a, **_kw: (_ for _ in ()).throw(httpx.ConnectError("no route")))
    _scoped_daemon_module(monkeypatch, "os", kill=lambda *_a: (_ for _ in ()).throw(AssertionError("windows stop must not TerminateProcess")))

    rc = daemon.cmd_stop(_args("nell", timeout=0.1))

    assert rc == 1
    assert "shutdown endpoint unreachable" in capsys.readouterr().err


def test_cmd_start_refusal_wording_is_byte_identical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """C28: both refusal strings are byte-identical to today's wording — the
    state-file pre-check ("bridge already running on port … (pid …)") and
    the lock branch ("bridge already starting (lockfile held)"). Neither
    changed shape when the lock mechanism underneath them did."""
    from brain.bridge import state_file

    _patch_paths(monkeypatch, tmp_path)
    persona_dir = tmp_path / "home" / "personas" / "nell"
    state_file.write(
        persona_dir,
        state_file.BridgeState(
            persona="nell", pid=555, port=51500, started_at="2026-05-08T00:00:00+00:00",
            stopped_at=None, shutdown_clean=False, client_origin="cli",
        ),
    )
    monkeypatch.setattr(state_file, "is_running", lambda _p: True)
    rc = daemon.cmd_start(_args("nell"))
    assert rc == 2
    assert "bridge already running on port 51500 (pid 555)" in capsys.readouterr().err

    # Second refusal path: is_running False but the OS lock is already held.
    monkeypatch.setattr(state_file, "is_running", lambda _p: False)
    held_fd = daemon.acquire_lock(persona_dir)
    assert held_fd is not None
    try:
        monkeypatch.setattr(daemon, "acquire_lock", lambda _p: None)
        rc = daemon.cmd_start(_args("nell"))
        assert rc == 2
        assert "bridge already starting (lockfile held)" in capsys.readouterr().err
    finally:
        daemon.release_lock(persona_dir, held_fd)


def test_c14_fcntl_and_msvcrt_imports_are_platform_gated() -> None:
    """C14 (lock part): no Linux/POSIX-only or Windows-only mechanism is
    reachable on the required path regardless of platform — `fcntl` must
    only ever be imported under the non-Windows branch of the `_IS_WINDOWS`
    guard, `msvcrt` only under the Windows branch, and neither name may be
    imported anywhere else in the module — via ANY import form (`import X`,
    `import X as y`, or `from X import ...`), not just a plain `import X`
    (a red-team pass on an earlier draft of this test found it only checked
    `ast.Import`, so an ungated `from fcntl import flock` elsewhere in the
    module would have slipped past every assertion undetected)."""
    import ast
    import inspect

    source = inspect.getsource(daemon)
    tree = ast.parse(source)

    def touched_module_names(nodes: list[ast.AST]) -> list[str]:
        """Every module name touched by an Import or ImportFrom anywhere in
        the given subtrees, regardless of import form or nesting depth."""
        hits: list[str] = []
        for top in nodes:
            for sub in ast.walk(top):
                if isinstance(sub, ast.Import):
                    hits.extend(alias.name for alias in sub.names)
                elif isinstance(sub, ast.ImportFrom) and sub.module:
                    hits.append(sub.module)
        return hits

    guard = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.If) and "_IS_WINDOWS" in ast.unparse(node.test)
        ),
        None,
    )
    assert guard is not None, "expected a top-level `if ... _IS_WINDOWS` guard"
    assert "msvcrt" in touched_module_names(guard.body)
    assert "fcntl" in touched_module_names(guard.orelse)

    # Whole-module count: each name must appear as an import target EXACTLY
    # once — i.e. only at its one gated site above, never anywhere else
    # (module level, inside a function, via any import form).
    all_hits = touched_module_names([tree])
    assert all_hits.count("fcntl") == 1, "fcntl must be imported at exactly one (gated) site"
    assert all_hits.count("msvcrt") == 1, "msvcrt must be imported at exactly one (gated) site"


# ---------- Windows CI regression, 2026-09-26: pid readability + os.kill quirk ----------
#
# windows-latest CI (run 36285257761 @ ff16de6c) failed on:
#  1/2. test_acquire_lock_c18c_pid_readable_by_another_reader_while_held and
#       test_acquire_lock_content_is_irrelevant_only_the_os_lock_matters:
#       PermissionError [Errno 13] reading the lock file while held. Windows
#       byte-range locking blocks ANY overlapping I/O from another handle —
#       including reads — unlike POSIX flock (advisory, never blocks a
#       read). The old layout locked byte 0 and put the pid at offset 1; a
#       whole-file read from offset 0 overlaps the locked byte and fails as
#       a whole, even though the pid itself (offset 1+) was never actually
#       locked. Fixed by locking a FAR, fixed offset (_WINDOWS_LOCK_OFFSET,
#       1 MiB) instead — the file's real (tiny) content never reaches that
#       far, so a plain whole-file read no longer overlaps the lock at all,
#       and the pid can go back to offset 0 on both platforms symmetrically.
#  3.   test_c19a_two_cmd_starts_forced_into_handoff_window: an unhandled
#       thread exception from cmd_start's readiness-timeout orphan-kill path
#       — os.kill(pid, SIGTERM) on an already-exited pid raises a plain
#       OSError with winerror 87 on Windows (not ProcessLookupError, which
#       is what the code only caught). Fixed with the shared
#       _kill_if_alive() helper above cmd_start/cmd_stop.
#
# No Windows host is available here; the tests below exercise the Windows
# code paths structurally by monkeypatching `daemon._IS_WINDOWS` and a fake
# msvcrt module standing in for the real one (which only exists on real
# Windows) — real CI verification is still required and is out of this
# run's reach.


class _FakeMsvcrt:
    """Stands in for the real (Windows-only) msvcrt module so the Windows
    branch of acquire_lock/release_lock can be exercised on any platform.
    Records the REAL fd position (queried via a real os.lseek(fd, 0,
    SEEK_CUR), which does not move it) at the moment `locking()` is called
    — this is the actual position the production code's own real
    `os.lseek(fd, _WINDOWS_LOCK_OFFSET, ...)` call left the fd at, so this
    genuinely proves which offset the lock call targeted, not merely what
    the fake was told to expect."""

    LK_NBLCK = 2
    LK_UNLCK = 0

    def __init__(self) -> None:
        self.calls: list[tuple[int, int, int]] = []  # (mode, fd_position_at_call, nbytes)

    def locking(self, fd: int, mode: int, nbytes: int) -> None:
        pos = os.lseek(fd, 0, os.SEEK_CUR)
        self.calls.append((mode, pos, nbytes))


def test_acquire_lock_windows_path_locks_far_offset_pid_stays_at_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows-path structural regression test for CI failures 1/2 above:
    the lock call must target `_WINDOWS_LOCK_OFFSET`, NOT offset 0 — and the
    pid must land at real offset 0 in the file regardless, so a plain
    whole-file read (what the failing tests do) never overlaps the lock."""
    fake = _FakeMsvcrt()
    monkeypatch.setattr(daemon, "_IS_WINDOWS", True)
    monkeypatch.setattr(daemon, "msvcrt", fake, raising=False)

    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    lock_path = persona_dir / daemon.LOCKFILE

    fd = daemon.acquire_lock(persona_dir)
    assert fd is not None
    try:
        assert len(fake.calls) == 1
        mode, pos, nbytes = fake.calls[0]
        assert mode == fake.LK_NBLCK
        assert nbytes == 1
        assert pos == daemon._WINDOWS_LOCK_OFFSET, (
            "the lock call must target the far offset, not offset 0 — "
            "locking offset 0 is exactly what made a plain read fail on "
            "real Windows CI"
        )
        # The pid itself must be readable via a plain whole-file read —
        # this is what PermissionError'd on real Windows before the fix.
        raw = lock_path.read_bytes()
        assert raw == str(os.getpid()).encode()
    finally:
        daemon.release_lock(persona_dir, fd)

    assert len(fake.calls) == 2
    unlock_mode, unlock_pos, unlock_nbytes = fake.calls[1]
    assert unlock_mode == fake.LK_UNLCK
    assert unlock_nbytes == 1
    assert unlock_pos == daemon._WINDOWS_LOCK_OFFSET


class _FakeBlockingMsvcrt:
    """msvcrt for the Windows blocking path: LK_LOCK raises the queued OSErrors in turn, then succeeds. More calls
    than queued + 5 means the caller is spinning: raise a non-OSError so the test fails instead of hanging."""

    LK_LOCK = 1
    LK_NBLCK = 2
    LK_UNLCK = 0

    def __init__(self, errors: list[int]) -> None:
        self.errors = list(errors)
        self.lock_calls = 0
        self._limit = len(errors) + 5

    def locking(self, fd: int, mode: int, nbytes: int) -> None:
        if mode != self.LK_LOCK:
            return
        self.lock_calls += 1
        if self.lock_calls > self._limit:
            raise RuntimeError("acquire_lock kept retrying a lock error that is not contention")
        if self.errors:
            code = self.errors.pop(0)
            raise OSError(code, os.strerror(code))


def test_acquire_lock_windows_blocking_retries_only_on_contention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-merge review O-3: LK_LOCK gives up after its own 10 x 1 s with EDEADLOCK while another process holds the
    lock; that is retried. Any other error (a bad fd, an access error) is not contention: no retry, None."""
    import errno

    deadlock = getattr(errno, "EDEADLOCK", errno.EDEADLK)
    persona_dir = tmp_path / "persona"
    persona_dir.mkdir()
    monkeypatch.setattr(daemon, "_IS_WINDOWS", True)

    waits = _FakeBlockingMsvcrt([deadlock, deadlock])
    monkeypatch.setattr(daemon, "msvcrt", waits, raising=False)
    fd = daemon.acquire_lock(persona_dir, blocking=True)
    assert fd is not None and waits.lock_calls == 3
    os.close(fd)

    for code in (errno.EBADF, errno.EACCES, errno.EINVAL):
        broken = _FakeBlockingMsvcrt([code] * 50)
        monkeypatch.setattr(daemon, "msvcrt", broken, raising=False)
        assert daemon.acquire_lock(persona_dir, blocking=True) is None
        assert broken.lock_calls == 1


def test_kill_if_alive_signals_a_live_pid(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, int]] = []
    _scoped_daemon_module(monkeypatch, "os", kill=lambda pid, sig: calls.append((pid, sig)))
    assert daemon._kill_if_alive(4242, 15) is True
    assert calls == [(4242, 15)]


def test_kill_if_alive_posix_dead_pid_returns_false(monkeypatch: pytest.MonkeyPatch) -> None:
    """POSIX: ProcessLookupError -> False, swallowed, no raise."""

    def fake_kill(pid, sig):
        raise ProcessLookupError()

    _scoped_daemon_module(monkeypatch, "os", kill=fake_kill)
    assert daemon._kill_if_alive(12345, 15) is False


def test_kill_if_alive_windows_already_dead_pid_returns_false(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test for CI failure 3 above: on Windows, os.kill on an
    already-exited pid raises a plain OSError with winerror 87 — NOT
    ProcessLookupError. Must be swallowed (return False), not left to crash
    the caller (which is what happened, unhandled, inside a background
    thread in test_c19a_two_cmd_starts_forced_into_handoff_window on real
    windows-latest CI)."""
    monkeypatch.setattr(daemon, "_IS_WINDOWS", True)

    def fake_kill(pid, sig):
        err = OSError("The parameter is incorrect")
        err.winerror = 87
        raise err

    _scoped_daemon_module(monkeypatch, "os", kill=fake_kill)
    assert daemon._kill_if_alive(99999, 15) is False


def test_kill_if_alive_windows_other_oserror_still_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only winerror 87 (already-dead) is swallowed on Windows — any other
    OSError from os.kill is a real failure and must propagate."""
    monkeypatch.setattr(daemon, "_IS_WINDOWS", True)

    def fake_kill(pid, sig):
        err = OSError("access is denied")
        err.winerror = 5
        raise err

    _scoped_daemon_module(monkeypatch, "os", kill=fake_kill)
    with pytest.raises(OSError):
        daemon._kill_if_alive(99999, 15)


def test_kill_if_alive_posix_unrelated_oserror_still_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """On POSIX (_IS_WINDOWS False), an OSError that happens to carry a
    winerror-87-shaped attribute (which would never occur for real on
    POSIX) must NOT be swallowed — the Windows-specific tolerance is gated
    on platform, not merely on the attribute's value.

    _IS_WINDOWS is explicitly forced False here (not read off the real
    host) so this exercises the POSIX branch of `_kill_if_alive` on every
    CI runner, including a real Windows one — the real host's own OS is a
    separate, host-specific fact this test isn't about (see the sibling
    `test_kill_if_alive_windows_*` tests for the Windows branch, forced
    True the same way). An earlier version of this test asserted the real
    `daemon._IS_WINDOWS` instead of forcing it, which correctly failed the
    assertion itself when actually run on windows-latest CI (2026-09-27) —
    not a wrong result, but the wrong thing to assert: the test's own
    purpose (POSIX-branch behavior) is independent of the host it happens
    to run on.
    """
    monkeypatch.setattr(daemon, "_IS_WINDOWS", False)

    def fake_kill(pid, sig):
        err = OSError("some other real POSIX error")
        err.winerror = 87  # contrived: would never happen for real on POSIX
        raise err

    _scoped_daemon_module(monkeypatch, "os", kill=fake_kill)
    with pytest.raises(OSError):
        daemon._kill_if_alive(99999, 15)


def test_cmd_start_kills_orphan_via_shared_helper_tolerating_windows_already_dead(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end regression for CI failure 3: cmd_start's own readiness-
    timeout orphan-kill path must not crash even when the orphan pid has
    already exited AND we're on the Windows os.kill-quirk path."""
    import httpx

    from brain.bridge import state_file

    _patch_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(state_file, "is_running", lambda _p: False)
    monkeypatch.setattr(daemon, "_IS_WINDOWS", True)
    # cmd_start's own pre-flight acquire_lock also takes the (now Windows-
    # shaped) branch; stand in for the real (POSIX-only-here) msvcrt module
    # so that real call succeeds structurally, same as the dedicated lock
    # test above — this test is specifically about the os.kill quirk, not
    # the lock mechanism itself.
    monkeypatch.setattr(daemon, "msvcrt", _FakeMsvcrt(), raising=False)

    orphan_pid = 424242

    def fake_spawn(persona_dir_arg, idle, client_origin, log_path):
        state_file.write(
            persona_dir_arg,
            state_file.BridgeState(
                persona="nell", pid=orphan_pid, port=51999,
                started_at="2026-05-08T00:00:00+00:00", stopped_at=None,
                shutdown_clean=False, client_origin=client_origin,
            ),
        )
        return orphan_pid

    monkeypatch.setattr(daemon, "spawn_detached", fake_spawn)

    def fake_get(*a, **kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr("httpx.get", fake_get)
    _scoped_daemon_module(monkeypatch, "time", sleep=lambda _s: None)
    fake_now = iter([0.0, 1.0, 2.0, 51.0])
    _scoped_daemon_module(monkeypatch, "time", time=lambda: next(fake_now))

    def fake_kill(pid, sig):
        err = OSError("The parameter is incorrect")
        err.winerror = 87
        raise err

    _scoped_daemon_module(monkeypatch, "os", kill=fake_kill)

    rc = daemon.cmd_start(_args("nell"))  # must not raise
    assert rc == 1
    err = capsys.readouterr().err
    assert "killed orphan child" in err


def test_cmd_stop_on_windows_with_force_terminates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from brain.bridge import state_file
    _patch_paths(monkeypatch, tmp_path)
    persona_dir = tmp_path / "home" / "personas" / "nell"
    state_file.write(persona_dir, state_file.BridgeState(
        persona="nell", pid=44444, port=51000, started_at="2026-05-08T00:00:00+00:00",
        stopped_at=None, shutdown_clean=False, client_origin="task-scheduler", auth_token="secret", **_new(44444)))
    # Only the daemon module sees os.name == "nt" (a scoped copy); pathlib and brain.paths keep the real one.
    _scoped_daemon_module(monkeypatch, "os", name="nt")
    alive = {"v": True}
    monkeypatch.setattr(state_file, "pid_is_alive", lambda _pid: alive["v"])
    monkeypatch.setattr("brain.bridge.daemon.httpx.post", lambda *_a, **_kw: (_ for _ in ()).throw(httpx.ConnectError("no route")))
    killed = []
    # #456 (D10): Windows --force now goes through the identity-checked kill helper (tree, exit code 0).
    from brain.bridge import kill as kill_mod

    def fake_kill_bridge(pd, persona=None, **kw):
        killed.append(pd)
        alive["v"] = False
        return kill_mod.KillResult("killed", "bridge killed")

    monkeypatch.setattr(kill_mod, "kill_bridge", fake_kill_bridge)
    rc = daemon.cmd_stop(_args("nell", timeout=5.0, force=True))
    assert rc == 0
    assert killed == [persona_dir]
    assert "forcing termination" in capsys.readouterr().err


# ---------- cmd_start: early exit when its own child already exited ----------


class _FakeChild:
    """A spawned child whose poll() returns None for `alive_polls` calls, then rc."""

    def __init__(self, pid: int, rc: int | None, alive_polls: int = 0) -> None:
        self.pid = pid
        self._rc = rc
        self._alive_polls = alive_polls
        self.polls = 0

    def poll(self) -> int | None:
        self.polls += 1
        if self.polls <= self._alive_polls:
            return None
        return self._rc


def _early_exit_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child: _FakeChild, *, on_spawn=None
) -> dict[str, float]:
    """cmd_start with a fake registered child and a fake clock; returns a dict
    whose "now" is the fake time cmd_start ended at."""
    from brain.bridge import state_file

    _patch_paths(monkeypatch, tmp_path)

    def fake_spawn(pd, idle, origin, log_path):
        daemon._spawned_children[child.pid] = child
        if on_spawn is not None:
            on_spawn(pd)
        return child.pid

    monkeypatch.setattr(daemon, "spawn_detached", fake_spawn)
    monkeypatch.setattr(state_file, "is_running", lambda _p: False)
    clock = {"now": 0.0}

    def fake_sleep(dt: float) -> None:
        clock["now"] += dt

    _scoped_daemon_module(monkeypatch, "time", sleep=fake_sleep)
    _scoped_daemon_module(monkeypatch, "time", time=lambda: clock["now"])

    def no_health(*a, **kw):
        raise AssertionError("no state_file matches this child, /health must not be probed")

    monkeypatch.setattr("httpx.get", no_health)
    monkeypatch.setattr(
        daemon, "_kill_if_alive", lambda *a: pytest.fail("early exit must not take the orphan-kill path")
    )
    return clock


def test_cmd_start_child_lost_lock_returns_2_promptly_with_lock_wording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """The child exits 2 (runner.main's refusal) and no live bridge is
    recorded: report at once with the S57 lock wording, byte-identical, and
    return 2, instead of waiting out the 50s readiness window."""
    child = _FakeChild(pid=7001, rc=2, alive_polls=3)
    clock = _early_exit_setup(tmp_path, monkeypatch, child)
    rc = daemon.cmd_start(_args("nell"))
    assert rc == 2
    assert capsys.readouterr().err == "bridge already starting (lockfile held)\n"
    assert clock["now"] < 1.0  # 4 poll ticks, not the 50s deadline
    assert daemon._spawned_children == {}  # handle dropped


def test_cmd_start_child_refused_live_bridge_reports_already_running_and_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """The child exits 2 because another bridge is live: the S57 'already
    running' wording (byte-identical) and the live bridge's readiness in
    `out`, exactly as cmd_start's own pre-check reports it."""
    from brain.bridge import state_file

    child = _FakeChild(pid=7002, rc=2, alive_polls=1)
    live = {"on": False}

    def winner_appears(pd):
        state_file.write(
            pd,
            state_file.BridgeState(
                persona="nell", pid=8123, port=51777, started_at="2026-09-27T00:00:00+00:00",
                stopped_at=None, shutdown_clean=False, client_origin="cli", auth_token="tok",
            ),
        )
        live["on"] = True

    clock = _early_exit_setup(tmp_path, monkeypatch, child, on_spawn=winner_appears)
    # is_running False at the pre-check (before spawn), True once the winner wrote state.
    monkeypatch.setattr(state_file, "is_running", lambda _p: live["on"])
    out: dict = {}
    rc = daemon.cmd_start(_args("nell"), out=out)
    assert rc == 2
    assert capsys.readouterr().err == "bridge already running on port 51777 (pid 8123)\n"
    r = out["readiness"]
    assert (r.pid, r.port, r.auth_token) == (8123, 51777, "tok")
    assert clock["now"] < 1.0


def test_cmd_start_child_crashed_returns_1_promptly_pointing_at_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    child = _FakeChild(pid=7003, rc=1, alive_polls=0)
    clock = _early_exit_setup(tmp_path, monkeypatch, child)
    rc = daemon.cmd_start(_args("nell"))
    assert rc == 1
    err = capsys.readouterr().err
    assert "bridge process (pid 7003) exited with code 1 before becoming ready" in err
    assert "bridge-nell.log" in err
    assert clock["now"] < 1.0


def test_cmd_start_slow_starting_child_is_not_mistaken_for_exited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """No misfire: a child that is still starting (poll() None) for most of
    the window and then becomes ready is reported started, rc 0."""
    from brain.bridge import state_file

    child = _FakeChild(pid=7004, rc=None)  # never exits
    clock = _early_exit_setup(tmp_path, monkeypatch, child)
    persona_dir = tmp_path / "home" / "personas" / "nell"
    real_read = state_file.read

    def read_ready_after_40s(pd):
        if clock["now"] < 40.0:
            return None
        return state_file.BridgeState(
            persona="nell", pid=7004, port=51888, started_at="2026-09-27T00:00:00+00:00",
            stopped_at=None, shutdown_clean=False, client_origin="cli",
        )

    monkeypatch.setattr(state_file, "read", read_ready_after_40s)

    class _Ok:
        status_code = 200

    monkeypatch.setattr("httpx.get", lambda *a, **kw: _Ok())
    rc = daemon.cmd_start(_args("nell"))
    assert rc == 0
    assert "bridge started on port 51888 (pid 7004)" in capsys.readouterr().out
    assert child.polls > 300  # it really was polled throughout, never read as exited
    assert real_read(persona_dir) is None  # nothing else wrote state

