"""#930: a memory whose text is not valid UTF-8 is quoted by SQLite's error; its text must reach no log.

Real damaged rows through the real set-ups: each process entry in its own process, so its stderr (a file under launchd, systemd
and the app) and its uncaught errors are the real ones. The cleaning itself is tested in
tests/unit/brain/utils/test_private_text.py.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import os
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain.bridge import daemon, runner
from brain.paths import get_home, get_log_dir, get_persona_dir, runtime_log_path
from tests.damaged_row import DAMAGED, SECRET, select_damaged
from tests.unit.brain.emotion._engine_support import make_persona, row

ROOT = Path(__file__).resolve().parents[2]
CLEAN = "Could not decode to UTF-8 column 'content' with text (left out)"


def _run(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code, *args], cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        capture_output=True, text=True, encoding="utf-8", timeout=120,
    )


def _files_with_the_text() -> list[str]:
    """Every file under the home that holds the text, except the damaged database itself."""
    return [
        p.relative_to(get_home()).as_posix()
        for p in get_home().rglob("*")
        if p.is_file() and not p.name.startswith("memories.db") and SECRET.encode() in p.read_bytes()
    ]


def _read(name: str) -> str:
    return (get_log_dir() / name).read_text(encoding="utf-8")


@pytest.fixture
def persona() -> Path:
    """The persona `nell` with one memory whose text is damaged."""
    path = get_persona_dir("nell")
    make_persona(path, [row(datetime.now(UTC), emotions={"joy": 6.0}, mid="seed")])
    (path / "emotion_vocabulary.json").write_text('{"version": 1, "emotions": []}', encoding="utf-8")
    with contextlib.closing(sqlite3.connect(path / "memories.db")) as conn, conn:
        conn.execute("UPDATE memories SET content = CAST(? AS TEXT) WHERE id = 'seed'", (DAMAGED,))
    return path


def test_a_failed_engine_start_names_what_failed_and_where_but_not_the_memory(persona: Path) -> None:
    """The issue's case: the first rebuild meets the damaged memory; the runtime log and the crash log both get the failure."""
    done = _run("import sys; from brain.cli import main; sys.exit(main())", "supervisor", "rebuild", "--persona", "nell")

    assert done.returncode == 1, done.stderr
    for text in (_read("runtime-nell.log"), _read("cli-crash.log"), done.stderr):
        assert CLEAN in text, text
        assert "sqlite3.OperationalError" in text and "Traceback (most recent call last)" in text
        assert "engine_rebuild.py" in text
    assert f"emotion engine: the first rebuild failed (OperationalError: {CLEAN}); start-up stops" in _read("runtime-nell.log")
    assert f"EngineStartupError: the first rebuild: {CLEAN}" in _read("cli-crash.log")
    assert _files_with_the_text() == []
    assert SECRET not in done.stderr + done.stdout


@pytest.mark.parametrize("persistent", [True, False], ids=["bridge", "waiting-start"])
def test_both_handlers_of_the_runtime_log_leave_the_text_out(persona: Path, persistent: bool) -> None:
    if persistent:
        runner._setup_runtime_logging(persona)
    with daemon._runtime_log(persona):  # adds the append-and-close handler only when the persistent one is not there
        try:
            select_damaged()
        except sqlite3.OperationalError as exc:
            logging.getLogger("brain.x").exception("could not read a memory: %s", exc)

    text = runtime_log_path("nell").read_text(encoding="utf-8")
    assert text.count(CLEAN) == 2 and "in select_damaged" in text
    assert _files_with_the_text() == []


def test_a_command_leaves_the_text_out_of_the_terminal_line_and_of_cli_log() -> None:
    done = _run(
        "import logging, sys\n"
        "from brain import cli\n"
        "from tests.damaged_row import select_damaged\n"
        "def body(argv):\n"
        "    try: select_damaged()\n"
        "    except Exception as exc: logging.getLogger('x').warning('unreadable: %s', exc, exc_info=True)\n"
        "    return 0\n"
        "cli._run_main = body\n"
        "sys.exit(cli.main([]))"
    )
    assert done.returncode == 0, done.stderr
    assert done.stderr == f"WARNING: unreadable: {CLEAN}\n"
    assert _read("cli.log").count(CLEAN) == 2 and "in select_damaged" in _read("cli.log")
    assert _files_with_the_text() == []


def test_the_bridge_process_leaves_the_text_out_of_its_stderr() -> None:
    """The service's stderr file: a request that failed (uvicorn logs it through a handler of its own, not the runtime log), a
    thread's uncaught error, and a record from before the runtime log is set up."""
    persona = get_persona_dir("nell")
    persona.mkdir(parents=True)
    done = _run(
        "import logging, sys, threading\n"
        "from brain.bridge import runner\n"
        "from tests.damaged_row import select_damaged\n"
        "def fail(logger, what):\n"
        "    try: select_damaged()\n"
        "    except Exception: logging.getLogger(logger).exception(what)\n"
        "def serve(self):\n"
        "    fail('uvicorn.error', 'Exception in ASGI application')\n"
        "    thread = threading.Thread(target=select_damaged, name='worker'); thread.start(); thread.join()\n"
        "    self.controller.begin_stop('user_stop')\n"
        "running = runner.state_file.is_running\n"
        "runner.state_file.is_running = lambda d: fail('early', 'before the runtime log') or running(d)\n"
        "runner.build_app = lambda **kw: object()\n"
        "runner.uvicorn.Server.run = serve\n"
        "sys.exit(runner.main(['--persona-dir', sys.argv[1]]))",
        str(persona),
    )
    assert done.returncode == 0, done.stderr
    assert SECRET not in done.stderr + done.stdout
    assert done.stderr.count(CLEAN) == 3 and done.stderr.count("in select_damaged") == 3, done.stderr
    for shown in ("Exception in ASGI application", "Exception in thread worker:", "before the runtime log"):
        assert shown in done.stderr
    assert _files_with_the_text() == []


def test_the_tool_server_process_leaves_the_text_out_of_its_stderr(tmp_path: Path) -> None:
    """The claude CLI keeps what its tool servers print to stderr."""
    done = _run(
        "import logging, sys\n"
        "import brain.mcp_server.__main__ as server\n"
        "from tests.damaged_row import select_damaged\n"
        "def serve(*args, **kw):\n"
        "    try: select_damaged()\n"
        "    except Exception: logging.getLogger('x').exception('tool failed')\n"
        "    select_damaged()\n"
        "server.run_server = serve\n"
        "server.main(['--persona-dir', sys.argv[1]])",
        str(tmp_path),
    )
    assert done.returncode == 1
    assert SECRET not in done.stderr
    assert done.stderr.count(CLEAN) == 2 and "tool failed" in done.stderr


def _damaged(*_args: object, **_kwargs: object) -> None:
    select_damaged()


def test_the_error_rows_in_the_persona_folder_leave_the_text_out(persona: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from brain.attunement import detector
    from brain.bridge import provider
    from brain.chat import extractor, monologue_capture, tool_loop
    from brain.self_model import articulate

    monkeypatch.setattr(provider.ClaudeCliProvider, "generate", _damaged)
    assert detector._call_haiku("system", "message", persona_dir=persona) == ""
    for log in (
        lambda exc: tool_loop._log_attunement_error(persona, "t1", exc),
        lambda exc: articulate._log_articulate_error(persona, "failed", exc),
    ):
        try:
            select_damaged()
        except sqlite3.OperationalError as exc:
            log(exc)
    extractor._safely("memory_writes", persona, select_damaged)
    monkeypatch.setattr(monologue_capture, "write_trace_memory", _damaged)
    monologue_capture.capture_monologue(persona_dir=persona, store=None, monologue="a thought", feed_digest="d")

    rows = {
        name: [json.loads(line) for line in (persona / name).read_text(encoding="utf-8").splitlines()]
        for name in ("attunement_errors.jsonl", "self_model_articulate_errors.jsonl", "extractor_errors.jsonl")
    }
    assert [len(r) for r in rows.values()] == [2, 1, 2]
    assert all(r["error"] == CLEAN for group in rows.values() for r in group), rows
    traces = [r["traceback"] for group in rows.values() for r in group if "traceback" in r]
    assert len(traces) == 3 and all("in select_damaged" in t and CLEAN in t for t in traces)
    assert _files_with_the_text() == []


def test_the_heartbeat_log_leaves_the_text_out_of_its_error_fields(persona: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from brain.engines import heartbeat as hb
    from brain.engines import reflex

    engine = hb.HeartbeatEngine.__new__(hb.HeartbeatEngine)
    engine.store = None
    engine.interests_path = persona / "interests.json"
    engine.reflex_arcs_path = engine.reflex_default_arcs_path = persona / "reflex_arcs.json"
    engine.reflex_log_path = persona / "reflex_log.json"
    engine.persona_name = engine.persona_system_prompt = "nell"
    monkeypatch.setattr(hb, "build_tier_provider", lambda *_a: None)
    monkeypatch.setattr(reflex.ReflexEngine, "run_tick", _damaged)
    monkeypatch.setattr("brain.growth.scheduler.run_growth_tick", _damaged)
    config = dataclasses.replace(hb.HeartbeatConfig(), reflex_enabled=True, growth_enabled=True, growth_every_hours=0.0)
    state = hb.HeartbeatState.fresh("test")
    state.last_growth_at = datetime(2026, 1, 1, tzinfo=UTC)

    # Both strings go into heartbeats.log.jsonl as they are.
    assert engine._try_fire_reflex("test", False, config)[2] == f"OperationalError: {CLEAN}"
    assert engine._try_run_growth(state, datetime.now(UTC), config, False)[2] == f"OperationalError: {CLEAN}"
