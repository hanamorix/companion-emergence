"""Tests for brain.mcp_server.run_server + __main__."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore


def _seed_persona(tmp_path: Path) -> Path:
    """Initialize a minimal valid persona directory."""
    d = tmp_path / "persona"
    d.mkdir()
    MemoryStore(db_path=d / "memories.db").close()
    HebbianMatrix(db_path=d / "hebbian.db").close()
    return d


def test_run_server_missing_persona_dir_raises(tmp_path: Path) -> None:
    from brain.mcp_server import run_server

    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="persona_dir does not exist"):
        run_server(missing)


def test_run_server_opens_and_closes_stores(tmp_path: Path) -> None:
    """run_server should open MemoryStore + HebbianMatrix + close on exit,
    even when the stdio loop returns immediately (mocked)."""
    persona = _seed_persona(tmp_path)

    from brain.mcp_server import run_server

    captured: dict = {}

    def _capture_register(server, *, persona_dir, store, hebbian, tool_prefix=""):
        captured["store"] = store
        captured["hebbian"] = hebbian
        captured["persona_dir"] = persona_dir

    # Patch the stdio_server context manager to immediately exit
    class _FakeStdio:
        async def __aenter__(self):
            return (MagicMock(), MagicMock())

        async def __aexit__(self, *_):
            return None

    async def _fake_run(self, *_args, **_kwargs):
        return None

    with (
        patch("brain.mcp_server.register_tools", side_effect=_capture_register),
        patch("brain.mcp_server.stdio_server", lambda **_: _FakeStdio()),
        patch("mcp.server.Server.run", _fake_run),
    ):
        run_server(persona)

    # Stores were captured (and the run completed without raising on close)
    assert captured["persona_dir"] == persona
    # Stores are typed instances, not None
    assert captured["store"] is not None
    assert captured["hebbian"] is not None


def test_run_server_loads_the_persona_vocabulary_before_serving_tools(tmp_path: Path) -> None:
    """#689: the per-turn MCP process is where record_monologue, add_memory and the other brain tools run; her own
    emotion names must be registered there before any tool runs, or reads and writes there see only the baseline."""
    import json

    from brain.emotion import vocabulary
    from brain.mcp_server import run_server

    persona = _seed_persona(tmp_path)
    (persona / "emotion_vocabulary.json").write_text(
        json.dumps({"version": 1, "emotions": [{
            "name": "zeta_feel_689", "description": "a test-only word", "category": "persona_extension",
            "decay_half_life_days": 14.0, "intensity_clamp": 10.0,
        }]}),
        encoding="utf-8",
    )
    seen: dict = {}

    def _capture_register(server, *, persona_dir, store, hebbian, tool_prefix=""):
        seen["registered"] = vocabulary.get("zeta_feel_689") is not None

    class _FakeStdio:
        async def __aenter__(self):
            return (MagicMock(), MagicMock())

        async def __aexit__(self, *_):
            return None

    async def _fake_run(self, *_args, **_kwargs):
        return None

    try:
        with (
            patch("brain.mcp_server.register_tools", side_effect=_capture_register),
            patch("brain.mcp_server.stdio_server", lambda **_: _FakeStdio()),
            patch("mcp.server.Server.run", _fake_run),
        ):
            run_server(persona)
    finally:
        vocabulary._unregister("zeta_feel_689")
    assert seen == {"registered": True}


@pytest.mark.no_base_failure(reason="base never reads the vocabulary; bites when the MCP load heals (quarantines and resets) a corrupt file")
def test_run_server_leaves_a_corrupt_vocabulary_file_untouched(tmp_path: Path) -> None:
    """The MCP load reads only. A heal here would quarantine the file and reset it to empty with no memory-based
    rebuild, losing her vocabulary while the bridge runs; the bridge's own load (which has the store) repairs it."""
    from brain.mcp_server import run_server

    persona = _seed_persona(tmp_path)
    (persona / "emotion_vocabulary.json").write_bytes(b"{not json")
    before = {p.name: p.read_bytes() for p in persona.iterdir() if p.is_file()}

    class _FakeStdio:
        async def __aenter__(self):
            return (MagicMock(), MagicMock())

        async def __aexit__(self, *_):
            return None

    async def _fake_run(self, *_args, **_kwargs):
        return None

    with (
        patch("brain.mcp_server.register_tools"),
        patch("brain.mcp_server.stdio_server", lambda **_: _FakeStdio()),
        patch("mcp.server.Server.run", _fake_run),
    ):
        run_server(persona)
    after = {
        p.name: p.read_bytes()
        for p in persona.iterdir()
        if p.is_file() and not p.name.startswith(("memories.db", "hebbian.db"))
    }
    before = {k: v for k, v in before.items() if not k.startswith(("memories.db", "hebbian.db"))}
    assert after == before


@pytest.mark.no_base_failure(reason="base never loads the vocabulary; bites when the load's failure stops being caught")
def test_run_server_still_serves_tools_when_the_vocabulary_load_fails(tmp_path: Path) -> None:
    from brain.mcp_server import run_server

    persona = _seed_persona(tmp_path)
    served: list = []

    class _FakeStdio:
        async def __aenter__(self):
            return (MagicMock(), MagicMock())

        async def __aexit__(self, *_):
            return None

    async def _fake_run(self, *_args, **_kwargs):
        return None

    with (
        patch("brain.emotion.persona_loader.load_persona_vocabulary", side_effect=OSError("unreadable")),
        patch("brain.mcp_server.register_tools", side_effect=lambda *a, **k: served.append(True)),
        patch("brain.mcp_server.stdio_server", lambda **_: _FakeStdio()),
        patch("mcp.server.Server.run", _fake_run),
    ):
        run_server(persona)
    assert served == [True]


def test_main_entry_runs(tmp_path: Path) -> None:
    """`python -m brain.mcp_server --persona-dir <path>` should accept the
    flag and invoke run_server. We use subprocess + a side-effect stub to
    confirm the dispatch without actually running stdio."""
    persona = _seed_persona(tmp_path)

    # Use subprocess so we exercise the real argparse path. The MCP server
    # would normally wait on stdio_server(): closing stdin below ends it.
    proc = subprocess.Popen(
        [sys.executable, "-m", "brain.mcp_server", "--persona-dir", str(persona)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        # Passing empty bytes causes communicate() to close stdin (EOF),
        # which the stdio MCP server detects and exits cleanly.
        # The call returns as soon as the child exits; 60 s is only a hang guard for a loaded host.
        stdout, stderr = proc.communicate(input=b"", timeout=60)
        # Exit code 0 means the entry point parsed args and the server
        # ran cleanly. Non-zero means a crash before stdio_server returned.
        assert proc.returncode == 0, f"Server exited {proc.returncode}.\nstderr:\n{stderr.decode()}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)


def test_main_entry_missing_flag_exits_nonzero() -> None:
    """argparse should reject a call without --persona-dir."""
    proc = subprocess.run(
        [sys.executable, "-m", "brain.mcp_server"],
        capture_output=True,
        text=True,
        timeout=60,  # a hang guard: argparse exits at once
    )
    assert proc.returncode != 0
    assert "--persona-dir" in proc.stderr


def test_a_tool_call_with_half_an_emoji_is_answered_and_arrives_readable(tmp_path: Path, monkeypatch) -> None:
    """#1016: the library drops a message whose text holds half an emoji, so the call was never answered."""
    import json
    import os
    from types import SimpleNamespace

    from brain.mcp_server import run_server

    seen: list[str] = []

    def _echo_tool(server, **_kwargs):
        @server.call_tool(validate_input=False)
        async def _call(_name: str, arguments: dict):
            seen.append(arguments["content"])
            return []

    texts = ["the harbour \ud83d at dusk", "a whole one \U0001f30a", "typed out: \\ud83d", "plain"]
    client = {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
    messages = [
        {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": client},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        *(
            {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": "add_memory", "arguments": {"content": text}}}
            for i, text in enumerate(texts, start=1)
        ),
    ]
    stdin_read, stdin_write = os.pipe()
    stdout_read, stdout_write = os.pipe()
    with (
        open(stdin_read, "rb") as server_in, open(stdin_write, "wb") as client_out,
        open(stdout_read, "rb") as client_in, open(stdout_write, "wb") as server_out,
    ):
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=server_in))
        monkeypatch.setattr(sys, "stdout", SimpleNamespace(buffer=server_out))
        monkeypatch.setattr("brain.mcp_server.register_tools", _echo_tool)
        persona = _seed_persona(tmp_path)

        def _serve() -> None:
            try:
                run_server(persona)
            finally:
                server_out.close()  # a server that dies ends the reading below instead of leaving it waiting

        server = threading.Thread(target=_serve)
        server.start()
        client_out.write(b"".join(json.dumps(m).encode() + b"\n" for m in messages))
        client_out.flush()
        waiting = set(range(len(texts) + 1))
        while waiting:
            line = client_in.readline()
            answer = json.loads(line) if line else {"method": "the server is gone"}
            if "method" in answer:  # the library's notice of a message it dropped: that call gets no answer
                break
            waiting.discard(answer["id"])
        client_out.close()
        server.join(10)
    assert waiting == set(), f"no answer to {waiting}"
    assert sorted(seen) == sorted(["the harbour ? at dusk", *texts[1:]])
