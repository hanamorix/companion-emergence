"""#301: a reply the client stopped listening to keeps its conversation busy until it has ended.

A real bridge on a real socket: only there does sending to a client that left fail. Without the wait, a second turn, a
snapshot or a close runs between the message's row and the reply's.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import uvicorn
import websockets

from brain.bridge import server
from brain.bridge.chat import ChatResponse
from brain.bridge.provider import FakeProvider, ProviderError
from brain.chat.session import create_session, reset_registry
from brain.ingest.buffer import read_session

_WAIT = 20.0


class _Held(FakeProvider):
    """Every reply waits until the test lets it go; notes what each memory extraction was given."""

    def __init__(self) -> None:
        self.calls: list[threading.Event] = []
        self.extractions: list[str] = []
        self.fail = False

    def chat(self, messages, *, tools=None, options=None) -> ChatResponse:
        asked = [m.content_text() for m in messages if m.role == "user"][-1]
        self.calls.append(gate := threading.Event())
        assert gate.wait(2 * _WAIT)  # longer than any test waits, so a reply never ends by itself before a test gives up
        if self.fail:
            raise ProviderError("claude_cli_error", "login expired")
        return ChatResponse(content=f"answer to {asked}", tool_calls=[])

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        self.extractions.append(prompt)
        return "[]"


class _Bridge:
    def __init__(self, persona: Path, web: uvicorn.Server, app) -> None:
        self.persona, self.web, self.app = persona, web, app
        self.port = web.servers[0].sockets[0].getsockname()[1]
        self.provider = _Held()
        app.state.bridge.provider = self.provider
        self.session_id = create_session("nell").session_id

    def rows(self) -> list[tuple[str, str]]:
        return [(r["speaker"], r["text"]) for r in read_session(self.persona, self.session_id)]

    def busy(self) -> bool:
        return self.app.state.bridge.in_flight_locks[self.session_id].locked()

    async def send(self, text: str):
        """The socket and the first frame's type, or its error code."""
        # max_queue=None: the tests read one frame only, and a client with more than 16 unread stops reading, so it doesn't
        # answer the bridge's close and the conversation stays busy for 10 to 20 seconds (#1018).
        url = f"ws://127.0.0.1:{self.port}/stream/{self.session_id}"
        ws = await websockets.connect(url, origin="null", proxy=None, max_queue=None)
        with contextlib.suppress(websockets.ConnectionClosed):  # a busy conversation is refused before it reads anything
            await ws.send(json.dumps({"message": text}))
        first = json.loads(await ws.recv())
        return ws, first.get("code") or first["type"]

    async def send_and_stop(self, text: str) -> None:
        ws, first = await self.send(text)
        assert first == "started"
        await _until(lambda: self.provider.calls)
        await ws.close()
        await asyncio.sleep(0.5)  # several keepalive frames to a client that left

    async def post(self, route: str) -> httpx.Response:
        async with httpx.AsyncClient(timeout=_WAIT, trust_env=False) as client:
            return await client.post(f"http://127.0.0.1:{self.port}/sessions/{route}", json={"session_id": self.session_id})


async def _until(ready) -> None:
    end = time.monotonic() + _WAIT
    while not ready():
        assert time.monotonic() < end, "waited too long"
        await asyncio.sleep(0.02)


@pytest.fixture()
def bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Bridge]:
    monkeypatch.setattr(server, "_stream_keepalive_seconds", lambda: 0.05)
    reset_registry()
    persona = tmp_path / "personas" / "nell"
    persona.mkdir(parents=True)
    (persona / "persona_config.json").write_text(json.dumps({"provider": "fake", "searcher": "noop"}), encoding="utf-8")
    (persona / "voice.md").write_text("# Nell\n", encoding="utf-8")
    app = server.build_app(persona, client_origin="tests", background_threads=False)
    web = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=web.run, daemon=True)
    thread.start()
    end = time.monotonic() + _WAIT
    while not web.started:
        assert time.monotonic() < end, "the bridge did not start"
        time.sleep(0.02)
    running = _Bridge(persona, web, app)
    try:
        yield running
    finally:
        for gate in running.provider.calls:
            gate.set()
        web.should_exit = True
        thread.join(_WAIT)
        reset_registry()
        assert not thread.is_alive()


def test_a_message_sent_before_the_stopped_reply_ended_is_refused(bridge: _Bridge) -> None:
    async def scenario() -> None:
        await bridge.send_and_stop("shall we go?")
        ws, first = await bridge.send("what about dinner?")
        assert first == "session_busy"
        await ws.close()
        bridge.provider.calls[0].set()
        await _until(lambda: not bridge.busy())
        ws, first = await bridge.send("what about dinner?")
        assert first == "started"
        await _until(lambda: len(bridge.provider.calls) == 2)
        bridge.provider.calls[1].set()
        await _until(lambda: len(bridge.rows()) == 4)
        await ws.close()

    asyncio.run(scenario())
    assert bridge.rows() == [
        ("user", "shall we go?"), ("assistant", "answer to shall we go?"),
        ("user", "what about dinner?"), ("assistant", "answer to what about dinner?"),
    ]


@pytest.mark.parametrize("route", ["snapshot", "close"])
def test_memories_are_taken_from_the_message_together_with_its_reply(
    bridge: _Bridge, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    """Closing the window stops the reply and asks for a snapshot at once."""
    monkeypatch.setattr(server, "build_tier_provider", lambda *_args, **_kwargs: bridge.provider)

    async def scenario() -> httpx.Response:
        await bridge.send_and_stop("I planted tulips")
        request = asyncio.create_task(bridge.post(route))
        await asyncio.sleep(0.5)
        assert bridge.provider.extractions == [] and not request.done()
        bridge.provider.calls[0].set()
        return await request

    response = asyncio.run(scenario())
    assert response.status_code == 200
    (extraction,) = bridge.provider.extractions
    assert "I planted tulips" in extraction and "answer to I planted tulips" in extraction
    if route == "close":
        assert not (bridge.persona / "active_conversations" / f"{bridge.session_id}.jsonl").exists()


def test_a_reply_that_fails_after_the_client_left_frees_the_conversation(bridge: _Bridge, caplog) -> None:
    async def scenario() -> None:
        await bridge.send_and_stop("hello")
        bridge.provider.fail = True
        bridge.provider.calls[0].set()
        await _until(lambda: not bridge.busy())

    with caplog.at_level(logging.ERROR):
        asyncio.run(scenario())
    assert bridge.rows() == [("user", "hello")]
    assert any("login expired" in str(r.exc_info) for r in caplog.records if r.name == server.logger.name)


def test_an_unanswered_message_is_remembered_and_its_resend_is_remembered_with_the_reply(bridge: _Bridge) -> None:
    async def scenario() -> None:
        bridge.provider.fail = True
        ws, first = await bridge.send("I planted tulips")
        await _until(lambda: bridge.provider.calls)
        bridge.provider.calls[0].set()
        await _until(lambda: not bridge.busy())
        await ws.close()
        assert (await bridge.post("snapshot")).status_code == 200
        await asyncio.sleep(1.1)  # stored times have whole seconds, and the pass has read up to the first line's
        bridge.provider.fail = False
        ws, first = await bridge.send("I planted tulips")
        assert first == "started"
        await _until(lambda: len(bridge.provider.calls) == 2)
        bridge.provider.calls[1].set()
        await _until(lambda: not bridge.busy())
        await ws.close()
        assert (await bridge.post("snapshot")).status_code == 200

    asyncio.run(scenario())
    assert [speaker for speaker, _ in bridge.rows()] == ["user", "user", "assistant"]
    alone, answered = bridge.provider.extractions
    assert "I planted tulips" in alone and "answer to" not in alone
    assert "I planted tulips" in answered and "answer to I planted tulips" in answered


def test_a_stopping_bridge_waits_for_a_stopped_reply_only_as_long_as_its_grace_time(bridge: _Bridge) -> None:
    bridge.web.config.timeout_graceful_shutdown = 1

    async def scenario() -> None:
        await bridge.send_and_stop("hello")
        assert bridge.busy()
        bridge.web.should_exit = True
        await _until(lambda: not bridge.busy())

    asyncio.run(scenario())
    assert not bridge.provider.calls[0].is_set(), "the reply was still being written"
