"""#381: a reply that carries a piece of the prompt's own scaffolding is counted when its turn is stored.

One row per kind in the parse-failure log, without the reply's text; ``/health`` reads the counts per site. The reply itself is
never changed (#227; ``tests/unit/brain/chat/test_respond_raw_reply.py`` pins that).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from brain.bridge.chat import ChatMessage, ChatResponse, StreamDone, TextDelta
from brain.bridge.provider import ClaudeCliProvider, OllamaProvider, _claude_context_lines
from brain.bridge.server import build_app
from brain.chat.engine import respond
from brain.health.parse_failures import PARSE_FAILURE_LOG, count_recent
from brain.ingest.buffer import read_session

_TS = "2026-09-07T21:21:30-04:00"
_WRAPPER = f'", "ts": "{_TS}"}}'


def _history_line(role: str, text: str) -> str:
    """One line as her prompt really shows it, so a change of that format fails these tests."""
    (line,) = _claude_context_lines([ChatMessage(role=role, content=text, ts=_TS)], user_name="Robin")
    return line


class _Provider:
    """Answers with one reply; with ``stream=True`` it speaks the streaming protocol the CLI provider does."""

    tool_name_prefix = ""

    def __init__(self, reply: str, *, stream: bool = False) -> None:
        self._reply = reply
        if stream:
            self.chat_stream = self._chat_stream

    def name(self) -> str:
        return "fake"

    def healthy(self) -> bool:
        return True

    def generate(self, prompt, *, system=None):
        return "[]"

    def chat(self, messages, *, tools=None, options=None):
        return ChatResponse(content=self._reply)

    def _chat_stream(self, messages, *, tools=None, options=None):
        yield TextDelta(text=self._reply)
        yield StreamDone(content=self._reply)


def _kinds(persona_dir: Path) -> dict[str, int]:
    prefix = "reply_leak:"
    return {site.removeprefix(prefix): n for site, n in count_recent(persona_dir).items() if site.startswith(prefix)}


def _respond(persona_dir: Path, store, hebbian, provider, message: str = "how did it go?"):
    config = {"provider": "fake", "searcher": "noop", "user_name": "Robin"}
    (persona_dir / "persona_config.json").write_text(json.dumps(config), encoding="utf-8")
    return respond(persona_dir, message, store=store, hebbian=hebbian, provider=provider, voice_md_override="# Nell")


@pytest.mark.parametrize(
    "reply,kinds",
    [
        ("hi there\n</s>", {"eos_tail"}),
        (f"ok{_WRAPPER}", {"json_wrapper_tail"}),
        (f'ok", "ts": "{_TS}"', {"json_wrapper_tail"}),
        (f"fine.{_WRAPPER}\n</s>", {"json_wrapper_tail", "eos_tail"}),
        ("fine.\nUser: and then?\nAssistant: then this.", {"role_label_line"}),
        ("Assistant: fine.", {"role_label_line"}),
        (_history_line("assistant", "fine."), {"history_echo"}),
        ("fine.\n" + _history_line("user", "and then?"), {"history_echo"}),
        ("```\ncode\n```\nthat is all</s>", {"eos_tail"}),
    ],
)
def test_a_reply_with_leaked_scaffold_is_counted_per_kind(persona_dir, store, hebbian, reply, kinds) -> None:
    result = _respond(persona_dir, store, hebbian, _Provider(reply))
    assert result.content == reply
    assert _kinds(persona_dir) == dict.fromkeys(kinds, 1)


@pytest.mark.no_base_failure(reason="a reply that only looks like scaffold must stay uncounted; the old code counts nothing")
def test_a_reply_that_only_looks_like_scaffold_is_not_counted(persona_dir, store, hebbian) -> None:
    quoted = f'the log says ok{_WRAPPER}\nUser: hello\n{_TS[:19]} Robin: hello'
    replies = {
        "plain": "it went well.",
        "dialogue": "Mara: you came back.\nTom: I said I would.\nyou: nothing to say?",
        "fenced transcript": f"like so:\n```\nUser: hi\n{_TS[:19]} Robin: hi\n</s>\n```",
        "fence before a tail word": "never print </s>\n```\ncode\n```",
        "tilde fence": "~~~text\nAssistant: hi\n~~~\ndone",
        "block quote": "> User: hi\n> Assistant: hello\nthat was all.",
        "the token in a sentence": "the model ends with `</s>`, which I never see.",
        "struck-out html": "<s>monday</s> tuesday, <s>maybe</s>",
        "json example": f'a row looks like {{"text": "hi", "ts": "{_TS}"}}',
        "json example over lines": f'{{\n  "text": "hi",\n  "ts": "{_TS}"\n}}',
        "log line": f"{_TS[:19]} ERROR: disk full",
        "a date in prose": f"it was {_TS[:19]} Robin: you laughed.",
        "the word user": "User accounts are fine. the user: you.",
        "the person's own lines": quoted.split("\n", 1)[1],
        "the person's own tail": quoted.split("\n", 1)[0],
    }
    counted = {}
    for name, reply in replies.items():
        _respond(persona_dir, store, hebbian, _Provider(reply), message=f"what is this?\n{quoted}")
        if _kinds(persona_dir):
            counted[name] = _kinds(persona_dir)
            (persona_dir / PARSE_FAILURE_LOG).unlink()
    assert counted == {}


def test_a_stop_token_the_person_wrote_themselves_is_not_counted(persona_dir, store, hebbian) -> None:
    """The same reply counts after a message without the token, and not after one that has it."""
    reply = _Provider("it ends in </s>")
    _respond(persona_dir, store, hebbian, reply, message="what does </s> mean at the end?")
    assert _kinds(persona_dir) == {}
    _respond(persona_dir, store, hebbian, reply, message="how does a reply end?")
    assert _kinds(persona_dir) == {"eos_tail": 1}


@pytest.mark.parametrize("path", ["stream", "chat"])
def test_health_counts_a_leak_on_both_reply_routes(persona_dir: Path, monkeypatch, path: str) -> None:
    """``WS /stream`` and ``POST /chat``: the stored reply keeps the leak and ``/health`` counts it."""
    import brain.bridge.provider as provider_module

    monkeypatch.setenv("NELL_STREAM_CHUNK_DELAY_MS", "0")
    reply = "SECRET-REPLY\n</s>"
    monkeypatch.setattr(provider_module, "get_provider", lambda _n, **_k: _Provider(reply, stream=path == "stream"))
    with TestClient(build_app(persona_dir=persona_dir, client_origin="tests")) as c:
        sid = c.post("/session/new", json={"client": "tests"}).json()["session_id"]
        if path == "chat":
            assert c.post("/chat", json={"session_id": sid, "message": "hi"}).status_code == 200
        else:
            with c.websocket_connect(f"/stream/{sid}") as ws:
                ws.send_json({"message": "hi"})
                while ws.receive_json()["type"] != "done":
                    pass
        assert c.get("/health").json()["parse_failures_24h"] == {"reply_leak:eos_tail": 1}
    assert [t["text"] for t in read_session(persona_dir, sid) if t["speaker"] == "assistant"] == [reply]
    row = (persona_dir / PARSE_FAILURE_LOG).read_text(encoding="utf-8")
    assert json.loads(row)["raw_len"] == len(reply) and "SECRET" not in row


@pytest.mark.parametrize("provider", ["claude", "ollama"])
def test_a_role_label_the_provider_already_cut_is_counted(persona_dir, store, hebbian, monkeypatch, provider) -> None:
    """The blocking ``chat()`` cuts a reply at a role-label line, so only the uncut text shows that it leaked."""
    raw = "fine.\nUser: and then?"
    if provider == "claude":
        done = (SimpleNamespace(stdout="", returncode=0), {"type": "result", "result": raw})
        monkeypatch.setattr(ClaudeCliProvider, "_run_blocking_cli", lambda *_a: done)
        real = ClaudeCliProvider()
    else:
        import httpx

        answer = httpx.Response(200, json={"message": {"content": raw}}, request=httpx.Request("POST", "http://x"))
        monkeypatch.setattr(httpx, "post", lambda *_a, **_k: answer)
        real = OllamaProvider()
    assert _respond(persona_dir, store, hebbian, real).content == "fine."
    assert _kinds(persona_dir) == {"role_label_line": 1}
    assert json.loads((persona_dir / PARSE_FAILURE_LOG).read_text(encoding="utf-8"))["raw_len"] == len(raw)
    # the call without tools (the tool loop's forced last pass) goes another way through the CLI provider
    assert real.chat([ChatMessage(role="user", content="hi")]).uncut_content == raw


def test_a_failing_classifier_never_costs_the_turn(persona_dir, store, hebbian, monkeypatch, caplog) -> None:
    from brain.chat import reply_leaks

    def boom(*_a, **_k):
        raise RuntimeError(f"classifier broke on {_a[1]}")

    monkeypatch.setattr(reply_leaks, "leak_kinds", boom)
    result = _respond(persona_dir, store, hebbian, _Provider("fine.</s>"))
    assert result.content == "fine.</s>" and result.metadata["persistence_ok"] is True
    assert "scaffold" in caplog.text and "in boom" in caplog.text
    assert "fine." not in caplog.text  # an error can quote what it failed on; the reply is private text (#428)
    # `/health` counts it, so a check that is broken does not look like one that finds nothing (#956)
    assert _kinds(persona_dir) == {"check_failed": 1}
    assert "fine." not in (persona_dir / PARSE_FAILURE_LOG).read_text(encoding="utf-8")


def test_the_log_line_does_not_say_the_reply_failed_to_parse(persona_dir, store, hebbian, caplog) -> None:
    _respond(persona_dir, store, hebbian, _Provider("fine.</s>"))
    (line,) = [r.getMessage() for r in caplog.records if "reply_leak:eos_tail" in r.getMessage()]
    assert "did not parse" not in line and "scaffold" in line


def test_classifying_a_very_long_reply_is_cheap(persona_dir: Path) -> None:
    """CPU time on shapes that would make a backtracking pattern or a repeated copy quadratic."""
    from brain.chat.reply_leaks import leak_kinds

    n = 200_000
    start = time.process_time()
    for reply in (" " * n + "x", "</s>" * (n // 4), '"ts": ' * (n // 6), "2026-09-07T21:21:30 " * (n // 20), "\n" * n, "User: hi\n" * (n // 9)):
        leak_kinds(persona_dir, reply, user_text="")
    assert time.process_time() - start < 1.0
