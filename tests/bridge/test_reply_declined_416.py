"""#416: when Claude's safety check stops a reply, the window says so and what helps. Real provider and routes; only the
subprocess is faked, with the scrubbed frames of claude 2.1.358 (tests/bridge/fixtures)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from brain.bridge import model_error, provider_auth, refusal
from brain.bridge import server as server_mod
from brain.bridge.chat import ChatMessage
from brain.bridge.provider import ClaudeCliProvider, ProviderError
from tests.bridge.test_model_unavailable_surface import _client, _FakePopen, _proc

FRAMES = [
    json.loads(line)
    for line in (Path(__file__).parent / "fixtures" / "cli_2_1_358_refusal_reasoning.ndjson")
    .read_text(encoding="utf-8").splitlines()
]


def _ndjson(category: str | None = "reasoning_extraction") -> list[str]:
    """The recorded frames; with another category, or with none, the words of the error are blanked so that only the
    structured fields can be what is read."""
    frames = copy.deepcopy(FRAMES)
    if category != "reasoning_extraction":
        details = frames[0]["message"]["stop_details"]
        details.pop("category") if category is None else details.update(category=category)
        frames[0]["message"]["content"][0]["text"] = frames[1]["result"] = "API Error: reworded"
    return [json.dumps(f) + "\n" for f in frames]


def _ws_error(persona_dir: Path, monkeypatch, model: str, lines: list[str]) -> dict:
    with _client(persona_dir, monkeypatch, model=model) as c:
        sid = c.post("/session/new", json={}).json()["session_id"]
        with patch("subprocess.Popen", return_value=_FakePopen(lines)), \
             patch("subprocess.run", return_value=_proc(1, "".join(lines))), \
             c.websocket_connect(f"/stream/{sid}") as ws:
            ws.send_json({"message": "hello"})
            while (frame := ws.receive_json()).get("type") not in ("error", "done"):
                pass
    return frame


def test_the_window_names_the_model_and_the_kindled(persona_dir: Path, monkeypatch) -> None:
    from brain.paths import kindled_name

    assert _ws_error(persona_dir, monkeypatch, "haiku", _ndjson()) == {
        "type": "error",
        "code": "reply_declined",
        "model": "haiku",
        "detail": (
            "Claude's safety check stopped this reply. It's not your message: the model Haiku declines the way "
            f"{kindled_name(persona_dir)} is asked to think. Choose Sonnet in the Connection panel, under Model, and send "
            "your message again."
        ),
        "done": True,
    }


def test_sonnet_is_not_advised_to_someone_who_already_uses_it(persona_dir: Path, monkeypatch) -> None:
    detail = _ws_error(persona_dir, monkeypatch, "claude-sonnet-5", _ndjson())["detail"]
    assert "the model Sonnet declines" in detail and "Choose another model in the Connection panel" in detail


def test_a_typed_model_is_named_by_its_id(persona_dir: Path, monkeypatch) -> None:
    detail = _ws_error(persona_dir, monkeypatch, "claude-opus-5-6", _ndjson())["detail"]
    assert "the model claude-opus-5-6 declines" in detail and "Choose Sonnet" in detail


@pytest.mark.parametrize("category", ["cyber", None])
def test_any_other_refusal_does_not_blame_the_way_she_thinks(persona_dir: Path, monkeypatch, category) -> None:
    frame = _ws_error(persona_dir, monkeypatch, "claude-sonnet-5", _ndjson(category))
    assert frame["code"] == "reply_declined"
    assert frame["detail"] == (
        "Claude's safety check stopped this reply. Try other words, or choose another model in the Connection panel, "
        "under Model."
    )


def test_http_chat_keeps_a_code(persona_dir: Path, monkeypatch) -> None:
    lines = _ndjson()
    with _client(persona_dir, monkeypatch, model="haiku") as c:
        sid = c.post("/session/new", json={}).json()["session_id"]
        with patch("subprocess.Popen", return_value=_FakePopen(lines)), \
             patch("subprocess.run", return_value=_proc(1, "".join(lines))):
            r = c.post("/chat", json={"session_id": sid, "message": "hello"})
    assert (r.status_code, r.json()["detail"]) == (502, "reply_declined:haiku")


@pytest.mark.parametrize("tools", [None, [{"name": "search_memories"}]], ids=["text", "tools"])
def test_a_refusal_is_neither_a_rejected_model_nor_an_expired_login(tmp_path: Path, tools) -> None:
    lines = "".join(_ndjson())
    model_error.reset()
    provider_auth.reset()
    with patch("subprocess.run", return_value=_proc(1, lines)), pytest.raises(ProviderError) as err:
        ClaudeCliProvider(probe_model="haiku").chat(
            [ChatMessage(role="user", content="hi")], tools=tools, options={"persona_dir": str(tmp_path)}
        )
    text = str(err.value)
    assert refusal.category(text) == "reasoning_extraction" and refusal.model(text) == "haiku"
    assert not model_error.is_model_rejection(text) and not provider_auth.is_auth_failure(text)
    assert model_error.state() == []


def test_other_failures_keep_their_code() -> None:
    for text in (
        "[claude_cli_exit] exit 1: api_error_status=429; is_error=True; You've hit your limit",
        # her own or the user's words can hold the word; only the provider's token counts
        "[claude_cli_exit] exit 1: is_error=True; stop_reason refusal=",
    ):
        assert refusal.category(text) is None
        assert server_mod._chat_error_code(RuntimeError(text)) == "provider_failed"


@pytest.mark.parametrize(
    ("result", "ends_with"),
    [
        ({"is_error": True, "api_error_status": 429, "stop_reason": None, "result": "limit"}, ("error", "provider_failed")),
        ({"is_error": False, "stop_reason": "end_turn", "result": "good evening"}, ("done", None)),
    ],
    ids=["another failure", "an answer"],
)
def test_the_result_frame_decides_and_the_category_only_labels_it(
    persona_dir: Path, monkeypatch, result: dict, ends_with: tuple
) -> None:
    """The CLI tries a stopped reply once more by itself, so a refusal can be followed by another outcome."""
    frame = _ws_error(persona_dir, monkeypatch, "haiku", [_ndjson()[0], json.dumps({"type": "result", **result}) + "\n"])
    assert (frame["type"], frame.get("code")) == ends_with


@pytest.mark.parametrize(
    ("words", "code"),
    [
        ("Failed to authenticate: OAuth session expired and could not be refreshed", "auth_expired"),
        ("There's an issue with the selected model (claude-sonet-5). It may not exist", "model_unavailable"),
    ],
)
def test_a_login_or_model_problem_is_named_first(words: str, code: str) -> None:
    text = f"[claude_cli_exit] exit 1: refusal=reasoning_extraction; model=haiku; is_error=True; {words}"
    assert server_mod._chat_error_code(RuntimeError(text)) == code
