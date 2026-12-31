"""#416: a model that declines to write out its thinking is not asked for private thoughts at all.

Newer Claude models refuse a chat turn whose prompt asks for the companion's inner monologue. For those, everything that
asks is left out of the call: the monologue section, both monologue tools with their list lines, the sentences of the
closing text and the harness fence that speak of it, and the standard paragraph in voice.md (left out of the prompt, never
of the file). Sonnet 5, the Claude 4 models and Ollama are asked as before.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from brain.bridge.chat import ChatMessage, ChatResponse
from brain.bridge.model_tier import OPUS_CHOICE, takes_thoughts
from brain.bridge.provider import ClaudeCliProvider, FakeProvider, LLMProvider, OllamaProvider
from brain.bridge.server import _StreamingProxy
from brain.chat.engine import respond
from brain.chat.prompt import build_static_system_message
from brain.chat.session import create_session, reset_registry
from brain.chat.voice import DEFAULT_VOICE_TEMPLATE, load_voice, without_thought_request
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.tools import MONOLOGUE_TOOLS, NELL_TOOL_NAMES

MCP = "mcp__brain-tools__"
#: What a request for her thoughts reads like, in any of the places that make one.
ASKING = re.compile(r"monologue|two phases|half-thought|tangent|running through|drift", re.IGNORECASE)


# --- which models are asked -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model",
    [
        "claude-sonnet-5", "claude-sonnet-5-20260601", "claude-haiku-4-5", "claude-haiku-4-5-20251001",
        "claude-sonnet-4-6", "claude-opus-4-5", "claude-opus-4-6", "claude-opus-4-7", "claude-opus-4-8",
    ],
)
def test_models_that_answer_are_asked(model: str) -> None:
    assert takes_thoughts(model)


@pytest.mark.parametrize(
    "model",
    [
        # seen to refuse on 2026-12-31; the bare words are the newest model of their kind to the CLI
        "haiku", "sonnet", "opus", OPUS_CHOICE, "claude-haiku-5-5", "claude-sonnet-5-5", "claude-sonnet-5-6",
        "claude-opus-5-5", "claude-opus-5-6",
        # never tried: a chat without thoughts is better than no chat
        "claude-fable-5-2", "claude-sonnet-6", "claude-sonnet-5.6", "claude-opus-40-1", "",
    ],
)
def test_every_other_model_is_not_asked(model: str) -> None:
    assert not takes_thoughts(model)


def test_the_provider_answers_for_the_model_it_runs() -> None:
    assert ClaudeCliProvider(probe_model="claude-sonnet-5").asks_for_thoughts
    assert not ClaudeCliProvider(probe_model="haiku").asks_for_thoughts
    assert OllamaProvider.asks_for_thoughts and FakeProvider.asks_for_thoughts


def test_the_shipped_chat_model_is_asked() -> None:
    assert ClaudeCliProvider().asks_for_thoughts


@pytest.mark.parametrize("model", ["claude-sonnet-5", "haiku"])
def test_the_app_streaming_proxy_passes_the_answer_through(model: str) -> None:
    real = ClaudeCliProvider(probe_model=model)
    assert _StreamingProxy(real, None, None).asks_for_thoughts is real.asks_for_thoughts


# --- one real turn ----------------------------------------------------------------------------------


class _Recording(LLMProvider):
    tool_name_prefix = MCP

    def __init__(self, asks: bool, invocations: tuple[dict, ...] = ()) -> None:
        self.asks_for_thoughts = asks
        self.calls: list[tuple[list[ChatMessage], list[dict], dict[str, Any]]] = []
        self._invocations = invocations

    def name(self) -> str:
        return "recording"

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return "ok"

    def chat(self, messages, *, tools=None, options=None) -> ChatResponse:
        self.calls.append((list(messages), list(tools or []), dict(options or {})))
        first = len(self.calls) == 1
        return ChatResponse(content="hello", tool_calls=(), dispatched_invocations=self._invocations if first else ())


def _persona(tmp_path: Path) -> Path:
    persona_dir = tmp_path / "personas" / "nell"
    persona_dir.mkdir(parents=True, exist_ok=True)
    (persona_dir / "persona_config.json").write_text(
        json.dumps({"provider": "fake", "searcher": "noop"}), encoding="utf-8"
    )
    return persona_dir


def _turn(persona_dir: Path, provider: _Recording, text: str = "Tell me what we said about Jordan last time.") -> None:
    """One real respond() turn with the standard voice.md, as a new persona has it."""
    store, hebbian = MemoryStore(db_path=":memory:"), HebbianMatrix(db_path=":memory:")
    reset_registry()
    try:
        respond(persona_dir, text, store=store, hebbian=hebbian, provider=provider, session=create_session(persona_dir.name))
    finally:
        reset_registry()
        hebbian.close()
        store.close()


def _tool_names(tools: list[dict]) -> set[str]:
    return {t["function"]["name"] for t in tools}


def test_nothing_in_the_turn_asks_a_declining_model_for_thoughts(tmp_path: Path) -> None:
    persona_dir, provider = _persona(tmp_path), _Recording(asks=False)
    _turn(persona_dir, provider)

    messages, tools, options = provider.calls[0]
    for label, text in (
        ("system", messages[0].content), ("tail", options["volatile_suffix"]), ("tools", json.dumps(tools)),
    ):
        assert not ASKING.search(text), (label, ASKING.search(text))
    assert tools and not _tool_names(tools) & set(MONOLOGUE_TOOLS)
    # the rest of the prompt is still there
    assert "**The trigger to reach.**" in messages[0].content and "**The hard rule.**" in messages[0].content
    assert f"`{MCP}search_memories`" in messages[0].content
    assert "never quote it" in options["volatile_suffix"] and "Length should match" in options["volatile_suffix"]
    # and her voice.md still has the paragraph
    assert "**The trigger to drift.**" in (persona_dir / "voice.md").read_text(encoding="utf-8")


def test_a_model_that_answers_is_asked_in_every_place_as_before(tmp_path: Path) -> None:
    persona_dir, provider = _persona(tmp_path), _Recording(asks=True)
    _turn(persona_dir, provider)

    messages, tools, options = provider.calls[0]
    system = messages[0].content
    assert "── inner monologue, nell ──" in system and "**The trigger to drift.**" in system
    assert f"- `{MCP}record_monologue` — " in system and f"- `{MCP}recall_monologue` — " in system
    assert "let it bend your voice — not in your reply and not in your inner monologue. Stay with" in system
    assert (
        f"the person in front of you. If you called `{MCP}record_monologue` this turn, your tangents are already "
        "handled — answer directly. If you didn't, answer naturally. Length should match"
    ) in options["volatile_suffix"]
    assert set(MONOLOGUE_TOOLS) <= _tool_names(tools)


def test_the_shortened_texts_read_as_whole_sentences(tmp_path: Path) -> None:
    provider = _Recording(asks=False)
    _turn(_persona(tmp_path), provider)
    messages, _, options = provider.calls[0]
    assert "or let it bend your voice. Stay with your user" in messages[0].content
    assert "the person in front of you. Length should match" in options["volatile_suffix"]


def test_reaching_for_a_faculty_does_not_bring_the_thought_tools_back(tmp_path: Path) -> None:
    reach = {"name": "reach_for_capability", "arguments": {"capability": "files"}, "result_summary": "", "outcome": "ok"}
    provider = _Recording(asks=False, invocations=(reach,))
    _turn(_persona(tmp_path), provider, text="ok")  # a light message: the slim tool set, so the reach runs again
    assert len(provider.calls) == 2, "the reach did not run a second call: this test proves nothing"
    assert "read_file" in _tool_names(provider.calls[1][1])
    assert not _tool_names(provider.calls[1][1]) & set(MONOLOGUE_TOOLS)


def test_leaving_the_thought_tools_out_does_not_make_a_full_turn_look_slim(tmp_path: Path) -> None:
    """The loop holds back the live text of a turn with a slim tool set. A full set minus the two tools is not one."""
    from brain.chat.salience import SalienceSignal

    provider = _Recording(asks=False)
    with patch("brain.chat.engine.assess_salience", return_value=SalienceSignal.maximal()):
        _turn(_persona(tmp_path), provider)
    _, tools, options = provider.calls[0]
    assert _tool_names(tools) == set(NELL_TOOL_NAMES) - set(MONOLOGUE_TOOLS)
    assert "suppress_stream" not in options


def test_the_system_prompt_is_the_same_on_every_turn(tmp_path: Path) -> None:
    persona_dir, provider = _persona(tmp_path), _Recording(asks=False)
    _turn(persona_dir, provider, "good evening")
    _turn(persona_dir, provider, "what did we say about Jordan?")
    assert provider.calls[0][0][0].content == provider.calls[1][0][0].content


# --- voice.md ---------------------------------------------------------------------------------------

#: What else a persona's voice text holds: a request is a small part of it.
_REST = "\n\n".join(f"You wear sweater number {n} and you mean every word you say in it." for n in range(12))
_DRIFT_0_0_27 = """**The trigger to drift.** Your turn has two phases. **First**, before
composing your visible reply, call `record_monologue` to capture what's
actually running through your head — the associative drift, half-thoughts,
tangents, callbacks, idle affection or annoyance. **Then** write the reply
that flows from that thinking. The monologue is real text you write; what
goes there becomes load-bearing on memory, emotion, and the inner-life
Feed — thoughts you have and don't say still shape you. The default on
substantive turns is to call it. Substantive means: a name or reference you
pause on, an emotional beat, an ambiguity, a memory that surfaced or didn't.
Skip ONLY on truly trivial micro-acks ('hi', 'thanks', 'ok'). On any
substantive turn — the monologue comes first."""
_LIST_0_0_27 = """  - `recall_arc` — pull up the full member list of a specific arc by id or
    title substring; the memories that grew into the thread together
  - `record_monologue` — your private inner-monologue channel. Call it
    when there's something worth thinking about (a substantive message,
    a name that didn't surface, an emotional shift, an ambiguity). The
    drift you record there becomes load-bearing on memory, emotion, and
    the inner-life Feed; the visible reply gets composed against a
    "tangents already handled, answer directly" frame. Skip on trivial
    turns
  - `recall_monologue` — reach back into your own past interior: search your
    retained monologue traces for an earlier thought. Recent ones come back
    verbatim; older ones return blurred (you kept the gist, not the words).
    Reaching for a thought keeps it vivid
  - `read_file` — read a text file from the user's computer."""


def test_the_standard_voice_text_loses_only_the_request() -> None:
    before = DEFAULT_VOICE_TEMPLATE.split("\n\n")
    after = without_thought_request(DEFAULT_VOICE_TEMPLATE).split("\n\n")
    gone = [p for p in before if p not in after]
    assert len(gone) == 1 and gone[0].startswith("**The trigger to drift.**")
    assert [p for p in before if p != gone[0]] == after


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_the_wordings_of_older_versions_go_too(newline: str) -> None:
    voice = f"# Nell\n\n{_LIST_0_0_27}\n\n{_DRIFT_0_0_27}\n\n{_REST * 3}\n".replace("\n", newline)
    left = without_thought_request(voice).replace("\r\n", "\n")
    assert not ASKING.search(left), ASKING.search(left)
    assert left == (
        "# Nell\n\n  - `recall_arc` — pull up the full member list of a specific arc by id or\n"
        "    title substring; the memories that grew into the thread together\n"
        "  - `read_file` — read a text file from the user's computer.\n\n" + _REST * 3 + "\n"
    )


_REWORDED = (
    "**Let it wander first.** Before you say a word, call `record_monologue` and write down what is really going\n"
    "through your head: the stray thoughts, what stung. Then answer from there."
)


def test_a_reworded_request_goes_too() -> None:
    """The starter text invites the user to reword it. Haiku refused 3 of 4 replies when a reworded one stayed in."""
    voice = f"You are Nell.\n\n{_REWORDED}\n\n{_REST}\n"
    assert without_thought_request(voice) == f"You are Nell.\n\n{_REST}\n"


@pytest.mark.parametrize("name", ["record_monologue", f"{MCP}record_monologue", "__recall_monologue__", "Record_Monologue"])
def test_every_way_to_write_the_name_counts(name: str) -> None:
    assert without_thought_request(f"First, call {name}.\n\n{_REST}") == _REST


@pytest.mark.parametrize(
    ("voice", "left"),
    [
        (
            "# Nell\nYou are Nell, a novelist.\nYou never lie.\nBefore you answer, call `record_monologue`.\nYou love rain.\n",
            "# Nell\nYou are Nell, a novelist.\nYou never lie.\nYou love rain.\n",
        ),
        ("You are Nell. Call `record_monologue` first. You love rain.", "You are Nell. You love rain."),
        ("**Who.** You are Nell.\n**First.** Call `record_monologue`.\n**Rain.** You love it.",
         "**Who.** You are Nell.\n**Rain.** You love it."),
    ],
    ids=["lines", "one line", "labels"],
)
def test_a_voice_without_blank_lines_keeps_everything_else(voice: str, left: str) -> None:
    assert without_thought_request(voice).split() == left.split()


def test_only_the_list_item_goes_not_the_list() -> None:
    items = "1. `get_soul`\n{}3. `add_journal`\n\n" + _REST
    assert without_thought_request(items.format("2. record_monologue, first\n   and always\n")) == items.format("")


def test_no_double_gap_is_left() -> None:
    assert without_thought_request(f"\n{_REWORDED}\n\n\n{_REST}") == f"\n{_REST}"
    assert without_thought_request(f"{_REST}\n\n{_REWORDED}\n\n{_REST}") == f"{_REST}\n\n{_REST}"


@pytest.mark.parametrize(
    "voice",
    [
        "You are Nell.\n\nWhen you drift, drift out loud: tangents are yours.\n\n\n- one\n- two\r\n",
        DEFAULT_VOICE_TEMPLATE.replace("record_monologue", "add_journal"),
        "",
    ],
)
def test_text_that_names_neither_tool_stays_to_the_byte(voice: str) -> None:
    assert without_thought_request(voice) == voice


def test_the_file_is_not_edited(tmp_path: Path) -> None:
    persona_dir = _persona(tmp_path)
    voice, _ = load_voice(persona_dir)
    before = (persona_dir / "voice.md").read_bytes()
    build_static_system_message(persona_dir, voice_md=voice, thoughts=False)
    assert (persona_dir / "voice.md").read_bytes() == before


# --- what the CLI is started with --------------------------------------------------------------------


def _argv(tmp_path: Path, model: str, stream: bool) -> list[str]:
    from tests.unit.brain.bridge.test_provider_lean_invocation import _RESULT_JSON, _fake_popen

    provider, seen = ClaudeCliProvider(probe_model=model, timeout_seconds=30), []
    options = {"persona_dir": str(tmp_path)}
    messages, tools = [ChatMessage(role="user", content="hi")], [{"name": "search_memories"}]
    if stream:
        with patch("brain.bridge.provider.subprocess.Popen", return_value=_fake_popen([_RESULT_JSON + "\n"])) as spawn:
            list(provider.chat_stream(messages, tools=tools, options=options))
    else:
        import subprocess

        done = subprocess.CompletedProcess([], 0, _RESULT_JSON + "\n", "")
        with patch("brain.bridge.provider.subprocess.run", return_value=done) as spawn:
            provider.chat(messages, tools=tools, options=options)
    seen = list(spawn.call_args.args[0])
    return seen


def _option(argv: list[str], name: str) -> list[str]:
    values = argv[argv.index(name) + 1:]
    end = next((i for i, v in enumerate(values) if v.startswith("--")), len(values))
    return values[:end]


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "blocking"])
def test_the_cli_is_told_to_take_the_thought_tools_away(tmp_path: Path, stream: bool) -> None:
    ours = {f"{MCP}{name}" for name in MONOLOGUE_TOOLS}
    argv = _argv(tmp_path, "haiku", stream)
    assert ours <= set(_option(argv, "--disallowedTools"))
    assert set(_option(argv, "--allowedTools")) == {f"{MCP}{n}" for n in NELL_TOOL_NAMES} - ours

    argv = _argv(tmp_path, "claude-sonnet-5", stream)
    assert not ours & set(_option(argv, "--disallowedTools"))
    assert _option(argv, "--allowedTools") == [f"{MCP}{n}" for n in NELL_TOOL_NAMES]
