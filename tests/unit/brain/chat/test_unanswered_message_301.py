"""#301: the user's message is on disk before the model is called, and stays there when the reply fails.

Driven through the real ``respond()`` on a temp persona, with a provider that records what it is given and what the
conversation file holds at that moment.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import brain.chat.engine as engine
from brain.bridge.chat import ChatResponse
from brain.bridge.provider import FakeProvider, ProviderError
from brain.chat import session as sessions
from brain.chat.engine import respond
from brain.chat.rollover import perform_rollover
from brain.chat.session import create_session, get_or_hydrate_session, reset_registry
from brain.file_store import save_file_bytes
from brain.ingest.buffer import extract_lock_path, ingest_turn, read_session, write_cursor
from brain.initiate import presence_state
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import MemoryStore
from brain.utils.file_lock import file_lock


@pytest.fixture(autouse=True)
def _fresh_registry():
    reset_registry()
    yield
    reset_registry()


@pytest.fixture()
def clock(monkeypatch: pytest.MonkeyPatch):
    """Sets the time a message is sent; stored stamps have whole seconds, so two sends in one test may share one."""
    start = datetime.now(UTC).replace(microsecond=0)

    def at(minutes: float) -> str:
        stamp = (start + timedelta(minutes=minutes)).isoformat().replace("+00:00", "Z")
        monkeypatch.setattr(engine, "buffer_now_iso", lambda: stamp)
        return stamp

    return at


@pytest.fixture()
def persona(tmp_path: Path) -> Path:
    folder = tmp_path / "personas" / "nell"
    folder.mkdir(parents=True)
    (folder / "persona_config.json").write_text(json.dumps({"provider": "fake", "searcher": "noop"}), encoding="utf-8")
    return folder


class _Recorder(FakeProvider):
    """Fails the first ``failures`` calls; notes the prompt and the conversation file at every call."""

    def __init__(self, persona: Path, session_id: str, failures: int = 0, during=None) -> None:
        self.persona, self.session_id, self.failures, self.during = persona, session_id, failures, during
        self.prompts: list[list[tuple[str, str, str | None]]] = []
        self.on_disk: list[list[tuple[str, str]]] = []

    def chat(self, messages, *, tools=None, options=None) -> ChatResponse:
        self.prompts.append([(m.role, m.content_text(), m.ts) for m in messages if m.role != "system"])
        self.on_disk.append(_rows(self.persona, self.session_id))
        if self.during is not None:
            self.during()
        if len(self.prompts) <= self.failures:
            raise ProviderError("claude_cli_error", "login expired")
        return ChatResponse(content=f"reply {len(self.prompts)}", tool_calls=[])


class _Summariser(FakeProvider):
    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return "what came before"


def _rows(persona: Path, session_id: str) -> list[tuple[str, str]]:
    return [(r["speaker"], r["text"]) for r in read_session(persona, session_id)]


def _send(persona: Path, session, provider, text: str, **kwargs):
    store, hebbian = MemoryStore(db_path=":memory:"), HebbianMatrix(db_path=":memory:")
    try:
        return respond(
            persona, text, store=store, hebbian=hebbian, provider=provider, session=session, voice_md_override="# Nell",
            **kwargs,
        )
    finally:
        store.close()
        hebbian.close()


def _fail(persona: Path, session, provider, text: str, **kwargs) -> None:
    with pytest.raises(ProviderError, match="login expired"):
        _send(persona, session, provider, text, **kwargs)


def test_the_message_is_on_disk_when_the_model_is_called_and_the_reply_follows_it(persona: Path) -> None:
    session = create_session("nell")
    provider = _Recorder(persona, session.session_id)
    result = _send(persona, session, provider, "I planted tulips")
    assert provider.on_disk == [[("user", "I planted tulips")]]
    assert _rows(persona, session.session_id) == [("user", "I planted tulips"), ("assistant", "reply 1")]
    assert result.metadata["persistence_ok"] is True
    user, reply = read_session(persona, session.session_id)
    assert provider.prompts == [[("user", "I planted tulips", user["ts"])]]
    assert user["ts"] <= reply["ts"]


def test_the_message_is_on_disk_before_a_long_conversation_is_shortened(persona: Path, monkeypatch) -> None:
    """Shortening calls a model too, so the message must not wait for it."""
    session = create_session("nell")
    seen = []

    def budget(messages, **_kwargs):
        seen.append(_rows(persona, session.session_id))
        return messages

    monkeypatch.setattr(engine, "apply_budget", budget)
    _send(persona, session, _Recorder(persona, session.session_id), "hello")
    assert seen == [[("user", "hello")]]


def test_a_failed_reply_keeps_the_message_and_the_next_one_sees_it(persona: Path) -> None:
    session = create_session("nell")
    provider = _Recorder(persona, session.session_id, failures=1)
    _fail(persona, session, provider, "I planted tulips")
    (kept,) = read_session(persona, session.session_id)
    assert (kept["speaker"], kept["text"]) == ("user", "I planted tulips")
    _send(persona, session, provider, "are you there?")
    assert [(role, text) for role, text, _ in provider.prompts[1]] == [("user", "I planted tulips"), ("user", "are you there?")]
    assert _rows(persona, session.session_id) == [
        ("user", "I planted tulips"), ("user", "are you there?"), ("assistant", "reply 2"),
    ]


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("failures", [1, 3])
def test_sending_the_same_message_again_answers_the_stored_line(persona: Path, failures: int, restart: bool) -> None:
    session = create_session("nell")
    provider = _Recorder(persona, session.session_id, failures=failures)
    for _ in range(failures):
        _fail(persona, session, provider, "I planted tulips")
    first = read_session(persona, session.session_id)[0]["ts"]
    if restart:
        reset_registry()
        session = get_or_hydrate_session(persona, "nell", session.session_id)
    _send(persona, session, provider, "I planted tulips\n")
    assert _rows(persona, session.session_id) == [("user", "I planted tulips"), ("assistant", f"reply {failures + 1}")]
    assert read_session(persona, session.session_id)[0]["ts"] == first
    assert [(role, text.strip(), ts) for role, text, ts in provider.prompts[-1]] == [("user", "I planted tulips", first)]


@pytest.mark.parametrize(("minutes", "used_again"), [(29.9, True), (30, False), (1200, False), (-1, False)])
def test_a_stored_line_is_used_again_for_thirty_minutes(persona: Path, clock, minutes: float, used_again: bool) -> None:
    """Silence is read from the last user line, so a late resend on the old line would look like hours away (S11)."""
    session = create_session("nell")
    provider = _Recorder(persona, session.session_id, failures=1)
    first = clock(0)
    _fail(persona, session, provider, "I planted tulips")
    again = clock(minutes)
    _send(persona, session, provider, "I planted tulips")
    users = [r["ts"] for r in read_session(persona, session.session_id) if r["speaker"] == "user"]
    assert users == ([first] if used_again else [first, again])
    assert [ts for role, _, ts in provider.prompts[-1] if role == "user"] == users


def test_a_line_the_memory_pass_is_reading_now_is_not_used_again(persona: Path) -> None:
    """That pass moves its cursor past the line when it ends, and the reply would be extracted without its question."""
    session = create_session("nell")
    provider = _Recorder(persona, session.session_id, failures=1)
    _fail(persona, session, provider, "I planted tulips")
    with file_lock(extract_lock_path(persona, session.session_id)):
        _send(persona, session, provider, "I planted tulips")
    assert [speaker for speaker, _ in _rows(persona, session.session_id)] == ["user", "user", "assistant"]


@pytest.mark.parametrize("damage", ["not a time", None])
def test_a_line_whose_time_cannot_be_read_is_not_used_again(persona: Path, damage: str | None) -> None:
    session = create_session("nell")
    provider = _Recorder(persona, session.session_id, failures=1)
    _fail(persona, session, provider, "hello")
    path = persona / "active_conversations" / f"{session.session_id}.jsonl"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "ts": damage}) + "\n", encoding="utf-8")
    _send(persona, session, provider, "hello")
    assert [speaker for speaker, _ in _rows(persona, session.session_id)] == ["user", "user", "assistant"]


def test_a_resend_with_the_same_file_answers_the_stored_line(persona: Path) -> None:
    saved = save_file_bytes(persona, b"a list of seeds")
    shared = [{"kind": "file", "sha": saved.sha, "filename": "seeds.txt"}]
    session = create_session("nell")
    provider = _Recorder(persona, session.session_id, failures=1)
    _fail(persona, session, provider, "look", shared_files=shared)
    _send(persona, session, provider, "look", shared_files=shared)
    speakers = [speaker for speaker, _ in _rows(persona, session.session_id)]
    assert speakers == ["user", "assistant"]
    assert provider.on_disk[0] == provider.on_disk[1] == _rows(persona, session.session_id)[:1]
    assert "seeds.txt" in _rows(persona, session.session_id)[0][1]


def test_the_same_words_without_the_file_are_another_message(persona: Path) -> None:
    saved = save_file_bytes(persona, b"a list of seeds")
    session = create_session("nell")
    provider = _Recorder(persona, session.session_id, failures=1)
    _fail(persona, session, provider, "look", shared_files=[{"kind": "file", "sha": saved.sha, "filename": "seeds.txt"}])
    _send(persona, session, provider, "look")
    assert [speaker for speaker, _ in _rows(persona, session.session_id)] == ["user", "user", "assistant"]


def test_only_an_unanswered_last_line_is_used_again(persona: Path) -> None:
    session = create_session("nell")
    provider = _Recorder(persona, session.session_id, failures=2)
    _fail(persona, session, provider, "yes")
    _fail(persona, session, provider, "no")
    _send(persona, session, provider, "yes")
    _send(persona, session, provider, "yes")
    assert _rows(persona, session.session_id) == [
        ("user", "yes"), ("user", "no"), ("user", "yes"), ("assistant", "reply 3"), ("user", "yes"), ("assistant", "reply 4"),
    ]


def test_repeating_the_last_reply_is_a_new_message(persona: Path) -> None:
    session = create_session("nell")
    provider = _Recorder(persona, session.session_id)
    _send(persona, session, provider, "hello")
    _send(persona, session, provider, "reply 1")
    assert provider.on_disk[1] == [("user", "hello"), ("assistant", "reply 1"), ("user", "reply 1")]
    assert _rows(persona, session.session_id)[1:] == [("assistant", "reply 1"), ("user", "reply 1"), ("assistant", "reply 2")]


def test_a_line_the_memory_pass_already_read_is_not_used_again(persona: Path) -> None:
    session = create_session("nell")
    provider = _Recorder(persona, session.session_id, failures=1)
    _fail(persona, session, provider, "I planted tulips")
    write_cursor(persona, session.session_id, read_session(persona, session.session_id)[0]["ts"])
    _send(persona, session, provider, "I planted tulips")
    assert _rows(persona, session.session_id) == [
        ("user", "I planted tulips"), ("user", "I planted tulips"), ("assistant", "reply 2"),
    ]


def test_a_line_is_not_used_again_when_the_memory_pass_s_place_cannot_be_read(persona: Path, monkeypatch) -> None:
    def unreadable(*_args) -> None:
        raise OSError("locked by another program")

    session = create_session("nell")
    provider = _Recorder(persona, session.session_id, failures=1)
    _fail(persona, session, provider, "I planted tulips")
    monkeypatch.setattr(engine, "read_cursor", unreadable)
    _send(persona, session, provider, "I planted tulips")
    assert [speaker for speaker, _ in _rows(persona, session.session_id)] == ["user", "user", "assistant"]


def test_the_emergency_fold_keeps_the_last_forty_rows_before_the_message(persona: Path, monkeypatch) -> None:
    """The message is in the file when an over-long prompt makes the fold run; it must not push a question out of the kept
    rows and leave its answer in."""
    monkeypatch.setattr("brain.chat.compaction.build_compaction_provider", lambda _persona: _Summariser())
    session = create_session("nell")
    start = datetime.now(UTC) - timedelta(minutes=10)
    for i in range(90):
        stamp = (start + timedelta(seconds=i)).isoformat()
        ingest_turn(persona, {"session_id": session.session_id, "speaker": "assistant" if i % 2 else "user",
                              "text": f"{i} " + "word " * 1800, "ts": stamp})
    write_cursor(persona, session.session_id, stamp)
    provider = _Recorder(persona, session.session_id)
    _send(persona, session, provider, "and now?")
    rows = [(speaker, text.split()[0]) for speaker, text in _rows(persona, session.session_id)]
    assert rows[0][0] == "summary" and rows[1:3] == [("user", "50"), ("assistant", "51")]
    assert len(rows) == 1 + 40 + 2
    assert provider.on_disk[0][-1] == ("user", "and now?")


def test_a_message_that_could_not_be_written_first_is_written_with_the_reply(persona: Path, monkeypatch) -> None:
    session = create_session("nell")
    write, calls = engine.persist_turns_following_successor, []

    def first_write_fails(persona_dir, records):
        calls.append([r["speaker"] for r in records])
        if len(calls) == 1:
            raise OSError("disk full")
        return write(persona_dir, records)

    monkeypatch.setattr(engine, "persist_turns_following_successor", first_write_fails)
    result = _send(persona, session, _Recorder(persona, session.session_id), "hello")
    assert calls == [["user"], ["user", "assistant"]]
    assert _rows(persona, session.session_id) == [("user", "hello"), ("assistant", "reply 1")]
    assert (result.metadata["persistence_ok"], result.metadata["persistence_error"]) == (True, None)
    assert presence_state.load_presence_state(persona).last_seen_ts == read_session(persona, session.session_id)[0]["ts"]


def test_a_reply_that_cannot_be_written_is_reported_and_the_message_stays(persona: Path, monkeypatch) -> None:
    session = create_session("nell")
    write = engine.persist_turns_following_successor

    def reply_write_fails(persona_dir, records):
        if records[-1]["speaker"] == "assistant":
            raise OSError("disk full")
        return write(persona_dir, records)

    monkeypatch.setattr(engine, "persist_turns_following_successor", reply_write_fails)
    result = _send(persona, session, _Recorder(persona, session.session_id), "hello")
    assert (result.metadata["persistence_ok"], result.metadata["persistence_error"]) == (False, "disk full")
    assert _rows(persona, session.session_id) == [("user", "hello")]


def test_a_rollover_while_the_reply_is_on_its_way_keeps_message_and_reply_together(persona: Path) -> None:
    session = create_session("nell")
    _send(persona, session, _Recorder(persona, session.session_id), "good morning")
    successors: list[str] = []

    def roll() -> None:
        successors.append(perform_rollover(persona, session.session_id, "nell", seed_mode="tiers_plus_tail"))

    rolling = _Recorder(persona, session.session_id, during=roll)
    _send(persona, session, rolling, "I planted tulips")
    (successor,) = successors
    assert rolling.on_disk[0][-1] == ("user", "I planted tulips"), "the rollover carried the message over"
    assert successor and _rows(persona, successor) == [
        ("user", "good morning"), ("assistant", "reply 1"), ("user", "I planted tulips"), ("assistant", "reply 1"),
    ]
    assert not read_session(persona, session.session_id)


def test_a_failed_turn_still_counts_as_the_user_having_been_there(persona: Path, clock) -> None:
    session = create_session("nell")
    provider = _Recorder(persona, session.session_id, failures=1)
    first = clock(0)
    _fail(persona, session, provider, "hello")
    assert presence_state.load_presence_state(persona).last_seen_ts == first
    again = clock(5)
    _send(persona, session, provider, "hello")
    assert presence_state.load_presence_state(persona).last_seen_ts == again, "a resend counts as now"


def test_a_broken_last_seen_file_never_costs_the_reply(persona: Path, monkeypatch) -> None:
    def broken(*_args) -> None:
        raise OSError("read-only")

    monkeypatch.setattr(presence_state, "record_inbound_turn", broken)
    session = create_session("nell")
    provider = _Recorder(persona, session.session_id)
    result = _send(persona, session, provider, "hello")
    assert provider.on_disk == [[("user", "hello")]]
    assert result.metadata["persistence_ok"] is True and len(_rows(persona, session.session_id)) == 2


def test_a_conversation_ending_in_an_unanswered_message_survives_a_restart(persona: Path) -> None:
    session = create_session("nell")
    provider = _Recorder(persona, session.session_id, failures=1)
    _fail(persona, session, provider, "hello")
    reset_registry()
    back = get_or_hydrate_session(persona, "nell", session.session_id)
    assert back is not None and back.turns == 0
    sent = datetime.fromisoformat(read_session(persona, session.session_id)[0]["ts"].replace("Z", "+00:00"))
    assert back.last_turn_at == sent and datetime.now(UTC) - sent < timedelta(minutes=1)
    assert sessions.get_session(session.session_id) is back
