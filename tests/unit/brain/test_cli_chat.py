"""Tests for `nell chat` CLI subcommand."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from brain.cli import main


@pytest.fixture()
def persona_dir(tmp_path: Path) -> Path:
    """Minimal persona directory wired to the fake provider.

    get_home() will return tmp_path, so get_persona_dir("nell")
    resolves to tmp_path/personas/nell.
    """
    d = tmp_path / "personas" / "nell"
    d.mkdir(parents=True)
    (d / "persona_config.json").write_text(
        json.dumps({"provider": "fake", "searcher": "noop"}),
        encoding="utf-8",
    )
    # Minimal emotion_vocabulary.json so load_persona_vocabulary doesn't fail
    (d / "emotion_vocabulary.json").write_text(
        json.dumps({"version": 1, "emotions": []}),
        encoding="utf-8",
    )
    return d


@pytest.fixture(autouse=True)
def _patch_persona_dir(persona_dir: Path, monkeypatch):
    """Route get_persona_dir("nell") to our tmp persona_dir.

    persona_dir = tmp_path/personas/nell, so get_home() = tmp_path.
    """
    from brain import paths

    # persona_dir.parent = tmp_path/personas; persona_dir.parent.parent = tmp_path
    monkeypatch.setattr(paths, "get_home", lambda: persona_dir.parent.parent)


@pytest.fixture(autouse=True)
def _reset_sessions():
    from brain.chat.session import reset_registry

    reset_registry()
    yield
    reset_registry()


# ── One-shot mode ─────────────────────────────────────────────────────────────


def test_chat_one_shot_prints_response(capsys: pytest.CaptureFixture) -> None:
    """nell chat --persona nell 'hello' prints a response and exits 0."""
    exit_code = main(["chat", "--persona", "nell", "--no-bridge", "hello"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "FAKE_CHAT" in captured.out


def test_chat_one_shot_exits_zero() -> None:
    exit_code = main(["chat", "--persona", "nell", "--no-bridge", "hello"])
    assert exit_code == 0


def test_chat_one_shot_flushes_through_ingest() -> None:
    """One-shot mode must flush the conversation through the SP-4 ingest pipeline.

    Without this, every one-shot reply leaves the buffer file orphaned and no
    memories are ever committed (the bug the 2026-04-27 live-exercise stress
    test surfaced — 0 ingest events across 20 prompts). Since #203 the flush
    is the non-destructive snapshot, not close_session.
    """
    with patch("brain.ingest.pipeline.extract_session_snapshot") as mock_flush:
        exit_code = main(["chat", "--persona", "nell", "--no-bridge", "hello"])
    assert exit_code == 0
    assert mock_flush.call_count == 1
    # First positional arg is persona_dir; second is session_id (must be set)
    call_args = mock_flush.call_args
    assert call_args.args[1]  # session_id non-empty


def test_chat_one_shot_close_failure_warns_not_raises() -> None:
    """If the ingest pipeline fails, the user still gets exit 0 + a warning.

    Mirrors the REPL's best-effort flush pattern (cli.py:828-845): persistence
    failures must never break the user-visible chat outcome.
    """
    with patch(
        "brain.ingest.pipeline.extract_session_snapshot", side_effect=RuntimeError("boom")
    ):
        with pytest.warns(RuntimeWarning, match="ingest flush failed"):
            exit_code = main(["chat", "--persona", "nell", "--no-bridge", "hello"])
    assert exit_code == 0


# ── Interactive REPL ──────────────────────────────────────────────────────────


def test_chat_repl_handles_exit_command(capsys: pytest.CaptureFixture) -> None:
    """Typing 'exit' closes the REPL cleanly."""
    with patch("builtins.input", side_effect=["exit"]):
        exit_code = main(["chat", "--persona", "nell", "--no-bridge"])
    assert exit_code == 0
    captured = capsys.readouterr()
    # Summary line printed
    assert "Session ended" in captured.out


def test_chat_repl_handles_eof(capsys: pytest.CaptureFixture) -> None:
    """EOF (Ctrl+D) closes the REPL cleanly."""
    with patch("builtins.input", side_effect=EOFError()):
        exit_code = main(["chat", "--persona", "nell", "--no-bridge"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Session ended" in captured.out


def test_chat_repl_produces_response_for_one_turn(capsys: pytest.CaptureFixture) -> None:
    """One turn produces a FAKE_CHAT response before exit."""
    with patch("builtins.input", side_effect=["hello there", "exit"]):
        exit_code = main(["chat", "--persona", "nell", "--no-bridge"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "FAKE_CHAT" in captured.out


def test_chat_repl_starts_a_requested_ram_measurement_only_after_the_reply_is_printed(
    capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S210: the RAM ladder a flagged turn asked for starts after that reply is
    finished and printed, never while it is being built."""
    from brain.memory import floor_startup

    seen: list[str] = []
    monkeypatch.setattr(
        floor_startup, "start_requested_ram_figure", lambda: seen.append(capsys.readouterr().out)
    )
    with patch("builtins.input", side_effect=["hello there", "exit"]):
        assert main(["chat", "--persona", "nell", "--no-bridge"]) == 0
    assert len(seen) == 1, "once per reply"
    assert "FAKE_CHAT" in seen[0], "the reply was already printed when the hook ran"


def test_chat_repl_turn_goes_through_the_reply_signal_the_ram_measurement_watches() -> None:
    """S218: the measurement thread abandons when a reply starts, and `respond()` is what
    starts it: one REPL turn raises the started-replies count by exactly one and leaves no
    reply in flight."""
    from brain.bridge import cli_throttle

    before = cli_throttle._replies_started  # noqa: SLF001
    with patch("builtins.input", side_effect=["hello there", "exit"]):
        assert main(["chat", "--persona", "nell", "--no-bridge"]) == 0
    assert cli_throttle._replies_started == before + 1  # noqa: SLF001
    assert cli_throttle.reply_in_flight() is False


# ── Missing persona dir ───────────────────────────────────────────────────────


def test_chat_missing_persona_dir_raises_file_not_found(tmp_path: Path, monkeypatch) -> None:
    """Missing persona directory raises FileNotFoundError.

    Override the autouse fixture by pointing get_home to a directory that
    has no personas/ghost subdirectory.
    """
    from brain import paths

    # Point home at empty tmp_path — personas/ghost won't exist.
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    monkeypatch.setattr(paths, "get_home", lambda: empty_home)
    with pytest.raises(FileNotFoundError):
        main(["chat", "--persona", "ghost", "--no-bridge"])


# ── Bridge mode speaker label ───────────────────────────────────────────────


def test_chat_via_bridge_labels_reply_with_persona_name(
    tmp_path: Path, monkeypatch, capsys: pytest.CaptureFixture
) -> None:
    """The bridge chat loop must prefix replies with the actual persona name,
    not a hardcoded "nell:". Regression for the report that a non-nell Kindled's
    messages were labelled as coming from "nell"."""
    import json as _json
    from types import SimpleNamespace

    import httpx

    import brain.cli as cli

    # A persona that is NOT named "nell".
    persona_dir = tmp_path / "personas" / "canary"
    persona_dir.mkdir(parents=True)

    # Single user line, then EOF to exit the loop.
    monkeypatch.setattr("builtins.input", lambda *a, **k: _next_or_eof())

    inputs = iter(["hello there"])

    def _next_or_eof() -> str:
        try:
            return next(inputs)
        except StopIteration as exc:
            raise EOFError from exc

    # httpx.post serves /session/new and /sessions/close.
    class _Resp:
        def json(self) -> dict:
            return {"session_id": "sess-1"}

    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Resp())

    # Fake WS yielding one reply_chunk then done.
    class _FakeWS:
        def __init__(self) -> None:
            self._frames = iter(
                [
                    _json.dumps({"type": "reply_chunk", "text": "hey love"}),
                    _json.dumps({"type": "done"}),
                ]
            )

        def send(self, _payload: str) -> None:
            pass

        def recv(self) -> str:
            return next(self._frames)

    class _FakeWSCM:
        def __enter__(self) -> _FakeWS:
            return _FakeWS()

        def __exit__(self, *_a) -> bool:
            return False

    monkeypatch.setattr(
        "websockets.sync.client.connect", lambda *a, **k: _FakeWSCM()
    )

    args = SimpleNamespace(persona="canary", session=None)
    readiness = SimpleNamespace(port=12345, auth_token="tok")

    rc = cli._chat_via_bridge(args, persona_dir, readiness=readiness)
    out = capsys.readouterr().out

    assert rc == 0
    assert "canary: " in out
    assert "nell: " not in out


# ── #203: exit preserves the buffer by default; --close deletes it ────────────


def _ok_empty_extraction(*_a, **_k):
    """Successful, empty extraction — the branch where close_session deletes."""
    from brain.ingest.extract import ExtractionOutcome

    return ExtractionOutcome(items=[])


def test_chat_one_shot_preserves_buffer_on_disk(persona_dir: Path) -> None:
    """Default exit is a non-destructive snapshot — the buffer file survives.

    #203: close_session() deleted active_conversations/<sid>.jsonl on every
    CLI exit, so cascade-compaction / archive / rollover never had anything to
    act on. The GUI only ever snapshots; the CLI must match.

    Extraction is patched to succeed — with the fake provider it fails, and a
    failed close_session already retains the buffer, which would mask the bug.
    """
    with patch("brain.ingest.pipeline.extract_items_with_status", _ok_empty_extraction):
        exit_code = main(["chat", "--persona", "nell", "--no-bridge", "hello"])
    assert exit_code == 0
    buffers = list((persona_dir / "active_conversations").glob("*.jsonl"))
    assert len(buffers) == 1, buffers


def test_chat_one_shot_default_snapshots_not_closes() -> None:
    with (
        patch("brain.ingest.pipeline.extract_session_snapshot") as mock_snap,
        patch("brain.ingest.pipeline.close_session") as mock_close,
    ):
        exit_code = main(["chat", "--persona", "nell", "--no-bridge", "hello"])
    assert exit_code == 0
    assert mock_snap.call_count == 1
    assert mock_snap.call_args.args[1]  # session_id non-empty
    assert mock_close.call_count == 0


def test_chat_one_shot_close_flag_deletes_buffer(persona_dir: Path) -> None:
    with patch("brain.ingest.pipeline.extract_items_with_status", _ok_empty_extraction):
        exit_code = main(["chat", "--persona", "nell", "--no-bridge", "--close", "hello"])
    assert exit_code == 0
    buffers = list((persona_dir / "active_conversations").glob("*.jsonl"))
    assert buffers == []


def test_chat_repl_default_snapshots_not_closes() -> None:
    with (
        patch("builtins.input", side_effect=["hello there", "exit"]),
        patch("brain.ingest.pipeline.extract_session_snapshot") as mock_snap,
        patch("brain.ingest.pipeline.close_session") as mock_close,
    ):
        exit_code = main(["chat", "--persona", "nell", "--no-bridge"])
    assert exit_code == 0
    assert mock_snap.call_count == 1
    assert mock_close.call_count == 0


def test_chat_repl_close_flag_calls_close_session() -> None:
    with (
        patch("builtins.input", side_effect=["hello there", "exit"]),
        patch("brain.ingest.pipeline.extract_session_snapshot") as mock_snap,
        patch("brain.ingest.pipeline.close_session") as mock_close,
    ):
        exit_code = main(["chat", "--persona", "nell", "--no-bridge", "--close"])
    assert exit_code == 0
    assert mock_close.call_count == 1
    assert mock_snap.call_count == 0


# ── Cost-series samples are saved at exit (S146, S164; criterion CS17c) ───────


def _buffer_cost_samples(persona_dir: Path, n: int = 2) -> None:
    from brain.memory import cost_series
    from brain.memory.store import MemoryStore

    store = MemoryStore(persona_dir / "memories.db", integrity_check=False)
    try:
        series = cost_series.CostSeries("rerank")
        for i in range(1, n + 1):
            series.record(store, "m", 1000 * i, 0.1 * i)
    finally:
        store.close()


def _saved_cost_samples(persona_dir: Path) -> int:
    import sqlite3

    con = sqlite3.connect(persona_dir / "memories.db")
    try:
        return con.execute("SELECT COUNT(*) FROM cost_series_samples").fetchone()[0]
    finally:
        con.close()


def test_chat_one_shot_saves_the_buffered_cost_series_samples_at_exit(persona_dir: Path) -> None:
    _buffer_cost_samples(persona_dir)
    exit_code = main(["chat", "--persona", "nell", "--no-bridge", "hello"])
    assert exit_code == 0
    assert _saved_cost_samples(persona_dir) >= 2


@pytest.fixture
def buffered_samples(persona_dir: Path) -> None:
    """Samples waiting to be saved; creating the database is setup, outside the call phase's CPU budget.

    Accepted edge: the 2.1 s the REPL exit test once used on CI was not reproduced (about 0.1 s here), so its cause is not
    known and it can recur; this setup is only about 0.02 s of it.
    """
    _buffer_cost_samples(persona_dir)


def test_chat_repl_saves_the_buffered_cost_series_samples_at_exit(persona_dir: Path, buffered_samples: None) -> None:
    with patch("builtins.input", side_effect=["exit"]):
        exit_code = main(["chat", "--persona", "nell", "--no-bridge"])
    assert exit_code == 0
    assert _saved_cost_samples(persona_dir) >= 2


@pytest.mark.parametrize("repl", [False, True])
def test_the_exit_flush_runs_before_the_pass2_drain_and_survives_a_failing_drain(
    persona_dir: Path, repl: bool
) -> None:
    """R4-7: the drain is not wrapped and can run long, so the samples are saved
    first and a drain that raises cannot lose them."""
    _buffer_cost_samples(persona_dir)
    order: list[str] = []

    def boom(_persona_dir):
        order.append("drain")
        assert _saved_cost_samples(persona_dir) >= 2, "saved before the drain started"
        raise RuntimeError("drain failed")

    with patch("brain.cli._drain_pass2_at_exit", boom):
        args = ["chat", "--persona", "nell", "--no-bridge"] + ([] if repl else ["hello"])
        with patch("builtins.input", side_effect=["exit"]):
            with pytest.raises(RuntimeError, match="drain failed"):
                main(args)
    assert order == ["drain"]
    assert _saved_cost_samples(persona_dir) >= 2


def test_a_failing_cost_series_flush_never_breaks_the_exit(persona_dir: Path) -> None:
    _buffer_cost_samples(persona_dir)
    with patch("brain.memory.cost_series.flush", side_effect=RuntimeError("flush failed")):
        assert main(["chat", "--persona", "nell", "--no-bridge", "hello"]) == 0


def test_a_failing_one_shot_turn_still_saves_the_buffered_cost_series_samples(persona_dir: Path) -> None:
    _buffer_cost_samples(persona_dir)
    with patch("brain.chat.engine.respond", side_effect=RuntimeError("provider failed")):
        with pytest.raises(RuntimeError, match="provider failed"):
            main(["chat", "--persona", "nell", "--no-bridge", "hello"])
    assert _saved_cost_samples(persona_dir) >= 2
