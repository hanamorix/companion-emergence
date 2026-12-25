"""Tests for brain/tools/dispatch.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from brain.tools.dispatch import _DISPATCH, _PROVIDER_TOOLS, ToolDispatchError, dispatch
from brain.tools.schemas import ADD_NAME_TOOL_NAME, REMOVE_NAME_TOOL_NAME


def _make_ctx(tmp_path: Path) -> dict:
    """Build a minimal dispatch context with a file-backed store (#375) + in-memory hebbian."""
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import MemoryStore

    store = MemoryStore(tmp_path / "memories.db")
    hebbian = HebbianMatrix(":memory:")
    return {"store": store, "hebbian": hebbian, "persona_dir": tmp_path}


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


def test_unknown_tool_raises_dispatch_error(tmp_path: Path) -> None:
    """Unknown tool name raises ToolDispatchError."""
    ctx = _make_ctx(tmp_path)
    with pytest.raises(ToolDispatchError, match="unknown tool"):
        dispatch("no_such_tool", {}, **ctx)


def test_unknown_tool_error_does_not_enumerate_known_tools(tmp_path: Path) -> None:
    """M-10: dispatch's unknown-tool error must NOT include the full list of
    known tool names. The error round-trips into the LLM's next context via
    tool_loop, leaking the canonical tool surface as training signal."""
    ctx = _make_ctx(tmp_path)
    try:
        dispatch("no_such_tool", {}, **ctx)
    except ToolDispatchError as exc:
        msg = str(exc)
        # Some sentinel tool names that should NOT appear:
        for known in ("search_memories", "get_emotional_state", "save_work", "boot"):
            assert known not in msg, f"leaked known tool name {known!r} in error"


def test_get_body_state_does_not_mutate_caller_arguments(tmp_path: Path) -> None:
    """M-4: dispatch's session_hours float coercion must not mutate the
    caller's arguments dict. The chat tool loop logs `arguments` straight
    into the invocations record; mutating it bleeds the float coercion
    into the audit trail."""
    ctx = _make_ctx(tmp_path)
    args = {"session_hours": "1.5"}
    args_id = id(args)
    args_snapshot = dict(args)

    # The dispatch may succeed or raise depending on impl — what matters is
    # that the caller's dict is unchanged either way.
    try:
        dispatch("get_body_state", args, **ctx)
    except Exception:  # noqa: BLE001
        pass

    assert id(args) == args_id, "caller's dict identity changed"
    assert args == args_snapshot, f"caller's dict mutated from {args_snapshot} to {args}"
    # Explicitly: session_hours stays a string in the caller's record
    assert args["session_hours"] == "1.5"
    assert isinstance(args["session_hours"], str)


def test_missing_required_arg_raises_dispatch_error(tmp_path: Path) -> None:
    """Missing required arg for add_memory raises ToolDispatchError."""
    ctx = _make_ctx(tmp_path)
    # add_memory requires: content, memory_type, domain, emotions
    with pytest.raises(ToolDispatchError, match="missing required argument"):
        dispatch("add_memory", {"content": "hello"}, **ctx)


def test_wrong_type_emotion_half_lives_raises_dispatch_error_and_writes_nothing(tmp_path: Path) -> None:
    """#784 A4 item 1: emotion_half_lives that is not a dict is refused by name, like emotions, before any memory is written."""
    ctx = _make_ctx(tmp_path)
    with pytest.raises(ToolDispatchError, match="'emotion_half_lives' must be a dict"):
        dispatch(
            "add_memory",
            {"content": "test", "memory_type": "event", "domain": "self", "emotions": {"love": 9}, "importance": 8, "emotion_half_lives": [9]},
            **ctx,
        )
    assert ctx["store"].count() == 0


def test_wrong_type_emotions_raises_dispatch_error(tmp_path: Path) -> None:
    """emotions not a dict raises ToolDispatchError on add_memory."""
    ctx = _make_ctx(tmp_path)
    with pytest.raises(ToolDispatchError, match="must be a dict"):
        dispatch(
            "add_memory",
            {
                "content": "test",
                "memory_type": "event",
                "domain": "self",
                "emotions": "love:9",  # string instead of dict
            },
            **ctx,
        )


def test_add_journal_missing_content_raises_dispatch_error(tmp_path: Path) -> None:
    """add_journal with missing content raises ToolDispatchError."""
    ctx = _make_ctx(tmp_path)
    with pytest.raises(ToolDispatchError, match="missing required argument"):
        dispatch("add_journal", {}, **ctx)


# ---------------------------------------------------------------------------
# Successful dispatch
# ---------------------------------------------------------------------------


def test_dispatch_add_journal_returns_dict(tmp_path: Path) -> None:
    """Successful dispatch returns the impl's dict."""
    ctx = _make_ctx(tmp_path)
    result = dispatch("add_journal", {"content": "test entry"}, **ctx)
    assert isinstance(result, dict)
    assert "created_id" in result
    assert result["memory_type"] == "journal_entry"


def test_dispatch_get_emotional_state_returns_dict(tmp_path: Path) -> None:
    """get_emotional_state dispatches and returns structured result."""
    ctx = _make_ctx(tmp_path)
    result = dispatch("get_emotional_state", {}, **ctx)
    assert isinstance(result, dict)
    assert "dominant" in result
    assert "top_5" in result


def test_dispatch_boot_returns_composition(tmp_path: Path) -> None:
    """boot returns a dict with all 5 composition keys."""
    ctx = _make_ctx(tmp_path)
    result = dispatch("boot", {}, **ctx)
    assert isinstance(result, dict)
    assert "emotional_state" in result
    assert "personality" in result
    assert "soul" in result
    assert "body_state" in result
    assert "context_prose" in result


def test_dispatch_get_soul_returns_real_shape(tmp_path: Path) -> None:
    """get_soul returns real shape (SP-5 live)."""
    ctx = _make_ctx(tmp_path)
    result = dispatch("get_soul", {}, **ctx)
    assert result["loaded"] is True
    assert "crystallizations" in result
    assert "count" in result


def test_dispatch_crystallize_soul_creates_crystallization(tmp_path: Path) -> None:
    """crystallize_soul creates a real crystallization (SP-5 live)."""
    ctx = _make_ctx(tmp_path)
    result = dispatch(
        "crystallize_soul",
        {
            "moment": "a quiet moment",
            "love_type": "romantic",
            "why_it_matters": "it was real",
        },
        **ctx,
    )
    assert result["created"] is True
    assert "id" in result
    assert result["love_type"] == "romantic"


# ---------------------------------------------------------------------------
# get_body_state — dispatcher session_hours injection
# (Bug surfaced 2026-05-17: MCP tool path returned session_hours=0.0,
#  session_hours=0.0 even hours into a session, because the
#  dispatcher claimed to inject session_hours but never did.)
# ---------------------------------------------------------------------------


def _seed_active_buffer(persona_dir: Path, *, hours_old: float) -> None:
    """Plant an active_conversations buffer that started `hours_old` ago with
    recent activity so it passes the 5-minute idle threshold."""
    import json
    from datetime import UTC, datetime, timedelta

    conv_dir = persona_dir / "active_conversations"
    conv_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    started_at = now - timedelta(hours=hours_old)
    # A genuinely continuous session: turns every 20 min (< the 30-min
    # session-gap boundary) from started_at up to ~now, so the buffer is live
    # AND its current contiguous run spans the full hours_old. (A two-turn
    # buffer with a multi-hour gap would now correctly read as a fresh session,
    # not hours_old — that gap-spanning case was the 69.7h session-hours bug.)
    lines: list[str] = []
    t = started_at
    while t < now - timedelta(minutes=1):
        lines.append(json.dumps({"ts": t.isoformat(), "speaker": "user", "text": "turn"}))
        t += timedelta(minutes=20)
    # Final turn within the 5-min idle window so the buffer reads as live.
    lines.append(
        json.dumps({"ts": (now - timedelta(minutes=1)).isoformat(), "speaker": "nell", "text": "still here"})
    )
    (conv_dir / "test-session.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_get_body_state_dispatcher_injects_session_hours_from_active_buffer(
    tmp_path: Path,
) -> None:
    """When the LLM calls get_body_state with no session_hours, the tool
    must compute it from the active conversation buffer — matching what the
    UI's /persona/state path already does. Before this fix the MCP tool path
    returned session_hours=0.0 (fresh-persona defaults) even hours into a
    session, so the brain's self-read disagreed with what the panel showed."""
    ctx = _make_ctx(tmp_path)
    _seed_active_buffer(tmp_path, hours_old=3.0)

    result = dispatch("get_body_state", {}, **ctx)

    # Returned body's session_hours must reflect the live buffer age, not
    # the function-default 0.0. Allow ±0.1h tolerance (test runtime, ISO
    # parsing rounding).
    assert result["session_hours"] >= 2.9, (
        f"session_hours was not worked out; got "
        f"session_hours={result['session_hours']!r} "
        f"(expected ~3.0 from 3h-old active buffer)"
    )


def test_boot_says_how_long_the_session_has_lasted(tmp_path: Path) -> None:
    """#959: `boot` asks for the body state itself, past the dispatcher, and always said 0 hours."""
    ctx = _make_ctx(tmp_path)
    _seed_active_buffer(tmp_path, hours_old=3.0)
    assert dispatch("boot", {}, **ctx)["body_state"]["session_hours"] >= 2.9


def test_a_pause_ends_the_session_for_her_only_after_half_an_hour(tmp_path: Path) -> None:
    """#959: a turn is saved after its reply, so a tool call after a pause sees only the turns before it."""
    import json
    from datetime import UTC, datetime, timedelta

    from brain.body.session_hours import compute_active_session_hours

    ctx = _make_ctx(tmp_path)
    buffer = tmp_path / "active_conversations" / "s.jsonl"
    buffer.parent.mkdir()
    for pause, hours in [(1, 1.0), (6, 1.08), (29, 1.47), (31, 0.0)]:
        now = datetime.now(UTC)
        turns = [now - timedelta(minutes=pause + m) for m in (59, 40, 20, 0)]
        buffer.write_text(
            "".join(json.dumps({"ts": t.isoformat(), "speaker": "user", "text": "x"}) + "\n" for t in turns),
            encoding="utf-8",
        )
        for body in (dispatch("get_body_state", {}, **ctx), dispatch("boot", {}, **ctx)["body_state"]):
            assert body["session_hours"] == pytest.approx(hours, abs=0.02), pause
        # the app's body panel and the attunement backfill ask whether a chat is going on right now: 5 minutes, as before
        assert (compute_active_session_hours(tmp_path, now=now) > 0) == (pause < 5)


def test_get_body_state_caller_session_hours_wins_over_dispatcher_injection(
    tmp_path: Path,
) -> None:
    """Explicit caller-provided session_hours is NOT overwritten by the
    dispatcher's injection. Honors any CLI path or tool-loop caller that
    knows its own session age."""
    ctx = _make_ctx(tmp_path)
    _seed_active_buffer(tmp_path, hours_old=3.0)

    assert dispatch("get_body_state", {"session_hours": 0}, **ctx)["session_hours"] == 0.0
    result = dispatch("get_body_state", {"session_hours": 1.5}, **ctx)

    assert result["session_hours"] == 1.5, (
        f"caller-provided session_hours overridden by dispatcher; got "
        f"session_hours={result['session_hours']!r} (expected 1.5)"
    )


def test_get_body_state_no_active_buffer_keeps_session_hours_zero(
    tmp_path: Path,
) -> None:
    """No active_conversations dir → injection yields 0.0 (no change to the
    fresh-persona behaviour). Guards against regression on CLI / fresh
    install path."""
    ctx = _make_ctx(tmp_path)
    # Deliberately do NOT plant an active buffer.

    result = dispatch("get_body_state", {}, **ctx)

    assert result["session_hours"] == 0.0


# ---------------------------------------------------------------------------
# All dispatched tools smoke-test
# ---------------------------------------------------------------------------


def test_all_dispatched_tools_dispatch_without_crash(tmp_path: Path) -> None:
    """All registered tool names dispatch without raising."""
    ctx = _make_ctx(tmp_path)

    # Map of tool → minimal valid arguments
    minimal_args: dict[str, dict] = {
        "get_emotional_state": {},
        "get_personality": {},
        "get_body_state": {},
        "search_memories": {"query": "test"},
        "read_full_memory": {"memory_id": "zzzzzzzz-zzzz-zzzz-zzzz-zzzzzzzzzzzz"},
        "add_journal": {"content": "journal entry"},
        "add_memory": {
            "content": "significant moment",
            "memory_type": "event",
            "domain": "self",
            "emotions": {"love": 10, "joy": 8},
        },
        ADD_NAME_TOOL_NAME: {"name": "Wren"},
        REMOVE_NAME_TOOL_NAME: {"name": "Wren"},
        "boot": {},
        "get_soul": {},
        "crystallize_soul": {
            "moment": "a moment",
            "love_type": "craft",
            "why_it_matters": "it mattered",
        },
        "save_work": {
            "title": "smoke",
            "type": "idea",
            "content": "smoke-test content",
        },
        "list_works": {},
        "search_works": {"query": "smoke"},
        "read_work": {"id": "zzzzzzzzzzzz"},
        "felt_time_now": {},
        "pressure_since": {"anchor_type": "dream"},
        "recall_forgotten": {"query": "test"},
        "list_open_arcs": {},
        "recall_arc": {"query": ""},
        "record_monologue": {"monologue": "test thought", "feed_digest": "she searched"},
        "recall_monologue": {"query": "test"},
        "read_file": {"path": str(tmp_path / "nonexistent.txt")},
        "list_directory": {"path": str(tmp_path)},
        "reach_for_capability": {"capability": "memory"},
        "reconcile_self_read": {"action": "dismiss"},
        "propose_write": {
            "path": str(tmp_path / "nonexistent.txt"),
            "content": "smoke",
            "op": "create",
        },
    }

    for tool_name in _DISPATCH:
        if tool_name in _PROVIDER_TOOLS:
            # #80: these tools require a session_id injected via the
            # _PROVIDER_TOOLS path (and build their own provider internally,
            # so no live provider is needed) — exercised in the compaction
            # integration tests and test_dispatch_provider_tools_* below, not
            # in this generic minimal-args smoke loop.
            continue
        args = minimal_args.get(tool_name, {})
        result = dispatch(tool_name, args, **ctx)
        assert isinstance(result, dict) or isinstance(result, list), (
            f"{tool_name} did not return a dict or list"
        )


# ---------------------------------------------------------------------------
# _PROVIDER_TOOLS gate (#80 — session_id required, provider no longer is)
# ---------------------------------------------------------------------------


def test_provider_tools_requires_session_id_not_provider(tmp_path: Path) -> None:
    """#80: dispatch() must reject a _PROVIDER_TOOLS call missing session_id,
    but must NOT require `provider` any more — compact_history builds its own
    cost-pinned provider internally (it can't accept an injected one; a live
    provider object can't cross the MCP dispatch path's process boundary)."""
    ctx = _make_ctx(tmp_path)

    # No session_id at all -> still loud, not a silent no-op (C2).
    with pytest.raises(ToolDispatchError, match="session_id"):
        dispatch("compact_history", {"age_hours": 1}, **ctx)

    # session_id present, NO provider kwarg passed at all -> dispatch must not
    # demand one (this is the C1/C3 gate-level assertion; compact_history's
    # own behavior with a real/fake persona is covered in the compaction
    # integration tests).
    result = dispatch("compact_history", {"age_hours": 1}, session_id="sess-1", **ctx)
    assert isinstance(result, dict)
    assert "compacted" in result


def test_dispatch_list_open_arcs(tmp_path):
    """dispatch('list_open_arcs') returns the structured result."""
    ctx = _make_ctx(tmp_path)
    result = dispatch("list_open_arcs", {}, **ctx)
    assert "open" in result
    assert "recently_closed" in result


def test_dispatch_recall_arc(tmp_path):
    ctx = _make_ctx(tmp_path)
    result = dispatch("recall_arc", {"query": "nonexistent"}, **ctx)
    assert result["match_type"] == "none"


def test_get_body_state_tells_her_to_leave_an_unknown_session_length_out() -> None:
    """A given 0.0 is taken as a real answer (above), so the argument text must not suggest it for "I don't know"."""
    from brain.tools.schemas import SCHEMAS

    text = SCHEMAS["get_body_state"]["parameters"]["properties"]["session_hours"]["description"]
    assert "0.0" not in text
    assert "Leave this out" in text
