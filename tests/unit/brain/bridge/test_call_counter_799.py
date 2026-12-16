"""#799 step 1: every background model call is counted, labelled by its caller, into one daily file per data home.

Spec: `docs/source-spec/2026-11-28-799-background-call-counter-spec.md`. Callers are built in a throwaway module named
`brain._t799`, so the label walk sees a brain frame exactly as it would for a real job.
"""

from __future__ import annotations

import json
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from brain.paths import get_home

_LOCAL = timezone(timedelta(hours=-5))
_AT = datetime(2026, 11, 28, 9, 10, tzinfo=_LOCAL)


@pytest.fixture
def brain_callers():
    """A module named `brain._t799` whose functions make counted calls, so their frames read as brain code."""
    mod = types.ModuleType("brain._t799")
    exec(  # noqa: S102 - test helper code, written here
        "def job(model='haiku', persona_dir=None):\n"
        "    from brain.bridge.call_counter import count_model_start\n"
        "    count_model_start(model, persona_dir)\n"
        "def via(provider, prompt='p'):\n"
        "    return provider.generate(prompt)\n"
        "def via_complete(provider, prompt='p'):\n"
        "    return provider.complete(prompt)\n"
        "def outer(provider):\n"
        "    def inner():\n"
        "        return provider.generate('p')\n"
        "    return inner()\n",
        mod.__dict__,
    )
    sys.modules[mod.__name__] = mod
    yield mod
    sys.modules.pop(mod.__name__, None)


@pytest.fixture
def at(monkeypatch):
    """Pin the counter's clock; returns a setter."""
    import importlib

    box = {"now": _AT}
    try:
        call_counter = importlib.import_module("brain.bridge.call_counter")
    except ImportError:  # the module under test is missing: the test body fails on it
        call_counter = None
    if call_counter is not None:
        monkeypatch.setattr(call_counter, "_now", lambda: box["now"])

    def set_now(when: datetime) -> None:
        box["now"] = when

    return set_now


def _file() -> Path:
    return get_home() / "usage" / "background_calls.json"


def _day(data: dict, day: str = "2026-11-28") -> dict:
    return data["days"][day]


def test_a_count_lands_in_todays_file_by_persona_label_and_model_with_its_hour(brain_callers, at, tmp_path) -> None:
    persona = tmp_path / "nell"
    brain_callers.job("haiku", persona)
    at(_AT.replace(hour=14, minute=30))
    brain_callers.job("haiku", persona)
    day = _day(json.loads(_file().read_text(encoding="utf-8")))
    assert day["counts"] == {"nell": {"_t799.job": {"haiku": 2}}}
    assert day["hours"][9] == 1 and day["hours"][14] == 1 and sum(day["hours"]) == 2


def test_today_and_the_29_days_before_it_are_kept_and_older_days_dropped(brain_callers, at) -> None:
    at(_AT - timedelta(days=30))
    brain_callers.job()
    at(_AT - timedelta(days=29))
    brain_callers.job()
    at(_AT)
    brain_callers.job()
    days = json.loads(_file().read_text(encoding="utf-8"))["days"]
    assert sorted(days) == ["2026-10-30", "2026-11-28"]  # 30 days back dropped on today's write, 29 back kept


def test_a_repeated_clock_change_hour_adds_to_one_slot(brain_callers, at) -> None:
    at(datetime(2026, 11, 1, 1, 30, tzinfo=timezone(timedelta(hours=-4))))  # 01:30 before the clocks go back
    brain_callers.job()
    at(datetime(2026, 11, 1, 1, 40, tzinfo=timezone(timedelta(hours=-5))))  # 01:40 after: the same local hour again
    brain_callers.job()
    hours = _day(json.loads(_file().read_text(encoding="utf-8")), "2026-11-01")["hours"]
    assert hours[1] == 2 and sum(hours) == 2


@pytest.mark.parametrize(
    "content",
    [b"{not json", b"[1, 2]", b'{"days": {"2026-11-28": 5}}', b'{"days": {"2026-11-28": {"hours": [1, 2]}}}'],
    ids=["unreadable", "a-list", "a-bare-day", "short-hours"],
)
def test_a_damaged_file_is_reset_and_counting_starts_fresh(brain_callers, at, content: bytes) -> None:
    _file().parent.mkdir(parents=True, exist_ok=True)
    _file().write_bytes(content)
    brain_callers.job()
    day = _day(json.loads(_file().read_text(encoding="utf-8")))
    assert day["counts"] == {"unknown": {"_t799.job": {"haiku": 1}}}
    # the file belongs to no persona (#838 5.1): reported in the log, no damaged copy kept, none beside the file
    assert not list(_file().parent.glob(f"{_file().name}.corrupt-*")) and not (_file().parent / "damaged_files").exists()


def test_a_newer_brains_extra_keys_are_kept_not_healed(brain_callers, at) -> None:
    _file().parent.mkdir(parents=True, exist_ok=True)
    _file().write_text(
        json.dumps({"ceiling": 900, "days": {"2026-11-28": {"refused": 3, "counts": {}, "hours": [0] * 24}}}),
        encoding="utf-8",
    )
    brain_callers.job()
    data = json.loads(_file().read_text(encoding="utf-8"))
    assert data["ceiling"] == 900 and _day(data)["refused"] == 3
    assert _day(data)["counts"] == {"unknown": {"_t799.job": {"haiku": 1}}}
    assert not list(_file().parent.glob(f"{_file().name}.corrupt-*"))


@pytest.fixture
def throttle_clock(monkeypatch):
    """Reset log_throttle's per-process state and replace only its clock (the lock's deadline keeps the real one)."""
    from brain.utils import log_throttle

    monkeypatch.setattr(log_throttle, "_last", {})
    monkeypatch.setattr(log_throttle, "_counts", {})
    box = {"t": 1000.0}
    monkeypatch.setattr(log_throttle, "time", types.SimpleNamespace(monotonic=lambda: box["t"]))
    return box


def test_a_counting_error_never_fails_the_call_and_is_logged_once_an_hour(brain_callers, at, throttle_clock, monkeypatch, caplog) -> None:
    import logging

    from brain.bridge import call_counter

    def broken(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(call_counter, "_write", broken)
    with caplog.at_level(logging.WARNING, logger="brain.bridge.call_counter"):
        for _ in range(3):
            brain_callers.job()  # never raises
        throttle_clock["t"] += 3599
        brain_callers.job()
        assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1
        throttle_clock["t"] += 2
        brain_callers.job()
        assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 2


def test_a_held_lock_makes_the_count_give_up_after_the_wait(brain_callers, at, throttle_clock, monkeypatch, caplog) -> None:
    import logging
    import threading
    import time as real_time

    from brain import dev_constants
    from brain.utils.file_lock import file_lock
    from tests.thread_support import HELD_LOCK_VERDICT_S, HOLD_S, finish_threads

    monkeypatch.setattr(dev_constants, "BACKGROUND_CALLS_LOCK_WAIT_S", 0.2)  # read at call time
    brain_callers.job()  # one count, so the file exists
    held, release = threading.Event(), threading.Event()

    def holder() -> None:
        with file_lock(_file()):
            held.set()
            release.wait(HOLD_S)

    t = threading.Thread(target=holder)
    t.start()
    assert held.wait(HELD_LOCK_VERDICT_S), "the holder never took the lock"
    try:
        with caplog.at_level(logging.WARNING, logger="brain.bridge.call_counter"):
            start = real_time.monotonic()
            brain_callers.job()  # gives up and returns: the call goes ahead
            waited = real_time.monotonic() - start
    finally:
        release.set()
        finish_threads(t)
    assert 0.15 <= waited < HELD_LOCK_VERDICT_S  # gave up after its 0.2 s wait, long before the holder let go
    assert _day(json.loads(_file().read_text(encoding="utf-8")))["counts"]["unknown"]["_t799.job"]["haiku"] == 1
    assert any("LockTimeoutError" in r.getMessage() for r in caplog.records)


def test_a_count_made_while_another_is_between_its_read_and_write_is_not_lost(brain_callers, at, monkeypatch) -> None:
    """Thread A pauses after reading, before writing; thread B counts during the pause. The lock makes B wait for A's write,
    so B reads A's count and the total is 2. (With the lock removed, A writes a stale 1 over B's count.)"""
    import threading

    from brain.bridge import call_counter
    from tests.thread_support import HELD_LOCK_VERDICT_S, finish_threads

    real_write = call_counter._write
    paused, go = threading.Event(), threading.Event()
    first = {"done": False}

    def pausing_write(path, data):
        if not first["done"]:
            first["done"] = True
            paused.set()
            go.wait(0.5)  # bounded: with the lock held, B cannot finish, so A stops pausing and writes
        real_write(path, data)

    monkeypatch.setattr(call_counter, "_write", pausing_write)
    a = threading.Thread(target=brain_callers.job)
    a.start()
    assert paused.wait(HELD_LOCK_VERDICT_S), "thread A never reached its write"
    b = threading.Thread(target=brain_callers.job)
    b.start()
    b.join(3)  # a probe, not a completion wait: B gets its chance to count during A's pause (#876)
    go.set()
    finish_threads(a, b)  # both counts are written before the file is read, however long a runner stalls
    assert _day(json.loads(_file().read_text(encoding="utf-8")))["counts"]["unknown"]["_t799.job"]["haiku"] == 2


# --- through the real providers (S6, S18, S32) ----------------------------------------------------------------------


def _total() -> int:
    if not _file().exists():
        return 0
    return sum(_day(json.loads(_file().read_text(encoding="utf-8")))["hours"])


def _spawn(rc: int = 0, stdout: str = '{"is_error": false, "result": "hi"}'):
    from unittest.mock import MagicMock

    m = MagicMock()
    m.returncode, m.stdout, m.stderr = rc, stdout, ""
    return m


@pytest.mark.parametrize("outcome", ["replies", "times-out", "exits-non-zero"])
def test_a_claude_cli_generate_counts_once_the_model_has_started(brain_callers, at, outcome: str) -> None:
    import subprocess
    from unittest.mock import patch

    from brain.bridge.provider import ClaudeCliProvider

    effect = {
        "replies": {"return_value": _spawn()},
        "times-out": {"side_effect": subprocess.TimeoutExpired(cmd="claude", timeout=1)},
        "exits-non-zero": {"return_value": _spawn(rc=1, stdout="")},
    }[outcome]
    with patch("subprocess.run", **effect):
        try:
            brain_callers.via(ClaudeCliProvider())
        except Exception:  # noqa: BLE001 - a failed call still counts, that is the point
            pass
    day = _day(json.loads(_file().read_text(encoding="utf-8")))
    (label,) = day["counts"]["unknown"]
    assert label == "_t799.via" and sum(day["hours"]) == 1


@pytest.mark.parametrize("refusal", ["shutdown", "expired-login"])
def test_a_call_refused_before_it_starts_is_not_counted(brain_callers, at, monkeypatch, refusal: str) -> None:
    from unittest.mock import patch

    from brain.bridge import cli_throttle, provider_auth
    from brain.bridge.provider import ClaudeCliProvider

    with patch("subprocess.run", return_value=_spawn()):
        brain_callers.via(ClaudeCliProvider())  # the positive control: one counted call
        if refusal == "shutdown":
            monkeypatch.setattr(cli_throttle, "shutdown_requested", lambda: True)
        else:
            monkeypatch.setattr(provider_auth, "should_skip_background", lambda: True)
        with pytest.raises(cli_throttle.ThrottleDeferred):
            brain_callers.via(ClaudeCliProvider())
    assert _total() == 1


def test_ollama_counts_and_the_fake_chat_and_probe_do_not(brain_callers, at, monkeypatch) -> None:
    from unittest.mock import patch

    from brain.bridge.chat import ChatResponse
    from brain.bridge.provider import ClaudeCliProvider, FakeProvider, OllamaProvider

    monkeypatch.setattr(OllamaProvider, "chat", lambda self, messages, **k: ChatResponse(content="hi", tool_calls=[]))
    brain_callers.via(OllamaProvider())  # counted
    brain_callers.via(FakeProvider())  # not counted
    with patch("subprocess.run", return_value=_spawn()):
        try:
            ClaudeCliProvider().probe("ping")  # not counted: the settings model check
        except Exception:  # noqa: BLE001 - only whether it counted matters
            pass
    assert _total() == 1
    (persona,) = _day(json.loads(_file().read_text(encoding="utf-8")))["counts"].values()
    assert list(persona) == ["_t799.via"]


def test_chat_is_not_counted(brain_callers, at) -> None:
    from unittest.mock import patch

    from brain.bridge.provider import ChatMessage, ClaudeCliProvider

    with patch("subprocess.run", return_value=_spawn()):
        brain_callers.via(ClaudeCliProvider())  # the positive control: one counted call
    with patch("subprocess.run", side_effect=RuntimeError("spawn")), patch("subprocess.Popen", side_effect=RuntimeError("spawn")):
        try:
            ClaudeCliProvider().chat([ChatMessage(role="user", content="hi")])
        except Exception:  # noqa: BLE001 - only whether chat counted matters
            pass
    assert _total() == 1


# --- the label (S17, S25, S31, S36) ---------------------------------------------------------------------------------


def _labels() -> list[str]:
    counts = _day(json.loads(_file().read_text(encoding="utf-8")))["counts"]
    return sorted({label for labels in counts.values() for label in labels})


def test_the_label_is_the_real_caller_through_complete_a_tier_provider_the_chat_proxy_and_a_closure(brain_callers, at) -> None:
    import asyncio
    from unittest.mock import patch

    from brain.bridge.model_tier import TIER_BACKGROUND_HOUSEKEEPING, build_tier_provider
    from brain.bridge.provider import ClaudeCliProvider
    from brain.bridge.server import _StreamingProxy

    loop = asyncio.new_event_loop()
    try:
        with patch("subprocess.run", return_value=_spawn()), patch(
            "brain.bridge.model_tier._provider_kind", lambda _pd: "claude-cli"
        ):
            brain_callers.via_complete(ClaudeCliProvider())
            brain_callers.via(build_tier_provider(Path("/tmp/p"), TIER_BACKGROUND_HOUSEKEEPING))
            brain_callers.via(_StreamingProxy(ClaudeCliProvider(), asyncio.Queue(), loop))
            brain_callers.outer(ClaudeCliProvider())
    finally:
        loop.close()
    assert _labels() == ["_t799.outer.<locals>.inner", "_t799.via", "_t799.via_complete"]
    counts = _day(json.loads(_file().read_text(encoding="utf-8")))["counts"]
    assert sum(n for labels in counts.values() for models in labels.values() for n in models.values()) == 4


def test_a_call_with_no_brain_frame_is_labelled_outside_brain(at) -> None:
    from brain.bridge.call_counter import count_model_start

    count_model_start("haiku", None)
    assert _labels() == ["outside brain"]


# --- the persona (S20, S21, S35) ------------------------------------------------------------------------------------


def _personas() -> dict:
    return _day(json.loads(_file().read_text(encoding="utf-8")))["counts"]


def test_the_persona_is_the_passed_folder_else_the_attached_one_else_unknown(brain_callers, at, monkeypatch) -> None:
    from unittest.mock import patch

    from brain.bridge.chat import ChatResponse
    from brain.bridge.model_tier import TIER_BACKGROUND_HOUSEKEEPING, build_tier_provider
    from brain.bridge.provider import ClaudeCliProvider, OllamaProvider

    with patch("subprocess.run", return_value=_spawn()):
        with patch("brain.bridge.model_tier._provider_kind", lambda _pd: "claude-cli"):
            attached = build_tier_provider(Path("/tmp/wren"), TIER_BACKGROUND_HOUSEKEEPING)
        attached.generate("p")  # the attached folder
        attached.generate("p", persona_dir=Path("/tmp/ash"))  # a passed folder wins
        attached.generate("p", persona_dir=None)  # None is not passed: the attached folder
        ClaudeCliProvider().generate("p")  # neither
    monkeypatch.setattr(OllamaProvider, "chat", lambda self, messages, **k: ChatResponse(content="hi", tool_calls=[]))
    with patch("brain.bridge.model_tier._provider_kind", lambda _pd: "ollama"):
        build_tier_provider(Path("/tmp/fern"), TIER_BACKGROUND_HOUSEKEEPING).generate("p")
    totals = {p: sum(n for models in labels.values() for n in models.values()) for p, labels in _personas().items()}
    assert totals == {"wren": 2, "ash": 1, "unknown": 1, "fern": 1}


# --- the readers (S9, S24, S34) -------------------------------------------------------------------------------------


def test_todays_total_is_home_wide_and_a_reader_never_changes_a_bad_file(brain_callers, at, tmp_path) -> None:
    from brain.bridge import call_counter

    brain_callers.job("haiku", tmp_path / "wren")
    brain_callers.job("sonnet", tmp_path / "ash")
    assert call_counter.today_total(_AT) == 2
    assert call_counter.today_total(_AT + timedelta(days=1)) == 0
    _file().write_bytes(b"{broken")
    assert call_counter.today_total(_AT) == 0 and call_counter.read_counts() == {}
    assert _file().read_bytes() == b"{broken"  # a reader reads only: no heal, no write
    assert not list(_file().parent.glob(f"{_file().name}.corrupt-*"))


def test_nell_usage_prints_two_weeks_of_counts_and_hours_on_request(brain_callers, at, tmp_path, capsys) -> None:
    from brain import cli
    from brain.bridge import call_counter

    brain_callers.job("haiku", tmp_path / "wren")
    brain_callers.job("haiku", tmp_path / "wren")
    at(_AT - timedelta(days=13))
    brain_callers.job("sonnet", tmp_path / "wren")
    at(_AT - timedelta(days=14))
    brain_callers.job("sonnet", tmp_path / "wren")  # outside the two weeks shown, still in the file
    at(_AT)
    assert cli.main(["usage"]) == 0
    out = capsys.readouterr().out
    assert "2026-11-28" in out and "2026-11-15" in out and "2026-11-14" not in out
    assert "_t799.job" in out and "haiku" in out and "wren" in out
    assert call_counter.today_total(_AT) == 2
    assert "2026-11-28  total 2" in out and "  wren  _t799.job  haiku  2" in out
    assert "2026-11-15  total 1" in out
    assert cli.main(["usage", "--hours"]) == 0
    hours_out = capsys.readouterr().out
    assert "  09:00  2" in hours_out and "  23:00  0" in hours_out


# --- the provider canary (I16, C15) ---------------------------------------------------------------------------------

_NOT_COUNTED = {
    "LLMProvider": "the abstract base: its generate() starts no model",
    "FakeProvider": "the test fake: no model starts (spec S18)",
    "_PerCallSession": "its generate only calls the provider's generate, which counts; a count here would count each prompt twice",
}


def _uncounted_generators(source: str) -> list[str]:
    """Classes whose ``generate`` never calls ``count_model_start`` (besides the allowlist)."""
    import ast

    missing = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.ClassDef) or node.name in _NOT_COUNTED:
            continue
        for fn in node.body:
            if isinstance(fn, ast.FunctionDef) and fn.name == "generate":
                names = {
                    c.func.id if isinstance(c.func, ast.Name) else getattr(c.func, "attr", "")
                    for c in ast.walk(fn)
                    if isinstance(c, ast.Call)
                }
                if "count_model_start" not in names:
                    missing.append(node.name)
    return missing


def test_every_providers_generate_counts_its_model_start() -> None:
    """A canary (I16): a provider added to provider.py, or a session, without the count fails here."""
    source = (Path(__file__).resolve().parents[4] / "brain" / "bridge" / "provider.py").read_text(encoding="utf-8")
    assert _uncounted_generators(source) == []
    # Shown able to fail: the same check on a copy with one provider's count removed.
    assert _uncounted_generators(source.replace("count_model_start(self._model,", "_dropped(self._model,", 1)) == [
        "OllamaProvider"
    ]
    # ... and with the live session's count removed (the replace must hit: the source changed).
    session_count = 'count_model_start(\n                _argv_model(self._live.cmd) or "",'
    assert session_count in source
    assert _uncounted_generators(source.replace(session_count, "_dropped(\n                _argv_model(self._live.cmd) or \"\",", 1)) == [
        "ClaudeCliSession"
    ]
    # The one allowlisted session only delegates to a provider's generate (which counts), so it must keep doing exactly that.
    import ast

    per_call = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ClassDef) and n.name == "_PerCallSession")
    generate = next(f for f in per_call.body if isinstance(f, ast.FunctionDef) and f.name == "generate")
    assert any(
        isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "generate" for c in ast.walk(generate)
    )


# --- the live session counts one model start per prompt (#655, the #844 counter line) ----------------------------------

_needs_fake_cli = pytest.mark.skipif(sys.platform == "win32", reason="the fake claude is a #! script")


@_needs_fake_cli
def test_a_session_sending_n_prompts_counts_n_labelled_by_its_caller(brain_callers, at, tmp_path, monkeypatch) -> None:
    from brain.bridge.provider import ClaudeCliProvider
    from tests.fake_claude_session import install

    fake = install(tmp_path, monkeypatch)
    session = ClaudeCliProvider(timeout_seconds=10).open_session("SYS")
    with session:
        for n in (1, 2, 3):
            brain_callers.via(session, f"item {n}")
    assert len(fake.events("spawn")) == 1 and len(fake.events("clear")) == 2  # clears start no model, so none is counted
    day = _day(json.loads(_file().read_text(encoding="utf-8")))
    assert sum(day["hours"]) == 3
    (persona,) = day["counts"]
    ((label, models),) = day["counts"][persona].items()
    assert label == "_t799.via" and sum(models.values()) == 3


@_needs_fake_cli
def test_the_count_comes_before_the_prompt_is_written_and_names_the_process_model(brain_callers, at, tmp_path, monkeypatch) -> None:
    import brain.bridge.provider as provider_mod
    from brain.bridge.provider import ClaudeCliProvider
    from tests.fake_claude_session import install

    fake = install(tmp_path, monkeypatch)
    seen: list[tuple[str, int]] = []
    monkeypatch.setattr(
        provider_mod, "count_model_start", lambda model, persona_dir: seen.append((model, len(fake.events("message"))))
    )
    provider = ClaudeCliProvider(timeout_seconds=10)
    with provider.open_session("SYS") as session:
        session.generate("one")
        session.generate("two")
    assert [n for _, n in seen] == [0, 1]  # each count saw no more messages than the prompts already answered
    assert all(model and model == fake.events("spawn")[0]["argv"][fake.events("spawn")[0]["argv"].index("--model") + 1] for model, _ in seen)


@_needs_fake_cli
def test_a_clear_that_fails_and_a_fresh_process_still_count_each_prompt_once(brain_callers, at, tmp_path, monkeypatch) -> None:
    from brain.bridge.provider import ClaudeCliProvider
    from tests.fake_claude_session import install

    fake = install(tmp_path, monkeypatch, mode="echo,swallow_clear")
    with ClaudeCliProvider(timeout_seconds=10).open_session("SYS") as session:
        for n in (1, 2, 3):
            brain_callers.via(session, f"item {n}")
    assert len(fake.events("spawn")) == 3  # every later prompt went to a fresh process after the unconfirmed clear
    assert _total() == 3


@_needs_fake_cli
def test_a_prompt_answered_with_an_error_frame_is_still_counted_once(brain_callers, at, tmp_path, monkeypatch) -> None:
    from brain.bridge.provider import ClaudeCliProvider
    from tests.fake_claude_session import install

    install(tmp_path, monkeypatch)
    with ClaudeCliProvider(timeout_seconds=10).open_session("SYS") as session:
        with pytest.raises(RuntimeError):
            brain_callers.via(session, "FAIL this one")
    assert _total() == 1


@_needs_fake_cli
def test_a_session_prompt_refused_or_failed_to_spawn_counts_nothing(brain_callers, at, tmp_path, monkeypatch) -> None:
    import brain.bridge.provider as provider_mod
    from brain.bridge import cli_throttle, provider_auth
    from brain.bridge.provider import ClaudeCliProvider
    from tests.fake_claude_session import install

    install(tmp_path, monkeypatch)
    session = ClaudeCliProvider(timeout_seconds=10).open_session("SYS")
    brain_callers.via(session, "control")  # the positive control: one counted prompt
    session.close()
    with monkeypatch.context() as m:
        m.setattr(cli_throttle, "shutdown_requested", lambda: True)
        with pytest.raises(cli_throttle.ShutdownDeferred):
            brain_callers.via(session, "x")
    with monkeypatch.context() as m:
        m.setattr(provider_auth, "should_skip_background", lambda: True)
        with pytest.raises(provider_auth.ProviderAuthDeferred):
            brain_callers.via(session, "x")

    def _no_spawn(*a, **k):
        raise FileNotFoundError("no claude")

    with monkeypatch.context() as m:
        m.setattr(provider_mod.subprocess, "Popen", _no_spawn)
        with pytest.raises(FileNotFoundError):
            brain_callers.via(session, "x")
    assert _total() == 1


@pytest.mark.no_base_failure(
    reason="the control against a double count: the per-call session counted once per prompt before this change too, and must stay so"
)
def test_a_per_call_session_counts_once_per_prompt_not_twice(brain_callers, at, tmp_path, monkeypatch) -> None:
    from unittest.mock import patch

    from brain.bridge.provider import ClaudeCliProvider, _PerCallSession

    session = _PerCallSession(ClaudeCliProvider(), "SYS")
    with patch("subprocess.run", return_value=_spawn()):
        for n in (1, 2, 3):
            brain_callers.via(session, f"item {n}")
    day = _day(json.loads(_file().read_text(encoding="utf-8")))
    assert sum(day["hours"]) == 3
    (persona,) = day["counts"]
    assert list(day["counts"][persona]) == ["_t799.via"]  # labelled by the real caller, through the session and the provider


def test_the_maturity_manifest_lists_the_counter_as_tooling() -> None:
    manifest = (Path(__file__).resolve().parents[4] / "docs" / "maturity-manifest.md").read_text(encoding="utf-8")
    tooling = manifest.split("## TOOLING", 1)[1].split("\n## ", 1)[0]
    assert "brain/bridge/call_counter.py" in tooling


def test_a_persona_folder_given_as_text_is_still_counted_by_its_name(brain_callers, at, tmp_path) -> None:
    brain_callers.job("haiku", str(tmp_path / "wren"))
    assert "wren" in _personas()
