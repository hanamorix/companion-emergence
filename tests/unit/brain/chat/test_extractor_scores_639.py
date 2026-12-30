"""#639: every extractor call leaves one row with the model that answered and the scores it gave, and no text."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from brain.bridge.cli_throttle import ThrottleDeferred
from brain.bridge.provider import ClaudeCliProvider
from brain.chat.extractor import ExtractorOutput, extract_from_thinking
from brain.chat.tool_loop import run_pass2_monologue

SCORE_LOG = "extractor_scores.jsonl"

_ITEMS = [
    {"theme": "SECRET-THEME", "evidence": "SECRET-EVIDENCE", "importance": 9},
    {"theme": "SECRET-THEME", "evidence": "SECRET-EVIDENCE", "importance": 4},
    {"theme": "SECRET-THEME", "evidence": "SECRET-EVIDENCE"},
    {"theme": "SECRET-THEME", "evidence": "SECRET-EVIDENCE", "importance": "high"},
]


def _rows(persona_dir: Path) -> list[dict]:
    path = persona_dir / SCORE_LOG
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _claude_answers(monkeypatch, *frames: dict) -> None:
    """Make the `claude` program answer with these result frames, one per call. A question about its flags is not a call."""
    left = list(frames)
    monkeypatch.setattr(
        "brain.bridge.provider.subprocess.run",
        lambda cmd, **_k: subprocess.CompletedProcess(cmd, 0, json.dumps(left.pop(0)) if "-p" in cmd else "", ""),
    )


def test_pass2_logs_the_answering_model_and_the_scores_without_text(tmp_path, monkeypatch):
    """Through run_pass2_monologue and the real Claude provider: the job's setting is the alias `haiku`, so the row must
    also name the model that answered (what stands behind the alias has changed before)."""
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    persona_dir = tmp_path / "personas" / "wren"
    persona_dir.mkdir(parents=True)
    # This folder's conftest puts a stand-in here; the real class is wanted, over a faked `claude` program.
    monkeypatch.setattr("brain.bridge.model_tier.build_tier_provider", lambda _persona_dir, tier: ClaudeCliProvider(tier))
    _claude_answers(monkeypatch, {
        "is_error": False, "num_turns": 1, "result": json.dumps({"crystallisation": _ITEMS}),
        "modelUsage": {"claude-haiku-5-5": {"outputTokens": 4}},
    })

    run_pass2_monologue(monologue_text="SECRET-THOUGHT", visible_reply="hi", recent_user_msgs=(), persona_dir=persona_dir)

    (row,) = _rows(persona_dir)
    assert row.pop("ts")
    assert row == {"model": "haiku", "answered_by": ["claude-haiku-5-5"], "outcome": "ok", "scores": [9, 4], "dropped": 2}
    assert "SECRET" not in (persona_dir / SCORE_LOG).read_text(encoding="utf-8")


def test_a_rejected_model_is_the_one_named(tmp_path):
    """Claude rejecting the set model makes the setting fall back during the call: the row names the one that was asked."""

    class _Rejected:
        _model = "claude-haiku-9-9"

        def generate(self, prompt: str, *, system: str | None = None) -> str:
            self._model = "haiku"
            raise RuntimeError("no such model")

    extract_from_thinking(
        provider=_Rejected(), monologue_blocks=("m",), visible_reply="hi", recent_turn_context=(), persona_dir=tmp_path,
    )
    (row,) = _rows(tmp_path)
    assert (row["model"], row["outcome"]) == ("claude-haiku-9-9", "call_failed")


class _Provider:
    def __init__(self, reply: str | Exception) -> None:
        self._reply = reply

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        if isinstance(self._reply, Exception):
            raise self._reply
        return self._reply


def _extract(persona_dir: Path, reply: str | Exception) -> ExtractorOutput:
    return extract_from_thinking(
        provider=_Provider(reply), monologue_blocks=("SECRET-THOUGHT",), visible_reply="hi", recent_turn_context=(),
        persona_dir=persona_dir,
    )


@pytest.mark.parametrize(
    ("reply", "outcome", "scores", "dropped"),
    [
        (RuntimeError("SECRET-ERROR"), "call_failed", [], 0),
        ("SECRET prose, no object", "not_json", [], 0),
        # The rest of the reply is what failed: the model still gave these scores.
        (json.dumps({"crystallisation": _ITEMS, "memory_writes": [{"episode": "SECRET", "salience": 5}]}), "invalid", [9, 4], 2),
        (json.dumps({"crystallisation": "SECRET"}), "invalid", [], 0),
    ],
    ids=["call_failed", "not_json", "invalid", "invalid_items"],
)
def test_a_call_that_gave_nothing_usable_says_which_way(tmp_path, reply, outcome, scores, dropped):
    assert _extract(tmp_path, reply) == ExtractorOutput()
    (row,) = _rows(tmp_path)
    assert (row["outcome"], row["scores"], row["dropped"], row["answered_by"]) == (outcome, scores, dropped, [])
    assert "SECRET" not in json.dumps(row)


def test_a_failing_score_log_costs_no_reply_and_quotes_no_text(tmp_path, monkeypatch, caplog):
    """The second reply fails validation, whose message quotes it: a warning written while that is being handled must not."""
    tried = []

    def _boom(path, _row):
        tried.append(path.name)
        raise OSError("disk full")

    monkeypatch.setattr("brain.chat.extractor.append_jsonl", _boom)
    out = _extract(tmp_path, json.dumps({"crystallisation": _ITEMS}))
    assert [c.importance for c in out.crystallisation] == [9, 4]
    with caplog.at_level("DEBUG"):
        _extract(tmp_path, json.dumps({"reflex_audit": "SECRET-REFLEX"}))
    assert tried == [SCORE_LOG, SCORE_LOG]
    assert "could not write a row" in caplog.text and "SECRET" not in caplog.text


def test_the_provider_names_only_the_models_of_its_last_call(monkeypatch):
    """A frame that doesn't name its model leaves nothing over from the call before, and an odd one costs no reply."""
    ok = {"is_error": False, "num_turns": 1, "result": "fine"}
    _claude_answers(monkeypatch, {**ok, "modelUsage": {"claude-haiku-5-5": {}}}, ok, {**ok, "modelUsage": 5})
    provider = ClaudeCliProvider()
    seen = []
    for _ in range(3):
        assert provider.generate("p") == "fine"
        seen.append(provider.last_answered_by)
    assert seen == [["claude-haiku-5-5"], [], []]


def test_a_call_that_failed_names_no_model_from_the_call_before(monkeypatch):
    _claude_answers(monkeypatch, {"is_error": False, "num_turns": 1, "result": "fine", "modelUsage": {"claude-haiku-5-5": {}}})
    provider = ClaudeCliProvider()
    provider.generate("p")

    def _timeout(cmd, **_k):
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr("brain.bridge.provider.subprocess.run", _timeout)
    with pytest.raises(TimeoutError):
        provider.generate("p")
    assert provider.last_answered_by == []


@pytest.mark.no_base_failure(reason="pins that a deferred extraction, tried again later, leaves no row (#639); main writes none at all")
def test_a_deferred_extraction_leaves_no_row(tmp_path):
    with pytest.raises(ThrottleDeferred):
        _extract(tmp_path, ThrottleDeferred("not now"))
    assert _rows(tmp_path) == []
