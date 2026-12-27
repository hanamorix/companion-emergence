"""Tests for the Haiku-backed attunement detector wrapper.

The Claude CLI call is mocked; we verify:
- valid JSON output parses correctly into DetectorOutput
- pattern_candidates are converted into PatternCandidate dataclasses
- malformed JSON returns a decline output (tone/cadence='unknown', empty candidates)
- invalid category in a candidate is filtered (rejection_notes records it)
- companion_name is threaded through to the LLM-facing user message label
"""
from __future__ import annotations

from dataclasses import asdict
from unittest.mock import patch

import pytest

from brain import dev_constants
from brain.attunement.detector import _build_user_message, run_detector
from brain.attunement.store import BufferTurn


@pytest.fixture
def buffer() -> list[BufferTurn]:
    return [
        BufferTurn(id="t1", content="Hi there!"),
        BufferTurn(id="t2", content="I'm okay, just tired."),
    ]


def test_detector_returns_structured_output_on_valid_json(buffer):
    fake_response = """{
        "current_read": {
            "tone_label": "tired",
            "tone_justification": "she said tired",
            "cadence_label": "terse",
            "cadence_justification": "two short lines",
            "mood_valence": -0.2,
            "mood_intensity": 0.4,
            "predicted_arc_shape": "winding down"
        },
        "pattern_candidates": []
    }"""
    with patch("brain.attunement.detector._call_haiku", return_value=fake_response):
        output = run_detector(buffer_slice=buffer, reply_text="goodnight love")
    assert output.current_read.tone_label == "tired"
    assert output.current_read.schema_version == dev_constants.ATTUNEMENT_SCHEMA_VERSION
    assert output.pattern_candidates == []


def test_detector_handles_pattern_candidates(buffer):
    fake_response = """{
        "current_read": {
            "tone_label": "tired", "tone_justification": "x",
            "cadence_label": "terse", "cadence_justification": "y",
            "mood_valence": -0.2, "mood_intensity": 0.4,
            "predicted_arc_shape": "z"
        },
        "pattern_candidates": [
            {
                "category": "cadence",
                "canonical_key": "cadence:terse-at-night",
                "description": "Cadence shortens late at night",
                "evidence": [{"quote": "I'm okay, just tired.", "turn_id": "t2"}]
            }
        ]
    }"""
    with patch("brain.attunement.detector._call_haiku", return_value=fake_response):
        output = run_detector(buffer_slice=buffer, reply_text="goodnight")
    assert len(output.pattern_candidates) == 1
    assert output.pattern_candidates[0].canonical_key == "cadence:terse-at-night"
    assert output.pattern_candidates[0].evidence[0].quote == "I'm okay, just tired."
    assert output.pattern_candidates[0].evidence[0].turn_id == "t2"


def test_detector_returns_decline_output_on_malformed_json(buffer):
    with patch("brain.attunement.detector._call_haiku", return_value="not json {"):
        output = run_detector(buffer_slice=buffer, reply_text="anything")
    assert output.current_read.tone_label == "unknown"
    assert output.current_read.cadence_label == "unknown"
    assert output.pattern_candidates == []


def test_detector_returns_decline_output_on_invalid_category(buffer):
    """A candidate with a category not in the alpha.1 enum is dropped silently."""
    fake_response = """{
        "current_read": {
            "tone_label": "warm", "tone_justification": "x",
            "cadence_label": "measured", "cadence_justification": "y",
            "mood_valence": 0.0, "mood_intensity": 0.0,
            "predicted_arc_shape": "z"
        },
        "pattern_candidates": [
            {
                "category": "made-up-category",
                "canonical_key": "k",
                "description": "d",
                "evidence": [{"quote": "Hi there!", "turn_id": "t1"}]
            }
        ]
    }"""
    with patch("brain.attunement.detector._call_haiku", return_value=fake_response):
        output = run_detector(buffer_slice=buffer, reply_text="hi")
    assert output.pattern_candidates == []
    assert output.rejection_notes  # the invalid candidate is noted


def test_detector_parses_addressed_pattern_ids(buffer):
    """addressed_pattern_ids from the top-level payload flows through to DetectorOutput."""
    fake_response = """{
        "current_read": {
            "tone_label": "warm", "tone_justification": "x",
            "cadence_label": "measured", "cadence_justification": "y",
            "mood_valence": 0.1, "mood_intensity": 0.3,
            "predicted_arc_shape": "steady"
        },
        "pattern_candidates": [],
        "addressed_pattern_ids": ["abc", "def"]
    }"""
    with patch("brain.attunement.detector._call_haiku", return_value=fake_response):
        output = run_detector(buffer_slice=buffer, reply_text="I noticed you mentioned that")
    assert output.addressed_pattern_ids == ["abc", "def"]


def test_detector_returns_decline_on_empty_buffer():
    output = run_detector(buffer_slice=[], reply_text="anything")
    assert output.current_read.tone_label == "unknown"
    assert output.pattern_candidates == []


# ── companion_name parameterisation (SITE 1) ─────────────────────────────────

def test_call_haiku_failure_writes_error_row(tmp_path, monkeypatch):
    """A failing Haiku call must write an audit row to attunement_errors.jsonl."""
    import json as _json

    import brain.attunement.detector as det
    from brain.bridge.provider import ClaudeCliProvider

    monkeypatch.setattr(
        ClaudeCliProvider,
        "generate",
        lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("429 boom")),
    )
    out = det._call_haiku("sys", "usr", persona_dir=tmp_path)
    assert out == ""  # still declines gracefully

    error_file = tmp_path / "attunement_errors.jsonl"
    assert error_file.exists(), "attunement_errors.jsonl must be written on Haiku failure"
    rows = error_file.read_text().strip().splitlines()
    assert rows, "expected at least one row"
    row = _json.loads(rows[-1])
    assert "429 boom" in row["error"]
    assert row.get("kind") == "haiku_call_failed"
    assert "ts" in row
    assert "traceback" in row


def test_detector_call_uses_the_providers_default_timeout(monkeypatch):
    """The detector sets no limit of its own: the live call and the backfill both reach the CLI through
    _call_haiku, whose provider keeps ClaudeCliProvider's default timeout."""
    import brain.attunement.detector as det
    from brain.bridge import provider as provider_mod
    from brain.bridge.provider import ClaudeCliProvider

    seen: list[int] = []

    def _record(self, *a, **k):
        seen.append(self._timeout)
        return ""

    monkeypatch.setattr(ClaudeCliProvider, "generate", _record)
    det._call_haiku("sys", "usr")
    assert seen == [provider_mod._DEFAULT_TIMEOUT_SECONDS]


# ── companion_name parameterisation (SITE 1) ─────────────────────────────────

def test_build_user_message_uses_companion_name_in_label():
    """_build_user_message with companion_name='Mira' emits 'MIRA', not 'NELL'."""
    turns = [BufferTurn(id="t1", content="hello")]
    msg = _build_user_message(turns, reply_text="hi there", companion_name="Mira")
    assert "MIRA" in msg
    assert "NELL" not in msg


def test_build_user_message_empty_companion_name_falls_back_to_generic():
    """companion_name='' produces a generic label with no persona name."""
    turns = [BufferTurn(id="t1", content="hello")]
    msg = _build_user_message(turns, reply_text="hi", companion_name="")
    assert "NELL" not in msg
    assert "LATEST REPLY" in msg


def test_run_detector_passes_companion_name_to_user_message(buffer):
    """run_detector with companion_name='Mira' produces a prompt containing 'MIRA'."""
    captured: list[str] = []

    def fake_haiku(system_prompt: str, user_message: str, **_kwargs: object) -> str:
        captured.append(user_message)
        return ""  # decline output — we only care about the message shape

    with patch("brain.attunement.detector._call_haiku", side_effect=fake_haiku):
        run_detector(buffer_slice=buffer, reply_text="goodnight", companion_name="Mira")

    assert captured, "expected _call_haiku to be called"
    assert "MIRA" in captured[0]
    assert "NELL" not in captured[0]


def test_detector_threads_companion_name_into_system_prompt(buffer):
    """v0.0.33 fix: companion_name must reach the SYSTEM prompt's identity
    block, not just the user-message reply label — otherwise the detector
    names the companion 'Claude' in pattern descriptions."""
    captured: dict[str, str] = {}

    def _capture(system_prompt, user_message, *, persona_dir=None):
        captured["system_prompt"] = system_prompt
        return ""  # decline path; we only care about the prompt

    with patch("brain.attunement.detector._call_haiku", side_effect=_capture):
        run_detector(
            buffer_slice=buffer, reply_text="hi",
            companion_name="Mira", user_name="Alex",
        )

    assert "between Alex (the user) and the user's companion, Mira" in captured["system_prompt"]
    assert 'never "Claude"' in captured["system_prompt"]


def test_detector_records_a_malformed_reply_in_the_parse_failure_log(buffer, tmp_path):
    """#364: the decline keeps the reply that caused it."""
    import json as _json

    from brain.health.parse_failures import PARSE_FAILURE_LOG

    with patch("brain.attunement.detector._call_haiku", return_value="I'd rather not {"):
        run_detector(buffer_slice=buffer, reply_text="anything", persona_dir=tmp_path)
    (row,) = [_json.loads(line) for line in (tmp_path / PARSE_FAILURE_LOG).read_text(encoding="utf-8").splitlines()]
    assert row["site"] == "attunement" and row["raw"] == "I'd rather not {"


def test_detector_records_an_invalid_current_read_shape(buffer, tmp_path):
    import json as _json

    from brain.health.parse_failures import PARSE_FAILURE_LOG

    bad = '{"current_read": {"mood_valence": "very"}}'
    with patch("brain.attunement.detector._call_haiku", return_value=bad):
        run_detector(buffer_slice=buffer, reply_text="anything", persona_dir=tmp_path)
    (row,) = [_json.loads(line) for line in (tmp_path / PARSE_FAILURE_LOG).read_text(encoding="utf-8").splitlines()]
    assert row["site"] == "attunement" and row["raw"] == bad


_QUOTE = {"quote": "just tired", "turn_id": "t2"}
_GOOD = {"category": "tone", "canonical_key": "k", "description": "d", "evidence": [_QUOTE]}


@pytest.mark.parametrize(
    ("part", "tone", "keys", "addressed"),
    [
        pytest.param({"pattern_candidates": None}, "warm", [], ["p1"], id="candidates-null"),
        pytest.param({"pattern_candidates": ["x", _GOOD]}, "warm", ["k"], ["p1"], id="candidate-no-object"),
        pytest.param({"pattern_candidates": [{**_GOOD, "evidence": None}, _GOOD]}, "warm", ["k"], ["p1"], id="evidence-null"),
        pytest.param({"pattern_candidates": [{**_GOOD, "evidence": [3, _QUOTE]}]}, "warm", ["k"], ["p1"], id="evidence-item"),
        pytest.param({"pattern_candidates": [{**_GOOD, "canonical_key": None}]}, "warm", [], ["p1"], id="key-null"),
        pytest.param({"pattern_candidates": [{**_GOOD, "description": None}]}, "warm", [], ["p1"], id="description-null"),
        pytest.param({"addressed_pattern_ids": None}, "warm", ["k"], [], id="addressed-null"),
        pytest.param({"current_read": None}, "unknown", ["k"], ["p1"], id="read-null"),
        pytest.param({"current_read": {"mood_valence": 10**400}}, "unknown", ["k"], ["p1"], id="mood-too-large"),
        pytest.param({"pattern_candidates": [{**_GOOD, "evidence": [{**_QUOTE, "quote": None}]}, _GOOD]}, "warm", ["k"], ["p1"], id="quote-null"),
        pytest.param(
            {"current_read": dict.fromkeys(["tone_label", "tone_justification", "cadence_label", "cadence_justification", "predicted_arc_shape"]), "addressed_pattern_ids": None},
            "unknown", ["k"], [], id="read-fields-null",
        ),
    ],
)
def test_a_bad_part_of_a_reply_is_left_out_logged_and_the_rest_kept(buffer, tmp_path, part, tone, keys, addressed):
    import json as _json

    from brain.health.parse_failures import PARSE_FAILURE_LOG

    reply = {"current_read": {"tone_label": "warm"}, "pattern_candidates": [_GOOD], "addressed_pattern_ids": ["p1"]}
    with patch("brain.attunement.detector._call_haiku", return_value=_json.dumps({**reply, **part})):
        output = run_detector(buffer_slice=buffer, reply_text="x", persona_dir=tmp_path)

    assert output.current_read.tone_label == tone
    assert "None" not in asdict(output.current_read).values()
    assert [c.canonical_key for c in output.pattern_candidates] == keys
    assert output.addressed_pattern_ids == addressed
    assert len((tmp_path / PARSE_FAILURE_LOG).read_text(encoding="utf-8").splitlines()) == 1
