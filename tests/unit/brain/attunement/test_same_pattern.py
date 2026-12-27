"""Patterns that mean the same: the job over the stored ones (#854). Fake embedder and model."""
from __future__ import annotations

import contextlib
import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from brain.attunement import same
from brain.attunement.schemas import Evidence, PatternCandidate, pattern_id
from brain.attunement.store import (
    BufferTurn,
    _append_pattern,
    job_rows,
    merge_into_learned,
    read_learned_patterns,
)
from brain.bridge import cli_throttle, model_tier, supervisor
from brain.bridge.central_cadence import JobOutcome
from brain.memory import embeddings, floor_startup

TURNS = [BufferTurn(id="t1", content="Bob says hello")]
# The last word of a description picks its vector: "strolls" is close to "walks" (0.95), the others are far.
VECTORS = {"walks": (1.0, 0, 0), "strolls": (0.95, 0.312, 0), "cooks": (0, 1.0, 0), "naps": (0, 0, 1.0)}


class Fakes:
    """Embedder and model in one: `reply` is what the model says (an exception is raised)."""

    def __init__(self) -> None:
        self.prompts, self.embedded, self.reply, self.ready = [], [], '{"answers":[]}', True

    def embed(self, text: str) -> np.ndarray:
        self.embedded.append(text)
        return np.array(VECTORS[text.split()[-1]])  # "sings" has none: its embedding fails

    def generate(self, user: str, *, system: str) -> str:
        self.prompts.append(user)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    def model_id(self) -> str:
        return "fake-model"

    def provider(self) -> Fakes:
        if not self.ready:
            raise embeddings.EmbeddingNotReadyError("not built")
        return self


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> Fakes:
    fake = Fakes()
    monkeypatch.setattr(same, "_FAILED", set())
    monkeypatch.setattr(embeddings, "get_ready_embedding_provider", fake.provider)
    monkeypatch.setattr(model_tier, "build_tier_provider", lambda *_: fake)
    return fake


def _cand(key: str, word: str, category: str = "tone") -> PatternCandidate:
    return PatternCandidate(category, f"{category}:{key}", f"Bob {word}", [Evidence("Bob", "t1")])


def _store(persona_dir: Path, *cands: PatternCandidate) -> None:
    merge_into_learned(persona_dir, list(cands), TURNS)


def _id(key: str, category: str = "tone") -> str:
    return pattern_id(category, f"{category}:{key}")


def _counts(persona_dir: Path) -> dict[str, int]:
    return {p.canonical_key.split(":")[1]: p.evidence_count for p in read_learned_patterns(persona_dir)}


def _checked(persona_dir: Path) -> set[str]:
    return {row["id"] for row in job_rows(persona_dir, "fake-model") if row["checked"]}


def _answers(*numbers: int) -> str:
    return json.dumps({"answers": [{"n": str(n), "verdict": "Same"} for n in numbers]})


def _run(persona_dir: Path, pause: bool = False) -> bool:
    return same.check_stored(persona_dir, should_pause=lambda: pause)


@pytest.mark.parametrize(
    ("reply", "ready", "judged_same", "checked"),
    [
        pytest.param(_answers(1), True, True, False, id="same"),
        pytest.param('{"answers":[{"n":1,"verdict":"new"}]}', True, False, True, id="new"),
        pytest.param("I cannot say", True, False, True, id="unreadable"),
        pytest.param('{"answers":[{"verdict":"same"}]}', True, False, True, id="no-number"),
        pytest.param(cli_throttle.ThrottleDeferred("not now"), True, False, False, id="deferred"),
        pytest.param(_answers(1), False, False, False, id="model-not-ready"),
    ],
)
def test_the_reply(tmp_path: Path, fakes: Fakes, reply, ready, judged_same, checked) -> None:
    _store(tmp_path, _cand("a", "walks"))
    _store(tmp_path, _cand("b", "walks"))
    fakes.reply, fakes.ready = reply, ready

    with contextlib.suppress(cli_throttle.ThrottleDeferred, embeddings.EmbeddingNotReadyError):
        _run(tmp_path)
    assert (_id("b") in _checked(tmp_path)) is checked
    assert _counts(tmp_path) == ({"a": 2} if judged_same else {"a": 1, "b": 1})


def test_closest_and_cap(tmp_path: Path, fakes: Fakes) -> None:
    _store(tmp_path, _cand("far", "strolls"), _cand("near", "walks"))
    _store(tmp_path, *(_cand(f"c{n}", "walks") for n in range(10)), _cand("other", "walks", "cadence"))
    # A later wording of "near" (as the move of an old file leaves it): the first description is what is compared.
    near = read_learned_patterns(tmp_path)[1]
    _append_pattern(tmp_path, replace(near, description="Bob naps"))

    assert _run(tmp_path)
    assert re.findall(r"PAIR (\d+)", fakes.prompts[0]) == [str(n) for n in range(1, 9)]
    assert "PAIR 1 (tone):\nNEW: c9: Bob walks\nOLD: near: Bob walks" in fakes.prompts[0]
    # The other category had nothing to compare with; the two beyond the cap wait.
    assert _checked(tmp_path) == {_id("other", "cadence"), *(_id(f"c{n}") for n in range(2, 10))}


def test_the_gated_job(tmp_path: Path, fakes: Fakes, monkeypatch: pytest.MonkeyPatch) -> None:
    _store(tmp_path, _cand("a", "walks"), _cand("b", "walks"))
    ready, pause, built = [False], [True], []
    monkeypatch.setattr(embeddings, "embedding_provider_not_ready", lambda: not ready[0])
    monkeypatch.setattr(floor_startup, "request_embedding_build", lambda: built.append(True))
    intervals = dict.fromkeys(
        f"{name}_interval_s"
        for name in "finalize initiate_review maintenance self_model compaction calibration "
        "interest_sweep judge_selftune clustering".split()
    )
    jobs = supervisor._build_gated_jobs(
        persona_dir=tmp_path, provider=fakes, event_bus=None, is_session_busy=None, finalize_after_hours=1,
        intensity_drivers=lambda: None, tick_stats={}, between_items=lambda: pause[0], **intervals,
    )  # fmt: skip
    job = next(j for j in jobs if j.name == "attunement_same_pattern")

    assert job.run() is JobOutcome.SKIPPED and built == [True] and not fakes.embedded
    ready[0] = True
    assert job.run() is JobOutcome.PAUSED and not fakes.prompts
    pause[0] = False
    assert job.run() is JobOutcome.COMPLETED and len(fakes.prompts) == 1
    assert job.run() is JobOutcome.COMPLETED and len(fakes.prompts) == 1  # judged "new": not sent again


def test_stop_between_embeddings(tmp_path: Path, fakes: Fakes, monkeypatch: pytest.MonkeyPatch) -> None:
    _store(tmp_path, _cand("a", "walks"), _cand("b", "cooks"), _cand("c", "naps"))

    assert not same.check_stored(tmp_path, should_pause=lambda: len(fakes.embedded) == 2)
    assert len(fakes.embedded) == 2 and not _checked(tmp_path)
    assert _run(tmp_path)
    assert len(fakes.embedded) == len(set(fakes.embedded)) == 3  # only the rest

    _store(tmp_path, _cand("d", "strolls"))
    monkeypatch.setattr(cli_throttle, "shutdown_requested", lambda: True)  # a closing app embeds nothing
    with pytest.raises(cli_throttle.ShutdownDeferred):
        _run(tmp_path)
    assert len(fakes.embedded) == 3 and _id("d") not in _checked(tmp_path)


def test_stored_job(tmp_path: Path, fakes: Fakes, monkeypatch: pytest.MonkeyPatch) -> None:
    _store(tmp_path, _cand("a", "walks"), _cand("b", "cooks"), _cand("c", "strolls"), _cand("d", "walks"))
    _store(tmp_path, _cand("e", "sings"))
    fakes.reply = _answers(1)

    assert not _run(tmp_path, pause=True)
    assert not fakes.prompts

    @contextlib.contextmanager
    def denied():
        yield False

    with monkeypatch.context() as patch:
        patch.setattr(cli_throttle, "background_slot", denied)
        with pytest.raises(cli_throttle.ThrottleDeferred):
            _run(tmp_path)
    assert not fakes.prompts and _id("d") not in _checked(tmp_path)

    assert _run(tmp_path)
    # Newest first, each against the closest earlier one: "d" goes into "a", not into "c".
    assert fakes.prompts[0].startswith("PAIR 1 (tone):\nNEW: d: Bob walks\nOLD: a: Bob walks\n\nPAIR 2")
    assert _counts(tmp_path) == {"a": 2, "b": 1, "c": 1, "e": 1}
    assert _checked(tmp_path) == {_id("a"), _id("b"), _id("c")}

    assert _run(tmp_path)
    assert len(fakes.prompts) == 1  # checked ids are not sent again
    assert len(fakes.embedded) == len(set(fakes.embedded)) == 5  # once each, the failed one too

    same._FAILED.clear()  # a restart: the vectors are in the rows, only the failed one is tried again
    assert _run(tmp_path)
    assert fakes.embedded[5:] == ["e: Bob sings"]
