"""#889: closing an interest kept its pull, and the pull it takes to be researched is the pull it takes to come back. So the
next keyword match brought it straight back. The owner's choice: a closed interest has to earn its way back."""

from __future__ import annotations

import json
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from brain.bridge.provider import FakeProvider
from brain.engines._interests import Interest, InterestSet
from brain.engines.interest_sweep import run_sweep_tick
from brain.engines.research import ResearchEngine
from brain.memory.store import MemoryStore
from brain.search.base import NoopWebSearcher

NOW = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _no_real_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("brain.engines.research.build_tier_provider", lambda *_a, **_k: FakeProvider())


class _Scripted(FakeProvider):
    """Answers with ``replies`` in turn."""

    def __init__(self, *replies: str) -> None:
        super().__init__()
        self._replies = list(replies)

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        return self._replies.pop(0)


def _interest(pull: float, *, status: str = "active") -> Interest:
    return Interest.from_dict({
        "id": "i1", "topic": "tide tables", "pull_score": pull, "scope": "either", "related_keywords": ["tide"], "notes": "",
        "first_seen": "2026-12-01T00:00:00Z", "last_fed": "2026-12-20T00:00:00Z", "last_researched_at": None, "feed_count": 3,
        "source_types": ["manual"], "status": status,
    })


def _saved(path: Path) -> Interest:
    (interest,) = InterestSet.load(path, default_path=path).interests
    return interest


def _close_by_research(folder: Path, path: Path) -> None:
    with closing(MemoryStore(folder / "memories.db")) as store:
        ResearchEngine(
            store=store,
            provider=_Scripted(
                '{"choice": "i1", "why": "curious"}', "NOTES:\nwrapped up\n\nMEMORY:\nI am done with this.\n\nVERDICT:\nclose"
            ),
            searcher=NoopWebSearcher(), persona_name="Canary", persona_system_prompt="You are Canary.", interests_path=path,
            research_log_path=folder / "research_log.json", default_interests_path=path,
        ).run_tick(trigger="manual", days_since_human_override=5.0)


def _close_by_sweep(folder: Path, path: Path) -> None:
    with closing(MemoryStore(folder / "memories.db")) as store:
        run_sweep_tick(
            store=store, provider=_Scripted(json.dumps({"new": [], "retire": ["i1"]})), interests_path=path,
            default_interests_path=path, now=NOW,
        )


def _mentions_until_it_is_back(interests: InterestSet) -> int:
    for n in range(1, 100):
        interests = interests.bump("tide tables", amount=0.1, now=NOW + timedelta(hours=n))
        if interests.interests[0].status == "active":
            return n
    raise AssertionError("it never came back")


@pytest.mark.parametrize("close", [_close_by_research, _close_by_sweep])
def test_a_closed_interest_comes_back_after_about_ten_mentions(tmp_path: Path, close) -> None:
    path = tmp_path / "interests.json"
    InterestSet(interests=(_interest(8.4),)).save(path)
    close(tmp_path, path)
    closed = _saved(path)
    assert (closed.status, closed.pull_score) == ("dormant", 5.0)  # where a new interest starts
    assert _mentions_until_it_is_back(InterestSet(interests=(closed,))) in (10, 11)


@pytest.mark.no_base_failure(reason="a lower pull stays as it is, as before")
def test_closing_never_raises_the_pull(tmp_path: Path) -> None:
    path = tmp_path / "interests.json"
    InterestSet(interests=(_interest(3.2),)).save(path)
    _close_by_sweep(tmp_path, path)
    assert (_saved(path).status, _saved(path).pull_score) == ("dormant", 3.2)


def test_an_interest_closed_before_this_change_has_to_earn_it_too() -> None:
    old = InterestSet(interests=(_interest(8.4, status="dormant"),))
    assert _mentions_until_it_is_back(old) in (10, 11)
