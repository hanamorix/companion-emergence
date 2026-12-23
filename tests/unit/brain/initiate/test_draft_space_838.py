"""``draft_space.md`` on the shared text read, repaired block by block (#838 3.10, 7.5; rows A-24 and A-74).

Synthetic persona and texts only.
"""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain.health import json_io
from brain.initiate import draft
from brain.initiate.reflection import DDecision, demote_to_draft_space
from brain.initiate.schemas import InitiateCandidate, SemanticContext
from brain.utils.file_lock import LockTimeoutError

NOW = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)


def _demoted(n: int) -> str:
    return (
        f"---\ndemoted_by: d_reflection\ndemoted_at: 2026-12-02T10:00:00\nd_reason: \"not now\"\nsource: dream\n"
        f"source_id: {n}\ncandidate_id: c{n}\n---\n(candidate c{n} from dream; subject-extraction skipped because D filtered)\n\n"
    )


_BLOCKS = [
    "written by hand\n\n",
    "## 2026-12-01 10:00 (reflex)\n\nfirst body, café\n\n",
    _demoted(2),
    "## 2026-12-03 11:30 (dream)\n\nsecond body, a line that goes on for a while\n\n",
    "## 2026-12-05 09:15 (reflex)\n\nnewest body\n\n",
]
_FULL = "".join(_BLOCKS).encode("utf-8")
_STARTS = [len("".join(_BLOCKS[:n]).encode("utf-8")) for n in range(len(_BLOCKS))]
_HEAD, _DEM = _STARTS[3], _STARTS[2]
#: case -> ((offset, how many, byte) per damaged run, the blocks left out when no backup has them)
_DAMAGE: dict[str, tuple[list[tuple[int, int, bytes]], set[int]]] = {
    "in-a-middle-block": ([(_HEAD + 40, 1, b"\xff")], {3}),
    "in-a-heading": ([(_HEAD + 5, 1, b"\xff")], {3}),
    "at-a-headings-start": ([(_HEAD, 1, b"\xff")], {3}),
    "in-the-dashes": ([(_DEM + 1, 1, b"\xff")], {2}),
    "before-the-first-block": ([(3, 1, b"\0")], {0}),
    "right-after-a-block": ([(_HEAD - 2, 1, b"\0")], {2}),
    "over-a-heading-line": ([(_HEAD, 27, b"\0")], {2, 3}),  # not certain: one damaged block with the one before
    "over-the-demoted-start": ([(_DEM, 30, b"\0")], {1, 2}),
    "over-the-empty-lines-before-one": ([(_HEAD - 2, 2, b"\0")], {2}),
    "inside-a-body": ([(_HEAD + 35, 8, b"\0")], {3}),
    # several damaged bytes in a start line, still certain
    "heading-sign-and-a-digit-show": ([(_HEAD + 2, 2, b"\xff")], {3}),  # the space and the date's first digit
    "heading-only-the-date-stands": ([(_HEAD, 2, b"\0")], {3}),
    "demoted-sign-and-a-letter-show": ([(_DEM + 5, 2, b"\xff")], {2}),
    "demoted-only-the-word-stands": ([(_DEM, 2, b"\0")], {2}),
    # not certain: the sign with no digit or letter, or a digit or letter with no sign, and the date or the word broken
    "heading-sign-alone": ([(_HEAD + 3, 16, b"\0")], {2, 3}),
    "heading-digits-without-the-sign": ([(_HEAD, 2, b"\0"), (_HEAD + 3, 1, b"\0")], {2, 3}),
    "demoted-dashes-alone": ([(_DEM + 4, 10, b"\0")], {1, 2}),
    "demoted-letters-without-the-dashes": ([(_DEM, 3, b"\0"), (_DEM + 4, 1, b"\0")], {1, 2}),
}


@pytest.fixture
def persona(tmp_path: Path) -> Path:
    path = tmp_path / "Bob"
    path.mkdir()
    return path


def _file(persona: Path, live: bytes | None = None, backup: str | None = None) -> Path:
    path = persona / "draft_space.md"
    if live is not None:
        path.write_bytes(live)
    if backup is not None:
        path.with_name(path.name + ".bak1").write_text(backup, encoding="utf-8", newline="\n")
    return path


def _damaged(runs: list[tuple[int, int, bytes]]) -> bytes:
    live = _FULL
    for at, width, byte in runs:
        live = live[:at] + byte * width + live[at + width :]
    return live


def _kept(persona: Path) -> list[bytes]:
    return [p.read_bytes() for p in (persona / "damaged_files").rglob("*") if p.is_file() and not p.name.endswith(".lock")]


def _draft_append(persona: Path, body: str = "added", stamp: datetime = NOW) -> None:
    draft.append_draft_fragment(persona, timestamp=stamp.isoformat(), source="dream", body=body)


def _demote_append(persona: Path) -> None:
    candidate = InitiateCandidate(
        candidate_id="c9", ts=NOW.isoformat(), kind="message", source="dream", source_id="9",
        semantic_context=SemanticContext(),
    )
    decision = DDecision(candidate_index=1, decision="filter", reason="not now", confidence="high")
    demote_to_draft_space(persona, candidate=candidate, decision=decision, now=NOW)


#: appender -> (call, a string only its block holds)
_APPENDERS = {"draft": (_draft_append, "## 2026-12-06 12:00 (dream)"), "demote": (_demote_append, "candidate_id: c9")}


@pytest.mark.large_grid(reason="A-74: each damage position, with a backup and without one", ids=36)
@pytest.mark.parametrize("backup", [True, False], ids=["backup", "no-backup"])
@pytest.mark.parametrize("case", list(_DAMAGE))
def test_a_damaged_draft_space_keeps_its_good_blocks_and_takes_the_rest_from_the_backup(
    persona: Path, case: str, backup: bool
) -> None:
    runs, hurt = _DAMAGE[case]
    live = _damaged(runs)
    older = "".join(_BLOCKS[:-1])  # the chain holds the file as it was before its latest block
    _file(persona, live, older if backup else None)
    got = draft.read_draft_space(persona)
    assert got == "".join(b for n, b in enumerate(_BLOCKS) if (backup and n < 4) or n not in hurt)
    assert _kept(persona) == [live]


def test_a_repair_row_names_a_draft_block_by_its_number_and_never_its_words(persona: Path) -> None:
    _file(persona, _damaged(_DAMAGE["in-a-middle-block"][0]), "".join(_BLOCKS[:-1]))
    draft.read_draft_space(persona)
    log = (persona / "heartbeats.log.jsonl").read_text(encoding="utf-8")
    assert "put back: block 4 (bak1)" in json.dumps([json.loads(line) for line in log.splitlines()], ensure_ascii=False)
    for words in ("written by hand", "first body", "second body", "newest body"):
        assert words not in log


def test_the_review_reads_every_fragment_of_a_damaged_draft_space(persona: Path) -> None:
    _file(persona, _damaged(_DAMAGE["in-a-middle-block"][0]), "".join(_BLOCKS[:-1]))
    fragments = draft.read_drafts_since(persona, "2000-01-01T00:00:00")
    assert [f.ts for f in fragments] == ["2026-12-01 10:00", "2026-12-03 11:30", "2026-12-05 09:15"]
    assert fragments[1].body == "second body, a line that goes on for a while"


def test_a_read_of_a_missing_draft_space_writes_nothing(persona: Path) -> None:
    assert draft.read_draft_space(persona) == ""
    assert draft.read_drafts_since(persona, "2000-01-01T00:00:00") == []
    assert not (persona / "draft_space.md").exists()


@pytest.mark.parametrize("name", list(_APPENDERS))
def test_an_appender_repairs_the_file_then_adds_its_block_through_the_chain(persona: Path, name: str) -> None:
    append, marker = _APPENDERS[name]
    live = _damaged(_DAMAGE["in-a-middle-block"][0])
    path = _file(persona, live, "".join(_BLOCKS[:-1]))
    append(persona)
    got = path.read_text(encoding="utf-8")
    assert got.startswith("".join(_BLOCKS)) and marker in got[len("".join(_BLOCKS)) :]
    assert path.with_name(path.name + ".bak1").read_text(encoding="utf-8") == "".join(_BLOCKS)
    assert _kept(persona) == [live]


@pytest.mark.parametrize(
    "first, second, same_header",
    [("draft", "demote", False), ("demote", "draft", False), ("draft", "draft", True)],
    ids=["draft-then-demote", "demote-then-draft", "same-header-twice"],
)
def test_two_appenders_at_once_lose_no_block(
    persona: Path, monkeypatch: pytest.MonkeyPatch, first: str, second: str, same_header: bool
) -> None:
    saving, arrived, release = threading.Event(), threading.Event(), threading.Event()
    real, real_lock = draft.save_with_backup_text, draft.file_lock
    one = threading.Thread(target=_APPENDERS[first][0], args=(persona,))
    two = threading.Thread(target=_APPENDERS[second][0], args=(persona,))

    def held_save(*args, **kwargs):
        if not saving.is_set():
            saving.set()
            release.wait(10)
        real(*args, **kwargs)

    def seen_lock(path):
        if threading.current_thread() is two:
            arrived.set()
        return real_lock(path)

    monkeypatch.setattr(draft, "save_with_backup_text", held_save)
    monkeypatch.setattr(draft, "file_lock", seen_lock)
    one.start()
    assert saving.wait(10)
    two.start()
    assert arrived.wait(10)  # the second appender is at the lock while the first is still saving
    release.set()
    one.join(10)
    two.join(10)

    got = (persona / "draft_space.md").read_text(encoding="utf-8")
    assert got.count(_APPENDERS[first][1]) == 1
    assert got.count(_APPENDERS[second][1]) == 1
    if same_header:
        assert got.count("added") == 1


def test_the_heal_of_an_append_runs_inside_the_files_lock(persona: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    order: list[str] = []
    real_lock, real_guard = draft.file_lock, json_io._heal_guard

    @contextmanager
    def lock(path):
        with real_lock(path):
            order.append("file")
            yield
            order.append("file-released")

    @contextmanager
    def guard(path):
        order.append("heal")
        with real_guard(path) as locked:
            yield locked

    monkeypatch.setattr(draft, "file_lock", lock)
    monkeypatch.setattr(json_io, "_heal_guard", guard)
    _file(persona, _damaged(_DAMAGE["in-a-middle-block"][0]))
    _draft_append(persona)
    assert order == ["file", "heal", "file-released"]


def test_an_appender_that_cannot_lock_logs_and_drops_its_block(
    persona: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    @contextmanager
    def refused(path):
        raise LockTimeoutError(f"could not lock {path}")
        yield

    monkeypatch.setattr(draft, "file_lock", refused)
    path = _file(persona, _FULL)
    for append, _ in _APPENDERS.values():
        caplog.clear()
        append(persona)
        assert path.read_bytes() == _FULL
        assert "failed for" in caplog.text
