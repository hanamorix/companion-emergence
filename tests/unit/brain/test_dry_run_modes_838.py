"""#838 S99, A-21: the eight `--dry-run` commands read every file of a persona without repairing it, name each file their reads found
damaged, and offer once to repair; a no, or no terminal, leaves the folder as it was; a yes repairs each file and keeps the damaged bytes aside.

Synthetic persona Bob (``tests/dry_run_support.py``); every JSON file damaged with a valid ``.bak1`` beside it. The expected set of each mode is the
files that mode reads (measured with the persona's reads recorded in the oracle below), not the files that exist.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from brain import dev_constants
from brain.bridge import stop_watch
from brain.cli import main
from brain.emotion import vocabulary
from brain.health import json_io
from tests.dry_run_support import DAMAGED_BYTES, build_persona, damage_all, folder_listing

_COMMON = {"persona_config.json", "emotion_vocabulary.json"}
_ROUTES = {
    "dream": (["dream", "--persona", "bob", "--dry-run"], _COMMON),
    "heartbeat": (
        ["heartbeat", "--persona", "bob", "--trigger", "manual", "--dry-run"],
        _COMMON
        | {
            "heartbeat_config.json",
            "user_preferences.json",
            "heartbeat_state.json",
            "interests.json",
            "reflex_arcs.json",
            "reflex_log.json",
            "research_log.json",
            "bridge.json",
        },
    ),
    "reflex": (
        ["reflex", "--persona", "bob", "--trigger", "manual", "--dry-run"],
        _COMMON | {"reflex_arcs.json", "reflex_log.json", "bridge.json"},
    ),
    "research": (
        ["research", "--persona", "bob", "--trigger", "manual", "--dry-run"],
        _COMMON | {"heartbeat_config.json", "user_preferences.json", "interests.json", "research_log.json"},
    ),
    "soul review": (["soul", "review", "--persona", "bob", "--dry-run"], _COMMON),
    "backfill": (
        ["memory", "backfill-extraction", "--persona", "bob", "--dry-run"],
        {"persona_config.json", "extraction_chunked_since.json"},
    ),
}
_SOUL_ALLOWED = {"soul_audit.jsonl", "soul_audit.jsonl.lock"}  # B11 Q1: the audit rows a soul review dry run is documented to write


@pytest.fixture(autouse=True)
def _fresh_vocabulary_copy() -> Iterator[None]:
    vocabulary.clear_file_copy()
    yield
    vocabulary.clear_file_copy()


@pytest.fixture
def persona(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = build_persona(tmp_path, monkeypatch)
    (path / "soul_candidates.jsonl").write_text(
        json.dumps({"id": "c1", "text": "Bob and the garden", "label": "t", "importance": 7.0, "queued_at": "2026-12-01T00:00:00+00:00", "source": "t", "status": "auto_pending"})
        + "\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def persona_reads(monkeypatch: pytest.MonkeyPatch, persona: Path) -> list[Path]:
    """The oracle: every `json_io._read` of a file inside the persona folder (a repairing or plain whole-file read, never the walk)."""
    seen: list[Path] = []
    real = json_io._read

    def spy(path, *args, **kwargs):
        if Path(path).is_relative_to(persona):
            seen.append(Path(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(json_io, "_read", spy)
    return seen


def _answer(monkeypatch: pytest.MonkeyPatch, how: str, *, terminal: bool = True) -> None:
    """``how`` is what is typed; ``terminal`` is whether there is one to ask on (CI has none, a developer's shell may)."""
    monkeypatch.setattr(stop_watch, "_interactive", lambda: terminal)

    def fake_input(prompt: str = "") -> str:
        if how == "eof":
            raise EOFError
        if how == "oserror":
            raise OSError("reading from stdin while output is captured")
        return how  # "n" or "y"

    monkeypatch.setattr("builtins.input", fake_input)


@pytest.mark.large_grid(reason="each dry-run command is a different code path, and A-21 asks each for a no and for no terminal (a yes with none, end of input, no stdin)", ids=24)
@pytest.mark.parametrize("how", ["n", "eof", "oserror", "no-terminal"])
@pytest.mark.parametrize("mode", list(_ROUTES))
def test_a_dry_run_names_each_damaged_file_and_changes_nothing_when_not_told_to_repair(
    mode: str, how: str, persona: Path, persona_reads: list[Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    argv, expected = _ROUTES[mode]
    damage_all(persona)
    home = persona.parents[1]  # the persona folder and everything else under the data home
    before = folder_listing(home)
    _answer(monkeypatch, "y" if how == "no-terminal" else how, terminal=how != "no-terminal")
    main(argv)
    err = capsys.readouterr().err
    after = folder_listing(home)
    if mode == "soul review":
        after = [row for row in after if row[0] not in {f"personas/bob/{name}" for name in _SOUL_ALLOWED}]
    assert after == before
    assert persona_reads == []  # every whole-file read of the dry run was the walk
    for name in sorted(expected):
        assert any(name in line and "not repaired" in line for line in err.splitlines()), (name, err)
    others = {p.name for p in persona.glob("*.json")} - expected
    assert not [n for n in others if n in err]


@pytest.mark.parametrize("mode", list(_ROUTES))
def test_a_yes_repairs_each_named_file_and_keeps_the_damaged_bytes_aside(
    mode: str, persona: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    argv, expected = _ROUTES[mode]
    valid = {n: json.loads((persona / (n + ".bak1")).read_text(encoding="utf-8")) for n in expected}
    damage_all(persona)
    _answer(monkeypatch, "y")
    main(argv)
    for name in expected:
        assert json.loads((persona / name).read_text(encoding="utf-8")) == valid[name]
        kept = list((persona / "damaged_files").rglob(name))
        assert [k.read_bytes() for k in kept] == [DAMAGED_BYTES], name


@pytest.mark.no_base_failure(reason="on base a dry run never asks; this keeps it true now that a dry run can ask")
@pytest.mark.parametrize("mode", ["dream", "heartbeat", "reflex", "research", "soul review", "backfill"])
def test_a_dry_run_over_a_healthy_persona_asks_nothing(
    mode: str, persona: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(prompt: str = "") -> str:
        raise AssertionError(f"asked: {prompt}")

    monkeypatch.setattr(stop_watch, "_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", refuse)
    main(_ROUTES[mode][0])
    assert "not repaired" not in capsys.readouterr().err


def test_a_heartbeat_dry_run_with_a_growth_tick_due_reads_bridge_json_by_the_walk(
    persona: Path, monkeypatch: pytest.MonkeyPatch, persona_reads: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """The growth tick asks the bridge for her vocabulary: with reflex and research off, that is the only read of bridge.json."""
    (persona / "heartbeat_config.json").write_text(json.dumps({"reflex_enabled": False, "research_enabled": False}), encoding="utf-8")
    (persona / "bridge.json").write_bytes(DAMAGED_BYTES)
    before = folder_listing(persona)
    _answer(monkeypatch, "n")
    main(_ROUTES["heartbeat"][0])
    assert folder_listing(persona) == before
    assert persona_reads == []
    assert "bridge.json" in capsys.readouterr().err


def test_a_soul_review_dry_run_writes_its_audit_rows_and_nothing_else(
    persona: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """B11 Q1: the audit rows (and the lock every append takes) are the documented output; no candidates lock, no parse-failure row."""
    before = {row[0] for row in folder_listing(persona)}
    main(_ROUTES["soul review"][0])
    rows = [json.loads(line) for line in (persona / "soul_audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows and rows[-1]["dry_run"] is True and rows[-1]["parse_error"]  # the fake model's reply does not parse: the path was exercised
    assert {row[0] for row in folder_listing(persona)} - before == _SOUL_ALLOWED


def test_the_backfill_dry_run_names_a_damaged_rolled_to_file_it_follows(
    persona: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A session rolled into a successor: the planner follows ``<sid>.rolled_to``, and a damaged one is read by the walk and named."""
    active = persona / "active_conversations"
    active.mkdir()
    rows = [
        {"ts": f"2026-08-03T19:{m:02d}:00+00:00", "speaker": "user" if m % 2 else "assistant", "text": f"line {m} " + "word " * 40, "session_id": "sess1"}
        for m in range(10)
    ]
    (active / "sess1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (active / "sess1.cursor").write_text("2026-08-03T19:59:00+00:00", encoding="utf-8")
    rolled = active / "sess1.rolled_to"
    rolled.write_text(json.dumps({"successor": "sess2"}), encoding="utf-8")
    rolled.with_name("sess1.rolled_to.bak1").write_bytes(rolled.read_bytes())
    rolled.write_bytes(DAMAGED_BYTES)
    before = folder_listing(persona)
    _answer(monkeypatch, "n")
    main(_ROUTES["backfill"][0])
    assert folder_listing(persona) == before
    assert "sess1.rolled_to" in capsys.readouterr().err


@pytest.mark.no_base_failure(reason="a real run took this lock on base; the dry run's skip of it must not spread to the real run")
def test_a_real_soul_review_takes_the_candidates_lock(persona: Path) -> None:
    from brain.bridge.provider import FakeProvider
    from brain.memory.store import MemoryStore
    from brain.soul.review import review_pending_candidates
    from brain.soul.store import SoulStore

    store, soul_store = MemoryStore(db_path=persona / "memories.db"), SoulStore(str(persona / "crystallizations.db"))
    try:
        review_pending_candidates(persona, store=store, soul_store=soul_store, provider=FakeProvider(), dry_run=False)
    finally:
        store.close()
        soul_store.close()
    assert (persona / "soul_candidates.jsonl.lock").exists()


def test_a_research_dry_run_does_not_seed_interests_and_says_so(
    persona: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """B11 Q3: with no interest defined and a voice.md, a dry run makes no model call and writes no interests.json."""
    from brain.bridge.provider import FakeProvider

    (persona / "interests.json").write_text(json.dumps({"version": 1, "interests": []}), encoding="utf-8")
    (persona / "voice.md").write_text("Bob's companion likes gardens and old maps.\n", encoding="utf-8")
    calls: list[str] = []
    monkeypatch.setattr(FakeProvider, "generate", lambda self, prompt, *, system=None: calls.append(prompt) or "[]")
    before = folder_listing(persona)
    main(_ROUTES["research"][0])
    assert calls == []
    assert folder_listing(persona) == before
    assert "voice.md" in capsys.readouterr().err


def test_a_dry_run_that_calls_the_model_names_a_damaged_usage_counter_and_does_not_count_over_it(
    persona: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """B11 Q4: the counter is read without repair; a damaged one is named (a yes repairs it) and the call goes uncounted."""
    from brain.bridge import call_counter
    from brain.bridge.chat import ChatResponse
    from brain.bridge.provider import OllamaProvider

    # the persona's provider is ollama, whose `generate` counts the call and then chats (stubbed: no network)
    config = json.loads((persona / "persona_config.json").read_text(encoding="utf-8"))
    (persona / "persona_config.json").write_text(json.dumps({**config, "provider": "ollama"}), encoding="utf-8")
    monkeypatch.setattr(OllamaProvider, "chat", lambda self, messages, **_kw: ChatResponse(content="not a decision"))
    counts = call_counter.counts_path()
    counts.parent.mkdir(parents=True, exist_ok=True)
    good = {"days": {}}
    counts.write_text(json.dumps(good), encoding="utf-8")
    counts.with_name(counts.name + ".bak1").write_text(json.dumps(good), encoding="utf-8")

    main(_ROUTES["soul review"][0])  # a healthy counter: the dry run's call is counted as every call is
    assert call_counter.today_total() == 1

    counts.write_bytes(DAMAGED_BYTES)
    _answer(monkeypatch, "n")
    main(_ROUTES["soul review"][0])
    assert counts.read_bytes() == DAMAGED_BYTES  # not written over by the count
    assert "background_calls.json" in capsys.readouterr().err

    _answer(monkeypatch, "y")
    main(_ROUTES["soul review"][0])
    assert json.loads(counts.read_text(encoding="utf-8")) == good  # a yes repaired it from the backup


@pytest.mark.no_base_failure(reason="`nell interest list` repaired on base too (B6: no read-only argument outside a dry run); this keeps it so")
def test_interest_list_is_not_a_dry_run_and_repairs(persona: Path, capsys: pytest.CaptureFixture[str]) -> None:
    valid = json.loads((persona / "interests.json.bak1").read_text(encoding="utf-8"))
    (persona / "interests.json").write_bytes(DAMAGED_BYTES)
    assert main(["interest", "list", "--persona", "bob"]) == 0
    assert json.loads((persona / "interests.json").read_text(encoding="utf-8")) == valid


def test_refusing_a_second_bridge_with_no_record_left_does_not_crash(persona: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from brain.bridge import daemon, state_file

    (persona / "bridge.json").unlink()
    assert state_file.read(persona) is None
    assert daemon._refuse_already_running(persona, {}) == 2
    assert "bridge already running" in capsys.readouterr().err


def test_a_dry_run_that_is_refused_still_names_what_it_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A persona that is not switched over refuses the dry run (exit 2) after its routing read; the report and the offer still come."""
    unswitched = build_persona(tmp_path, monkeypatch, switched=False)
    damage_all(unswitched)
    _answer(monkeypatch, "n")
    assert main(_ROUTES["dream"][0]) == 2
    assert "persona_config.json" in capsys.readouterr().err


_DATABASE_ROUTES = {mode: argv for mode, (argv, _expected) in _ROUTES.items()} | {"recover": ["recover", "--persona", "bob", "--dry-run"]}


@pytest.mark.large_grid(reason="each dry-run command opens its stores by its own path, and a missing database and a missing change log are made by different code", ids=14)
@pytest.mark.parametrize("held", ["no-databases", "databases-with-no-change-log"])
@pytest.mark.parametrize("mode", list(_DATABASE_ROUTES))
def test_a_dry_run_creates_no_database(mode: str, held: str, persona: Path) -> None:
    """3.6: a dry run writes nothing, so it makes no store's database and no change log or counter beside one."""
    shutil.rmtree(persona / dev_constants.CHANGE_LOG_DIRNAME)
    for database in persona.glob("*.db*"):
        if held == "no-databases":
            if not (mode == "recover" and database.name == "memories.db"):  # recover takes a persona for one by that file
                database.unlink()
        elif database.suffix == ".db":
            with closing(sqlite3.connect(database)) as conn:
                conn.execute("DROP TABLE IF EXISTS change_counter")
                conn.commit()
    before = {row[0] for row in folder_listing(persona)}

    main(_DATABASE_ROUTES[mode])

    assert {row[0] for row in folder_listing(persona)} - before - _SOUL_ALLOWED == set()
    if held != "no-databases":
        for database in persona.glob("*.db"):
            with closing(sqlite3.connect(database)) as conn:
                assert conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'change_counter'").fetchone() is None, database


@pytest.mark.no_base_failure(reason="neither command reads a persona file, so on base they already leave the folder as it was (A-21 for these two modes)")
def test_service_install_and_recover_dry_runs_read_no_persona_file(
    persona: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], persona_reads: list[Path]
) -> None:
    """Neither reads a whole-file persona JSON, so neither names anything or asks (the folder is unchanged, as A-21 says)."""
    from brain import cli

    class _Backend:
        class ConfigError(ValueError):
            pass

        class CommandError(RuntimeError):
            pass

        def resolve_nell_path(self, explicit=None):
            return Path("/bin/true")

        def render_service_config(self, **_kw):
            return "config\n"

    monkeypatch.setattr("brain.service.current_platform", lambda: "darwin")
    monkeypatch.setattr("brain.service.current_backend", lambda: _Backend())
    damage_all(persona)
    before = folder_listing(persona)
    monkeypatch.setattr(stop_watch, "_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt="": (_ for _ in ()).throw(AssertionError("asked")))
    cli.main(["service", "install", "--persona", "bob", "--dry-run"])
    cli.main(["recover", "--persona", "bob", "--dry-run"])
    assert folder_listing(persona) == before
    assert persona_reads == []
    assert "not repaired" not in capsys.readouterr().err
