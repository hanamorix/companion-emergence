"""#838 6.5 and 10.1: the settings file's own question and its yes or no, and what a repair of the user's settings tells.

Synthetic names only; ``KINDLED_HOME`` is a tmp dir.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain import tunables
from brain.bridge import server
from brain.engines.heartbeat import HeartbeatConfig
from brain.health import question_notice, unreadable
from brain.initiate.new_sources import load_gate_thresholds
from brain.persona_config import PersonaConfig
from tests.unit.brain.health.test_unreadable_838 import Locked

_FILE = "tunables.toml"
_NOTICE = "tunables.notice.json"
_GOOD = b'"a.n" = 7\n"a.s" = "mine"\n'
_BAD = b'"a.n" = = 7\n"a.s" = "mine"\n'


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    tunables._reset_for_tests()
    tunables.register("a.n", 1)
    tunables.register("a.s", "d")
    yield tmp_path
    tunables._reset_for_tests()


@pytest.fixture
def persona(home):
    folder = home / "personas" / "bob"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def locked(monkeypatch):
    return Locked(monkeypatch)


@pytest.fixture
def imports(monkeypatch):
    """The setting modules are imported before a yes is carried out: only that call can be seen in a test process."""
    calls: list[int] = []
    monkeypatch.setattr(server, "_import_setting_modules", lambda: calls.append(1) or [])
    return calls


def _write(home: Path, data: bytes, *, copy: bytes | None = _GOOD) -> None:
    if copy is not None:
        (home / f"{_FILE}.bak1").write_bytes(copy)
    (home / _FILE).write_bytes(data)
    tunables.reading()


def _state(home: Path) -> str | None:
    path = home / _NOTICE
    return json.loads(path.read_text())["state"] if path.exists() else None


def _answer(persona: Path, answer: str, name: str = _FILE) -> None:
    body = {"question": "replace", "answer": answer, "files": [name]}
    (persona / "question_request_0000000000001.json").write_text(json.dumps(body))


def _info(persona: Path) -> list[str]:
    return [f"{entry['file']}: {entry['why']}" for entry in question_notice.read(persona)["info"]]


@pytest.mark.parametrize(
    "data,copy,state",
    [
        pytest.param(_BAD, _GOOD, "ask", id="damaged-with-a-copy"),
        pytest.param(_BAD, None, "found_once", id="no-copy"),
        pytest.param(_BAD, _BAD, "found_once", id="copy-that-does-not-read"),
    ],
)
def test_a_file_that_does_not_parse_is_asked_about_only_with_a_copy(home, persona, data, copy, state):
    _write(home, data, copy=copy)
    unreadable.run_unreadable_pass(persona)
    assert _state(home) == state
    assert _FILE not in question_notice.read(home)["files"]
    assert (home / _FILE).read_bytes() == data


@pytest.mark.parametrize("linked", [False, True], ids=["file", "link"])
def test_one_that_cannot_be_read_is_asked_about_at_the_second_look_only(home, persona, locked, tmp_path, linked):
    (home / f"{_FILE}.bak1").write_bytes(_GOOD)
    if linked:
        target = tmp_path / "elsewhere.toml"
        target.write_bytes(_GOOD)
        (home / _FILE).symlink_to(target)
    else:
        (home / _FILE).write_bytes(_GOOD)
    locked.lock(home / _FILE)
    tunables.reading()
    assert _state(home) == "found_once"
    unreadable.run_unreadable_pass(persona)
    assert _state(home) == ("found_once" if linked else "ask")


def test_a_no_stays_until_the_next_start_and_a_file_that_is_fine_again_leaves(home, persona):
    _write(home, _BAD)
    _answer(persona, "no")
    unreadable.run_unreadable_pass(persona)
    assert _state(home) == "no" and not list(persona.glob("question_request*"))
    _write(home, _BAD + b'"a.x" = = 1\n')  # edited while the bridge runs: the notice is written again
    unreadable.run_unreadable_pass(persona)
    assert _state(home) == "no" and tunables.current_notice()["line"] == 1
    unreadable.run_unreadable_pass(persona, at_start=True)
    assert _state(home) == "ask"
    _write(home, _GOOD)  # fixed by hand: the next read takes the notice away, so no look is needed
    assert _state(home) is None
    assert (home / _FILE).read_bytes() == _GOOD


def test_a_notice_whose_file_is_gone_leaves(home, persona):
    _write(home, _BAD)
    (home / _FILE).unlink()
    unreadable.run_unreadable_pass(persona)
    assert _state(home) is None


def test_a_value_of_the_wrong_type_is_reported_and_never_asked_about(home, persona):
    _write(home, b'"a.n" = "seven"\n"a.s" = "mine"\n')
    _answer(persona, "yes")
    unreadable.run_unreadable_pass(persona, at_start=True)
    assert tunables.current_notice()["settings"] == ["a.n"]
    assert "state" not in json.loads((home / _NOTICE).read_text())
    assert (home / _FILE).read_bytes().startswith(b'"a.n" = "seven"')


@pytest.mark.parametrize("cannot_be_read", [False, True], ids=["does-not-parse", "cannot-be-read"])
def test_a_yes_repairs_the_file_keeps_the_damaged_one_and_tells(home, persona, locked, imports, cannot_be_read):
    damaged = _BAD.replace(b"mine", b"newer")
    _write(home, damaged)
    if cannot_be_read:
        locked.lock(home / _FILE)
        tunables._reset_values_cache()
        tunables.reading()
        unreadable.run_unreadable_pass(persona)
    _answer(persona, "yes")
    unreadable.run_unreadable_pass(persona, at_start=True)
    locked.unlock()
    # by name: the undamaged line stays; a file that cannot be read gets the whole copy
    assert (home / _FILE).read_bytes().count(b"mine" if cannot_be_read else b"newer") == 1
    assert b'"a.n" = 7' in (home / _FILE).read_bytes()
    assert [p.read_bytes() for p in persona.glob(f"damaged_files/*/{_FILE}")] == [damaged]
    [told] = _info(persona)
    assert ("the whole file was replaced by the last good copy" if cannot_be_read else "a.n is now 7 (from the last good copy)") in told
    assert "damaged_files" in told and f"{_FILE} until 2" in told
    assert _state(home) is None and imports and not list(persona.glob("question_request*"))


def test_a_yes_that_cannot_repair_counts_as_no_and_says_the_line(home, persona, imports):
    _write(home, _BAD)
    (home / f"{_FILE}.bak1").unlink()
    _answer(persona, "yes")
    unreadable.run_unreadable_pass(persona, at_start=True)
    assert _state(home) == "no"
    [told] = _info(persona)
    assert "could not repair your settings file" in told and "line 1" in told and "by hand" in told
    assert (home / _FILE).read_bytes() == _BAD


def test_a_yes_whose_repair_raises_counts_as_no(home, persona, imports, monkeypatch):
    _write(home, _BAD)

    def fail(persona_dir):
        raise RuntimeError("boom")

    monkeypatch.setattr(tunables, "repair_on_yes", fail)
    _answer(persona, "yes")
    unreadable.run_unreadable_pass(persona, at_start=True)
    assert _state(home) == "no" and "boom" in _info(persona)[0]


def test_an_unreadable_persona_notice_does_not_stop_a_starts_look(home, persona, locked, imports):
    question_notice.note(persona / "voice.md", persona)
    locked.lock(persona / "questions.json")
    _write(home, _BAD)
    _answer(persona, "yes")
    assert unreadable.start_look(persona, marked_within_s=60) is True
    assert b'"a.n" = 7' in (home / _FILE).read_bytes()
    assert not list(persona.glob("question_request*"))


_PERSONA = {"provider": "fake", "searcher": "noop", "user_name": "Bob", "last_opened_at": "2026-01-02T00:00:00Z"}


def _damaged_setting(persona: Path, name: str, good: dict, key: str, bad: object, *, copy: bool = True) -> Path:
    path = persona / name
    if copy:
        path.with_name(f"{name}.bak1").write_text(json.dumps(good))
    path.write_text(json.dumps({**good, key: bad}))
    return path


@pytest.mark.parametrize(
    "key,bad,copy,said",
    [
        pytest.param("user_name", 5, True, 'user_name is now "Bob"', id="from-a-backup"),
        pytest.param("provider", "nobody", False, 'provider is now "claude-cli"', id="the-default"),
        pytest.param("last_opened_at", 5, True, None, id="the-apps-own-value"),
    ],
)
def test_a_repaired_setting_of_the_user_is_told_until_closed(persona, key, bad, copy, said):
    path = _damaged_setting(persona, "persona_config.json", _PERSONA, key, bad, copy=copy)
    PersonaConfig.load(path, persona_dir=persona)
    if said is None:
        assert _info(persona) == []
        return
    [told] = _info(persona)
    assert told.startswith("persona_config.json: ") and said in told and "damaged_files" in told
    _answer(persona, "close", "persona_config.json")
    unreadable.run_unreadable_pass(persona)
    assert _info(persona) == []


def test_two_repairs_and_a_failed_replace_are_all_told_and_the_value_is_the_one_in_use(persona):
    (persona / "user_preferences.json").write_text(json.dumps({"dream_every_hours": 5.0}))
    good = {"dream_every_hours": 24.0, "gc_threshold": 0.5}
    for key in ("dream_every_hours", "gc_threshold"):
        path = _damaged_setting(persona, "heartbeat_config.json", good, key, "x")
        HeartbeatConfig.load(path, persona_dir=persona)
    unreadable._could_not(persona, "heartbeat_config.json", "first")
    unreadable._could_not(persona, "heartbeat_config.json", "second")
    told = _info(persona)
    assert len(told) == 3 and "second" in told[2]
    assert "dream_every_hours is now 5.0" in told[0] and "gc_threshold is now 0.5" in told[1]


def test_a_repaired_gate_threshold_is_told_with_the_value_in_use(persona):
    (persona / "gate_thresholds.json").write_text(json.dumps({"meta_max_queue_depth": "x", "research_maturity_min": 0.5}))
    assert load_gate_thresholds(persona).meta_max_queue_depth == 6
    [told] = _info(persona)
    assert told.startswith("gate_thresholds.json: ") and "meta_max_queue_depth is now 6" in told and "damaged_files" in told
    assert "gate_thresholds.json until 2" in told


@pytest.mark.parametrize("notice", [_NOTICE, "questions.json"])
def test_a_damaged_notice_stops_no_look_and_is_not_asked_about(home, persona, imports, notice):
    _write(home, _BAD)
    folder = home if notice == _NOTICE else persona
    (folder / notice).write_bytes(b"\0\0")
    tunables._reset_values_cache()
    tunables.reading()  # a start reads the settings file before its look
    assert unreadable.start_look(persona, marked_within_s=60) is True
    assert _state(home) == "ask"
    for where in (home, persona):
        assert notice not in question_notice.read(where)["files"]
        assert all(entry["file"] != notice for entry in question_notice.read(where)["info"])


def test_a_file_of_which_nothing_reads_is_named_with_its_kept_copy_only(persona):
    path = persona / "persona_config.json"
    path.write_bytes(b"\0\0\0")
    PersonaConfig.load(path, persona_dir=persona)
    [told] = _info(persona)
    assert " is now " not in told and "cannot tell which" in told and "damaged_files" in told


def test_a_repair_of_the_kindleds_own_file_tells_nothing(persona):
    path = persona / "daemon_state.json"
    path.write_bytes(b"\0")
    from brain.engines.daemon_state import load_daemon_state

    load_daemon_state(persona)
    assert list(persona.glob("damaged_files/*/daemon_state.json")) and _info(persona) == []
