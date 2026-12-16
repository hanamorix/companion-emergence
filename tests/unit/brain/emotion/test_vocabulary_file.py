"""Tests for brain.emotion.vocabulary_file: the one writer of her vocabulary file (#741, #801 section 4)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from brain import dev_constants
from brain.emotion import vocabulary, vocabulary_file
from brain.emotion.vocabulary_file import NameResult
from brain.health.json_io import JsonFileError, Recovery
from brain.health.reconstruct import PLACEHOLDER_DECAY_DAYS, PLACEHOLDER_DESCRIPTION
from brain.utils import file_lock
from tests.home_support import home_is_tmp_path  # noqa: F401  (a fixture, used by name)

pytestmark = pytest.mark.usefixtures("home_is_tmp_path")  # a heal applies 5.1's root order: the test's files are under the data home


def _entry(name: str, desc: str = "a real description", half: float | None = 45.0) -> dict:
    return {
        "name": name,
        "description": desc,
        "category": "persona_extension",
        "decay_half_life_days": half,
        "intensity_clamp": 10.0,
    }


def _stub(name: str) -> dict:
    return _entry(name, PLACEHOLDER_DESCRIPTION, PLACEHOLDER_DECAY_DAYS)


def _write(tmp_path: Path, entries: list) -> Path:
    path = tmp_path / "emotion_vocabulary.json"
    path.write_text(json.dumps({"version": 1, "emotions": entries}), encoding="utf-8")
    return path


def _read(path: Path) -> list:
    return json.loads(path.read_text(encoding="utf-8"))["emotions"]


@pytest.fixture
def writes(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Every `write_json` the shared module makes, with its keyword arguments; the real write still happens."""
    calls: list[dict] = []
    real = vocabulary_file.write_json

    def spy(path, data, **kwargs):
        calls.append({"path": path, **kwargs})
        return real(path, data, **kwargs)

    monkeypatch.setattr(vocabulary_file, "write_json", spy)
    return calls


# ---------------------------------------------------------------------------------------------
# add
# ---------------------------------------------------------------------------------------------


def test_add_appends_a_new_name_under_its_tidied_form_with_default_fields_and_registers_it(tmp_path: Path, writes) -> None:
    path = _write(tmp_path, [_entry("existing one")])
    [res] = vocabulary_file.add(path, [("Fresh Feeling", None)])
    assert res == NameResult("Fresh Feeling", "fresh_feeling", "used", True)
    assert _read(path)[-1] == {
        "name": "fresh_feeling",
        "description": PLACEHOLDER_DESCRIPTION,
        "category": "persona_extension",
        "decay_half_life_days": PLACEHOLDER_DECAY_DAYS,
        "intensity_clamp": 10.0,
    }
    assert vocabulary.get("fresh_feeling") is not None
    assert len(writes) == 1


def test_add_takes_the_given_fields_over_the_defaults(tmp_path: Path) -> None:
    path = _write(tmp_path, [])
    vocabulary_file.add(path, [("wistful", {"description": "a soft longing", "decay_half_life_days": 7.0, "name": "ignored"})])
    entry = _read(path)[0]
    assert (entry["name"], entry["description"], entry["decay_half_life_days"]) == ("wistful", "a soft longing", 7.0)
    assert vocabulary.get("wistful").description == "a soft longing"


def test_add_of_a_name_already_in_the_file_is_used_under_the_file_spelling_and_writes_nothing(tmp_path: Path, writes) -> None:
    path = _write(tmp_path, [_entry("Quiet Dread Add")])
    before = path.read_bytes()
    [res] = vocabulary_file.add(path, [("quiet_dread_add", None)])
    assert res == NameResult("quiet_dread_add", "Quiet Dread Add", "used", False)
    assert path.read_bytes() == before
    assert writes == []


def test_add_of_a_name_whose_file_entry_the_registry_skips_is_used_and_says_why_once(tmp_path: Path, caplog, writes) -> None:
    bad = _entry("Half Written Add")
    del bad["description"]  # fails `_entry_to_emotion`, so the registry skips it
    path = _write(tmp_path, [bad])
    before = path.read_bytes()
    with caplog.at_level(logging.DEBUG, logger=vocabulary_file.logger.name):
        [first] = vocabulary_file.add(path, [("half_written_add", None)])
        [second] = vocabulary_file.add(path, [("half_written_add", None)])
    assert first == second == NameResult("half_written_add", "Half Written Add", "used", False)
    assert path.read_bytes() == before and writes == []
    assert vocabulary.get("half_written_add") is None
    warned = [r for r in caplog.records if r.levelno == logging.WARNING and "not registered" in r.getMessage()]
    assert len(warned) == 1
    assert "description" in warned[0].getMessage() and path.name in warned[0].getMessage()


def test_add_of_a_numeric_name_finds_the_entry_the_registry_holds_under_str_of_it(tmp_path: Path) -> None:
    numeric = _entry("placeholder")
    numeric["name"] = 5
    path = _write(tmp_path, [numeric])
    vocabulary_file.reload(path)
    assert vocabulary.get("5") is not None  # the registry registers str(name)
    [res] = vocabulary_file.add(path, [("5", None)])
    assert res == NameResult("5", "5", "used", False)
    assert len(_read(path)) == 1


def test_the_registry_is_changed_after_the_file_is_written_and_inside_the_file_lock(tmp_path: Path, monkeypatch) -> None:
    path = _write(tmp_path, [])
    seen: dict = {}
    real = vocabulary_file._register_new

    def probe(entry: dict) -> None:
        seen["file_had_it"] = [e["name"] for e in _read(path)] == [entry["name"]]
        with file_lock.file_lock(path, blocking=False) as acquired:  # still held by this very transaction
            seen["lock_held"] = not acquired
        real(entry)

    monkeypatch.setattr(vocabulary_file, "_register_new", probe)
    vocabulary_file.add(path, [("ordered one", None)])
    assert seen == {"file_had_it": True, "lock_held": True}
    assert vocabulary.get("ordered_one") is not None


def test_an_error_in_the_registry_step_is_raised_and_is_not_reported_as_a_failed_write(tmp_path: Path, monkeypatch) -> None:
    path = _write(tmp_path, [])

    def broken(emotion):
        raise RuntimeError("registry bug")

    monkeypatch.setattr(vocabulary, "register", broken)
    with pytest.raises(RuntimeError, match="registry bug"):
        vocabulary_file.add(path, [("registry broken", None)])
    assert [e["name"] for e in _read(path)] == ["registry_broken"]  # the file is written
    with file_lock.file_lock(path, blocking=False) as acquired:  # and its lock was released
        assert acquired


def test_add_dedupes_against_the_file_not_the_registry(tmp_path: Path) -> None:
    """A name the registry holds (a persona extension) that her file does not hold is added to the file."""
    vocabulary.register(vocabulary.Emotion("held in registry", "d", "persona_extension", 5.0))
    try:
        path = _write(tmp_path, [])
        [res] = vocabulary_file.add(path, [("held in registry", None)])
        assert res.changed and [e["name"] for e in _read(path)] == ["held_in_registry"]
    finally:
        vocabulary._unregister("held in registry")


@pytest.mark.parametrize("raw", ["joy", "Joy", "  JOY  ", "contentment"])
def test_add_refuses_a_core_feeling_and_writes_nothing(tmp_path: Path, raw: str, writes) -> None:
    """Spec section 8, criterion 9: a core feeling is never written to her file (`refused`)."""
    path = _write(tmp_path, [_entry("other keep")])
    [res] = vocabulary_file.add(path, [(raw, {"description": "mine"})])
    assert res == NameResult(raw, None, "refused")
    assert writes == [] and [e["name"] for e in _read(path)] == ["other keep"]


def test_a_mixed_add_writes_the_new_name_and_refuses_the_core_one(tmp_path: Path) -> None:
    path = _write(tmp_path, [])
    results = vocabulary_file.add(path, [("joy", None), ("new one", None)])
    assert [r.outcome for r in results] == ["refused", "used"]
    assert [e["name"] for e in _read(path)] == ["new_one"]


def test_add_of_a_core_name_alone_creates_no_file(tmp_path: Path) -> None:
    path = tmp_path / "emotion_vocabulary.json"
    assert vocabulary_file.add(path, [("calm", None)])[0].outcome == "refused"
    assert not path.exists()


@pytest.mark.parametrize("bad", ["", "---", "x" * 101])
def test_add_refuses_a_name_the_gate_refuses_and_writes_nothing(tmp_path: Path, bad: str, writes) -> None:
    path = _write(tmp_path, [_entry("keep me")])
    before = path.read_bytes()
    assert vocabulary_file.add(path, [(bad, None)]) == [NameResult(bad, None, "refused")]
    assert path.read_bytes() == before and writes == []


def test_add_accepts_a_100_character_name(tmp_path: Path) -> None:
    path = _write(tmp_path, [])
    [res] = vocabulary_file.add(path, [("y" * 100, None)])
    assert res.outcome == "used" and res.changed


def test_add_of_a_batch_is_one_write_and_keeps_the_order_of_the_results(tmp_path: Path, writes) -> None:
    path = _write(tmp_path, [])
    results = vocabulary_file.add(path, [("one add", None), ("---", None), ("two add", None), ("one_add", None)])
    assert [(r.outcome, r.spelling, r.changed) for r in results] == [
        ("used", "one_add", True),
        ("refused", None, False),
        ("used", "two_add", True),
        ("used", "one_add", False),
    ]
    assert [e["name"] for e in _read(path)] == ["one_add", "two_add"]
    assert len(writes) == 1


def test_add_creates_the_file_when_it_is_missing(tmp_path: Path) -> None:
    path = tmp_path / "emotion_vocabulary.json"
    vocabulary_file.add(path, [("brand new", None)])
    assert [e["name"] for e in _read(path)] == ["brand_new"]


def test_add_to_a_corrupt_file_is_cannot_write_for_every_name_and_leaves_the_file(tmp_path: Path) -> None:
    path = tmp_path / "emotion_vocabulary.json"
    path.write_bytes(b"\xff{torn")
    results = vocabulary_file.add(path, [("a corrupt", None), ("---", None)])
    assert [r.outcome for r in results] == ["cannot_write", "refused"]
    assert path.read_bytes() == b"\xff{torn"
    assert vocabulary.get("a_corrupt") is None


def test_add_to_a_file_without_an_emotions_list_is_cannot_write(tmp_path: Path) -> None:
    path = tmp_path / "emotion_vocabulary.json"
    path.write_text(json.dumps({"version": 1, "emotions": "no"}), encoding="utf-8")
    assert vocabulary_file.add(path, [("nolist", None)])[0].outcome == "cannot_write"


def test_a_write_goes_through_write_json_verified_with_the_shared_backup_count(tmp_path: Path, writes, monkeypatch) -> None:
    monkeypatch.setattr(vocabulary_file, "backup_count", lambda path: 5)
    path = _write(tmp_path, [])
    vocabulary_file.add(path, [("counted", None)])
    assert writes[0]["verify"] is True and writes[0]["backups"] == 5


def test_backup_count_is_the_adaptive_count_and_falls_back_to_the_default(tmp_path: Path, monkeypatch) -> None:
    from brain.health import adaptive

    path = tmp_path / "emotion_vocabulary.json"
    monkeypatch.setattr(
        vocabulary_file, "compute_treatment", lambda persona_dir, name: adaptive.FileTreatment(backup_count=6, verify_after_write=True)
    )
    assert vocabulary_file.backup_count(path) == 6

    def unreadable(persona_dir, name):
        raise JsonFileError(path, "io", "no")

    monkeypatch.setattr(vocabulary_file, "compute_treatment", unreadable)
    assert vocabulary_file.backup_count(path) == adaptive.DEFAULT_BACKUP_COUNT


def test_a_lock_held_past_the_wait_is_cannot_write_and_writes_nothing(tmp_path: Path, monkeypatch, writes) -> None:
    monkeypatch.setattr(dev_constants, "EMOTION_VOCABULARY_LOCK_WAIT_S", 0.2)
    path = _write(tmp_path, [])
    before = path.read_bytes()
    with file_lock.file_lock(path):
        res = vocabulary_file.add(path, [("locked out", None)])[0]
    assert res.outcome == "cannot_write"
    assert path.read_bytes() == before and writes == []
    assert vocabulary.get("locked_out") is None


def test_a_failed_write_is_cannot_write_and_the_registry_is_not_updated(tmp_path: Path, monkeypatch) -> None:
    path = _write(tmp_path, [])

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(vocabulary_file, "write_json", boom)
    assert vocabulary_file.add(path, [("no room", None)])[0].outcome == "cannot_write"
    assert vocabulary.get("no_room") is None


def test_a_write_that_did_not_verify_is_cannot_write_and_the_registry_is_not_updated(tmp_path: Path, monkeypatch) -> None:
    path = _write(tmp_path, [])
    monkeypatch.setattr(vocabulary_file, "write_json", lambda *a, **k: False)
    assert vocabulary_file.add(path, [("unverified", None)])[0].outcome == "cannot_write"
    assert vocabulary.get("unverified") is None


# ---------------------------------------------------------------------------------------------
# replace_fields
# ---------------------------------------------------------------------------------------------


def test_replace_fields_changes_the_file_entry_and_the_registry_and_keeps_other_keys(tmp_path: Path, writes) -> None:
    entry = _stub("Mend Me")
    entry["my own key"] = "kept"
    path = _write(tmp_path, [entry])
    vocabulary_file.load(path)
    results = vocabulary_file.replace_fields(path, {"mend_me": {"description": "mended", "decay_half_life_days": 9.0}})
    assert results == [NameResult("mend_me", "Mend Me", "used", True)]
    stored = _read(path)[0]
    assert (stored["name"], stored["description"], stored["decay_half_life_days"], stored["my own key"]) == ("Mend Me", "mended", 9.0, "kept")
    assert vocabulary.get("mend me").description == "mended" and vocabulary.get("mend me").name == "Mend Me"
    assert len(writes) == 1


def test_replace_fields_is_one_write_for_several_names(tmp_path: Path, writes) -> None:
    path = _write(tmp_path, [_stub("rf one"), _stub("rf two")])
    vocabulary_file.replace_fields(path, {"rf one": {"description": "1"}, "rf two": {"description": "2"}})
    assert [e["description"] for e in _read(path)] == ["1", "2"] and len(writes) == 1


def test_replace_fields_only_if_false_leaves_that_entry_alone(tmp_path: Path, writes) -> None:
    path = _write(tmp_path, [_entry("already described")])
    before = path.read_bytes()
    res = vocabulary_file.replace_fields(
        path, {"already described": {"description": "x"}}, only_if=lambda e: e["description"] == PLACEHOLDER_DESCRIPTION
    )
    assert res == [NameResult("already described", "already described", "used", False)]
    assert path.read_bytes() == before and writes == []


def test_replace_fields_with_values_the_entry_already_has_writes_nothing(tmp_path: Path, writes) -> None:
    path = _write(tmp_path, [_entry("same already")])
    res = vocabulary_file.replace_fields(path, {"same already": {"description": "a real description"}})
    assert res[0].changed is False and writes == []


def test_replace_fields_reports_a_refused_name_and_a_missing_one(tmp_path: Path) -> None:
    path = _write(tmp_path, [_entry("present")])
    results = vocabulary_file.replace_fields(path, {"---": {"description": "x"}, "absent": {"description": "x"}})
    assert [r.outcome for r in results] == ["refused", "missing"]


def test_replace_fields_refuses_a_core_feeling_and_leaves_the_file_byte_identical(tmp_path: Path, writes) -> None:
    path = _write(tmp_path, [_entry("joy", "my own joy")])
    before = path.read_bytes()
    [res] = vocabulary_file.replace_fields(path, {"Joy": {"description": "changed in the file"}})
    assert res == NameResult("Joy", None, "refused")
    assert path.read_bytes() == before and writes == []
    assert vocabulary.get("joy").description == "happiness, delight, warmth"


def test_replace_fields_on_a_corrupt_file_is_cannot_write(tmp_path: Path) -> None:
    path = tmp_path / "emotion_vocabulary.json"
    path.write_bytes(b"\xff{torn")
    assert vocabulary_file.replace_fields(path, {"x one": {"description": "d"}})[0].outcome == "cannot_write"


# ---------------------------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------------------------


def test_merge_of_a_three_twin_file_succeeds_without_waiting_on_its_own_lock(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(dev_constants, "EMOTION_VOCABULARY_LOCK_WAIT_S", 0.5)
    path = _write(tmp_path, [_stub("Twin Three"), _stub("twin_three"), _entry("TWIN-THREE", "held")])
    result = vocabulary_file.merge(path)
    assert result.cannot_write is False
    assert result.pairs == [("Twin Three", "Twin Three"), ("twin_three", "Twin Three")]
    assert [(e["name"], e["description"]) for e in _read(path)] == [("Twin Three", "held")]


def test_merge_with_no_twin_writes_nothing(tmp_path: Path, writes) -> None:
    path = _write(tmp_path, [_entry("lone one"), _entry("_lone_blend")])
    before = path.read_bytes()
    result = vocabulary_file.merge(path)
    assert result.pairs == [] and not result.cannot_write
    assert path.read_bytes() == before and writes == []


def test_merge_names_limits_it_to_those_names(tmp_path: Path) -> None:
    path = _write(
        tmp_path, [_entry("ma one", "1"), _entry("ma_one", "2"), _entry("mb one", "3"), _entry("mb_one", "4")]
    )
    result = vocabulary_file.merge(path, ["MB-One"])
    assert result.pairs == [("mb_one", "mb one")]
    assert [e["name"] for e in _read(path)] == ["ma one", "ma_one", "mb one"]


def test_merge_makes_the_registered_entry_the_merged_entry(tmp_path: Path) -> None:
    path = _write(tmp_path, [_stub("reg twin"), _entry("reg_twin", "real one")])
    vocabulary_file.load(path)
    assert vocabulary.get("reg twin").description == PLACEHOLDER_DESCRIPTION
    vocabulary_file.merge(path)
    assert vocabulary.get("reg_twin").description == "real one" and vocabulary.get("reg_twin").name == "reg twin"


def test_merge_on_a_corrupt_file_is_cannot_write(tmp_path: Path) -> None:
    path = tmp_path / "emotion_vocabulary.json"
    path.write_bytes(b"\xff{torn")
    assert vocabulary_file.merge(path).cannot_write is True


# The twin merge rule (moved here from the vocabulary repair, #174, #801 section 3).


def _names(data: dict) -> list:
    return [e["name"] if isinstance(e, dict) and "name" in e else e for e in data["emotions"]]


def test_merge_keeps_the_first_in_file_spelling_with_the_later_real_description() -> None:
    data = {"emotions": [_stub("tender longing"), _entry("tender_longing", "held still")]}
    pairs = vocabulary_file.merge_twin_entries(data)
    assert pairs == [("tender longing", "tender longing")]  # the dropped placeholder, and the spelling that stays
    assert [e["name"] for e in data["emotions"]] == ["tender longing"]
    assert data["emotions"][0]["description"] == "held still"
    assert data["emotions"][0]["decay_half_life_days"] == 45.0


def test_merge_of_two_real_twins_keeps_the_first_entry_whole() -> None:
    first, second = _entry("tender longing", "one"), _entry("tender_longing", "two")
    data = {"emotions": [first, second]}
    assert vocabulary_file.merge_twin_entries(data) == [("tender_longing", "tender longing")]
    assert data["emotions"] == [_entry("tender longing", "one")]


def test_merge_of_three_twins_remembers_the_first_spelling_not_the_donors() -> None:
    data = {"emotions": [_stub("Tender Longing"), _stub("tender_longing"), _entry("TENDER-LONGING", "held")]}
    pairs = vocabulary_file.merge_twin_entries(data)
    assert [e["name"] for e in data["emotions"]] == ["Tender Longing"]
    assert data["emotions"][0]["description"] == "held"
    assert pairs == [("Tender Longing", "Tender Longing"), ("tender_longing", "Tender Longing")]


def _numeric(number: int) -> dict:
    entry = _entry("placeholder")
    entry["name"] = number
    return entry


def test_merge_merges_a_numeric_name_with_its_string_twin() -> None:
    """The registry and the file index read a numeric name as `str(name)`; the merge reads it the same way."""
    assert vocabulary.canonical_name("7") == "7"  # the twin is a real key, not a name the gate drops
    data = {"emotions": [_numeric(7), _entry("7", "also seven")]}
    assert vocabulary_file.merge_twin_entries(data) == [("7", "7")]
    assert len(data["emotions"]) == 1 and data["emotions"][0]["name"] == "7"


def test_remove_removes_an_entry_with_a_numeric_name(tmp_path: Path) -> None:
    path = _write(tmp_path, [_numeric(5), _entry("kept word")])
    vocabulary_file.reload(path)
    assert vocabulary_file.remove(path, "5") == NameResult("5", "5", "used", True)
    assert [e["name"] for e in _read(path)] == ["kept word"]
    assert vocabulary.get("5") is None


_HUGE = 10**400  # an integer no float can hold: `float(_HUGE)` raises OverflowError


def test_a_file_entry_with_a_number_too_big_for_a_float_is_skipped_on_a_reload_and_the_rest_register(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger=vocabulary_file.logger.name):
        changes = vocabulary_file.reload_entries({"emotions": [_entry("huge half", half=_HUGE), _entry("fine word")]})
    assert changes == 1
    assert vocabulary.get("fine word") is not None and vocabulary.get("huge half") is None
    assert any("huge half" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


def test_add_with_a_number_too_big_for_a_float_writes_the_entry_and_does_not_raise(tmp_path: Path) -> None:
    path = tmp_path / "emotion_vocabulary.json"
    [res] = vocabulary_file.add(path, [("huge added", {"decay_half_life_days": _HUGE})])
    assert res == NameResult("huge added", "huge_added", "used", True)
    assert [e["name"] for e in _read(path)] == ["huge_added"]  # the file is the record
    assert vocabulary.get("huge_added") is None  # the registry cannot hold it


def test_replace_fields_with_a_number_too_big_for_a_float_writes_it_and_does_not_raise(tmp_path: Path) -> None:
    path = _write(tmp_path, [_entry("plain word")])
    vocabulary_file.reload(path)
    [res] = vocabulary_file.replace_fields(path, {"plain word": {"decay_half_life_days": _HUGE}})
    assert res.outcome == "used" and res.changed
    assert _read(path)[0]["decay_half_life_days"] == _HUGE


def test_add_of_a_name_whose_file_entry_holds_a_number_too_big_for_a_float_is_used_and_does_not_raise(tmp_path: Path) -> None:
    path = _write(tmp_path, [_entry("huge held", half=_HUGE)])
    [res] = vocabulary_file.add(path, [("huge_held", None)])
    assert res == NameResult("huge_held", "huge held", "used", False)


def test_merge_refuses_a_core_name_and_leaves_its_twins_where_they_are() -> None:
    """A core feeling is never merged into her file (#801 section 8; SV8): the entries stay in place for the start-up removal, while
    a non-core pair beside them still merges."""
    core_pair = [_entry("comfort seeking", "mine"), _entry("comfort_seeking", "also mine")]
    joy_pair = [_entry("joy", "one"), _entry("Joy", "two")]
    data = {"emotions": [core_pair[0], _entry("tender longing", "one"), joy_pair[0], core_pair[1], _entry("tender_longing", "two"), joy_pair[1]]}
    assert vocabulary_file.merge_twin_entries(data) == [("tender_longing", "tender longing")]
    assert _names(data) == ["comfort seeking", "tender longing", "joy", "comfort_seeking", "Joy"]
    assert data["emotions"][0] is core_pair[0] and data["emotions"][2] is joy_pair[0]


def test_merge_of_a_file_holding_only_core_twins_changes_nothing_and_writes_nothing(tmp_path: Path, writes) -> None:
    path = _write(tmp_path, [_entry("joy", "one"), _entry("Joy", "two"), _entry("comfort seeking"), _entry("comfort_seeking")])
    before = path.read_bytes()
    for names in (None, ["Joy"], ["comfort seeking"]):
        result = vocabulary_file.merge(path, names)
        assert result.pairs == [] and not result.cannot_write
    assert path.read_bytes() == before and writes == []
    assert vocabulary.get("joy").description == "happiness, delight, warmth"  # the registry still holds the framework's entry


@pytest.mark.no_base_failure(reason="control: the base merged every twin pair; this pins that the core check is not the writer's gate, which would skip a name over 100 characters")
def test_merge_still_merges_a_name_over_the_gate_length(tmp_path: Path) -> None:
    """The check is `is_baseline` only, not the writer's gate: a twin pair whose tidied name is over 100 characters merges as before."""
    long_name = "x" * 101
    path = _write(tmp_path, [_entry(long_name, "one"), _entry(long_name.upper(), "two")])
    result = vocabulary_file.merge(path)
    assert result.pairs == [(long_name.upper(), long_name)]
    assert [e["name"] for e in _read(path)] == [long_name]


def test_merge_leaves_a_lone_entry_alone_and_reports_nothing() -> None:
    entries = [_entry("tender longing"), _entry("_grief_love_blend"), _entry("Quiet Dread")]
    data = {"emotions": [dict(e) for e in entries]}
    assert vocabulary_file.merge_twin_entries(data) == []
    assert data["emotions"] == entries


def test_merge_keeps_non_dict_nameless_and_empty_tidied_entries_in_place() -> None:
    nameless = {"description": "no name"}
    data = {
        "emotions": [
            "not an entry",
            _entry("tender longing", "one"),
            nameless,
            _entry("---"),
            7,
            _entry("tender_longing", "two"),
            _entry("___"),
        ]
    }
    assert vocabulary_file.merge_twin_entries(data) == [("tender_longing", "tender longing")]
    assert _names(data) == ["not an entry", "tender longing", nameless, "---", 7, "___"]
    assert data["emotions"][1] == _entry("tender longing", "one")
    assert data["emotions"][2] is nameless


# ---------------------------------------------------------------------------------------------
# remove
# ---------------------------------------------------------------------------------------------


def test_remove_takes_the_entry_out_of_the_file_and_the_registry_with_a_verified_write(tmp_path: Path, writes) -> None:
    path = _write(tmp_path, [_entry("Doomed One"), _entry("kept one")])
    vocabulary_file.load(path)
    assert vocabulary.get("doomed one") is not None
    res = vocabulary_file.remove(path, "doomed_one")
    assert res == NameResult("doomed_one", "doomed_one", "used", True)
    assert [e["name"] for e in _read(path)] == ["kept one"]
    assert vocabulary.get("doomed one") is None and vocabulary.get("kept one") is not None
    assert writes[0]["verify"] is True


def test_remove_of_a_framework_name_leaves_it_registered(tmp_path: Path) -> None:
    path = _write(tmp_path, [_entry("joy", "my joy"), _entry("other keep")])
    res = vocabulary_file.remove(path, "Joy")
    assert res.changed and [e["name"] for e in _read(path)] == ["other keep"]
    assert vocabulary.get("joy") is not None


def test_remove_of_an_absent_name_writes_nothing(tmp_path: Path, writes) -> None:
    path = _write(tmp_path, [_entry("only one")])
    assert vocabulary_file.remove(path, "absent") == NameResult("absent", None, "missing")
    assert writes == []


def test_remove_refuses_a_name_that_tidies_to_nothing(tmp_path: Path, writes) -> None:
    path = _write(tmp_path, [{"description": "nameless"}])
    assert vocabulary_file.remove(path, "---").outcome == "refused"
    assert writes == []


# ---------------------------------------------------------------------------------------------
# remove_core_entries (#801 section 8, criterion 9)
# ---------------------------------------------------------------------------------------------


def test_remove_core_entries_takes_out_every_core_entry_and_keeps_the_rest_in_order(tmp_path: Path, writes) -> None:
    """Both #648 names and an older core name go (any spelling, twins included); everything else stays, in its order."""
    odd = {"description": "nameless"}
    path = _write(
        tmp_path,
        [_entry("keep one"), _entry("contentment"), "not a dict", _entry("Joy"), odd, _entry("joy"), _entry("keep two"), _entry("calm")],
    )
    result = vocabulary_file.remove_core_entries(path)
    assert result.removed == ["contentment", "Joy", "joy", "calm"] and not result.cannot_write
    assert _read(path) == [_entry("keep one"), "not a dict", odd, _entry("keep two")]
    assert len(writes) == 1 and writes[0]["verify"] is True  # one verified write for all of them
    assert all(vocabulary.get(n) is not None for n in ("joy", "contentment", "calm"))  # the framework keeps them registered


def test_a_second_run_finds_nothing_and_writes_nothing(tmp_path: Path, writes) -> None:
    path = _write(tmp_path, [_entry("joy"), _entry("keep one")])
    assert vocabulary_file.remove_core_entries(path).removed == ["joy"]
    after_first = path.read_bytes()
    assert vocabulary_file.remove_core_entries(path).removed == []
    assert path.read_bytes() == after_first and len(writes) == 1


def test_a_file_with_no_core_entry_is_not_locked_scanned_or_written(tmp_path: Path, monkeypatch, writes) -> None:
    path = _write(tmp_path, [_entry("keep one")])
    before = path.read_bytes()

    def fail(*_a, **_k):
        raise AssertionError("a no-op must not take the lock or scan the audit log")

    monkeypatch.setattr(vocabulary_file.file_lock, "locked_within", fail)
    monkeypatch.setattr(vocabulary_file, "backup_count", fail)
    assert vocabulary_file.remove_core_entries(path) == vocabulary_file.CoreRemoval([])
    assert path.read_bytes() == before and writes == []


def test_a_missing_file_gives_nothing_and_creates_nothing(tmp_path: Path, writes) -> None:
    path = tmp_path / "emotion_vocabulary.json"
    assert vocabulary_file.remove_core_entries(path) == vocabulary_file.CoreRemoval([])
    assert list(tmp_path.iterdir()) == [] and writes == []


def test_a_corrupt_file_is_logged_and_left_as_it_is(tmp_path: Path, caplog) -> None:
    path = tmp_path / "emotion_vocabulary.json"
    path.write_bytes(b"\xff{torn")
    result = vocabulary_file.remove_core_entries(path)
    assert result == vocabulary_file.CoreRemoval([], cannot_write=True)
    assert path.read_bytes() == b"\xff{torn"
    assert "could not read" in caplog.text


def test_a_file_without_an_emotions_list_is_cannot_write_and_left_as_it_is(tmp_path: Path) -> None:
    path = tmp_path / "emotion_vocabulary.json"
    path.write_text(json.dumps({"version": 1, "emotions": "nope"}), encoding="utf-8")
    before = path.read_bytes()
    assert vocabulary_file.remove_core_entries(path).cannot_write
    assert path.read_bytes() == before


def test_a_removal_that_does_not_verify_is_cannot_write_and_the_file_is_as_it_was(tmp_path: Path, monkeypatch) -> None:
    path = _write(tmp_path, [_entry("joy"), _entry("keep one")])
    before = path.read_bytes()
    monkeypatch.setattr(vocabulary_file, "write_json", lambda *a, **k: False)
    result = vocabulary_file.remove_core_entries(path)
    assert result == vocabulary_file.CoreRemoval([], cannot_write=True)
    assert path.read_bytes() == before


def test_a_lock_held_past_the_wait_leaves_the_core_entries_for_the_next_run(tmp_path: Path, monkeypatch, writes) -> None:
    monkeypatch.setattr(dev_constants, "EMOTION_VOCABULARY_LOCK_WAIT_S", 0.2)
    path = _write(tmp_path, [_entry("joy")])
    before = path.read_bytes()
    with file_lock.file_lock(path):
        result = vocabulary_file.remove_core_entries(path)
    assert result.cannot_write and result.removed == []
    assert path.read_bytes() == before and writes == []
    assert vocabulary_file.remove_core_entries(path).removed == ["joy"]  # the next run finds it and removes it


# ---------------------------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------------------------


def test_load_registers_the_entries_under_the_file_spelling_and_writes_nothing(tmp_path: Path, writes) -> None:
    path = _write(tmp_path, [_entry("Load Spelled")])
    count, anomaly = vocabulary_file.load(path)
    assert (count, anomaly) == (1, None)
    assert vocabulary.get("load_spelled").name == "Load Spelled"
    assert vocabulary_file.load(path)[0] == 0  # idempotent
    assert writes == []


def test_load_skips_an_entry_the_gate_refuses_and_registers_nothing_under_the_empty_key(tmp_path: Path) -> None:
    path = _write(tmp_path, [_entry("---"), _entry("z" * 101), _entry("fine entry")])
    count, _ = vocabulary_file.load(path)
    assert count == 1
    assert "" not in vocabulary._REGISTRY and vocabulary.get("---") is None
    assert len(_read(path)) == 3  # a refused entry stays in her file


def test_load_with_raise_raises_for_a_corrupt_file_and_with_heal_recovers(tmp_path: Path) -> None:
    path = tmp_path / "emotion_vocabulary.json"
    path.write_bytes(b"\xff{torn")
    with pytest.raises(JsonFileError):
        vocabulary_file.load(path, recover=Recovery.RAISE)
    count, anomaly = vocabulary_file.load(path)
    assert count == 0 and anomaly is not None


def test_the_schema_check_rejects_a_file_without_an_emotions_list() -> None:
    with pytest.raises(ValueError):
        vocabulary_file.validate_schema({"emotions": "nope"})
    with pytest.raises(ValueError):
        vocabulary_file.validate_schema([])
    vocabulary_file.validate_schema({"emotions": []})
