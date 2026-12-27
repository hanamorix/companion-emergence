"""The old pattern file is copied into the database, checked, and only then moved to the rubbish folder (#854). Made-up
data, no model call."""
from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from brain.attunement import store
from brain.attunement.schemas import LearnedPattern


def _pattern(key: str, count: int = 3, day: int = 1, **over) -> LearnedPattern:
    stamp = f"2026-01-0{day}T00:00:00Z"
    fields = {
        "id": key, "category": "tone", "canonical_key": key, "description": f"desc {key}", "evidence_count": count,
        "maturity": "forming", "first_seen_at": stamp, "last_confirmed_at": stamp, "last_addressed_at": None,
        "crystallised_at": None, "falsified_at": None, "examples": [f"Bob {key}"], "schema_version": "1",
    }
    return LearnedPattern(**{**fields, **over})


def _write(persona_dir: Path, *patterns: LearnedPattern, extra: str = "") -> bytes:
    path = store._learned_patterns_path(persona_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("".join(json.dumps(asdict(p)) + "\n" for p in patterns) + extra).encode())
    return path.read_bytes()


def _read(persona_dir: Path) -> dict[str, tuple[int, str, list[str]]]:
    return {p.id: (p.evidence_count, p.description, p.examples) for p in store.read_learned_patterns(persona_dir)}


def _rubbish(persona_dir: Path) -> list[bytes]:
    return [p.read_bytes() for p in sorted(persona_dir.glob("damaged_files/*/attunement/learned_patterns.jsonl*"))]


def test_every_id_is_copied_with_all_its_quotes_and_the_file_is_moved(tmp_path: Path) -> None:
    data = _write(
        tmp_path,
        _pattern("a", 1, examples=["Bob 1"]),
        _pattern("b"),
        _pattern("a", 7, description="newer", examples=["Bob 2"]),
        extra='{"id": "c"}\n{"torn line\n',
    )

    assert _read(tmp_path) == {"a": (7, "newer", ["Bob 1", "Bob 2"]), "b": (3, "desc b", ["Bob b"])}
    assert not store._learned_patterns_path(tmp_path).exists()
    assert _rubbish(tmp_path) == [data]
    with store.patterns_db(tmp_path) as conn:
        assert conn.execute("SELECT first_description FROM patterns WHERE id = 'a'").fetchone()[0] == "desc a"


def test_a_stop_between_commit_and_move_adds_nothing_twice(tmp_path: Path, monkeypatch) -> None:
    _write(tmp_path, _pattern("a"))
    with monkeypatch.context() as patched:
        patched.setattr(store, "replace_file", lambda *_: (_ for _ in ()).throw(OSError("killed")))
        assert _read(tmp_path)["a"][0] == 3
    assert store._learned_patterns_path(tmp_path).exists()

    assert _read(tmp_path)["a"][0] == 3
    assert not store._learned_patterns_path(tmp_path).exists()


def test_a_later_file_adds_to_the_entries_it_stands_for(tmp_path: Path) -> None:
    """An older app's new file: two records that stand for one entry add up, and each entry keeps its wording."""
    _write(tmp_path, _pattern("a", day=2), _pattern("b", day=3))
    assert store.merge_patterns(tmp_path, "a", "b")

    later = {"description": "older app's", "last_addressed_at": "2026-01-09T00:00:00Z"}
    _write(
        tmp_path,
        _pattern("a", 2, 1, examples=["Bob x"], crystallised_at="2026-01-05T00:00:00Z", **later),
        _pattern("b", 4, 8, examples=["Bob y"], **later),
        _pattern("c", 1, **later),
        _pattern("d", 9, merged_into="c"),
    )

    assert _read(tmp_path) == {"a": (12, "desc a", ["Bob a", "Bob b", "Bob x", "Bob y"]), "c": (1, "older app's", ["Bob c"])}
    entry = store.read_learned_patterns(tmp_path)[0]
    assert (entry.first_seen_at[:10], entry.last_confirmed_at[:10]) == ("2026-01-01", "2026-01-08")
    assert (entry.last_addressed_at[:10], entry.crystallised_at[:10]) == ("2026-01-09", "2026-01-05")
    assert len(_rubbish(tmp_path)) == 2


def test_one_bad_record_does_not_keep_the_rest_out(tmp_path: Path, caplog) -> None:
    """A line that cannot be loaded, a record the database refuses and one for a newer version's row are left out; half
    an emoji is cleaned and kept."""
    store._append_pattern(tmp_path, _pattern("newer"))
    with store.patterns_db(tmp_path, write=True) as conn:
        conn.execute("UPDATE patterns SET category = 'a later one' WHERE id = 'newer'")
    _write(
        tmp_path,
        _pattern("half", description="Bob \ud83d"),
        _pattern("none", description=None),
        _pattern("newer"),
        _pattern("z", description=None),  # a later good record of the same id: stored, and not reported as left out
        _pattern("z"),
        _pattern("null", examples=None),
        _pattern("object", examples=[{}]),
        _pattern("no-id", id=None),
        extra='{"n": ' + "1" * 5000 + "}\n" + '{"n": ' + "[" * 1200 + "]" * 1200 + "}\n",
    )

    assert _read(tmp_path) == {"half": (3, "Bob ?", ["Bob half"]), "z": (3, "desc z", ["Bob z"])}
    assert not store._learned_patterns_path(tmp_path).exists()
    assert sum("is left out" in r.getMessage() for r in caplog.records) == 6


@pytest.mark.parametrize("fault", ["check", "unreadable"])
def test_a_file_that_cannot_be_copied_stays_and_nothing_is_raised(tmp_path: Path, monkeypatch, fault: str) -> None:
    store._append_pattern(tmp_path, _pattern("a"))
    if fault == "check":  # the entry written does not hold what the file adds
        monkeypatch.setattr(store, "_combine", lambda survivor, other: replace(survivor, evidence_count=0))
        data = _write(tmp_path, _pattern("a"), _pattern("b"))
    else:
        data = _write(tmp_path, _pattern("b"))
        monkeypatch.setattr(store, "read_bytes_stat", lambda _: (_ for _ in ()).throw(OSError("no read")))

    assert _read(tmp_path) == {"a": (3, "desc a", ["Bob a"])}
    assert store._learned_patterns_path(tmp_path).read_bytes() == data
    with store.patterns_db(tmp_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM imported_files").fetchone()[0] == 0
