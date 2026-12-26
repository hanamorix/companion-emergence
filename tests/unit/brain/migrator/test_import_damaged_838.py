"""#838 spec 3.12 (A-81): an import with a damaged source stops before anything is installed, or leaves the file out, names it
and says the import is incomplete. No byte of a source folder changes in any case."""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from brain import cli as brain_cli
from brain.migrator import emergence_kit
from brain.migrator.cli import build_parser
from tests.dry_run_support import folder_listing

_snapshot = partial(folder_listing, dir_times=True)  # every name, byte and time of a source folder

_BROKEN = b"{broken"
_WHEN = "2024-01-01T00:00:00+00:00"


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def _put(path: Path, content: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if content is None:
        path.mkdir()  # there, but reading it fails
    elif isinstance(content, bytes):
        path.write_bytes(content)
    elif isinstance(content, str):
        path.write_text(content)
    else:
        path.write_text(json.dumps(content))


def _memory(memory_id: str, content: str = "Bob made tea") -> dict:
    return {"id": memory_id, "content": content, "created_at": _WHEN, "emotions": {}}


def _old_app(src: Path) -> Path:
    """A small healthy old-app source: ``src/data`` is the input folder."""
    data = src / "data"
    _put(data / "memories_v2.json", [_memory("m1"), _memory("m2")])
    _put(data / "connection_matrix_ids.json", ["m1", "m2"])
    np.save(data / "connection_matrix.npy", np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.float32))
    _put(data / "hebbian_state.json", {})
    return data


def _migrate(input_dir: Path, *extra: str) -> int:
    args = build_parser().parse_args(["--input", str(input_dir), "--install-as", "bob", *extra])
    return args.func(args)


def _report(capsys) -> dict:
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def _names(report: dict) -> dict[str, str]:
    return {Path(item["file"]).name: item["reason"] for item in report["left_out"]}


def _assert_stopped(home: Path, capsys, code: int, named: str) -> None:
    err = capsys.readouterr().err
    assert code == 1
    assert named in err and "othing was installed." in err and "Traceback" not in err
    assert not (home / "personas" / "bob").exists()
    assert not (home / "personas" / "bob.new").exists()  # no half-built folder


@pytest.mark.parametrize(
    ("rel", "content"),
    [
        ("data/memories_v2.json", _BROKEN),
        ("data/memories_v2.json", ["not a memory"]),
        ("data/connection_matrix_ids.json", _BROKEN),
        ("data/connection_matrix_ids.json", [{}, {}]),
        ("data/connection_matrix.npy", b""),
        ("data/hebbian_state.json", _BROKEN),
        ("data/nell_soul.json", _BROKEN),
        ("reflex_engine.py", "REFLEX_ARCS = {"),
        ("data/memories_v2.json", [_memory("m1", "\ud800")]),
        (
            "data/nell_soul.json",
            {"crystallizations": [{"id": "c1", "moment": "\ud800", "love_type": "craft", "why_it_matters": "w", "crystallized_at": _WHEN}]},
        ),
    ],
    ids=[
        "memories",
        "memory-not-an-object",
        "link-ids",
        "link-id-not-text",
        "matrix",
        "link-state",
        "soul",
        "reflex-syntax",
        "memory-unstorable",
        "soul-unstorable",
    ],
)
def test_a_damaged_source_of_the_old_app_stops_before_anything_is_installed(tmp_path, home, capsys, rel, content):
    src = tmp_path / "src"
    data = _old_app(src)
    _put(src / rel, content)
    before = _snapshot(src)

    code = _migrate(data)

    _assert_stopped(home, capsys, code, Path(rel).name)
    assert _snapshot(src) == before


@pytest.mark.parametrize(
    ("rel", "content"),
    [
        ("data/nell_interests.json", _BROKEN),
        ("data/nell_interests.json", {"interests": 5}),
        ("data/nell_reflex_log.json", _BROKEN),
        ("data/nell_creative_dna.json", _BROKEN),
        ("data/nell_creative_dna.json", {"writing_style": 5}),
        ("reflex_engine.py", "x = 1\n"),
        ("data/nell_creative_dna.json", None),
    ],
    ids=[
        "interests",
        "interests-not-a-list",
        "reflex-log",
        "creative-dna",
        "creative-dna-shape",
        "reflex-no-arcs",
        "creative-dna-unreadable",
    ],
)
def test_another_damaged_source_of_the_old_app_is_left_out_and_named(tmp_path, home, capsys, rel, content):
    src = tmp_path / "src"
    data = _old_app(src)
    _put(src / rel, content)
    before = _snapshot(src)

    code = _migrate(data, "--json")

    report = _report(capsys)
    assert code == 0 and (home / "personas" / "bob" / "memories.db").is_file()
    assert list(_names(report)) == [Path(rel).name] and all(_names(report).values())
    assert report["headline"].startswith("Import incomplete") and "starts from the beginning" in report["advice"]
    assert "run the same command again with --force" in report["advice"] and "kept as a backup" in report["advice"]
    assert report["headline"].endswith("could not be brought over.")
    text = (home / "personas" / "bob" / "migration-report.md").read_text()
    assert "Left out:" in text
    assert text.startswith("Import incomplete") and Path(rel).name in text.split("Left out:")[1]
    assert text.rstrip().endswith(report["advice"])
    assert _snapshot(src) == before


def test_dropped_entries_and_skipped_lines_are_named_with_their_number(tmp_path, home, capsys):
    src = tmp_path / "src"
    data = _old_app(src)
    _put(data / "memories_v2.json", [_memory("m1"), _memory("m2"), _memory("m3", ""), _memory("m1")])
    interest = dict.fromkeys(["id", "topic", "pull_score", "feed_count", "source_types", "related_keywords", "notes"], 1)
    interest.update(first_seen=_WHEN, last_fed=_WHEN, source_types=[], related_keywords=[])
    _put(data / "nell_interests.json", {"interests": [interest, "x", {"id": "i2"}]})
    crystal = {"id": "c1", "moment": "m", "love_type": "craft", "why_it_matters": "w", "crystallized_at": _WHEN}
    _put(
        data / "nell_soul.json",
        {"crystallizations": [crystal, crystal, "x", {**crystal, "id": "c2", "revoked_at": _WHEN}]},
    )
    arc = {
        "trigger": {"love": 5},
        "days_since_min": 0,
        "action": "a",
        "output": "o",
        "cooldown_hours": 1,
        "description": "d",
        "prompt_template": "p",
    }
    _put(src / "reflex_engine.py", f"REFLEX_ARCS = {{'good': {arc!r}, 'bad': {{**{{}}}}, 'worse': {arc | {'cooldown_hours': None}!r}}}\n")
    _put(data / "nell_reflex_log.json", {"fires": [{"arc": "good", "fired_at": _WHEN}, 5, {"arc": "good"}]})
    _put(data / "soul_candidates.jsonl", b'{"memory_id": "m1"}\n{broken\n{"text": "no id"}\n')
    _put(data / "nell_creative_dna.json", {"writing_style": {"core_voice": 5, "strengths": ["plain", ""]}})
    before = _snapshot(src)

    code = _migrate(data, "--json")

    report = _report(capsys)
    counts = {name: reason.split("used: ")[-1].split()[0] for name, reason in _names(report).items()}
    assert code == 0
    assert counts == {
        "memories_v2.json": "1",
        "nell_interests.json": "2",
        "nell_soul.json": "2",
        "reflex_engine.py": "2",
        "nell_reflex_log.json": "2",
        "soul_candidates.jsonl": "2",
        "nell_creative_dna.json": "2",
    }
    assert report["reflex_arcs_migrated"] == 1 and report["crystallizations_migrated"] == 1
    assert _snapshot(src) == before


def test_missing_files_a_revoked_entry_and_a_repeated_id_leave_the_import_complete(tmp_path, home, capsys):
    src = tmp_path / "src"
    data = _old_app(src)
    _put(data / "memories_v2.json", [_memory("m1"), _memory("m1")])
    _put(data / "nell_soul.json", {"crystallizations": [{"id": "c1", "revoked_at": _WHEN}]})

    code = _migrate(data, "--json")

    report = _report(capsys)
    assert code == 0 and report["headline"] == "Migration complete." and report["advice"] is None
    assert report["left_out"] == []


def test_every_old_file_that_cannot_be_copied_is_named(tmp_path, capsys):
    src = tmp_path / "src"
    data = _old_app(src)
    for name in ("nell_journal.json", "nell_gifts.json"):
        (data / name).mkdir()  # reading it fails
    _put(data / "nell_growth.json", {})

    code = _migrate(data, "--json")

    report = _report(capsys)
    assert code == 0 and sorted(_names(report)) == ["nell_gifts.json", "nell_journal.json"]
    assert report["legacy_files_preserved"] == 1


@pytest.mark.parametrize(("content", "code"), [(_BROKEN, 1), ([_memory("m1", "")], 0)], ids=["stops", "incomplete"])
def test_init_from_the_old_app_says_the_same(tmp_path, home, monkeypatch, capsys, content, code):
    src = tmp_path / "src"
    data = _old_app(src)
    _put(data / "memories_v2.json", content)
    before = _snapshot(src)
    argv = ["nell", "init", "--persona", "bob", "--user-name", "Bob", "--migrate-from", str(data)]
    monkeypatch.setattr(sys, "argv", [*argv, "--voice-template", "default", "--model", "sonnet"])

    assert brain_cli.main() == code

    out = capsys.readouterr()
    if code:
        assert "migration failed: " in out.err and "memories_v2.json" in out.err and "Nothing was installed." in out.err
        assert not (home / "personas" / "bob").exists()
    else:
        assert "Import incomplete" in out.out and "Migration complete." not in out.out
    assert _snapshot(src) == before


# --- the kit --------------------------------------------------------------------------------------


def _kit(src: Path) -> Path:
    _put(src / "memories_v2.json", [_memory("m1")])
    return src


@pytest.mark.parametrize(
    ("name", "content"),
    [("memories_v2.json", _BROKEN), ("memories.json", _BROKEN), ("memories_v2.json", [5])],
    ids=["v2", "v1", "not-an-object"],
)
def test_damaged_kit_memories_stop_the_import(tmp_path, home, capsys, name, content):
    src = tmp_path / "kit"
    _put(src / name, content)
    before = _snapshot(src)

    code = _migrate(src, "--source", "emergence-kit")

    _assert_stopped(home, capsys, code, name)
    assert _snapshot(src) == before


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (_BROKEN, "malformed"),
        ({"crystallizations": [{"id": "c1"}, "x", {"id": "c2", "moment": "m", "resonance": float("inf")}]}, "entries that could not be used: 2 "),
        ({"crystallizations": {"a": 1}}, "entries that could not be used: 1 "),
        (None, "io: [Errno"),
    ],
    ids=["damaged", "entries", "not-a-list", "unreadable"],
)
def test_a_damaged_kit_soul_is_left_out_and_named(tmp_path, home, capsys, content, expected):
    src = _kit(tmp_path / "kit")
    _put(src / "soul_template.json", content)
    before = _snapshot(src)

    code = _migrate(src, "--source", "emergence-kit", "--json")

    report = _report(capsys)
    assert code == 0 and report["memories_migrated"] == 1
    assert _names(report)["soul_template.json"].startswith(expected)
    assert report["headline"].startswith("Import incomplete")
    assert _snapshot(src) == before


def test_a_kit_file_that_cannot_be_copied_is_named(tmp_path, monkeypatch, capsys):
    src = _kit(tmp_path / "kit")
    _put(src / "personality.json", {})

    def fail(*_args):
        raise PermissionError("denied")

    monkeypatch.setattr(emergence_kit.shutil, "copy2", fail)

    code = _migrate(src, "--source", "emergence-kit", "--json")

    report = _report(capsys)
    assert code == 0 and _names(report) == {"personality.json": "denied"}


# --- another install ------------------------------------------------------------------------------


def _install(src: Path) -> Path:
    src.mkdir(parents=True)
    for name, table in (("memories.db", "memories"), ("hebbian.db", "hebbian_edges")):
        conn = sqlite3.connect(src / name)
        conn.execute(f"CREATE TABLE {table} (id TEXT)")
        conn.execute(f"INSERT INTO {table} VALUES ('a')")
        conn.commit()
        conn.close()
    _put(src / "persona_config.json", {"user_name": "Bob"})
    return src


@pytest.mark.parametrize("left", ["closed", "wal-and-shm"])
def test_reading_another_installs_databases_leaves_its_folder_as_it_is(tmp_path, home, capsys, left):
    """The app's databases are in WAL mode: a plain read-only open would make their `-wal` and `-shm`, or rewrite a left
    `-shm`."""
    made = _install(tmp_path / "made")
    src = tmp_path / "other"
    conns = [sqlite3.connect(made / name) for name in ("memories.db", "hebbian.db")]
    for conn, table in zip(conns, ("memories", "hebbian_edges"), strict=True):
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute(f"INSERT INTO {table} VALUES ('b')")
        conn.commit()
    if left == "wal-and-shm":  # as an app that was killed leaves them; copied, so no connection of this process holds them
        shutil.copytree(made, src)
    for conn in conns:
        conn.close()
    if left == "closed":
        shutil.copytree(made, src)
    before = _snapshot(src)

    command = ["--source", "companion-emergence", "--input", str(src)]
    for how in (["--preflight"], ["--install-as", "bob", "--json"]):
        args = build_parser().parse_args(command + how)
        assert args.func(args) == 0
        assert _snapshot(src) == before, how
    preflight, report = (json.loads(line) for line in capsys.readouterr().out.strip().splitlines())
    assert preflight["memory_count"] == 2 and report["memories_migrated"] == 2


def test_a_damaged_config_of_another_install_stops_the_import(tmp_path, home, capsys):
    src = _install(tmp_path / "other")
    _put(src / "persona_config.json", _BROKEN)
    before = _snapshot(src)

    code = _migrate(src, "--source", "companion-emergence")

    _assert_stopped(home, capsys, code, "persona_config.json")
    assert _snapshot(src) == before


@pytest.mark.parametrize("content", [_BROKEN, {"lived_age_hours": "long"}], ids=["damaged", "not-a-number"])
def test_felt_time_of_another_install_that_does_not_read_is_left_out_and_named(tmp_path, home, capsys, content):
    src = _install(tmp_path / "other")
    _put(src / "felt_time_state.json", content)
    before = _snapshot(src)

    code = _migrate(src, "--source", "companion-emergence", "--json")

    out = capsys.readouterr().out
    report = json.loads(out.strip().splitlines()[-1])
    assert code == 0 and list(_names(report)) == ["felt_time_state.json"]
    assert report["headline"].startswith("Import incomplete")
    manifest = json.loads((home / "personas" / "bob" / "source-manifest.json").read_text())
    assert manifest["lived_age_hours_at_migration"] == 0.0
    assert _snapshot(src) == before


# --- a source under the data home -----------------------------------------------------------------

_UNDER_HOME = [  # (kind of source, the damaged file, a healthy copy of it, whether it stops the import)
    ("old-app", "data/nell_soul.json", {"crystallizations": []}, True),
    ("old-app", "data/nell_reflex_log.json", {"fires": []}, False),
    ("old-app", "data/nell_creative_dna.json", {"writing_style": {}}, False),
    ("kit", "soul_template.json", {"crystallizations": []}, False),
    ("install", "felt_time_state.json", {"lived_age_hours": 5.0}, False),
]


@pytest.mark.large_grid(
    reason="each of the five files has its own reader, and each must not be reset (no backup) nor put back (backup)", ids=10
)
@pytest.mark.parametrize("backup", [False, True], ids=["no-backup", "backup"])
@pytest.mark.parametrize(
    ("kind", "rel", "healthy", "stops"),
    _UNDER_HOME,
    ids=["soul", "reflex-log", "creative-dna", "kit-soul", "felt-time"],
)
def test_a_damaged_source_under_the_data_home_is_left_as_it_is(home, capsys, kind, rel, healthy, stops, backup):
    src = home / "personas" / "other" if kind == "install" else home / "old"
    if kind == "old-app":
        input_dir, extra = _old_app(src), ()
        _put(input_dir / "nell_interests.json", {"interests": []})  # the soul file's other reader runs then
    elif kind == "kit":
        input_dir, extra = _kit(src), ("--source", "emergence-kit")
    else:
        input_dir, extra = _install(src), ("--source", "companion-emergence")
    _put(src / rel, _BROKEN)
    if backup:
        _put(src / f"{rel}.bak1", healthy)
    before = _snapshot(src)

    code = _migrate(input_dir, *extra, "--json")

    if stops:
        _assert_stopped(home, capsys, code, Path(rel).name)
    else:
        report = _report(capsys)
        assert code == 0 and list(_names(report)) == [Path(rel).name]
        assert report["headline"].startswith("Import incomplete")
    assert _snapshot(src) == before


@pytest.mark.parametrize(
    ("name", "key", "content", "copy"),
    [
        ("crystallizations.db", "crystallizations_migrated", b"not a database", None),
        ("hebbian.db", "edges_migrated", b"", b"the copy"),
    ],
    ids=["not-a-database", "emptied-with-a-copy"],
)
def test_a_database_that_cannot_be_counted_is_named_and_not_counted_as_nothing(
    tmp_path, home, capsys, name, key, content, copy
):
    src = _install(tmp_path / "other")
    _put(src / name, content)
    if copy is not None:
        _put(src / f"{name}.bak1", copy)
    before = _snapshot(src)

    code = _migrate(src, "--source", "companion-emergence", "--json")

    report = _report(capsys)
    assert code == 0 and report["headline"] == "Migration complete."
    assert report[key] is None and report["memories_migrated"] == 1
    assert [item["file"] for item in report["uncounted"]] == [name] and report["uncounted"][0]["reason"]
    assert (home / "personas" / "bob" / name).read_bytes() == content
    assert _snapshot(src) == before
