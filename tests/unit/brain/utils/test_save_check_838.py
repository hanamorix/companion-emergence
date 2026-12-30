"""The shared save checks the current file before it turns it into ``.bak1`` (#838 spec 7.1, S101).

A damaged current file is set aside under the persona folder's ``damaged_files/`` and the chain is left as it is; with no
folder to keep it in, it rotates into ``.bak1`` and is logged; a healthy file, or one that only a stricter reader rejects,
rotates. Synthetic files only.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from brain import dev_constants
from brain.engines.heartbeat import HeartbeatState
from brain.health import json_io
from brain.migrator.report import write_source_manifest
from brain.paths import get_home
from brain.persona_config import PersonaConfig
from brain.utils import atomic_write, damaged_files, log_throttle

SUFFIX = {"json": "f.json", "jsonl": "f.jsonl", "text": "f.md"}


@pytest.fixture(autouse=True)
def _fresh_throttle():
    log_throttle._last.clear()
    yield
    log_throttle._last.clear()


def _save(kind: str, path: Path, n: int, persona_dir: Path | None) -> None:
    if kind == "json":
        json_io.write_json(path, {"n": n}, backups=3, persona_dir=persona_dir)
    elif kind == "jsonl":
        json_io.write_jsonl(path, [{"n": n}], backups=3, persona_dir=persona_dir)
    else:
        atomic_write.save_with_backup_text(path, f"note {n}", 3, persona_dir=persona_dir)


def _chain(path: Path) -> list[bytes]:
    return [path.with_name(f"{path.name}.bak{i}").read_bytes() for i in (1, 2, 3)]


def _fill(kind: str, path: Path, persona_dir: Path | None) -> list[bytes]:
    """Four saves: a current file and three different good backups."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for n in range(4):
        _save(kind, path, n, persona_dir)
    return _chain(path)


def _kept(persona_dir: Path) -> list[Path]:
    root = persona_dir / dev_constants.DAMAGED_FILES_DIRNAME
    return [p for p in root.rglob("*") if p.is_file()]


def _rows(persona_dir: Path) -> list[dict]:
    return [a for row in json_io.read_jsonl(persona_dir / dev_constants.HEARTBEAT_LOG_NAME) for a in row["anomalies"]]


DAMAGED = [
    ("json", b'{"n": 3', "cut"),
    ("json", b'{"n": 3}\x00\x00', "nul"),
    ("json", b'{"n": "\xff"}', "badutf8"),
    ("json", b"", "empty"),
    ("jsonl", b'{"n": 3}\n{"n": ', "torn"),
    ("jsonl", b'{"n":\x00 3}\n', "nul"),
    ("jsonl", b'{"n": "\xff"}\n', "badutf8"),
    ("text", b"ok\xff", "badutf8"),
    ("text", b"a\x00b", "nul"),
]


@pytest.mark.parametrize("kind, damaged", [d[:2] for d in DAMAGED], ids=[f"{d[0]}-{d[2]}" for d in DAMAGED])
def test_a_damaged_current_file_is_set_aside_and_the_backups_stay(tmp_path, kind, damaged):
    path = tmp_path / "state" / SUFFIX[kind]
    good = _fill(kind, path, tmp_path)
    path.write_bytes(damaged)

    _save(kind, path, 9, tmp_path)

    assert _chain(path) == good
    assert b"9" in path.read_bytes()
    [kept] = _kept(tmp_path)
    assert (kept.read_bytes(), kept.name, kept.parent.name) == (damaged, path.name, "state")
    [row] = _rows(tmp_path)
    assert (row["file"], row["kind"], row["action"]) == (path.name, "json_parse_error", "kept_aside")
    assert row["quarantine_path"] == kept.relative_to(tmp_path).as_posix()
    assert not list(path.parent.glob("*.new"))


HEALTHY = [
    ("json", b"[]", "other-shape"),
    ("json", b'\xef\xbb\xbf{"n": 3}', "bom"),
    ("jsonl", b'[1]\n\n{"n": 3}\r\n', "non-object-line"),
    ("jsonl", b"", "empty"),
    ("text", b"", "empty"),
    ("text", b"  \n", "blank"),
]


@pytest.mark.parametrize("kind, current", [h[:2] for h in HEALTHY], ids=[f"{h[0]}-{h[2]}" for h in HEALTHY])
def test_a_file_that_only_a_stricter_reader_could_reject_rotates(tmp_path, kind, current):
    path = tmp_path / SUFFIX[kind]
    good = _fill(kind, path, tmp_path)
    path.write_bytes(current)

    _save(kind, path, 9, tmp_path)

    assert _chain(path) == [current, *good[:2]]
    assert not _kept(tmp_path) and not _rows(tmp_path)


@pytest.mark.parametrize("folder", ["none-under-home", "none-outside-home", "another-folder"])
def test_with_no_folder_that_holds_the_file_it_rotates_and_warns(tmp_path, caplog, folder):
    root = get_home() if folder == "none-under-home" else tmp_path / "files"
    persona_dir = tmp_path / "other" if folder == "another-folder" else None
    path = root / "f.json"
    good = _fill("json", path, persona_dir)
    path.write_bytes(b"{cut")

    with caplog.at_level(logging.WARNING):
        _save("json", path, 9, persona_dir)

    assert _chain(path) == [b"{cut", *good[:2]]
    assert b"9" in path.read_bytes()
    assert not _kept(tmp_path) and not _kept(get_home())
    assert any("f.json" in r.getMessage() and "first backup" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "name, save",
    [
        ("persona_config.json", lambda path, folder: PersonaConfig().save(path, persona_dir=folder)),
        ("heartbeat_state.json", lambda path, folder: HeartbeatState.fresh("manual").save(path, persona_dir=folder)),
        ("source-manifest.json", lambda path, folder: write_source_manifest(path, [], persona_dir=folder)),
    ],
    ids=["class-save-config", "class-save-state", "migrator-manifest"],
)
def test_a_save_that_passes_the_folder_on_sets_the_damaged_file_aside(tmp_path, name, save):
    path = tmp_path / name
    save(path, tmp_path)
    path.write_bytes(b"{cut")

    save(path, tmp_path)

    assert [p.read_bytes() for p in _kept(tmp_path)] == [b"{cut"]


def test_keep_no_copy_rotates_the_damaged_file(tmp_path):
    path = tmp_path / "f.json"
    good = _fill("json", path, tmp_path)
    path.write_bytes(b"{cut")

    json_io.write_json(path, {"n": 9}, backups=3, persona_dir=tmp_path, keep_no_copy=lambda: True)

    assert _chain(path) == [b"{cut", *good[:2]]
    assert not _kept(tmp_path) and not _rows(tmp_path)


def _boom(*_args, **_kwargs):
    raise RuntimeError("injected")


@pytest.mark.parametrize(
    "target, name, set_aside",
    [
        (damaged_files, "kept_aside_path", False),
        (atomic_write, "_damage_of", False),
        (json_io, "report_damaged_at_save", True),
    ],
    ids=["set-aside", "check", "report"],
)
def test_a_save_never_fails_because_of_the_check(tmp_path, monkeypatch, target, name, set_aside):
    path = tmp_path / "f.json"
    good = _fill("json", path, tmp_path)
    path.write_bytes(b"{cut")
    monkeypatch.setattr(target, name, _boom)

    _save("json", path, 9, tmp_path)

    assert b"9" in path.read_bytes()
    assert _chain(path) == (good if set_aside else [b"{cut", *good[:2]])


def test_the_kept_bytes_are_the_judged_bytes_and_the_row_follows_the_publish(tmp_path, monkeypatch):
    path = tmp_path / "f.json"
    _fill("json", path, tmp_path)
    path.write_bytes(b"{cut")
    copy = atomic_write._copy_for_backup

    def copy_then_another_writer(src: Path, dst: Path) -> bool:
        made = copy(src, dst)
        src.write_bytes(b'{"n": "another writer"}')
        return made

    current_at_report = []
    report = json_io.report_damaged_at_save

    def report_seeing(*args):
        current_at_report.append(path.read_bytes())
        report(*args)

    monkeypatch.setattr(atomic_write, "_copy_for_backup", copy_then_another_writer)
    monkeypatch.setattr(json_io, "report_damaged_at_save", report_seeing)

    _save("json", path, 9, tmp_path)

    assert [p.read_bytes() for p in _kept(tmp_path)] == [b"{cut"]
    assert current_at_report == [path.read_bytes()] and b"9" in current_at_report[0]
