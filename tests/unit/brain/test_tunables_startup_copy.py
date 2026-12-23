"""#838 spec 7.6: each bridge start keeps one copy, ``tunables.toml.bak1``, of a settings file that parses.

Synthetic names only; ``KINDLED_HOME`` is a tmp dir.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from brain import tunables
from brain.health import unreadable
from brain.tunables_migration import migrate_legacy_json
from brain.utils import atomic_write, unreadable_marks

_FILE = "tunables.toml"
_COPY = "tunables.toml.bak1"
_USER = b'# my note\n"area.kept" = 7\n'


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    tunables._reset_for_tests()
    tunables.register("area.added", 1, description="A thing.")
    yield tmp_path
    tunables._reset_for_tests()
    for path in unreadable_marks.noted():
        unreadable_marks.forget(path)


def _start() -> None:
    tunables.sync_file(startup_copy=True)


def _leftovers(home: Path) -> list[str]:
    return sorted(p.name for p in home.iterdir() if p.name.endswith(".new"))


def test_the_copy_is_the_file_as_found_and_is_remade_only_when_the_file_changed(home):
    (home / _FILE).write_bytes(_USER)

    _start()
    assert (home / _COPY).read_bytes() == _USER  # as found, not as the pass rewrote it
    assert (home / _FILE).read_bytes() != _USER

    _start()
    synced = (home / _FILE).read_bytes()
    assert (home / _COPY).read_bytes() == synced
    inode = (home / _COPY).stat().st_ino

    _start()
    assert (home / _COPY).stat().st_ino == inode
    assert _leftovers(home) == []


@pytest.mark.parametrize(
    "case",
    ["unparsable", "not-utf8", "zero-bytes", "missing", "unreadable"],
)
def test_a_file_that_does_not_read_ok_never_replaces_the_copy(home, monkeypatch, case):
    (home / _FILE).write_bytes(_USER)
    _start()
    if case == "missing":
        (home / _FILE).unlink()
    elif case == "unreadable":
        real = tunables.toml_io.read_bytes_stat

        def locked(path):
            if Path(path).name == _FILE:
                raise PermissionError(13, "locked", str(path))
            return real(path)

        monkeypatch.setattr(tunables.toml_io, "read_bytes_stat", locked)
    else:
        (home / _FILE).write_bytes({"unparsable": b"a = = 1\n", "not-utf8": b"a = \xff\n", "zero-bytes": b""}[case])

    _start()

    assert (home / _COPY).read_bytes() == _USER


@pytest.mark.parametrize("failing", ["copy-raises", "copy-unparsable", "replace-raises"])
def test_a_copy_that_fails_keeps_the_old_one_and_the_pass_goes_on(home, monkeypatch, caplog, failing):
    (home / _COPY).write_bytes(b'"area.old" = 1\n')
    (home / _FILE).write_bytes(_USER)

    real_replace = atomic_write.replace_file

    def raises(*_args):
        raise OSError("disk full")

    def unparsable(_src, dst):
        Path(dst).write_bytes(b"a = = 1\n")
        return True

    def refused(src, dst):
        if Path(dst).name == _COPY:
            raise OSError("locked")
        real_replace(src, dst)

    if failing == "replace-raises":
        monkeypatch.setattr(atomic_write, "replace_file", refused)
    else:
        monkeypatch.setattr(atomic_write, "_copy_for_backup", raises if failing == "copy-raises" else unparsable)

    _start()

    assert (home / _COPY).read_bytes() == b'"area.old" = 1\n'
    assert b"area.added" in (home / _FILE).read_bytes()
    assert _leftovers(home) == []
    assert any("start-up copy stays" in r.getMessage() for r in caplog.records)


def test_the_old_json_fold_does_not_remake_the_copy(home):
    """The fold runs the boot pass again after the bridge's own, when the file already holds the pass's rewrite."""
    (home / _FILE).write_bytes(_USER)
    (home / "tunables.json").write_bytes(b"{ not json")
    _start()

    migrate_legacy_json(home, complete_registry=True)

    assert (home / _COPY).read_bytes() == _USER


def test_the_newest_valid_backup_of_the_settings_file_is_the_start_up_copy(home):
    """The lookup the replace offer makes (6.5): from a persona's folder, for the home's file."""
    persona = home / "personas" / "bob"
    persona.mkdir(parents=True)
    (home / _FILE).write_bytes(_USER)
    _start()

    found = unreadable._newest_valid_backup(persona, home / _FILE)
    assert found is not None and found[0] == _USER

    (home / _COPY).write_bytes(b"a = = 1\n")
    assert unreadable._newest_valid_backup(persona, home / _FILE) is None
