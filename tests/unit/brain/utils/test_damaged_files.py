"""#838 step 2 (spec 5.1, 5.4): the kept-aside path function, its constants and the one skip-name list."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from brain.dev_constants import BACKUPS_DIRNAME, DAMAGED_FILES_DIRNAME, RECOVER_BACKUP_PREFIX
from brain.utils.damaged_files import is_skipped_dir_name, kept_aside_path
from tests.source_tree import tree_sources

STAMP = "2026-04-25T18-30-00.123456Z"


def test_the_constants_have_the_spec_values():
    assert DAMAGED_FILES_DIRNAME == "damaged_files"
    assert RECOVER_BACKUP_PREFIX == "recover-backup-"
    assert RECOVER_BACKUP_PREFIX == RECOVER_BACKUP_PREFIX.lower()
    assert BACKUPS_DIRNAME == "backups"


def test_each_kept_aside_name_is_spelled_once_in_brain():
    """One constant per name (#838 5.1): the literal text appears in no other file of brain/."""
    home = "brain/dev_constants.py"
    sources = tree_sources("brain")
    # the text a spelling starts with: the prefix is also spelled inside an f-string, so it has no closing quote
    needles = {"damaged_files": ('"damaged_files"', "'damaged_files'"), "recover-backup-": ('"recover-backup-', "'recover-backup-"), "backups": ('"backups"', "'backups'")}
    for name, (double, single) in needles.items():
        assert sorted(rel for rel, text in sources.items() if double in text) == [home], name
        assert not [rel for rel, text in sources.items() if single in text], name


def test_the_recovery_engine_makes_its_safety_folder_from_the_prefix(tmp_path):
    from datetime import UTC, datetime

    from brain.memory.store import Memory, MemoryStore
    from brain.recovery.engine import run_recovery

    persona = tmp_path / "Canary"
    persona.mkdir()
    for root in (persona, tmp_path / "src"):
        root.mkdir(exist_ok=True)
        store = MemoryStore(root / "memories.db")
        store.create(Memory(id="S", content="survivor", memory_type="conversation", domain="us",
                            created_at=datetime(2026, 4, 1, tzinfo=UTC), importance=10.0))
        store.close()
    report = run_recovery(persona, source_dir=tmp_path / "src", dry_run=False)
    folder = Path(report.backup_path)
    assert folder.parent == persona and re.fullmatch(re.escape(RECOVER_BACKUP_PREFIX) + r"\d{8}T\d{6}", folder.name)
    assert (folder / "memories.db").is_file()


def test_a_file_in_the_persona_folder_is_kept_aside_under_the_stamp(tmp_path):
    persona = tmp_path / "Nell"
    persona.mkdir()
    (persona / "persona_config.json").write_text("{}")
    dest = kept_aside_path(persona, persona / "persona_config.json", STAMP)
    assert dest == persona / "damaged_files" / STAMP / "persona_config.json"
    assert dest.parent.is_dir() and not dest.exists()
    assert not (persona / "damaged_files" / STAMP / "persona_config.json").exists()


def test_a_nested_file_keeps_its_relative_path(tmp_path):
    persona = tmp_path / "Nell"
    (persona / "kindled_link").mkdir(parents=True)
    dest = kept_aside_path(persona, persona / "kindled_link" / "identity_ed25519.key", STAMP)
    assert dest == persona / "damaged_files" / STAMP / "kindled_link" / "identity_ed25519.key"
    assert dest.parent.is_dir() and not dest.exists()
    again = kept_aside_path(persona, persona / "kindled_link" / "identity_ed25519.key", STAMP)  # twice is fine
    assert again == dest


def test_a_path_already_under_damaged_files_nests(tmp_path):
    persona = tmp_path / "Nell"
    old = persona / "damaged_files" / "2026-01-01T00-00-00Z"
    old.mkdir(parents=True)
    dest = kept_aside_path(persona, old / "x.json", STAMP)
    assert dest == persona / "damaged_files" / STAMP / "damaged_files" / "2026-01-01T00-00-00Z" / "x.json"


def test_a_clash_takes_a_numbered_name_and_attempt_zero_takes_none(tmp_path):
    persona = tmp_path / "Nell"
    persona.mkdir()
    f = persona / "voice.md"
    assert kept_aside_path(persona, f, STAMP, 0).name == "voice.md"
    assert kept_aside_path(persona, f, STAMP, 1).name == "voice.md-1"
    assert kept_aside_path(persona, f, STAMP, 12).name == "voice.md-12"
    with pytest.raises(ValueError, match="negative"):
        kept_aside_path(persona, f, STAMP, -1)


def _nothing_created(persona: Path) -> bool:
    return not (persona / DAMAGED_FILES_DIRNAME).exists()


def test_a_path_outside_the_persona_folder_is_refused_and_creates_nothing(tmp_path):
    persona = tmp_path / "Nell"
    persona.mkdir()
    sibling = tmp_path / "Nell2"  # shares the persona name as a prefix
    sibling.mkdir()
    for bad in (tmp_path / "x.json", sibling / "x.json", persona / ".." / "x.json", Path("/etc/hosts"), persona, persona / "..", persona / "."):
        with pytest.raises(ValueError, match="not inside|not a file inside|not a file inside it"):
            kept_aside_path(persona, bad, STAMP)
        assert _nothing_created(persona) and _nothing_created(sibling)


@pytest.mark.parametrize("stamp", ["..", "", "/abs", "a/b", "2026-04-25T18:30:00Z", "damaged_files", "2026-04-25T24-00-00Z"])
def test_a_stamp_that_is_not_a_stamp_is_refused_and_creates_nothing(tmp_path, stamp):
    persona = tmp_path / "Nell"
    persona.mkdir()
    with pytest.raises(ValueError, match="filename-safe timestamp"):
        kept_aside_path(persona, persona / "x.json", stamp)
    assert _nothing_created(persona) and not (tmp_path / "x.json").exists()


def test_a_relative_persona_folder_gives_the_same_relative_path(tmp_path, monkeypatch):
    (tmp_path / "Nell" / "sub").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    dest = kept_aside_path(Path("Nell"), Path("Nell") / "sub" / "a.json", STAMP)
    assert dest == Path("Nell") / "damaged_files" / STAMP / "sub" / "a.json"
    assert (tmp_path / "Nell" / "damaged_files" / STAMP / "sub").is_dir()


def test_a_persona_folder_reached_through_a_symlink_gives_the_real_relative_path(tmp_path, requires_symlinks):
    real = tmp_path / "real"
    (real / "sub").mkdir(parents=True)
    link = tmp_path / "link"
    os.symlink(real, link, target_is_directory=True)
    dest = kept_aside_path(link, real / "sub" / "a.json", STAMP)
    assert dest == link / "damaged_files" / STAMP / "sub" / "a.json"
    assert (real / "damaged_files" / STAMP / "sub").is_dir()


def test_a_symlinked_subfolder_is_judged_by_where_it_really_is(tmp_path, requires_symlinks):
    persona = tmp_path / "Nell"
    persona.mkdir()
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    inside = persona / "real_sub"
    inside.mkdir()
    os.symlink(outside, persona / "out_link", target_is_directory=True)
    os.symlink(inside, persona / "in_link", target_is_directory=True)
    with pytest.raises(ValueError, match="not inside"):
        kept_aside_path(persona, persona / "out_link" / "a.json", STAMP)
    assert _nothing_created(persona)
    dest = kept_aside_path(persona, persona / "in_link" / "a.json", STAMP)
    assert dest == persona / "damaged_files" / STAMP / "real_sub" / "a.json"


@pytest.mark.parametrize(
    "name",
    ["damaged_files", "Damaged_Files", "DAMAGED_FILES", "recover-backup-20261215T120000", "recover-backup-", "RECOVER-BACKUP-1", "backups", "BACKUPS", "Backups"],
)
def test_the_skip_list_names_the_folders_that_hold_copies_that_look_live(name):
    assert is_skipped_dir_name(name) is True


@pytest.mark.parametrize(
    "name",
    ["backups2", "my_backups", "backups.old", "damaged_files.bak", "damaged_files2", "recover-backup", "xrecover-backup-1", "memories", "state", "images", "files", ""],
)
def test_the_skip_list_does_not_skip_other_names(name):
    assert is_skipped_dir_name(name) is False


def test_a_symlink_to_a_file_is_kept_aside_under_its_own_name(tmp_path, requires_symlinks):
    persona = tmp_path / "Nell"
    persona.mkdir()
    target = persona / "real_name.json"
    target.write_text("{}")
    os.symlink(target, persona / "link_name.json")
    dest = kept_aside_path(persona, persona / "link_name.json", STAMP)
    assert dest == persona / "damaged_files" / STAMP / "link_name.json"


_CYCLE_MODULES = (
    "brain.health.attempt_heal",
    "brain.health.json_io",
    "brain.health.walker",
    "brain.files.protected_memory",
    "brain.recovery.engine",
    "brain.chat.voice",
    "brain.felt_time.state",
)


@pytest.mark.no_base_failure(reason="a standing guard: the modules import cleanly in a fresh interpreter, which also holds on the old code")
def test_the_moved_modules_import_cleanly_each_first_in_a_fresh_interpreter():
    """json_io no longer imports attempt_heal and attempt_heal imports json_io: no cycle, whichever loads first.

    The child runs from the repo root with the repo root first on PYTHONPATH (as tests/unit/brain/test_s6_import_order.py does)
    and checks ``brain`` came from this checkout, so an editable install of another checkout cannot stand in for it.
    """
    root = Path(__file__).resolve().parents[4]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(root), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    for module in _CYCLE_MODULES:
        code = f"import {module}, brain, pathlib\nassert pathlib.Path(brain.__file__).resolve().is_relative_to(pathlib.Path({str(root)!r}).resolve()), brain.__file__\n"
        proc = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, timeout=300, check=False)
        assert proc.returncode == 0, f"{module}: {proc.stderr[-1500:]}"
