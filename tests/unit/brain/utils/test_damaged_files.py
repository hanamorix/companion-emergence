"""#838 step 2 (spec 5.1, 5.4): the kept-aside path function, its constants and the one skip-name list."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from brain.dev_constants import BACKUPS_DIRNAME, DAMAGED_FILES_DIRNAME, RECOVER_BACKUP_PREFIX
from brain.utils.damaged_files import (
    KeepAside,
    is_skipped_dir_name,
    keep_aside_decision,
    kept_aside_path,
)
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


@pytest.mark.parametrize(
    "relative",
    [
        "persona_config.json",
        "kindled_link/identity_ed25519.key",
        "damaged_files/2026-01-01T00-00-00Z/x.json",  # a path already under damaged_files nests
    ],
    ids=["at-the-root", "nested", "already-kept"],
)
def test_a_file_is_kept_aside_under_the_stamp_at_its_relative_path(tmp_path, relative):
    persona = tmp_path / "Nell"
    source = persona / relative
    source.parent.mkdir(parents=True)
    source.write_text("{}")
    dest = kept_aside_path(persona, source, STAMP)
    assert dest == persona / "damaged_files" / STAMP / relative
    assert dest.parent.is_dir() and not dest.exists()
    assert kept_aside_path(persona, source, STAMP) == dest  # twice is fine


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
    ["damaged_files", "Damaged_Files", "DAMAGED_FILES", "recover-backup-20261215T120000", "recover-backup-", "RECOVER-BACKUP-1", "backups", "BACKUPS", "Backups", "change_log", "Change_Log"],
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
    "brain.health.json_io",
    "brain.health.walker",
    "brain.files.protected_memory",
    "brain.recovery.engine",
    "brain.chat.voice",
    "brain.felt_time.state",
    "brain.utils.damaged_files",
    "brain.health.blob_repair",  # #838 step 17: images and file_store import it; it imports report, json_io and the mover
    "brain.images",
    "brain.file_store",
    "brain.tools.impls.read_file",
    "brain.health.sidecar_sweep",
    "brain.files.read_guard",
    "brain.files.write_guard",
    "brain.utils.sqlite_open",  # #838 step 19: imports the shared mover at module level and the report lazily; every store imports it
    "brain.memory.known_names",
)


@pytest.mark.no_base_failure(reason="a standing guard: the modules import cleanly in a fresh interpreter, which also holds on the old code")
def test_the_moved_modules_import_cleanly_each_first_in_a_fresh_interpreter():
    """No import cycle among these modules, whichever loads first (#838 step 8).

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


# ---- #838 step 3: spec 5.1's root-decision order, one check for every caller of kept_aside_path --------------------------


@pytest.fixture
def roots(tmp_path, monkeypatch):
    """A data home with a persona folder under it, and a folder under neither (the persona's sibling outside the home)."""
    home = tmp_path / "home"
    persona = home / "personas" / "Nell"
    persona.mkdir(parents=True)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    monkeypatch.setenv("KINDLED_HOME", str(home))
    return {"home": home, "persona": persona, "outside": outside, "tmp": tmp_path}


# (the path asked about and the persona folder given, both under the fixture's folders; None: no persona folder), the decision.
# The persona folder is under the data home too: the order puts the persona first.
_PLAIN_DECISIONS = [
    pytest.param("home/personas/Nell/s.json", True, KeepAside.PERSONA, id="in-the-persona"),
    pytest.param("home/personas/Nell/kindled_link/k.key", True, KeepAside.PERSONA, id="in-a-sub-folder"),
    pytest.param("home/personas/Nell/not_yet_there.json", True, KeepAside.PERSONA, id="need-not-exist"),
    pytest.param("home/personas/Nell/s.json", False, KeepAside.NONE, id="no-persona-given"),
    pytest.param("home/files/protected_identities.json", True, KeepAside.NONE, id="under-home-not-persona"),
    pytest.param("home/files/protected_identities.json", False, KeepAside.NONE, id="under-home-no-persona"),
    pytest.param("home/personas/Other/s.json", True, KeepAside.NONE, id="another-persona"),
    pytest.param("elsewhere/s.json", True, KeepAside.NOT_REPAIRED, id="under-neither"),
    pytest.param("elsewhere/s.json", False, KeepAside.NOT_REPAIRED, id="under-neither-no-persona"),
    pytest.param("home/personas/Nell/../../../elsewhere/s.json", True, KeepAside.NOT_REPAIRED, id="dots-out"),
    pytest.param("elsewhere/../home/x.json", True, KeepAside.NONE, id="dots-into-home"),
    pytest.param("home/personas/Nell", True, KeepAside.NONE, id="the-persona-folder-itself"),
]


@pytest.mark.parametrize(("path", "given", "decision"), _PLAIN_DECISIONS)
def test_the_decision_for_a_path(roots, path, given, decision):
    p = roots["persona"]
    (p / "kindled_link").mkdir()
    (roots["home"] / "files").mkdir()
    assert keep_aside_decision(roots["tmp"] / path, p if given else None) is decision


def test_a_home_that_does_not_exist_holds_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path / "no_such_home"))
    assert keep_aside_decision(tmp_path / "s.json", None) is KeepAside.NOT_REPAIRED
    assert keep_aside_decision(tmp_path / "s.json", tmp_path) is KeepAside.PERSONA


@pytest.mark.parametrize(
    ("path", "persona", "decision"),
    [
        pytest.param("persona_link/s.json", "persona_link", KeepAside.PERSONA, id="linked-persona"),
        pytest.param("persona_link/s.json", "home/personas/Nell", KeepAside.PERSONA, id="linked-path-real-persona"),
        pytest.param("home/personas/Nell/to_outside/s.json", "home/personas/Nell", KeepAside.NOT_REPAIRED, id="link-out"),
        pytest.param("home/personas/Nell/to_home_files/s.json", "home/personas/Nell", KeepAside.NONE, id="link-into-home"),
        pytest.param("home/personas/Nell/back_inside/s.json", "home/personas/Nell", KeepAside.PERSONA, id="link-back-in"),
        # by the spelled path with its parent resolved (as kept_aside_path's): the link's target is not followed
        pytest.param("home/personas/Nell/link.json", "home/personas/Nell", KeepAside.PERSONA, id="linked-file"),
        pytest.param("elsewhere/into_home/s.json", None, KeepAside.NONE, id="outside-link-into-home"),
    ],
)
def test_the_decision_for_a_path_through_a_symlink(roots, requires_symlinks, path, persona, decision):
    p, home, out, tmp = roots["persona"], roots["home"], roots["outside"], roots["tmp"]
    (home / "files").mkdir()
    (out / "real.json").write_text("{}")
    links = {
        tmp / "persona_link": p,
        p / "to_outside": out,
        p / "to_home_files": home / "files",
        p / "back_inside": p,
        p / "link.json": out / "real.json",
        out / "into_home": home / "files",
    }
    for link, target in links.items():
        os.symlink(target, link)
    assert keep_aside_decision(tmp / path, None if persona is None else tmp / persona) is decision


def test_the_decision_and_the_path_function_agree_on_what_is_inside(roots):
    """PERSONA exactly when kept_aside_path would accept the path (the path function is asked only on PERSONA)."""
    p, out = roots["persona"], roots["outside"]
    for path in (p / "s.json", p / "a" / "b.json", out / "s.json", roots["home"] / "x.json", p / ".."):
        if keep_aside_decision(path, p) is KeepAside.PERSONA:
            kept_aside_path(p, path, STAMP)
        else:
            with pytest.raises(ValueError):
                kept_aside_path(p, path, STAMP)


# ---- #838 step 17: the one mover into damaged_files/ (a corrupt backup, a damaged blob) --------------------------------------


def test_move_aside_renames_the_file_into_its_stamp_folder_and_leaves_nothing_behind(roots):
    from brain.utils.damaged_files import move_aside

    p = roots["persona"]
    (p / "images").mkdir()
    blob = p / "images" / "a.png"
    blob.write_bytes(b"damaged")
    blob.chmod(0o640)
    kept = move_aside(blob, p, STAMP)
    assert kept == p / "damaged_files" / STAMP / "images" / "a.png"
    assert kept.read_bytes() == b"damaged" and not blob.exists()
    if os.name != "nt":
        assert kept.stat().st_mode & 0o777 == 0o640  # a rename keeps the mode


def test_move_aside_gives_a_taken_name_a_numbered_one_and_keeps_both(roots):
    from brain.utils.damaged_files import move_aside

    p = roots["persona"]
    names = []
    for content in (b"one", b"two", b"three"):
        (p / "s.json.bak1").write_bytes(content)
        names.append(move_aside(p / "s.json.bak1", p, STAMP).name)
    assert names == ["s.json.bak1", "s.json.bak1-1", "s.json.bak1-2"]
    folder = p / "damaged_files" / STAMP
    assert sorted(f.read_bytes() for f in folder.iterdir()) == [b"one", b"three", b"two"]


def test_move_aside_of_a_file_that_is_gone_raises_file_not_found_and_moves_nothing(roots):
    from brain.utils.damaged_files import move_aside

    p = roots["persona"]
    with pytest.raises(FileNotFoundError):
        move_aside(p / "gone.json", p, STAMP)
    assert not any((p / "damaged_files" / STAMP).glob("gone*"))


# ---- #838 step 19: the one linker (moved out of json_io's _quarantine_copy) and the public relative path ------------------------


def test_link_aside_keeps_the_bytes_by_a_hard_link_and_leaves_the_live_file(roots):
    from brain.utils.damaged_files import link_aside

    p = roots["persona"]
    (p / "kindled_link").mkdir()
    live = p / "kindled_link" / "k.key"
    live.write_bytes(b"damaged key")
    kept = link_aside(live, p, STAMP)
    assert kept == p / "damaged_files" / STAMP / "kindled_link" / "k.key"
    assert live.read_bytes() == b"damaged key" and kept.read_bytes() == b"damaged key"
    assert os.path.samefile(live, kept)  # a link: the live path was never absent


def test_link_aside_falls_back_to_a_copy_with_the_mode_when_links_are_refused(roots, monkeypatch):
    from brain.utils import damaged_files
    from brain.utils.damaged_files import link_aside

    def no_link(src, dst, **k):
        raise OSError(1, "links not supported")

    monkeypatch.setattr(damaged_files.os, "link", no_link)
    p = roots["persona"]
    live = p / "s.json"
    live.write_bytes(b"damaged")
    live.chmod(0o640)
    kept = link_aside(live, p, STAMP)
    assert kept.read_bytes() == b"damaged" and live.read_bytes() == b"damaged"
    assert not os.path.samefile(live, kept)
    if os.name != "nt":
        assert kept.stat().st_mode & 0o777 == 0o640  # the copy keeps the mode (copystat)


def test_link_aside_gives_a_taken_name_a_numbered_one(roots):
    from brain.utils.damaged_files import link_aside

    p = roots["persona"]
    (p / "s.json").write_bytes(b"x")
    names = [link_aside(p / "s.json", p, STAMP).name for _ in range(3)]
    assert names == ["s.json", "s.json-1", "s.json-2"]


def test_link_aside_of_a_file_that_is_gone_raises_file_not_found(roots):
    from brain.utils.damaged_files import link_aside

    p = roots["persona"]
    with pytest.raises(FileNotFoundError):
        link_aside(p / "gone.json", p, STAMP)


def test_a_failed_copy_leaves_no_half_written_kept_aside_file(roots, monkeypatch):
    from brain.utils import damaged_files
    from brain.utils.damaged_files import link_aside

    def no_link(src, dst, **k):
        raise OSError(1, "links not supported")

    def no_copy(src, dst, **k):
        dst.write(b"half")
        raise OSError(5, "disk")

    monkeypatch.setattr(damaged_files.os, "link", no_link)
    monkeypatch.setattr(damaged_files.shutil, "copyfileobj", no_copy)
    p = roots["persona"]
    (p / "s.json").write_bytes(b"damaged")
    with pytest.raises(OSError):
        link_aside(p / "s.json", p, STAMP)
    assert not [f for f in (p / "damaged_files" / STAMP).rglob("*") if f.is_file()]


def test_relative_to_persona_is_the_one_relative_path(roots):
    from brain.utils.damaged_files import relative_to_persona

    p = roots["persona"]
    assert relative_to_persona(p, p / "kindled_link" / "kindled_link.db") == Path("kindled_link") / "kindled_link.db"
    with pytest.raises(ValueError):
        relative_to_persona(p, roots["outside"] / "x.db")
