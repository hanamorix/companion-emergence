"""#838 3.12: what an import's folder swap leaves behind. A source without write permission imports and the build is writable; a
folder keeps the permissions of the one it replaces; a Ctrl+C between the renames puts the old folder back or says where it is;
an `--output` under a file is refused; an empty `--output` folder stays where it is until the swap.

Every path here is under ``tmp_path``: :func:`_run` asserts it before each run."""

from __future__ import annotations

import json
import os
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain.bridge.daemon import acquire_lock, release_lock
from brain.memory.store import Memory, MemoryStore
from brain.migrator import install_swap
from brain.migrator.cli import build_parser
from brain.paths import get_home
from brain.utils import file_ops

_NO_MODES = sys.platform.startswith("win") or os.geteuid() == 0
posix_modes = pytest.mark.skipif(_NO_MODES, reason="folder modes do not stop this user")


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path.resolve() / "home"
    (home / "personas").mkdir(parents=True)
    monkeypatch.setenv("KINDLED_HOME", str(home))
    monkeypatch.delenv("NELLBRAIN_HOME", raising=False)
    assert get_home() == home
    return home


def _source(root: Path, source: str, memories: str | None = None) -> Path:
    """A made-up source: the kit's, or another install's folder."""
    root.mkdir(parents=True)
    if source == "emergence-kit":
        record = {"id": "m1", "content": "from Bob", "created_at": "2024-01-01T00:00:00+00:00", "emotions": {}}
        (root / "memories_v2.json").write_text(json.dumps([record]) if memories is None else memories, encoding="utf-8")
        (root / "personality.json").write_text("{}", encoding="utf-8")
        return root
    store = MemoryStore(db_path=root / "memories.db")
    memory = Memory(
        id="m1", content="from Bob", memory_type="conversation", domain="us", created_at=datetime(2024, 1, 1, tzinfo=UTC)
    )
    store.create(memory, fold=False, check_names=False)
    store.close()
    (root / "persona_config.json").write_text('{"user_name": "Bob"}', encoding="utf-8")
    (root / "notes").mkdir()
    (root / "notes" / "n.md").write_text("a note", encoding="utf-8")
    return root


def _kindled(folder: Path) -> Path:
    folder.mkdir(parents=True)
    (folder / "voice.md").write_text("her voice", encoding="utf-8")
    (folder / "memories.db").write_bytes(b"hers")
    return folder


def _run(tmp_path: Path, input_dir: Path, *, source: str = "emergence-kit", output: Path | None = None) -> str:
    """Run `nell migrate --force` into `--output`, or else `--install-as bob`; return how it ended."""
    scratch = str(tmp_path.resolve()) + os.sep
    for path in (get_home(), input_dir, *([] if output is None else [output])):
        assert str(path.resolve()).startswith(scratch), f"outside the scratch folder: {path}"
    where = ["--install-as", "bob"] if output is None else ["--output", str(output)]
    argv = ["--source", source, "--input", str(input_dir), *where, "--force", "--force-preflight"]
    args = build_parser().parse_args(argv)
    try:
        return f"exit {args.func(args)}"
    except Exception as exc:  # noqa: BLE001 - a traceback for the person; the tests tell it from a refusal
        return f"traceback {type(exc).__name__}: {exc}"


def _tree(folder: Path) -> list[Path]:
    return [folder, *sorted(folder.rglob("*"))]


def _snapshot(folder: Path) -> dict[str, tuple[int, bytes]]:
    return {
        str(p.relative_to(folder)): (stat.S_IMODE(p.stat().st_mode), p.read_bytes() if p.is_file() else b"")
        for p in _tree(folder)
    }


@contextmanager
def _no_write(folder: Path) -> Iterator[None]:
    modes = [(p, stat.S_IMODE(p.stat().st_mode)) for p in _tree(folder)]
    for path, mode in reversed(modes):
        path.chmod(mode & ~0o222)
    try:
        yield
    finally:
        for path, mode in modes:
            path.chmod(mode)


# --- a source without write permission ------------------------------------------------------------------------------------


@pytest.mark.parametrize("source", ["emergence-kit", "companion-emergence"])
def test_a_source_without_write_permission_imports_and_stays_as_it_was(tmp_path, home, source):
    input_dir = _source(tmp_path / "disc", source)
    bob = home / "personas" / "bob"
    with _no_write(input_dir):
        before = _snapshot(input_dir)
        ends = [_run(tmp_path, input_dir, source=source) for _ in range(2)]
        assert (ends, _snapshot(input_dir)) == (["exit 0", "exit 0"], before)
    assert [p for p in _tree(bob) if not p.stat().st_mode & stat.S_IWUSR] == []
    assert not (home / "personas" / "bob.new").exists()


@posix_modes
def test_a_stopped_copy_of_a_read_only_source_leaves_no_build(tmp_path, home):
    input_dir = _source(tmp_path / "disc", "companion-emergence")
    hidden = input_dir / "cannot_read"
    hidden.write_text("x", encoding="utf-8")
    hidden.chmod(0)
    with _no_write(input_dir):
        assert _run(tmp_path, input_dir, source="companion-emergence") == "exit 1"
    assert list((home / "personas").glob("bob*")) == []


@posix_modes
def test_a_read_only_build_left_by_an_earlier_run_is_cleared(tmp_path, home):
    new = _source(home / "personas" / "bob.new", "companion-emergence")
    for path in reversed(_tree(new)):
        path.chmod(stat.S_IMODE(path.stat().st_mode) & ~0o222)
    assert _run(tmp_path, _source(tmp_path / "kit", "emergence-kit")) == "exit 0"
    assert not new.exists()


@pytest.mark.parametrize("when", ["before_the_run", "after_a_stopped_run"])
def test_a_leftover_that_cannot_be_deleted_is_named(tmp_path, home, monkeypatch, capsys, when):
    new = home / "personas" / "bob.new"
    memories = None
    if when == "before_the_run":
        new.mkdir()
    else:
        memories = "{"  # stops the import
    input_dir = _source(tmp_path / "kit", "emergence-kit", memories)

    def refused(path):
        if Path(path).exists():
            raise PermissionError("refused")

    monkeypatch.setattr(file_ops, "delete_tree", refused)
    assert _run(tmp_path, input_dir) == "exit 1"
    assert str(new) in capsys.readouterr().err


@pytest.mark.skipif(sys.platform != "darwin", reason="the locked flag is macOS's")
@pytest.mark.no_base_failure(reason="runs on macOS only: skipped on the Linux machine that makes the new-tests check")
@pytest.mark.parametrize("source", ["emergence-kit", "companion-emergence"])
def test_a_locked_source_file_is_not_locked_in_the_install(tmp_path, home, source):
    input_dir = _source(tmp_path / "disc", source)
    locked = input_dir / ("personality.json" if source == "emergence-kit" else "persona_config.json")
    os.chflags(locked, stat.UF_IMMUTABLE)
    try:
        assert [_run(tmp_path, input_dir, source=source) for _ in range(2)] == ["exit 0", "exit 0"]
        assert locked.stat().st_flags & stat.UF_IMMUTABLE
        assert not (home / "personas" / "bob" / locked.name).stat().st_flags & stat.UF_IMMUTABLE
    finally:
        for path in tmp_path.rglob(locked.name):
            os.chflags(path, 0)


# --- the permissions of the folder that is replaced -----------------------------------------------------------------------


@posix_modes
@pytest.mark.parametrize("what", ["empty_output", "earlier_output", "installed_kindled"])
def test_a_private_folder_stays_private(tmp_path, home, monkeypatch, what):
    input_dir = _source(tmp_path / "kit", "emergence-kit")
    out = None if what == "installed_kindled" else tmp_path / "private"
    target = home / "personas" / "bob" if out is None else out
    if what == "installed_kindled":
        _kindled(target)
    elif what == "empty_output":
        target.mkdir()
    else:
        assert _run(tmp_path, input_dir, output=out) == "exit 0"
    target.chmod(0o700)
    building: list[int] = []
    swap = install_swap.install_over

    def seen(final, work):
        building.append(stat.S_IMODE(work.stat().st_mode))
        return swap(final, work)

    monkeypatch.setattr(install_swap, "install_over", seen)  # `output_build`'s; the installs import their own
    assert _run(tmp_path, input_dir, output=out) == "exit 0"
    assert stat.S_IMODE(target.stat().st_mode) == 0o700
    assert building == ([] if out is None else [0o700])  # private while it was filled


@posix_modes
def test_a_build_kept_because_the_kindled_is_running_is_private(tmp_path, home, monkeypatch):
    input_dir = _source(tmp_path / "other", "companion-emergence")
    input_dir.chmod(0o755)
    bob = _kindled(home / "personas" / "bob")
    bob.chmod(0o700)
    monkeypatch.setattr(install_swap, "refuse_if_in_use", lambda folder: None)
    fd = acquire_lock(bob)  # a start during the copy
    try:
        assert _run(tmp_path, input_dir, source="companion-emergence") == "exit 1"
    finally:
        release_lock(bob, fd)
    assert stat.S_IMODE((home / "personas" / "bob.new").stat().st_mode) == 0o700


# --- Ctrl+C and a kill at the swap ----------------------------------------------------------------------------------------


def _swap_pair(tmp_path: Path) -> tuple[Path, Path]:
    live, work = tmp_path / "carol", tmp_path / "carol.new"
    for folder, text in ((live, "old"), (work, "new")):
        folder.mkdir()
        (folder / "note").write_text(text, encoding="utf-8")
    return live, work


def _note(folder: Path) -> str:
    return (folder / "note").read_text(encoding="utf-8")


@pytest.mark.parametrize("call,done", [(1, False), (1, True), (2, False), (2, True)])
def test_ctrl_c_at_a_rename_leaves_one_whole_folder_and_says_where_the_old_one_is(
    tmp_path, monkeypatch, capsys, call, done
):
    live, work = _swap_pair(tmp_path)
    real, calls = os.rename, []

    def interrupted(src, dst):
        calls.append(src)
        if len(calls) != call:
            return real(src, dst)
        if done:
            real(src, dst)
        raise KeyboardInterrupt

    monkeypatch.setattr(install_swap.os, "rename", interrupted)
    with pytest.raises(KeyboardInterrupt):
        install_swap.install_over(live, work)
    backups = list(tmp_path.glob("carol.backup-*"))
    said = capsys.readouterr().err
    if (call, done) == (2, True):
        assert (_note(live), [_note(b) for b in backups]) == ("new", ["old"])
        assert str(backups[0]) in said
    else:
        assert (_note(live), backups) == ("old", [])
        assert str(live) in said


def test_a_put_back_that_fails_names_the_backup_and_raises_the_first_error(tmp_path, monkeypatch, capsys):
    live, work = _swap_pair(tmp_path)
    real, calls = os.rename, []

    def fails(src, dst):
        calls.append(src)
        if len(calls) == 1:
            return real(src, dst)
        raise OSError(f"failure {len(calls)}")

    monkeypatch.setattr(install_swap.os, "rename", fails)
    with pytest.raises(OSError, match="failure 2"):
        install_swap.install_over(live, work)
    (backup,) = tmp_path.glob("carol.backup-*")
    assert _note(backup) == "old"
    assert str(backup) in capsys.readouterr().err


@pytest.mark.parametrize("how", ["install_as", "output"])
def test_the_next_run_after_a_kill_names_the_backup(tmp_path, home, capsys, how):
    out = None if how == "install_as" else tmp_path / "bob"
    target = home / "personas" / "bob" if out is None else out
    backup = _kindled(target.with_name("bob.backup-20240101T000000000000"))
    before = _snapshot(backup)
    assert _run(tmp_path, _source(tmp_path / "kit", "emergence-kit"), output=out) == "exit 0"
    assert str(backup) in capsys.readouterr().err
    assert _snapshot(backup) == before


# --- `--output` under a file, and an empty `--output` folder --------------------------------------------------------------


@pytest.mark.parametrize("below", [("sub",), ("sub", "deeper"), ()], ids=["sub", "deeper", "the_file"])
def test_an_output_that_is_under_a_file_is_refused(tmp_path, capsys, below):
    blocker = tmp_path / "a_file"
    blocker.write_text("x", encoding="utf-8")
    assert _run(tmp_path, _source(tmp_path / "kit", "emergence-kit"), output=blocker.joinpath(*below)) == "exit 1"
    assert str(blocker) in capsys.readouterr().err
    assert blocker.read_text(encoding="utf-8") == "x"


def test_an_empty_output_folder_is_still_there_when_the_swap_is_refused(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    input_dir = _source(tmp_path / "kit", "emergence-kit")
    real = os.rename

    def build_stays(src, dst):
        if ".new-" in Path(src).name:
            raise PermissionError("held open")
        return real(src, dst)

    with monkeypatch.context() as patched:
        patched.setattr(install_swap.os, "rename", build_stays)
        assert _run(tmp_path, input_dir, output=out).startswith("traceback PermissionError")
    assert out.is_dir() and not (out / "memories.db").exists()
    assert _run(tmp_path, input_dir, output=out) == "exit 0"  # still counts as empty
    assert (out / "memories.db").exists()
    assert list(tmp_path.glob("out.backup-*")) == []


def test_a_finished_build_dropped_at_a_busy_output_is_said_to_be_deleted(tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    input_dir = _source(tmp_path / "kit", "emergence-kit")
    assert _run(tmp_path, input_dir, output=out) == "exit 0"
    capsys.readouterr()
    monkeypatch.setattr(install_swap, "lock_holder", lambda folder: None)
    fd = acquire_lock(out)
    try:
        assert _run(tmp_path, input_dir, output=out) == "exit 1"
    finally:
        release_lock(out, fd)
    assert "was deleted" in capsys.readouterr().err
    assert list(tmp_path.glob("out.new-*")) == []
    monkeypatch.setattr(file_ops, "delete_tree", lambda path: (_ for _ in ()).throw(PermissionError("held")))
    fd = acquire_lock(out)
    try:
        assert _run(tmp_path, input_dir, output=out) == "exit 1"
    finally:
        release_lock(out, fd)
    said = capsys.readouterr().err
    (kept,) = tmp_path.glob("out.new-*")
    assert str(kept) in said and "was deleted" not in said
