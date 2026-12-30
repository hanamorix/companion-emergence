"""#704: the file guards recognise a protected folder after it is moved.

Criteria C1-C24 of #704's guarded-change run (its criteria file is private to the maintainer's checkout, not committed;
the design they check is docs/source-spec/2026-11-28-704-remember-protected-folders-spec.md). C11 is in
tests/bridge/test_protected_memory_lifespan_704.py; C16 is the full gate; C18 is advisory timing. Temp HOME and
KINDLED_HOME, real renames and links, the guards' real entry points; no mocked state files. "Remember disabled" makes
the remember step a no-op with an empty file, and each core row shows the move getting through then.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import pytest

POSIX = pytest.mark.skipif(sys.platform == "win32", reason="POSIX dir_fd / symlink path")


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    kh = tmp_path / "kindled"
    persona = kh / "personas" / "canary"
    for d in (home / ".ssh", home / "Notes", home / "R", persona):
        d.mkdir(parents=True)
    (home / ".ssh" / "config").write_text("Host *\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("KINDLED_HOME", str(kh))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: home)
    return {"home": home, "kh": kh, "persona": persona, "tmp": tmp_path}


def _check(path, persona, op="create"):
    from brain.files.write_guard import check_write_target

    return check_write_target(str(path), op=op, persona_dir=persona)


def _see_and_move_ssh(env, dest):
    """A guard check remembers ~/.ssh at its usual place; then ~/.ssh is renamed to `dest`."""
    assert _check(env["home"] / "Notes" / "warmup", env["persona"]).ok
    os.rename(env["home"] / ".ssh", dest)
    return dest


def _pm():
    from brain.files import protected_memory

    return protected_memory


def _disable_remember(monkeypatch):
    pm = _pm()
    monkeypatch.setattr(pm, "remember", lambda paths: ({}, set()))
    monkeypatch.setattr(pm, "load", lambda: {})


@pytest.mark.parametrize("remember", [True, False])
def test_c1_a_moved_ssh_is_refused_at_propose(env, monkeypatch, remember):
    if not remember:
        _disable_remember(monkeypatch)
    moved = _see_and_move_ssh(env, env["home"] / "Notes" / "m")
    g = _check(moved / "rc", env["persona"])
    if remember:
        assert not g.ok and "protected location" in g.error
    else:
        assert g.ok  # the hole #704 closes


@pytest.mark.parametrize("remember", [True, False])
def test_c2_commit_note_into_a_moved_ssh_is_refused(env, monkeypatch, remember):
    from brain.notes.compose import Note
    from brain.notes.write import commit_note

    if not remember:
        _disable_remember(monkeypatch)
    moved = _see_and_move_ssh(env, env["home"] / "Notes" / "m")
    out = commit_note(env["persona"], moved, Note(subject="rc", body="PLANTED"))
    if remember:
        assert out is None and not list(moved.glob("rc*"))
    else:
        assert out is not None and Path(out).parent == moved.resolve()


def _commit(env, rid):
    from brain.files.commit import commit_write
    from brain.memory.store import MemoryStore

    store = MemoryStore(env["persona"] / "memories.db")
    try:
        return commit_write(env["persona"], rid, store=store)
    finally:
        store.close()


def _allow_commit_check(monkeypatch):
    """Commit re-runs check_write_target by name at its start; let it pass, so a later check must refuse."""
    from brain.files import commit as commit_mod
    from brain.files.write_guard import GuardResult

    monkeypatch.setattr(commit_mod, "check_write_target", lambda raw, *, op, persona_dir: GuardResult(ok=True, resolved=Path(raw)))


@POSIX
@pytest.mark.parametrize("remember", [True, False])
def test_c3_posix_commit_refuses_a_moved_ssh_through_dir_fd_denied(env, monkeypatch, remember):
    from brain.tools.impls.propose_write import propose_write

    if not remember:
        _disable_remember(monkeypatch)
    target = env["home"] / "Notes" / "m" / "rc"
    rid = propose_write(path=str(target), content="PLANTED", op="create", persona_dir=env["persona"])["id"]
    _see_and_move_ssh(env, env["home"] / "Notes" / "m")
    _allow_commit_check(monkeypatch)
    done = _commit(env, rid)
    if remember:
        assert done["ok"] is False and "moved into a protected location" in done["error"], done
        assert not target.exists()
    else:
        assert done["ok"] is True, done
        assert target.read_text(encoding="utf-8") == "PLANTED"


@pytest.mark.parametrize("remember", [True, False])
def test_c4_windows_commit_refuses_a_moved_ssh_through_denied(env, monkeypatch, remember):
    from brain.files import commit as commit_mod
    from brain.tools.impls.propose_write import propose_write

    if not remember:
        _disable_remember(monkeypatch)
    target = env["home"] / "Notes" / "m" / "rc"
    rid = propose_write(path=str(target), content="PLANTED", op="create", persona_dir=env["persona"])["id"]
    _see_and_move_ssh(env, env["home"] / "Notes" / "m")
    _allow_commit_check(monkeypatch)
    monkeypatch.setattr("brain.files.write_guard._is_windows", lambda: True)
    monkeypatch.setattr(commit_mod, "_handle_path", lambda fd: str(target))
    done = _commit(env, rid)
    if remember:
        assert done["ok"] is False and "leads to" in done["error"], done
        assert not target.exists()
    else:
        assert done["ok"] is True, done


@pytest.mark.parametrize("remember", [True, False])
def test_c5_a_moved_ssh_is_refused_by_read_file_and_hidden_by_list_directory(env, monkeypatch, remember):
    from brain.tools.impls.list_directory import list_directory
    from brain.tools.impls.read_file import read_file

    if not remember:
        _disable_remember(monkeypatch)
    (env["home"] / "R" / "plain.txt").write_text("hello", encoding="utf-8")
    assert "content" in read_file(path=str(env["home"] / "R" / "plain.txt"), persona_dir=env["persona"])
    os.rename(env["home"] / ".ssh", env["home"] / "R" / "m")
    out = read_file(path=str(env["home"] / "R" / "m" / "config"), persona_dir=env["persona"])
    names = {e["name"] for e in list_directory(path=str(env["home"] / "R"), persona_dir=env["persona"])["entries"]}
    if remember:
        assert "content" not in out and "protected" in out.get("error", ""), out
        assert names == {"plain.txt"}
    else:
        assert out.get("content", "").startswith("Host")
        assert names == {"plain.txt", "m"}


def test_c6_another_persona_moved_out_of_personas_stays_refused(env):
    from brain.tools.impls.read_file import read_file

    other = env["kh"] / "personas" / "other"
    other.mkdir()
    (other / "diary.txt").write_text("private", encoding="utf-8")
    (env["home"] / "R" / "plain.txt").write_text("hello", encoding="utf-8")
    assert "content" in read_file(path=str(env["home"] / "R" / "plain.txt"), persona_dir=env["persona"])
    os.rename(other, env["home"] / "R" / "o")
    out = read_file(path=str(env["home"] / "R" / "o" / "diary.txt"), persona_dir=env["persona"])
    assert "content" not in out and "protected" in out.get("error", ""), out


@pytest.mark.no_base_failure(reason="#704 regression guard: today's read guard already reads the own persona folder")
@pytest.mark.parametrize("linked_home", [False, True])
def test_c6_this_personas_own_folder_is_never_refused_by_the_read_guard(env, monkeypatch, linked_home):
    from brain.tools.impls.read_file import read_file

    persona = env["persona"]
    if linked_home and sys.platform == "win32":
        pytest.skip("symlinks need a privilege on Windows")
    if linked_home:  # KINDLED_HOME reached through a symlink: the write guard keys the own folder by that spelling
        link = env["tmp"] / "kh-link"
        link.symlink_to(env["kh"], target_is_directory=True)
        monkeypatch.setenv("KINDLED_HOME", str(link))
        persona = link / "personas" / "canary"
    (persona / "notes.txt").write_text("mine", encoding="utf-8")
    assert _check(env["home"] / "Notes" / "x", persona).ok  # the write guard remembers the own folder
    assert read_file(path=str(persona / "notes.txt"), persona_dir=persona).get("content") == "mine"


@pytest.mark.no_base_failure(reason="#704 regression guard: today's read guard already reads with a missing persona folder")
def test_c21_the_read_guard_never_raises_for_a_missing_persona_folder(env):
    from brain.tools.impls.read_file import read_file

    f = env["home"] / "R" / "plain.txt"
    f.write_text("hello", encoding="utf-8")
    assert read_file(path=str(f), persona_dir=env["tmp"] / "no-such-persona").get("content") == "hello"


def _identities_file(env) -> dict:
    import json

    return json.loads((env["kh"] / "files" / "protected_identities.json").read_text(encoding="utf-8"))


def _keys(p: Path) -> set[str]:
    return {os.path.normcase(os.path.abspath(p)), os.path.normcase(os.path.realpath(p))}


def test_c7_a_fresh_ssh_keeps_the_moved_one_protected(env):
    moved = _see_and_move_ssh(env, env["home"] / "Notes" / "m")
    (env["home"] / ".ssh").mkdir()
    assert _check(env["home"] / "Notes" / "y", env["persona"]).ok  # remembers the fresh ~/.ssh too
    data = _identities_file(env)
    for k in _keys(env["home"] / ".ssh"):
        assert len(data[k]) == 2, data
    assert not _check(moved / "rc", env["persona"]).ok


@POSIX
def test_c8_a_symlinked_ssh_target_is_remembered(env):
    """#855 S4 reverses #704's "links are never remembered": the folder the link points to is remembered, and stays
    refused after the link is removed (the accepted cost)."""
    (env["home"] / ".ssh" / "config").unlink()
    (env["home"] / ".ssh").rmdir()
    (env["home"] / ".ssh").symlink_to(env["home"] / "Notes", target_is_directory=True)
    assert not _check(env["home"] / "Notes" / "x", env["persona"]).ok  # refused while the link exists, as before
    data = _identities_file(env)
    notes = os.stat(env["home"] / "Notes")
    assert all([notes.st_dev, notes.st_ino] in data[k] for k in _keys(env["home"] / ".ssh"))
    (env["home"] / ".ssh").unlink()
    assert not _check(env["home"] / "Notes" / "x", env["persona"]).ok  # still refused: the target was remembered


def test_c9_missing_paths_files_and_inode_zero_are_never_recorded_and_junctions_are_followed(env, monkeypatch):
    """#855 S5: a junction at a protected path is now followed, so the real folder `.gnupg` (faked as a junction)
    is recorded; a missing path, a file and inode 0 still record no folder identity (#704 S12, S18). A file's own
    identity is stored only under its separate ``file:`` keys (#847), which this test's folder keys never match."""
    pm = _pm()
    (env["home"] / ".zshrc").write_text("x", encoding="utf-8")
    (env["home"] / ".aws").mkdir()
    (env["home"] / ".gnupg").mkdir()
    real_lstat, real_junction = pm._lstat, pm._isjunction

    def lstat(p):
        st = real_lstat(p)
        if Path(p).name == ".aws":
            return os.stat_result((st.st_mode, 0, *tuple(st)[2:]))
        return st

    monkeypatch.setattr(pm, "_lstat", lstat)
    monkeypatch.setattr(pm, "_isjunction", lambda p: Path(p).name == ".gnupg" or real_junction(p))
    assert _check(env["home"] / "Notes" / "x", env["persona"]).ok
    data = _identities_file(env)
    home_id = [os.stat(env["home"]).st_dev, os.stat(env["home"]).st_ino]
    assert all(home_id not in v for v in data.values())  # a missing path's anchor is never recorded
    for name in (".zshrc", ".aws", ".bashrc", "Library"):
        assert not _keys(env["home"] / name) & set(data), name
    assert _keys(env["home"] / ".ssh") <= set(data)
    gnupg = os.stat(env["home"] / ".gnupg")
    assert all([gnupg.st_dev, gnupg.st_ino] in data[k] for k in _keys(env["home"] / ".gnupg"))


@pytest.mark.parametrize("bad", [b"{not json", b"[1, 2]"])
def test_c12_bad_content_reads_as_empty_and_is_repaired_with_no_copy_kept(env, bad):
    path = env["kh"] / "files" / "protected_identities.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(bad)
    assert not _check(env["home"] / ".ssh" / "rc", env["persona"]).ok  # today's protection, by name
    assert _check(env["home"] / "Notes" / "x", env["persona"]).ok
    assert not list(path.parent.glob("protected_identities.json.corrupt-*"))  # a file of no persona keeps none (#838 S152)
    assert not (env["kh"] / "damaged_files").exists()
    assert _keys(env["home"] / ".ssh") <= set(_identities_file(env))


@pytest.mark.no_base_failure(reason="macOS-only (/etc is a symlink there); the base-code check runs on Linux. It bites on macOS (run against base, recorded in #855's harness), and C8's link test bites everywhere")
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS /etc is a symlink to /private/etc")
def test_c17_macos_etc_is_a_link_and_private_etc_is_a_folder():
    """#855 S4: the link /etc now gives the identity of the folder it points to, /private/etc."""
    pm = _pm()
    priv = os.stat("/private/etc")
    assert pm.folder_identity(Path("/etc")) == (priv.st_dev, priv.st_ino)
    assert pm.folder_identity(Path("/private/etc")) == (priv.st_dev, priv.st_ino)


def test_c12_one_malformed_entry_is_dropped_and_the_rest_kept(env):
    import json

    path = env["kh"] / "files" / "protected_identities.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"/elsewhere/kept": [[1, 2]], "/elsewhere/bad": "string", "/elsewhere/odd": [[1, True]]}), encoding="utf-8")
    assert _check(env["home"] / "Notes" / "x", env["persona"]).ok
    data = _identities_file(env)
    assert data["/elsewhere/kept"] == [[1, 2]] and "/elsewhere/bad" not in data and "/elsewhere/odd" not in data
    assert _keys(env["home"] / ".ssh") <= set(data)


def _pm_warnings(caplog) -> list:
    return [r for r in caplog.records if r.levelno == logging.WARNING and r.name == "brain.files.protected_memory"]


def test_c12_an_io_fault_on_the_reread_leaves_the_file_and_logs(env, monkeypatch, caplog):
    from brain.health.json_io import JsonFileError, Recovery
    from brain.utils import log_throttle

    pm = _pm()
    path = env["kh"] / "files" / "protected_identities.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}", encoding="utf-8")
    real = pm.read_json

    def faulty(p, **kw):
        if kw.get("recover") is Recovery.HEAL:  # the re-read under the lock
            raise JsonFileError(p, "io")
        return real(p, **kw)

    monkeypatch.setattr(pm, "read_json", faulty)
    monkeypatch.setattr(log_throttle, "_last", {})
    with caplog.at_level(logging.WARNING, logger="brain.files.protected_memory"):
        assert _check(env["home"] / "Notes" / "x", env["persona"]).ok
        assert not _check(env["home"] / ".ssh" / "rc", env["persona"]).ok
    assert path.read_text(encoding="utf-8") == "{}"
    assert len(_pm_warnings(caplog)) == 1


def test_c13_a_write_failure_changes_no_answer_and_logs_once_an_hour(env, monkeypatch, caplog):
    from brain.utils import log_throttle

    pm = _pm()

    def boom(*a, **k):
        raise OSError(28, "No space left on device")

    seen = []
    real_ct = pm.count_throttled
    monkeypatch.setattr(pm, "write_json", boom)
    monkeypatch.setattr(pm, "count_throttled", lambda *a, **k: (seen.append(k), real_ct(*a, **k))[1])
    monkeypatch.setattr(log_throttle, "_last", {})
    moved = env["home"] / "R" / "m"
    with caplog.at_level(logging.WARNING, logger="brain.files.protected_memory"):
        for _ in range(2):
            assert not _check(env["home"] / ".ssh" / "rc", env["persona"]).ok
            assert _check(env["home"] / "Notes" / "x", env["persona"]).ok
    os.rename(env["home"] / ".ssh", moved)
    assert _check(moved / "rc", env["persona"]).ok  # nothing was written, so nothing is remembered: today's answer
    assert len(_pm_warnings(caplog)) == 1
    assert seen and all(k.get("interval_s") == 3600 for k in seen)


@pytest.mark.parametrize("holder", ["thread", "process"])
def test_c14_a_held_lock_gives_up_after_the_wait_and_still_refuses(env, request, caplog, monkeypatch, holder):
    import time

    from brain.utils import log_throttle

    moved = _see_and_move_ssh(env, env["home"] / "Notes" / "m")
    (env["home"] / ".aws").mkdir()  # something new to remember
    hold = request.getfixturevalue("held_lock" if holder == "thread" else "wedged_lock")
    monkeypatch.setattr(log_throttle, "_last", {})
    with caplog.at_level(logging.WARNING, logger="brain.files.protected_memory"), hold(
        env["kh"] / "files" / "protected_identities.json"
    ):
        t0 = time.monotonic()
        g = _check(moved / "rc", env["persona"])
        elapsed = time.monotonic() - t0
    assert not g.ok and "protected location" in g.error
    assert 0.45 <= elapsed < 1.5, elapsed  # it waited the 0.5 s, then gave up
    assert not _keys(env["home"] / ".aws") & set(_identities_file(env))  # remembering was skipped
    assert not _pm_warnings(caplog)  # a busy lock is expected contention, not a failure to log


_WRITE_B = """
import sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from brain.files import protected_memory as pm
pm.remember([Path(sys.argv[2])])
"""


@pytest.mark.parametrize("other", ["thread", "process", "self-check"])
def test_c15_a_write_between_the_lock_free_read_and_the_lock_is_not_lost(env, monkeypatch, repo_root, other):
    import subprocess
    import threading

    pm = _pm()
    a, b = env["home"] / ".aws", env["home"] / ".gnupg"
    a.mkdir()
    b.mkdir()
    real_lw = pm.locked_within
    injected = []

    def inject_then_lock(*args, **kw):  # another writer lands after A's lock-free read, before A takes the lock
        if not injected:
            injected.append(1)
            if other == "process":
                subprocess.run([sys.executable, "-c", _WRITE_B, str(repo_root), str(b)], check=True, env=os.environ.copy())
            else:
                t = threading.Thread(target=pm.remember, args=([b],))
                t.start()
                t.join()
        return real_lw(*args, **kw)

    if other == "self-check":  # a remember that writes its lock-free copy must lose B, or this test shows nothing
        stale = {k: [list(i) for i in v] for k, v in pm.load().items()}
        real_read = pm.read_json  # the re-read under the lock is the one that names a recovery policy
        monkeypatch.setattr(pm, "read_json", lambda p, **kw: stale if "recover" in kw else real_read(p, **kw))
    monkeypatch.setattr(pm, "locked_within", inject_then_lock)
    pm.remember([a])
    data = _identities_file(env)
    assert _keys(a) <= set(data)
    if other == "self-check":
        assert not _keys(b) & set(data)
    else:
        assert _keys(b) <= set(data)


def test_c24_one_path_that_raises_does_not_stop_the_others(env, monkeypatch, caplog):
    from brain.utils import log_throttle

    pm = _pm()
    (env["home"] / ".aws").mkdir()
    real = pm._realpath

    def realpath(p):
        if Path(p).name == ".aws":
            raise OSError("cannot resolve")
        return real(p)

    monkeypatch.setattr(pm, "_realpath", realpath)
    monkeypatch.setattr(log_throttle, "_last", {})
    with caplog.at_level(logging.WARNING, logger="brain.files.protected_memory"):
        assert _check(env["home"] / "Notes" / "x", env["persona"]).ok
    assert _keys(env["home"] / ".ssh") <= set(_identities_file(env))
    assert len(_pm_warnings(caplog)) == 1


@POSIX
@pytest.mark.parametrize("swap", ["link_at_old_path", "dangling_link", "link_above", "self-check"])
def test_c19_a_link_put_at_the_old_path_does_not_hide_the_moved_folder(env, monkeypatch, swap):
    from brain.tools.impls.read_file import read_file

    home, persona = env["home"], env["persona"]
    decoy = home / "decoy"
    decoy.mkdir()
    if swap == "link_above":
        gh = home / ".config" / "gh"
        gh.mkdir(parents=True)
        (gh / "hosts.yml").write_text("token", encoding="utf-8")
        assert _check(home / "Notes" / "x", persona).ok  # the write guard's entry serves the read guard too (one file)
        moved = home / "Notes" / "gh"
        os.rename(gh, moved)
        os.rename(home / ".config", home / ".config-old")
        (home / ".config").symlink_to(decoy, target_is_directory=True)
        inner = moved / "hosts.yml"
    else:
        if swap == "self-check":  # with only the resolved key, the link hides the moved folder
            pm = _pm()
            monkeypatch.setattr(pm, "keys", lambda p: (os.path.normcase(os.path.realpath(p)),) * 2)
        (home / "R" / "plain.txt").write_text("hello", encoding="utf-8")
        assert "content" in read_file(path=str(home / "R" / "plain.txt"), persona_dir=persona)  # the read guard looks
        moved = _see_and_move_ssh(env, home / "Notes" / "m")
        (home / ".ssh").symlink_to(home / "gone" if swap == "dangling_link" else decoy, target_is_directory=True)
        inner = moved / "config"
    g = _check(moved / "rc", persona)
    out = read_file(path=str(inner), persona_dir=persona)
    if swap == "self-check":
        assert g.ok and "content" in out
    else:
        assert not g.ok and "protected location" in g.error
        assert "content" not in out, out


@POSIX
@pytest.mark.parametrize("first", ["linked", "resolved"])
def test_c22_a_folder_remembered_under_one_home_spelling_is_refused_under_the_other(env, monkeypatch, first):
    home = env["home"]
    link = env["tmp"] / "home-link"
    link.symlink_to(home, target_is_directory=True)
    spellings = {"linked": link, "resolved": home}
    second = "resolved" if first == "linked" else "linked"
    monkeypatch.setattr(Path, "home", lambda: spellings[first])
    assert _check(spellings[first] / "Notes" / "x", env["persona"]).ok
    os.rename(home / ".ssh", home / "Notes" / "m")
    monkeypatch.setattr(Path, "home", lambda: spellings[second])
    g = _check(home / "Notes" / "m" / "rc", env["persona"])
    assert not g.ok and "protected location" in g.error


@pytest.mark.no_base_failure(reason="Windows-only (real junctions); the base-code check runs on Linux. C9's junction seam test bites there")
@pytest.mark.skipif(sys.platform != "win32", reason="real NTFS junctions")
def test_c23_a_real_junction_at_the_old_path_does_not_hide_the_moved_folder(env):
    import subprocess

    home = env["home"]
    moved = _see_and_move_ssh(env, home / "Notes" / "m")
    decoy = home / "decoy"
    decoy.mkdir()
    subprocess.run(["cmd", "/c", "mklink", "/J", str(home / ".ssh"), str(decoy)], check=True, capture_output=True)
    assert not _check(moved / "rc", env["persona"]).ok
    d = os.stat(decoy)  # #855 S5: a junction at a protected path now gives its target's identity
    assert _pm().folder_identity(home / ".ssh") == (d.st_dev, d.st_ino)


def test_a_data_home_that_cannot_be_resolved_leaves_the_write_guard_as_today(env, monkeypatch, caplog):
    from brain.utils import log_throttle

    pm = _pm()

    def broken():
        raise RuntimeError("symlink loop")

    monkeypatch.setattr(pm, "identities_path", broken)
    monkeypatch.setattr(log_throttle, "_last", {})
    with caplog.at_level(logging.WARNING, logger="brain.files.protected_memory"):
        assert not _check(env["home"] / ".ssh" / "rc", env["persona"]).ok
        assert _check(env["home"] / "Notes" / "x", env["persona"]).ok
    assert len(_pm_warnings(caplog)) == 1  # the swallowed error is logged, at most hourly


def test_a_broken_identities_folder_leaves_both_guards_as_today_and_logs_once(env, monkeypatch, caplog):
    from brain.tools.impls.read_file import read_file
    from brain.utils import log_throttle

    (env["kh"] / "files").write_text("not a folder", encoding="utf-8")  # remembering can't create its folder
    (env["home"] / "R" / "plain.txt").write_text("hello", encoding="utf-8")
    monkeypatch.setattr(log_throttle, "_last", {})
    with caplog.at_level(logging.WARNING, logger="brain.files.protected_memory"):
        assert not _check(env["home"] / ".ssh" / "rc", env["persona"]).ok
        assert _check(env["home"] / "Notes" / "x", env["persona"]).ok
        assert read_file(path=str(env["home"] / "R" / "plain.txt"), persona_dir=env["persona"]).get("content") == "hello"
        assert "content" not in read_file(path=str(env["home"] / ".ssh" / "config"), persona_dir=env["persona"])
    assert len(_pm_warnings(caplog)) == 1  # both guards' wrappers log, and the warning is hourly


def test_c10_nothing_new_takes_no_lock_and_writes_nothing(env, monkeypatch):
    pm = _pm()
    assert _check(env["home"] / "Notes" / "x", env["persona"]).ok  # one warm-up check
    path = env["kh"] / "files" / "protected_identities.json"
    before, mtime = path.read_bytes(), path.stat().st_mtime_ns
    calls = []
    real = pm.locked_within
    monkeypatch.setattr(pm, "locked_within", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    assert _check(env["home"] / "Notes" / "y", env["persona"]).ok
    assert calls == [] and path.read_bytes() == before and path.stat().st_mtime_ns == mtime


def test_c20_the_identities_folder_is_protected(env):
    for name in ("protected_identities.json", "other.txt"):
        g = _check(env["kh"] / "files" / name, env["persona"])
        assert not g.ok and "protected location" in g.error, name
