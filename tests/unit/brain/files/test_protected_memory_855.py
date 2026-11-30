"""#855: a protected path that is a link (or a Windows junction) has the folder it points to remembered.

Criteria C1-C16 of #855's guarded-change run (its criteria file is private to the maintainer's checkout, not committed;
the design they check is docs/source-spec/2026-11-30-855-symlinked-protected-folders-spec.md). Temp HOME and
KINDLED_HOME, real links and renames, the guards' real entry points; no mocked state files. "Old identity" puts back
#704's `folder_identity` (a real folder only; a link gives nothing), and each core row shows the move getting through
then. New seams are patched with raising=False, so on the base code a test reaches its real assertion.
"""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

POSIX = pytest.mark.skipif(sys.platform == "win32", reason="real symlinks need a privilege on Windows")
OLD_ON_BASE = pytest.mark.no_base_failure(reason="#855 self-check: with #704's folder_identity the move gets through, as on base")


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    kh = tmp_path / "kindled"
    persona = kh / "personas" / "canary"
    for d in (home / "dotfiles" / "ssh", home / "Notes", home / "R", persona):
        d.mkdir(parents=True)
    (home / "dotfiles" / "ssh" / "config").write_text("Host *\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("KINDLED_HOME", str(kh))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: home)
    return {"home": home, "kh": kh, "persona": persona, "tmp": tmp_path}


def _pm():
    from brain.files import protected_memory

    return protected_memory


def _old_identity(monkeypatch):
    """Put back #704's folder_identity: an lstat real folder only, so a link at the protected path gives nothing."""
    pm = _pm()

    def folder_identity(p):
        try:
            st = pm._lstat(p)
        except (OSError, ValueError):
            return None
        if not stat.S_ISDIR(st.st_mode) or pm._isjunction(p) or st.st_ino == 0:
            return None
        return st.st_dev, st.st_ino

    monkeypatch.setattr(pm, "folder_identity", folder_identity)


def _check(path, persona, op="create"):
    from brain.files.write_guard import check_write_target

    return check_write_target(str(path), op=op, persona_dir=persona)


def _link_ssh_see_and_move(env, dest):
    """~/.ssh is a link to ~/dotfiles/ssh; a guard check sees it; then the real folder is renamed to `dest`."""
    (env["home"] / ".ssh").symlink_to(env["home"] / "dotfiles" / "ssh", target_is_directory=True)
    assert _check(env["home"] / "Notes" / "warmup", env["persona"]).ok
    os.rename(env["home"] / "dotfiles" / "ssh", dest)
    return dest


@POSIX
@pytest.mark.parametrize("new", [True, pytest.param(False, marks=OLD_ON_BASE)])
def test_c1_a_moved_link_target_is_refused_at_propose(env, monkeypatch, new):
    if not new:
        _old_identity(monkeypatch)
    moved = _link_ssh_see_and_move(env, env["home"] / "Notes" / "old")
    g = _check(moved / "rc", env["persona"])
    if new:
        assert not g.ok and "protected location" in g.error, g
    else:
        assert g.ok  # the hole #855 closes


def _commit(env, rid):
    from brain.files.commit import commit_write
    from brain.memory.store import MemoryStore

    store = MemoryStore(env["persona"] / "memories.db")
    try:
        return commit_write(env["persona"], rid, store=store)
    finally:
        store.close()


def _allow_commit_check(monkeypatch):
    """Commit re-runs check_write_target by name at its start; let it pass, so a later check must refuse (#704)."""
    from brain.files import commit as commit_mod
    from brain.files.write_guard import GuardResult

    monkeypatch.setattr(commit_mod, "check_write_target", lambda raw, *, op, persona_dir: GuardResult(ok=True, resolved=Path(raw)))


@POSIX
@pytest.mark.parametrize("new", [True, pytest.param(False, marks=OLD_ON_BASE)])
def test_c2_posix_commit_refuses_a_moved_link_target_through_dir_fd_denied(env, monkeypatch, new):
    from brain.tools.impls.propose_write import propose_write

    if not new:
        _old_identity(monkeypatch)
    target = env["home"] / "Notes" / "old" / "rc"
    rid = propose_write(path=str(target), content="PLANTED", op="create", persona_dir=env["persona"])["id"]
    _link_ssh_see_and_move(env, env["home"] / "Notes" / "old")
    _allow_commit_check(monkeypatch)
    done = _commit(env, rid)
    if new:
        assert done["ok"] is False and "moved into a protected location" in done["error"], done
        assert not target.exists()
    else:
        assert done["ok"] is True, done
        assert target.read_text(encoding="utf-8") == "PLANTED"


@POSIX
@pytest.mark.parametrize("new", [True, pytest.param(False, marks=OLD_ON_BASE)])
def test_c3_windows_commit_path_refuses_a_moved_link_target_through_denied(env, monkeypatch, new):
    from brain.files import commit as commit_mod
    from brain.tools.impls.propose_write import propose_write

    if not new:
        _old_identity(monkeypatch)
    target = env["home"] / "Notes" / "old" / "rc"
    rid = propose_write(path=str(target), content="PLANTED", op="create", persona_dir=env["persona"])["id"]
    _link_ssh_see_and_move(env, env["home"] / "Notes" / "old")
    _allow_commit_check(monkeypatch)
    monkeypatch.setattr("brain.files.write_guard._is_windows", lambda: True)  # #704 test_c4's seams
    monkeypatch.setattr(commit_mod, "_handle_path", lambda fd: str(target))
    done = _commit(env, rid)
    if new:
        assert done["ok"] is False and "leads to" in done["error"], done
        assert not target.exists()
    else:
        assert done["ok"] is True, done


@POSIX
@pytest.mark.parametrize("new", [True, pytest.param(False, marks=OLD_ON_BASE)])
def test_c4_a_moved_link_target_is_refused_by_read_file_and_hidden_by_list_directory(env, monkeypatch, new):
    from brain.tools.impls.list_directory import list_directory
    from brain.tools.impls.read_file import read_file

    if not new:
        _old_identity(monkeypatch)
    (env["home"] / ".ssh").symlink_to(env["home"] / "dotfiles" / "ssh", target_is_directory=True)
    (env["home"] / "R" / "plain.txt").write_text("hello", encoding="utf-8")
    assert "content" in read_file(path=str(env["home"] / "R" / "plain.txt"), persona_dir=env["persona"])  # the read guard sees the link
    os.rename(env["home"] / "dotfiles" / "ssh", env["home"] / "R" / "old")
    out = read_file(path=str(env["home"] / "R" / "old" / "config"), persona_dir=env["persona"])
    names = {e["name"] for e in list_directory(path=str(env["home"] / "R"), persona_dir=env["persona"])["entries"]}
    if new:
        assert "content" not in out and "protected" in out.get("error", ""), out
        assert names == {"plain.txt"}
    else:
        assert out.get("content", "").startswith("Host")
        assert names == {"plain.txt", "old"}


def _identities_file(env) -> dict:
    """The live identities file (a test may point KINDLED_HOME elsewhere), parsed; {} if not written yet."""
    import json

    path = _pm().identities_path()
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _ident(p) -> list[int]:
    st = os.stat(p)
    return [st.st_dev, st.st_ino]


@POSIX
def test_c5_a_repointed_link_keeps_both_targets(env):
    home, ssh = env["home"], env["home"] / ".ssh"
    a, b = home / "dotfiles" / "a", home / "dotfiles" / "b"
    a.mkdir()
    b.mkdir()
    ssh.symlink_to(a, target_is_directory=True)
    assert _check(home / "Notes" / "w1", env["persona"]).ok
    ssh.unlink()
    ssh.symlink_to(b, target_is_directory=True)
    assert _check(home / "Notes" / "w2", env["persona"]).ok
    unresolved = os.path.normcase(os.path.abspath(ssh))
    assert {tuple(x) for x in _identities_file(env)[unresolved]} >= {tuple(_ident(a)), tuple(_ident(b))}
    os.rename(a, home / "Notes" / "a")
    os.rename(b, home / "Notes" / "b")
    assert not _check(home / "Notes" / "a" / "rc", env["persona"]).ok
    assert not _check(home / "Notes" / "b" / "rc", env["persona"]).ok


BROAD_KEY = "protected_identities_broad_link"


def _spy_throttle(monkeypatch) -> list[str]:
    """The throttle keys `protected_memory` logs under (a log record carries no key), with the throttle state fresh."""
    from brain.utils import log_throttle

    pm = _pm()
    keys: list[str] = []
    real = pm.count_throttled
    monkeypatch.setattr(pm, "count_throttled", lambda *a, **k: (keys.append(a[1]), real(*a, **k))[1])
    monkeypatch.setattr(log_throttle, "_last", {})
    monkeypatch.setattr(log_throttle, "_counts", {})
    return keys


def _broad_link(env, monkeypatch, case) -> Path:
    """Make ~/.ssh a link to a broad target for `case`; returns the home as the guards spell it."""
    pm, home, tmp = _pm(), env["home"], env["tmp"]
    ssh = home / ".ssh"
    if case == "home":
        ssh.symlink_to(home, target_is_directory=True)
    elif case == "above_home":
        ssh.symlink_to(tmp, target_is_directory=True)
    elif case == "above_linked_home":  # S14: the home is reached through a link; its real parent is broad
        data = tmp / "data"
        (data / "realhome").mkdir(parents=True)
        spelled = tmp / "homelink"
        spelled.symlink_to(data / "realhome", target_is_directory=True)
        monkeypatch.setattr(Path, "home", lambda: spelled)
        (spelled / ".ssh").symlink_to(data, target_is_directory=True)
        return spelled
    elif case == "root":  # the link's end is an ordinary folder that resolves to its own anchor through the seam
        (home / "dotfiles" / "x").mkdir()
        ssh.symlink_to(home / "dotfiles" / "x", target_is_directory=True)
        real = pm._realpath
        monkeypatch.setattr(pm, "_realpath", lambda q: Path(q).anchor if Path(q) == ssh else real(q))
        # "/" is also a mount point; turn that test off here, so this case checks the anchor rule on its own
        monkeypatch.setattr(pm, "_ismount", lambda q: False, raising=False)
    elif case == "above_spelled_home":  # S8: the spelled walk on its own; the folder is above the home only as spelled
        (tmp / "hl").mkdir()
        (tmp / "data" / "you").mkdir(parents=True)
        spelled = tmp / "hl" / "you"
        spelled.symlink_to(tmp / "data" / "you", target_is_directory=True)
        monkeypatch.setattr(Path, "home", lambda: spelled)
        (spelled / ".ssh").symlink_to(tmp / "hl", target_is_directory=True)
        return spelled
    elif case == "above_kindled_home":  # S16: a folder holding the brain's data folder
        support = home / "Library" / "Support"
        (support / "kindled").mkdir(parents=True)
        monkeypatch.setenv("KINDLED_HOME", str(support / "kindled"))
        ssh.symlink_to(support, target_is_directory=True)
    elif case == "above_spelled_kindled_home":  # S16 "as spelled": KINDLED_HOME is given through a link
        (tmp / "a" / "b").mkdir(parents=True)
        (tmp / "x" / "kindled").mkdir(parents=True)
        (tmp / "a" / "b" / "kindled").symlink_to(tmp / "x" / "kindled", target_is_directory=True)
        monkeypatch.setenv("KINDLED_HOME", str(tmp / "a" / "b" / "kindled"))
        ssh.symlink_to(tmp / "a" / "b", target_is_directory=True)
    elif case == "kindled_home":  # S16: the data folder itself
        ssh.symlink_to(env["kh"], target_is_directory=True)
    elif case == "mount_point":  # S15
        (home / "dotfiles" / "y").mkdir()
        ssh.symlink_to(home / "dotfiles" / "y", target_is_directory=True)
        end = os.path.realpath(home / "dotfiles" / "y")
        real_ismount = os.path.ismount
        monkeypatch.setattr(pm, "_ismount", lambda q: str(q) == end or real_ismount(q), raising=False)
    return home


@POSIX
@pytest.mark.parametrize(
    "case",
    [
        "home", "above_home", "above_linked_home", "above_spelled_home", "root", "mount_point", "above_kindled_home",
        "above_spelled_kindled_home", "kindled_home",
    ],
)
def test_c6_a_broad_link_target_is_not_remembered(env, monkeypatch, case):
    keys = _spy_throttle(monkeypatch)
    home = _broad_link(env, monkeypatch, case)
    ssh = home / ".ssh"
    assert _pm().folder_identity(ssh) is None
    g = _check(home / "Notes" / "x", env["persona"])
    assert os.path.normcase(os.path.abspath(ssh)) not in _identities_file(env)
    assert BROAD_KEY in keys, keys
    if case in ("home", "above_home"):
        assert not g.ok  # still refused while the link is in place, as today


@POSIX
def test_c6_broad_skips_log_once_an_hour_on_their_own_key(env, monkeypatch, caplog):
    import logging

    pm = _pm()
    _spy_throttle(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="brain.files.protected_memory"):
        for case in ("home", "above_home"):
            (env["home"] / ".ssh").unlink(missing_ok=True)
            _broad_link(env, monkeypatch, case)
            _check(env["home"] / "Notes" / "x", env["persona"])
        spelled = _broad_link(env, monkeypatch, "above_linked_home")
        _check(spelled / "Notes" / "x", env["persona"])
        broad = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(broad) == 1, [r.getMessage() for r in broad]

        def boom(*a, **k):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(pm, "write_json", boom)
        (spelled / ".aws").mkdir()  # something new to remember, so the remember step writes and fails
        _check(spelled / "Notes" / "y", env["persona"])
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2, [r.getMessage() for r in warnings]  # the file failure is not held by the broad skips


@POSIX
@pytest.mark.no_base_failure(reason="#855 regression guard: today a link never gives an identity, and these must not either")
@pytest.mark.parametrize("end", ["dangling", "loop", "file"])
def test_c7_a_link_that_ends_at_no_folder_gives_nothing(env, end):
    home, ssh = env["home"], env["home"] / ".ssh"
    if end == "dangling":
        ssh.symlink_to(home / "gone", target_is_directory=True)
    elif end == "loop":
        ssh.symlink_to(home / "l2")
        (home / "l2").symlink_to(ssh)
    else:
        (home / "dotfiles" / "f").write_text("x", encoding="utf-8")
        ssh.symlink_to(home / "dotfiles" / "f")
    assert _pm().folder_identity(ssh) is None
    _check(home / "Notes" / "x", env["persona"])
    assert os.path.normcase(os.path.abspath(ssh)) not in _identities_file(env)


@POSIX
@pytest.mark.no_base_failure(reason="#855 regression guard: today a link never gives an identity; an inode-0 end must not either")
def test_c7_a_link_ending_at_inode_zero_gives_nothing(env, monkeypatch):
    pm, ssh = _pm(), env["home"] / ".ssh"
    ssh.symlink_to(env["home"] / "dotfiles" / "ssh", target_is_directory=True)
    real = getattr(pm, "_stat", os.stat)

    def stat(p, *a, **k):
        st = real(p, *a, **k)
        return os.stat_result((st.st_mode, 0, *tuple(st)[2:])) if Path(p) == ssh else st

    monkeypatch.setattr(pm, "_stat", stat, raising=False)
    assert pm.folder_identity(ssh) is None


@POSIX
def test_c7_a_chain_of_links_is_followed_to_the_real_folder(env):
    home, ssh = env["home"], env["home"] / ".ssh"
    (home / "l1").symlink_to(home / "dotfiles" / "ssh", target_is_directory=True)
    ssh.symlink_to(home / "l1", target_is_directory=True)
    st = os.stat(home / "dotfiles" / "ssh")
    assert _pm().folder_identity(ssh) == (st.st_dev, st.st_ino)


@pytest.mark.parametrize("new", [True, pytest.param(False, marks=OLD_ON_BASE)])
def test_c8_a_junction_at_a_protected_path_is_followed(env, monkeypatch, new):
    """Through the junction seam, on every OS. A real folder faked as a junction can't tell stat from lstat; the real
    junction is #704's test_c23, on the Windows CI leg."""
    pm = _pm()
    gnupg = env["home"] / ".gnupg"
    gnupg.mkdir()
    real = pm._isjunction
    monkeypatch.setattr(pm, "_isjunction", lambda p: Path(p).name == ".gnupg" or real(p))
    if not new:
        _old_identity(monkeypatch)
    _check(env["home"] / "Notes" / "x", env["persona"])
    data = _identities_file(env)
    recorded = all(_ident(gnupg) in data.get(k, []) for k in pm.keys(gnupg))
    assert recorded is new


@POSIX
@pytest.mark.no_base_failure(reason="#855 S3 pin: lstat follows a link in a parent, so this already holds on base")
def test_c9_a_link_in_a_parent_still_records_the_real_folder(env):
    home = env["home"]
    (home / "dotfiles" / "config" / "gh").mkdir(parents=True)
    (home / ".config").symlink_to(home / "dotfiles" / "config", target_is_directory=True)
    _check(home / "Notes" / "x", env["persona"])
    gh = home / ".config" / "gh"
    data = _identities_file(env)
    assert all(_ident(gh) in data.get(k, []) for k in _pm().keys(gh))


@POSIX
def test_c11_a_fault_in_the_link_branch_raises_nothing_and_drops_no_key(env, monkeypatch, caplog):
    import logging

    from brain.tools.impls.read_file import read_file

    pm, home = _pm(), env["home"]
    _spy_throttle(monkeypatch)
    moved = _link_ssh_see_and_move(env, home / "Notes" / "old")
    ssh = home / ".ssh"
    real = getattr(pm, "_stat", os.stat)  # on base code there is no seam: the test still reaches its real assertion

    def stat(p, *a, **k):
        if Path(p) == ssh:
            raise RuntimeError("boom")
        return real(p, *a, **k)

    monkeypatch.setattr(pm, "_stat", stat, raising=False)
    (home / "R" / "plain.txt").write_text("hello", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="brain.files.protected_memory"):
        assert pm.folder_identity(ssh) is None
        assert _check(home / "Notes" / "x", env["persona"]).ok
        assert read_file(path=str(home / "R" / "plain.txt"), persona_dir=env["persona"]).get("content") == "hello"
        g = _check(moved / "rc", env["persona"])
    assert not g.ok and "protected location" in g.error, g  # remembered before the fault, still found under the keys
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


@pytest.mark.no_base_failure(reason="#855 regression guard: _warn with no key keeps #704's key and hourly interval")
def test_c12_warn_without_a_key_keeps_704s_key_and_interval(monkeypatch):
    pm = _pm()
    seen = []
    monkeypatch.setattr(pm, "count_throttled", lambda *a, **k: seen.append((a[1], k.get("interval_s"))))
    pm._warn("x %s", 1)
    assert seen == [("protected_identities", 3600)]


@POSIX
def test_c16_this_personas_own_linked_folder_stays_readable(env):
    from brain.tools.impls.read_file import read_file

    persona, data_dir = env["persona"], env["tmp"] / "canary-data"
    persona.rmdir()
    data_dir.mkdir()
    persona.symlink_to(data_dir, target_is_directory=True)
    (persona / "notes.txt").write_text("mine", encoding="utf-8")
    g = _check(persona / "x", persona)
    assert not g.ok  # the write guard refuses its own persona folder, as today
    data = _identities_file(env)
    assert all(_ident(data_dir) in data.get(k, []) for k in _pm().keys(persona))  # its target is remembered (S4)
    assert read_file(path=str(persona / "notes.txt"), persona_dir=persona).get("content") == "mine"
