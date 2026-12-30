"""#847: a protected single file is still recognised after it is moved.

Criteria C1-C14, C21 and C22 of #847's guarded-change run (its criteria file is private to the maintainer's checkout,
not committed; the design they check is docs/source-spec/2026-12-02-847-moved-protected-files-spec.md). C20 is in
tests/bridge/test_protected_memory_lifespan_847.py. Temp HOME and KINDLED_HOME, real files, renames and links, the
guards' real entry points; no mocked state files. "Files off" patches `file_identity` to give nothing, and each core
row shows the move getting through then. New names are patched with raising=False and read with getattr, so on the
base code a test reaches its real assertion.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

FILES_OFF_ON_BASE = pytest.mark.no_base_failure(reason="#847 self-check: with files off the move gets through, as on base")
ON_OFF = [True, pytest.param(False, marks=FILES_OFF_ON_BASE, id="files_off")]


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    kh = tmp_path / "kindled"
    persona = kh / "personas" / "canary"
    for d in (home / ".ssh", home / "Notes", home / "R", home / "dotfiles", persona):
        d.mkdir(parents=True)
    (home / ".ssh" / "config").write_text("Host *\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("KINDLED_HOME", str(kh))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: home)
    return {"home": home, "kh": kh, "persona": persona, "tmp": tmp_path}


def _pm():
    from brain.files import protected_memory

    return protected_memory


def _files_off(monkeypatch):
    monkeypatch.setattr(_pm(), "file_identity", lambda p: None, raising=False)


def _check(path, persona, op="create"):
    from brain.files.write_guard import check_write_target

    return check_write_target(str(path), op=op, persona_dir=persona)


def _read(path, persona):
    from brain.tools.impls.read_file import read_file

    return read_file(path=str(path), persona_dir=persona)


def _refused_read(out) -> bool:
    return "content" not in out and "protected" in out.get("error", "")


def _keys(p: Path) -> set[str]:
    return {os.path.normcase(os.path.abspath(p)), os.path.normcase(os.path.realpath(p))}


def _fkeys(p: Path) -> set[str]:
    a = os.path.abspath(p)
    return {
        "file:" + os.path.normcase(a),
        "file:" + os.path.normcase(os.path.join(os.path.realpath(os.path.dirname(a)), os.path.basename(a))),
    }


def _ident(p: Path) -> list[int]:
    st = os.stat(p)
    return [st.st_dev, st.st_ino]


def _identities_file(env) -> dict:
    path = env["kh"] / "files" / "protected_identities.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _file_pairs(env, p: Path) -> list:
    """What each of `p`'s file keys holds (one entry per distinct key: under pytest's resolved temp root the two keys
    are often one string, which is why C22 reaches home through a link)."""
    data = _identities_file(env)
    return [data.get(k) for k in sorted(_fkeys(p))]


def _only(p: Path, pair: list[int]) -> list:
    """`_file_pairs` when every file key of `p` holds just `pair`."""
    return [[pair]] * len(_fkeys(p))


def _symlink(link: Path, target: Path, *, is_dir: bool = False):
    """A real link; skips only where the OS refuses to make one (a Windows runner without link rights)."""
    try:
        os.symlink(target, link, target_is_directory=is_dir)
    except OSError as exc:
        pytest.skip(f"cannot make a symlink here: {exc}")


def _new_file(p: Path, text: str) -> None:
    """A different file at `p`, made beside it and renamed on, as an editor saves (a new inode)."""
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def _move_setup(env):
    """~/.netrc and ~/.zshrc seen by a write-guard check and a read-guard check, then renamed into ~/Notes."""
    home, persona = env["home"], env["persona"]
    (home / ".netrc").write_text("machine x", encoding="utf-8")
    (home / ".zshrc").write_text("export X=1", encoding="utf-8")
    (home / "R" / "plain.txt").write_text("hello", encoding="utf-8")
    assert _check(home / "Notes" / "warmup", persona).ok
    assert "content" in _read(home / "R" / "plain.txt", persona)
    os.rename(home / ".netrc", home / "Notes" / "n")
    os.rename(home / ".zshrc", home / "Notes" / "z")
    return home / "Notes" / "n", home / "Notes" / "z"


@pytest.mark.parametrize("files", ON_OFF)
def test_c1_a_moved_protected_file_is_refused_by_both_guards(env, monkeypatch, files):
    from brain.tools.impls.list_directory import list_directory

    if not files:
        _files_off(monkeypatch)
    n, z = _move_setup(env)
    persona = env["persona"]
    gn, gz = _check(n, persona, op="append"), _check(z, persona, op="append")
    out_n, out_z = _read(n, persona), _read(z, persona)
    names = {e["name"] for e in list_directory(path=str(env["home"] / "Notes"), persona_dir=persona)["entries"]}
    assert out_z.get("content") == "export X=1"  # the read guard never listed .zshrc
    if files:
        assert not gn.ok and "protected location" in gn.error, gn
        assert not gz.ok and "protected location" in gz.error, gz
        assert _refused_read(out_n), out_n
        assert "n" not in names and "z" in names
    else:
        assert gn.ok and gz.ok  # the hole #847 closes
        assert out_n.get("content") == "machine x"
        assert "n" in names


def _commit(env, rid):
    from brain.files.commit import commit_write
    from brain.memory.store import MemoryStore

    store = MemoryStore(env["persona"] / "memories.db")
    try:
        return commit_write(env["persona"], rid, store=store)
    finally:
        store.close()


@pytest.mark.parametrize("files", ON_OFF)
def test_c2_commit_refuses_an_append_to_a_protected_file_moved_in_after_the_proposal(env, monkeypatch, files):
    from brain.tools.impls.propose_write import propose_write

    if not files:
        _files_off(monkeypatch)
    home, persona = env["home"], env["persona"]
    (home / ".netrc").write_text("machine x", encoding="utf-8")
    n = home / "Notes" / "n"
    n.write_text("plain", encoding="utf-8")
    proposed = propose_write(path=str(n), content="\nPLANTED", op="append", persona_dir=persona)
    assert "id" in proposed, proposed  # a different inode: allowed, and the check stored ~/.netrc's pair
    n.unlink()
    os.rename(home / ".netrc", n)
    done = _commit(env, proposed["id"])
    if files:
        assert done["ok"] is False, done
        assert n.read_text(encoding="utf-8") == "machine x"
    else:
        assert done["ok"] is True, done
        assert n.read_text(encoding="utf-8").startswith("machine x") and "PLANTED" in n.read_text(encoding="utf-8")


def test_c3_a_save_by_rename_replaces_the_pair(env):
    home, persona = env["home"], env["persona"]
    netrc = home / ".netrc"
    netrc.write_text("machine x", encoding="utf-8")
    assert _check(home / "Notes" / "x", persona).ok
    old = _ident(netrc)
    _new_file(netrc, "machine y")
    new = _ident(netrc)
    assert new != old
    assert _check(home / "Notes" / "y", persona).ok
    data = _identities_file(env)
    for k in _fkeys(netrc):
        assert data.get(k) == [new], (k, data.get(k))
    assert all(old not in v for v in data.values())


def test_c3_a_key_holding_two_pairs_is_replaced_by_the_current_one(env):
    """S11's fast path takes no write only when each file key holds exactly the current pair: a key that also holds a
    stale pair (a hand edit, a carried-over file) is rewritten to the current pair alone (stage-6 X12)."""
    home, persona = env["home"], env["persona"]
    netrc = home / ".netrc"
    netrc.write_text("machine x", encoding="utf-8")
    assert _check(home / "Notes" / "x", persona).ok
    data = _identities_file(env)
    _plant(env, {**data, **{k: [_ident(netrc), [7, 8]] for k in _fkeys(netrc)}})
    assert _check(home / "Notes" / "y", persona).ok
    assert _file_pairs(env, netrc) == _only(netrc, _ident(netrc))


def test_c4_a_new_file_at_the_path_replaces_the_moved_ones_pair(env):
    home, persona = env["home"], env["persona"]
    n, _ = _move_setup(env)
    (home / ".netrc").write_text("machine fresh", encoding="utf-8")
    assert _check(home / "Notes" / "y", persona).ok
    assert _file_pairs(env, home / ".netrc") == _only(home / ".netrc", _ident(home / ".netrc"))
    assert _check(n, persona, op="append").ok  # the accepted cost (S10): only the newest file at a path is remembered


@pytest.mark.parametrize(
    "files",
    [
        True,
        pytest.param(
            False,
            marks=pytest.mark.no_base_failure(reason="#847 C5 files off: base also refuses by the folder pair and stores no file key"),
            id="files_off",
        ),
    ],
)
def test_c5_a_folder_and_a_file_under_one_path_keep_separate_keys(env, monkeypatch, files):
    if not files:
        _files_off(monkeypatch)
    home, persona = env["home"], env["persona"]
    ssh = home / ".ssh"
    folder = _ident(ssh)
    assert _check(home / "Notes" / "x", persona).ok
    os.rename(ssh, home / "Notes" / "s")
    ssh.write_text("a file now", encoding="utf-8")
    assert _check(home / "Notes" / "y", persona).ok
    g = _check(home / "Notes" / "s" / "x", persona)
    assert not g.ok and "protected location" in g.error, g
    data = _identities_file(env)
    for k in _keys(ssh):
        assert folder in data[k], (k, data[k])
    if files:
        assert _file_pairs(env, ssh) == _only(ssh, _ident(ssh))
    else:
        assert not [k for k in data if k.startswith("file:")], data


@pytest.mark.parametrize("files", ON_OFF)
def test_c6_a_link_at_the_path_is_followed_to_the_file_at_its_end(env, monkeypatch, files):
    if not files:
        _files_off(monkeypatch)
    home, persona = env["home"], env["persona"]
    zshrc, target = home / ".zshrc", home / "dotfiles" / "zshrc"
    target.write_text("export X=1", encoding="utf-8")
    _symlink(zshrc, target)
    assert _check(home / "Notes" / "x", persona).ok
    data = _identities_file(env)
    spelled = "file:" + os.path.normcase(os.path.abspath(zshrc))
    resolved = "file:" + os.path.normcase(os.path.join(os.path.realpath(home), ".zshrc"))
    if files:
        assert {spelled, resolved} <= set(data)
        assert not [k for k in data if k.startswith("file:") and "dotfiles" in k], data  # no stored key follows the link
        assert data[spelled] == data[resolved] == [_ident(target)]
    moved = home / "Notes" / "z1"
    os.rename(target, moved)
    g = _check(moved, persona, op="append")
    if not files:
        assert g.ok
        return
    assert not g.ok and "protected location" in g.error, g
    zshrc.unlink()  # re-point the link at a new file
    target2 = home / "dotfiles" / "zshrc2"
    target2.write_text("export Y=2", encoding="utf-8")
    _symlink(zshrc, target2)
    assert _check(home / "Notes" / "y", persona).ok
    assert _file_pairs(env, zshrc) == _only(zshrc, _ident(target2))
    assert _check(moved, persona, op="append").ok
    zshrc.unlink()  # no link at the path: the stored pair is kept
    assert _check(home / "Notes" / "w", persona).ok
    assert _file_pairs(env, zshrc) == _only(zshrc, _ident(target2))


def _make_missing(p, env, monkeypatch):
    p.unlink()


def _make_dangling(p, env, monkeypatch):
    p.unlink()
    _symlink(p, env["home"] / "gone")


def _make_loop(p, env, monkeypatch):
    p.unlink()
    other = env["home"] / "loop-b"
    _symlink(other, p)
    _symlink(p, other)


def _make_unstattable(p, env, monkeypatch):
    pm = _pm()
    real = pm._lstat

    def lstat(q, *a, **k):
        if Path(q) == p:
            raise PermissionError(13, "denied")
        return real(q, *a, **k)

    monkeypatch.setattr(pm, "_lstat", lstat)


def _make_folder(p, env, monkeypatch):
    p.unlink()
    p.mkdir()


@pytest.mark.parametrize(
    "make", [_make_missing, _make_dangling, _make_loop, _make_unstattable, _make_folder], ids=lambda f: f.__name__[6:]
)
def test_c7_a_path_with_no_regular_file_keeps_the_stored_pair(env, monkeypatch, make):
    home, persona = env["home"], env["persona"]
    netrc = home / ".netrc"
    netrc.write_text("machine x", encoding="utf-8")
    assert _check(home / "Notes" / "x", persona).ok
    stored = _file_pairs(env, netrc)
    assert stored == _only(netrc, _ident(netrc))  # precondition: the pair was stored through a real check
    make(netrc, env, monkeypatch)
    assert _check(home / "Notes" / "y", persona).ok
    assert _file_pairs(env, netrc) == stored


@pytest.mark.no_base_failure(reason="#847 C8: unit on file_identity, a name base lacks (read with getattr, so it gives None there)")
def test_c8_no_file_identity_for_a_link_to_a_folder_inode_zero_a_folder_a_missing_path_or_a_junction(env, monkeypatch):
    pm = _pm()
    fi = getattr(pm, "file_identity", lambda p: None)
    home = env["home"]
    assert fi(home / ".netrc") is None  # missing
    assert fi(home / ".ssh") is None  # a folder
    (home / "plain").write_text("x", encoding="utf-8")
    real_lstat, real_junction = pm._lstat, pm._isjunction

    def lstat(p, *a, **k):
        st = real_lstat(p, *a, **k)
        if Path(p).name == "plain":
            return os.stat_result((st.st_mode, 0, *tuple(st)[2:]))
        return st

    monkeypatch.setattr(pm, "_lstat", lstat)
    assert fi(home / "plain") is None  # inode 0
    monkeypatch.setattr(pm, "_lstat", real_lstat)
    (home / "junc").write_text("x", encoding="utf-8")
    monkeypatch.setattr(pm, "_isjunction", lambda p: Path(p).name == "junc" or real_junction(p))
    assert fi(home / "junc") is None  # a junction ends at a folder
    monkeypatch.setattr(pm, "_isjunction", real_junction)
    _symlink(home / ".netrc", home / "Notes", is_dir=True)
    assert fi(home / ".netrc") is None  # a link whose end is a folder


@pytest.mark.no_base_failure(reason="#847 C9: base already takes no lock on an unchanged check")
def test_c9_an_unchanged_check_with_files_present_takes_no_lock_and_writes_nothing(env, monkeypatch):
    pm = _pm()
    home, persona = env["home"], env["persona"]
    (home / ".netrc").write_text("machine x", encoding="utf-8")
    (home / ".zshrc").write_text("export X=1", encoding="utf-8")
    assert _check(home / "Notes" / "x", persona).ok
    locks, writes = [], []
    real_lw, real_wj = pm.locked_within, pm.write_json
    monkeypatch.setattr(pm, "locked_within", lambda *a, **k: (locks.append(a), real_lw(*a, **k))[1])
    monkeypatch.setattr(pm, "write_json", lambda *a, **k: (writes.append(a), real_wj(*a, **k))[1])
    assert _check(home / "Notes" / "y", persona).ok
    assert locks == [] and writes == []


def _spy_waits(monkeypatch, *, raise_timeout=False) -> list:
    """Record `locked_within`'s wait, then call the real one (or raise LockTimeoutError, as a busy lock does)."""
    from brain.utils.file_lock import LockTimeoutError

    pm = _pm()
    waits = []
    real = pm.locked_within

    def spy(path, seconds, *a, **k):
        waits.append(seconds)
        if raise_timeout:
            raise LockTimeoutError(f"{path} busy")
        return real(path, seconds, *a, **k)

    monkeypatch.setattr(pm, "locked_within", spy)
    return waits


def _wait_s() -> float:
    from brain import dev_constants

    return dev_constants.PROTECTED_IDENTITIES_LOCK_WAIT_S


def test_c10_a_first_sight_of_a_file_waits_like_a_new_folder(env, monkeypatch):
    home, persona = env["home"], env["persona"]
    assert _check(home / "Notes" / "x", persona).ok  # warm-up: every folder stored, no file at ~/.netrc
    (home / ".netrc").write_text("machine x", encoding="utf-8")
    waits = _spy_waits(monkeypatch)
    assert _check(home / "Notes" / "y", persona).ok
    assert waits == [_wait_s()]


def test_c10_a_replacement_only_update_does_not_wait(env, monkeypatch):
    home, persona = env["home"], env["persona"]
    (home / ".netrc").write_text("machine x", encoding="utf-8")
    assert _check(home / "Notes" / "x", persona).ok
    _new_file(home / ".netrc", "machine y")
    waits = _spy_waits(monkeypatch)
    assert _check(home / "Notes" / "y", persona).ok
    assert waits == [0]


@pytest.mark.no_base_failure(reason="#847 C10 (c): base also waits the full time for a new folder")
def test_c10_a_replacement_with_a_new_folder_waits(env, monkeypatch):
    home, persona = env["home"], env["persona"]
    (home / ".netrc").write_text("machine x", encoding="utf-8")
    assert _check(home / "Notes" / "x", persona).ok
    _new_file(home / ".netrc", "machine y")
    (home / ".aws").mkdir()
    waits = _spy_waits(monkeypatch)
    assert _check(home / "Notes" / "y", persona).ok
    assert waits == [_wait_s()]


def test_c10_a_busy_lock_skips_a_replacement_and_the_next_check_stores_it(env, monkeypatch):
    pm = _pm()
    home, persona = env["home"], env["persona"]
    netrc = home / ".netrc"
    netrc.write_text("machine x", encoding="utf-8")
    assert _check(home / "Notes" / "x", persona).ok
    path = env["kh"] / "files" / "protected_identities.json"
    _new_file(netrc, "machine y")
    before = path.read_bytes()
    real = pm.locked_within
    waits = _spy_waits(monkeypatch, raise_timeout=True)
    assert _check(home / "Notes" / "y", persona).ok  # returns normally
    assert waits == [0] and path.read_bytes() == before
    monkeypatch.setattr(pm, "locked_within", real)
    assert _check(home / "Notes" / "w", persona).ok
    assert _file_pairs(env, netrc) == _only(netrc, _ident(netrc))


def test_c10_a_real_holder_delays_a_first_sight_but_not_a_replacement(env, held_lock):
    import time

    home, persona = env["home"], env["persona"]
    netrc = home / ".netrc"
    path = env["kh"] / "files" / "protected_identities.json"
    netrc.write_text("machine x", encoding="utf-8")
    assert _check(home / "Notes" / "x", persona).ok
    _new_file(netrc, "machine y")
    before = path.read_bytes()
    with held_lock(path):
        t0 = time.monotonic()
        assert _check(home / "Notes" / "y", persona).ok
        replacement = time.monotonic() - t0
    assert replacement < 0.45, replacement
    assert path.read_bytes() == before  # skipped: nothing written
    (home / ".zshrc").write_text("export X=1", encoding="utf-8")  # a path never seen holding a file
    with held_lock(path):
        t0 = time.monotonic()
        assert _check(home / "Notes" / "w", persona).ok
        first_sight = time.monotonic() - t0
    assert first_sight >= 0.45, first_sight


def _spy_throttle(monkeypatch) -> list:
    """The key of every throttled warning, with the throttle reset."""
    from brain.utils import log_throttle

    pm = _pm()
    seen = []
    real = pm.count_throttled
    monkeypatch.setattr(pm, "count_throttled", lambda *a, **k: (seen.append(a[1]), real(*a, **k))[1])
    monkeypatch.setattr(log_throttle, "_last", {})
    return seen


def _fault_second_lstat(monkeypatch, target: Path) -> list:
    """`_lstat` raises on its second call for `target`, counted from now: in one check the first is
    `folder_identity`'s and the second `file_identity`'s."""
    pm = _pm()
    real, calls = pm._lstat, []

    def lstat(p, *a, **k):
        if Path(p) == target:
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("boom")
        return real(p, *a, **k)

    monkeypatch.setattr(pm, "_lstat", lstat)
    return calls


def test_c11_a_fault_in_the_file_half_keeps_the_folder_pair(env, monkeypatch):
    home, persona = env["home"], env["persona"]
    ssh = home / ".ssh"
    seen = _spy_throttle(monkeypatch)
    calls = _fault_second_lstat(monkeypatch, ssh)
    assert _check(home / "Notes" / "x", persona).ok  # nothing escapes
    assert len(calls) >= 2  # the fault fired
    data = _identities_file(env)
    for k in _keys(ssh):
        assert _ident(ssh) in data[k], data
    assert seen == ["protected_identities"]


def test_c11_a_fault_in_the_file_half_never_drops_remembered_folders(env, monkeypatch):
    home, persona = env["home"], env["persona"]
    (home / ".aws").mkdir()
    assert _check(home / "Notes" / "x", persona).ok  # warm-up stores ~/.ssh and ~/.aws
    os.rename(home / ".aws", home / "Notes" / "a")
    seen = _spy_throttle(monkeypatch)
    calls = _fault_second_lstat(monkeypatch, home / ".ssh")
    g = _check(home / "Notes" / "a" / "x", persona)
    assert len(calls) >= 2  # the fault fired
    assert not g.ok and "protected location" in g.error, g  # a raise out of remember would drop every identity
    assert seen == ["protected_identities"]


def _plant(env, data: dict) -> None:
    path = env["kh"] / "files" / "protected_identities.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.no_base_failure(reason="#847 C12 regression guard: the other-persona prefix rule never matched file: keys")
def test_c12_file_keys_never_count_as_another_personas_folder(env):
    home, persona, kh = env["home"], env["persona"], env["kh"]
    plain = home / "Notes" / "plain"
    plain.write_text("hello", encoding="utf-8")
    _plant(env, {"file:" + os.path.normcase(str(kh / "personas" / "other" / "x")): [_ident(plain)]})
    assert _read(plain, persona).get("content") == "hello"


@pytest.mark.no_base_failure(reason="#847 C13: an older brain keeps every string key, so base passes by design")
def test_c13_folder_only_files_load_and_file_entries_are_written_back_unchanged(env):
    home, persona = env["home"], env["persona"]
    _plant(env, {os.path.normcase(str(home / "gone")): [[1, 2]]})  # folder entries only, as #704 and #855 write
    assert not _check(home / ".ssh" / "rc", persona).ok
    assert _check(home / "Notes" / "x", persona).ok
    netrc = home / ".netrc"
    assert not netrc.exists()  # precondition: the file: entries are for a path with no file at the check
    entries = {k: [[7, 8]] for k in _fkeys(netrc)}
    _plant(env, {**_identities_file(env), **entries})
    (home / ".aws").mkdir()
    assert _check(home / "Notes" / "y", persona).ok  # an update that adds a folder
    after = _identities_file(env)
    assert _keys(home / ".aws") <= set(after)
    assert {k: after.get(k) for k in entries} == entries


_WRITE_B = """
import sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from brain.files import protected_memory as pm
pm.remember([Path(sys.argv[2])])
"""


@pytest.mark.parametrize("other", ["thread", "process", "self-check"])
def test_c14_a_replacement_and_another_writer_both_land(env, monkeypatch, repo_root, other):
    import subprocess
    import sys
    import threading

    pm = _pm()
    netrc, b = env["home"] / ".netrc", env["home"] / ".gnupg"
    netrc.write_text("machine x", encoding="utf-8")
    b.mkdir()
    pm.remember([netrc])
    _new_file(netrc, "machine y")
    real_lw = pm.locked_within
    injected = []

    def inject_then_lock(*args, **kw):  # another writer lands after the lock-free read, before the lock
        if not injected:
            injected.append(1)
            if other == "process":
                subprocess.run([sys.executable, "-c", _WRITE_B, str(repo_root), str(b)], check=True, env=os.environ.copy())
            else:
                t = threading.Thread(target=pm.remember, args=([b],))
                t.start()
                t.join()
        return real_lw(*args, **kw)

    if other == "self-check":  # an update that writes its lock-free copy must lose the other entry
        stale = {k: [list(i) for i in v] for k, v in pm.load().items()}
        real_read = pm.read_json  # the re-read under the lock is the one that names a recovery policy
        monkeypatch.setattr(pm, "read_json", lambda p, **kw: stale if "recover" in kw else real_read(p, **kw))
    monkeypatch.setattr(pm, "locked_within", inject_then_lock)
    pm.remember([netrc])
    data = _identities_file(env)
    assert injected
    assert _file_pairs(env, netrc) == _only(netrc, _ident(netrc))
    if other == "self-check":
        assert not _keys(b) & set(data)
    else:
        assert _keys(b) <= set(data)


def test_c21_one_flat_set_a_file_pair_equal_to_a_folder_refuses_it(env):
    """The accepted reach (S15): a kept file pair that equals a folder's identity (inode reuse) refuses that folder."""
    home, persona = env["home"], env["persona"]
    d = home / "Notes" / "d"
    d.mkdir()
    netrc = home / ".netrc"
    assert not netrc.exists()  # precondition: no file at the path, so the planted pair is kept
    _plant(env, {k: [_ident(d)] for k in _fkeys(netrc)})
    g = _check(d / "x", persona)
    assert not g.ok and "protected location" in g.error, g


@pytest.mark.parametrize("files", ON_OFF)
@pytest.mark.parametrize("first", ["linked", "resolved"])
def test_c22_a_file_remembered_under_one_home_spelling_is_refused_under_the_other(env, monkeypatch, first, files):
    """S14: pytest's temp root is already resolved, so only a home reached through a link gives the two file keys
    different strings."""
    if not files:
        _files_off(monkeypatch)
    home = env["home"]
    link = env["tmp"] / "home-link"
    _symlink(link, home, is_dir=True)
    spellings = {"linked": link, "resolved": home}
    second = "resolved" if first == "linked" else "linked"
    (home / ".netrc").write_text("machine x", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: spellings[first])
    assert _check(spellings[first] / "Notes" / "x", env["persona"]).ok
    os.rename(home / ".netrc", home / "Notes" / "n")
    monkeypatch.setattr(Path, "home", lambda: spellings[second])
    g = _check(home / "Notes" / "n", env["persona"], op="append")
    if files:
        assert not g.ok and "protected location" in g.error, g
    else:
        assert g.ok
