"""brain.update.install — diff + pip-from-ensurepip + smoke + swap (#286 §3.3).
No network: pip runs with --no-index --find-links <tmp>."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from brain import dev_constants
from brain.update import install, overlay


def _wheel(dirpath: Path, dist: str, version: str, files: dict[str, str]) -> Path:
    """Write a minimal installable wheel; return its path."""
    tag = dist.replace("-", "_")
    whl = dirpath / f"{tag}-{version}-py3-none-any.whl"
    info = f"{tag}-{version}.dist-info"
    meta = {
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    allf = {**files, **meta}
    with zipfile.ZipFile(whl, "w") as z:
        for name, body in allf.items():
            z.writestr(name, body)
        z.writestr(f"{info}/RECORD", "".join(f"{n},,\n" for n in allf) + f"{info}/RECORD,,\n")
    return whl


def _pin(whl: Path, name: str, version: str) -> str:
    sha = hashlib.sha256(whl.read_bytes()).hexdigest()
    return f"{name}=={version} \\\n    --hash=sha256:{sha}\n"


def _fake_bundle(tmp_path: Path, installed: dict[str, str], bundle_id: str = "bundle-1") -> Path:
    site = tmp_path / "bundle-site"
    site.mkdir()
    for name, version in installed.items():
        info = site / f"{name.replace('-', '_')}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
                                       encoding="utf-8")
    (site / "_ce_bundle_id").write_text(bundle_id + "\n", encoding="utf-8")
    return site


BRAIN_OK = {
    "brain/__init__.py": "",
    "brain/cli.py": "",
    "brain/bridge/__init__.py": "",
    "brain/bridge/server.py": "",
    "brain/chat/__init__.py": "",
    "brain/chat/engine.py": "",
}


@pytest.fixture
def fast_install(monkeypatch):
    """For the tests about WHICH folder an install picks and what it records (stamps, ``current.json``, undo): the
    brain wheel is unzipped into pip's ``--target`` instead of running pip, and the smoke interpreter is skipped. Real
    pip and a real smoke interpreter run in ``test_apply_installs_only_the_diff_and_the_brain_then_activates``,
    ``test_failed_smoke_leaves_the_active_overlay_untouched``, ``test_smoke_*`` and ``test_hash_mismatch_*``. These
    tests install no dependencies, so a ``-r`` requirements install here is a mistake and fails loudly."""

    def fake_run(cmd):
        assert "-r" not in cmd, f"a dependency install needs real pip: {cmd}"
        target = Path(cmd[cmd.index("--target") + 1])
        with zipfile.ZipFile(cmd[-1]) as z:
            z.extractall(target)

    monkeypatch.setattr(install, "_pip", lambda: ["pip"])  # the real one needs this Python's bundled pip wheel
    monkeypatch.setattr(install, "_run", fake_run)
    monkeypatch.setattr(install, "_smoke", lambda folder, modules, site_dir=None: None)


def test_parse_requirements_splits_options_and_pins():
    text = ("--index-url https://pypi.org/simple\n"
            "--extra-index-url https://download.pytorch.org/whl/cpu\n"
            "Certifi==2026.4.22 \\\n    --hash=sha256:aa \\\n    --hash=sha256:bb\n"
            "torch==2.14.0+cpu ; sys_platform != 'darwin' \\\n    --hash=sha256:cc\n")
    options, reqs = install.parse_requirements(text)
    assert options == ["--index-url https://pypi.org/simple",
                       "--extra-index-url https://download.pytorch.org/whl/cpu"]
    assert [(r.name, r.version) for r in reqs] == [("certifi", "2026.4.22"), ("torch", "2.14.0+cpu")]
    assert "--hash=sha256:bb" in reqs[0].block and "sys_platform" in reqs[1].block


def test_parse_requirements_accepts_pep508_extras():
    text = "requests[socks]==2.31.0 \\\n    --hash=sha256:" + "1" * 64 + "\n"
    options, reqs = install.parse_requirements(text)
    assert options == []
    assert [(r.name, r.version) for r in reqs] == [("requests", "2.31.0")]
    assert "--hash=sha256:" in reqs[0].block


def test_parse_requirements_rejects_editable_lines():
    with pytest.raises(install.UpdateError, match="unrecognised requirement line"):
        install.parse_requirements("-e .\n")


def test_diff_keeps_only_changed_pins_and_never_package_managers():
    _, reqs = install.parse_requirements(
        "certifi==2026.4.22 \\\n    --hash=sha256:aa\n"
        "idna==3.10 \\\n    --hash=sha256:bb\n"
        "setuptools==84.0.0 \\\n    --hash=sha256:cc\n")
    todo = install.diff_requirements(reqs, {"certifi": "2026.4.22", "idna": "3.9"})
    assert [r.name for r in todo] == ["idna"]


def test_installed_versions_reads_only_the_given_site_dir(tmp_path):
    site = _fake_bundle(tmp_path, {"Certifi": "2026.4.22", "idna": "3.9"})
    assert install.installed_versions(site) == {"certifi": "2026.4.22", "idna": "3.9"}


@pytest.mark.slow(reason='3.5 s wall in CI junit (this file needs torch/peft or a network install, not run on the dev VM; #540, J12)')
def test_apply_installs_only_the_diff_and_the_brain_then_activates(tmp_path):
    finds = tmp_path / "finds"
    finds.mkdir()
    changed = _wheel(finds, "demo-changed", "2.0", {"demo_changed/__init__.py": ""})
    same = _wheel(finds, "demo-same", "1.0", {"demo_same/__init__.py": ""})
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text(_pin(changed, "demo-changed", "2.0") + _pin(same, "demo-same", "1.0"), encoding="utf-8")
    site = _fake_bundle(tmp_path, {"demo-changed": "1.0", "demo-same": "1.0"})
    root = tmp_path / "brain-overlay"
    entry = install.apply_update(wheel=brain_whl, requirements=req, commit="c" * 40, site_dir=site,
                                 root=root, pip_extra=["--no-index", "--find-links", str(finds)])
    folder = root / entry["dir"]
    names = sorted(p.name for p in folder.iterdir())
    assert "demo_changed" in names and "brain" in names and "demo_same" not in names
    assert overlay.read_state(root)["active"] == entry
    assert entry["brain_version"] == "9.9.9" and entry["bundle_id"] == "bundle-1"


@pytest.mark.slow(reason='1.7 s wall in CI junit (this file needs torch/peft or a network install, not run on the dev VM; #540, J12)')
def test_failed_smoke_leaves_the_active_overlay_untouched(tmp_path):
    finds = tmp_path / "finds"
    finds.mkdir()
    broken = _wheel(finds, "companion-emergence", "9.9.9", {**BRAIN_OK, "brain/cli.py": "raise ImportError('boom')\n"})
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    root = tmp_path / "brain-overlay"
    overlay.activate(root, {"dir": "old", "commit": "o" * 40, "brain_version": "0.0.42", "bundle_id": "bundle-1"})
    before = (root / "current.json").read_bytes()
    with pytest.raises(install.UpdateError, match="does not load"):
        install.apply_update(wheel=broken, requirements=req, commit="d" * 40, site_dir=site, root=root,
                             pip_extra=["--no-index", "--find-links", str(finds)])
    assert (root / "current.json").read_bytes() == before
    assert not [p for p in root.iterdir() if p.name.startswith(".staging-")]


def test_smoke_runs_the_new_folder_on_the_bundle_alone(tmp_path, monkeypatch):
    """#303: the smoke interpreter must see what the new overlay will see once active —
    the new folder, then the bundle — not the new folder stacked on the currently
    active overlay (which the hook would load at interpreter start)."""
    monkeypatch.delenv("KINDLED_NO_OVERLAY", raising=False)
    folder = tmp_path / "new"
    (folder / "brain").mkdir(parents=True)
    (folder / "brain" / "__init__.py").write_text("", encoding="utf-8")
    (folder / "hook_off.py").write_text(
        "import os\nassert os.environ.get('KINDLED_NO_OVERLAY') == '1', 'the active overlay would load'\n",
        encoding="utf-8")
    install._smoke(folder, ["hook_off"])


def test_smoke_places_the_new_folder_after_the_stdlib(tmp_path):
    """#303: the hook puts an overlay just before the bundle's site-packages, after the
    stdlib — so a stdlib name inside the new folder must not shadow the stdlib in the
    smoke either (it won't at runtime)."""
    folder = tmp_path / "new"
    (folder / "brain").mkdir(parents=True)
    (folder / "brain" / "__init__.py").write_text("", encoding="utf-8")
    (folder / "json.py").write_text("raise ImportError('shadowed the stdlib')\n", encoding="utf-8")
    install._smoke(folder, ["json"])


@pytest.mark.slow(reason='1.6 s wall in CI junit (this file needs torch/peft or a network install, not run on the dev VM; #540, J12)')
def test_hash_mismatch_fails_before_activation(tmp_path):
    finds = tmp_path / "finds"
    finds.mkdir()
    dep = _wheel(finds, "demo-changed", "2.0", {"demo_changed/__init__.py": ""})
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("demo-changed==2.0 \\\n    --hash=sha256:" + "0" * 64 + "\n", encoding="utf-8")
    site = _fake_bundle(tmp_path, {"demo-changed": "1.0"})
    root = tmp_path / "brain-overlay"
    with pytest.raises(install.UpdateError, match="pip failed"):
        install.apply_update(wheel=brain_whl, requirements=req, commit="e" * 40, site_dir=site, root=root,
                             pip_extra=["--no-index", "--find-links", str(finds)])
    assert overlay.read_state(root)["active"] is None
    assert dep.exists()


def test_a_bundle_without_the_hook_is_refused(tmp_path):
    site = tmp_path / "old-bundle-site"
    site.mkdir()
    with pytest.raises(install.UpdateError, match="predates"):
        install.apply_update(wheel=tmp_path / "x.whl", requirements=tmp_path / "r.txt", commit="f" * 40,
                             site_dir=site, root=tmp_path / "brain-overlay")


@pytest.mark.usefixtures("fast_install")
def test_reapplying_the_same_commit_reuses_the_folder(tmp_path):
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    root = tmp_path / "brain-overlay"
    kw = {"wheel": brain_whl, "requirements": req, "commit": "a" * 40, "site_dir": site, "root": root,
          "pip_extra": ["--no-index", "--find-links", str(finds)]}
    entry = install.apply_update(**kw)
    marker = root / entry["dir"] / "marker"
    marker.write_text("kept", encoding="utf-8")
    overlay.revert(root)
    install.apply_update(**kw)
    assert marker.exists() and overlay.read_state(root)["active"]["commit"] == "a" * 40


@pytest.mark.usefixtures("fast_install")
def test_reapplying_the_active_commit_keeps_its_confirmation(tmp_path):
    """#335: `nell update` of the commit already active reuses its folder; a build that
    has proven itself stays proven (and keeps its undo), so an unrelated later start
    failure can't auto-roll it back."""
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    root = tmp_path / "brain-overlay"
    kw = {"wheel": brain_whl, "requirements": req, "commit": "a" * 40, "site_dir": site, "root": root,
          "pip_extra": ["--no-index", "--find-links", str(finds)]}
    first = install.apply_update(**kw)
    overlay.confirm(root, first["commit"])
    again = install.apply_update(**kw)
    assert again["dir"] == first["dir"]
    assert again["confirmed"] is True and again["undo"] == first["undo"]
    assert overlay.read_state(root)["active"] == again


@pytest.mark.usefixtures("fast_install")
def test_failed_swap_keeps_the_active_overlay(tmp_path, monkeypatch):
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    root = tmp_path / "brain-overlay"
    kw = {"wheel": brain_whl, "requirements": req, "commit": "a" * 40, "site_dir": site, "root": root,
          "pip_extra": ["--no-index", "--find-links", str(finds)]}
    entry = install.apply_update(**kw)
    folder = root / entry["dir"]
    # corrupt the stamp so a re-apply of the SAME commit + bundle targets this same folder
    (folder / "stamp.json").write_text("not json", encoding="utf-8")

    real_replace = install.os.replace

    def fake_replace(src, dst, *a, **kw2):
        if Path(src).name.startswith(".staging-"):
            raise OSError("boom")
        return real_replace(src, dst, *a, **kw2)

    monkeypatch.setattr(install.os, "replace", fake_replace)

    with pytest.raises((install.UpdateError, OSError)):
        install.apply_update(**kw)

    active = overlay.read_state(root)["active"]
    assert active == entry
    assert (root / active["dir"]).is_dir()
    assert (root / active["dir"] / "brain").is_dir()


@pytest.mark.usefixtures("fast_install")
def test_a_named_folder_with_a_bad_stamp_is_never_touched(tmp_path, monkeypatch):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))  # the overlay is under the data home: a bad stamp is repaired there
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    root = tmp_path / "brain-overlay"
    kw = {"wheel": brain_whl, "requirements": req, "commit": "a" * 40, "site_dir": site, "root": root,
          "pip_extra": ["--no-index", "--find-links", str(finds)]}
    entry1 = install.apply_update(**kw)
    old_folder = root / entry1["dir"]
    (old_folder / "stamp.json").write_text("not json", encoding="utf-8")
    (old_folder / "sentinel").write_text("keep-me", encoding="utf-8")

    entry2 = install.apply_update(**kw)

    assert entry2["dir"] != entry1["dir"]
    assert old_folder.is_dir()
    assert (old_folder / "sentinel").read_text(encoding="utf-8") == "keep-me"
    assert (root / entry2["dir"]).is_dir()
    state = overlay.read_state(root)
    assert state["active"] == entry2
    assert state["previous"] == entry1


@pytest.mark.usefixtures("fast_install")
def test_fresh_name_never_reuses_a_named_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))  # the overlay is under the data home
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    root = tmp_path / "brain-overlay"
    kw = {"wheel": brain_whl, "requirements": req, "commit": "a" * 40, "site_dir": site, "root": root,
          "pip_extra": ["--no-index", "--find-links", str(finds)]}

    entry1 = install.apply_update(**kw)
    canonical = root / entry1["dir"]
    (canonical / "stamp.json").write_text("not json", encoding="utf-8")
    (canonical / "sentinel").write_text("keep-canonical", encoding="utf-8")

    entry2 = install.apply_update(**kw)
    r1_folder = root / entry2["dir"]
    (r1_folder / "stamp.json").write_text("not json", encoding="utf-8")
    (r1_folder / "sentinel").write_text("keep-r1", encoding="utf-8")

    # prune keeps only active+previous (a single-generation history, by existing
    # design, unrelated to this fix) — disable it so this test can isolate what the
    # SWAP itself does to the two folders that are named at the moment of the third
    # apply, instead of conflating that with the separately-tested prune behaviour.
    monkeypatch.setattr(install.overlay, "prune", lambda root: None)

    entry3 = install.apply_update(**kw)

    assert entry3["dir"] == f"{entry1['dir']}-r2"
    assert entry3["dir"] not in (entry1["dir"], entry2["dir"])
    assert canonical.is_dir() and (canonical / "sentinel").read_text(encoding="utf-8") == "keep-canonical"
    assert r1_folder.is_dir() and (r1_folder / "sentinel").read_text(encoding="utf-8") == "keep-r1"
    assert (root / entry3["dir"]).is_dir()
    state = overlay.read_state(root)
    assert state["active"] == entry3
    assert state["previous"] == entry2


@pytest.mark.usefixtures("fast_install")
def test_new_bundle_id_installs_into_a_new_folder(tmp_path):
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    (tmp_path / "s1").mkdir()
    (tmp_path / "s2").mkdir()
    site1 = _fake_bundle(tmp_path / "s1", {}, bundle_id="bundle-1")
    site2 = _fake_bundle(tmp_path / "s2", {}, bundle_id="bundle-2")
    root = tmp_path / "brain-overlay"
    entry1 = install.apply_update(wheel=brain_whl, requirements=req, commit="b" * 40, site_dir=site1,
                                  root=root, pip_extra=["--no-index", "--find-links", str(finds)])
    entry2 = install.apply_update(wheel=brain_whl, requirements=req, commit="b" * 40, site_dir=site2,
                                  root=root, pip_extra=["--no-index", "--find-links", str(finds)])
    assert entry1["dir"] != entry2["dir"]
    assert (root / entry1["dir"]).is_dir()
    assert (root / entry2["dir"]).is_dir()
    assert overlay.read_state(root)["active"] == entry2
    assert overlay.read_state(root)["previous"] == entry1


@pytest.mark.usefixtures("fast_install")
def test_leftover_unnamed_folder_is_replaced(tmp_path):
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    root = tmp_path / "brain-overlay"
    leftover = root / f"{'c' * 12}-{'bundle-1'[:8]}"
    leftover.mkdir(parents=True)
    (leftover / "junk").write_text("garbage", encoding="utf-8")

    entry = install.apply_update(wheel=brain_whl, requirements=req, commit="c" * 40, site_dir=site,
                                 root=root, pip_extra=["--no-index", "--find-links", str(finds)])

    folder = root / entry["dir"]
    assert folder == leftover
    assert (folder / "brain").is_dir()
    assert not (folder / "junk").exists()
    stamp = json.loads((folder / "stamp.json").read_text(encoding="utf-8"))
    assert stamp["commit"] == "c" * 40 and stamp["bundle_id"] == "bundle-1"


@pytest.mark.usefixtures("fast_install")
def test_stamp_only_unnamed_folder_is_reinstalled_not_reused(tmp_path):
    """A half-pruned folder (e.g. Windows .pyd locked during prune's rmtree) can keep
    a matching stamp.json with no brain/ under it. Reuse must require the folder be
    named by current.json — else a re-apply activates a folder with no brain
    (final-review finding 1)."""
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    root = tmp_path / "brain-overlay"
    kw = {"wheel": brain_whl, "requirements": req, "commit": "a" * 40, "site_dir": site, "root": root,
          "pip_extra": ["--no-index", "--find-links", str(finds)]}
    base = f"{kw['commit'][:12]}-bundle-1"
    target = root / base
    target.mkdir(parents=True)
    stamp = {"dir": base, "commit": kw["commit"], "brain_version": "9.9.9", "bundle_id": "bundle-1"}
    (target / "stamp.json").write_text(json.dumps(stamp), encoding="utf-8")
    # no brain/ under target: simulates a half-pruned folder that kept only its stamp

    entry = install.apply_update(**kw)

    assert entry["dir"] == base
    assert (target / "brain").is_dir()  # reinstalled, not silently reused as-is
    assert overlay.read_state(root)["active"] == entry


@pytest.mark.usefixtures("fast_install")
def test_redirected_name_that_exists_on_disk_unnamed_is_replaced(tmp_path, monkeypatch):
    """Deferred T3: when the canonical name is already named by current.json and the
    counter picks an `-r<n>` name that happens to already exist on disk but isn't
    itself named (a stray leftover), the leftover is replaced, not reused."""
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))  # the overlay is under the data home
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    root = tmp_path / "brain-overlay"
    kw = {"wheel": brain_whl, "requirements": req, "commit": "a" * 40, "site_dir": site, "root": root,
          "pip_extra": ["--no-index", "--find-links", str(finds)]}
    entry1 = install.apply_update(**kw)  # names `base` as active
    canonical = root / entry1["dir"]
    (canonical / "stamp.json").write_text("not json", encoding="utf-8")  # forces a redirect

    stray = root / f"{entry1['dir']}-r1"
    stray.mkdir(parents=True)
    (stray / "junk").write_text("garbage", encoding="utf-8")

    entry2 = install.apply_update(**kw)  # base is named -> redirects to the -r1 stray on disk

    assert entry2["dir"] == f"{entry1['dir']}-r1"
    assert (stray / "brain").is_dir()
    assert not (stray / "junk").exists()


@pytest.mark.usefixtures("fast_install")
def test_stamp_carries_installed_at_but_current_json_entry_does_not(tmp_path):
    """Spec gap: stamp.json gets an installed_at timestamp (diagnostic only); the
    entry stored in current.json carries no installed_at, so it round-trips
    through equality checks unchanged."""
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    root = tmp_path / "brain-overlay"
    entry = install.apply_update(wheel=brain_whl, requirements=req, commit="a" * 40, site_dir=site,
                                 root=root, pip_extra=["--no-index", "--find-links", str(finds)])
    stamp = json.loads((root / entry["dir"] / "stamp.json").read_text(encoding="utf-8"))
    assert "installed_at" in stamp and stamp["installed_at"].endswith("Z")
    assert set(entry) == {"dir", "commit", "brain_version", "bundle_id", "confirmed", "undo"}
    assert overlay.read_state(root)["active"] == entry



@pytest.mark.usefixtures("fast_install")
def test_install_marks_the_new_overlay_unconfirmed_with_its_undo(tmp_path):
    """#335: every install is unproven until the app sees it run; `undo` records how to
    back it out — revert when the release brain was running, rollback when an overlay was."""
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    root = tmp_path / "brain-overlay"
    extra = ["--no-index", "--find-links", str(finds)]
    first = install.apply_update(wheel=brain_whl, requirements=req, commit="a" * 40, site_dir=site,
                                 root=root, pip_extra=extra)
    assert first["confirmed"] is False and first["undo"] == "revert"
    second = install.apply_update(wheel=brain_whl, requirements=req, commit="b" * 40, site_dir=site,
                                  root=root, pip_extra=extra)
    assert second["confirmed"] is False and second["undo"] == "rollback"
    assert overlay.read_state(root)["active"] == second
    stamp = json.loads((root / second["dir"] / "stamp.json").read_text(encoding="utf-8"))
    assert "confirmed" not in stamp and "undo" not in stamp


@pytest.mark.usefixtures("fast_install")
def test_an_active_overlay_for_another_bundle_does_not_make_undo_a_rollback(tmp_path):
    """That overlay never loads under this bundle, so the release brain was running."""
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    root = tmp_path / "brain-overlay"
    overlay.activate(root, {"dir": "old", "commit": "c" * 40, "brain_version": "1.0", "bundle_id": "other"})
    entry = install.apply_update(wheel=brain_whl, requirements=req, commit="a" * 40, site_dir=site,
                                 root=root, pip_extra=["--no-index", "--find-links", str(finds)])
    assert entry["undo"] == "revert"

def test_unsafe_commit_labels_are_refused(tmp_path):
    for bad in ("../x", "/abs", "", ".hidden", "a/b"):
        with pytest.raises(install.UpdateError, match="unsafe commit"):
            install.apply_update(wheel=tmp_path / "x.whl", requirements=tmp_path / "r.txt", commit=bad,
                                 site_dir=tmp_path, root=tmp_path / "brain-overlay")


def test_missing_requirements_file_is_an_update_error(tmp_path):
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    site = _fake_bundle(tmp_path, {})
    root = tmp_path / "brain-overlay"
    with pytest.raises(install.UpdateError, match="update failed"):
        install.apply_update(wheel=brain_whl, requirements=tmp_path / "missing.txt", commit="a" * 40,
                             site_dir=site, root=root, pip_extra=["--no-index", "--find-links", str(finds)])
    assert overlay.read_state(root)["active"] is None
    assert not [p for p in root.iterdir() if p.name.startswith(".staging-")]


@pytest.mark.usefixtures("fast_install")
def test_staging_rename_rides_out_a_transient_permission_error(tmp_path, monkeypatch):
    """#302: Windows AV scanning freshly written .pyd files can briefly refuse the
    staging → target rename; a bounded retry keeps the in-app update reliable."""
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    renames = _stub_staging_rename(monkeypatch, failures=1)
    root = tmp_path / "brain-overlay"
    entry = install.apply_update(wheel=brain_whl, requirements=req, commit="9" * 40, site_dir=site,
                                 root=root, pip_extra=["--no-index", "--find-links", str(finds)])
    assert len(renames) == 2
    assert (root / entry["dir"] / "brain").is_dir()
    assert overlay.read_state(root)["active"] == entry


def _stub_staging_rename(monkeypatch, failures: int) -> list[Path]:
    """``os.replace`` raises PermissionError for the first ``failures`` renames of the staging folder, and only for those."""
    import os
    import time

    real, staging_renames = os.replace, []

    def replace(src, dst):
        if Path(src).name.startswith(".staging-"):
            staging_renames.append(Path(dst))
            if len(staging_renames) <= failures:
                raise PermissionError("scanning")
        real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    return staging_renames


def _stub_staging_rename_sleeps(monkeypatch, failures: int) -> tuple[list[Path], list[float]]:
    """Like :func:`_stub_staging_rename`, and ``time.sleep`` records its argument, but only while a staging rename is being
    retried (a refusal has been raised and the next try has not yet been made)."""
    import time

    renames = _stub_staging_rename(monkeypatch, failures)
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s) if 1 <= len(renames) <= failures else None)
    return renames, sleeps


@pytest.mark.usefixtures("fast_install")
def test_staging_rename_has_its_own_budget_of_at_least_the_old_one(tmp_path, monkeypatch):
    """The overlay's rename (the longest-held one, #302) keeps its own schedule through ``retry_transient``'s parameters: 6 tries,
    waiting 0.11 s times the number of the try that failed, 1.65 s in all, which is at least the old 1.55 s."""
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    renames, sleeps = _stub_staging_rename_sleeps(monkeypatch, failures=5)
    root = tmp_path / "brain-overlay"
    entry = install.apply_update(wheel=brain_whl, requirements=req, commit="9" * 40, site_dir=site,
                                 root=root, pip_extra=["--no-index", "--find-links", str(finds)])
    assert len(renames) == dev_constants.OVERLAY_RENAME_ATTEMPTS == 6
    assert sleeps == [pytest.approx(0.11 * n) for n in range(1, 6)]
    assert sum(sleeps) >= 1.55 and sum(sleeps) == pytest.approx(1.65)
    assert (root / entry["dir"] / "brain").is_dir()
    assert overlay.read_state(root)["active"] == entry


@pytest.mark.usefixtures("fast_install")
def test_staging_rename_that_never_succeeds_fails_the_update_and_cleans_up(tmp_path, monkeypatch):
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    renames = _stub_staging_rename(monkeypatch, failures=10_000)
    root = tmp_path / "brain-overlay"
    with pytest.raises(install.UpdateError, match="update failed"):
        install.apply_update(wheel=brain_whl, requirements=req, commit="9" * 40, site_dir=site,
                             root=root, pip_extra=["--no-index", "--find-links", str(finds)])
    assert len(renames) == dev_constants.OVERLAY_RENAME_ATTEMPTS == 6
    assert overlay.read_state(root)["active"] is None
    assert not [p for p in root.iterdir() if p.name.startswith(".staging-")]


def _stub_leftover_removal(monkeypatch, leftover: Path, failures: int) -> list[Path]:
    """``shutil.rmtree`` of ``leftover`` raises PermissionError for the first ``failures`` calls; every other path (and
    every call with keywords, such as the staging clean-up) goes through to the real one."""
    import shutil

    real, calls = shutil.rmtree, []

    def rmtree(path, *args, **kwargs):
        if Path(path) == leftover:
            calls.append(Path(path))
            if len(calls) <= failures:
                raise PermissionError("scanning")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    monkeypatch.setattr(dev_constants, "FILE_RETRY_SLEEP_S", 0)
    return calls


def _apply_over_a_leftover(tmp_path):
    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    root = tmp_path / "brain-overlay"
    leftover = root / f"{'c' * 12}-{'bundle-1'[:8]}"
    leftover.mkdir(parents=True)
    (leftover / "junk").write_text("garbage", encoding="utf-8")
    return leftover, lambda: install.apply_update(
        wheel=brain_whl, requirements=req, commit="c" * 40, site_dir=site, root=root,
        pip_extra=["--no-index", "--find-links", str(finds)])


@pytest.mark.usefixtures("fast_install")
def test_leftover_folder_removal_rides_out_a_transient_refusal(tmp_path, monkeypatch):
    """#643 review: the leftover folder was removed with a bare ``shutil.rmtree``, so the first antivirus or indexer
    refusal failed the update although the rename right after it is retried."""
    leftover, apply = _apply_over_a_leftover(tmp_path)
    calls = _stub_leftover_removal(monkeypatch, leftover, failures=2)
    entry = apply()
    assert len(calls) == 3
    assert (tmp_path / "brain-overlay" / entry["dir"] / "brain").is_dir()
    assert not (leftover / "junk").exists()


@pytest.mark.usefixtures("fast_install")
def test_leftover_folder_removal_that_never_succeeds_fails_the_update(tmp_path, monkeypatch):
    leftover, apply = _apply_over_a_leftover(tmp_path)
    calls = _stub_leftover_removal(monkeypatch, leftover, failures=10_000)
    with pytest.raises(install.UpdateError, match="could not remove leftover overlay folder"):
        apply()
    assert len(calls) == dev_constants.FILE_RETRY_ATTEMPTS  # the retry schedule ran before the failure
    assert overlay.read_state(tmp_path / "brain-overlay")["active"] is None
    assert (leftover / "junk").read_text(encoding="utf-8") == "garbage"


@pytest.mark.usefixtures("fast_install")
def test_reapplying_a_commit_never_deletes_its_folder_while_a_process_uses_it(tmp_path):
    """#314 review (ToT): a bridge stays on A, updates go to B then C (prune keeps A
    only because it's in use), then A's commit is applied again. A's folder is not
    named by current.json but is still loaded — the install must go to a fresh
    folder, not rmtree the live one as 'leftover'."""
    import os

    finds = tmp_path / "finds"
    finds.mkdir()
    brain_whl = _wheel(finds, "companion-emergence", "9.9.9", BRAIN_OK)
    req = tmp_path / "requirements.txt"
    req.write_text("", encoding="utf-8")
    site = _fake_bundle(tmp_path, {})
    root = tmp_path / "brain-overlay"
    kw = {"wheel": brain_whl, "requirements": req, "site_dir": site, "root": root,
          "pip_extra": ["--no-index", "--find-links", str(finds)]}
    a = install.apply_update(commit="a" * 40, **kw)
    live = root / a["dir"]
    (live / overlay.IN_USE_DIR).mkdir()
    (live / overlay.IN_USE_DIR / str(os.getpid())).write_text("", encoding="utf-8")
    (live / "sentinel").write_text("the running bridge's files", encoding="utf-8")
    for d in ("bbbb", "cccc"):
        overlay.activate(root, {"dir": d, "commit": d[0] * 40, "brain_version": "9.9.9", "bundle_id": "bundle-1"})
    assert a["dir"] not in {e["dir"] for e in overlay.read_state(root).values() if e}

    again = install.apply_update(commit="a" * 40, **kw)
    assert (live / "sentinel").is_file(), "the in-use folder was deleted under the live process"
    assert again["dir"] == f"{a['dir']}-r1"
    assert overlay.read_state(root)["active"] == again
