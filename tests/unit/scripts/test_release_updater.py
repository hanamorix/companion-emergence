"""`scripts/release_updater.py`: the files installed apps update from (#966, #967).

macOS was pointed at the .dmg, which the updater cannot unpack, and a Windows
setup.exe install was pointed at the .msi. These tests pin which file each kind of
install gets, that a wrong or missing one stops the release, and that release.yml
goes through the script.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
_SCRIPT = REPO / "scripts" / "release_updater.py"


def _load():
    spec = importlib.util.spec_from_file_location("release_updater", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ru = _load()
WF = yaml.safe_load((REPO / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8"))
BUILD = WF["jobs"]["build"]
MANIFEST_JOB = WF["jobs"]["publish-update-manifest"]

TAG = "v0.0.43"
BASE = f"https://github.com/hanamorix/companion-emergence/releases/download/{TAG}/"
MAC = "Companion.Emergence_0.0.43_aarch64.app.tar.gz"
APPIMAGE = "Companion.Emergence_0.0.43_amd64.AppImage"
SETUP = "Companion.Emergence_0.0.43_x64-setup.exe"
MSI = "Companion.Emergence_0.0.43_x64_en-US.msi"
RELEASE = {
    "macos-arm64": ["Companion.Emergence_0.0.43_aarch64.dmg", MAC],
    "linux-x86_64": [APPIMAGE, "Companion.Emergence_0.0.43_amd64.deb"],
    "windows-x86_64": [SETUP, MSI],
}


def _assets(tmp_path, label, *, signed=True):
    folder = tmp_path / f"assets-{label}"
    folder.mkdir()
    for name in RELEASE[label]:
        (folder / name).write_bytes(b"x")
        if signed:
            (folder / f"{name}.sig").write_text(f"sig of {name}\n", encoding="utf-8")
    return folder


def _fragments(tmp_path):
    out = tmp_path / "fragments"
    for label in RELEASE:
        assets = _assets(tmp_path, label)
        assert ru.main(["fragments", "--label", label, "--assets", str(assets),
                        "--tag", TAG, "--out", str(out)]) == 0
    return out


def _manifest(tmp_path, fragments):
    out = tmp_path / "latest.json"
    code = ru.main(["manifest", "--fragments", str(fragments), "--tag", TAG, "--out", str(out)])
    return code, out


def _edit(fragments, key, **changes):
    path = fragments / f"{key}.json"
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | changes), encoding="utf-8")


def test_each_kind_of_install_updates_from_its_own_file(tmp_path):
    code, out = _manifest(tmp_path, _fragments(tmp_path))
    assert code == 0
    latest = json.loads(out.read_text(encoding="utf-8"))
    assert latest["version"] == "0.0.43"
    assert {k: v["url"] for k, v in latest["platforms"].items()} == {
        "darwin-aarch64": BASE + MAC,
        "linux-x86_64": BASE + APPIMAGE,
        "windows-x86_64-nsis": BASE + SETUP,
        "windows-x86_64-msi": BASE + MSI,
        "windows-x86_64": BASE + MSI,  # app versions that only know this key
    }
    for entry in latest["platforms"].values():
        assert entry["signature"] == "sig of " + entry["url"].removeprefix(BASE)


@pytest.mark.parametrize(("key", "changes", "why"), [
    ("darwin-aarch64", {"url": BASE + "Companion.Emergence_0.0.43_aarch64.dmg"}, ".app.tar.gz"),
    ("windows-x86_64-nsis", {"url": BASE + MSI}, "-setup.exe"),
    ("windows-x86_64-msi", {"signature": ""}, "signature"),
    ("linux-x86_64", {"url": BASE.replace("0.0.43", "0.0.42") + APPIMAGE}, "v0.0.43"),
])
def test_a_wrong_entry_stops_the_release(tmp_path, capsys, key, changes, why):
    fragments = _fragments(tmp_path)
    _edit(fragments, key, **changes)
    code, out = _manifest(tmp_path, fragments)
    assert code == 1 and not out.exists()
    err = capsys.readouterr().err
    assert key in err and why in err


def test_a_missing_entry_stops_the_release(tmp_path, capsys):
    fragments = _fragments(tmp_path)
    (fragments / "windows-x86_64-nsis.json").unlink()
    code, out = _manifest(tmp_path, fragments)
    assert code == 1 and not out.exists()
    assert "windows-x86_64-nsis" in capsys.readouterr().err


def test_lists_each_file_to_sign_once(tmp_path, capsys):
    assets = _assets(tmp_path, "windows-x86_64", signed=False)
    assert ru.main(["to-sign", "--label", "windows-x86_64", "--assets", str(assets)]) == 0
    assert capsys.readouterr().out.splitlines() == [(assets / SETUP).as_posix(), (assets / MSI).as_posix()]


def test_a_build_without_its_update_file_fails(tmp_path, capsys):
    assets = _assets(tmp_path, "macos-arm64")
    (assets / MAC).unlink()
    assert ru.main(["to-sign", "--label", "macos-arm64", "--assets", str(assets)]) == 1
    assert ".app.tar.gz" in capsys.readouterr().err


def test_an_unsigned_update_file_fails(tmp_path, capsys):
    assets = _assets(tmp_path, "linux-x86_64", signed=False)
    code = ru.main(["fragments", "--label", "linux-x86_64", "--assets", str(assets),
                    "--tag", TAG, "--out", str(tmp_path / "f")])
    assert code == 1
    assert f"{APPIMAGE}.sig" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="the app is packed on macOS; needs symlinks and modes")
def test_the_packed_app_unpacks_the_way_the_updater_does_it(tmp_path):
    app = tmp_path / "Companion Emergence.app"
    bin_dir = app / "Contents" / "Resources" / "bin"
    bin_dir.mkdir(parents=True)
    (app / "Contents" / "empty").mkdir()
    exe = bin_dir / "python3.13"
    exe.write_bytes(b"program")
    exe.chmod(0o755)
    (bin_dir / "python3").symlink_to("python3.13")
    os.link(exe, bin_dir / "python-hard")
    deep = app / "Contents" / ("d" * 90) / ("e" * 90)
    deep.mkdir(parents=True)
    (deep / "deep.txt").write_bytes(b"deep")
    out = tmp_path / "x.app.tar.gz"

    assert ru.main(["pack-app", str(app), str(out)]) == 0

    with tarfile.open(out, "r:gz") as tar:
        members = {m.name: m for m in tar.getmembers()}
        # The updater drops the first path part and unpacks each entry on its own, so a hard
        # link, which names another entry by its full path, would not be found.
        assert {n.split("/")[0] for n in members} == {"Companion Emergence.app"}
        assert not any(m.islnk() for m in members.values())
        root = "Companion Emergence.app/Contents"
        assert tar.extractfile(f"{root}/Resources/bin/python-hard").read() == b"program"
        assert members[f"{root}/Resources/bin/python3.13"].mode & 0o777 == 0o755
        assert members[f"{root}/Resources/bin/python3"].linkname == "python3.13"
        assert members[f"{root}/empty"].isdir()
        assert tar.extractfile(f"{root}/{'d' * 90}/{'e' * 90}/deep.txt").read() == b"deep"


# ── release.yml goes through the script ─────────────────────────────────


def _step(job, name_prefix):
    matches = [s for s in job["steps"] if s.get("name", "").startswith(name_prefix)]
    assert len(matches) == 1, f"expected one step starting {name_prefix!r}, got {len(matches)}"
    return matches[0]


def _index(job, name_prefix):
    return job["steps"].index(_step(job, name_prefix))


def test_the_script_knows_every_platform_the_release_builds():
    assert {p["label"] for p in BUILD["strategy"]["matrix"]["platform"]} == set(ru.UPDATE_FILES)


def test_the_mac_app_is_packed_before_the_release_files_are_collected():
    pack = _step(BUILD, "Pack the Mac app")
    assert pack["if"] == "runner.os == 'macOS'"
    assert "release_updater.py pack-app" in pack["run"]
    collect = _step(BUILD, "Prepare release artifacts")
    assert ".app.tar.gz" in collect["run"]
    assert (_index(BUILD, "Build Tauri bundle") < _index(BUILD, "Pack the Mac app")
            < _index(BUILD, "Prepare release artifacts") < _index(BUILD, "Sign update"))


def test_signing_and_manifest_use_the_script():
    sign = _step(BUILD, "Sign update")["run"]
    assert "release_updater.py to-sign" in sign and "release_updater.py fragments" in sign
    assert not re.search(r"\*\.(dmg|msi)", sign)
    assert "release_updater.py manifest" in _step(MANIFEST_JOB, "Assemble latest.json")["run"]
    names = [s["name"] for s in MANIFEST_JOB["steps"]]
    # The checkout empties the folder, so it comes before the fragments are downloaded.
    assert names.index("Checkout") < names.index("Download all updater fragments")
    assert names.index("Assemble latest.json") < names.index("Publish latest.json to release")


def test_ci_makes_a_manifest_with_the_release_runners_own_python():
    # The release job uses the python3 of its runner image, which can be older than the one the
    # tests run on. Only a run on the same image shows that the script works there.
    ci = yaml.safe_load((REPO / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8"))
    job = ci["jobs"]["release-manifest"]
    assert job["runs-on"] == WF["jobs"]["publish-update-manifest"]["runs-on"]
    assert not any("setup-python" in s.get("uses", "") or "setup-uv" in s.get("uses", "") for s in job["steps"])
    assert "python3 scripts/release_updater.py manifest" in job["steps"][-1]["run"]


def test_only_the_signing_step_sees_the_updater_key():
    with_secrets = [s["name"] for job in WF["jobs"].values() for s in job["steps"]
                    if "TAURI_UPDATER" in json.dumps(s)]
    assert with_secrets == ["Sign update files"]
    # pnpm prints the command it runs, so the key goes in through the environment only.
    assert "TAURI_SIGNING_PRIVATE_KEY" not in _step(BUILD, "Sign update files")["run"]
