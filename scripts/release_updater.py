#!/usr/bin/env python3
"""The files installed apps update from, and latest.json that names them (#966, #967).

The updater (tauri-plugin-updater) looks in latest.json for `<os>-<arch>-<installer>`
first and for `<os>-<arch>` after that, and each kind of install can only use its own
kind of file: a Mac app a gzip-compressed tar of the .app, a setup.exe install the
setup.exe, an .msi install the .msi.

release.yml calls, in this order:
  pack-app   the built .app as .app.tar.gz (macOS)
  to-sign    the files of this build that need a signature, one per line
  fragments  one small JSON file per latest.json entry of this build
  manifest   latest.json from all fragments; fails on a missing or wrong entry

Stdlib only, and it must run on Python 3.10: the manifest is made with the python3 of the
ubuntu-22.04 runner (test.yml's release-manifest job runs it there).
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

DOWNLOADS = "https://github.com/hanamorix/companion-emergence/releases/download"

# release.yml's platform label → latest.json key → how its file's name ends.
UPDATE_FILES: dict[str, dict[str, str]] = {
    "macos-arm64": {"darwin-aarch64": ".app.tar.gz"},
    "linux-x86_64": {"linux-x86_64": ".AppImage"},
    "windows-x86_64": {
        "windows-x86_64-nsis": "-setup.exe",
        "windows-x86_64-msi": ".msi",
        "windows-x86_64": ".msi",  # for app versions that only know this key
    },
}


def pack_app(app: Path, out: Path) -> None:
    def anonymous(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    # GNU format: long paths are kept, and nothing depends on extended headers.
    with tarfile.open(out, "w:gz", format=tarfile.GNU_FORMAT) as tar:
        for path in [app, *sorted(app.rglob("*"))]:
            # Forget the files seen so far, or tarfile stores a second name of the same file as
            # a hard link. The updater unpacks entry by entry and could not follow it.
            tar.inodes.clear()
            tar.add(path, arcname=path.relative_to(app.parent).as_posix(), recursive=False, filter=anonymous)


def update_file(assets: Path, suffix: str) -> Path:
    found = sorted(p for p in assets.iterdir() if p.name.endswith(suffix))
    if len(found) != 1:
        raise ValueError(f"expected one *{suffix} in {assets}, found {[p.name for p in found]}")
    return found[0]


def write_fragments(label: str, assets: Path, tag: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for key, suffix in UPDATE_FILES[label].items():
        asset = update_file(assets, suffix)
        signature = asset.with_name(f"{asset.name}.sig").read_text(encoding="utf-8").strip()
        entry = {"platform": key, "url": f"{DOWNLOADS}/{tag}/{asset.name}", "signature": signature}
        (out / f"{key}.json").write_text(json.dumps(entry) + "\n", encoding="utf-8")


def build_manifest(fragments: Path, tag: str, now: datetime) -> dict:
    entries = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(fragments.glob("*.json"))]
    platforms = {e["platform"]: {"signature": e["signature"], "url": e["url"]} for e in entries}
    expected = {key: suffix for files in UPDATE_FILES.values() for key, suffix in files.items()}
    problems = [f"{key}: no entry" for key in expected.keys() - platforms.keys()]
    problems += [f"{key}: unknown entry" for key in platforms.keys() - expected.keys()]
    for key in expected.keys() & platforms.keys():
        url = platforms[key]["url"]
        if not url.endswith(expected[key]):
            problems.append(f"{key}: must point at a {expected[key]} file, not {url}")
        if not url.startswith(f"{DOWNLOADS}/{tag}/"):
            problems.append(f"{key}: must point into release {tag}, not {url}")
        if not platforms[key]["signature"]:
            problems.append(f"{key}: the signature is empty")
    if problems:
        raise ValueError("latest.json would be wrong:\n  " + "\n  ".join(sorted(problems)))
    return {
        "version": tag.removeprefix("v"),
        "notes": "See the release page for changes.",
        "pub_date": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),  # noqa: UP017 - 3.10
        "platforms": platforms,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="update files and latest.json for a release (#966, #967)")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pack-app")
    a.add_argument("app", type=Path)
    a.add_argument("out", type=Path)
    s = sub.add_parser("to-sign")
    f = sub.add_parser("fragments")
    for c in (s, f):
        c.add_argument("--label", choices=UPDATE_FILES, required=True)
        c.add_argument("--assets", type=Path, required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--fragments", type=Path, required=True)
    for c in (f, m):
        c.add_argument("--tag", required=True)
        c.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    try:
        if args.cmd == "pack-app":
            pack_app(args.app, args.out)
        elif args.cmd == "to-sign":
            for suffix in dict.fromkeys(UPDATE_FILES[args.label].values()):
                print(update_file(args.assets, suffix).as_posix())
        elif args.cmd == "fragments":
            write_fragments(args.label, args.assets, args.tag, args.out)
        else:
            now = datetime.now(timezone.utc)  # noqa: UP017 - datetime.UTC came with 3.11
            text = json.dumps(build_manifest(args.fragments, args.tag, now), indent=2) + "\n"
            args.out.write_text(text, encoding="utf-8")
            print(text, end="")
    except (OSError, ValueError) as exc:
        print(f"release_updater: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
