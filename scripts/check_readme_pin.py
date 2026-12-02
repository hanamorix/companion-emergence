"""Keep the GitHub front page from changing by accident.

README.md and every file in docs/readme/ are pinned by sha256 in docs/readme/PIN.sha256. A change to any
of them (a stale branch merged over the page, a conflict resolved the wrong way, a tool editing it in
passing) fails this check until the pin is updated on purpose:

    python scripts/check_readme_pin.py            # check (exit 1 on any difference)
    python scripts/check_readme_pin.py --update   # re-pin after a deliberate change; commit both

Run by tests/unit/scripts/test_check_readme_pin.py (so CI, the release preflight and release.yml's
validate job) and by hooks/pre-push. Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

PIN = "docs/readme/PIN.sha256"
_REPO = Path(__file__).resolve().parents[1]


def _pinned_paths(root: Path) -> list[str]:
    images = sorted(
        p.relative_to(root).as_posix()
        for p in (root / "docs" / "readme").iterdir()
        if p.is_file() and p.name != "PIN.sha256"
    )
    return ["README.md", *images]


def _digest(path: Path) -> str:
    """sha256 of the file as committed: a text file's CRLF line ends read as LF.

    .gitattributes has ``* text=auto``, so a Windows checkout (or ``git archive`` there) writes text files with
    CRLF while the repository holds LF. Like git, a file with no NUL byte in its first 8000 bytes is text; a
    binary file (every PNG has NUL bytes in its header) is hashed exactly as it is.
    """
    data = path.read_bytes()
    if b"\0" not in data[:8000]:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def check(root: Path) -> list[str]:
    pin_file = root / PIN
    if not pin_file.is_file():
        return [f"{PIN} is missing"]
    pinned: dict[str, str] = {}
    for line in pin_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, _, rel = line.partition("  ")
            pinned[rel] = digest
    problems = []
    for rel, digest in pinned.items():
        path = root / rel
        if not path.is_file():
            problems.append(f"{rel} is pinned but missing")
        elif _digest(path) != digest:
            problems.append(f"{rel} differs from its pin")
    for rel in _pinned_paths(root):
        if rel not in pinned:
            problems.append(f"{rel} is not pinned")
    return problems


def update(root: Path) -> None:
    lines = [f"{_digest(root / rel)}  {rel}" for rel in _pinned_paths(root)]
    (root / PIN).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true", help="re-pin after a deliberate change")
    parser.add_argument("--root", type=Path, default=_REPO)
    args = parser.parse_args(argv)
    if args.update:
        update(args.root)
        print(f"readme-pin: wrote {PIN}")
        return 0
    problems = check(args.root)
    if not problems:
        return 0
    for p in problems:
        print(f"readme-pin: {p}", file=sys.stderr)
    print(
        "readme-pin: the front page changed. If that was deliberate, run\n"
        "  python scripts/check_readme_pin.py --update\n"
        "and commit the pin with the change. If it wasn't, restore it with\n"
        "  git checkout origin/main -- README.md docs/readme/",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
