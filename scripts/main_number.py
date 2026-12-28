"""Add 1 to main's number and put it on the unnumbered one-time updates (#594).

Run by ``.github/workflows/main-number.yml`` at every push to main; nobody runs it by hand. Standard library only.
"""

from __future__ import annotations

import re
from pathlib import Path

# The one form of a line of ``UPDATES`` in brain/folder_updates.py: not yet numbered, or numbered.
LIST_LINE = re.compile(r"^(    \()(None|[0-9]+)(, \w+\),)$", re.MULTILINE)


def bump(root: Path) -> int:
    """Raise the number of the checkout at ``root`` by 1, fill its ``None`` list lines with it, and return it."""
    number_file = root / "brain" / "main_number.txt"
    text = number_file.read_text(encoding="utf-8")
    if not re.fullmatch(r"[0-9]+", text.strip()):
        raise SystemExit(f"{number_file} is not a whole number: {text!r}")
    number = int(text) + 1
    number_file.write_text(f"{number}\n", encoding="utf-8")
    updates = root / "brain" / "folder_updates.py"
    filled = LIST_LINE.sub(
        lambda line: f"{line[1]}{number}{line[3]}" if line[2] == "None" else line[0],
        updates.read_text(encoding="utf-8"),
    )
    updates.write_text(filled, encoding="utf-8")
    return number


if __name__ == "__main__":
    bump(Path(__file__).resolve().parent.parent)
