"""A second process for the two-process vocabulary tests (#801 criterion 4, #794): a `nell`-style command that keeps no copy of her vocabulary
while a bridge answers, and a read-only copy of her file while none does.

Usage: ``python -m tests.bridge._vocabulary_client_worker <persona_dir>``. It reads one JSON request per line on stdin and answers one JSON line
on stdout, staying alive between requests, so a test can change her vocabulary in the bridge and ask the SAME process again.

  {"op": "lookup", "names": [...]}   -> {"found": {raw: spelling or null}, "registry_copy": [raw names this process has registered]}
  {"op": "check", "items": [[name, fields_or_null], ...]} -> {"results": [[raw, spelling, outcome, changed], ...]}
  {"op": "copy"}                     -> {"copy": [every entry this process has registered beside the framework's own, all fields, by name]}
  {"op": "follow", "until": name}    -> {"following": true} after a first lookup, then, once a lookup finds the name, the answer of "copy"
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from brain.emotion import vocabulary, vocabulary_access

FOLLOW_LIMIT_S = 60.0


def registry_copy() -> list[dict]:
    """Every registered entry beside the framework's own, all fields, by name (the tests read the writer's registry with this too)."""
    return sorted((asdict(e) for e in vocabulary.list_all() if not vocabulary.is_baseline(e.name)), key=lambda e: e["name"])


def _answer(answer: dict) -> None:
    sys.stdout.write(json.dumps(answer) + "\n")
    sys.stdout.flush()


def _follow(persona_dir: Path, name: str) -> None:
    """Look the name up again and again while another process changes the file. An error a lookup raises ends this process; a failed
    reload of the copy is not one (`vocabulary.follow_file` and `persona_loader.reload_copy` log it and keep the old copy), so then the name never
    appears, or appears late."""
    vocabulary_access.lookup(persona_dir, [name])
    _answer({"following": True})
    deadline = time.monotonic() + FOLLOW_LIMIT_S
    while vocabulary_access.lookup(persona_dir, [name])[name] is None:
        if time.monotonic() > deadline:
            raise TimeoutError(f"{name!r} never appeared")
        time.sleep(0.002)


def main(argv: list[str]) -> int:
    persona_dir = Path(argv[0])
    for line in sys.stdin:
        request = json.loads(line)
        if request["op"] == "lookup":
            found = vocabulary_access.lookup(persona_dir, request["names"])
            answer = {
                "found": {raw: (None if entry is None else entry.spelling) for raw, entry in found.items()},
                "registry_copy": [raw for raw in request["names"] if vocabulary.get(raw) is not None and not vocabulary.is_baseline(raw)],
            }
        elif request["op"] in ("copy", "follow"):
            if request["op"] == "follow":
                _follow(persona_dir, request["until"])
            vocabulary_access.lookup(persona_dir, vocabulary_access.ALL)
            answer = {"copy": registry_copy()}
        else:
            results = vocabulary_access.check(persona_dir, [(name, fields) for name, fields in request["items"]])
            answer = {"results": [[r.raw, r.spelling, r.outcome, r.changed] for r in results]}
        _answer(answer)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
