"""Two real processes over one damaged vocabulary file (#794): a `nell`-style command with a read-only view of it, and the owner (this process),
whose load leaves it repaired. What the command holds before that, and which process does the repair, is not checked; that the two agree
afterwards is.

`test_vocabulary_two_process.py` has the pair where a bridge answers the command from the start and the file is healthy. Here the command starts
with no bridge, so it reads the file itself. Runs on every operating system: the owner is this process, with no launcher or signal, and the lock
is the real one (`fcntl` or `msvcrt`).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain import dev_constants
from brain.bridge import state_file
from brain.emotion import vocabulary, vocabulary_file
from brain.emotion.persona_loader import load_persona_vocabulary
from brain.utils import file_lock
from tests.bridge._vocabulary_client_worker import registry_copy
from tests.harness.engine import BridgeServer

REPO = Path(__file__).resolve().parents[2]
FILE = "emotion_vocabulary.json"
ANSWER_LIMIT_S = 90.0  # a command that waits on a lock for good is killed, so the test fails instead of hanging


class Command:
    """The second process: `_vocabulary_client_worker`, one JSON line each way. An error that reaches it ends it, and the next `answer`
    fails. A reload of its copy that fails does not reach it (the product logs it and keeps the old copy): only what it answers shows that."""

    def __init__(self, persona_dir: Path) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "tests.bridge._vocabulary_client_worker", str(persona_dir)],
            env={**os.environ, "PYTHONPATH": str(REPO)},  # KINDLED_HOME is the bridge conftest's temp one
            cwd=str(REPO),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )

    def send(self, request: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()

    def answer(self) -> dict:
        assert self.proc.stdout is not None
        killer = threading.Timer(ANSWER_LIMIT_S, self.proc.kill)
        killer.start()
        try:
            line = self.proc.stdout.readline()
        finally:
            killer.cancel()
        assert line, "the command process ended or did not answer (its error is on stderr)"
        return json.loads(line)

    def ask(self, request: dict) -> dict:
        self.send(request)
        return self.answer()


def _entry(name: str, description: str = "her own words", days: object = 6.0, category: str = "persona_extension") -> dict:
    return {"name": name, "description": description, "category": category, "decay_half_life_days": days, "intensity_clamp": 10.0}


# What the backup holds: entries the loader reads differently from how they are written, and ones it leaves out.
BACKUP = [
    _entry("twin word", "the first twin", 9.0),
    _entry("twin_word", "the second twin", 3.0),
    _entry("quiet dread"),
    _entry("number as text", days="6.5"),
    _entry("never fades", days=None),
    _entry("older entry", category="nell_specific"),
    _entry("joy", "a core feeling is the framework's", 99.0),
    {"name": "no other field"},
]


# What both registries must hold once the owner has repaired the file (and merged the twins), in `registry_copy`'s order.
REPAIRED = [
    _entry("never fades", days=None),
    _entry("number as text", days=6.5),
    _entry("older entry"),
    _entry("quiet dread"),
    _entry("twin word", "the first twin", 9.0),
]


@pytest.fixture
def damaged(persona_dir: Path) -> Path:
    """Her file cut off in the middle, with a good backup beside it."""
    path = persona_dir / FILE
    text = json.dumps({"version": 1, "emotions": BACKUP})
    path.with_name(FILE + ".bak1").write_text(text, encoding="utf-8")
    path.write_text(text[: len(text) // 2], encoding="utf-8")
    return path


@pytest.fixture
def command(damaged: Path) -> Iterator[Command]:
    c = Command(damaged.parent)
    yield c
    if c.proc.poll() is None:
        c.proc.kill()
    c.proc.communicate(timeout=30)


@pytest.mark.no_base_failure(reason="#794 asks for the missing two-process test of behaviour #803 already built; no product code changes with it")
def test_a_read_only_process_matches_the_owner_after_its_repair_and_neither_raises_on_the_lock(damaged: Path, command: Command) -> None:
    requests = [{"op": "copy"}, {"op": "check", "items": [["new word", None], ["Joy", None]]}]
    first = [command.ask(r) for r in requests]
    assert first[1] == {"results": [["new word", None, "missing", False], ["Joy", "joy", "used", False]]}  # with no bridge it adds nothing

    # The owner holds the file's lock: the command still gives the same answers, because a read takes no lock.
    with file_lock.locked_within(damaged, dev_constants.EMOTION_VOCABULARY_LOCK_WAIT_S):
        assert [command.ask(r) for r in requests] == first
        # The file changes under the lock, so the command has to read it now (the answers above came from its unchanged copy). The two
        # texts differ in size, so each change is seen even where the file system's modified times are coarse; the command is idle
        # during both writes, so it holds no handle on the file (Windows) and never reads half a text.
        cut = damaged.read_bytes()
        readable = json.dumps({"version": 1, "emotions": [_entry("read under lock")]}).encode("utf-8")
        assert len(readable) != len(cut)
        damaged.write_bytes(readable)
        assert command.ask({"op": "copy"}) == {"copy": [_entry("read under lock")]}
        damaged.write_bytes(cut)

    # The command keeps reading while the owner's load repairs the file under that lock, merges the twins and then adds a word.
    vocabulary.set_bridge_owner(True)  # the autouse registry fixture puts the flag back
    command.send({"op": "follow", "until": "added last"})
    assert command.answer() == {"following": True}
    load_persona_vocabulary(damaged)
    assert registry_copy() == REPAIRED
    assert [r.outcome for r in vocabulary_file.add(damaged, [("added last", {"description": "her own words"})])] == ["used"]

    held = registry_copy()
    assert [e["name"] for e in held] == ["added_last", *(e["name"] for e in REPAIRED)]
    assert command.answer() == {"copy": held}


@pytest.mark.no_base_failure(reason="#794 asks for the missing two-process test of behaviour #803 already built; no product code changes with it")
def test_what_the_command_adds_after_the_repair_is_sound_and_changes_no_other_entry(damaged: Path, command: Command) -> None:
    """The command starts on the damaged file. A bridge then starts, repairs it at start-up, and is the only one that writes for the command."""
    persona_dir = damaged.parent
    command.ask({"op": "copy"})  # it now follows the damaged file
    bridge = BridgeServer(persona_dir, 0)
    bridge.start()
    try:
        state_file.write(
            persona_dir,
            state_file.BridgeState(
                persona=persona_dir.name,
                pid=os.getpid(),
                port=bridge.port,
                started_at=datetime.now(UTC).isoformat(),
                stopped_at=None,
                shutdown_clean=False,
                client_origin="tests",
            ),
        )
        repaired = json.loads(damaged.read_text(encoding="utf-8"))["emotions"]
        out = command.ask(
            {
                "op": "check",
                "items": [
                    ["New Word", {"description": "from the command", "decay_half_life_days": 4.0}],
                    ["Number As Text", {"decay_half_life_days": 1.0}],  # she has it: her entry stays
                    ["text half life", {"decay_half_life_days": "4"}],
                    ["negative half life", {"decay_half_life_days": -4.0}],
                    ["null description", {"description": None}],
                ],
            }
        )
        assert out["results"] == [
            ["New Word", "new_word", "used", True],
            ["Number As Text", "number as text", "used", False],
            ["text half life", None, "refused", False],
            ["negative half life", None, "refused", False],
            ["null description", None, "refused", False],
        ]
        added = _entry("new_word", "from the command", 4.0)
        assert json.loads(damaged.read_text(encoding="utf-8"))["emotions"] == [*repaired, added]
        expected = sorted([*REPAIRED, added], key=lambda e: e["name"])
        assert registry_copy() == expected
    finally:
        bridge.stop()
    # With the bridge gone the command reads the file itself again, and holds what the owner held.
    (persona_dir / state_file.STATE_FILENAME).unlink()
    assert command.ask({"op": "copy"}) == {"copy": expected}
