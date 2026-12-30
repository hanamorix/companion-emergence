"""#838 spec 7.1 and 3.8 (S78): the emotion state's save over a damaged current file.

With a usable backup the damaged file is set aside like any other; with every copy unreadable nothing is kept aside and it
moves into the backup slots. "Usable" is the state reader's own rule. Synthetic personas only.
"""

from __future__ import annotations

from datetime import date

import pytest

from brain import dev_constants
from brain.emotion import engine_files
from tests.unit.brain.emotion._engine_support import local_noon, make_persona, save, simple_state


@pytest.mark.parametrize(
    "backups, set_aside",
    [
        (["good", "good", "good"], True),
        (["cut", "good", "cut"], True),
        (["cut", "cut", "cut"], False),
        (["wrong-schema", "wrong-schema", "wrong-schema"], False),
    ],
    ids=["good-backups", "one-good-backup", "none-readable", "none-the-reader-accepts"],
)
def test_the_damaged_state_is_kept_only_when_a_backup_is_usable(tmp_path, backups, set_aside):
    persona = make_persona(tmp_path / "bob")
    state = simple_state(saved_at=local_noon(date(2026, 3, 2)), day="2026-03-02")
    for _ in range(4):
        save(persona, state)
    path = engine_files.state_path(persona)
    for i, what in enumerate(backups, start=1):
        if what != "good":
            path.with_name(f"{path.name}.bak{i}").write_bytes(b"{cut" if what == "cut" else b"{}")
    before = path.with_name(f"{path.name}.bak1").read_bytes()
    path.write_bytes(b"\x00 not json")

    save(persona, state)

    kept = [p for p in (persona / dev_constants.DAMAGED_FILES_DIRNAME).rglob("*") if p.is_file()]
    assert [p.read_bytes() for p in kept] == ([b"\x00 not json"] if set_aside else [])
    assert path.with_name(f"{path.name}.bak1").read_bytes() == (before if set_aside else b"\x00 not json")
    assert engine_files.read_state(persona).source == "main"
