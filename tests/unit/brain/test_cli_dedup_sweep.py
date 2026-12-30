"""#502 (from #431): `nell dedup-sweep` reports an unreadable exemption set in one closing line, not a traceback.

This pins the part #502 names: the fail-closed error is caught, reported in one line, and the command exits non-zero.
What a terminal shows of the loader's own warnings (logged with exc_info) is #611: ``tests/cli/test_cli_logging.py``.
"""

from __future__ import annotations

import pytest

from brain.cli import main
from brain.memory.store import Memory, MemoryStore


@pytest.mark.parametrize(
    "unreadable",
    [
        pytest.param("soul_candidates.jsonl", marks=pytest.mark.no_base_failure(reason="already failed closed")),
        "pending_candidates.jsonl",
    ],
)
def test_dedup_sweep_exits_nonzero_with_one_line_when_exemptions_cannot_be_read(
    tmp_path, monkeypatch, capsys: pytest.CaptureFixture, unreadable: str
) -> None:
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    persona_dir = tmp_path / "personas" / "canary"
    persona_dir.mkdir(parents=True)
    store = MemoryStore(persona_dir / "memories.db")
    for _ in range(2):
        store.create(Memory.create_new(content="Bob fixed the gate.", memory_type="conversation", domain="us"))
    (persona_dir / unreadable).mkdir()  # that read fails, so the sweep fails closed

    exit_code = main(["dedup-sweep", "--persona", "canary"])

    err = capsys.readouterr().err
    assert exit_code != 0
    assert err.strip().splitlines()[-1].startswith("dedup-sweep stopped, nothing was deleted: "), err
    assert "SoulExemptionsUnavailableError" not in err  # not an uncaught traceback
    assert store.count(active_only=True) == 2
    store.close()
