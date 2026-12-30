"""Where the one-time updates step of a folder is called (#594): the six commands and the brain's two starts."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain import cli as brain_cli
from brain import folder_updates
from brain.bridge import daemon, state_file
from brain.health import damage_note
from brain.paths import get_persona_dir


def _lock_is_free(persona: Path) -> bool:
    fd = daemon.acquire_lock(persona)
    if fd is not None:
        daemon.release_lock(persona, fd)
    return fd is not None


@pytest.fixture
def persona(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    get_persona_dir("nell").mkdir(parents=True)
    return get_persona_dir("nell")


def _recorder(monkeypatch, persona: Path, seen: list, target: object, name: str, label: str, answer: object = None) -> None:
    """Replace ``target.name``: note the call and whether the start lock was free then."""

    def stub(*args: object, **kwargs: object) -> object:
        seen.append((label, _lock_is_free(persona)))
        return answer

    monkeypatch.setattr(target, name, stub)


@pytest.mark.parametrize(
    "argv",
    [["dream"], ["heartbeat"], ["reflex"], ["research"], ["soul", "review"], ["chat", "--no-bridge", "hello"]],
    ids=["dream", "heartbeat", "reflex", "research", "soul-review", "chat"],
)
def test_a_command_updates_the_folder_before_it_reads_it(persona, monkeypatch, capsys, argv) -> None:
    seen: list[tuple[str, bool]] = []
    _recorder(monkeypatch, persona, seen, folder_updates, "run_due_updates", "updates")
    # Provider routing is each command's first read of the folder; the command ends there.
    monkeypatch.setattr(brain_cli, "_resolve_routing", lambda *a: seen.append(("read", _lock_is_free(persona))) or sys.exit(0))

    def run(*extra: str) -> tuple[object, list]:
        seen.clear()
        try:
            code = brain_cli.main([*argv, "--persona", "nell", *extra])
        except SystemExit as ended:
            code = ended.code
        return code, list(seen)

    assert run() == (0, [("updates", False), ("read", True)])
    if argv[0] != "chat":
        assert run("--dry-run") == (0, [("read", True)])
    fd = daemon.acquire_lock(persona)
    try:
        assert run() == (2, [])
    finally:
        daemon.release_lock(persona, fd)
    assert "Try again when it has finished." in capsys.readouterr().err
    monkeypatch.setattr(state_file, "is_running", lambda persona_dir: True)
    assert run() == (0, [("read", True)])


def test_no_update_runs_on_a_folder_with_a_damage_note(persona, monkeypatch) -> None:
    seen: list[tuple[str, bool]] = []
    _recorder(monkeypatch, persona, seen, folder_updates, "run_due_updates", "updates")
    damage_note.write_note(persona, ["memories.db"], "test")

    assert daemon.run_update_step(persona) is None  # the command goes on, to the refused open
    daemon._run_folder_updates(persona)  # as a start calls it
    assert seen == []


def test_both_starts_update_under_the_lock(persona, monkeypatch) -> None:
    seen: list[tuple[str, bool]] = []
    _recorder(monkeypatch, persona, seen, folder_updates, "run_due_updates", "updates")
    _recorder(monkeypatch, persona, seen, daemon, "_rebuild_needed", "need", False)
    _recorder(monkeypatch, persona, seen, daemon, "spawn_detached", "spawn", 1)
    _recorder(monkeypatch, persona, seen, daemon, "_await_readiness", "ready", 0)
    _recorder(monkeypatch, persona, seen, daemon, "_service_installed", "service", False)
    _recorder(monkeypatch, persona, seen, __import__("brain.bridge.runner").bridge.runner, "run_bridge_foreground", "bridge", 0)
    args = SimpleNamespace(persona="nell", idle_shutdown=0, client_origin="cli")

    assert daemon.cmd_start(args) == 0
    # The first "need" is the start's own check before the lock.
    assert seen == [("need", True), ("updates", False), ("service", True), ("spawn", True), ("ready", True)]
    seen.clear()
    assert daemon.cmd_run(args) == 0
    assert seen == [("updates", False), ("need", False), ("bridge", False)]
