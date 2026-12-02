"""#704 C11: bridge start remembers both file guards' protected folders, off the event loop (S5, S19, S20)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from fastapi.testclient import TestClient


def _keys(p: Path) -> set[str]:
    return {os.path.normcase(os.path.abspath(p)), os.path.normcase(os.path.realpath(p))}


def test_bridge_start_remembers_both_guards_folders_in_a_worker_thread(persona_dir: Path, tmp_path: Path, monkeypatch):
    from brain.bridge import server
    from brain.paths import get_home

    home = tmp_path / "home"
    for d in (home / ".ssh", home / ".docker"):  # ~/.ssh is on both lists; ~/.docker on the read guard's only
        d.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    on_loop: list[bool] = []
    real = server._remember_protected

    def spy(pd):
        try:  # a worker thread from asyncio.to_thread has no running loop; the lifespan's own thread does
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return real(pd)

    monkeypatch.setattr(server, "_remember_protected", spy)
    with TestClient(server.build_app(persona_dir=persona_dir, client_origin="tests")):
        pass
    data = json.loads((get_home() / "files" / "protected_identities.json").read_text(encoding="utf-8"))
    assert _keys(home / ".ssh") <= set(data) and _keys(home / ".docker") <= set(data)
    assert on_loop == [False]
