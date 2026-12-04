"""#847 C20: bridge start records a protected file's identity, off the event loop (S19)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from fastapi.testclient import TestClient


def _fkeys(p: Path) -> set[str]:
    a = os.path.abspath(p)
    return {
        "file:" + os.path.normcase(a),
        "file:" + os.path.normcase(os.path.join(os.path.realpath(os.path.dirname(a)), os.path.basename(a))),
    }


def test_bridge_start_remembers_a_protected_files_identity_in_a_worker_thread(persona_dir: Path, tmp_path: Path, monkeypatch):
    from brain.bridge import server
    from brain.paths import get_home

    home = tmp_path / "home"
    home.mkdir()
    netrc = home / ".netrc"
    netrc.write_text("machine x", encoding="utf-8")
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
    st = os.stat(netrc)
    assert all(data.get(k) == [[st.st_dev, st.st_ino]] for k in _fkeys(netrc)), data
    assert on_loop == [False]
