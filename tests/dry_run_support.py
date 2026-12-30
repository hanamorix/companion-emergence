"""Shared setup for the `--dry-run` tests of #838 (S99): a synthetic persona "Bob" whose every JSON file a dry run can read exists
with a valid `.bak1`, a way to damage a main file, and the folder listing the "nothing changed" checks compare.

Synthetic data only (persona Bob, made-up words); no real persona folder is read or written.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

DAMAGED_BYTES = b"{ this is not json"

_BRAIN_ENGINES = Path(__file__).resolve().parents[1] / "brain" / "engines"


def folder_listing(root: Path, *, dir_times: bool = False) -> list[tuple[str, int, bytes | None, int | None]]:
    """Every name under ``root`` with, for a file, its size, bytes and ``st_mtime_ns``: two equal listings mean nothing was added,
    removed or changed (a directory is listed by name only; with ``dir_times`` also by its ``st_mtime_ns``, ``root`` itself
    included, so a file made and removed again shows). Names are spelled with ``/`` on every OS."""
    out: list[tuple[str, int, bytes | None, int | None]] = []
    for p in sorted([root, *root.rglob("*")] if dir_times else root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_dir():
            out.append((rel, -1, None, p.stat().st_mtime_ns if dir_times else None))
        else:
            st = p.stat()
            out.append((rel, st.st_size, p.read_bytes(), st.st_mtime_ns))
    return out


def _valid_files(now: datetime, name: str) -> dict[str, object]:
    stamp = (now - timedelta(days=2)).isoformat().replace("+00:00", "Z")
    growth_due = (now - timedelta(days=30)).isoformat().replace("+00:00", "Z")  # the heartbeat's growth tick (weekly) is due
    return {
        "persona_config.json": {"provider": "fake", "searcher": "noop", "user_name": "Bob"},
        "heartbeat_config.json": {"dream_every_hours": 24.0},
        "user_preferences.json": {"dream_every_hours": 12.0},
        "heartbeat_state.json": {
            "last_tick_at": stamp,
            "last_dream_at": stamp,
            "last_research_at": stamp,
            "last_growth_at": growth_due,
            "tick_count": 3,
            "last_trigger": "manual",
        },
        "interests.json": json.loads((_BRAIN_ENGINES / "default_interests.json").read_text(encoding="utf-8")),
        "reflex_arcs.json": json.loads((_BRAIN_ENGINES / "default_reflex_arcs.json").read_text(encoding="utf-8")),
        "reflex_log.json": {"version": 1, "fires": []},
        "research_log.json": {"version": 1, "fires": []},
        "emotion_vocabulary.json": {"version": 1, "emotions": []},
        # a stopped bridge's record (no port: a lookup finds the bridge unreachable and reads her vocabulary file instead)
        "bridge.json": {
            "persona": name,
            "pid": None,
            "port": None,
            "started_at": "2026-12-01T00:00:00Z",
            "stopped_at": "2026-12-01T01:00:00Z",
            "shutdown_clean": True,
            "client_origin": "cli",
        },
        "extraction_chunked_since.json": {"sessions": {}},
    }


def build_persona(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str = "bob", *, switched: bool = True) -> Path:
    """A persona (switched over unless ``switched`` is False) with every file above present (a valid ``.bak1`` beside each), a
    memory database, a hebbian database and a soul database."""
    from brain.emotion.engine import ensure_engine_ready
    from brain.memory.hebbian import HebbianMatrix
    from brain.memory.store import Memory, MemoryStore
    from brain.paths import get_persona_dir
    from brain.soul.store import SoulStore

    root = tmp_path / "home"
    root.mkdir()
    monkeypatch.setenv("KINDLED_HOME", str(root))
    persona = get_persona_dir(name)
    persona.mkdir(parents=True)
    store = MemoryStore(db_path=persona / "memories.db")
    seed = Memory.create_new(content="Bob talked about the garden", memory_type="conversation", domain="us", emotions={"love": 6.0})
    seed.importance = 8.0
    store.create(seed)
    store.close()
    HebbianMatrix(db_path=persona / "hebbian.db").close()
    SoulStore(str(persona / "crystallizations.db")).close()
    for file_name, content in _valid_files(datetime.now(UTC), name).items():
        path = persona / file_name
        path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
        shutil.copy2(path, path.with_name(path.name + ".bak1"))
    if switched:
        ensure_engine_ready(persona)  # a dry run cannot do the switch-over (it writes nothing)
    return persona


def damage(path: Path) -> bytes:
    """Overwrite ``path`` with bytes that are not JSON (its ``.bak1`` stays valid); the bytes written."""
    path.write_bytes(DAMAGED_BYTES)
    return DAMAGED_BYTES


def bad_error_text(path: Path) -> None:
    """Damage a database so that SQLite's own error text is not UTF-8: one table's name and SQL in the schema made garbage."""
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA writable_schema = ON")
        conn.execute(
            "UPDATE sqlite_master SET name = CAST(x'ff' AS TEXT), tbl_name = CAST(x'ff' AS TEXT), sql = 'CREATE nonsense' "
            "WHERE rowid = (SELECT min(rowid) FROM sqlite_master WHERE type = 'table')"
        )
        conn.commit()


def damage_all(persona: Path) -> list[str]:
    """Damage the main of every JSON file `build_persona` made; their names."""
    names = sorted(p.name for p in persona.glob("*.json") if (persona / (p.name + ".bak1")).exists())
    for n in names:
        damage(persona / n)
    return names
