import json
import sqlite3
from pathlib import Path

import pytest

from brain.migrator.companion_emergence import (
    CompanionEmergenceMigrateArgs,
    migrate_companion_emergence,
    preflight_companion_emergence,
)
from brain.migrator.install_swap import OutputRefused
from brain.migrator.report import format_report


def _make_v012_persona(root: Path, name: str = "canary") -> Path:
    """Build a minimal but valid v0.0.12-shaped persona dir."""
    persona_dir = root / name
    persona_dir.mkdir(parents=True)
    conn = sqlite3.connect(persona_dir / "memories.db")
    conn.execute("""CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT, importance INT,
                                            memory_type TEXT, domain TEXT, created_at TEXT,
                                            emotions TEXT, tags TEXT, active INT)""")
    conn.execute("INSERT INTO memories VALUES ('m1','hello',7,'fact','test','2026-01-01T00:00:00Z','{}','[]',1)")
    conn.commit()
    conn.close()
    for db_name, table in (("hebbian.db", "hebbian_edges"), ("crystallizations.db", "crystallizations")):
        conn = sqlite3.connect(persona_dir / db_name)
        conn.execute(f"CREATE TABLE {table} (id TEXT)")
        conn.commit()
        conn.close()
    (persona_dir / "persona_config.json").write_text(json.dumps({
        "persona_name": name, "user_name": "bob",
        "voice_template": "nell-example", "provider": "claude-cli", "model": "sonnet",
    }))
    return persona_dir


def test_preflight_happy_path(tmp_path):
    src = _make_v012_persona(tmp_path)
    result = preflight_companion_emergence(src)
    assert result["ok"] is True
    assert result["persona_name"] == "canary"
    assert result["imported_user_name"] == "bob"
    assert result["imported_voice_template"] == "nell-example"
    assert result["memory_count"] == 1
    assert result["crystallization_count"] == 0
    assert result["hebbian_edge_count"] == 0
    assert result["source_size_bytes"] > 0
    assert result["errors"] == []
    assert result["warnings"] == []


def test_preflight_missing_dir(tmp_path):
    r = preflight_companion_emergence(tmp_path / "nope")
    assert r["ok"] is False
    assert any(e["code"] == "input_missing" for e in r["errors"])


def test_preflight_not_a_dir(tmp_path):
    f = tmp_path / "thing.txt"
    f.write_text("x")
    r = preflight_companion_emergence(f)
    assert any(e["code"] == "input_not_dir" for e in r["errors"])


def test_preflight_no_memories_db(tmp_path):
    bad = tmp_path / "empty"
    bad.mkdir()
    r = preflight_companion_emergence(bad)
    assert any(e["code"] == "no_memories_db" for e in r["errors"])


def test_preflight_pointed_at_parent(tmp_path):
    _make_v012_persona(tmp_path, "canary")
    _make_v012_persona(tmp_path, "nell")
    r = preflight_companion_emergence(tmp_path)
    errs = [e for e in r["errors"] if e["code"] == "pointed_at_parent"]
    assert errs
    assert set(errs[0]["detail"]["suggested_subdirs"]) == {"canary", "nell"}


def test_preflight_missing_persona_config(tmp_path):
    src = _make_v012_persona(tmp_path)
    (src / "persona_config.json").unlink()
    r = preflight_companion_emergence(src)
    assert any(e["code"] == "no_persona_config" for e in r["errors"])


def test_preflight_bad_persona_config_json(tmp_path):
    src = _make_v012_persona(tmp_path)
    (src / "persona_config.json").write_text("not json {")
    r = preflight_companion_emergence(src)
    assert any(e["code"] == "bad_persona_config" for e in r["errors"])


def test_preflight_unusable_persona_config_is_the_domain_error_not_a_traceback(tmp_path):
    """C9: JsonFileError is translated to bad_persona_config for every unusable shape: invalid UTF-8 and valid
    JSON that is not an object used to propagate (UnicodeDecodeError, AttributeError); they are now reported."""
    for i, payload in enumerate((b"\xff\xfe{", b"[1, 2]", b"")):
        src = _make_v012_persona(tmp_path / str(i))
        (src / "persona_config.json").write_bytes(payload)
        r = preflight_companion_emergence(src)
        assert any(e["code"] == "bad_persona_config" for e in r["errors"]), payload


def test_migrate_copies_dir_and_writes_app_config(tmp_path, monkeypatch):
    src = _make_v012_persona(tmp_path / "src", name="canary")
    kindled_home = tmp_path / "home"
    monkeypatch.setenv("KINDLED_HOME", str(kindled_home))

    args = CompanionEmergenceMigrateArgs(
        input_dir=src, install_as="canary", force=False,
    )
    report = migrate_companion_emergence(args)

    target = kindled_home / "personas" / "canary"
    assert target.is_dir()
    assert (target / "memories.db").is_file()
    assert (target / "persona_config.json").is_file()
    assert (target / "source-manifest.json").is_file()

    app_cfg = json.loads((kindled_home / "app_config.json").read_text())
    assert app_cfg["selected_persona"] == "canary"

    assert report.memories_migrated == 1
    assert report.bytes_copied > 0
    assert report.source_kind == "companion-emergence"
    # it is installed: nothing is left to install
    text = format_report(report)
    assert "Start it:\n       relaunch Companion Emergence\n" in text and "install as a persona" not in text


def test_migrate_refuses_without_force_on_existing_target(tmp_path, monkeypatch):
    src = _make_v012_persona(tmp_path / "src", name="canary")
    kindled_home = tmp_path / "home"
    monkeypatch.setenv("KINDLED_HOME", str(kindled_home))
    (kindled_home / "personas" / "canary").mkdir(parents=True)

    with pytest.raises(OutputRefused, match="already exists"):
        migrate_companion_emergence(CompanionEmergenceMigrateArgs(
            input_dir=src, install_as="canary", force=False,
        ))


def test_migrate_force_backs_up_then_replaces(tmp_path, monkeypatch):
    src = _make_v012_persona(tmp_path / "src", name="canary")
    kindled_home = tmp_path / "home"
    monkeypatch.setenv("KINDLED_HOME", str(kindled_home))
    target = kindled_home / "personas" / "canary"
    target.mkdir(parents=True)
    (target / "marker.txt").write_text("old")

    migrate_companion_emergence(CompanionEmergenceMigrateArgs(
        input_dir=src, install_as="canary", force=True,
    ))

    assert (target / "memories.db").is_file()
    assert not (target / "marker.txt").exists()
    backups = list(target.parent.glob("canary.backup-*"))
    assert len(backups) == 1
    assert (backups[0] / "marker.txt").read_text() == "old"
