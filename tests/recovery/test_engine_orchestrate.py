import hashlib
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pytest

from brain.health.anomaly import BrainIntegrityError
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import Memory, MemoryStore
from brain.recovery.engine import preflight_recovery, run_recovery
from brain.utils import sqlite_open


def _persona_with_dangling(tmp_path):
    p = tmp_path / "Canary"
    p.mkdir()
    s = MemoryStore(p / "memories.db")
    s.create(Memory(id="S", content="survivor", memory_type="conversation",
                    domain="us", created_at=datetime(2026, 4, 1, tzinfo=UTC), importance=10.0))
    s.close()
    h = HebbianMatrix(p / "hebbian.db")
    h.strengthen("S", "V", 0.6)  # dangling
    h.close()
    (p / "source-manifest.json").write_text(
        '{"migrated_at_utc":"2026-05-01T00:00:00Z","lived_age_hours_at_migration":5.0}')
    return p


def _source_with_v(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    s = MemoryStore(src / "memories.db")
    s.create(Memory(id="S", content="survivor", memory_type="conversation",
                    domain="us", created_at=datetime(2026, 4, 1, tzinfo=UTC)))
    s.create(Memory(id="V", content="the linked memory", memory_type="conversation",
                    domain="us", created_at=datetime(2026, 4, 1, tzinfo=UTC)))
    s.close()
    h = HebbianMatrix(src / "hebbian.db")
    h.strengthen("S", "V", 0.6)
    h.close()
    return src


def test_source_equals_target_refused(tmp_path):
    p = _persona_with_dangling(tmp_path)
    with pytest.raises(ValueError):
        run_recovery(p, source_dir=p, dry_run=False)


def test_real_run_restores_links_and_preserves_source(tmp_path):
    p = _persona_with_dangling(tmp_path)
    src = _source_with_v(tmp_path)
    src_before = hashlib.sha256((src / "memories.db").read_bytes()).hexdigest()

    report = run_recovery(p, source_dir=src, dry_run=False)

    s = MemoryStore(p / "memories.db")
    v = s.get("V")
    assert v is not None and v.content == "the linked memory"
    s.close()
    h = HebbianMatrix(p / "hebbian.db")
    assert "V" in {nid for nid, _ in h.neighbors("S")}      # link followable again
    h.close()
    assert report.backup_path is not None
    assert report.memories_restored_full == 1
    assert hashlib.sha256((src / "memories.db").read_bytes()).hexdigest() == src_before


def test_recover_backup_includes_emotion_vocabulary(tmp_path):
    """The recover backup must preserve emotion_vocabulary.json, not just
    memories.db + hebbian.db. Omitting it is how `nell recover` silently dropped
    a persona's grown vocabulary (root cause of the warmth/crystallization bug)."""
    p =_persona_with_dangling(tmp_path)
    src = _source_with_v(tmp_path)
    (p / "emotion_vocabulary.json").write_text(
        '{"version": 1, "emotions": [{"name": "warmth", "description": "x", '
        '"category": "persona_extension", "decay_half_life_days": 45.0, '
        '"intensity_clamp": 10.0}]}'
    )

    report = run_recovery(p, source_dir=src, dry_run=False)

    backup = Path(report.backup_path)
    assert (backup / "emotion_vocabulary.json").is_file()


def test_dry_run_changes_nothing(tmp_path):
    p = _persona_with_dangling(tmp_path)
    src = _source_with_v(tmp_path)
    before = hashlib.sha256((p / "memories.db").read_bytes()).hexdigest()
    report = run_recovery(p, source_dir=src, dry_run=True)
    after = hashlib.sha256((p / "memories.db").read_bytes()).hexdigest()
    assert before == after
    assert report.memories_restored_full == 1
    assert report.dry_run is True


def test_the_safety_copy_holds_what_is_still_in_the_write_ahead_log(tmp_path):
    """#838 spec 8.10: the shared copy, not a byte copy of the main file."""
    p = _persona_with_dangling(tmp_path)
    with closing(sqlite3.connect(p / "hebbian.db")) as holder:
        holder.execute("PRAGMA wal_autocheckpoint = 0")
        holder.execute("UPDATE hebbian_edges SET weight = 0.9")
        holder.commit()

        report = run_recovery(p, source_dir=_source_with_v(tmp_path), dry_run=False)

    with closing(sqlite3.connect(Path(report.backup_path) / "hebbian.db")) as copy:
        assert copy.execute("SELECT weight FROM hebbian_edges").fetchall() == [(0.9,)]


@pytest.mark.parametrize("damage", ["not-a-database", "fails-its-check", "emptied"])
def test_a_links_file_that_cannot_be_used_stops_the_recovery_with_nothing_restored(tmp_path, monkeypatch, damage):
    p = _persona_with_dangling(tmp_path)
    src = _source_with_v(tmp_path)
    links = p / "hebbian.db"
    error = sqlite3.DatabaseError
    if damage == "not-a-database":
        links.write_bytes(b"not a database " * 400)
    elif damage == "emptied":
        links.with_name("hebbian.db.bak1").write_bytes(links.read_bytes())
        links.write_bytes(b"")
        error = BrainIntegrityError
    else:
        real = sqlite_open.check_integrity

        def check(conn, db_path, **kwargs):
            if Path(db_path).name == "hebbian.db":
                raise BrainIntegrityError(str(db_path), "Tree 2 page 2: database disk image is malformed")
            real(conn, db_path, **kwargs)

        monkeypatch.setattr(sqlite_open, "check_integrity", check)
        error = BrainIntegrityError

    with pytest.raises(error, match="hebbian.db"):
        run_recovery(p, source_dir=src, dry_run=False)

    with closing(sqlite3.connect(p / "memories.db")) as conn:
        assert conn.execute("SELECT id FROM memories").fetchall() == [("S",)]
    (backup,) = p.glob("recover-backup-*")
    assert (backup / "memories.db").is_file()


def test_preflight_is_pure_read(tmp_path):
    p = _persona_with_dangling(tmp_path)
    src = _source_with_v(tmp_path)
    before = hashlib.sha256((p / "memories.db").read_bytes()).hexdigest()
    info = preflight_recovery(p, source_dir=src)
    after = hashlib.sha256((p / "memories.db").read_bytes()).hexdigest()
    assert before == after
    assert info["missing"] == 1
