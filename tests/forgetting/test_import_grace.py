import json
from datetime import UTC, datetime, timedelta

import pytest

from brain.forgetting import run_pass
from brain.memory.store import Memory, MemoryStore
from tests.unit.brain.bridge.test_central_cadence import _persona, _real_jobs


class _Bus:
    def publish(self, e):
        pass


def test_migrated_memory_within_grace_is_exempt(tmp_path):
    # install has accrued 10 lived-h; migrated at 5 lived-h → 5 elapsed < 168.
    (tmp_path / "felt_time_state.json").write_text(json.dumps({"lived_age_hours": 10.0}))
    (tmp_path / "source-manifest.json").write_text(json.dumps({
        "migrated_at_utc": datetime(2026, 5, 1, tzinfo=UTC).isoformat().replace("+00:00", "Z"),
        "lived_age_hours_at_migration": 5.0,
    }))
    store = MemoryStore(tmp_path / "memories.db")
    # ancient, zero-salience, created BEFORE migration → would normally fade
    store.create(Memory(id="V", content="victim", memory_type="conversation",
                        domain="us", created_at=datetime(2026, 4, 1, tzinfo=UTC),
                        importance=0.0))
    store.close()

    summary = run_pass(tmp_path, event_bus=_Bus())

    store = MemoryStore(tmp_path / "memories.db")
    mem = store.get("V")
    store.close()
    assert mem is not None
    assert mem.state == "active"        # exempt — not faded
    assert summary["exempt"] >= 1


def test_post_migration_memory_not_grace_exempt_and_fades(tmp_path):
    # Same setup, but memory created AFTER migration → grace does not apply.
    (tmp_path / "felt_time_state.json").write_text(json.dumps({"lived_age_hours": 10.0}))
    now = datetime.now(UTC)
    (tmp_path / "source-manifest.json").write_text(json.dumps({
        "migrated_at_utc": (now - timedelta(days=90)).isoformat().replace("+00:00", "Z"),
        "lived_age_hours_at_migration": 5.0,
    }))
    store = MemoryStore(tmp_path / "memories.db")
    store.create(Memory(id="N", content="native", memory_type="conversation",
                        domain="us", created_at=now - timedelta(days=40),
                        importance=0.0))
    store.close()

    run_pass(tmp_path, event_bus=_Bus())

    store = MemoryStore(tmp_path / "memories.db")
    mem = store.get("N")
    store.close()
    # native zero-salience memory is NOT import-exempt → fades to 'fading'
    assert mem.state == "fading"


@pytest.mark.parametrize(("backup", "state"), [(True, "active"), (False, "fading")], ids=["backup", "no-backup"])
def test_maintenance_takes_an_unreadable_import_record_from_its_backup(tmp_path, caplog, backup, state):
    persona = _persona(tmp_path)
    (persona / "felt_time_state.json").write_text('{"lived_age_hours": 10.0}')
    (persona / "source-manifest.json").mkdir()  # a read of a directory is an I/O fault on every OS
    if backup:
        (persona / "source-manifest.json.bak1").write_text('{"migrated_at_utc": "2026-05-01T00:00:00Z"}')
    store = MemoryStore(persona / "memories.db")
    old = datetime(2026, 4, 1, tzinfo=UTC)
    store.create(Memory(id="V", content="victim", memory_type="conversation", domain="us", created_at=old, importance=0.0))
    store.close()

    {job.name: job for job in _real_jobs(persona)}["maintenance"].run()

    store = MemoryStore(persona / "memories.db")
    assert store.get("V").state == state
    assert "forgetting pass raised" not in caplog.text  # the job swallows it, and "active" would then pass
    store.close()
