"""#461: `run_recovery` must not rewrite source-manifest.json as empty after a read it could not do.

The manifest was read with the fall-back-to-empty policy and then written back with the recovery keys, so a transient I/O fault or a
damaged file replaced the manifest's real contents with `{}`. The read now heals (a damaged file is reset or a valid backup is restored; it is kept aside under `damaged_files/<stamp>/` only once this read
passes the persona folder, #838) and raises on an I/O fault, and it happens BEFORE the backup and
the memory restores, so an unreadable manifest aborts recovery before the persona is changed.

Synthetic names only.
"""

from __future__ import annotations

import builtins
import io
import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from brain import dev_constants
from brain.health.json_io import JsonFileError
from brain.memory.hebbian import HebbianMatrix
from brain.memory.store import Memory, MemoryStore
from brain.recovery.engine import preflight_recovery, run_recovery
from tests.home_support import home_is_tmp_path  # noqa: F401  (a fixture, used by name)

pytestmark = pytest.mark.usefixtures("home_is_tmp_path")  # a heal applies 5.1's root order: the test's files are under the data home

_RECOVERY_KEYS = {"migrated_at_utc", "lived_age_hours_at_migration", "recovered_at"}


def _persona(tmp_path):
    p = tmp_path / "Canary"
    p.mkdir()
    s = MemoryStore(p / "memories.db")
    s.create(Memory(id="S", content="survivor", memory_type="conversation", domain="us",
                    created_at=datetime(2026, 4, 1, tzinfo=UTC), importance=10.0))
    s.close()
    return p


def _source(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    s = MemoryStore(src / "memories.db")
    for mid, content in (("S", "survivor"), ("V", "the linked memory")):
        s.create(Memory(id=mid, content=content, memory_type="conversation", domain="us",
                        created_at=datetime(2026, 4, 1, tzinfo=UTC)))
    s.close()
    h = HebbianMatrix(src / "hebbian.db")
    h.strengthen("S", "V", 0.6)
    h.close()
    return src


def _count(p) -> int:
    s = MemoryStore(p / "memories.db")
    try:
        return s.count(active_only=False)
    finally:
        s.close()


def _corrupt_copies(p):
    """The bytes of every damaged copy the heal left: beside the manifest (the old naming) or under damaged_files/."""
    found = [*p.glob("source-manifest.json.corrupt-*"), *(p / "damaged_files").glob("*/source-manifest.json")]
    return [c.read_bytes() for c in sorted(found)]


@pytest.mark.parametrize("call", [lambda p: run_recovery(p, source_dir=None, dry_run=True),
                                  lambda p: preflight_recovery(p, source_dir=None)], ids=["dry-run", "preflight"])
def test_a_look_at_what_recovery_would_do_notes_no_unreadable_file(tmp_path, call):
    p = _persona(tmp_path)
    (p / "forgotten_memories.jsonl").write_bytes(b"{}\n")
    real = builtins.open

    def locked(file, *args, **kwargs):
        if not isinstance(file, int) and Path(file).name == "forgotten_memories.jsonl":
            raise PermissionError(13, "locked", str(file))
        return real(file, *args, **kwargs)

    with patch.object(builtins, "open", locked), patch.object(io, "open", locked), pytest.raises(OSError):
        call(p)

    assert not (p / dev_constants.QUESTION_NOTICE_FILENAME).exists()


def test_an_unreadable_manifest_aborts_recovery_before_anything_changes(tmp_path):
    # C461-a: an I/O fault (a directory where the manifest should be).
    p, src = _persona(tmp_path), _source(tmp_path)
    (p / "source-manifest.json").mkdir()

    with pytest.raises(JsonFileError) as excinfo:
        run_recovery(p, source_dir=src, dry_run=False)

    assert excinfo.value.kind == "io"
    assert not list(p.glob("recover-backup-*"))
    assert _count(p) == 1  # V was not restored
    assert (p / "source-manifest.json").is_dir()


def test_a_malformed_manifest_is_kept_aside_and_recovery_completes(tmp_path):
    # C461-b
    p, src = _persona(tmp_path), _source(tmp_path)
    (p / "source-manifest.json").write_bytes(b'{"a": ')

    report = run_recovery(p, source_dir=src, dry_run=False)

    assert report.memories_restored_full == 1
    assert _corrupt_copies(p) == [b'{"a": ']
    live = json.loads((p / "source-manifest.json").read_text())
    assert _RECOVERY_KEYS <= set(live)


def test_a_manifest_of_the_wrong_shape_is_kept_aside_too(tmp_path):
    # C461-c
    p, src = _persona(tmp_path), _source(tmp_path)
    (p / "source-manifest.json").write_text("[1, 2]")

    run_recovery(p, source_dir=src, dry_run=False)

    assert _corrupt_copies(p) == [b"[1, 2]"]
    assert _RECOVERY_KEYS <= set(json.loads((p / "source-manifest.json").read_text()))


def test_a_malformed_manifest_with_a_valid_backup_is_restored_from_it(tmp_path):
    # C461-d
    p, src = _persona(tmp_path), _source(tmp_path)
    (p / "source-manifest.json").write_bytes(b'{"a": ')
    (p / "source-manifest.json.bak1").write_text(json.dumps({"keep": "me", "migrated_at_utc": "2026-05-01T00:00:00Z"}))

    run_recovery(p, source_dir=src, dry_run=False)

    live = json.loads((p / "source-manifest.json").read_text())
    assert live["keep"] == "me" and _RECOVERY_KEYS <= set(live)
    assert _corrupt_copies(p) == [b'{"a": ']


def test_a_healthy_manifest_keeps_its_other_keys(tmp_path):
    # C461-e PIN
    p, src = _persona(tmp_path), _source(tmp_path)
    (p / "source-manifest.json").write_text(json.dumps({"keep": "me"}))

    run_recovery(p, source_dir=src, dry_run=False)

    live = json.loads((p / "source-manifest.json").read_text())
    assert live["keep"] == "me" and _RECOVERY_KEYS <= set(live) and not _corrupt_copies(p)


def test_an_absent_manifest_is_created(tmp_path):
    # C461-e PIN
    p, src = _persona(tmp_path), _source(tmp_path)

    run_recovery(p, source_dir=src, dry_run=False)

    assert _RECOVERY_KEYS <= set(json.loads((p / "source-manifest.json").read_text()))


def test_a_dry_run_does_not_touch_a_malformed_manifest(tmp_path):
    # C461-e PIN: the read happens after the dry-run early return.
    p, src = _persona(tmp_path), _source(tmp_path)
    (p / "source-manifest.json").write_bytes(b'{"a": ')
    before = sorted(x.name for x in p.iterdir())

    run_recovery(p, source_dir=src, dry_run=True)

    assert sorted(x.name for x in p.iterdir()) == before
    assert (p / "source-manifest.json").read_bytes() == b'{"a": '


def test_the_manifest_keeps_the_shared_chain_across_recoveries_and_no_second_copy(tmp_path):
    # #838 step 11 (spec 7.2): the live record is rewritten with its chain, so `.bak1` holds the record from before the last
    # recovery; the first write makes no backup; the chain never passes its length; there is no sibling copy of the record (A-15).
    from brain import dev_constants

    n = dev_constants.BACKUP_COPIES
    p, src = _persona(tmp_path), _source(tmp_path)
    manifest = p / "source-manifest.json"
    history: list[bytes] = []
    for _ in range(n + 2):
        run_recovery(p, source_dir=src, dry_run=False)
        history.append(manifest.read_bytes())
        for i, expected in enumerate(history[:-1][::-1][:n], 1):
            assert (p / f"source-manifest.json.bak{i}").read_bytes() == expected
        assert not (p / f"source-manifest.json.bak{min(len(history), n + 1)}").exists()
    token = json.loads(history[-1])["migrated_at_utc"].encode()
    own = {"source-manifest.json", "source-manifest.json.heal.lock", *(f"source-manifest.json.bak{i}" for i in range(1, n + 2))}
    for f in p.iterdir():
        if f.is_file() and f.name not in own:
            assert token not in f.read_bytes(), f.name
