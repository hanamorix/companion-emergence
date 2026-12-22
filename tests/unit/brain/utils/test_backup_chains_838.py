"""#838 step 11 (spec 7.2 to 7.4): the writers that gain the shared ``.bak1..N`` chain, and the bytes writer's pass-through.

A chain holds the versions before the latest write, never the latest write (spec 7.1): after ``k`` writes the live file holds
write ``k``, ``.bak1`` holds write ``k - 1`` and so on for ``BACKUP_COPIES`` backups, and a file written once has none.
``assert_chain`` states that for the whole history of a file, so one call after every write also proves the first write makes
no backup and the chain never grows past its length. The length is read from ``dev_constants.BACKUP_COPIES`` here, never typed.

Every site is driven through its own production function and the real write happens; ``migrator/cli._run_migrate_locked``
writes its interests file once into an always-empty work folder, so for it only the argument can be seen (its test says so).
Synthetic persona "Nell", user "Bob"; no real persona is read.
"""

from __future__ import annotations

import errno
import gzip
import json
import os
import stat
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

import brain.utils.atomic_write as aw
from brain import dev_constants
from brain.utils.atomic_write import save_bytes_atomic, save_with_backup_text

N = dev_constants.BACKUP_COPIES
POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")


def _bak(path: Path, i: int) -> Path:
    return path.with_name(f"{path.name}.bak{i}")


def assert_chain(path: Path, history: list[bytes], *, count: int = N) -> None:
    """``history`` is every version written so far, oldest first: the live file is the last, the backups the ones before it."""
    assert path.read_bytes() == history[-1]
    prior = history[:-1][::-1][:count]
    for i, expected in enumerate(prior, 1):
        assert _bak(path, i).read_bytes() == expected, f".bak{i}"
    assert not _bak(path, len(prior) + 1).exists(), "the chain is longer than its length (or a first write made a backup)"


def drive(path: Path, write, *, writes: int = N + 2, count: int = N) -> list[bytes]:
    """Call ``write(i)`` ``writes`` times (each must change ``path``); check the whole chain after every write."""
    history: list[bytes] = []
    for i in range(writes):
        write(i)
        history.append(path.read_bytes())
        assert_chain(path, history, count=count)
    return history


def assert_no_sibling(folder: Path, record: str, token: str) -> None:
    """A-15: the import record has no second copy: no file but the record, its chain and its sidecar holds its bytes."""
    own = {record, f"{record}.heal.lock", *(f"{record}.bak{i}" for i in range(1, N + 2))}
    for f in folder.iterdir():
        if f.is_file() and f.name not in own:
            assert token.encode() not in f.read_bytes(), f"{f.name} holds a second copy of {record}"


# --- the bytes writer's pass-through (spec 7.3) -----------------------------------------------------------------------


@pytest.mark.parametrize("count", [1, 2, 3], ids=["k1", "k2", "k3"])
def test_c1_the_bytes_writer_rotates_its_chain_like_the_text_writer(tmp_path: Path, count: int) -> None:
    p = tmp_path / "a.bin"
    drive(p, lambda i: save_bytes_atomic(p, f"v{i}".encode(), keep_backups=True, backup_count=count), writes=count + 2, count=count)


def test_c1_the_default_call_makes_no_backup_and_leaves_an_existing_chain_alone(tmp_path: Path) -> None:
    p = tmp_path / "a.bin"
    drive(p, lambda i: save_bytes_atomic(p, f"v{i}".encode(), keep_backups=True))
    chain = {i: _bak(p, i).read_bytes() for i in range(1, N + 1)}
    save_bytes_atomic(p, b"plain")
    assert p.read_bytes() == b"plain"
    assert {i: _bak(p, i).read_bytes() for i in range(1, N + 1)} == chain
    assert not _bak(p, N + 1).exists()
    fresh = tmp_path / "b.bin"
    save_bytes_atomic(fresh, b"one")
    save_bytes_atomic(fresh, b"two")
    assert not _bak(fresh, 1).exists()


def test_c1_the_bytes_chain_equals_the_text_chain_for_the_same_payloads(tmp_path: Path) -> None:
    text_dir, bytes_dir = tmp_path / "t", tmp_path / "b"
    text_dir.mkdir()
    bytes_dir.mkdir()
    for i in range(N + 2):
        save_with_backup_text(text_dir / "f", f"v{i}\n", newline="\n")
        save_bytes_atomic(bytes_dir / "f", f"v{i}\n".encode(), keep_backups=True)
    for name in ("f", *(f"f.bak{i}" for i in range(1, N + 1))):
        assert (text_dir / name).read_bytes() == (bytes_dir / name).read_bytes(), name


@POSIX_ONLY
def test_c1_backup_mode_is_set_on_every_backup_and_not_on_the_live_file(tmp_path: Path) -> None:
    p = tmp_path / "a.bin"
    old = os.umask(0)
    try:
        for i in range(N + 2):
            save_bytes_atomic(p, f"v{i}".encode(), mode=0o644, keep_backups=True, backup_mode=0o600)
    finally:
        os.umask(old)
    assert stat.S_IMODE(p.stat().st_mode) == 0o644
    for i in range(1, N + 1):
        assert stat.S_IMODE(_bak(p, i).stat().st_mode) == 0o600, f".bak{i}"


def test_c2_a_failed_backup_copy_leaves_the_live_file_and_the_chain_untouched(tmp_path: Path, monkeypatch) -> None:
    p = tmp_path / "a.bin"
    drive(p, lambda i: save_bytes_atomic(p, f"v{i}".encode(), keep_backups=True))
    names = [p.name, *(f"{p.name}.bak{i}" for i in range(1, N + 1))]
    before = {n: (tmp_path / n).read_bytes() for n in names}

    def full_disk(*_a, **_k):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(aw, "_copy_for_backup", full_disk)
    with pytest.raises(OSError) as info:
        save_bytes_atomic(p, b"never", keep_backups=True)
    assert info.value.errno == errno.ENOSPC
    assert {n: (tmp_path / n).read_bytes() for n in names} == before
    assert not list(tmp_path.glob("*.new"))


# --- one chain length (the brief's fold-in, spec 3.11) -----------------------------------------------------------------


@pytest.mark.parametrize("length", [2, 4], ids=["two", "four"])
def test_c3_the_default_chain_length_is_the_constant_read_when_the_writer_runs(tmp_path: Path, monkeypatch, length: int) -> None:
    monkeypatch.setattr(dev_constants, "BACKUP_COPIES", length)
    text, data = tmp_path / "t", tmp_path / "b"
    drive(text, lambda i: save_with_backup_text(text, f"v{i}\n"), writes=length + 2, count=length)
    drive(data, lambda i: save_bytes_atomic(data, f"v{i}".encode(), keep_backups=True), writes=length + 2, count=length)


@POSIX_ONLY
def test_c3_the_default_count_works_with_a_backup_mode(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(dev_constants, "BACKUP_COPIES", 2)
    p = tmp_path / "a.bin"
    for i in range(4):
        save_bytes_atomic(p, f"v{i}".encode(), keep_backups=True, backup_mode=0o600)
    for i in (1, 2):
        assert stat.S_IMODE(_bak(p, i).stat().st_mode) == 0o600
    assert not _bak(p, 3).exists()


def test_c3_an_explicit_count_beats_the_constant_and_zero_still_means_one_backup(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(dev_constants, "BACKUP_COPIES", 4)
    one = tmp_path / "one"
    drive(one, lambda i: save_bytes_atomic(one, f"v{i}".encode(), keep_backups=True, backup_count=1), writes=4, count=1)
    zero = tmp_path / "zero"
    drive(zero, lambda i: save_bytes_atomic(zero, f"v{i}".encode(), keep_backups=True, backup_count=0), writes=4, count=1)
    text_zero = tmp_path / "tz"
    drive(text_zero, lambda i: save_with_backup_text(text_zero, f"v{i}\n", backup_count=0), writes=4, count=1)


@POSIX_ONLY
def test_c3_zero_with_a_backup_mode_still_sets_the_mode_on_the_one_backup(tmp_path: Path) -> None:
    p = tmp_path / "a.bin"
    for i in range(3):
        save_bytes_atomic(p, f"v{i}".encode(), keep_backups=True, backup_count=0, backup_mode=0o600)
    assert stat.S_IMODE(_bak(p, 1).stat().st_mode) == 0o600


# --- the 7.2 writers --------------------------------------------------------------------------------------------------


def test_the_pass2_queue_save_makes_no_backup_file(tmp_path: Path) -> None:
    """The owner chose no backup copy for the pass-2 queue (#838 spec 7.2): its save is on the reply path, so every save is the plain atomic write.

    After each enqueue and after a pop the folder holds only the queue file and its lock sidecar: no ``.bak`` of any number and no copy under any other name.
    """
    from brain.chat import pass2_queue

    path = tmp_path / "pass2_queue.json"
    allowed = {"pass2_queue.json", "pass2_queue.json.lock"}

    def check(ids: list[str]) -> None:
        assert {p.name for p in tmp_path.iterdir()} <= allowed
        assert [r["id"] for r in json.loads(path.read_bytes())] == ids

    ids: list[str] = []
    for i in range(N + 2):
        pass2_queue.enqueue({"id": f"r{i}", "kind": "probe"}, persona_dir=tmp_path)
        ids.append(f"r{i}")
        check(ids)
    pass2_queue._pop_by_id_locked(tmp_path, "r0")
    check(ids[1:])


def test_c6_a_pending_record_keeps_its_chain_and_the_listings_ignore_the_backups(tmp_path: Path) -> None:
    from brain.files import pending

    now = datetime(2026, 12, 16, 9, 0, tzinfo=UTC)
    rid = pending.create(tmp_path, op="write", resolved_path="notes/a.md", content="hello", now=now)
    path = tmp_path / "pending_writes" / f"{rid}.json"
    history = [path.read_bytes()]
    assert_chain(path, history)
    assert pending.create(tmp_path, op="write", resolved_path="notes/a.md", content="hello", now=now) == rid
    history.append(path.read_bytes())
    assert_chain(path, history)  # the same id written again: the second write keeps the first as .bak1
    for i in range(N + 1):
        assert pending.mark(tmp_path, rid, status="pending", step=i)
        history.append(path.read_bytes())
        assert_chain(path, history)
    assert [r["id"] for r in pending.list_by_status(tmp_path, "pending")] == [rid]
    assert pending.count_pending(tmp_path, now=now) == 1
    assert pending.sweep_expired(tmp_path, now=now) == 0


def test_c7_the_chunked_since_marker_file_keeps_the_chain(tmp_path: Path) -> None:
    from brain.ingest.ingest_utils import mark_chunked_extraction

    path = tmp_path / "extraction_chunked_since.json"
    drive(path, lambda i: mark_chunked_extraction(tmp_path, f"session-{i}", datetime(2026, 1, 1 + i, tzinfo=UTC)))


def test_c8_the_og_reflex_migration_keeps_the_chain(tmp_path: Path) -> None:
    from brain.migrator.og_reflex import migrate_reflex_arcs

    path = tmp_path / "reflex_arcs.json"
    migrate_reflex_arcs(tmp_path)
    assert_chain(path, [path.read_bytes()])
    rotated: list[bytes] = []  # what the file held when each later run wrote: the hand edit made just before it
    for i in range(N + 2):
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["arcs"][0]["created_at"] = f"2020-01-{i + 1:02d}T00:00:00Z"  # a re-run keeps an arc's created_at by name
        path.write_text(json.dumps(doc), encoding="utf-8")
        rotated.append(path.read_bytes())
        migrate_reflex_arcs(tmp_path)
        assert_chain(path, [*rotated, path.read_bytes()])


def test_c9_the_kit_import_record_keeps_the_chain_and_no_second_copy(tmp_path: Path) -> None:
    from brain.migrator.emergence_kit import _write_kit_source_manifest

    path = tmp_path / "source-manifest.json"

    def write(i: int) -> None:
        _write_kit_source_manifest(
            path,
            input_dir=tmp_path / "kit",
            memories_imported=i,
            memories_skipped=0,
            crystallizations_imported=0,
            personality_copied=False,
        )

    history = drive(path, write)
    assert_no_sibling(tmp_path, path.name, json.loads(history[-1])["migrated_at_utc"])


def test_c9_the_companion_emergence_import_record_keeps_a_chain_seeded_by_the_input_folder(tmp_path: Path, monkeypatch) -> None:
    """The work folder is a copy of the input folder (companion_emergence.py copytree), so a record already there becomes ``.bak1``."""
    from brain import cli
    from tests.unit.brain.migrator.test_migrate_cli_companion_emergence import _make_v012_persona

    src = _make_v012_persona(tmp_path / "src")
    seeded = json.dumps({"seed": "the record the input folder already held"}).encode()
    (src / "source-manifest.json").write_bytes(seeded)
    home = tmp_path / "home"
    monkeypatch.setenv("KINDLED_HOME", str(home))
    rc = cli.main(
        ["migrate", "--source", "companion-emergence", "--input", str(src), "--install-as", "canary", "--json"]
    )
    assert rc == 0
    installed = home / "personas" / "canary"
    record = installed / "source-manifest.json"
    assert json.loads(record.read_bytes())["source_input_dir"] == str(src)
    assert _bak(record, 1).read_bytes() == seeded
    assert not _bak(record, 2).exists()
    assert_no_sibling(installed, record.name, json.loads(record.read_bytes())["migrated_at_utc"])


def test_c9_the_og_migration_asks_for_the_chain_on_interests_json(tmp_path: Path, monkeypatch) -> None:
    """Only the ARGUMENT is seen here: the interests file is written once into an always-empty work folder, so one run cannot
    show a chain. What an argument of N does is the shared writer's and is shown by the other tests of this file."""
    import brain.migrator.cli as migrate_cli

    seen: list[tuple[str, object]] = []
    real = migrate_cli.write_json

    def spy(path, data, **kwargs):
        seen.append((Path(path).name, kwargs.get("backups")))
        return real(path, data, **kwargs)

    monkeypatch.setattr(migrate_cli, "write_json", spy)
    import numpy as np

    og = tmp_path / "og_data"
    og.mkdir()
    memory = {"id": "m1", "content": "first", "memory_type": "conversation", "domain": "us",
              "created_at": "2024-01-01T00:00:00+00:00", "emotions": {"love": 9.0}, "emotion_score": 9.0}
    (og / "memories_v2.json").write_text(json.dumps([memory]))
    (og / "connection_matrix_ids.json").write_text(json.dumps(["m1"]))
    np.save(og / "connection_matrix.npy", np.zeros((1, 1), dtype=np.float32))
    (og / "hebbian_state.json").write_text("{}")
    (og / "nell_interests.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "interests": [
                    {
                        "id": "i1",
                        "topic": "Quiet maps",
                        "pull_score": 7.2,
                        "first_seen": "2026-03-29T16:42:33.435028+00:00",
                        "last_fed": "2026-03-31T11:37:13.729750+00:00",
                        "feed_count": 5,
                        "source_types": ["dream"],
                        "related_keywords": ["maps"],
                        "notes": "sideways through meaning",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path / "root"))
    (tmp_path / "root").mkdir()
    report = migrate_cli.run_migrate(
        migrate_cli.MigrateArgs(input_dir=og, output_dir=None, install_as="testpersona", force=False)
    )
    assert report.interests_migrated == 1
    assert ("interests.json", N) in seen


def test_c10_the_soul_candidates_file_keeps_the_chain(tmp_path: Path) -> None:
    from brain.soul.review import _save_soul_candidates

    path = tmp_path / "soul_candidates.jsonl"
    history = drive(path, lambda i: _save_soul_candidates(tmp_path, [{"id": f"c{i}", "status": "pending"}]))
    assert [json.loads(line) for line in history[-1].decode().splitlines()] == [{"id": f"c{N + 1}", "status": "pending"}]


# --- the self-model files and the soul queue's repair (spec 7.7, step 28) ----------------------------------------------


def _save_cadence(persona_dir: Path, i: int) -> Path:
    from brain.paths import cadence_state_path
    from brain.self_model import cadence

    cadence.save(persona_dir, cadence.SelfModelCadenceState(next_reflection_at=None, consecutive_failures=i))
    return cadence_state_path(persona_dir, "self_model_cadence_state.json")


def _save_audit_counter(persona_dir: Path, i: int) -> Path:
    from brain.self_model import resolve

    # the save alone, as for the other writers: what is under test is the save's own check
    resolve._save_audit(persona_dir, {"gaps_surfaced": i, "reconciles_called": 0})
    return persona_dir / "self_model_audit.json"


def _save_repaired_candidates(persona_dir: Path, i: int) -> Path:
    from brain.health.soul_candidate_repair import _save_candidates

    path = persona_dir / "soul_candidates.jsonl"
    _save_candidates(path, [{"memory_id": f"m{i}"}])
    return path


@pytest.mark.parametrize(
    "save",
    [_save_cadence, _save_audit_counter, _save_repaired_candidates],
    ids=["cadence", "audit", "candidate-repair"],
)
def test_step28_a_chain_is_kept_and_a_damaged_current_file_is_set_aside_instead(tmp_path: Path, save) -> None:
    """The second half fails when the save passes no persona folder: the damaged file would then rotate into ``.bak1``."""
    history: list[bytes] = []
    for i in range(N + 2):
        path = save(tmp_path, i)
        history.append(path.read_bytes())
        assert_chain(path, history)
    chain = [_bak(path, i).read_bytes() for i in range(1, N + 1)]

    damaged = b'{"cut": '
    path.write_bytes(damaged)
    save(tmp_path, N + 2)

    assert [_bak(path, i).read_bytes() for i in range(1, N + 1)] == chain
    (kept,) = [p for p in (tmp_path / dev_constants.DAMAGED_FILES_DIRNAME).rglob(path.name) if p.is_file()]
    assert kept.read_bytes() == damaged


# --- the text writers (spec 7.4) --------------------------------------------------------------------------------------


def test_c12_research_notes_keep_the_chain_and_every_block(tmp_path: Path) -> None:
    from brain.engines.research_notes import append_session_notes, notes_path

    path = notes_path(tmp_path, "quiet-maps")
    day = datetime(2026, 12, 1, tzinfo=UTC)
    history = drive(path, lambda i: append_session_notes(tmp_path, "quiet-maps", f"note {i}", now=day))
    text = path.read_bytes().decode()
    assert text.count("## Session") == N + 2 and "\r" not in text
    assert text.index("note 0") < text.index(f"note {N + 1}")
    assert _bak(path, 1).read_bytes() == history[-2]


def test_c12_the_voice_template_install_keeps_the_file_it_replaces(tmp_path: Path) -> None:
    from brain.setup import install_voice_template

    persona = tmp_path / "Nell"
    voice = install_voice_template(persona, "nell-example")
    assert voice == persona / "voice.md"
    first = voice.read_bytes()
    assert first and not _bak(voice, 1).exists()
    edited = first + b"\nA line Bob added by hand.\n"
    voice.write_bytes(edited)
    install_voice_template(persona, "nell-example")
    assert voice.read_bytes() == first
    assert _bak(voice, 1).read_bytes() == edited
    for template in ("default", "skip"):
        other = tmp_path / template
        assert install_voice_template(other, template) is None
        assert not (other / "voice.md").exists()


# --- the archive (spec 7.3) -------------------------------------------------------------------------------------------


def _rows(year: int, n: int, start: int = 0) -> str:
    return "".join(json.dumps({"ts": f"{year}-03-01T00:00:{i % 60:02d}+00:00", "n": i}) + "\n" for i in range(start, start + n))


def _archive_rows(path: Path) -> list[int]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:  # a test reads the archive it made; json_io has no gz reader of raw rows
        return [json.loads(line)["n"] for line in fh if line.strip()]


def test_c13_a_yearly_archive_keeps_the_archive_before_each_merge(tmp_path: Path) -> None:
    from brain.health.log_rotation import rotate_age_archive_yearly
    from brain.soul.audit import iter_audit_full

    log = tmp_path / "soul_audit.jsonl"
    archive = tmp_path / "soul_audit.2024.jsonl.gz"
    now = datetime(2026, 6, 1, tzinfo=UTC)
    seen: list[bytes] = []
    for i in range(N + 2):
        log.write_text(_rows(2024, 1, start=i), encoding="utf-8")
        rotate_age_archive_yearly(log, now=now, timestamp_field="ts")
        seen.append(archive.read_bytes())
        assert_chain(archive, seen)
    assert _archive_rows(archive) == list(range(N + 2))
    rows = [r["n"] for r in iter_audit_full(tmp_path)]  # after the real chain exists: the listing reads each year once
    assert rows == list(range(N + 2))


@pytest.mark.parametrize("damage", ["garbage", "truncated"])
def test_c13_a_garbage_or_truncated_archive_stops_the_merge_before_the_writer_and_the_chain_is_unchanged(
    tmp_path: Path, damage: str
) -> None:
    from brain.health.log_rotation import rotate_age_archive_yearly

    log = tmp_path / "soul_audit.jsonl"
    archive = tmp_path / "soul_audit.2024.jsonl.gz"
    now = datetime(2026, 6, 1, tzinfo=UTC)
    for start in (0, 3):  # a real chain first: two valid merges leave the first archive as .bak1
        log.write_text(_rows(2024, 2, start=start), encoding="utf-8")
        rotate_age_archive_yearly(log, now=now, timestamp_field="ts")
    assert _bak(archive, 1).exists()
    archive.write_bytes(b"this is not a gzip file" if damage == "garbage" else archive.read_bytes()[:25])
    log.write_text(_rows(2024, 1, start=7), encoding="utf-8")
    names = [archive.name, f"{archive.name}.bak1", f"{archive.name}.bak2", log.name]
    before = {n: (tmp_path / n).read_bytes() if (tmp_path / n).exists() else None for n in names}
    with pytest.raises((OSError, EOFError)):
        rotate_age_archive_yearly(log, now=now, timestamp_field="ts")
    assert {n: (tmp_path / n).read_bytes() if (tmp_path / n).exists() else None for n in names} == before


def test_c13_a_merge_that_adds_no_row_writes_nothing_and_leaves_the_chain_alone(tmp_path: Path) -> None:
    """Every offered row is already in the archive (a tick whose active-log rewrite did not stick is offered them again): the
    archive is not rewritten, so repeats cannot rotate identical copies into the chain and push an older version out of it."""
    from brain.health.log_rotation import rotate_age_archive_yearly

    log = tmp_path / "soul_audit.jsonl"
    archive = tmp_path / "soul_audit.2024.jsonl.gz"
    now = datetime(2026, 6, 1, tzinfo=UTC)
    for start in (0, 3):
        log.write_text(_rows(2024, 2, start=start), encoding="utf-8")
        rotate_age_archive_yearly(log, now=now, timestamp_field="ts")
    stamp = archive.stat().st_mtime_ns
    bak1, bak2 = _bak(archive, 1), _bak(archive, 2)
    chain = (bak1.read_bytes() if bak1.exists() else None, bak2.exists())
    for _ in range(N + 1):
        log.write_text(_rows(2024, 2, start=3), encoding="utf-8")  # rows the archive already holds
        rotate_age_archive_yearly(log, now=now, timestamp_field="ts")
    assert archive.stat().st_mtime_ns == stamp
    assert (bak1.read_bytes() if bak1.exists() else None, bak2.exists()) == chain
    assert _archive_rows(archive) == [0, 1, 3, 4]


def test_c13_a_zero_length_archive_is_repaired_from_the_newest_valid_backup_and_the_chain_is_left_alone(tmp_path: Path) -> None:
    """[#838 s16] Step 16 (spec 9.1) repairs it: a zero-length archive is damaged, the newest valid backup's rows come back with the
    new row in ONE write that keeps no chain, so the valid backups stay where they were and the empty file is kept aside. (Step 11
    pinned the earlier behaviour here: read as empty, rotated into ``.bak1``, the valid archive pushed to ``.bak2``.)"""
    from brain.health.log_rotation import rotate_age_archive_yearly

    log = tmp_path / "soul_audit.jsonl"
    archive = tmp_path / "soul_audit.2024.jsonl.gz"
    now = datetime(2026, 6, 1, tzinfo=UTC)
    for start in (0, 3):  # two valid merges, so the chain holds the first archive as .bak1
        log.write_text(_rows(2024, 2, start=start), encoding="utf-8")
        rotate_age_archive_yearly(log, now=now, timestamp_field="ts", persona_dir=tmp_path)
    valid = _bak(archive, 1).read_bytes()
    assert _archive_rows(archive) == [0, 1, 3, 4]
    archive.write_bytes(b"")
    log.write_text(_rows(2024, 1, start=7), encoding="utf-8")
    rotate_age_archive_yearly(log, now=now, timestamp_field="ts", persona_dir=tmp_path)
    assert _archive_rows(archive) == [0, 1, 7]  # the valid .bak1's rows (0, 1), then the new one
    assert _bak(archive, 1).read_bytes() == valid and not _bak(archive, 2).exists()
    (kept,) = list((tmp_path / "damaged_files").glob("*/soul_audit.2024.jsonl.gz"))
    assert kept.read_bytes() == b""
