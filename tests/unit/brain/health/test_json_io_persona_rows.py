"""#838 step 4 (spec 5.1, 6.1, 6.2, build answer B4Q1): the public reads take ``persona_dir``, and a heal that holds the file in that
folder is a row of the folder's alarm log; the root order of 5.1 is applied to every heal.

Synthetic files under a synthetic home (``KINDLED_HOME``) and persona "Nell".
"""

from __future__ import annotations

import errno
import inspect
import json
import logging
import os
import threading
from pathlib import Path

import pytest

from brain import dev_constants
from brain.health import json_io as jio
from brain.health.alarm import compute_pending_alarms
from brain.utils import log_throttle
from brain.utils.damaged_files import KeepAside, keep_aside_decision
from brain.utils.time import _filename_safe_timestamp
from tests.thread_support import finish_threads

LOG = dev_constants.HEARTBEAT_LOG_NAME
HEAL = jio.Recovery.HEAL
RESTORE = jio.Recovery.RESTORE


@pytest.fixture(autouse=True)
def _fresh_throttle(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    h = tmp_path / "home"
    (h / "personas" / "Nell").mkdir(parents=True)
    monkeypatch.setenv("KINDLED_HOME", str(h))
    return h


@pytest.fixture
def persona(home) -> Path:
    return home / "personas" / "Nell"


@pytest.fixture
def elsewhere(tmp_path, home) -> Path:
    """A folder under neither the persona folder nor the data home."""
    d = tmp_path / "elsewhere"
    d.mkdir()
    return d


def _rows(folder: Path) -> list[dict]:
    log = folder / LOG
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


def _anomalies(folder: Path) -> list[dict]:
    return [a for row in _rows(folder) for a in row["anomalies"]]


def _heal(path: Path, persona: Path | str | None, recover=HEAL, default=lambda: {"d": 1}):
    return jio.read_json_result(path, default=default, recover=recover, persona_dir=persona)


def _kept(persona: Path) -> dict[str, bytes]:
    root = persona / "damaged_files"
    return {Path(*f.relative_to(root).parts[1:]).as_posix(): f.read_bytes() for f in sorted(root.rglob("*")) if f.is_file()}


def _fail_reading(monkeypatch, target: Path, exc=None, *, after: int = 0):
    """``json_io.read_bytes_stat`` raises for ``target`` after ``after`` good reads of it."""
    real = jio.read_bytes_stat
    seen = {"n": 0}

    def reader(p):
        if Path(p) == target:
            seen["n"] += 1
            if seen["n"] > after:
                raise exc or PermissionError(errno.EACCES, "denied")
        return real(p)

    monkeypatch.setattr(jio, "read_bytes_stat", reader)


# ---- C5: the public argument is the one the private keyword has -----------------------------------------------------------------


def test_the_public_reads_take_a_keyword_only_persona_dir_and_the_walk_takes_none():
    for fn in (jio.read_json, jio.read_json_result):
        p = inspect.signature(fn).parameters["persona_dir"]
        assert p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is None
    assert "persona_dir" not in inspect.signature(jio.read_json_walk).parameters
    assert inspect.signature(jio._read).parameters["persona_dir"].kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize("as_text", [False, True], ids=["path", "str"])
def test_a_reset_through_the_public_read_keeps_the_damaged_bytes_under_the_persona_folder(persona, as_text):
    p = persona / "s.json"
    p.write_bytes(b'{"a": ')
    r = _heal(p, str(persona) if as_text else persona)
    stamp = _filename_safe_timestamp(r.anomaly.timestamp)
    assert (r.outcome, r.anomaly.action) == ("reset", "reset_to_default")
    assert _kept(persona) == {"s.json": b'{"a": '}
    assert r.anomaly.quarantine_path == f"damaged_files/{stamp}/s.json"
    assert sorted(persona.rglob("*.corrupt-*")) == []


def test_a_restore_through_the_public_read_keeps_the_damaged_bytes_and_consumes_the_backup(persona):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b'{"b": 2}')
    r = _heal(p, persona)
    assert (r.data, r.anomaly.action) == ({"b": 2}, "restored_from_bak1")
    assert _kept(persona) == {"s.json": b"{nope"} and not (persona / "s.json.bak1").exists()


def test_a_nested_file_is_kept_under_its_relative_path(persona):
    (persona / "state").mkdir()
    p = persona / "state" / "x.json"
    p.write_bytes(b"{nope")
    r = _heal(p, persona)
    assert _kept(persona) == {"state/x.json": b"{nope"}
    assert r.anomaly.quarantine_path.endswith("/state/x.json")


@pytest.mark.parametrize("as_text", [False, True], ids=["path", "str"])
def test_read_json_forwards_the_persona_folder_to_the_heal(persona, as_text):
    """The primary public read, not only ``read_json_result``: step 9 moves heal sites that call it."""
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    data = jio.read_json(p, default=lambda: {"d": 1}, recover=HEAL, persona_dir=str(persona) if as_text else persona)
    assert data == {"d": 1}
    assert _kept(persona) == {"s.json": b"{nope"}
    assert [a["action"] for a in _anomalies(persona)] == ["reset_to_default"]


def test_a_corrupt_backup_is_moved_under_the_stamp_folder_through_the_public_read(persona):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b"zzz")
    (persona / "s.json.bak2").write_bytes(b'{"c": 3}')
    r = _heal(p, persona)
    assert r.data == {"c": 3}
    assert _kept(persona) == {"s.json": b"{nope", "s.json.bak1": b"zzz"} and not (persona / "s.json.bak1").exists()


@pytest.mark.parametrize("explicit_none", [False, True], ids=["omitted", "none"])
def test_with_no_persona_dir_nothing_is_kept_and_a_corrupt_backup_stays(persona, explicit_none):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b"zzz")
    (persona / "s.json.bak2").write_bytes(b'{"c": 3}')
    kw = {"persona_dir": None} if explicit_none else {}
    r = jio.read_json_result(p, default=dict, recover=HEAL, **kw)
    assert r.data == {"c": 3} and (persona / "s.json.bak1").read_bytes() == b"zzz"
    assert not (persona / "damaged_files").exists() and r.anomaly.quarantine_path is None


# ---- C6: rows from a heal, only for a file the persona folder holds -------------------------------------------------------------


def test_a_reset_is_one_row_equal_to_the_returned_anomaly(persona):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    r = _heal(p, persona)
    assert _anomalies(persona) == [r.anomaly.to_dict()]
    assert len(_rows(persona)) == 1 and _anomalies(persona)[0]["action"] == "reset_to_default"


def test_a_restore_from_a_backup_is_one_row(persona):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b'{"b": 2}')
    r = _heal(p, persona)
    assert _anomalies(persona) == [r.anomaly.to_dict()] and r.anomaly.action == "restored_from_bak1"


def test_a_missing_file_restored_from_a_backup_is_one_row_with_nothing_kept(persona):
    p = persona / "s.json"
    (persona / "s.json.bak1").write_bytes(b'{"b": 2}')
    r = _heal(p, persona, recover=RESTORE)
    assert r.outcome == "restored" and r.anomaly.quarantine_path is None
    assert _anomalies(persona) == [r.anomaly.to_dict()]
    assert not (persona / "damaged_files").exists()


def test_every_repair_is_a_row_none_is_throttled(persona):
    p = persona / "s.json"
    for _ in range(3):
        p.write_bytes(b"{nope")
        _heal(p, persona)
    assert [a["file"] for a in _anomalies(persona)] == ["s.json"] * 3


def test_six_repairs_of_one_file_are_an_alarm_through_the_real_reader(persona):
    p = persona / "s.json"
    for _ in range(6):
        p.write_bytes(b"{nope")
        _heal(p, persona)
    (alarm,) = compute_pending_alarms(persona)
    assert alarm.file == "s.json" and alarm.occurrences_in_window >= 6


def test_with_no_persona_dir_a_heal_writes_no_row_and_the_app_log_says_so(persona, caplog):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    with caplog.at_level(logging.WARNING):
        r = jio.read_json_result(p, default=dict, recover=HEAL)
    assert r.outcome == "reset" and not (persona / LOG).exists()
    assert any("reset_to_default" in rec.getMessage() for rec in caplog.records)


def test_a_file_the_persona_folder_does_not_hold_but_the_home_does_is_healed_with_no_copy_and_no_row(home, persona):
    other = home / "usage"
    other.mkdir()
    p = other / "counts.json"
    p.write_bytes(b"{nope")
    r = _heal(p, persona)
    assert r.outcome == "reset" and r.anomaly.quarantine_path is None
    assert not (persona / "damaged_files").exists() and not (persona / LOG).exists() and not (other / LOG).exists()


def test_a_file_under_neither_root_is_not_repaired_with_a_persona_folder_passed(persona, elsewhere, caplog):
    p = elsewhere / "s.json"
    p.write_bytes(b"{nope")
    with caplog.at_level(logging.WARNING), pytest.raises(jio.JsonFileError) as exc:
        _heal(p, persona)
    assert exc.value.kind == "io" and p.read_bytes() == b"{nope"
    assert not (persona / LOG).exists() and not any(elsewhere.rglob("*.heal.lock")) and not (persona / "damaged_files").exists()
    assert any("not repaired" in rec.getMessage() for rec in caplog.records)


def test_a_failing_alarm_log_never_undoes_the_repair(persona, caplog):
    (persona / LOG).mkdir()  # a folder where the log should be
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    with caplog.at_level(logging.WARNING):
        r = _heal(p, persona)
    assert r.outcome == "reset" and _kept(persona) == {"s.json": b"{nope"}
    assert any("unusable" in rec.getMessage() for rec in caplog.records)


def test_a_file_of_invalid_utf8_and_nul_bytes_still_gets_its_repair_row(persona):
    p = persona / "s.json"
    p.write_bytes(b'{"a": "\x00\xff')
    _heal(p, persona)
    (anomaly,) = _anomalies(persona)
    assert (anomaly["kind"], anomaly["action"]) == ("json_parse_error", "reset_to_default")
    assert _kept(persona) == {"s.json": b'{"a": "\x00\xff'}


# ---- C7: failure rows, throttled per kind and file ------------------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["DEFAULT", "CONTENT", "HEAL", "RESTORE", "RAISE"])
def test_a_file_that_cannot_be_read_is_one_io_fault_row_per_interval(persona, monkeypatch, policy):
    p = persona / "s.json"
    p.write_bytes(b'{"a": 1}')
    _fail_reading(monkeypatch, p)
    recover = getattr(jio.Recovery, policy)
    t = [100.0]
    monkeypatch.setattr(log_throttle.time, "monotonic", lambda: t[0])

    def attempt():
        if policy == "DEFAULT":
            assert _heal(p, persona, recover=recover).outcome == "defaulted"
        else:
            with pytest.raises(jio.JsonFileError) as exc:
                _heal(p, persona, recover=recover)
            assert exc.value.kind == "io"

    attempt()
    attempt()  # inside six hours: no second row
    (row,) = _anomalies(persona)
    assert (row["file"], row["kind"], row["action"], row["quarantine_path"]) == ("s.json", "io_fault", "alarmed_unrecoverable", None)
    t[0] += log_throttle.INTERVAL_S
    attempt()
    assert len(_anomalies(persona)) == 2


def test_two_files_of_one_name_in_two_folders_each_get_their_row(persona, monkeypatch):
    (persona / "a").mkdir()
    (persona / "b").mkdir()
    for d in ("a", "b"):
        (persona / d / "x.json").write_bytes(b"{}")
    real = jio.read_bytes_stat

    def reader(p):
        if Path(p).name == "x.json":
            raise PermissionError(errno.EACCES, "denied")
        return real(p)

    monkeypatch.setattr(jio, "read_bytes_stat", reader)
    for d in ("a", "b"):
        with pytest.raises(jio.JsonFileError):
            _heal(persona / d / "x.json", persona)
    assert len(_anomalies(persona)) == 2


def test_two_different_files_of_one_folder_each_get_their_failure_row(persona, monkeypatch):
    for name in ("a.json", "b.json"):
        (persona / name).write_bytes(b"{}")
    real = jio.read_bytes_stat

    def reader(p):
        if Path(p).name in ("a.json", "b.json"):
            raise PermissionError(errno.EACCES, "denied")
        return real(p)

    monkeypatch.setattr(jio, "read_bytes_stat", reader)
    for name in ("a.json", "b.json", "a.json"):
        with pytest.raises(jio.JsonFileError):
            _heal(persona / name, persona)
    assert sorted(a["file"] for a in _anomalies(persona)) == ["a.json", "b.json"]  # one each, the repeat of a.json is throttled


def test_restore_failing_closed_is_one_row_and_the_file_stays_as_it_is(persona):
    p = persona / "daily.json"
    p.write_bytes(b'{"date": "x", "cou')
    (persona / "daily.json.bak1").write_bytes(b"also bad")
    for _ in range(2):
        with pytest.raises(jio.JsonFileError) as exc:
            _heal(p, persona, recover=RESTORE)
        assert exc.value.kind == "malformed"
    assert p.read_bytes() == b'{"date": "x", "cou' and not (persona / "damaged_files").exists()
    (row,) = _anomalies(persona)
    assert (row["file"], row["kind"], row["action"]) == ("daily.json", "json_parse_error", "alarmed_unrecoverable")


def test_a_failed_keep_aside_is_an_io_fault_row_and_the_live_file_stays(persona, monkeypatch):
    p = persona / "s.json"
    p.write_bytes(b"{nope")

    def refuse(*a, **k):
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(jio, "_quarantine_copy", refuse)
    with pytest.raises(jio.JsonFileError) as exc:
        _heal(p, persona)
    assert exc.value.kind == "io" and p.read_bytes() == b"{nope"
    (row,) = _anomalies(persona)
    assert (row["kind"], row["action"]) == ("io_fault", "alarmed_unrecoverable")


def test_an_io_fault_and_a_closed_failure_of_one_file_do_not_throttle_each_other(persona, monkeypatch):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b"zzz")
    with pytest.raises(jio.JsonFileError):
        _heal(p, persona, recover=RESTORE)
    _fail_reading(monkeypatch, p)
    with pytest.raises(jio.JsonFileError):
        _heal(p, persona, recover=RESTORE)
    assert [a["kind"] for a in _anomalies(persona)] == ["json_parse_error", "io_fault"]


def test_the_revalidation_read_failing_inside_the_heal_is_an_io_fault_row(persona, monkeypatch):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    _fail_reading(monkeypatch, p, after=1)  # the first read judges the file damaged, the read under the lock fails
    with pytest.raises(jio.JsonFileError) as exc:
        _heal(p, persona)
    assert exc.value.kind == "io" and p.read_bytes() == b"{nope"
    assert [a["kind"] for a in _anomalies(persona)] == ["io_fault"]


def test_a_failed_install_is_an_io_fault_row_and_the_corrupt_file_stays(persona, monkeypatch):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b'{"b": 2}')
    real = jio.replace_file

    def failing(src, dst):
        if Path(dst) == p:
            raise PermissionError(errno.EACCES, "an AV scan holds the backup")
        return real(src, dst)

    monkeypatch.setattr(jio, "replace_file", failing)
    with pytest.raises(jio.JsonFileError) as exc:
        _heal(p, persona)
    assert exc.value.kind == "io" and p.read_bytes() == b"{nope"
    assert [a["kind"] for a in _anomalies(persona)] == ["io_fault"]


def test_a_failed_restore_of_a_missing_file_is_an_io_fault_row(persona, monkeypatch):
    p = persona / "s.json"
    (persona / "s.json.bak1").write_bytes(b'{"b": 2}')

    def failing(*a, **k):
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(jio, "_install", failing)
    with pytest.raises(jio.JsonFileError) as exc:
        _heal(p, persona, recover=RESTORE)
    assert exc.value.kind == "io"
    assert [a["kind"] for a in _anomalies(persona)] == ["io_fault"]


def test_a_read_failing_after_a_competing_change_is_an_io_fault_row(persona, monkeypatch):
    p = persona / "s.json"
    p.write_bytes(b"{nope")

    def changed(*a, **k):
        raise jio._ChangedError("someone else acted")

    monkeypatch.setattr(jio, "_heal_locked", changed)
    _fail_reading(monkeypatch, p, after=2)  # the read, the read under the lock, then the read after the change fails
    with pytest.raises(jio.JsonFileError) as exc:
        _heal(p, persona)
    assert exc.value.kind == "io"
    assert [a["kind"] for a in _anomalies(persona)] == ["io_fault"]


def test_a_file_that_vanishes_under_a_competing_change_raises_with_no_row(persona, monkeypatch):
    p = persona / "s.json"
    p.write_bytes(b"{nope")

    def changed(*a, **k):
        p.unlink()
        raise jio._ChangedError("someone else acted")

    monkeypatch.setattr(jio, "_heal_locked", changed)
    with pytest.raises(jio.JsonFileError):
        _heal(p, persona)
    assert not (persona / LOG).exists()  # accepted edge: another actor acted, nothing is unreadable


def test_a_default_that_raises_propagates_as_before_with_no_row(persona):
    p = persona / "s.json"
    p.write_bytes(b"{nope")

    def broken():
        raise RuntimeError("a factory bug")

    with pytest.raises(RuntimeError):
        _heal(p, persona, default=broken)
    assert not (persona / LOG).exists()


def test_a_corrupt_backup_that_cannot_be_moved_is_logged_the_repair_row_is_written_and_no_fault_row(persona, monkeypatch, caplog):
    p = persona / "s.json"
    p.write_bytes(b"{nope")
    (persona / "s.json.bak1").write_bytes(b"zzz")
    (persona / "s.json.bak2").write_bytes(b'{"c": 3}')

    def stuck(*a, **k):
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(jio, "_move_aside", stuck)
    with caplog.at_level(logging.WARNING):
        r = _heal(p, persona)
    assert r.data == {"c": 3} and (persona / "s.json.bak1").read_bytes() == b"zzz"
    assert [a["kind"] for a in _anomalies(persona)] == ["json_parse_error"]
    assert any("could not move corrupt backup" in rec.getMessage() for rec in caplog.records)


def test_without_a_persona_folder_an_io_fault_writes_no_row(persona, monkeypatch):
    p = persona / "s.json"
    p.write_bytes(b"{}")
    _fail_reading(monkeypatch, p)
    with pytest.raises(jio.JsonFileError):
        jio.read_json(p, default=dict, recover=HEAL)
    assert not (persona / LOG).exists()


def test_a_file_the_persona_folder_does_not_hold_gets_no_failure_row(home, persona, monkeypatch):
    p = home / "usage.json"
    p.write_bytes(b"{}")
    _fail_reading(monkeypatch, p)
    with pytest.raises(jio.JsonFileError):
        _heal(p, persona)
    assert not (persona / LOG).exists()


def test_a_file_under_neither_root_that_cannot_be_read_gets_no_failure_row(persona, elsewhere, monkeypatch):
    p = elsewhere / "s.json"
    p.write_bytes(b"{}")
    _fail_reading(monkeypatch, p)
    with pytest.raises(jio.JsonFileError):
        _heal(p, persona)
    assert not (persona / LOG).exists() and not (elsewhere / LOG).exists()


# ---- C9a: twenty heals at once into one alarm log -------------------------------------------------------------------------------


def test_twenty_files_healed_at_once_are_twenty_whole_rows(persona):
    paths = [persona / f"f{n}.json" for n in range(20)]
    for p in paths:
        p.write_bytes(b"{nope")
    gate = threading.Barrier(20)
    errors: list[BaseException] = []

    def work(p):
        gate.wait()
        try:
            _heal(p, persona)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(p,)) for p in paths]
    for th in threads:
        th.start()
    finish_threads(*threads)
    assert errors == []
    assert sorted(a["file"] for a in _anomalies(persona)) == sorted(p.name for p in paths)


# ---- C15 (B4Q1): 5.1's root order applies to every heal -------------------------------------------------------------------------


def test_a_no_persona_heal_of_a_file_under_the_home_heals_and_keeps_nothing(home):
    p = home / "usage.json"
    p.write_bytes(b"{nope")
    r = jio.read_json_result(p, default=lambda: {"d": 1}, recover=HEAL)
    assert r.outcome == "reset" and r.data == {"d": 1} and r.anomaly.quarantine_path is None
    assert not (home / "damaged_files").exists()


@pytest.mark.parametrize("policy", [HEAL, RESTORE], ids=["HEAL", "RESTORE"])
def test_a_no_persona_heal_of_a_file_under_neither_root_is_not_repaired(elsewhere, caplog, policy):
    p = elsewhere / "s.json"
    p.write_bytes(b"{nope")
    (elsewhere / "s.json.bak1").write_bytes(b'{"b": 2}')
    with caplog.at_level(logging.WARNING), pytest.raises(jio.JsonFileError) as exc:
        jio.read_json_result(p, default=dict, recover=policy)
    assert exc.value.kind == "io"
    assert p.read_bytes() == b"{nope" and (elsewhere / "s.json.bak1").exists()
    assert not any(elsewhere.rglob("*.heal.lock")) and not (elsewhere / "damaged_files").exists() and not (elsewhere / LOG).exists()
    assert any("not repaired" in rec.getMessage() for rec in caplog.records)


def test_a_data_home_that_does_not_exist_leaves_a_no_persona_heal_not_repaired(tmp_path, monkeypatch):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path / "no-such-home"))
    p = tmp_path / "s.json"
    p.write_bytes(b"{nope")
    with pytest.raises(jio.JsonFileError) as exc:
        jio.read_json_result(p, default=dict, recover=HEAL)
    assert exc.value.kind == "io" and p.read_bytes() == b"{nope"


@pytest.mark.skipif(os.name != "posix", reason="a symlinked folder")
def test_a_persona_folder_that_is_a_symlink_out_of_the_home_is_refused_without_a_persona_and_healed_with_one(tmp_path, monkeypatch):
    """Known interim edge (step 9 passes the folder at every site): the data home's own test follows the link, so a site that passes
    no persona folder cannot heal a file of such a persona; a site that passes it can."""
    home = tmp_path / "home"
    (home / "personas").mkdir(parents=True)
    real = tmp_path / "real" / "Nell"
    real.mkdir(parents=True)
    link = home / "personas" / "Nell"
    link.symlink_to(real, target_is_directory=True)
    monkeypatch.setenv("KINDLED_HOME", str(home))
    p = link / "s.json"
    p.write_bytes(b"{nope")
    assert keep_aside_decision(p, None) is KeepAside.NOT_REPAIRED
    assert keep_aside_decision(p, link) is KeepAside.PERSONA
    with pytest.raises(jio.JsonFileError):
        jio.read_json_result(p, default=dict, recover=HEAL)
    assert p.read_bytes() == b"{nope"
    r = _heal(p, link)
    assert r.outcome == "reset" and _kept(real) == {"s.json": b"{nope"}
    assert [a["action"] for a in _anomalies(link)] == ["reset_to_default"]  # the row is written through the link, into the real folder
    _fail_reading(monkeypatch, p)  # and a failure of that persona's file is a row too (the decision there is by file identity)
    with pytest.raises(jio.JsonFileError):
        _heal(p, link)
    assert [a["kind"] for a in _anomalies(link)] == ["json_parse_error", "io_fault"]


# ---- step 4b (B5Q1): the missing-file restore runs 5.1's root order ----------------------------------------------------------------

_NOT_REPAIRED = "inside neither the persona folder nor the data home: not repaired"


def _no_artifacts(folder: Path) -> bool:
    return not any(folder.rglob("*.heal.lock")) and not (folder / "damaged_files").exists() and not (folder / LOG).exists()


@pytest.mark.parametrize("persona_arg", [False, True], ids=["no-persona", "persona"])
@pytest.mark.parametrize("copy", ["bak1", "fallback"])
def test_a_missing_file_under_neither_root_with_a_copy_is_not_restored(persona, elsewhere, caplog, persona_arg, copy):
    p = elsewhere / "s.json"
    source = elsewhere / ("s.json.bak1" if copy == "bak1" else "s.json.tmp")
    source.write_bytes(b'{"b": 2}')
    fallbacks = () if copy == "bak1" else (source,)
    with caplog.at_level(logging.WARNING), pytest.raises(jio.JsonFileError) as exc:
        jio.read_json_result(p, default=dict, recover=RESTORE, fallbacks=fallbacks, persona_dir=persona if persona_arg else None)
    assert exc.value.kind == "io" and _NOT_REPAIRED in str(exc.value)
    assert not p.exists() and source.read_bytes() == b'{"b": 2}'
    assert _no_artifacts(elsewhere) and not (persona / LOG).exists()
    assert any("not repaired" in rec.getMessage() and "missing" in rec.getMessage() for rec in caplog.records)


def test_the_missing_and_the_damaged_neither_root_cases_give_the_caller_the_same_error(elsewhere):
    damaged, missing = elsewhere / "d.json", elsewhere / "m.json"
    damaged.write_bytes(b"{nope")
    for p in (damaged, missing):
        (elsewhere / f"{p.name}.bak1").write_bytes(b'{"b": 2}')
    errors = []
    for p in (damaged, missing):
        with pytest.raises(jio.JsonFileError) as exc:
            jio.read_json_result(p, default=dict, recover=RESTORE)
        errors.append(exc.value)
    assert errors[0].kind == errors[1].kind == "io"
    assert str(errors[0]).replace("d.json", "X") == str(errors[1]).replace("m.json", "X")
    assert not missing.exists() and damaged.read_bytes() == b"{nope"


@pytest.mark.no_base_failure(reason="pins the order B5Q1 keeps: the no-backup exit stays first, so a first run under neither root is as before")
@pytest.mark.parametrize("persona_arg", [False, True], ids=["no-persona", "persona"])
def test_a_missing_file_under_neither_root_with_nothing_to_restore_is_the_default(persona, elsewhere, caplog, persona_arg):
    p = elsewhere / "s.json"
    with caplog.at_level(logging.WARNING):
        r = jio.read_json_result(p, default=lambda: {"d": 1}, recover=RESTORE, persona_dir=persona if persona_arg else None)
    assert r.outcome == "missing" and r.data == {"d": 1} and not p.exists()
    assert not caplog.records and not any(elsewhere.iterdir())


@pytest.mark.no_base_failure(reason="HEAL and DEFAULT never reach the restore; pins that they still return the default")
@pytest.mark.parametrize("policy", [HEAL, jio.Recovery.DEFAULT], ids=["HEAL", "DEFAULT"])
def test_a_missing_file_under_neither_root_is_the_default_under_policies_that_do_not_restore(elsewhere, policy):
    p = elsewhere / "s.json"
    (elsewhere / "s.json.bak1").write_bytes(b'{"b": 2}')
    r = jio.read_json_result(p, default=lambda: {"d": 1}, recover=policy)
    assert r.data == {"d": 1} and not p.exists()


def test_a_neither_root_file_whose_copies_are_all_corrupt_is_refused_not_defaulted(elsewhere):
    """B5Q1: the early exit is "no copy exists"; a copy that exists but is bad is still a restore attempt, so the order is asked."""
    p = elsewhere / "s.json"
    (elsewhere / "s.json.bak1").write_bytes(b"{nope")
    with pytest.raises(jio.JsonFileError) as exc:
        jio.read_json_result(p, default=dict, recover=RESTORE)
    assert exc.value.kind == "io" and _NOT_REPAIRED in str(exc.value)
    assert not p.exists() and _no_artifacts(elsewhere)


@pytest.mark.no_base_failure(reason="pins the damaged case's warning text, which the shared refusal helper must keep")
def test_the_refusal_texts_name_the_state_and_one_throttle_key_serves_both(elsewhere, caplog):
    damaged, missing = elsewhere / "d.json", elsewhere / "m.json"
    damaged.write_bytes(b"{nope")
    for p in (damaged, missing):
        (elsewhere / f"{p.name}.bak1").write_bytes(b'{"b": 2}')
    with caplog.at_level(logging.WARNING):
        for p in (damaged, missing):
            with pytest.raises(jio.JsonFileError):
                jio.read_json_result(p, default=dict, recover=RESTORE)
    texts = [r.getMessage() for r in caplog.records if "not repaired" in r.getMessage()]
    assert texts == [
        f"{damaged} is damaged but inside neither the persona folder nor the data home: not repaired, left as it is",
        f"{missing} is missing, with a copy to restore from, but inside neither the persona folder nor the data home: not repaired, left as it is",
    ]


def test_the_refusal_of_a_missing_file_is_one_throttled_warning(elsewhere, caplog):
    p = elsewhere / "s.json"
    (elsewhere / "s.json.bak1").write_bytes(b'{"b": 2}')
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            with pytest.raises(jio.JsonFileError):
                jio.read_json_result(p, default=dict, recover=RESTORE)
    assert len([r for r in caplog.records if "not repaired" in r.getMessage()]) == 1


def test_the_root_order_of_a_missing_file_is_asked_once_before_any_lock_or_install(persona, home, elsewhere, monkeypatch):
    calls: list[Path] = []
    real = jio.keep_aside_decision

    def counting(path, persona_dir):
        calls.append(path)
        return real(path, persona_dir)

    monkeypatch.setattr(jio, "keep_aside_decision", counting)
    (persona / "s.json.bak1").write_bytes(b'{"b": 2}')
    (home / "h.json.bak1").write_bytes(b'{"b": 2}')
    jio.read_json_result(persona / "s.json", default=dict, recover=RESTORE, persona_dir=persona)
    assert len(calls) == 1
    calls.clear()
    jio.read_json_result(home / "h.json", default=dict, recover=RESTORE)
    assert len(calls) == 1 and (home / "h.json").exists()
    calls.clear()

    def forbidden(*_a, **_k):
        raise AssertionError("the lock or the install was reached")

    monkeypatch.setattr(jio, "_heal_guard", forbidden)
    monkeypatch.setattr(jio, "_install", forbidden)
    (elsewhere / "s.json.bak1").write_bytes(b'{"b": 2}')
    with pytest.raises(jio.JsonFileError):
        jio.read_json_result(elsewhere / "s.json", default=dict, recover=RESTORE)
    assert len(calls) == 1


@pytest.mark.no_base_failure(reason="pins that the persona folder, not the data home, decides the row: base wrote no row for this file either")
def test_a_missing_file_under_the_home_but_outside_the_persona_folder_is_restored_with_no_row(home, persona):
    p = home / "other" / "s.json"
    p.parent.mkdir()
    (home / "other" / "s.json.bak1").write_bytes(b'{"b": 2}')
    r = jio.read_json_result(p, default=dict, recover=RESTORE, persona_dir=persona)
    assert r.outcome == "restored" and p.exists()
    assert not (persona / LOG).exists() and not (persona / "damaged_files").exists() and not (home / LOG).exists()


def test_a_neither_root_file_with_a_heal_in_progress_marker_is_refused_after_the_wait(elsewhere):
    """Accepted edge (json_io._missing): the wait takes an existing .heal.lock; the root order still runs before any install."""
    p = elsewhere / "s.json"
    (elsewhere / "s.json.bak1").write_bytes(b'{"b": 2}')
    (elsewhere / "s.json.heal.lock").write_bytes(b"")
    with pytest.raises(jio.JsonFileError) as exc:
        jio.read_json_result(p, default=dict, recover=RESTORE)
    assert exc.value.kind == "io" and not p.exists() and (elsewhere / "s.json.bak1").read_bytes() == b'{"b": 2}'
