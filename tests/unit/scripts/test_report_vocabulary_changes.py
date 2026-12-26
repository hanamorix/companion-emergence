"""scripts/report_vocabulary_changes.py - what loading would change in a vocabulary file, reported from a copy (#793).

Every file here is generated: a persona folder in a temp KINDLED_HOME holding a vocabulary file with each kind of damage the
loader and the repair still act on.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import socket
import sqlite3
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "report_vocabulary_changes.py"


@pytest.fixture
def mod():
    spec = importlib.util.spec_from_file_location("report_vocabulary_changes_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _entry(name: str, description: str, days: float) -> dict:
    return {
        "name": name,
        "description": description,
        "category": "persona_extension",
        "decay_half_life_days": days,
        "intensity_clamp": 10.0,
    }


def _damaged_entries() -> list[dict]:
    from brain.health.reconstruct import PLACEHOLDER_DESCRIPTION

    return [
        _entry("Quiet-Zorble", PLACEHOLDER_DESCRIPTION, 3.0),  # first spelling of a twin pair
        _entry("quiet_zorble", "secretdescription of the zorble", 40.0),  # the twin with a real description
        _entry("joy", "secretdescription of a core feeling", 9.0),
        _entry("stubwug", PLACEHOLDER_DESCRIPTION, 1.0),  # the old stub half-life
        {"name": "halfblank", "description": "secretdescription with no half-life"},
        _entry("oddsecretcat", "secretdescription", 2.0) | {"category": "secretcategory", "secretfield": "secretvalue"},
        # skipped by the loader, so its shape is printed: the custom field's name must not be
        _entry("oddsecretdays", "secretdescription", 2.0) | {"decay_half_life_days": "secretdays", "secretfield": 1},
    ]


def _persona(tmp_path: Path, monkeypatch, register_feelings) -> Path:
    """A persona folder under a temp KINDLED_HOME, its memories naming one feeling the vocabulary file does not hold."""
    from brain.memory.store import Memory, MemoryStore

    home = tmp_path / "home"
    monkeypatch.setenv("KINDLED_HOME", str(home))
    persona = home / "personas" / "test"
    persona.mkdir(parents=True)

    build = tmp_path / "build"
    build.mkdir()
    register_feelings("orphanfizz", persona_dir=build)  # a memory write discards a name its vocabulary file does not hold
    store = MemoryStore(build / "memories.db")
    try:
        store.create(Memory.create_new(content="a thing", memory_type="event", domain="us", emotions={"orphanfizz": 4.0}))
    finally:
        store.close()
    (persona / "memories.db").write_bytes((build / "memories.db").read_bytes())

    path = persona / "emotion_vocabulary.json"
    path.write_text(json.dumps({"version": 1, "emotions": _damaged_entries()}), encoding="utf-8")
    return path


def _tree(folder: Path) -> dict[str, bytes | None]:
    return {
        p.relative_to(folder).as_posix(): p.read_bytes() if p.is_file() else None for p in sorted(folder.rglob("*"))
    }


def _section(out: str, title: str) -> str:
    return out.split(f"## {title}")[1].split("\n## ")[0]


def test_reports_every_kind_of_change_and_leaves_the_folder_byte_identical(
    mod, tmp_path, monkeypatch, capsys, register_feelings
):
    path = _persona(tmp_path, monkeypatch, register_feelings)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))

    def no_network(*args, **kwargs):
        raise AssertionError("the script opened a socket")

    monkeypatch.setattr(socket, "socket", no_network)
    before = _tree(path.parent)

    code = mod.main([str(path), "--live"])

    out = capsys.readouterr().out
    assert code == 0, out
    assert _tree(path.parent) == before
    assert not list(scratch.iterdir()), "the copy was left behind"
    changed = _section(out, "Entries changed")
    assert "stubwug" in changed and "decay_half_life_days: 1.0 -> 14.0" in changed
    assert 'name: "quiet_zorble" -> "Quiet-Zorble"' in changed
    dropped = _section(out, "Entries dropped or merged")
    assert "joy" in dropped and "merged into" in dropped
    assert "orphanfizz" in _section(out, "Entries added")
    half = _section(out, "Engine half-life changes")
    assert "quiet_zorble: 3.0 -> 40.0" in half and "stubwug: 1.0 -> 14.0" in half
    skipped = _section(out, "Entries the loader skips")
    assert "halfblank" in skipped and "category" in skipped
    assert "core feeling" in skipped and "repeats an earlier name" in skipped
    assert "not run here" in _section(out, "Model step")


def test_shapes_only_prints_no_name_description_or_path(mod, tmp_path, monkeypatch, capsys, register_feelings):
    path = _persona(tmp_path, monkeypatch, register_feelings)

    code = mod.main([str(path), "--live", "--shapes-only"])

    captured = capsys.readouterr()
    text = captured.out + captured.err
    assert code == 0, text
    for private in ("zorble", "Zorble", "stubwug", "halfblank", "orphanfizz", "secret", str(tmp_path)):
        assert private not in text, private
    assert "decay_half_life_days: number -> number" in _section(captured.out, "Entries changed")
    assert "Entries added: 1" in captured.out
    assert "2 longer, 0 shorter" in _section(captured.out, "Engine half-life changes")


def test_a_damaged_file_reports_the_restore_from_a_backup(mod, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path / "home"))
    folder = tmp_path / "copied"
    folder.mkdir()
    path = folder / "vocabulary-copy.json"  # a copy the owner renamed, outside the home directory: no --live needed
    path.write_text("{ not json", encoding="utf-8")
    good = {"version": 1, "emotions": [_entry("backupblorp", "from the backup", 5.0)]}
    (folder / "vocabulary-copy.json.bak1").write_text(json.dumps(good), encoding="utf-8")
    before = _tree(folder)

    code = mod.main([str(path)])

    out = capsys.readouterr().out
    assert code == 0, out
    assert _tree(folder) == before
    assert "damaged (malformed)" in out and "restored_from_bak1" in out
    assert "backupblorp" in _section(out, "Entries added")
    assert "memories.db: not checked" in out


def test_a_file_under_the_home_directory_needs_live(mod, tmp_path, monkeypatch, capsys, register_feelings):
    path = _persona(tmp_path, monkeypatch, register_feelings)
    before = _tree(path.parent)

    code = mod.main([str(path)])

    captured = capsys.readouterr()
    assert code == 1
    assert "--live" in captured.err and captured.out == ""
    assert _tree(path.parent) == before


def _run(mod, capsys, *argv: str) -> tuple[int, str, str]:
    code = mod.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _outside(tmp_path: Path, monkeypatch, entries: list[dict]) -> Path:
    """A vocabulary file in a folder of its own, outside the home directory."""
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path / "home"))
    folder = tmp_path / "copied"
    folder.mkdir()
    path = folder / "emotion_vocabulary.json"
    path.write_text(json.dumps({"version": 1, "emotions": entries}), encoding="utf-8")
    return path


def test_a_nan_anywhere_is_reported_as_blocking_every_write(mod, tmp_path, monkeypatch, capsys):
    # in a field the loader does not judge, so the entry stays and every write of the file meets it
    path = _outside(tmp_path, monkeypatch, [_entry("secretnan", "d", 3.0) | {"secretfield": float("nan")}])

    code, out, _err = _run(mod, capsys, str(path), "--shapes-only")

    assert code == 0, out
    if "entries_left_out" in out:  # #881's load takes the whole entry out, so no NaN is left to block a write
        assert _section(out, "Entries dropped or merged").startswith(": 1")
        return
    problems = _section(out, "Problems")
    assert problems.startswith(": 1") and "NaN or infinity" in problems, problems


def test_unusual_values_in_the_file_are_counted_by_shape(mod, tmp_path, monkeypatch, capsys):
    path = _outside(
        tmp_path,
        monkeypatch,
        [
            _entry("secretinf", "d", float("inf")),
            _entry("secretneg", "d", -3.0),
            _entry("secretclamp", "d", 3.0) | {"intensity_clamp": 0},
            _entry("secretnull", None, 3.0),
            _entry("secretblank", "  ", 3.0),
            _entry("secretcat", "d", 3.0) | {"category": "secretcategory"},
            _entry("secretfine", "d", 3.0) | {"decay_half_life_days": None},  # null is "never fades", not unusual
        ],
    )

    code, out, _err = _run(mod, capsys, str(path), "--shapes-only")

    assert code == 0, out
    assert _section(out, "Unusual values in the file").strip().splitlines() == [
        ": 6",
        "- 1 x category: text",
        "- 1 x decay_half_life_days: NaN or infinity",
        "- 1 x decay_half_life_days: number, 0 or below",
        "- 1 x description: blank text",
        "- 1 x description: null",
        "- 1 x intensity_clamp: number, 0 or below",
    ]
    assert "secret" not in out


def test_shapes_only_errors_never_print_a_path_or_a_value(mod, tmp_path, monkeypatch, capsys):
    path = _outside(tmp_path, monkeypatch, [_entry("secretname", "d", 3.0)])

    outputs = []
    for argv in (
        ["--shapes-only", str(path), "secret rest of an unquoted path"],
        ["--shapes-only", f"--live={path}"],
    ):
        with pytest.raises(SystemExit) as stop:
            mod.main(argv)
        assert stop.value.code == 2
        outputs.append(capsys.readouterr())
    code, out, err = _run(mod, capsys, str(path.parent / "secretmissing.json"), "--shapes-only")
    assert code == 1
    assert "not a file" in err and "secret" not in out + err and str(tmp_path) not in out + err

    def explode(*args, **kwargs):
        raise ValueError(f"secretvalue at {path}")

    monkeypatch.setattr(mod, "compare", explode)
    code, out, err = _run(mod, capsys, str(path), "--shapes-only")
    assert code == 1
    assert "FAILED: ValueError" in err and "secret" not in out + err and str(tmp_path) not in out + err

    for captured in outputs:
        text = captured.out + captured.err
        assert "quotes" in text and "secret" not in text and str(tmp_path) not in text


def test_a_changed_custom_field_is_not_named_in_shapes(mod):
    """No step of today's app changes a custom field, so the printer is asked directly."""
    lines = mod.report([{"name": "a", "secretfield": 1}], [{"name": "a", "secretfield": 2}], [], [], shapes=True)

    text = "\n".join(lines)
    assert "other field: number -> number" in text and "secret" not in text


def test_a_wal_with_content_leaves_memories_out_and_says_so(mod, tmp_path, monkeypatch, capsys, register_feelings):
    path = _persona(tmp_path, monkeypatch, register_feelings)
    (path.parent / "memories.db-wal").write_bytes(b"not yet in the database")
    before = _tree(path.parent)

    code, out, _err = _run(mod, capsys, str(path), "--live")

    assert code == 0, out
    assert "memories.db: not checked, its -wal file has content" in out
    assert "orphanfizz" not in out
    assert _tree(path.parent) == before


def test_the_apps_code_runs_with_the_copy_as_its_data_home(mod, tmp_path, monkeypatch, capsys):
    from brain.paths import get_home

    path = _outside(tmp_path, monkeypatch, [_entry("plainname", "d", 3.0)])
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    home = os.environ["KINDLED_HOME"]
    seen: list[tuple[Path, Path]] = []
    real = mod.load_persona_vocabulary_with_anomaly

    def spy(copy, **kwargs):
        seen.append((get_home(), Path(copy)))
        return real(copy, **kwargs)

    monkeypatch.setattr(mod, "load_persona_vocabulary_with_anomaly", spy)

    code, out, _err = _run(mod, capsys, str(path))

    assert code == 0, out
    assert seen
    for data_home, copy in seen:
        assert data_home.is_relative_to(scratch.resolve()) and copy.resolve().is_relative_to(data_home)
    assert os.environ["KINDLED_HOME"] == home


def test_a_damaged_memories_db_leaves_memories_out_and_still_reports(mod, tmp_path, monkeypatch, capsys):
    path = _outside(tmp_path, monkeypatch, [_entry("joy", "d", 3.0)])
    (path.parent / "memories.db").write_bytes(b"this is not a database " * 200)
    before = _tree(path.parent)

    code, out, _err = _run(mod, capsys, str(path))

    assert code == 0, out
    assert "memories.db: not checked, it could not be read" in out
    assert "joy" in _section(out, "Entries dropped or merged")
    assert _tree(path.parent) == before


def test_a_name_only_the_saved_emotion_state_holds_is_reported_as_added(mod, tmp_path, monkeypatch, capsys):
    from brain.emotion import engine_files
    from brain.emotion.engine_utils import Average, EmotionState, EngineState

    path = _outside(tmp_path, monkeypatch, [_entry("plainname", "d", 3.0)])
    state = EngineState(saved_at=datetime(2026, 5, 1, tzinfo=UTC))
    state.emotions["statewhim"] = EmotionState(short=Average(4.0, 1.0), long=Average(4.0, 1.0))
    engine_files.save_state(path.parent, state, verify=True)
    before = _tree(path.parent)

    code, out, _err = _run(mod, capsys, str(path))

    assert code == 0, out
    assert "statewhim" in _section(out, "Entries added")
    assert _tree(path.parent) == before


def test_a_stop_signal_still_removes_the_private_copy(mod, tmp_path, monkeypatch, capsys):
    path = _outside(tmp_path, monkeypatch, [_entry("plainname", "d", 3.0)])
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    before = signal.getsignal(signal.SIGTERM)

    def stop(*args, **kwargs):
        assert signal.getsignal(signal.SIGTERM) not in (signal.SIG_DFL, signal.SIG_IGN, before)  # never raise it unhandled
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(mod, "compare", stop)

    with pytest.raises(SystemExit) as stopped:
        mod.main([str(path)])

    assert stopped.value.code == 128 + signal.SIGTERM
    assert not list(scratch.iterdir())
    assert signal.getsignal(signal.SIGTERM) == before


def test_a_reset_vocabulary_skips_the_saved_state_names_as_the_bridge_does(mod, tmp_path, monkeypatch, capsys):
    from brain.emotion import engine_files
    from brain.emotion.engine_utils import Average, EmotionState, EngineState

    path = _outside(tmp_path, monkeypatch, [])
    path.write_text("{ not json", encoding="utf-8")  # no backup: loading resets the file
    state = EngineState(saved_at=datetime(2026, 5, 1, tzinfo=UTC))
    state.emotions["statewhim"] = EmotionState(short=Average(4.0, 1.0), long=Average(4.0, 1.0))
    engine_files.save_state(path.parent, state, verify=True)

    code, out, _err = _run(mod, capsys, str(path))

    assert code == 0, out
    assert "reset_to_default" in out
    assert "statewhim" not in out


def _scratch(tmp_path: Path, monkeypatch) -> Path:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    return scratch


def test_ctrl_c_while_a_bad_entry_is_handled_prints_no_traceback(mod, tmp_path, monkeypatch, capsys):
    path = _outside(tmp_path, monkeypatch, [_entry("plainname", "d", 3.0)])
    scratch = _scratch(tmp_path, monkeypatch)

    def interrupted(*args, **kwargs):
        try:
            float("secretdays")
        except ValueError:
            raise KeyboardInterrupt  # noqa: B904 - the chain is the point: its traceback would quote the value

    monkeypatch.setattr(mod, "compare", interrupted)

    try:
        code, out, err = _run(mod, capsys, str(path), "--shapes-only")
    except KeyboardInterrupt:
        pytest.fail("Ctrl-C was not caught")

    assert (code, out, err) == (130, "", "report_vocabulary_changes: stopped\n")
    assert not list(scratch.iterdir())


def test_a_second_signal_cannot_interrupt_the_clean_up(mod, tmp_path, monkeypatch, capsys):
    path = _outside(tmp_path, monkeypatch, [_entry("plainname", "d", 3.0)])
    scratch = _scratch(tmp_path, monkeypatch)
    wanted = [signal.SIGTERM, signal.SIGINT]
    before = [signal.getsignal(s) for s in wanted]
    real_rmtree = mod.shutil.rmtree
    during_clean_up: list = []

    def stop(*args, **kwargs):
        assert signal.getsignal(signal.SIGTERM) is not before[0]  # never raise it unhandled
        signal.raise_signal(signal.SIGTERM)

    def rmtree(folder):
        during_clean_up.extend(signal.getsignal(s) for s in wanted)
        real_rmtree(folder)

    monkeypatch.setattr(mod, "compare", stop)
    monkeypatch.setattr(mod.shutil, "rmtree", rmtree)

    with pytest.raises(SystemExit):
        mod.main([str(path)])

    assert during_clean_up == [signal.SIG_IGN, signal.SIG_IGN]
    assert not list(scratch.iterdir())
    assert [signal.getsignal(s) for s in wanted] == before


def test_a_first_signal_cannot_interrupt_the_clean_up_either(mod, tmp_path, monkeypatch, capsys):
    path = _outside(tmp_path, monkeypatch, [_entry("plainname", "d", 3.0)])
    scratch = _scratch(tmp_path, monkeypatch)
    wanted = [signal.SIGTERM, signal.SIGINT]
    before = [signal.getsignal(s) for s in wanted]
    real_reload = mod.vocabulary_file.reload_entries
    during_clean_up: list = []

    def reload_entries(*args):
        if list(scratch.iterdir()):  # the clean-up's first steps, the copy still there
            during_clean_up[:] = [signal.getsignal(s) for s in wanted]
        return real_reload(*args)

    monkeypatch.setattr(mod.vocabulary_file, "reload_entries", reload_entries)

    assert mod.main([str(path)]) == 0

    assert during_clean_up == [signal.SIG_IGN, signal.SIG_IGN]
    assert not list(scratch.iterdir())
    assert [signal.getsignal(s) for s in wanted] == before


def test_a_stop_before_the_clean_up_can_ignore_it_still_removes_the_private_copy(mod, tmp_path, monkeypatch, capsys):
    path = _outside(tmp_path, monkeypatch, [_entry("plainname", "d", 3.0)])
    scratch = _scratch(tmp_path, monkeypatch)
    before = signal.getsignal(signal.SIGTERM)
    real_ignore = mod._ignore_stops
    raised: list = []

    def ignore_stops():
        if not raised:
            raised.append(True)
            assert signal.getsignal(signal.SIGTERM) is not before  # never raise it unhandled
            signal.raise_signal(signal.SIGTERM)
        real_ignore()

    monkeypatch.setattr(mod, "_ignore_stops", ignore_stops)

    with pytest.raises(SystemExit) as stopped:
        mod.main([str(path)])

    assert stopped.value.code == 128 + signal.SIGTERM
    assert not list(scratch.iterdir())
    assert signal.getsignal(signal.SIGTERM) == before


def test_a_file_without_read_permission_is_left_out_and_said_so(mod, tmp_path, monkeypatch, capsys, register_feelings):
    path = _persona(tmp_path, monkeypatch, register_feelings)
    (path.parent / "state").mkdir()
    (path.parent / "state" / "emotion_state.json").write_text("{}", encoding="utf-8")
    (path.parent / "emotion_vocabulary.json.bak1").write_text("{}", encoding="utf-8")
    denied = {"memories.db", "emotion_state.json", "emotion_vocabulary.json.bak1"}
    real_copyfile = mod.shutil.copyfile

    def copyfile(source, target):
        if Path(source).name in denied:  # faked, so the test means the same on Windows and as root
            raise PermissionError(13, "Permission denied", str(source))
        return real_copyfile(source, target)

    monkeypatch.setattr(mod.shutil, "copyfile", copyfile)

    code, out, err = _run(mod, capsys, str(path), "--live", "--shapes-only")

    assert code == 0, out + err
    assert "memories.db: not checked, it could not be read (PermissionError)" in out
    assert "could not read state/emotion_state.json: left out" in out
    assert "could not read emotion_vocabulary.json.bak1: left out" in out
    assert str(tmp_path) not in out + err

    denied.add("emotion_vocabulary.json")  # the file the report is about: nothing to report without it
    code, out, err = _run(mod, capsys, str(path), "--live", "--shapes-only")
    assert code == 1
    assert "FAILED: PermissionError" in err and str(tmp_path) not in out + err


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="Windows has no SIGHUP")
def test_a_hang_up_still_removes_the_private_copy(mod, tmp_path, monkeypatch, capsys):
    path = _outside(tmp_path, monkeypatch, [_entry("plainname", "d", 3.0)])
    scratch = _scratch(tmp_path, monkeypatch)
    before = signal.getsignal(signal.SIGHUP)

    def hang_up(*args, **kwargs):
        assert signal.getsignal(signal.SIGHUP) not in (signal.SIG_DFL, signal.SIG_IGN, before)  # never raise it unhandled
        signal.raise_signal(signal.SIGHUP)

    monkeypatch.setattr(mod, "compare", hang_up)

    with pytest.raises(SystemExit) as stopped:
        mod.main([str(path)])

    assert stopped.value.code == 128 + signal.SIGHUP
    assert not list(scratch.iterdir())


def test_a_database_error_message_stays_out_of_the_header(mod, tmp_path, monkeypatch, capsys, register_feelings):
    path = _persona(tmp_path, monkeypatch, register_feelings)

    def broken(*args, **kwargs):
        raise sqlite3.DatabaseError("secretdberror in a row")

    monkeypatch.setattr(mod, "MemoryStore", broken)

    code, out, err = _run(mod, capsys, str(path), "--live", "--shapes-only")

    assert code == 0, err
    assert "memories.db: not checked, it could not be read (DatabaseError)\n" in out
    assert "secret" not in out + err


def test_a_copy_that_cannot_be_removed_is_reported_without_its_path(mod, tmp_path, monkeypatch, capsys):
    path = _outside(tmp_path, monkeypatch, [_entry("plainname", "d", 3.0)])
    scratch = _scratch(tmp_path, monkeypatch)

    def stuck(folder):
        raise OSError(f"secret reason at {folder}")

    monkeypatch.setattr(mod.shutil, "rmtree", stuck)

    code, out, err = _run(mod, capsys, str(path), "--shapes-only")

    assert code == 0, out
    assert "remove the private copy by hand, a report-vocabulary-* folder" in err
    assert str(scratch) not in out + err and "secret" not in out + err
