"""#611: what a `nell` command logs reaches the terminal as one line each; the tracebacks go to cli.log.

These run the CLI as a real process, in the form the installed launcher uses: inside pytest the root logger carries
pytest's own handlers, so a test in this process never sees what a terminal shows.
"""

from __future__ import annotations

import io
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from brain import cli_logging
from brain.paths import RUNTIME_LOG_MAX_BYTES

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = "import sys; from brain.cli import main; sys.exit(main())"


def _env(home: Path) -> dict[str, str]:
    return {**os.environ, "KINDLED_HOME": str(home), "PYTHONIOENCODING": "utf-8"}


def _python(home: Path, code: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code, *args],
        cwd=ROOT, env=_env(home), capture_output=True, text=True, encoding="utf-8", timeout=120,
    )


def _persona_with_unreadable_candidates(home: Path) -> None:
    """The #502 case: the soul-candidate reads fail, so the sweep stops and the loader logs each failure's traceback."""
    (home / "personas" / "canary" / "soul_candidates.jsonl").mkdir(parents=True)


def test_dedup_sweep_shows_one_line_per_warning_and_saves_the_tracebacks(tmp_path: Path) -> None:
    _persona_with_unreadable_candidates(tmp_path)

    done = _python(tmp_path, LAUNCHER, "dedup-sweep", "--persona", "canary")

    assert done.returncode == 1, done.stderr
    assert "Traceback" not in done.stderr
    *warnings, closing = done.stderr.splitlines()
    assert closing.startswith("dedup-sweep stopped, nothing was deleted: ")
    assert warnings and all(line.startswith("WARNING: ") for line in warnings), done.stderr
    assert "WARNING" not in done.stdout
    saved = (tmp_path / "logs" / "cli.log").read_text(encoding="utf-8")
    assert "Traceback (most recent call last)" in saved
    for line in warnings:
        assert line.removeprefix("WARNING: ") in saved


def test_repeated_main_calls_do_not_stack_and_a_multi_line_message_is_one_line(tmp_path: Path) -> None:
    done = _python(
        tmp_path,
        "import logging; from brain.cli import main\n"
        "before = list(logging.getLogger().handlers)\n"
        "main(['personas']); main(['personas'])\n"
        "assert logging.getLogger().handlers == before\n"
        "logging.getLogger('x').warning('first\\r\\n\\n  second %s', 'é')\n",
    )

    assert done.returncode == 0, done.stderr
    assert done.stderr == "WARNING: first second é\n"
    assert (tmp_path / "logs" / "cli.log").read_text(encoding="utf-8").count("second é") == 1


def test_a_terminal_is_told_once_where_the_details_are(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a terminal: the app shows what `nell` prints on stderr as its own error text."""
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    shown = {}
    for terminal in (True, False):
        stream = io.StringIO()
        monkeypatch.setattr(stream, "isatty", lambda terminal=terminal: terminal, raising=False)
        monkeypatch.setattr(sys, "stderr", stream)
        handler = cli_logging._CliHandler()
        for text in ("first", "second"):
            handler.emit(logging.LogRecord("x", logging.WARNING, __file__, 1, text, None, None))
        shown[terminal] = stream.getvalue().splitlines()

    assert shown[False] == ["WARNING: first", "WARNING: second"]
    assert shown[True] == ["WARNING: first", f"(details in {tmp_path / 'logs' / 'cli.log'})", "WARNING: second"]


@pytest.mark.no_base_failure(reason="the line that names cli.log is new; it must not name a file that was not written")
def test_a_terminal_is_not_sent_to_a_file_that_was_not_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "logs").write_text("a file where the folder should be", encoding="utf-8")
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys, "stderr", stream)

    cli_logging._CliHandler().emit(logging.LogRecord("x", logging.WARNING, __file__, 1, "first", None, None))

    assert "could not write the details" in stream.getvalue() and "(details in" not in stream.getvalue()


@pytest.mark.no_base_failure(reason="the terminal check for the line that names cli.log is new; it must not raise")
def test_a_closed_stderr_does_not_end_the_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    stream = io.StringIO()
    stream.close()
    monkeypatch.setattr(sys, "stderr", stream)

    cli_logging._CliHandler().emit(logging.LogRecord("x", logging.WARNING, __file__, 1, "first", None, None))

    assert "first" in (tmp_path / "logs" / "cli.log").read_text(encoding="utf-8")


def test_an_unwritable_log_folder_does_not_break_the_command(tmp_path: Path) -> None:
    _persona_with_unreadable_candidates(tmp_path)
    (tmp_path / "logs").write_text("a file where the folder should be", encoding="utf-8")

    done = _python(tmp_path, LAUNCHER, "dedup-sweep", "--persona", "canary")

    assert done.returncode == 1, done.stderr
    assert "Traceback" not in done.stderr
    assert done.stderr.count("WARNING: dedup_sweep: could not load") > 1  # every warning still shows
    assert done.stderr.count("could not write the details to") == 1  # said once, not once per warning
    assert done.stderr.splitlines()[-1].startswith("dedup-sweep stopped, nothing was deleted: ")


def test_an_unknown_log_folder_is_said_once_without_a_traceback(tmp_path: Path) -> None:
    done = _python(
        tmp_path,
        "import logging; from brain import cli_logging; cli_logging.install()\n"
        "def no_home(): raise RuntimeError('Could not determine home directory.')\n"
        "cli_logging.get_log_dir = no_home\n"
        "for name in ('first', 'second'): logging.getLogger('x').warning('the %s record', name)\n",
    )

    assert done.returncode == 0, done.stderr
    assert done.stderr.splitlines() == [
        "WARNING: the first record",
        "WARNING: could not write the details to cli.log: RuntimeError",
        "WARNING: the second record",
    ]


def test_a_log_whose_last_line_was_cut_off_still_takes_the_next_record(tmp_path: Path) -> None:
    """The append itself warns about the cut-off line while it holds the file's lock; that warning must not wait for it."""
    log = tmp_path / "logs" / "cli.log"
    log.parent.mkdir()
    log.write_text("cut off", encoding="utf-8")

    done = _python(
        tmp_path,
        "import faulthandler, logging; faulthandler.dump_traceback_later(20, exit=True)\n"
        "from brain import cli_logging; cli_logging.install()\n"
        "logging.getLogger('x').warning('the next record')\n",
    )

    assert done.returncode == 0, done.stderr
    shown = done.stderr.splitlines()
    assert shown[0] == "WARNING: the next record" and "torn record" in shown[1] and len(shown) == 2, done.stderr
    assert log.read_text(encoding="utf-8").splitlines()[0] == "cut off"
    assert log.read_text(encoding="utf-8").count("the next record") == 1


def test_text_that_utf8_cannot_hold_is_escaped_and_later_records_are_still_saved(tmp_path: Path) -> None:
    """A file name with undecodable bytes reaches a message as a lone surrogate."""
    code = (
        "import logging; from brain import cli_logging; cli_logging.install()\n"
        "logging.getLogger('x').warning('bad file %s', 'a\\udce9b')\n"
        "logging.getLogger('x').warning('the next record')\n"
    )
    shown = {}
    for encoding in ("utf-8", "cp1252"):  # cp1252: a Windows console
        env = {**_env(tmp_path), "PYTHONIOENCODING": encoding}
        shown[encoding] = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, encoding=encoding, timeout=120
        ).stderr

    expected = "WARNING: bad file a\\udce9b\nWARNING: the next record\n"
    assert shown == {"utf-8": expected, "cp1252": expected}
    saved = (tmp_path / "logs" / "cli.log").read_text(encoding="utf-8")
    assert (saved.count("bad file a\\udce9b"), saved.count("the next record")) == (2, 2)


def test_records_are_saved_when_nobody_reads_stderr_any_more(tmp_path: Path) -> None:
    """`nell ... 2>&1 | head -1`: the reader is gone, so every print to stderr fails."""
    _python(
        tmp_path,
        "import logging, os; from brain import cli_logging; cli_logging.install()\n"
        "read_end, write_end = os.pipe(); os.close(read_end); os.dup2(write_end, 2)\n"
        "for name in ('first', 'second'): logging.getLogger('x').warning('the %s record', name)\n",
    )

    saved = (tmp_path / "logs" / "cli.log").read_text(encoding="utf-8")
    assert (saved.count("the first record"), saved.count("the second record")) == (1, 1)


def test_several_processes_share_one_bounded_log(tmp_path: Path) -> None:
    log = tmp_path / "logs" / "cli.log"
    log.parent.mkdir()
    log.write_bytes(b"x" * RUNTIME_LOG_MAX_BYTES + b"\n")
    code = (
        "import logging, sys; from brain import cli_logging; cli_logging.install()\n"
        "for i in range(10): logging.getLogger('x').warning('record %s-%d.', sys.argv[1], i)\n"
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", code, tag], cwd=ROOT, env=_env(tmp_path), stderr=subprocess.PIPE)
        for tag in ("a", "b", "c")
    ]
    errs = [p.communicate(timeout=120)[1] for p in procs]

    assert [p.returncode for p in procs] == [0, 0, 0], errs
    assert log.stat().st_size < RUNTIME_LOG_MAX_BYTES
    saved = [line.rsplit(" ", 1)[1] for line in log.read_text(encoding="utf-8").splitlines()]
    assert sorted(saved) == sorted(f"{tag}-{i}." for tag in "abc" for i in range(10))
    assert [p.name for p in log.parent.glob("cli.log.*.gz")] == ["cli.log.1.gz"]


def test_once_the_bridge_runtime_log_is_attached_records_go_only_there(tmp_path: Path) -> None:
    done = _python(
        tmp_path,
        "import logging; from pathlib import Path; from brain.bridge import runner; from brain.cli import main\n"
        "main(['personas'])\n"
        "logging.getLogger('x').warning('before the bridge')\n"
        "runner._setup_runtime_logging(Path('canary'))\n"
        "logging.getLogger('x').warning('inside the bridge')\n",
    )

    assert done.returncode == 0, done.stderr
    assert done.stderr == "WARNING: before the bridge\n"
    cli_log = (tmp_path / "logs" / "cli.log").read_text(encoding="utf-8")
    runtime = (tmp_path / "logs" / "runtime-canary.log").read_text(encoding="utf-8")
    assert "before the bridge" in cli_log and "inside the bridge" not in cli_log
    assert runtime.count("inside the bridge") == 1


@pytest.mark.no_base_failure(reason="guards what must stay as it was: a command that logs nothing stays quiet")
def test_a_command_that_logs_nothing_prints_nothing_extra_and_makes_no_file(tmp_path: Path) -> None:
    (tmp_path / "personas" / "canary").mkdir(parents=True)

    done = _python(tmp_path, LAUNCHER, "personas")

    assert (done.returncode, done.stderr) == (0, "")
    assert "canary" in done.stdout
    assert not (tmp_path / "logs").exists()
