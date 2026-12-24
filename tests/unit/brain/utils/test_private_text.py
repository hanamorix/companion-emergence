"""#930: SQLite quotes the text of a row that is not valid UTF-8 in its error message; no log text may repeat it."""

from __future__ import annotations

import io
import json
import logging
import sys
import time
import traceback

import pytest

from brain.utils import private_text
from tests.damaged_row import DAMAGED, SECRET, damaged_error, select_damaged

CLEAN = "Could not decode to UTF-8 column 'content' with text (left out)"


class _WrapperError(Exception):
    """Like `EngineStartupError`: repeats its cause's message in its own."""

    def __init__(self, what: str, cause: BaseException) -> None:
        super().__init__(what, cause)
        self.what, self.cause = what, cause

    def __str__(self) -> str:
        return f"{self.what}: {self.cause}"


def _raised(raise_it) -> BaseException:  # noqa: ANN001
    try:
        raise_it()
    except BaseException as exc:  # noqa: BLE001
        return exc
    raise AssertionError


def _wrapped() -> None:
    try:
        select_damaged()
    except Exception as exc:
        raise _WrapperError("the first rebuild", exc) from exc


def _record(msg: object, *args: object, exc: BaseException | None = None) -> logging.LogRecord:
    info = (type(exc), exc, exc.__traceback__) if exc is not None else None
    return logging.LogRecord("x", logging.ERROR, __file__, 1, msg, args, info)


def _guarded(stream: io.StringIO) -> logging.Handler:
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    private_text.guard_handler(handler)
    return handler


def test_only_the_text_is_replaced_and_everything_after_it_stays() -> None:
    exc = _raised(_wrapped)
    shown = private_text.traceback_text(exc)

    expected = "".join(traceback.format_exception(exc)).replace(str(damaged_error()), CLEAN)
    assert shown == expected
    assert SECRET not in shown
    assert shown.endswith(f"_WrapperError: the first rebuild: {CLEAN}\n")
    assert f"sqlite3.OperationalError: {CLEAN}\n\nThe above exception was the direct cause" in shown
    assert private_text.exception_text(exc) == f"the first rebuild: {CLEAN}"


def test_the_text_is_found_through_the_line_prefixes_of_nested_exception_groups() -> None:
    def fail() -> None:
        raise ExceptionGroup("outer", [ValueError("fine"), ExceptionGroup("inner", [damaged_error(), _raised(_wrapped)])])

    shown = private_text.traceback_text(_raised(fail))

    assert SECRET not in shown
    assert shown.count(CLEAN) == 3
    assert "ValueError: fine" in shown and "_WrapperError: the first rebuild" in shown
    assert shown.endswith("+------------------------------------\n")  # nothing after the text was lost


def test_a_cycle_in_the_exception_chain_ends() -> None:
    first, second = damaged_error(), ValueError("second")
    first.__context__, second.__context__ = second, first
    assert private_text.redact(f"{first} <- kept", second) == f"{CLEAN} <- kept"


def test_an_error_held_only_as_an_argument_and_its_repr_are_replaced_exactly() -> None:
    holder = ValueError("rebuild", damaged_error())
    escaped = CLEAN.replace("'", "\\'")
    assert private_text.redact(f"{holder} <- kept", holder) == f"('rebuild', OperationalError('{escaped}')) <- kept"


def test_text_without_its_exception_is_cut_by_length_and_the_rest_stays() -> None:
    """No exception to compare with, so nothing says where the text ends: as much goes as the message can hold, and no more."""
    rest = "".join(f"line {n}\n" for n in range(60))
    shown = private_text.redact(f"before: {damaged_error()}\n{rest}")

    assert SECRET not in shown
    assert shown.startswith(f"before: {CLEAN}")
    assert shown.endswith(rest[200:])


@pytest.mark.parametrize("raw", [
    b"\xff" + b"Z" * 600,
    b"\x01'\"" * 44 + b"\xff" + b"Z" * 600,
    b"\\\\n\\x41" * 14 + b" \xff" + b"Z" * 600,
    b"\n\r\n\x0b\x1e | " * 12 + b" \xff" + b"Z" * 600,
], ids=["long", "control", "backslash", "breaks"])
def test_a_long_text_loses_its_closing_quote_and_is_still_left_out_in_every_spelling(raw: bytes) -> None:
    """SQLite's driver cuts the message at 198 characters. An escaped spelling is longer than that, and must go as a whole."""
    exc = damaged_error(raw, "c")  # a short column name leaves the text the most room
    assert len(str(exc)) == 198 and str(exc).endswith("ZZ")

    group = "".join(traceback.format_exception(ExceptionGroup("g", [ExceptionGroup("h", [exc])])))
    spellings = [str(exc), repr(exc), repr(KeyError(str(exc))), repr(repr(exc)), json.dumps(str(exc)), json.dumps(repr(exc)), group]
    for known in ((), (exc,)):
        leaks = [s for s in spellings if "Z" in private_text.redact(s, *known)]
        assert not leaks, (known, leaks)


def test_the_longer_of_two_messages_is_not_left_half_replaced() -> None:
    short, long = damaged_error(b"it\xff"), damaged_error(b"it\xff' zqsecret")
    for errors in ((short, long), (long, short)):
        assert private_text.redact(f"{long} / {short} end", *errors) == f"{CLEAN} / {CLEAN} end"


@pytest.mark.parametrize("known", [(), (1,)], ids=["neither known", "only the second known"])
def test_two_messages_in_one_line_both_lose_their_text(known: tuple[int, ...]) -> None:
    errors = [damaged_error(b"zqsecret one \xff"), damaged_error(b"zqsecret two \xff")]
    shown = private_text.redact(f"{errors[0]}; {errors[1]}", *(errors[i] for i in known))
    assert SECRET not in shown
    assert shown.count(CLEAN) == 2


def test_a_text_that_quotes_the_start_of_such_a_message_is_not_taken_for_a_column_name() -> None:
    quoting = damaged_error(b"Could not decode to UTF-8 column 'zqsecret \xff")
    assert SECRET not in private_text.redact(f"{quoting}; {damaged_error()}")


def test_a_long_hostile_text_is_cleaned_quickly() -> None:
    """Logging runs on the bridge's threads. This took several seconds when each backslash was tried as the name's end."""
    text = "Could not decode to UTF-8 column '" * 28 + "\\" * 100_000
    start = time.process_time()
    private_text.redact(text)
    assert time.process_time() - start < 1.0


def test_ordinary_text_is_returned_as_it_is_without_looking_at_the_exception() -> None:
    class UntouchableError(Exception):
        @property
        def args(self) -> tuple:  # type: ignore[override]
            raise AssertionError("an ordinary line must not walk the exception")

    text = "nothing private\nwith text 'x'"
    assert private_text.redact(text, UntouchableError()) is text


def test_a_failure_while_cleaning_neither_raises_nor_leaks() -> None:
    class OddError(Exception):
        @property
        def args(self) -> tuple:  # type: ignore[override]
            raise RuntimeError("no args")

    shown = private_text.redact(f"before {damaged_error()}", OddError())
    assert shown.startswith("before Could not decode to UTF-8") and SECRET not in shown


def test_a_guarded_handler_cleans_the_message_its_arguments_and_a_traceback_another_handler_has_cached() -> None:
    exc = _raised(_wrapped)
    record = _record("failed (%s: %s); start-up stops", type(exc).__name__, exc, exc=exc)
    plain, guarded = io.StringIO(), io.StringIO()
    logging.StreamHandler(plain).emit(record)  # caches the traceback on the record, text included
    assert record.exc_text and SECRET in record.exc_text
    _guarded(guarded).emit(record)

    shown = guarded.getvalue()
    assert SECRET not in shown
    assert shown.startswith(f"ERROR failed (_WrapperError: the first rebuild: {CLEAN}); start-up stops\nTraceback")
    assert f'File "{select_damaged.__code__.co_filename}", line ' in shown and "in select_damaged" in shown


def test_text_logged_inside_the_except_block_is_cut_exactly() -> None:
    stream = io.StringIO()
    try:
        select_damaged()
    except Exception as exc:  # noqa: BLE001
        _guarded(stream).emit(_record(f"read failed: {exc}; going on"))
    assert stream.getvalue() == f"ERROR read failed: {CLEAN}; going on\n"


def test_guarding_a_handler_twice_changes_nothing_more() -> None:
    handler = _guarded(io.StringIO())
    before = (handler.formatter, handler.handleError)
    private_text.guard_handler(handler)
    assert (handler.formatter, handler.handleError) == before


def test_the_report_of_a_record_that_could_not_be_written_is_clean_too(capsys: pytest.CaptureFixture[str]) -> None:
    """`logging` prints the traceback, message and arguments of a record it could not write to stderr, a file for a service."""
    stream = io.StringIO()
    handler = _guarded(stream)
    stream.close()
    try:
        select_damaged()
    except Exception as exc:  # noqa: BLE001
        handler.emit(_record("read failed: %s", exc))
    shown = capsys.readouterr().err
    assert SECRET not in shown
    assert "--- Logging error ---" in shown and "ValueError: I/O operation on closed file" in shown
    assert "read failed" in shown and CLEAN in shown

    handler.emit(_record("nothing private"))
    assert "Call stack:" in capsys.readouterr().err  # logging's own report, unchanged

    class Unprintable:
        def __repr__(self) -> str:
            raise RuntimeError("no repr")

    handler.emit(_record("read failed: %s", Unprintable()))
    assert "RuntimeError: no repr" in capsys.readouterr().err  # reported, not swallowed


def test_the_hooks_print_an_uncaught_error_clean_and_leave_every_other_one_to_the_hook_before_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import threading

    seen: list[object] = []
    monkeypatch.setattr(sys, "excepthook", lambda *args: seen.append(args[1]))
    monkeypatch.setattr(threading, "excepthook", lambda args: seen.append(args.exc_value))
    monkeypatch.setattr(logging, "lastResort", logging.StreamHandler(io.StringIO()))
    private_text.guard_stderr()
    hooks = (sys.excepthook, threading.excepthook)
    private_text.guard_stderr()
    assert (sys.excepthook, threading.excepthook) == hooks

    ordinary = ValueError("ordinary")
    sys.excepthook(ValueError, ordinary, None)
    sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)
    assert seen[0] is ordinary and len(seen) == 2 and capsys.readouterr().err == ""

    exc = _raised(_wrapped)
    sys.excepthook(type(exc), exc, exc.__traceback__)
    assert capsys.readouterr().err == private_text.traceback_text(exc)

    thread = threading.Thread(target=select_damaged, name="reader")
    thread.start()
    thread.join()
    shown = capsys.readouterr().err
    assert shown.startswith("Exception in thread reader:\nTraceback") and shown.endswith(f"OperationalError: {CLEAN}\n")
    assert len(seen) == 2


def test_the_fixture_text_is_quoted_whole_by_this_python() -> None:
    """The wording the cleaning looks for, from the real driver: a Python that changes it must fail here, not leak."""
    message = str(damaged_error())
    text = DAMAGED.decode("ascii", "replace")
    assert message == f"Could not decode to UTF-8 column 'content' with text '{text}'"
    assert private_text.redact(message) == CLEAN
