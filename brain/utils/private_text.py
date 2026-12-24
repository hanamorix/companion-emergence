"""Keep the text of a database row out of what is written as log text (#930).

When a TEXT value is not valid UTF-8, Python's sqlite3 raises ``OperationalError: Could not decode to UTF-8 column 'content'
with text '<the text>'``. That text is a memory, and every ``logger.exception`` and ``"%s"`` of the error would write it down.
So it is replaced where log text is written, not at each call: the persona's runtime log, ``cli.log``, ``cli-crash.log``, the
error rows in the persona folder, and stderr (a file when a service manager or the app started the process).

Nothing in the message says where the text ends: it can hold quotes, line breaks and lines that look like a traceback's. So the
exact message is taken from the exception itself, wherever it is in the chain, and only that is replaced. Where there is no
exception to ask, everything the message can hold goes, which may take up to ``_MAX_TEXT`` characters after it along.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import sys
import threading
import traceback
from collections.abc import Iterator, Mapping
from contextlib import suppress

_MARKER = "Could not decode to UTF-8"

# The driver builds the message in a fixed buffer (CPython's Modules/_sqlite/cursor.c; at most 198 characters, the closing quote
# lost when it is full), so the text and its closing quote are at most this long. tests/unit/brain/utils/test_private_text.py
# holds the wording and the length against the running Python.
_MAX_TEXT = 198 - len(f"{_MARKER} column '' with text '")

# An exception group puts "  | " in front of every line, and also inside a message with line breaks (`str.splitlines` ones).
_PREFIX = "[ |]*"
# One character of the text as it can appear: a line break with that prefix, an escape of a repr or of JSON (also of one inside
# another, so with any number of backslashes), or itself.
_CHARACTER = rf"(?:(?:\r\n|[\n\r\x0b\x0c\x1c-\x1e]){_PREFIX}|\\+(?:x[0-9a-f]{{2}}|u[0-9a-f]{{4}}|.)?|.)"
# A run of backslashes is tried from its start only: from each of them, a long run took seconds.
_HEAD = rf"{_MARKER} column \\*'(?:(?!{_MARKER}).){{0,1000}}?(?<!\\)\\*' with text \\*'"
# The text ends where another message starts, so that one loses its text too.
_ANY_MESSAGE = rf"{_HEAD}(?:(?!{_HEAD}){_CHARACTER}){{0,{_MAX_TEXT}}}+"


def redact(text: str, *errors: object) -> str:
    """``text`` with the row text of each such message left out; column name, types and traceback stay.

    ``errors`` are the exceptions ``text`` was made from (anything else among them is ignored); their causes, contexts, group
    members and arguments are looked through too, as is the exception being handled. Never raises."""
    if _MARKER not in text:
        return text
    try:
        messages = {spelling for message in _row_messages(*errors, sys.exception()) for spelling in (message, repr(message)[1:-1])}
        exact = [
            _PREFIX.join(re.escape(line) for line in message.splitlines(keepends=True))
            for message in sorted(messages, key=len, reverse=True)  # one message can be the start of another
        ]
        return re.sub("|".join([*exact, _ANY_MESSAGE]), _without_text, text, flags=re.DOTALL)
    except Exception:  # noqa: BLE001 - logging must never raise, and must not fall back to the full text
        return f"{text.partition(_MARKER)[0]}{_MARKER} (the rest is left out)\n"


def _without_text(match: re.Match[str]) -> str:
    return f"{match[0].partition(' with text ')[0]} with text (left out)"


def _row_messages(*errors: object) -> Iterator[str]:
    todo, seen = list(errors), set()
    while todo:
        exc = todo.pop()
        if not isinstance(exc, BaseException) or id(exc) in seen:
            continue
        seen.add(id(exc))
        if isinstance(exc, sqlite3.Error) and " with text " in (message := str(exc)) and message.startswith(_MARKER):
            yield message
        todo += [exc.__cause__, exc.__context__, *exc.args]
        if isinstance(exc, BaseExceptionGroup):
            todo += exc.exceptions


def exception_text(exc: BaseException) -> str:
    """``str(exc)`` for an error row or a log line."""
    return redact(str(exc), exc)


def traceback_text(exc: BaseException) -> str:
    """The whole traceback of ``exc``, as Python prints it."""
    return redact("".join(traceback.format_exception(exc)), exc)


def redact_record(text: str, record: logging.LogRecord) -> str:
    """:func:`redact` for text made from a log record."""
    if _MARKER not in text:
        return text
    args = record.args.values() if isinstance(record.args, Mapping) else record.args or ()
    return redact(text, record.msg, *args, *(record.exc_info or ()))


class _Formatter(logging.Formatter):
    """Another formatter's output, cleaned as a whole, so also a traceback that a handler before it cached on the record."""

    def __init__(self, inner: logging.Formatter) -> None:
        super().__init__()
        self._inner = inner

    def format(self, record: logging.LogRecord) -> str:
        return redact_record(self._inner.format(record), record)


def guard_handler(handler: logging.Handler) -> None:
    """Make ``handler`` write clean text only. Call it after the handler has its formatter; a second call does nothing."""
    if isinstance(handler.formatter, _Formatter):
        return
    handler.setFormatter(_Formatter(handler.formatter or logging.Formatter()))
    report = handler.handleError

    def handle_error(record: logging.LogRecord) -> None:
        # logging's own report of a record it could not write: a traceback, the message and its arguments, on stderr.
        with suppress(Exception):
            trace = "".join(traceback.format_exception(sys.exception()))
            try:
                details = f"Message: {record.msg!r}\nArguments: {record.args}\n"
            except Exception:  # noqa: BLE001 - logging catches this too; the traceback is still reported
                details = "Unable to print the message and arguments\n"
            text = f"--- Logging error ---\n{trace}{details}"
            clean = redact_record(text, record)
            if clean == text:
                report(record)
            elif logging.raiseExceptions and sys.stderr is not None:
                sys.stderr.write(clean)

    handler.handleError = handle_error  # type: ignore[method-assign]


class _Hook:
    """Prints an uncaught error that holds row text clean, and leaves every other one to the hook that was there before."""

    def __init__(self, before) -> None:  # noqa: ANN001 - sys.excepthook or threading.excepthook
        self._before = before

    def __call__(self, *args) -> None:  # noqa: ANN002 - (type, exception, traceback), or threading's one object
        in_thread = len(args) == 1
        exc = args[0].exc_value if in_thread else args[1]
        text = "".join(traceback.format_exception(exc)) if exc is not None else ""
        clean = redact(text, exc)
        if clean == text:
            self._before(*args)
        elif sys.stderr is not None:
            title = f"Exception in thread {getattr(args[0].thread, 'name', None)}:\n" if in_thread else ""
            sys.stderr.write(title + clean)


def guard_stderr() -> None:
    """Clean what this process prints by itself: uncaught errors (threads too) and records no handler took. For the start of a
    process; a second call adds nothing."""
    if logging.lastResort is not None:
        guard_handler(logging.lastResort)
    if not isinstance(sys.excepthook, _Hook):
        sys.excepthook = _Hook(sys.excepthook)
    if not isinstance(threading.excepthook, _Hook):
        threading.excepthook = _Hook(threading.excepthook)
