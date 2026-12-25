"""Where the records a `nell` command logs go (#611): one line each on stderr, the full record in ``cli.log``.

Python prints a record that no handler took through ``logging.lastResort``: WARNING and above, traceback included, straight
to the terminal. :func:`install` puts a handler of our own in that place instead of adding one to the root logger. So it
keeps the rule "only when nothing else takes the record": once the bridge's runtime log is attached in this process
(``nell supervisor run`` and ``rebuild``, a start's rebuild step) records go there and nowhere else, pytest's ``caplog``
sees what it always saw, and calling ``main()`` again replaces the handler rather than stacking a second one.
"""

from __future__ import annotations

import logging
import sys
from contextlib import suppress
from pathlib import Path

from brain import dev_constants
from brain.health.json_io import append_text
from brain.health.log_rotation import rotate_rolling_size
from brain.paths import RUNTIME_LOG_BACKUPS, RUNTIME_LOG_MAX_BYTES, get_log_dir
from brain.utils.file_lock import locked_within

_FILE_FORMAT = "%(asctime)s [%(process)d] %(levelname)s %(name)s: %(message)s"
_FILE_DATEFMT = "%Y-%m-%dT%H:%M:%S%z"


def cli_log_path() -> Path:
    """The file that keeps the full records, tracebacks included; ``cli-crash.log`` beside it holds uncaught errors."""
    return get_log_dir() / "cli.log"


class _CliHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.setFormatter(logging.Formatter(_FILE_FORMAT, datefmt=_FILE_DATEFMT))
        self._file_ok = True
        # Set while a record is being saved. The append can log a warning of its own (a cut-off last line) while it holds
        # the file's lock; saving that one too would wait for the lock this thread holds, so it is only shown.
        self._saving = False
        self._path_shown = False

    def emit(self, record: logging.LogRecord) -> None:
        try:
            parts = (line.strip() for line in record.getMessage().splitlines())
            line = f"{record.levelname}: {' '.join(p for p in parts if p)}"
            with suppress(Exception):  # nobody may be reading stderr any more (`2>&1 | head -1`); still save the record
                print(line, file=sys.stderr)
            if self._file_ok and not self._saving:
                self._save(self.format(record) + "\n")
                # Only for a person at a terminal: the app shows what a command prints on stderr as its error text.
                with suppress(Exception):  # as above; a closed stderr raises here too
                    if self._file_ok and not self._path_shown and sys.stderr.isatty():
                        self._path_shown = True
                        print(f"(details in {cli_log_path()})", file=sys.stderr)
        except Exception:  # noqa: BLE001 - logging must never end the command
            self.handleError(record)

    def _save(self, text: str) -> None:
        """Append to ``cli.log``. The first failure is said once and ends the saving for this process, so a folder that
        can't be written costs a long command one line and at most one wait for the lock."""
        path: Path | str = "cli.log"  # what the message below names when the folder itself can't be worked out
        self._saving = True
        try:
            path = cli_log_path()
            # A file name with undecodable bytes puts a lone surrogate in the text; escape it, as stderr does by itself.
            text = text.encode("utf-8", "backslashreplace").decode("utf-8")
            # One lock over both steps, as every size-capped log here does it: the rotation truncates the file instead of
            # renaming it, and nothing keeps it open between records, so several nell processes can share it on Windows.
            with locked_within(path, dev_constants.NELL_CLI_LOG_LOCK_WAIT_S):
                rotate_rolling_size(path, RUNTIME_LOG_MAX_BYTES, RUNTIME_LOG_BACKUPS, lock_held=True)
                append_text(path, text, lock="held")
        except Exception as exc:  # noqa: BLE001 - the command goes on without its log file
            self._file_ok = False
            print(f"WARNING: could not write the details to {path}: {type(exc).__name__}", file=sys.stderr)
        finally:
            self._saving = False


def install() -> None:
    """Send this process's otherwise unhandled log records to stderr (one line) and ``cli.log``."""
    logging.lastResort = _CliHandler()
