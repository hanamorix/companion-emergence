"""What an import does with a source that does not read (#838 spec 3.12): stop before anything is installed, or leave it out and
name it in the report."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from brain.health.json_io import JsonFileError
from brain.utils.atomic_write import BadContentError


@dataclass(frozen=True)
class LeftOut:
    """One source file that was not, or not wholly, taken in, and why."""

    file: str
    reason: str


class ImportStopped(ValueError):  # noqa: N818 - named for what it is
    """A source the import cannot go on without did not read. Raised before anything is installed."""


def _reason(exc: BaseException) -> str:
    if isinstance(exc, JsonFileError):  # its str() starts with the path, which the messages already carry
        # A damaged source outside the data home is refused a repair; what is wrong with the file is on the error it came from.
        bad = exc.__context__
        if isinstance(bad, BadContentError):
            return f"{bad.kind}: {bad.cause}"
        return f"{exc.kind}: {exc.detail}"
    return str(exc) or type(exc).__name__


def left_out(path: Path, exc: BaseException) -> LeftOut:
    """``path`` left out because of ``exc``. An error that carries its own path (``JsonFileError``) names that file instead."""
    return LeftOut(str(getattr(exc, "path", path)), _reason(exc))


def dropped_entries(path: Path, reasons: list[str]) -> list[LeftOut]:
    """One item for the entries of ``path`` a reader dropped as unusable, one reason each; nothing for none."""
    if not reasons:
        return []
    # PLACEHOLDER WORDING (#838): the final text is the owner's.
    return [LeftOut(str(path), f"{len(reasons)} entries could not be used ({'; '.join(sorted(set(reasons))[:3])})")]


@contextmanager
def stops_import(path: Path, errors: type[BaseException] | tuple[type[BaseException], ...] = Exception) -> Iterator[None]:
    """A failure inside, of one of ``errors``, stops the import and names ``path``."""
    try:
        yield
    except errors as exc:
        item = left_out(path, exc)
        # PLACEHOLDER WORDING (#838): the final text is the owner's.
        raise ImportStopped(f"{item.file}: {item.reason}. Nothing was installed.") from exc
