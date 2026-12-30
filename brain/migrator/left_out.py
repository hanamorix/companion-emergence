"""What an import does with a source that does not read (#838 spec 3.12): stop before anything is installed, or leave it out and
name it in the report."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from brain.health.json_io import JsonFileError


@dataclass(frozen=True)
class LeftOut:
    """One source file that was not, or not wholly, taken in, and why."""

    file: str
    reason: str


class ImportStopped(ValueError):  # noqa: N818 - named for what it is
    """A source the import cannot go on without did not read. Raised before anything is installed."""


def _reason(exc: BaseException) -> str:
    if isinstance(exc, JsonFileError):  # its str() starts with the path, which the messages already carry
        return f"{exc.kind}: {exc.detail}"
    return str(exc) or type(exc).__name__


#: The reasons a reader gives as a code, in words.
_REASON_WORDS = {
    "missing_id": "a memory with no id",
    "missing_content": "a memory with no text",
    "non_numeric_emotion": "a memory with a feeling that is not a number",
    "unparseable_created_at": "a memory with a date that cannot be read",
    "unknown_love_type": "a crystallization with a kind of love the app does not know",
    "malformed": "a crystallization in the wrong form",
    "crystallizations is not a list": "the crystallizations are not a list",
}


def _in_words(reason: str) -> str:
    code, _, error = reason.partition(": ")
    if code == "malformed" and error:
        return f"{_REASON_WORDS[code]}: {error}"
    return _REASON_WORDS.get(reason, reason)


def left_out(path: Path, exc: BaseException) -> LeftOut:
    """``path`` left out because of ``exc``. An error that carries its own path (``JsonFileError``) names that file instead."""
    return LeftOut(str(getattr(exc, "path", path)), _reason(exc))


def dropped_entries(path: Path, reasons: list[str]) -> list[LeftOut]:
    """One item for the entries of ``path`` a reader dropped as unusable, one reason each; nothing for none."""
    if not reasons:
        return []
    words = sorted({_in_words(reason) for reason in reasons})
    return [LeftOut(str(path), f"entries that could not be used: {len(reasons)} ({'; '.join(words[:3])})")]


@contextmanager
def stops_import(path: Path, errors: type[BaseException] | tuple[type[BaseException], ...] = Exception) -> Iterator[None]:
    """A failure inside, of one of ``errors``, stops the import and names ``path``."""
    try:
        yield
    except errors as exc:
        item = left_out(path, exc)
        raise ImportStopped(f"The import stopped at {item.file}: {item.reason}. Nothing was installed.") from exc
