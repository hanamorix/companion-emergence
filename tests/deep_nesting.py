"""A JSON line "nested too deep to load", the same on every interpreter (#838 step 19; the method of 47157482 and 3bc93e41).

How deep is too deep is not the same everywhere: CPython 3.12 and 3.13 stop at a fixed C-level limit (near 10,000 levels, whatever
``sys.getrecursionlimit()`` says), 3.14 measures the C stack of the calling thread, so a line nested 100,000 deep raises
``RecursionError`` on a small stack and loads on a large one. A test that needs "the parser cannot load this line" therefore uses
``DEEP_MARKER``, a short valid line, plus the ``deep_is_unloadable`` fixture, which makes the parser raise the ``RecursionError`` the real
parser raises for every JSON value that CONTAINS the marker text (the whole line, or an object or list holding it). The real deep line,
where a test still wants it, is a separate case whose assertion holds on both arms.

How: the fixture wraps ``json.JSONDecoder.raw_decode``, the one method every ``json.loads`` and ``find_json_object_block`` goes through. The
real parser runs first, so a text that is not valid JSON still raises its own ``JSONDecodeError``; the marker is looked for only inside
the first value the parser returned (``s[idx:end]``), so a marker that follows a complete first value (the parser stops at "Extra data")
and a JSON-escaped record that embeds the line (its quotes are escaped, so the marker text is not in it) are not matched.
"""

from __future__ import annotations

import json

import pytest

DEEP_MARKER = '[["deep-marker"]]'


def install(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``json`` raise ``RecursionError`` for a value that contains ``DEEP_MARKER``, until the monkeypatch is undone."""
    real = json.JSONDecoder.raw_decode

    def raw_decode(self, s, idx=0):
        obj, end = real(self, s, idx)
        if DEEP_MARKER in s[idx:end]:
            raise RecursionError("maximum recursion depth exceeded")
        return obj, end

    monkeypatch.setattr(json.JSONDecoder, "raw_decode", raw_decode)


@pytest.fixture
def deep_is_unloadable(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)
