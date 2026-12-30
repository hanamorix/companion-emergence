"""A test home that holds the test's own files (#838 step 4, spec 5.1 and build answer B4Q1).

A heal applies 5.1's root order to every file it repairs: the persona folder it is given, else the data home (``get_home()``), else the
file is not repaired. The autouse ``_isolate_user_data_home`` fixture gives each test a fresh EMPTY home that is not ``tmp_path``, so a
test that heals a file under ``tmp_path`` without naming a persona folder would find its file under neither root. Such a test takes
this fixture, which points ``KINDLED_HOME`` at ``tmp_path`` (the way 129 test files already point it at a folder of their own)::

    from tests.home_support import home_is_tmp_path  # noqa: F401  (a fixture, used by name)

    pytestmark = pytest.mark.usefixtures("home_is_tmp_path")

The fixture lives in its own module, not in ``tests/conftest.py``, so a change to the shared conftest and this one cannot collide.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture
def home_is_tmp_path(tmp_path: Path) -> Iterator[Path]:
    """``KINDLED_HOME`` is ``tmp_path``: every file the test makes under it is under the data home.

    The variable is held by this fixture's OWN ``MonkeyPatch``, not the test's: a test that calls ``monkeypatch.undo()`` reverts
    only what it patched itself (the way ``_isolate_user_data_home`` holds its patches), so its heal after the undo is still
    under the home.
    """
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("KINDLED_HOME", str(tmp_path))
    try:
        yield tmp_path
    finally:
        monkeypatch.undo()
