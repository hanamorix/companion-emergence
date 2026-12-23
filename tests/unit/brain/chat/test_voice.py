"""Tests for brain.chat.voice: the voice.md loader, which reads through json_io's shared text read (#838 step 8, spec 3.10).

The text read itself (every kind of damage, the reset and the leave-as-it-is branch, the missing-file default write) is tested in
tests/unit/brain/health/test_json_io_text.py.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from brain.chat.voice import load_voice
from brain.health.json_io import JsonFileError, read_text_result
from tests.home_support import home_is_tmp_path  # noqa: F401  (a fixture, used by name)

# The template's wording is held by tests/unit/test_persona_wording_snapshot.py.

# A heal applies 5.1's root order: these personas are folders under tmp_path, so tmp_path is the data home.
pytestmark = pytest.mark.usefixtures("home_is_tmp_path")

_KEPT = pytest.mark.no_base_failure(reason="behaviour kept through the move from attempt_heal_text to the shared text read")


@_KEPT
def test_load_voice_missing_file_returns_default_template(tmp_path: Path) -> None:
    """Missing voice.md → creates file + returns default template, no anomaly."""
    content, anomaly = load_voice(tmp_path)
    assert anomaly is None
    assert "## 1. Who you are" in content
    assert tmp_path.name in content  # persona_name substituted
    assert (tmp_path / "voice.md").read_text(encoding="utf-8") == content  # written for the next load


@_KEPT
def test_load_voice_well_formed_returns_content(tmp_path: Path) -> None:
    """Well-formed voice.md → returns content as-is, no anomaly."""
    expected = "# TestPersona\n\nHello world. This is my voice."
    (tmp_path / "voice.md").write_bytes(expected.encode("utf-8"))  # bytes: write_text would make CRLF on Windows
    content, anomaly = load_voice(tmp_path)
    assert content == expected
    assert anomaly is None


@_KEPT  # passes on origin/main (read_text translated newlines); fails on the PR's step-8 head, which this change repairs
@pytest.mark.parametrize(
    ("raw", "expected"),
    [(b"# Voice\r\n\r\nline two\r\n", "# Voice\n\nline two\n"), (b"# Voice\rline two\r", "# Voice\nline two\n")],
    ids=["crlf", "lone-cr"],
)
def test_load_voice_translates_a_crlf_or_cr_file_and_leaves_it_untouched(tmp_path: Path, raw: bytes, expected: str) -> None:
    """A voice.md an older build wrote with CRLF (Windows text mode) reads back with ``\\n``, as ``read_text`` returned it."""
    (tmp_path / "voice.md").write_bytes(raw)
    content, anomaly = load_voice(tmp_path)
    assert content == expected
    assert anomaly is None
    assert (tmp_path / "voice.md").read_bytes() == raw  # the read rewrites nothing


@_KEPT
@pytest.mark.parametrize("damage", [b"", b"  \n"], ids=["empty", "blank"])
def test_load_voice_empty_restores_the_freshest_valid_backup(tmp_path: Path, damage: bytes) -> None:
    good_content = "# Persona\n\nGood backup content."
    (tmp_path / "voice.md").write_bytes(damage)
    (tmp_path / "voice.md.bak1").write_bytes(good_content.encode("utf-8"))
    content, anomaly = load_voice(tmp_path)
    assert content == good_content
    assert anomaly is not None and anomaly.action == "restored_from_bak1"
    assert (tmp_path / "voice.md").read_bytes() == good_content.encode("utf-8")  # the copy itself, byte for byte


@pytest.mark.parametrize("damage", [b"my \x00 voice", b"caf\xe9"], ids=["nul", "bad_utf8"])
def test_load_voice_damaged_restores_the_freshest_valid_backup(tmp_path: Path, damage: bytes) -> None:
    good_content = "# Persona\n\nGood backup content."
    (tmp_path / "voice.md").write_bytes(damage)
    (tmp_path / "voice.md.bak1").write_bytes(good_content.encode("utf-8"))
    content, anomaly = load_voice(tmp_path)
    assert content == good_content
    assert anomaly is not None and anomaly.action == "restored_from_bak1"
    assert (tmp_path / "voice.md").read_bytes() == good_content.encode("utf-8")  # the copy itself, byte for byte


@pytest.mark.parametrize("damage", [b"", b"my \x00 voice", b"caf\xe9"], ids=["empty", "nul", "bad_utf8"])
def test_load_voice_damaged_with_no_valid_backup_leaves_the_file_and_uses_the_template(tmp_path: Path, damage: bytes) -> None:
    """The persona's own writing is never written over (spec 3.10): the starter template is used in memory and the file is left."""
    voice = tmp_path / "voice.md"
    voice.write_bytes(damage)
    (tmp_path / "voice.md.bak1").write_bytes(b"\x00 also damaged")
    content, anomaly = load_voice(tmp_path)
    assert "## 1. Who you are" in content and tmp_path.name in content
    assert anomaly is not None and anomaly.action == "alarmed_unrecoverable"
    assert voice.read_bytes() == damage
    assert (tmp_path / "voice.md.bak1").read_bytes() == b"\x00 also damaged"


def test_the_text_read_of_a_damaged_file_under_neither_root_raises_io(tmp_path: Path) -> None:
    """The root order runs for every heal (B4Q1): production personas sit under the data home, so only a stray folder meets it.

    ``KINDLED_HOME`` is moved by a patch of this test's own that is undone before the test returns. The ``monkeypatch`` fixture is
    not used for it: it is set up before ``home_is_tmp_path`` (an autouse fixture asks for it), so it is torn down AFTER it and put
    back the value ``home_is_tmp_path`` had set, which left this test's folder as the data home for every later test on the worker.
    """
    home = tmp_path / "home"
    home.mkdir()
    stray = tmp_path / "stray"
    stray.mkdir()
    (stray / "voice.md").write_bytes(b"\x00")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KINDLED_HOME", str(home))
        with pytest.raises(JsonFileError) as exc:
            read_text_result(stray / "voice.md", default=lambda: "starter", reset=False)  # no folder named: no persona holds it
    assert exc.value.kind == "io" and (stray / "voice.md").read_bytes() == b"\x00"
