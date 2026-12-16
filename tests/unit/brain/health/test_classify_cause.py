"""#838 step 2 (spec 3.11): ``_classify_cause`` moved from attempt_heal into json_io, behaviour unchanged."""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

# Imported so the identity test below sees every importer.
from brain.files import protected_memory  # noqa: F401
from brain.health import attempt_heal, json_io, walker

NOW = 1_800_000_000.0


def test_classify_cause_is_json_ios_and_every_importer_holds_that_object():
    assert json_io._classify_cause.__module__ == "brain.health.json_io"
    assert walker._classify_cause is json_io._classify_cause
    assert attempt_heal._classify_cause is json_io._classify_cause


def test_json_io_does_not_import_attempt_heal():
    tree = ast.parse(Path(json_io.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    assert "brain.health.attempt_heal" not in imported


def _file(tmp_path, content: bytes, age_s: float, monkeypatch) -> Path:
    path = tmp_path / "f.json"
    path.write_bytes(content)
    os.utime(path, (NOW - age_s, NOW - age_s))
    monkeypatch.setattr(json_io, "time", SimpleNamespace(time=lambda: NOW))
    return path


@pytest.mark.parametrize(
    ("content", "age_s", "expected"),
    [
        pytest.param(b"{}", 0, "user_edit", id="object-fresh"),
        pytest.param(b"[1]", 0, "user_edit", id="array-fresh"),
        pytest.param(b"{}", 59, "user_edit", id="object-59s-old"),
        pytest.param(b"{}", 60, "unknown", id="object-60s-old"),
        pytest.param(b"{}", 61, "unknown", id="object-61s-old"),
        pytest.param(b"hello", 0, "unknown", id="not-json-opening"),
        pytest.param(b" {}", 0, "unknown", id="leading-space"),
        pytest.param(b"", 0, "unknown", id="empty"),
        # Explicit ids: the default id would be the whole 100 KB input, which overflows Windows' environment
        # variable limit through PYTEST_CURRENT_TEST.
        pytest.param(b"{" + b"x" * 99_998, 0, "user_edit", id="99999-bytes"),
        pytest.param(b"{" + b"x" * 99_999, 0, "unknown", id="100000-bytes"),
    ],
)
def test_classify_cause_table(tmp_path, monkeypatch, content, age_s, expected):
    assert json_io._classify_cause(_file(tmp_path, content, age_s, monkeypatch)) == expected


@pytest.mark.no_base_failure(reason="behaviour moved unchanged: a missing path reads unknown in the old home too; the module and identity tests above bite")
def test_classify_cause_of_a_missing_path_is_unknown(tmp_path):
    assert json_io._classify_cause(tmp_path / "absent.json") == "unknown"
