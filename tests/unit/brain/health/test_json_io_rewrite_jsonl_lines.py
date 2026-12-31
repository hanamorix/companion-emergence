"""#838 step 15 (spec 4.1 step 2, 4.6): ``json_io.rewrite_jsonl_lines`` and the ``text`` of a bad ``JsonlRecord``.

``rewrite_jsonl_lines`` is the one rewrite of a log from the lines a caller kept: the JSONL pass and the emotion engine's change-log
repair both call it. ``JsonlRecord.text`` carries a bad line's content so a caller of ``read_jsonl_from`` can keep its bytes aside.
Synthetic files only.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

from brain.health import json_io, jsonl_nul_repair
from brain.health.json_io import JsonlRecord, read_jsonl_from, rewrite_jsonl_lines
from brain.health.jsonl_nul_repair import run_jsonl_nul_repair


def test_the_lines_are_written_exactly_each_with_a_newline(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_bytes(b"old\n")
    bad = b'{"a": "caf\xff"}'.decode("utf-8", "surrogateescape")

    assert rewrite_jsonl_lines(path, ['{"a": 1}', bad, '{"b": 2}']) is True

    assert path.read_bytes() == b'{"a": 1}\n{"a": "caf\xff"}\n{"b": 2}\n'


def test_no_lines_give_an_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_bytes(b'{"a": 1}\n')
    assert rewrite_jsonl_lines(path, []) is True
    assert path.read_bytes() == b""


@pytest.mark.skipif(sys.platform == "win32", reason="permission bits are not a Windows notion")
def test_the_file_keeps_its_permission_bits(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_bytes(b'{"a": 1}\n')
    os.chmod(path, 0o640)
    rewrite_jsonl_lines(path, ['{"a": 2}'])
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


def test_an_append_to_a_read_only_log_writes_the_row(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_bytes(b'{"a": 1}\n')
    os.chmod(path, 0o400)
    json_io.append_jsonl(path, {"a": 2})
    assert path.read_bytes() == b'{"a": 1}\n' + json_io.encode_jsonl({"a": 2})


def test_a_missing_file_is_not_created(tmp_path: Path) -> None:
    path = tmp_path / "gone.jsonl"
    assert rewrite_jsonl_lines(path, ['{"a": 1}']) is False
    assert not path.exists() and list(tmp_path.iterdir()) == []


def test_a_line_holding_a_newline_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_bytes(b'{"a": 1}\n')
    with pytest.raises(ValueError):
        rewrite_jsonl_lines(path, ['{"a": 2}', '{"b":\n3}'])
    assert path.read_bytes() == b'{"a": 1}\n'


def test_a_failed_write_leaves_the_file_as_it_was(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "x.jsonl"
    path.write_bytes(b'{"a": 1}\n')
    monkeypatch.setattr(json_io, "write_jsonl_bytes", lambda *a, **k: (_ for _ in ()).throw(OSError("replace failed")))
    with pytest.raises(OSError):
        rewrite_jsonl_lines(path, ['{"a": 2}'])
    assert path.read_bytes() == b'{"a": 1}\n'


def test_a_bad_record_carries_its_text_and_a_usable_one_does_not(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    bad_utf8, zeros = b'{"a": "caf\xff"}', b"\x00" * 8
    path.write_bytes(b'{"a": 1}\n' + bad_utf8 + b"\n" + zeros + b"\nnot json\n")

    read = read_jsonl_from(path)

    assert read.records[0] == JsonlRecord(1, {"a": 1}, None) and read.records[0].text is None
    assert [r.text.encode("utf-8", "surrogateescape") for r in read.records[1:]] == [bad_utf8, zeros, b"not json"]
    assert [r.line for r in read.records[1:]] == [2, 3, 4]


def test_the_jsonl_pass_rewrites_through_the_shared_function(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    persona = tmp_path / "persona"
    persona.mkdir()
    path = persona / "x.jsonl"
    path.write_bytes(b'{"a": 1}\nnot json\n{"b": 2}\n')
    calls: list[list[str]] = []
    real = rewrite_jsonl_lines

    def spy(target, lines):  # noqa: ANN001
        calls.append(list(lines))
        return real(target, calls[-1])

    monkeypatch.setattr(jsonl_nul_repair, "rewrite_jsonl_lines", spy)

    run_jsonl_nul_repair(persona)

    assert calls == [['{"a": 1}', '{"b": 2}']] and path.read_bytes() == b'{"a": 1}\n{"b": 2}\n'
