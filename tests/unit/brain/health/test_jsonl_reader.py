"""Tests for brain.health.jsonl_reader."""

from __future__ import annotations

import pytest


@pytest.mark.no_base_failure(reason="the shared line parser's cut of a long line, held here since its own reader went")
def test_the_warning_names_the_path_and_cuts_a_long_line(tmp_path, caplog):
    import logging

    from brain.health.json_io import iter_jsonl

    path = tmp_path / "log.jsonl"
    path.write_text("{" + "x" * 500 + "\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="brain.health.jsonl_reader"):
        assert list(iter_jsonl(path)) == []
    (message,) = [r.getMessage() for r in caplog.records]
    assert str(path) in message and "x" * 200 in message and "x" * 500 not in message


def _torn_utf8_bytes() -> bytes:
    import json

    good = json.dumps({"text": "über"}, ensure_ascii=False).encode("utf-8")
    torn = good[: good.index("ü".encode()) + 1]
    return good + b"\n" + torn + good + b"\n" + good + b"\n"


def test_streaming_reader_skips_invalid_utf8_plain_and_gzip(tmp_path, caplog):
    """#433: the audit readers over active + .gz archives (now json_io.iter_jsonl, which replaced the deleted
    iter_jsonl_streaming) skip a torn UTF-8 line instead of raising out of the loop."""
    import gzip
    import logging

    from brain.health.json_io import iter_jsonl

    plain = tmp_path / "audit.jsonl"
    plain.write_bytes(_torn_utf8_bytes())
    gz = tmp_path / "audit.jsonl.1.gz"
    gz.write_bytes(gzip.compress(_torn_utf8_bytes()))
    for path in (plain, gz):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="brain.health.jsonl_reader"):
            rows = list(iter_jsonl(path))
        assert rows == [{"text": "über"}, {"text": "über"}], path
        assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1, path
