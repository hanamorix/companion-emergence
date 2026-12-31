"""The NUL step of the JSONL pass (#838 spec 4.2, which keeps the #618 repair's filter): an unclean stop left runs of NUL bytes in
JSONL files.

A damaged line holding NUL bytes is cleared of them with the #618 filter (a run sitting inside a line becomes one newline, so a
record a run swallowed comes back whole); the pieces that then read replace the line, and the whole original line is kept aside.
Synthetic files and a synthetic persona folder only.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path

import pytest

from brain import dev_constants
from brain.health import jsonl_nul_repair
from brain.health.json_io import iter_jsonl, read_jsonl
from brain.health.jsonl_nul_repair import run_jsonl_nul_repair


@pytest.fixture
def persona(tmp_path) -> Path:
    folder = tmp_path / "home" / "personas" / "Nell"
    folder.mkdir(parents=True)
    return folder


def _write(persona: Path, name: str, data: bytes) -> Path:
    p = persona / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def _kept(persona: Path) -> list[bytes]:
    """The exact bytes of every line kept aside under ``damaged_files/``, in file order."""
    out: list[bytes] = []
    for f in sorted((persona / dev_constants.DAMAGED_FILES_DIRNAME).rglob("*.damaged.jsonl")):
        out.extend(base64.b64decode(r["raw_b64"]) for r in read_jsonl(f))
    return out


@pytest.mark.parametrize(
    ("original", "repaired"),
    [
        pytest.param(b'{"event": "arc_op' + b"\0" * 20 + b'{"b":2}', [b'{"b":2}'], id="after-a-torn-record"),
        pytest.param(b"\0" * 30 + b'{"b":2}', [b'{"b":2}'], id="lead"),
        pytest.param(b'{"b":2}' + b"\0" * 30, [b'{"b":2}'], id="trail"),
        pytest.param(b'{"a":1}' + b"\0" * 5 + b'{"b":2}', [b'{"a":1}', b'{"b":2}'], id="between-two-records"),
    ],
)
def test_a_line_with_a_nul_run_gives_its_records_back_and_the_whole_original_line_is_kept(persona, original, repaired):
    p = _write(persona, "x.jsonl", b'{"a":0}\n' + original + b'\n{"c":3}\n')

    report = run_jsonl_nul_repair(persona)

    assert p.read_bytes() == b"".join(line + b"\n" for line in [b'{"a":0}', *repaired, b'{"c":3}'])
    assert _kept(persona) == [original]  # one record: the original line, NUL bytes and all
    assert report.kept_aside == {"x.jsonl": 1}


@pytest.mark.parametrize(
    ("before", "after", "kept"),
    [
        # a run before a newline after a torn record: no blank line is added, the torn line goes
        (b'{"a":1}\n{"b": ' + b"\0" * 3 + b'\n{"c":3}\n', b'{"a":1}\n{"c":3}\n', [b'{"b": ' + b"\0" * 3]),
        # a run at the end of the file is dropped
        (b'{"a":1}\n' + b"\0" * 12, b'{"a":1}\n', [b"\0" * 12]),
        # a file of only NUL bytes becomes empty, the whole line kept
        (b"\0" * 50, b"", [b"\0" * 50]),
        # a damaged line with no NUL byte is only moved, never altered
        (b'{"a":1}\n{"b": \xff}\n{"c":3}\n', b'{"a":1}\n{"c":3}\n', [b'{"b": \xff}']),
    ],
    ids=["run-before-newline", "run-at-end", "only-nul", "no-nul"],
)
def test_a_damaged_line_that_has_nothing_that_reads_is_moved_whole_and_the_file_keeps_only_its_good_lines(
    persona, before, after, kept
):
    p = _write(persona, "x.jsonl", before)

    run_jsonl_nul_repair(persona)

    assert p.read_bytes() == after
    assert _kept(persona) == kept


@pytest.mark.no_base_failure(reason="pins the #618 filter's chunk-boundary behaviour, which the old repair already had and this step keeps unchanged")
@pytest.mark.parametrize("cut", [1, 7, 8, 9, 20, 27])
def test_a_run_split_across_the_filters_feeds_is_cleared_the_same(cut):
    import io

    data = b'{"a":1}' + b"\0" * 12 + b'{"b":2}'

    whole = io.BytesIO()
    flt = jsonl_nul_repair._NulFilter(whole)
    flt.feed(data)
    flt.finish()

    split = io.BytesIO()
    flt = jsonl_nul_repair._NulFilter(split)
    flt.feed(data[:cut])
    flt.feed(data[cut:])
    flt.finish()

    assert split.getvalue() == whole.getvalue() == b'{"a":1}\n{"b":2}'


def test_a_second_run_changes_nothing(persona):
    p = _write(persona, "x.jsonl", b'{"a":1}\n' + b"\0" * 20 + b'{"b":2}\n')
    run_jsonl_nul_repair(persona)
    after = p.read_bytes()
    folders = sorted((persona / dev_constants.DAMAGED_FILES_DIRNAME).iterdir())
    mtime = p.stat().st_mtime_ns

    report = run_jsonl_nul_repair(persona)

    assert p.read_bytes() == after and p.stat().st_mtime_ns == mtime
    assert sorted((persona / dev_constants.DAMAGED_FILES_DIRNAME).iterdir()) == folders
    assert report.kept_aside == {}


def test_the_pass_makes_no_pre_618_copy_and_no_state_file_and_leaves_old_ones_alone(persona):
    old_copy = _write(persona, "x.jsonl.pre-618", b"an older version's copy\0\0")
    old_state = _write(persona, "jsonl_nul_repair_state.json", b'{"done": true}')
    p = _write(persona, "x.jsonl", b'{"a":1}\n' + b"\0" * 20 + b'{"b":2}\n')

    run_jsonl_nul_repair(persona)

    assert list(iter_jsonl(p)) == [{"a": 1}, {"b": 2}]
    assert old_copy.read_bytes() == b"an older version's copy\0\0"
    assert old_state.read_bytes() == b'{"done": true}'
    assert sorted(f.name for f in persona.iterdir() if f.is_file() and not f.name.endswith(".lock")) == [
        dev_constants.HEARTBEAT_LOG_NAME,  # the keep-aside's report row
        "jsonl_nul_repair_state.json",
        "x.jsonl",
        "x.jsonl.pre-618",
    ]


def test_rotated_files_are_repaired_and_gz_files_are_not(persona):
    rotated = _write(persona, "x.jsonl.1", b'{"a":1}\n' + b"\0" * 5)
    gz = _write(persona, "x.jsonl.1.gz", b"\x1f\x8b\0\0\0\0")

    report = run_jsonl_nul_repair(persona)

    assert rotated.read_bytes() == b'{"a":1}\n'
    assert "x.jsonl.1" in report.kept_aside
    assert gz.read_bytes() == b"\x1f\x8b\0\0\0\0"
    assert "x.jsonl.1.gz" not in report.kept_aside


@pytest.mark.no_base_failure(reason="the repair was never slow; replaces a test with a clock limit that a busy runner missed (#995)")
def test_a_long_line_costs_no_more_than_its_parts(persona):
    """The same 8,000 runs on one damaged line and on 16. A filter that copies the rest of the line at every run costs about
    five times as much for the one line. Both are one file: the thread clock of Windows moves in steps of 1/64 s and misses work
    done in short bursts, as between many files."""
    record = b'{"k":"' + b"x" * 500 + b'"}'  # long records make a copy of the rest cost more than the parsing does

    def cost(lines: int, runs: int) -> float:
        took = []
        for attempt in range(2):
            folder = persona / f"{lines}-{attempt}"
            path = _write(folder, "x.jsonl", ((record + b"\0") * runs + b"\n") * lines)
            start = time.thread_time()  # this test's own work: not the disk, nor other tests on a busy machine
            report = run_jsonl_nul_repair(folder)
            took.append(time.thread_time() - start)
            assert report.kept_aside == {"x.jsonl": lines}
            assert path.read_bytes() == (record + b"\n") * runs * lines
        return min(took)

    assert cost(1, 8_000) < 3 * cost(16, 500)
