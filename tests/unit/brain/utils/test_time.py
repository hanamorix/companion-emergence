"""Tests for brain.utils.time."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta, timezone

import pytest

from brain.utils import time as time_module
from brain.utils.time import (
    _filename_safe_timestamp,
    iso_utc,
    parse_filename_safe_timestamp,
    parse_iso_utc,
)


def test_iso_utc_formats_tz_aware():
    dt = datetime(2026, 4, 24, 12, 0, 0, tzinfo=UTC)
    assert iso_utc(dt) == "2026-04-24T12:00:00Z"


def test_iso_utc_raises_on_naive():
    dt = datetime(2026, 4, 24, 12, 0, 0)  # no tzinfo
    with pytest.raises(ValueError, match="tz-aware"):
        iso_utc(dt)


def test_iso_utc_non_utc_still_produces_offset():
    tz = timezone(timedelta(hours=5))
    dt = datetime(2026, 4, 24, 12, 0, 0, tzinfo=tz)
    # +05:00 is not UTC, so Z substitution doesn't apply — returns +05:00
    out = iso_utc(dt)
    assert out == "2026-04-24T12:00:00+05:00"


def test_parse_iso_utc_with_z_suffix():
    dt = parse_iso_utc("2026-04-24T12:00:00Z")
    assert dt == datetime(2026, 4, 24, 12, 0, 0, tzinfo=UTC)


def test_parse_iso_utc_with_offset():
    dt = parse_iso_utc("2026-04-24T12:00:00+00:00")
    assert dt == datetime(2026, 4, 24, 12, 0, 0, tzinfo=UTC)


def test_parse_iso_utc_naive_coerced_to_utc():
    dt = parse_iso_utc("2026-04-24T12:00:00")
    assert dt.tzinfo is UTC


def test_iso_utc_roundtrip():
    dt = datetime(2026, 4, 24, 12, 0, 0, tzinfo=UTC)
    assert parse_iso_utc(iso_utc(dt)) == dt


# --- the filename-safe stamp and its inverse (#838 step 2, spec 5.1) --------------------------------------------------


def _seeded_datetimes(count: int) -> list[datetime]:
    rng = random.Random(838)
    found = []
    for _ in range(count):
        found.append(
            datetime(
                rng.randint(1, 9999), rng.randint(1, 12), rng.randint(1, 28),
                rng.randint(0, 23), rng.randint(0, 59), rng.randint(0, 59), rng.choice([0, rng.randint(1, 999999)]),
                tzinfo=UTC,
            )
        )
    return found


def test_the_stamp_function_lives_in_utils_time_and_nowhere_else():
    from brain.files import protected_memory
    from brain.health import attempt_heal, json_io

    assert _filename_safe_timestamp.__module__ == "brain.utils.time"
    assert time_module._filename_safe_timestamp is _filename_safe_timestamp
    assert json_io._filename_safe_timestamp is _filename_safe_timestamp
    assert attempt_heal._filename_safe_timestamp is _filename_safe_timestamp
    assert protected_memory._filename_safe_timestamp is _filename_safe_timestamp


def test_the_stamp_has_no_fraction_at_microsecond_zero_and_six_digits_otherwise():
    assert _filename_safe_timestamp(datetime(2026, 4, 25, 18, 30, 0, tzinfo=UTC)) == "2026-04-25T18-30-00Z"
    assert _filename_safe_timestamp(datetime(2026, 4, 25, 18, 30, 0, 123456, tzinfo=UTC)) == "2026-04-25T18-30-00.123456Z"
    assert _filename_safe_timestamp(datetime(2026, 4, 25, 18, 30, 0, 7, tzinfo=UTC)) == "2026-04-25T18-30-00.000007Z"


def test_the_stamp_is_iso_utc_with_colons_written_as_hyphens_for_a_seeded_run():
    for dt in _seeded_datetimes(100):
        stamp = _filename_safe_timestamp(dt)
        assert ":" not in stamp and stamp.endswith("Z")
        assert stamp == iso_utc(dt).replace(":", "-")


def test_the_inverse_returns_the_datetime_the_stamp_was_made_from():
    edge = [
        datetime(1, 1, 1, 0, 0, 0, tzinfo=UTC),
        datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=UTC),
        datetime(2024, 2, 29, 12, 0, 0, tzinfo=UTC),
        datetime(2026, 4, 25, 18, 30, 0, tzinfo=UTC),
        datetime(2026, 4, 25, 18, 30, 0, 1, tzinfo=UTC),
    ]
    for dt in edge + _seeded_datetimes(100):
        back = parse_filename_safe_timestamp(_filename_safe_timestamp(dt))
        assert back == dt and back.tzinfo is not None and back.utcoffset() == timedelta(0)


@pytest.mark.parametrize(
    "stamp",
    [
        "2026-04-25T18:30:00Z",          # the colon form
        "2026-04-25T18:30:00.123456Z",
        "2026-04-25T18-30-00",           # no suffix
        "2026-04-25T18-30-00z",          # lower-case suffix
        "2026-04-25T18-30-00+00:00",     # an offset
        "2026-04-25T18-30-00+0000",
        "2026-04-25T18-30-00.1Z",        # a fraction of other than six digits
        "2026-04-25T18-30-00.12345Z",
        "2026-04-25T18-30-00.1234567Z",
        "2026-04-25T18-30-00.Z",
        "2026-13-01T18-30-00Z",          # month 13
        "2026-04-32T18-30-00Z",          # day 32
        "2026-02-30T18-30-00Z",          # an impossible day
        "2026-04-25T24-00-00Z",          # hour 24 (fromisoformat reads it as the next midnight)
        "2026-04-25T24-30-00Z",
        "2026-04-25T23-60-00Z",
        "2026-04-25T23-59-60Z",
        "",
        " 2026-04-25T18-30-00Z",
        "2026-04-25T18-30-00Z ",
        "2026-04-25T18-30-00Z\n",
        "2026-04-25T18-30-00Zx",
        "x2026-04-25T18-30-00Z",
        "2026-04-25 18-30-00Z",
        "2026-04-25T18-30-00Z-1",        # a stamp with a clash suffix is not a stamp
        "..",
        "damaged_files",
    ],
)
def test_the_inverse_refuses_what_the_stamp_function_never_writes(stamp):
    with pytest.raises(ValueError, match="filename-safe timestamp|out of range|day is out|month"):
        parse_filename_safe_timestamp(stamp)


def test_the_inverse_reads_the_last_second_of_a_day_and_not_the_hour_24():
    assert parse_filename_safe_timestamp("2026-04-25T23-59-59Z") == datetime(2026, 4, 25, 23, 59, 59, tzinfo=UTC)
