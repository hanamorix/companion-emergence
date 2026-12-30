"""Shared time helpers — ISO-8601 Z-suffix conversion, local-display conversion.

Previously triplicated across dream/heartbeat/reflex engines;
consolidated here before the fourth engine (research) lands.

Persona-facing local-timezone display (issue #217)
----------------------------------------------------
Every site below applies a local-timezone offset to a timestamp before it is
shown to the companion. Storage stays UTC everywhere; these are display-only
conversions. Grep the tag ``tz-local-display`` across the repo to find every
call site currently applying the local offset — that grep is the
authoritative list, kept current by convention (every site below carries the
tag); this comment is a human-readable index into it, not a substitute for
running the grep.

Routes through this shared formatter (``format_local()`` / ``local_display()``
below) — switch the presentation style ONE TIME, here, and all of these
follow automatically:
  - brain/bridge/provider.py — block-level "Current time:" anchor
  - brain/bridge/provider.py — per-message time in the narrative chat context lines
  - brain/chat/prompt.py — ambient "[current time: ...]" tail anchor
  - brain/initiate/ambient.py — outbound-recall "Recent outbound" row ts
  - brain/initiate/ambient.py — outbound-recall "Pending uncertainty" row ts
  - brain/initiate/ambient.py — recent-conversation-excerpt bracket ts
  - brain/monologue/recall.py — monologue recall snippet ts
  - brain/tools/impls/_common.py — search/read_full_memory result created_at
  - brain/tools/impls/list_works.py — list_works summary created_at
  - brain/tools/impls/read_work.py — read_work full content created_at

Formats independently (exceptions) — these convert via ``to_local()`` but
build their OWN final string (a coarse date/part-of-day bucket, a bare
date), so they do NOT follow a ``format_local()``/``local_display()`` edit
automatically. To switch the presentation style, these two also need their
own edit:
  - brain/chat/compaction.py — ``_coarse_stamp()``: "Aug 10 evening" compaction
    marker (date + part-of-day; not a full ISO datetime)
  - brain/chat/prompt.py — ``_build_recent_journal_block()``: journal digest
    date, "%Y-%m-%d" only (no time-of-day)

To switch to a fully-localized presentation later (e.g. locale-aware /
human-phrase instead of a naive-local ISO string): change ``format_local()``
(and/or ``local_display()``, which calls it) here in this file, and every
site in the first list follows automatically. Then separately edit each
exception site named above, since those do not route through either helper.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta


def iso_utc(dt: datetime) -> str:
    """ISO-8601 with Z suffix (matches Week 3.5 manifest format).

    Requires a tz-aware UTC datetime — a naive datetime would silently
    write a malformed stamp (no Z suffix, no offset) that doesn't parse
    back cleanly.
    """
    if dt.tzinfo is None:
        raise ValueError("iso_utc requires a tz-aware datetime")
    return dt.isoformat().replace("+00:00", "Z")


def parse_iso_utc(s: str) -> datetime:
    """Parse ISO-8601 Z-suffix timestamp back to tz-aware datetime."""
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def _filename_safe_timestamp(now: datetime) -> str:
    """Build an ISO-like timestamp safe for filenames on every platform.

    `iso_utc(now)` produces strings with `:` (e.g. `2026-04-25T18:30:00.123456Z`),
    which Windows rejects in filenames. We swap colons for hyphens so the
    kept-aside folder name round-trips on POSIX + Windows.
    """
    return iso_utc(now).replace(":", "-")


# The shape `_filename_safe_timestamp` makes from a UTC datetime: the fraction is absent when the microsecond is 0 and is
# always six digits otherwise, and the suffix is always `Z`. The hour class stops at 23 because `datetime.fromisoformat`
# reads `T24:00:00` as midnight of the next day on the Python versions the app supports.
_FILENAME_SAFE_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T(?:[01]\d|2[0-3])-[0-5]\d-[0-5]\d(?:\.\d{6})?Z")


def parse_filename_safe_timestamp(stamp: str) -> datetime:
    """The inverse of `_filename_safe_timestamp`: a stamp back to the tz-aware UTC datetime it was made from.

    Strict: only the exact shape `_filename_safe_timestamp` writes is read (the colon form, an offset, a fraction of
    other than six digits, a stray character, an hour of 24 are all refused). Raises `ValueError` naming the stamp, so a
    caller that finds a name that is not a stamp (the 14-day sweep, `kept_aside_path`) decides what that means and never
    gets a wrong date.
    """
    if _FILENAME_SAFE_STAMP.fullmatch(stamp) is None:
        raise ValueError(f"not a filename-safe timestamp: {stamp!r}")
    date, _, clock = stamp.partition("T")
    return parse_iso_utc(f"{date}T{clock.replace('-', ':', 2)}")


def lenient_utc(value: object) -> datetime | None:
    """Any stored timestamp -> an aware UTC datetime, or None. The ONE failure policy for a damaged stamp (#485).

    Takes a datetime or an ISO-8601 string (``Z`` suffix or an offset); a naive value means UTC (the repo's rule, as
    :func:`parse_iso_utc` already applies to strings); an aware value is converted to UTC. Anything else (None, a number, a
    list, bytes, text that is not a timestamp) is None. It never raises: the CALLER decides what None means (due now, skip,
    or refuse), explicitly, instead of each reader choosing a different accident.
    """
    try:
        if isinstance(value, datetime):
            dt = value
        elif isinstance(value, str):
            dt = parse_iso_utc(value)
        else:
            return None
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    except (ValueError, OverflowError):
        return None


def hours_since(value: object, now: object) -> float | None:
    """Hours from the stored stamp ``value`` to ``now`` (never negative), or None when either is unusable (:func:`lenient_utc`).

    ``now`` is read the same lenient way (a naive ``now`` means UTC), so a caller cannot crash it with the wrong kind of datetime.
    """
    then = lenient_utc(value)
    current = lenient_utc(now)
    if then is None or current is None:
        return None
    return max(0.0, (current - then).total_seconds() / 3600.0)


def within_cooldown(last: object, now: object, hours: float) -> bool:
    """Whether something last done at the stored stamp ``last`` is still resting at ``now``, for a rest of ``hours``.

    A stamp a little ahead of ``now`` is a clock that was set back, and still counts. One a whole rest or more ahead was
    written while the clock ran ahead, so it holds nothing back (#1002), and neither does an unusable one (#485).
    """
    then = lenient_utc(last)
    current = lenient_utc(now)
    return then is not None and current is not None and abs((current - then).total_seconds()) < hours * 3600.0


def too_far_ahead(then: datetime, now: datetime) -> bool:
    """Whether the aware time ``then`` was saved while the computer's clock ran ahead: more than 48 hours after ``now`` (#1025).

    For a reader that looks for the newest of several times, where one from the future would win until its date has passed.
    A time less far ahead may come from a clock that was set back a little, and still counts.
    """
    return then - now > timedelta(hours=48)


def to_local(dt: datetime) -> datetime:
    """Convert a datetime to local wall-clock time, for anything shown to the
    companion as an absolute "when did/does this happen" reading (issue #217).

    Storage stays UTC everywhere; this is a display-time-only conversion.

    Naive and UTC-aware datetimes (the only kinds this codebase produces —
    everything is stored via ``datetime.now(UTC)``/``iso_utc``) are converted
    to the OS's local zone via ``astimezone()``. A tz-aware datetime that
    already carries a non-UTC offset (a test double built in a specific zone,
    e.g. an LA-zoned fixture) is trusted as already representing the intended
    wall-clock time and is returned as-is — mirrors the guard in
    ``brain/initiate/gates.py:146-149``.

    Never call ``.astimezone()`` on a naive datetime without this guard:
    Python treats a naive datetime passed to ``astimezone()`` as already
    being in the local zone, which would silently no-op on a UTC-naive value
    instead of converting it. This codebase's naive datetimes are always
    UTC-in-spirit (matches ``parse_iso_utc``'s own naive-means-UTC
    convention), so they're stamped UTC first, then converted.
    """
    if dt.tzinfo is not None and dt.utcoffset() != timedelta(0):
        return dt
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone()


def format_local(dt: datetime) -> str:
    """Render a datetime as local-zone ISO-8601, seconds precision, with NO
    offset suffix (tz-local-display, issue #218): the wall-clock value is
    still the OS-local time (e.g. 21:21:30, not UTC), but the trailing
    '-04:00'/'+00:00' is dropped before rendering. A 'Z' suffix is also
    wrong here — 'Z' means UTC, and a converted local time still labeled
    'Z' would misstate its own zone — so the fix is to go naive, not to
    relabel. This is display-only: strip tzinfo on the local-converted
    value right before isoformat(), never on a stored/ordering timestamp.
    An explicit offset was tried first and dropped: the substrate echoed
    the offset token back verbatim, which naive-local avoids."""
    return to_local(dt).replace(tzinfo=None).isoformat(timespec="seconds")


def local_display(ts: str) -> str:
    """Convert a stored UTC ISO-8601 string (``iso_utc()``'s format, or any
    ISO string with a 'Z' suffix or explicit offset) to a local-zone display
    string. TOTAL: a display seam must never break composition over a bad ts, so
    anything it cannot render (malformed text, a stamp with no local equivalent
    such as year 1 in a zone behind UTC, a non-string value) returns the raw input
    (``""`` for a value that is not text) instead of raising (#480)."""
    try:
        return format_local(parse_iso_utc(ts))
    except Exception:  # noqa: BLE001 — AttributeError for a non-string, OverflowError for an unconvertible stamp, ...
        return ts if isinstance(ts, str) else ""
