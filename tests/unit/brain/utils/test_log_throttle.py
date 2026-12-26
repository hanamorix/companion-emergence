"""#367: a fail-soft reader warns with its traceback, at most once per key per
interval, so a persistent failure doesn't flood and a later re-break still warns."""

from __future__ import annotations

import logging

import pytest

from brain.utils import log_throttle

LOG = logging.getLogger("tests.log_throttle")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(log_throttle, "_last", {})
    monkeypatch.setattr(log_throttle, "_counts", {})


def _levels(caplog):
    return [r.levelno for r in caplog.records if r.name == LOG.name]


def test_first_failure_warns_then_debug_inside_the_interval(monkeypatch, caplog):
    t = [1000.0]
    monkeypatch.setattr(log_throttle.time, "monotonic", lambda: t[0])
    with caplog.at_level(logging.DEBUG, logger=LOG.name):
        log_throttle.warn_throttled(LOG, "k", "thing %s failed", "x")
        t[0] += 60
        log_throttle.warn_throttled(LOG, "k", "thing %s failed", "x")
        t[0] += log_throttle.INTERVAL_S
        log_throttle.warn_throttled(LOG, "k", "thing %s failed", "x")
    assert _levels(caplog) == [logging.WARNING, logging.DEBUG, logging.WARNING]


def test_keys_are_independent(caplog):
    with caplog.at_level(logging.DEBUG, logger=LOG.name):
        log_throttle.warn_throttled(LOG, "a", "a failed")
        log_throttle.warn_throttled(LOG, "b", "b failed")
    assert _levels(caplog) == [logging.WARNING, logging.WARNING]


def test_the_warning_carries_the_active_traceback(caplog):
    with caplog.at_level(logging.WARNING, logger=LOG.name):
        try:
            raise RuntimeError("root cause")
        except RuntimeError:
            log_throttle.warn_throttled(LOG, "k", "failed")
    (rec,) = caplog.records
    assert rec.exc_info and rec.exc_info[0] is RuntimeError


def test_exc_message_false_keeps_the_places_and_types_of_the_chain_but_no_message(caplog):
    texts = ["private text", "private wrapper"]  # not on the raise lines: a traceback quotes those

    def inner():
        raise ValueError(texts[0])

    with caplog.at_level(logging.DEBUG, logger=LOG.name):
        for explicit in (True, False):  # the second one logs at DEBUG
            try:
                try:
                    inner()
                except ValueError as exc:
                    exc.add_note("private note")
                    if explicit:
                        raise RuntimeError(texts[1]) from exc
                    raise RuntimeError(texts[1])  # noqa: B904 - the chain Python makes by itself
            except RuntimeError:
                log_throttle.warn_throttled(LOG, "k", "thing %s failed", "x", exc_message=False)
    assert _levels(caplog) == [logging.WARNING, logging.DEBUG]
    assert "private" not in caplog.text
    for rec in caplog.records:
        assert rec.getMessage() == "thing x failed"  # one line: a terminal shows only this (#611)
        trace = logging.Formatter().format(rec)
        assert "in inner" in trace
        assert trace.index("\nValueError") < trace.index("\nRuntimeError")


def test_count_throttled_counts_every_firing_and_logs_loudly_once_per_interval(monkeypatch, caplog):
    # #368: a routine cap/gate firing is counted every time; the loud line
    # (at the caller's level, no traceback) carries the running count.
    t = [1000.0]
    monkeypatch.setattr(log_throttle.time, "monotonic", lambda: t[0])
    with caplog.at_level(logging.DEBUG, logger=LOG.name):
        assert log_throttle.count_throttled(LOG, "g", logging.INFO, "gate %s", "x", interval_s=60) == 1
        t[0] += 30
        assert log_throttle.count_throttled(LOG, "g", logging.INFO, "gate %s", "x", interval_s=60) == 2
        assert log_throttle.count_throttled(LOG, "h", logging.INFO, "other", interval_s=60) == 1
        t[0] += 60
        assert log_throttle.count_throttled(LOG, "g", logging.INFO, "gate %s", "x", interval_s=60) == 3
    recs = [r for r in caplog.records if r.name == LOG.name]
    assert [r.levelno for r in recs] == [logging.INFO, logging.DEBUG, logging.INFO, logging.INFO]
    assert recs[-1].getMessage() == "gate x (3 since start)"
    assert all(r.exc_info is None for r in recs)


def test_counts_since_start_sums_per_site_and_keeps_the_rest_of_a_key_out(caplog):
    """#501: /health shows this. A key's tail can be a path or an emotion's name; it must not get there."""
    for key in ("gate:too_soon", "gate:too_soon", "state:unreadable:/home/x/persona", r"state:unreadable:C:\x\persona", "bare"):
        log_throttle.count_throttled(LOG, key, logging.INFO, "fired")
    assert log_throttle.counts_since_start() == {"gate:too_soon": 2, "state:unreadable": 2, "bare": 1}


def test_warn_and_count_do_not_cross_throttle_on_the_same_key(caplog):
    """Regression (#368 review): warn_throttled and count_throttled shared one
    interval table, so a gate counted under key K silenced a later failure
    warning under the same K (and vice versa). Each function throttles only itself."""
    with caplog.at_level(logging.DEBUG, logger=LOG.name):
        log_throttle.count_throttled(LOG, "k", logging.INFO, "gate")
        log_throttle.warn_throttled(LOG, "k", "failed", exc_info=False)
        log_throttle.count_throttled(LOG, "j", logging.INFO, "gate")
    with caplog.at_level(logging.DEBUG, logger=LOG.name):
        log_throttle.warn_throttled(LOG, "j2", "failed", exc_info=False)
        log_throttle.count_throttled(LOG, "j2", logging.INFO, "gate")
    assert _levels(caplog) == [logging.INFO, logging.WARNING, logging.INFO, logging.WARNING, logging.INFO]
