"""#650 S131: waiting on the release of a background slot (`cli_throttle.wait_for_background_release`).

The heartbeat's energy step waits for pass 2's drain to end on this notification, with no polling loop. Real functions, real
threads, no model call. A deliberate probe (`join(0.2)` to show a waiter is still blocked) keeps its time bound; every wait for a
thread to FINISH is unbounded (tests/thread_support.py).
"""

from __future__ import annotations

import threading

import pytest

from brain.bridge import cli_throttle
from tests.thread_support import finish_threads

_LONG_BOUND_S = 600.0  # the bound the waiters are given; no test relies on it passing


@pytest.fixture(autouse=True)
def _reset():
    cli_throttle.reset()
    yield
    # A test that failed mid-way must not leave a waiter parked for the next one: stop first (wakes it), then clear.
    cli_throttle.request_shutdown()
    cli_throttle.reset()


def _release_one() -> None:
    assert cli_throttle.acquire_background(lull_required=False)
    cli_throttle.release_background()


def _waiter(after: int, timeout_s: float = _LONG_BOUND_S) -> tuple[threading.Thread, list[bool]]:
    result: list[bool] = []
    thread = threading.Thread(
        target=lambda: result.append(cli_throttle.wait_for_background_release(after, timeout_s)), daemon=True
    )
    thread.start()
    return thread, result


def test_each_release_moves_the_count_by_one_and_a_reset_leaves_it_alone() -> None:
    before = cli_throttle.background_release_count()
    _release_one()
    _release_one()
    assert cli_throttle.background_release_count() == before + 2
    cli_throttle.reset()
    assert cli_throttle.background_release_count() == before + 2


def test_a_release_that_already_happened_since_the_count_was_read_ends_the_wait_at_once() -> None:
    seen = cli_throttle.background_release_count()
    _release_one()
    thread, result = _waiter(seen)
    thread.join(5)  # the bound is the verdict: a wait that sleeps to its long bound fails here
    assert not thread.is_alive(), "a release after the count was read must not be waited for again"
    assert result == [True]


def test_the_wait_blocks_until_a_release_then_returns_true() -> None:
    seen = cli_throttle.background_release_count()
    thread, result = _waiter(seen)
    thread.join(0.2)  # a deliberate probe, not a completion wait
    assert thread.is_alive() and result == [], "no release yet: the wait must keep waiting"
    _release_one()
    finish_threads(thread)
    assert result == [True]


def test_the_wait_returns_false_when_the_timeout_passes_with_no_release() -> None:
    """A real 0.05 s timeout runs out: the timeout is the behaviour under test, so no clock is injected (0.05 s)."""
    seen = cli_throttle.background_release_count()
    assert cli_throttle.wait_for_background_release(seen, 0.05) is False


def test_a_stop_ends_the_wait_with_true() -> None:
    seen = cli_throttle.background_release_count()
    thread, result = _waiter(seen)
    thread.join(0.2)  # a deliberate probe, not a completion wait
    assert thread.is_alive() and result == []
    cli_throttle.request_shutdown()
    finish_threads(thread)
    assert result == [True]


def test_a_stop_already_requested_ends_the_wait_at_once() -> None:
    seen = cli_throttle.background_release_count()
    cli_throttle.request_shutdown()
    thread, result = _waiter(seen)
    thread.join(5)  # the bound is the verdict
    assert not thread.is_alive(), "a stop that was requested before the wait must end it"
    assert result == [True]


def test_a_zero_or_negative_timeout_does_not_wait() -> None:
    seen = cli_throttle.background_release_count()
    assert cli_throttle.wait_for_background_release(seen, 0.0) is False
    assert cli_throttle.wait_for_background_release(seen, -3.0) is False
