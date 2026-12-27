"""#650 S131: `pass2_queue.wait_until_drained`, the wait the heartbeat's energy step makes for pass 2's queue to drain.

Real `cli_throttle` state and its release notification, the real `drain_in_own_thread` over `test_probe` queue records (no
model call), synthetic tmp persona dirs. A deliberate probe (`join(0.2)`) keeps its time bound, and so does a bound that is itself
the verdict (`join(5)` then `assert not alive`); every other wait for a thread to FINISH is unbounded (tests/thread_support.py).
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain.bridge import cli_throttle
from brain.chat import pass2_queue
from tests.thread_support import finish_threads

_LONG_BOUND_S = 600.0  # the bound the waiters are given; no test relies on it passing


@pytest.fixture(autouse=True)
def _fresh():
    cli_throttle.reset()
    pass2_queue.reset()
    yield
    # A test that failed mid-way must not leave a waiter parked for the next one: stop first (wakes it), then clear.
    cli_throttle.request_shutdown()
    cli_throttle.reset()
    pass2_queue.reset()


@pytest.fixture
def persona_dir(tmp_path: Path) -> Path:
    p = tmp_path / "persona"
    p.mkdir()
    return p


def _enqueue_probe(persona_dir: Path, side=None) -> None:
    rid = pass2_queue.new_record_id()
    pass2_queue.register_test_side_effect(rid, side if side is not None else (lambda: None))
    pass2_queue.enqueue({"id": rid, "kind": "test_probe"}, persona_dir=persona_dir)


def _release_one() -> None:
    assert cli_throttle.acquire_background(lull_required=False)
    cli_throttle.release_background()


class _WaitSpy:
    """Wraps the real release wait: records each call's timeout and signals the test once per call (no sleeps)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.timeouts: list[float] = []
        self.called = threading.Semaphore(0)
        real = cli_throttle.wait_for_background_release

        def _spy(after: int, timeout_s: float) -> bool:
            self.timeouts.append(timeout_s)
            self.called.release()
            return real(after, timeout_s)

        monkeypatch.setattr(cli_throttle, "wait_for_background_release", _spy)


def _await_wait(spy: _WaitSpy) -> None:
    """Block until the waiter has called the release wait once more. The bound is the verdict: a waiter that never reaches the
    wait (it returned early) would otherwise leave the test to deadlock."""
    assert spy.called.acquire(timeout=60), "the waiter never reached the release wait"


def _waiter(persona_dir: Path, timeout_s: float = _LONG_BOUND_S) -> tuple[threading.Thread, list[bool]]:
    result: list[bool] = []
    thread = threading.Thread(
        target=lambda: result.append(pass2_queue.wait_until_drained(persona_dir, timeout_s)), daemon=True
    )
    thread.start()
    return thread, result


def test_an_empty_queue_returns_true_at_once(persona_dir: Path) -> None:
    thread, result = _waiter(persona_dir)
    thread.join(5)  # the bound is the verdict
    assert not thread.is_alive(), "an empty queue has nothing to wait for"
    assert result == [True]


def test_the_wait_ends_with_true_when_pass_2s_own_thread_has_drained_the_queue(
    persona_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = _WaitSpy(monkeypatch)
    still_waiting_during_the_item: list[bool] = []
    holder: list[threading.Thread] = []

    def _during_the_item() -> None:
        # The item's effects run before its pop: a waiter that returned now would have returned before pass 2 finished.
        still_waiting_during_the_item.append(holder[0].is_alive())

    _enqueue_probe(persona_dir, _during_the_item)
    thread, result = _waiter(persona_dir)
    holder.append(thread)
    _await_wait(spy)  # the waiter has read a non-empty queue and reached the release wait
    assert result == []
    pass2_queue.drain_in_own_thread(persona_dir)  # the real thread body: slot, drain, release
    finish_threads(thread)
    assert result == [True]
    assert still_waiting_during_the_item == [True]
    assert pass2_queue.queue_length(persona_dir) == 0


def test_a_release_by_another_job_with_the_queue_still_full_keeps_waiting_and_the_bound_does_not_restart(
    persona_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = _WaitSpy(monkeypatch)
    ticks = iter(range(10_000))  # a fake clock: every reading is one second later than the last
    monkeypatch.setattr(pass2_queue, "time", SimpleNamespace(monotonic=lambda: float(next(ticks))))
    _enqueue_probe(persona_dir)
    thread, result = _waiter(persona_dir)
    _await_wait(spy)  # parked on the first wait
    _release_one()  # an unrelated job's release: the notification fires, the queue is still full
    _await_wait(spy)  # the waiter woke, read the queue again and went back to waiting
    assert result == [] and thread.is_alive()
    # Deadline = 0 + 600 on the fake clock; the first wait is given 600 - 1, the second 600 - 2: the bound counts down.
    assert spy.timeouts == [_LONG_BOUND_S - 1, _LONG_BOUND_S - 2], "the bound counts down across wakes, it does not restart"
    pass2_queue.drain_in_own_thread(persona_dir)
    finish_threads(thread)
    assert result == [True]


def test_the_wait_returns_false_at_the_bound_and_leaves_the_queue_alone(persona_dir: Path) -> None:
    """A real 0.05 s bound runs out: the bound is the behaviour under test, so the clock is not injected here (0.05 s)."""
    _enqueue_probe(persona_dir)
    assert pass2_queue.wait_until_drained(persona_dir, 0.05) is False
    assert pass2_queue.queue_length(persona_dir) == 1


def test_a_stop_requested_before_the_wait_returns_false_at_once(persona_dir: Path) -> None:
    _enqueue_probe(persona_dir)
    cli_throttle.request_shutdown()
    thread, result = _waiter(persona_dir)
    thread.join(5)  # the bound is the verdict
    assert not thread.is_alive(), "a requested stop must end the wait"
    assert result == [False]


def test_a_stop_during_the_wait_ends_it_with_false(persona_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = _WaitSpy(monkeypatch)
    _enqueue_probe(persona_dir)
    thread, result = _waiter(persona_dir)
    _await_wait(spy)
    cli_throttle.request_shutdown()
    thread.join(5)  # the bound is the verdict: a wait that ignores the stop would go back to waiting for its long bound
    try:
        assert not thread.is_alive(), "a stop during the wait must end it"
        assert result == [False]
        assert pass2_queue.queue_length(persona_dir) == 1
    finally:
        pass2_queue.reset(persona_dir)  # an emptied queue lets a still-parked waiter return on the next wake
        cli_throttle.request_shutdown()
        finish_threads(thread)


def test_a_release_between_the_length_read_and_the_wait_is_not_lost(
    persona_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The count is read before the length. The patched length read sees the queue full, then (before it returns) pass 2's
    slot is released and the queue is emptied. Count first: the wait sees the moved count and returns at once, then reads 0.
    Count after the length: the wait would sleep to its (long) bound."""
    _enqueue_probe(persona_dir)
    real_length = pass2_queue.queue_length
    calls: list[int] = []

    def _length_then_release(path: Path) -> int:
        n = real_length(path)
        calls.append(n)
        if len(calls) == 1:
            _release_one()
            pass2_queue.reset(persona_dir)
        return n

    monkeypatch.setattr(pass2_queue, "queue_length", _length_then_release)
    thread, result = _waiter(persona_dir)
    thread.join(5)  # the bound is the verdict: a lost wake-up would sleep to the long bound
    try:
        assert not thread.is_alive(), "a release between the length read and the wait was lost"
        assert result == [True]
        assert calls == [1, 0]
    finally:
        cli_throttle.request_shutdown()  # frees a waiter that is still parked (the failure case), then it is joined
        finish_threads(thread)
