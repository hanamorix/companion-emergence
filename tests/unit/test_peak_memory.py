from __future__ import annotations

import threading
from pathlib import Path

import pytest

from tests.peak_memory import peak_bytes


@pytest.mark.no_base_failure(reason="covers a test helper; no product code is involved")
def test_what_the_first_call_alone_needs_is_counted(tmp_path: Path) -> None:
    setup = "import functools; load = functools.cache(lambda: len(bytearray(5_000_000)))"
    peak, value = peak_bytes(tmp_path, setup=setup, call="load()")
    assert value == 5_000_000 and peak >= 5_000_000


@pytest.mark.no_base_failure(reason="covers a test helper; no product code is involved")
def test_what_setup_or_another_thread_of_the_tests_needs_is_not_counted(tmp_path: Path) -> None:
    done = threading.Event()

    def busy() -> None:
        while not done.is_set():
            bytearray(5_000_000)

    thread = threading.Thread(target=busy, daemon=True)
    thread.start()
    try:
        peak, value = peak_bytes(tmp_path, setup="held = bytearray(5_000_000)", call="path")
    finally:
        done.set()
        thread.join()
    assert value == str(tmp_path) and peak < 1_000_000
