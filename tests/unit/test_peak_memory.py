from __future__ import annotations

import pytest

from tests.peak_memory import lowest_peak_bytes


@pytest.mark.no_base_failure(reason="covers a test helper; no product code is involved")
def test_an_unrelated_allocation_in_one_run_is_left_out_and_the_calls_own_is_not() -> None:
    runs: list[bytes] = []

    def disturbed_once() -> None:
        runs.append(b"")
        if len(runs) == 1:
            bytearray(5_000_000)

    assert lowest_peak_bytes(disturbed_once) < 1_000_000
    assert lowest_peak_bytes(lambda: bytearray(5_000_000)) >= 5_000_000
