"""How much Python memory a call needs at its peak, for tests that something streams instead of loading a whole file."""

from __future__ import annotations

import tracemalloc
from collections.abc import Callable


def lowest_peak_bytes(call: Callable[[], object], *, tries: int = 3) -> int:
    """The lowest peak of ``tries`` runs of ``call``.

    tracemalloc counts the whole process, so anything another thread allocates meanwhile is in the peak too. What the
    call itself needs is in every run's peak; an unrelated allocation is not.
    """
    peaks = []
    for _ in range(tries):
        tracemalloc.start()
        try:
            call()
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    return min(peaks)
