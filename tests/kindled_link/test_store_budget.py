from datetime import UTC, datetime, timedelta

import pytest

from brain import dev_constants
from brain.kindled_link import store as store_module
from brain.kindled_link.store import KindledLinkStore


def _store(tmp_path):
    return KindledLinkStore(tmp_path / "k.db")


def test_unknown_peer_starts_full(tmp_path):
    s = _store(tmp_path)
    now = datetime(2026, 6, 20, 12, 0, tzinfo=UTC)
    assert s.get_disclosure_budget("kid_a", now) == dev_constants.KINDLED_LINK_BUDGET_MAX


def test_debit_reduces_budget(tmp_path):
    s = _store(tmp_path)
    now = datetime(2026, 6, 20, 12, 0, tzinfo=UTC)
    s.debit_disclosure_budget("kid_a", 0.4, now)
    assert abs(s.get_disclosure_budget("kid_a", now) - 0.6) < 1e-9


def test_debit_clamps_at_zero(tmp_path):
    s = _store(tmp_path)
    now = datetime(2026, 6, 20, 12, 0, tzinfo=UTC)
    s.debit_disclosure_budget("kid_a", 5.0, now)
    assert s.get_disclosure_budget("kid_a", now) == 0.0


def test_refill_over_wall_time(tmp_path):
    s = _store(tmp_path)
    now = datetime(2026, 6, 20, 12, 0, tzinfo=UTC)
    s.debit_disclosure_budget("kid_a", 1.0, now)  # → 0.0
    # after 1 day, refills by KINDLED_LINK_BUDGET_REFILL_PER_DAY (0.5)
    later = now + timedelta(days=1)
    assert abs(s.get_disclosure_budget("kid_a", later) - dev_constants.KINDLED_LINK_BUDGET_REFILL_PER_DAY) < 1e-9
    # never exceeds MAX
    much_later = now + timedelta(days=10)
    assert s.get_disclosure_budget("kid_a", much_later) == dev_constants.KINDLED_LINK_BUDGET_MAX


def test_debit_refills_to_now_before_subtracting(tmp_path):
    s = _store(tmp_path)
    now = datetime(2026, 6, 20, 12, 0, tzinfo=UTC)
    s.debit_disclosure_budget("kid_a", 1.0, now)  # → 0.0 at `now`
    later = now + timedelta(days=1)  # refilled to 0.5
    s.debit_disclosure_budget("kid_a", 0.2, later)  # 0.5 - 0.2 = 0.3
    assert abs(s.get_disclosure_budget("kid_a", later) - 0.3) < 1e-9


def test_a_debit_from_a_clock_that_ran_ahead_refills_from_the_first_look(tmp_path):
    """#1007: it stayed empty until the stored date came, and an empty budget holds every message."""
    s = _store(tmp_path)
    now = datetime(2026, 6, 20, 12, 0, tzinfo=UTC)
    s.debit_disclosure_budget("kid_a", 1.0, now + timedelta(days=365))
    assert s.get_disclosure_budget("kid_a", now) == 0.0
    s.close()
    s = _store(tmp_path)  # it is stored, so it holds after a restart too
    assert abs(s.get_disclosure_budget("kid_a", now + timedelta(days=1)) - 0.5) < 1e-9


@pytest.mark.no_base_failure(reason="guards that the fix of #1007 leaves a right time alone when the clock is behind")
def test_a_look_under_a_clock_that_is_behind_refills_nothing(tmp_path):
    """The stored time is right then. Moved back, it would count the time the clock was behind as time to recover."""
    s = _store(tmp_path)
    now = datetime(2026, 6, 20, 12, 0, tzinfo=UTC)
    s.debit_disclosure_budget("kid_a", 1.0, now)
    s.get_disclosure_budget("kid_a", now - timedelta(days=1))
    assert s.get_disclosure_budget("kid_a", now) == 0.0


def test_a_debit_made_during_the_read_keeps_its_time(tmp_path, monkeypatch):
    s, other = _store(tmp_path), _store(tmp_path)
    now = datetime(2026, 6, 20, 12, 0, tzinfo=UTC)
    s.debit_disclosure_budget("kid_a", 1.0, now + timedelta(days=365))

    def read_while_another_process_debits(value):
        other._conn.execute("UPDATE disclosure_budget SET budget = 0.25, updated_at = ?", ((now + timedelta(hours=1)).isoformat(),))
        other._conn.commit()
        return datetime.fromisoformat(value)

    monkeypatch.setattr(store_module, "lenient_utc", read_while_another_process_debits)
    s.get_disclosure_budget("kid_a", now)
    monkeypatch.undo()
    assert s.get_disclosure_budget("kid_a", now + timedelta(hours=1)) == 0.25
