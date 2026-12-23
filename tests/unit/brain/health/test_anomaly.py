"""Tests for brain.health.anomaly — BrainAnomaly + AlarmEntry frozen dataclasses."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from typing import get_args

import pytest

from brain.health.anomaly import LEGAL_PAIRS, AlarmEntry, AnomalyAction, AnomalyKind, BrainAnomaly


def test_brain_anomaly_construction() -> None:
    a = BrainAnomaly(
        timestamp=datetime(2026, 4, 25, 18, 30, tzinfo=UTC),
        file="emotion_vocabulary.json",
        kind="json_parse_error",
        action="restored_from_bak1",
        quarantine_path="emotion_vocabulary.json.corrupt-2026-04-25T18:30:00Z",
        likely_cause="user_edit",
        detail="Expecting ',' delimiter: line 12 column 5",
    )
    assert a.file == "emotion_vocabulary.json"
    assert a.kind == "json_parse_error"
    assert a.likely_cause == "user_edit"


def test_brain_anomaly_is_frozen() -> None:
    a = BrainAnomaly(
        timestamp=datetime.now(UTC),
        file="x.json",
        kind="json_parse_error",
        action="reset_to_default",
        quarantine_path=None,
        likely_cause="unknown",
        detail="",
    )
    with pytest.raises(FrozenInstanceError):
        a.file = "mutated"  # type: ignore[misc]


def test_brain_anomaly_to_dict_serialises_iso_utc() -> None:
    a = BrainAnomaly(
        timestamp=datetime(2026, 4, 25, 18, 30, tzinfo=UTC),
        file="x.json",
        kind="schema_mismatch",
        action="reset_to_default",
        quarantine_path=None,
        likely_cause="unknown",
        detail="missing 'emotions' key",
    )
    d = a.to_dict()
    assert d["timestamp"].endswith("Z")
    assert d["file"] == "x.json"
    assert d["quarantine_path"] is None


def test_alarm_entry_is_frozen() -> None:
    e = AlarmEntry(
        file="memories.db",
        kind="sqlite_integrity_fail",
        first_seen_at=datetime.now(UTC),
        occurrences_in_window=1,
    )
    with pytest.raises(FrozenInstanceError):
        e.file = "x"  # type: ignore[misc]


# ---- #838 6.1: the new kinds and actions and the one table of legal pairs ----------------------------------------------------

# 6.1's list, one item to the (kind, action) pairs that name it (the names are the builder's, spec 6.5)
SPEC_6_1 = {
    "I/O fault": [("io_fault", "alarmed_unrecoverable")],
    "a file that cannot be read, replaced or reset (2.3)": [
        ("io_fault", "restored_from_bak1"),
        ("io_fault", "restored_from_bak2"),
        ("io_fault", "restored_from_bak3"),
        ("io_fault", "restored_from_copy"),
        ("io_fault", "reset_to_default"),
    ],
    "records put back from a daily copy": [("json_parse_error", "records_put_back")],
    "keep-aside": [("json_parse_error", "kept_aside")],
    "database restore": [("sqlite_integrity_fail", "database_restored")],
    "replay": [("sqlite_integrity_fail", "database_replayed")],
    "stop": [("sqlite_integrity_fail", "app_stopped")],
    "repair process failed and retried": [("sqlite_integrity_fail", "repair_retried")],
    "salvage offered and agreed": [("sqlite_integrity_fail", "salvage_offered"), ("sqlite_integrity_fail", "salvage_agreed")],
    "restore without replay": [("sqlite_integrity_fail", "restored_without_replay")],
    "add-back offered and answered": [
        ("sqlite_integrity_fail", "add_back_offered"),
        ("sqlite_integrity_fail", "add_back_answered"),
    ],
    "voice.md salvage or replace offered and answered": [("json_parse_error", "voice_offered"), ("json_parse_error", "voice_answered")],
    "new key offered and answered": [("key_invalid", "new_key_offered"), ("key_invalid", "new_key_answered")],
    "rebuildable database put back or rebuilt": [
        ("sqlite_integrity_fail", "rebuildable_put_back"),
        ("sqlite_integrity_fail", "rebuildable_rebuilt"),
    ],
    "database cannot be read or fixed": [("sqlite_integrity_fail", "database_unfixable")],
    "blob move-aside": [("blob_mismatch", "blob_moved_aside")],
    "key restore": [("key_invalid", "key_restored")],
}
# what the code emitted before this step: all of it must stay legal
EMITTED_TODAY = [
    (kind, action)
    for kind in ("json_parse_error", "schema_mismatch")
    for action in (
        "restored_from_bak1",
        "restored_from_bak2",
        "restored_from_bak3",
        "reset_to_default",
        "reconstructed_from_memories",
        "alarmed_unrecoverable",
        "verify_after_write_failed",
    )
] + [("sqlite_integrity_fail", "alarmed_unrecoverable")]


def test_the_legal_pairs_table_and_the_two_literals_name_the_same_things() -> None:
    kinds, actions = set(get_args(AnomalyKind)), set(get_args(AnomalyAction))
    assert set(LEGAL_PAIRS) == kinds
    assert set().union(*LEGAL_PAIRS.values()) == actions  # every action goes with some kind, and no pair names an unknown action
    assert all(pairs for pairs in LEGAL_PAIRS.values())


@pytest.mark.parametrize("pair", EMITTED_TODAY, ids=lambda p: f"{p[0][:6]}-{p[1][:12]}")
def test_every_pair_the_code_emitted_before_stays_legal(pair: tuple[str, str]) -> None:
    kind, action = pair
    assert action in LEGAL_PAIRS[kind]


@pytest.mark.parametrize("item", sorted(SPEC_6_1), ids=lambda i: i.split()[0][:12])
def test_each_item_of_the_6_1_list_is_a_legal_pair_that_round_trips(item: str) -> None:
    assert SPEC_6_1[item]
    for kind, action in SPEC_6_1[item]:
        assert action in LEGAL_PAIRS[kind]
        a = BrainAnomaly(
            timestamp=datetime(2026, 12, 15, 9, 0, tzinfo=UTC),
            file="x",
            kind=kind,  # type: ignore[arg-type]
            action=action,  # type: ignore[arg-type]
            quarantine_path=None,
            likely_cause="unknown",
            detail="d",
        )
        assert BrainAnomaly.from_dict(a.to_dict()) == a


@pytest.mark.parametrize(
    "pair",
    [
        ("schema_mismatch", "database_restored"),
        ("json_parse_error", "database_restored"),
        ("blob_mismatch", "key_restored"),
        ("key_invalid", "blob_moved_aside"),
        ("io_fault", "database_restored"),
        ("sqlite_integrity_fail", "reset_to_default"),
        ("schema_mismatch", "voice_offered"),
    ],
    ids=lambda p: f"{p[0][:8]}-{p[1][:10]}",
)
def test_nonsense_pairs_are_not_legal(pair: tuple[str, str]) -> None:
    kind, action = pair
    assert action not in LEGAL_PAIRS[kind]


def test_the_legal_pairs_table_is_read_only() -> None:
    with pytest.raises(TypeError):
        LEGAL_PAIRS["x"] = frozenset()  # type: ignore[index]
