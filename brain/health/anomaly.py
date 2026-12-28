"""BrainAnomaly + AlarmEntry — structured records of detection events."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Literal

from brain.utils.time import iso_utc, parse_iso_utc

# What was found. `io_fault` is a file or database whose bytes could not be read (not damage: only a file still unreadable at the
# maintenance pass, and not a data-loss file, is replaced, `brain.health.unreadable`); `blob_mismatch` a stored blob whose hash
# differs from its name; `key_invalid` the link key (#838 spec 2.3, 6.1, 9.2, 9.3).
AnomalyKind = Literal[
    "json_parse_error",
    "schema_mismatch",
    "sqlite_integrity_fail",
    "io_fault",
    "blob_mismatch",
    "key_invalid",
]
# What was done. The first seven are what the app has always recorded; the rest are the names #838 spec 6.1 lists, one per thing it
# lists (names are the builder's, spec 6.5): `kept_aside` (damaged lines kept aside, 4.1, and a damaged database set kept aside by
# `sqlite_open.move_database_aside`, 8.1, which writes it under kind `sqlite_integrity_fail`), the database actions (8.5 to 8.11), the
# `voice.md` and new-key offers and answers (3.10, 9.3, 6.5), the blob move-aside and put-back (9.2), the key restore (9.3) and the
# records put back from a file's daily copy (7.7, 7.8), the replace offer and its answer (6.5), and the repair of a file entry by
# entry (3.13 to 3.15): entries put back or settings set to their standard value (`entries_put_back`), or left out, or possibly lost
# (`entries_left_out`). The names of what is
# not built yet are emitted by no code until the step that builds it.
AnomalyAction = Literal[
    "restored_from_bak1",
    "restored_from_bak2",
    "restored_from_bak3",
    "reset_to_default",
    "reconstructed_from_memories",
    "alarmed_unrecoverable",
    "verify_after_write_failed",
    "kept_aside",
    "database_restored",
    "database_replayed",
    "app_stopped",
    "repair_retried",
    "damage_not_found",
    "salvage_offered",
    "salvage_agreed",
    "restored_without_replay",
    "add_back_offered",
    "add_back_answered",
    "voice_offered",
    "voice_answered",
    "new_key_offered",
    "new_key_answered",
    "rebuildable_put_back",
    "rebuildable_rebuilt",
    "database_unfixable",
    "blob_moved_aside",
    "blob_put_back",
    "key_restored",
    "records_put_back",
    "restored_from_copy",
    "replace_offered",
    "replace_answered",
    "indexes_rebuilt",
    "entries_put_back",
    "entries_left_out",
]
LikelyCause = Literal["user_edit", "disk", "unknown"]

_FILE_ACTIONS = frozenset(
    {
        "restored_from_bak1",
        "restored_from_bak2",
        "restored_from_bak3",
        "reset_to_default",
        "reconstructed_from_memories",
        "alarmed_unrecoverable",
        "verify_after_write_failed",
        "kept_aside",
        "entries_put_back",
        "entries_left_out",
    }
)
_DATABASE_ACTIONS = frozenset(
    {
        "database_restored",
        "database_replayed",
        "app_stopped",
        "repair_retried",
        "damage_not_found",
        "salvage_offered",
        "salvage_agreed",
        "restored_without_replay",
        "rebuildable_put_back",
        "rebuildable_rebuilt",
        "database_unfixable",
        "indexes_rebuilt",
    }
)
# The one table of which actions may go with which kind (#838 spec 6.1, "their legal pairs"). `brain.health.report` warns about a row
# whose pair is not here and still writes it, so a naming slip never loses a row; a test pins this table to the two Literals above.
# The alarm's other rules apply to every kind (`alarm.py`): a kind of `sqlite_integrity_fail` fires it on ONE row, so every database action
# (the salvage's offer and agreement too) is an alarm until acknowledged; `reset_to_default` on an identity file fires it on one row; six rows of any
# kind for one file inside seven days fire it; an acknowledgement names a file, so it clears every kind of that file's name.
LEGAL_PAIRS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "json_parse_error": _FILE_ACTIONS | {"voice_offered", "voice_answered", "records_put_back"},
        "schema_mismatch": _FILE_ACTIONS | {"indexes_rebuilt"},  # `indexes_rebuilt`: the search index of works.db made anew (B76)
        "sqlite_integrity_fail": frozenset({"alarmed_unrecoverable", "kept_aside"}) | _DATABASE_ACTIONS,
        "io_fault": frozenset(
            {
                "alarmed_unrecoverable",
                "restored_from_bak1",
                "restored_from_bak2",
                "restored_from_bak3",
                "restored_from_copy",
                "reset_to_default",
                "replace_offered",
                "replace_answered",
                "add_back_offered",  # an offer, not a fault: the restore's own rows raise the database's alarm
                "add_back_answered",
                "kept_aside",  # the tuned judge rebuilt after a lasting fault (3.10)
            }
        ),
        "blob_mismatch": frozenset({"blob_moved_aside", "blob_put_back", "alarmed_unrecoverable"}),
        "key_invalid": frozenset({"key_restored", "new_key_offered", "new_key_answered", "alarmed_unrecoverable"}),
    }
)


@dataclass(frozen=True)
class BrainAnomaly:
    timestamp: datetime
    file: str
    kind: AnomalyKind
    action: AnomalyAction
    quarantine_path: str | None  # the kept-aside copy, relative to the persona folder (damaged_files/<stamp>/...); None if none was kept
    likely_cause: LikelyCause
    detail: str
    # True when the json_io read that returned this anomaly has written its own alarm-log row for it, so a caller's own row
    # leaves it out (one row per anomaly, #838 B5Q3). Not part of the row itself.
    row_written: bool = field(default=False, compare=False)

    def to_dict(self) -> dict:
        return {
            "timestamp": iso_utc(self.timestamp),
            "file": self.file,
            "kind": self.kind,
            "action": self.action,
            "quarantine_path": self.quarantine_path,
            "likely_cause": self.likely_cause,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, data: dict) -> BrainAnomaly:
        return cls(
            timestamp=parse_iso_utc(data["timestamp"]),
            file=str(data["file"]),
            kind=data["kind"],
            action=data["action"],
            quarantine_path=data.get("quarantine_path"),
            likely_cause=data.get("likely_cause", "unknown"),
            detail=str(data.get("detail", "")),
        )


@dataclass(frozen=True)
class AlarmEntry:
    file: str
    kind: str
    first_seen_at: datetime
    occurrences_in_window: int
    # True when ``occurrences_in_window`` is a floor, not the exact count (and ``first_seen_at`` the oldest row counted, not
    # the oldest in the window): the reader stopped once the alarm had what it needed. Anomaly alarms are exact.
    at_least: bool = False


class BrainIntegrityError(Exception):
    """Raised when a SQLite database fails PRAGMA integrity_check.

    The brain's memory or hebbian graph is unrecoverable from this state
    in v1 — surfaces as a Layer 3 alarm in the audit log.
    """

    def __init__(self, db_path: str, detail: str) -> None:
        super().__init__(f"integrity check failed for {db_path}: {detail}")
        self.db_path = db_path
        self.detail = detail
