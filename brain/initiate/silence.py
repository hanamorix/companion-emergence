"""What becomes of a message she sent that the user saw and did not answer on its card (#941).

If the user's first chat line comes within an hour of seeing it, nobody can say whether that was the answer: the state becomes
``acknowledged_unclear``. If it comes later that day, she was passed over: ``unanswered``, once the day is over. A user who
did not chat that day was away, and nothing is recorded.
"""

from __future__ import annotations

from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

from brain.health.json_io import Recovery, iter_jsonl
from brain.ingest.buffer import archived_files_written_since
from brain.initiate.audit import awaits_answer, read_recent_audit, update_audit_state
from brain.initiate.memory import update_initiate_memory_for_state
from brain.initiate.schemas import AuditRow, StateName
from brain.memory.store import MemoryStore
from brain.persona_config import PersonaConfig
from brain.pronouns import resolve
from brain.utils.time import lenient_utc

_DAY = timedelta(hours=24)
_MAYBE_AN_ANSWER = timedelta(hours=1)


def record_silences(persona_dir: Path) -> None:
    now = datetime.now(UTC)
    waiting = []
    for row in read_recent_audit(persona_dir, window_hours=24 * 7, now=now):
        if _passed_over_so_far(row):
            steps = (row.delivery or {}).get("state_transitions") or []
            seen = next((lenient_utc(s.get("at")) for s in steps if s.get("to") == "read"), None)
            if seen is not None:
                waiting.append((row, seen))
    if not waiting:
        return
    chats = _user_chats_since(persona_dir, min(seen for _row, seen in waiting))
    for row, seen in waiting:
        first = min((at for at in chats if at > seen), default=None)
        if first is None or first > seen + _DAY:
            continue  # away that day
        if first <= seen + _MAYBE_AN_ANSWER:
            _record(persona_dir, row, "acknowledged_unclear", now.isoformat())
        elif seen + _DAY <= now:
            _record(persona_dir, row, "unanswered", now.isoformat())


def _user_chats_since(persona_dir: Path, since: datetime) -> list[datetime]:
    """When the user wrote in the chat from ``since`` on. The open conversations are read first: one that is closed meanwhile
    is then found in the archive. A file that can't be read raises, and the next tick tries again: its lines could be the
    answer."""
    found = []
    for path in (persona_dir / "active_conversations").glob("*.jsonl"):
        found += [turn.get("ts") for turn in iter_jsonl(path, recover=Recovery.RAISE) if turn.get("speaker") == "user"]
    for path in archived_files_written_since(persona_dir, since):
        found += [turn.get("ts") for turn in iter_jsonl(path, recover=Recovery.RAISE) if turn.get("speaker") == "user"]
    return [at for ts in found if (at := lenient_utc(ts)) is not None and at >= since]


def _passed_over_so_far(row: AuditRow) -> bool:
    """Seen, and not answered, closed or recorded here yet. A voice edit waits for a yes or no however long it takes."""
    state = (row.delivery or {}).get("current_state")
    return row.kind != "voice_edit_proposal" and state == "read" and awaits_answer(row.to_dict())


def _record(persona_dir: Path, row: AuditRow, state: StateName, at: str) -> None:
    config = PersonaConfig.load(persona_dir / "persona_config.json")
    # Opened first: when it can't be, the message stays as it is for the next tick.
    with closing(MemoryStore(persona_dir / "memories.db", integrity_check=False)) as store:
        # Checked again under the log's lock: an answer that came in the meantime stands.
        if not update_audit_state(persona_dir, audit_id=row.audit_id, new_state=state, at=at, only_if=_passed_over_so_far):
            return
        update_initiate_memory_for_state(
            store,
            audit_id=row.audit_id,
            subject=row.subject,
            message=row.tone_rendered,
            new_state=state,
            ts=at,
            user_name=config.user_name or "my user",
            pronouns=resolve(config.user_pronouns),
        )
