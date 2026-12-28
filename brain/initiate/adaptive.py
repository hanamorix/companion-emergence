"""Adaptive-D layer for v0.0.11 (Bundle C).

When `<persona_dir>/d_mode.json` is set to `"adaptive"`, D-reflection's
system message gets a calibration block prepended summarising the
companion's recent editorial track record. Default behaviour is
`"stateless"` — no calibration block, D behaves exactly as in v0.0.10.

Spec: the 2026-05-13 v0.0.11 design, never committed and lost (#797).
"""

from __future__ import annotations

import json
import logging
import statistics
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from brain import prompt_strings
from brain.health import question_notice
from brain.health.json_io import (
    JsonFileError,
    JsonRead,
    Recovery,
    append_jsonl,
    iter_jsonl,
    read_json_result,
)
from brain.paths import kindled_name

logger = logging.getLogger(__name__)


DMode = Literal["stateless", "adaptive"]
_VALID_MODES: frozenset[str] = frozenset({"stateless", "adaptive"})


def _mode_in_use(raw: dict[str, Any]) -> DMode | None:
    """The mode the loaded file names; None for one the app does not know."""
    mode = raw.get("mode")
    return mode if isinstance(mode, str) and mode in _VALID_MODES else None  # type: ignore[return-value]  # a list is no key


def read_d_mode(persona_dir: Path) -> JsonRead:
    """The one read of ``<persona_dir>/d_mode.json``, for :func:`load_d_mode` and the health walk. The file is written by hand, by
    no code of the app, and holds one setting: a damaged one is put back from a backup, else reset to the standard value, and
    the user is told with the value it has now (#838 3.10, B69). Whichever reader meets it first does both. ``JsonFileError``
    when it cannot be read.

    Accepted edge (#838 3.10): a damaged file that is a link becomes a plain file, as the other settings files do; what it
    pointed at is not touched."""
    path = persona_dir / "d_mode.json"
    res = read_json_result(path, default=lambda: {"mode": "stateless"}, expect=dict, recover=Recovery.HEAL, persona_dir=persona_dir)  # json-io: ok -- 3.10
    if res.anomaly is not None:
        kept = res.anomaly.quarantine_path
        said = (
            f'{path} was damaged and the app repaired it. The setting "mode" is now "{_mode_in_use(res.data) or "stateless"}". '
            f'With "adaptive", {kindled_name(persona_dir)} looks at how its earlier messages to you went when it decides '
            'whether to send a new one on its own. With "stateless", the standard value, it does not. If you want the other '
            f"value, change it in {path}."
        )
        question_notice.tell_repaired(persona_dir, path, None, None if kept is None else persona_dir / kept, said=said)
    return res


def load_d_mode(persona_dir: Path) -> DMode:
    """Read `<persona_dir>/d_mode.json` and return the mode.

    Missing file, unreadable file, or unknown mode values all fall back to
    `"stateless"`; a damaged file is repaired first (:func:`read_d_mode`).
    """
    if not (persona_dir / "d_mode.json").exists():
        return "stateless"
    try:
        raw = read_d_mode(persona_dir).data
    except JsonFileError as exc:  # json-io: ok -- the read has its own row; the mode is the default until the file reads again
        logger.warning("d_mode.json cannot be used (%s); falling back to stateless", exc)
        return "stateless"
    mode = _mode_in_use(raw)
    if mode is None:
        logger.warning("d_mode.json has unknown mode %r; falling back to stateless", raw.get("mode"))
        return "stateless"
    return mode


@dataclass(frozen=True)
class CalibrationRow:
    """One row in d_calibration.jsonl — a closed D-decision."""

    ts_decision: str
    ts_closed: str
    candidate_id: str
    source: str
    decision: Literal["promote", "filter"]
    confidence: Literal["high", "medium", "low"]
    model_tier: Literal["haiku", "sonnet"]
    promoted_to_state: str | None
    filtered_recurred: bool | None
    reason_short: str

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "ts_decision": self.ts_decision,
            "ts_closed": self.ts_closed,
            "candidate_id": self.candidate_id,
            "source": self.source,
            "decision": self.decision,
            "confidence": self.confidence,
            "model_tier": self.model_tier,
            "outcome": {
                "promoted_to_state": self.promoted_to_state,
                "filtered_recurred": self.filtered_recurred,
            },
            "reason_short": self.reason_short,
        }
        return d

    def to_jsonl(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> CalibrationRow:
        outcome = d.get("outcome", {})
        return cls(
            ts_decision=d["ts_decision"],
            ts_closed=d["ts_closed"],
            candidate_id=d["candidate_id"],
            source=d["source"],
            decision=d["decision"],
            confidence=d["confidence"],
            model_tier=d["model_tier"],
            promoted_to_state=outcome.get("promoted_to_state"),
            filtered_recurred=outcome.get("filtered_recurred"),
            reason_short=d.get("reason_short", ""),
        )

    @classmethod
    def from_jsonl(cls, line: str) -> CalibrationRow:
        return cls.from_dict(json.loads(line))


def append_calibration_row(persona_dir: Path, row: CalibrationRow) -> None:
    """Append one row to d_calibration.jsonl. Creates file lazily; never raises."""
    append_jsonl(persona_dir / "d_calibration.jsonl", row.to_dict(), on_error="log", nonfinite="null")


def read_recent_calibration_rows(
    persona_dir: Path,
    *,
    limit: int,
) -> Iterator[CalibrationRow]:
    """Yield the most-recent `limit` calibration rows, newest first, one per candidate: a message answered after it was
    closed has a second row, and the later one counts (#999).

    Tolerant of missing file (yields nothing) and corrupt rows (skipped).
    """
    rows: list[CalibrationRow] = []
    for rec in iter_jsonl(persona_dir / "d_calibration.jsonl", recover=Recovery.RAISE, persona_dir=persona_dir):
        try:
            rows.append(CalibrationRow.from_dict(rec))
        except KeyError:
            continue
    newest: dict[str, CalibrationRow] = {}
    for row in reversed(rows):
        newest.setdefault(row.candidate_id, row)
    yield from list(newest.values())[:limit]


# Text externalized to prompt_strings.toml [initiate.adaptive] (issue #129 stage 1).
_CALIBRATION_BLOCK_TEMPLATE = prompt_strings.register("initiate.adaptive.calibration_block_template")


def build_calibration_block(persona_dir: Path, *, user_name: str) -> str:
    """Render the calibration block for D's adaptive system message.

    Reads the last 20 closed rows from d_calibration.jsonl. Counts buckets
    by outcome. Returns a formatted block ready to prepend to D's system
    message. With no history, all bucket counts are 0.
    """
    rows = list(read_recent_calibration_rows(persona_dir, limit=20))

    n_replied = sum(
        1 for r in rows if r.decision == "promote" and r.promoted_to_state == "replied_explicit"
    )
    n_acknowledged = sum(
        1 for r in rows if r.decision == "promote" and r.promoted_to_state == "acknowledged_unclear"
    )
    n_dismissed = sum(
        1 for r in rows if r.decision == "promote" and r.promoted_to_state == "dismissed"
    )
    # "Pending" = promoted rows not yet closed. read_recent_calibration_rows
    # only returns closed rows, so this is 0 from the calibration view.
    # The block still shows the bucket for completeness.
    n_pending = 0

    n_stayed_silent = sum(
        1 for r in rows if r.decision == "filter" and r.filtered_recurred is False
    )
    n_recurred = sum(1 for r in rows if r.decision == "filter" and r.filtered_recurred is True)

    return _CALIBRATION_BLOCK_TEMPLATE.format(
        n_replied=n_replied,
        n_acknowledged=n_acknowledged,
        n_dismissed=n_dismissed,
        n_unanswered=sum(1 for r in rows if r.decision == "promote" and r.promoted_to_state == "unanswered"),
        n_pending=n_pending,
        n_stayed_silent=n_stayed_silent,
        n_recurred=n_recurred,
        user_name=user_name,
    )


@dataclass(frozen=True)
class DriftAlert:
    """Signal that D-reflection's promote-rate has drifted from its
    historical median. Emitted by detect_drift; consumed by the
    supervisor for operator-tier telemetry."""

    current_rate: float
    historical_median: float
    delta_sigma: float


def _read_all_d_calls(persona_dir: Path) -> list:
    """Read every row from initiate_d_calls.jsonl without a time filter."""
    from brain.initiate.d_call_schema import DCallRow

    rows = []
    for rec in iter_jsonl(persona_dir / "initiate_d_calls.jsonl", recover=Recovery.RAISE, persona_dir=persona_dir):
        try:
            rows.append(DCallRow.from_dict(rec))
        except KeyError:
            continue
    return rows


# Failure types of a D call that made no decision: its row's promote rate is 0 only because nothing was decided (#841).
# A both_low_confidence call did decide (every unsure candidate was forced to filter), so its row counts.
_NO_DECISION_FAILURES = frozenset({"timeout", "rate_limit", "provider_error", "malformed_json"})


def _rows_that_decided(rows: list) -> list:
    """The D-call rows whose call made a decision: every row except those of the no-decision failure types."""
    return [r for r in rows if r.failure_type not in _NO_DECISION_FAILURES]


def detect_drift(persona_dir: Path) -> DriftAlert | None:
    """Compare recent D promote-rate against historical median.

    Returns a DriftAlert when |delta| > 2 * historical_stdev_via_MAD.
    Returns None when history is insufficient or flat.
    """
    rows = _rows_that_decided(_read_all_d_calls(persona_dir))
    if len(rows) < 100:
        return None  # bootstrap floor

    rows.sort(key=lambda r: r.ts)
    current = rows[-30:]
    historical = rows[:-30]
    if len(historical) < 50:
        return None  # still bootstrapping

    def promote_rate(rs: list) -> float:
        total_in = sum(r.candidates_in for r in rs)
        total_promoted = sum(r.promoted_out for r in rs)
        return total_promoted / max(1, total_in)

    current_rate = promote_rate(current)
    historical_rates = [promote_rate([r]) for r in historical if r.candidates_in > 0]
    if len(historical_rates) < 2:
        return None
    historical_median = statistics.median(historical_rates)
    # Use sample stdev; MAD collapses to 0 when > 50 % of per-row rates
    # are identical (common with small candidates_in values).
    historical_stdev = statistics.stdev(historical_rates)

    if historical_stdev < 1e-6:
        return None  # flat history; can't detect drift meaningfully

    delta_sigma = abs(current_rate - historical_median) / historical_stdev
    if delta_sigma > 2.0:
        return DriftAlert(
            current_rate=current_rate,
            historical_median=historical_median,
            delta_sigma=delta_sigma,
        )
    return None
