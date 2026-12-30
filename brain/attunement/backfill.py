"""One-time backfill migration over historical chat buffer.

Chunks the buffer into rolling windows, applies a stratified sample (Task 15),
runs the detector on each sampled window (Task 16), and emits a single
backfill_complete event (Task 17).

This file currently exposes only the windowing primitives; subsequent tasks
add the sampling, state-resume, trigger, and orchestration logic.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass, replace
from datetime import UTC
from datetime import datetime as _datetime
from pathlib import Path

from brain import dev_constants
from brain.attunement.store import BufferTurn
from brain.health.json_io import Recovery, iter_jsonl, json_bytes, read_json, write_json
from brain.utils.file_ops import stat_path

_log = logging.getLogger(__name__)
_STATE_FILE = "backfill_state.json"


@dataclass(frozen=True)
class Window:
    id: str           # stable cursor ("window-0", "window-1", ...)
    turns: tuple[BufferTurn, ...]  # immutable view of the window's turns


def _window_tokens(window: Window) -> frozenset[str]:
    """Lowercased word tokens across all turns in the window."""
    tokens: set[str] = set()
    for turn in window.turns:
        for word in turn.content.lower().split():
            tokens.add(word)
    return frozenset(tokens)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


_CLUSTER_THRESHOLD = 0.5


def _cluster_windows(windows: list[Window]) -> list[list[Window]]:
    """Group windows by lexical similarity (jaccard >= 0.5).

    Greedy single-linkage clustering: walk windows in order, assign each
    to the first existing cluster whose representative has jaccard >= 0.5,
    otherwise start a new cluster. Deterministic by input order.
    """
    clusters: list[list[Window]] = []
    fingerprints: list[frozenset[str]] = []
    for w in windows:
        tokens = _window_tokens(w)
        placed = False
        for idx, rep in enumerate(fingerprints):
            if _jaccard(tokens, rep) >= _CLUSTER_THRESHOLD:
                clusters[idx].append(w)
                placed = True
                break
        if not placed:
            clusters.append([w])
            fingerprints.append(tokens)
    return clusters


def select_sample(windows: list[Window], *, rate: float = 0.2) -> list[Window]:
    """Stratified sample with topic-diversity weighting.

    Clusters windows by jaccard token overlap; picks one window per cluster
    before doubling up within any cluster. Returns at least one window when
    input is non-empty (rounds rate * count up to 1 if needed).

    Deterministic: same input → same output. No randomness.
    """
    if not windows:
        return []

    clusters = _cluster_windows(windows)
    target = max(1, round(len(windows) * rate))

    sample: list[Window] = []
    # First pass: one window per cluster (the first one — deterministic by order)
    for cluster in clusters:
        if len(sample) >= target:
            break
        sample.append(cluster[0])

    # Second pass: fill remainder by walking clusters round-robin and picking
    # the next un-picked window from each. Deterministic order.
    if len(sample) < target:
        picked = {id(w) for w in sample}
        round_idx = 1
        while len(sample) < target:
            added = False
            for cluster in clusters:
                if round_idx < len(cluster) and id(cluster[round_idx]) not in picked:
                    sample.append(cluster[round_idx])
                    picked.add(id(cluster[round_idx]))
                    added = True
                    if len(sample) >= target:
                        break
            if not added:
                break  # exhausted all clusters
            round_idx += 1

    return sample


# ---------------------------------------------------------------------------
# run_backfill orchestrator (Task 16)
# ---------------------------------------------------------------------------

def _state_path(persona_dir: Path) -> Path:
    return persona_dir / "attunement" / _STATE_FILE


def done_state_if_learned(persona_dir: Path) -> bytes | None:
    """The bytes of :func:`_done_state`, for the look at unreadable files, which writes them in the place of a lost state."""
    state = _done_state(persona_dir)
    return None if state is None else json_bytes(state, sort_keys=True)


def _done_state(persona_dir: Path) -> dict | None:
    """A state that says the backfill is done, when patterns have been learned, else None. Raises ``OSError`` while the learned
    patterns cannot be read.

    Stands in for a state that is lost (#838 B73): a pass over the history it already covered would count the same evidence
    again. No windows are recorded, so no feed line comes of it."""
    from brain.attunement.schemas import BackfillState
    from brain.attunement.store import _learned_patterns_path, read_learned_patterns

    if not read_learned_patterns(persona_dir):
        if stat_path(_learned_patterns_path(persona_dir)) is not None:
            raise OSError("the old pattern file is not moved into the database yet")  # it can hold patterns (#854)
        return None
    state =BackfillState(
        started_at=_now_iso_str(_datetime.now(UTC)),
        total_windows=0,
        sampled_windows=0,
        processed_windows=0,
        patterns_emitted=0,
        status="complete",
        last_cursor="",
        schema_version=dev_constants.ATTUNEMENT_SCHEMA_VERSION,
    )
    return asdict(state)


def _now_iso_str(now: _datetime) -> str:
    return now.strftime("%Y-%m-%dT%H:%M:%SZ")


def read_state_file(persona_dir: Path) -> dict:
    """The state file's data, the one read of it; ``{}`` when it is missing. One that cannot be read raises ``OSError``.

    A damaged one is replaced by the "done" state when patterns have been learned (#838 B72), since ``{}`` would start the
    pass over history it already counted; while the patterns cannot be read it is left as it is."""
    path = _state_path(persona_dir)

    return read_json(
        path,
        default=(lambda: _done_state(persona_dir) or {}) if path.exists() else dict,
        recover=Recovery.CONTENT,
        expect=dict,
        persona_dir=persona_dir,
    )


def _load_state(persona_dir: Path):  # -> BackfillState | None
    from brain.attunement.schemas import BackfillState
    from brain.state_compat import from_known_fields

    raw = read_state_file(persona_dir)
    if not raw:
        return None
    try:
        return from_known_fields(BackfillState, raw)
    except (TypeError, ValueError) as exc:
        _log.warning("attunement backfill: corrupt state file: %s", exc)
        return None


def _save_state(persona_dir: Path, state) -> None:  # state: BackfillState
    write_json(_state_path(persona_dir), asdict(state), indent=2, sort_keys=True, fsync=False)


def _read_buffer_turns(persona_dir: Path) -> list[BufferTurn]:
    """Collect all user-role turns from active_conversations/*.jsonl, sorted by ts."""
    convs = persona_dir / "active_conversations"
    if not convs.exists():
        return []
    rows: list[tuple[str, BufferTurn]] = []
    for jsonl_file in sorted(convs.glob("*.jsonl")):
        for row in iter_jsonl(jsonl_file, recover=Recovery.RAISE, persona_dir=persona_dir):
            if row.get("role") != "user":
                continue
            tid = str(row.get("id") or row.get("ts") or "")
            content = str(row.get("content") or "")
            ts = str(row.get("ts") or "")
            if tid and content:
                rows.append((ts, BufferTurn(id=tid, content=content)))
    rows.sort(key=lambda r: r[0])
    return [t for _, t in rows]


def _cursor_index(windows: list[Window], cursor: str) -> int:
    """Return the index AFTER the cursor window. 0 if cursor empty or not found."""
    if not cursor:
        return 0
    for i, w in enumerate(windows):
        if w.id == cursor:
            return i + 1
    return 0


_MIN_TURNS_FOR_BACKFILL = 10

# Inter-call pacing between windows, so a backfill never bursts its whole daily
# budget of `claude -p` spawns in one sitting. Tests pass delay_s=0 to skip the
# wait.
_INTER_CALL_DELAY_S = 1.5

# Categories added in schema v0.0.29 that need a supplementary bootstrap
# when an existing persona's backfill completed at an older schema version.
# tone + cadence are already learned and must NOT be double-counted.
_NEW_CATEGORIES: frozenset[str] = frozenset({"topic_affinity", "response_shape", "relational"})


def should_run_backfill(persona_dir: Path) -> bool:
    """Detect whether backfill should run at startup.

    Returns True iff: persona has >= 10 inbound user turns AND no
    completed backfill_state.json exists (missing OR status != 'complete').
    """
    turns = _read_buffer_turns(persona_dir)
    if len(turns) < _MIN_TURNS_FOR_BACKFILL:
        return False
    existing = _load_state(persona_dir)
    if existing is not None and existing.status == "complete":
        return False
    if _unfinished_supplementary(existing):
        return False  # #473: resumed by should_run_supplementary_backfill, never as a full pass
    return True


def _unfinished_supplementary(state) -> bool:  # state: BackfillState | None
    return state is not None and state.pass_kind == "supplementary" and state.status != "complete"


def should_run_supplementary_backfill(persona_dir: Path) -> bool:
    """True iff a prior backfill completed at an OLDER schema version.

    The new category dimensions (topic_affinity, response_shape, relational)
    need a supplementary bootstrap from history.  Returns False when there is
    no prior completed state or when the completed state is already at the
    current dev_constants.ATTUNEMENT_SCHEMA_VERSION.
    """
    existing = _load_state(persona_dir)
    if _unfinished_supplementary(existing):
        return True  # #473: a supplementary pass that stopped early (refused, deferred, yielded) resumes
    if existing is None or existing.status != "complete":
        return False
    old, new = _schema_key(existing.schema_version), _schema_key(dev_constants.ATTUNEMENT_SCHEMA_VERSION)
    if old is None or new is None:  # unparseable: re-run on any difference, as before
        return existing.schema_version != dev_constants.ATTUNEMENT_SCHEMA_VERSION
    # Only OLDER: a newer version is what a rolled-back brain finds (#295).
    return old < new


_SCHEMA_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-([A-Za-z]+)\.?(\d*))?$")


def _schema_key(version: str) -> tuple[int, int, int, int, int] | None:
    """Sort key: 0.0.28-alpha.1 < 0.0.28-alpha.2 < 0.0.28 < 0.0.29. None if unparseable."""
    # ponytail: pre-release labels aren't ranked against each other (alpha.1 == beta.1);
    # only alpha has ever been used — rank labels if beta/rc ever appear.
    m = _SCHEMA_RE.match(version or "")
    if m is None:
        return None
    major, minor, patch, label, num = m.groups()
    return (int(major), int(minor), int(patch), 0 if label else 1, int(num or 0))


def run_backfill(
    persona_dir: Path,
    *,
    detector_fn=None,
    now_dt: _datetime | None = None,
    cap: int | None = None,
    only_categories: frozenset[str] | None = None,
    supplementary: bool = False,
    delay_s: float = _INTER_CALL_DELAY_S,
):
    """Run (or resume) the one-time backfill migration.

    Reads existing backfill_state.json if present; resumes from last_cursor.
    Halts at daily cap with status='deferred_to_next_day'.
    Returns the final BackfillState.

    When *supplementary=True* the existing completed state is bypassed and a
    fresh pass is started from the beginning (used by run_supplementary_backfill
    to bootstrap new category dimensions after a schema upgrade).

    When *only_categories* is set and *detector_fn* is None, the default
    detector is wrapped to restrict extraction to those categories so existing
    tone/cadence patterns are not double-counted.
    """
    from brain.attunement.budget import consume_call as _attunement_consume_call
    from brain.attunement.budget import get_remaining as _attunement_budget_remaining
    from brain.attunement.budget import lock as _attunement_budget_lock
    from brain.attunement.crystallise import check_crystallisations
    from brain.attunement.schemas import (
        BackfillState,
    )
    from brain.attunement.store import merge_into_learned
    from brain.body.session_hours import compute_active_session_hours
    from brain.bridge import cli_throttle

    # cli_throttle is imported locally: brain.bridge pulls in the supervisor, so
    # a module-level import would be circular. compute_active_session_hours is
    # the layer-neutral primitive (brain/body/session_hours.py).

    if cap is None:
        cap = dev_constants.ATTUNEMENT_DAILY_BUDGET_DEFAULT

    now_dt = now_dt or _datetime.now(UTC)
    now_iso = _now_iso_str(now_dt)

    existing = _load_state(persona_dir)
    # Normal path: short-circuit if already complete.
    # Supplementary path: bypass the early-return — the whole point is to
    # re-run after a prior completion, starting fresh at cursor=0.
    if not supplementary and existing is not None and existing.status == "complete":
        return existing

    # #473: a supplementary pass that stopped early resumes as itself: from its cursor, with the categories it
    # was started for (never tone / cadence), whatever this call asked for.
    resuming_supplementary = supplementary and _unfinished_supplementary(existing)
    if resuming_supplementary and existing.categories:
        only_categories = frozenset(existing.categories)

    if detector_fn is None:
        from brain.attunement.detector import run_detector as _default_detector
        _cname = persona_dir.name  # capture for closure
        _uname = ""
        _upron = None
        try:  # same fail-soft PersonaConfig read as the live pass-2 path
            from brain.persona_config import PersonaConfig

            _cfg = PersonaConfig.load(persona_dir / "persona_config.json", persona_dir=persona_dir)
            _uname = _cfg.user_name or ""
            _upron = _cfg.user_pronouns
        except Exception:  # noqa: BLE001
            pass
        if only_categories is not None:
            _cats = only_categories  # capture for closure

            def detector_fn(*, buffer_slice, reply_text):  # noqa: ANN001
                return _default_detector(
                    buffer_slice=buffer_slice,
                    reply_text=reply_text,
                    only_categories=_cats,
                    companion_name=_cname,
                    user_name=_uname,
                    user_pronouns=_upron,
                )
        else:
            def detector_fn(*, buffer_slice, reply_text):  # noqa: ANN001
                return _default_detector(
                    buffer_slice=buffer_slice,
                    reply_text=reply_text,
                    companion_name=_cname,
                    user_name=_uname,
                    user_pronouns=_upron,
                )

    turns = _read_buffer_turns(persona_dir)
    all_windows = window_buffer(turns)
    sampled = select_sample(all_windows)

    if resuming_supplementary:
        start_idx = _cursor_index(sampled, existing.last_cursor)
        last_cursor = existing.last_cursor
    elif supplementary:
        # Reprocess every window for the new categories (fresh cursor at index 0),
        # but PRESERVE the prior completed record — a supplementary pass augments
        # an existing backfill, it must not clobber the original started_at or
        # reset patterns_emitted. Counts accumulate; only the cursor resets.
        start_idx = 0
        last_cursor = ""
    else:
        start_idx = _cursor_index(sampled, existing.last_cursor) if existing else 0
        last_cursor = existing.last_cursor if existing else ""
    processed_so_far = existing.processed_windows if existing else 0
    started_at = existing.started_at if existing else now_iso
    patterns_emitted_so_far = existing.patterns_emitted if existing else 0

    state = BackfillState(
        started_at=started_at,
        total_windows=len(all_windows),
        sampled_windows=len(sampled),
        processed_windows=processed_so_far,
        patterns_emitted=patterns_emitted_so_far,
        status="running",
        last_cursor=last_cursor,
        schema_version=dev_constants.ATTUNEMENT_SCHEMA_VERSION,
        pass_kind="supplementary" if supplementary else "full",
        categories=tuple(sorted(only_categories)) if supplementary and only_categories is not None else None,
    )
    # #473: the start-of-run save is deferred to the first window whose detector call was not refused (or to the
    # budget deferral below), so a run refused at its first window leaves the state file exactly as it was.

    # #144: a zero-tagged guard — count detector
    # outcomes so a run where every call errored is not marked complete.
    attempted_this_run = 0
    succeeded_this_run = 0

    for i in range(start_idx, len(sampled)):
        window = sampled[i]

        # Yield gate (disk-based, restart-robust): stand down while the user is
        # actively chatting so the CLI is free for the interactive turn. The
        # cursor is already persisted, so the next pass resumes right here.
        if compute_active_session_hours(persona_dir, now=now_dt) > 0.0:
            _log.info(
                "attunement backfill: yielding — user actively chatting; "
                "will resume when idle (cursor=%s)",
                state.last_cursor,
            )
            return state

        # Global concurrency cap: one background CLI consumer at a time. Each
        # detector_fn call is a fresh `claude -p` spawn, and without this the
        # loop could issue up to `cap` of them while another engine held the
        # single slot — invisibly, since _inflight_background never saw them.
        # The slot wraps budget-check + detector + write-back so it covers the
        # whole per-window unit of work, and is released before the pacing sleep.
        with cli_throttle.background_slot() as slot:
            if not slot:
                # Return rather than break: falling through would run the
                # completion tail below and mark a partially-processed backfill
                # 'complete', which should_run_backfill treats as done forever.
                _log.info(
                    "attunement backfill: throttle slot unavailable — deferring; "
                    "cursor preserved (cursor=%s)",
                    state.last_cursor,
                )
                return state

            # #473: check the budget now (read-only) and charge it only after a call that was not refused. The budget
            # lock is held from the check to the charge, so pass-2 attunement (or another process) cannot check and
            # charge in between and push the day over its cap (review O-7).
            with _attunement_budget_lock(persona_dir):
                if _attunement_budget_remaining(persona_dir, now=now_dt, cap=cap) <= 0:
                    state = replace(state, status="deferred_to_next_day")
                    _save_state(persona_dir, state)
                    return state

                attempted_this_run += 1
                try:
                    output = detector_fn(buffer_slice=list(window.turns), reply_text="")
                except cli_throttle.ThrottleDeferred as exc:
                    # #473: "not now" (login expired, or the bridge is stopping): nothing of this window is written
                    # and no later window runs; the state on disk is as it was before this window's call.
                    _log.info(
                        "attunement backfill: detector call refused on %s (%s); stopping this run", window.id, exc
                    )
                    return state
                except Exception as exc:  # noqa: BLE001
                    _attunement_consume_call(persona_dir, now=now_dt, cap=cap)  # a call that failed still cost one
                    _save_state(persona_dir, state)  # the deferred start-of-run save, unchanged otherwise
                    _log.warning(
                        "attunement backfill: detector error on %s: %s", window.id, exc
                    )
                    continue
                _attunement_consume_call(persona_dir, now=now_dt, cap=cap)
            succeeded_this_run += 1

            merge_into_learned(
                persona_dir,
                output.pattern_candidates,
                list(window.turns),
                now_iso=now_iso,
            )
            patterns_emitted_so_far += len(output.pattern_candidates)
            processed_so_far += 1
            state = replace(
                state,
                processed_windows=processed_so_far,
                patterns_emitted=patterns_emitted_so_far,
                last_cursor=window.id,
            )
            _save_state(persona_dir, state)

        # Outside the slot: another background consumer can acquire while we pace.
        # Tests pass delay_s=0 to skip the wait.
        if delay_s > 0:
            time.sleep(delay_s)

    if attempted_this_run > 0 and succeeded_this_run == 0:
        _log.warning(
            "attunement backfill: %d detector calls, 0 succeeded (systematic "
            "failure?); leaving status=running so the next pass retries.",
            attempted_this_run,
        )
        return state

    check_crystallisations(persona_dir, now_iso=now_iso)
    state = replace(state, status="complete")
    _save_state(persona_dir, state)
    return state


def run_supplementary_backfill(
    persona_dir: Path,
    *,
    detector_fn=None,
    now_dt: _datetime | None = None,
    cap: int | None = None,
    delay_s: float = _INTER_CALL_DELAY_S,
):
    """One-time supplementary pass after a schema upgrade.

    Extracts ONLY the new category dimensions (topic_affinity, response_shape,
    relational) from history. tone + cadence are already learned — no
    double-counting. Writes a fresh state at the current dev_constants.ATTUNEMENT_SCHEMA_VERSION so the
    feed-source will not fire another backfill_complete for the same completion.
    """
    return run_backfill(
        persona_dir,
        detector_fn=detector_fn,
        now_dt=now_dt,
        cap=cap,
        only_categories=_NEW_CATEGORIES,
        supplementary=True,
        delay_s=delay_s,
    )


def window_buffer(
    turns: list[BufferTurn], *, size: int = 20, stride: int = 10
) -> list[Window]:
    """Chunk `turns` into rolling windows of `size` turns with `stride` offset.

    For an empty input, returns []. For a list shorter than `size`,
    returns a single window with all the turns. Otherwise, slides a
    window of `size` along the list in steps of `stride`, stopping when
    the next window would start past the end of the list.
    """
    if not turns:
        return []
    windows: list[Window] = []
    i = 0
    while i < len(turns):
        end = min(i + size, len(turns))
        windows.append(Window(id=f"window-{len(windows)}", turns=tuple(turns[i:end])))
        if end == len(turns):
            break
        i += stride
    return windows
