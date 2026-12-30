"""Kindled peer relationship maturation (parent design §13/§14). State + the
reflection pass + the §14 wire-backs (emotion, kindled_peer memory). LIVE as of
2026-06-30: the reflection cadence is supervisor-registered (tick.py via the
enabled tick), and the §14 wire-backs fire from run_relationship_reflection when
a MemoryStore is threaded in — peer conversations now form provenance-marked
`kindled_peer` memories + move capped peer emotion.

Tool-path isolation: imports only stdlib + allowlisted brain modules; the only
model entry is provider.complete (tool-less). The conformance oracle enforces it."""
from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from brain import dev_constants, prompt_strings
from brain.bridge import cli_throttle as _default_throttle
from brain.health.anomaly import BrainIntegrityError
from brain.health.json_io import append_jsonl, read_json, write_json
from brain.health.parse_failures import record_parse_failure
from brain.state_compat import from_known_fields
from brain.utils.file_ops import stat_path
from brain.utils.llm_output import loads_whole

log = logging.getLogger(__name__)

STAGES = ("stranger", "acquaintance", "familiar", "friend", "close")

_WHITESPACE_RE = re.compile(r"\s+")

# Text externalized to prompt_strings.toml [kindled_link.relationship] (issue #129 stage 2b).
_REFLECTION_PROMPT_SEGMENTS = prompt_strings.register_segments(
    "kindled_link.relationship.reflection_prompt_segments"
)
_REFLECTION_PROMPT_LAST_SEGMENT_LIVE = prompt_strings.register(
    "kindled_link.relationship.reflection_prompt_last_segment_live"
)


def _normalise(text: str) -> str:
    """NFC + whitespace-collapse + casefold (mirrors attunement.store._normalise)."""
    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFC", text)).strip().casefold()


_MIN_GROUNDED_QUOTE_CHARS = 12


def _is_grounded(quote: str, transcript: str) -> bool:
    """True iff the normalised quote is a substring of the normalised transcript
    AND long enough to be meaningful. A trivial sub-12-char quote (a single word
    or character that happens to appear) does NOT ground a stage promotion
    (stage-6 review: substring grounding is necessary-not-sufficient)."""
    q = _normalise(quote)
    if len(q) < _MIN_GROUNDED_QUOTE_CHARS:
        return False
    return q in _normalise(transcript)


def _live_peer_values(raw: object) -> dict[str, float]:
    """A reflection's ``emotion`` field as 0-10 values for a live peer memory (B1 PR 3).

    Numbers only (``bool`` excluded) and finite; anything else is dropped, so one bad value no longer loses the memory.
    A negative is held to 0 (and kept, like any 0) and the rest are held to 10.
    """
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for name, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
            continue
        out[str(name)] = min(max(float(value), 0.0), 10.0)
    return out


def _build_reflection_prompt(*, current_stage: str, transcript: str, engine_scale: bool = False) -> str:
    """The reflection prompt. ``engine_scale`` asks for emotion values from 0 to 10 (B1 PR 3; chosen by the scale rule, PR 7)."""
    seg = _REFLECTION_PROMPT_SEGMENTS
    last = _REFLECTION_PROMPT_LAST_SEGMENT_LIVE if engine_scale else seg[2]
    return seg[0] + current_stage + seg[1] + transcript + last


@dataclass
class Evidence:
    quote: str
    turn_id: str
    supports: str = ""


@dataclass
class PeerRelationshipState:
    peer_id: str
    stage: str = "stranger"
    trust_score: float = 0.0
    affinity_tags: list[str] = field(default_factory=list)
    boundaries_seen: list[str] = field(default_factory=list)
    repair_history: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    last_reflected_at: str | None = None


def get_relationship_state(store, peer_id: str) -> PeerRelationshipState:
    row = store.get_relationship_row(peer_id)
    if row is None:
        return PeerRelationshipState(peer_id=peer_id)
    return PeerRelationshipState(
        peer_id=peer_id,
        stage=row["stage"],
        trust_score=float(row["trust_score"]),
        affinity_tags=json.loads(row["affinity_tags_json"]),
        boundaries_seen=json.loads(row["boundaries_json"]),
        repair_history=json.loads(row["repair_history_json"]),
        evidence=[from_known_fields(Evidence, e) for e in json.loads(row["evidence_json"])],
        last_reflected_at=row["last_reflected_at"],
    )


def persist_relationship_state(store, state: PeerRelationshipState, now: datetime) -> None:
    store.upsert_relationship_row(
        peer_id=state.peer_id, stage=state.stage, trust_score=state.trust_score,
        affinity_tags_json=json.dumps(state.affinity_tags),
        boundaries_json=json.dumps(state.boundaries_seen),
        repair_history_json=json.dumps(state.repair_history),
        evidence_json=json.dumps([vars(e) for e in state.evidence]),
        now=now,
    )


def peer_trust(persona_dir: Path, peer_id: str) -> float:
    """How far this persona trusts one peer, 0 to 1, for the emotion engine's peer modifier."""
    from brain.kindled_link.store import KindledLinkStore, kindled_db_path

    # shortcut: no cache, one read per peer row under the engine lock; add one if the catch-up shows it.
    try:
        path = kindled_db_path(persona_dir)
        if stat_path(path) is None:  # reading must never create the database
            return 0.0
        store = KindledLinkStore(path, integrity_check=False)
        try:
            return get_relationship_state(store, peer_id).trust_score
        finally:
            store.close()
    except (sqlite3.Error, OSError, ValueError, TypeError, BrainIntegrityError) as exc:  # json-io: ok -- #838 6.4
        # This runs inside the engine's catch-up, where an exception would fail the whole catch-up. BrainIntegrityError: the
        # link store is damaged, or every open is refused while a database is (#838 spec 6.4).
        log.warning("peer_trust: could not read trust for a peer: %s", exc)
        return 0.0


def get_stage(store, peer_id: str) -> str:
    """Thin helper for the engine/gate — the current relationship stage, or
    'stranger' for an unknown peer (the strictest default)."""
    row = store.get_relationship_row(peer_id)
    return row["stage"] if row else "stranger"


_HARD_BREACH_RESET = "stranger"


def _bounded_stage(current: str, proposed: str) -> str:
    """Promotion moves up at most one stage; a downward proposal moves down at
    most one stage. (Hard breach is handled separately → reset to stranger.)"""
    if proposed not in STAGES:
        return current
    ci, pi = STAGES.index(current), STAGES.index(proposed)
    if pi > ci:
        return STAGES[min(ci + 1, len(STAGES) - 1)]
    if pi < ci:
        return STAGES[max(ci - 1, 0)]
    return current


# Threshold for the external regression signal (hold_count): ≥ this many
# consecutive holds forces a gradual −1 stage regression regardless of the
# model verdict (the signal can only REGRESS, never promote).
_HOLD_REGRESS_THRESHOLD = 3

_REFLECTION_REJECTIONS_FILE = "reflection_rejections.jsonl"


def _log_rejection(*, persona_dir, peer_id: str, rejected_quote: str,
                   now: datetime) -> None:
    """Append one ungrounded-quote rejection row (audit-tier, fail-soft)."""
    if persona_dir is None:
        return
    try:
        append_jsonl(
            Path(persona_dir) / "kindled_link" / _REFLECTION_REJECTIONS_FILE,
            {"ts": now.isoformat(), "peer_id": peer_id, "rejected_quote": rejected_quote[:500]},
            on_error="log",
            nonfinite="null",
        )
    except Exception:  # noqa: BLE001 — audit; never raise into caller
        log.warning("reflection rejection log write failed", exc_info=True)


def run_relationship_reflection(
    *, store, provider, peer_id: str, transcript: str, now: datetime,
    today: str, throttle=_default_throttle,
    regression_signal: dict | None = None,
    persona_dir=None,
    mem_store=None,
    persona_name: str = "",
    session_id: str = "",
) -> PeerRelationshipState:
    """One maturation pass (parent §13). Grounded-evidence gated, ≤1-stage
    promotion, two-tier regression (gradual −1 / hard-breach reset). Tool-less,
    throttled, cap-counted, fail-soft (any error → unchanged state). A refused
    background slot raises ThrottleDeferred: not a run, so still due (#849).

    regression_signal: optional external pressure dict carrying e.g.
      {"hold_count": int, "emotion_pressure": float}. When sustained pressure
      is detected (hold_count >= _HOLD_REGRESS_THRESHOLD or emotion_pressure
      over threshold) a gradual −1 regression is applied EVEN IF the model
      proposes no change. The signal can only REGRESS, never promote.

    persona_dir: if provided, ungrounded evidence quotes are logged to
      <persona_dir>/kindled_link/reflection_rejections.jsonl (fail-soft).

    mem_store: optional MemoryStore (parent §14 wire-back). When provided
      AND the verdict carries a non-empty `memory_summary`, a provenance-marked
      kindled_peer memory (via write_kindled_peer_memory) is written after the
      relationship state persists, its feelings one of three ways: live (the
      engine reads), the model's 0-10 values; on the engine scale but not live,
      the values put through the peer cap (apply_peer_emotion) at a tenth and
      stored at 0-10; otherwise, the capped values on the small scale. Default
      None preserves prior behaviour exactly (no write, no new caller
      obligations). Never fires on the hard_breach early-return path — a
      breach must not seed warmth.
    """
    # m9: today must agree with now's date or the cap reads the wrong day
    # (same guard the session engine enforces). Caller bug → fail-soft no-op.
    if today != now.strftime("%Y-%m-%d"):
        log.warning("relationship reflection: today disagrees with now; skipping")
        return get_relationship_state(store, peer_id)
    from brain.emotion.engine import engine_for

    live = persona_dir is not None and engine_for(Path(persona_dir)).is_live()  # B1 PR 3: off without a persona_dir
    # Two choices (ThinkerOfThoughts' ruling on #633, B1 PR 7). The prompt's scale and the peer values stored from its
    # answer are one: the scale rule, cut 1, as a peer memory goes straight to memories.db. Whether the peer cap
    # (apply_peer_emotion) runs reads the engine, so it stays on `live`. With no memory store nothing is stored, so the
    # prompt follows `live` as before. A live persona always writes the engine scale, because the `live` branch below
    # stores the answer as 0-10: `is_live()` remembers a switch-over it has seen, so it can be True while a fresh read
    # of an unreadable state cannot tell.
    if persona_dir is not None and mem_store is not None:
        from brain.emotion.write_scale import writes_engine_scale

        engine_scale = live or writes_engine_scale(
            Path(persona_dir), mem_store, cut=dev_constants.NUDGE_SCALE_FIX_PROGRESS_ROWS_DONE
        )
    else:
        engine_scale = live
    state = get_relationship_state(store, peer_id)
    # Atomically reserve the provider slot up front (race-safe vs a concurrent
    # gate/reflection call for the same peer); refund if the LLM call never
    # completes so only completed calls net-count (defer ≠ failure). Mirrors the
    # privacy gate.
    if not store.try_reserve_provider(peer_id, today, cap=dev_constants.KINDLED_LINK_DAILY_PROVIDER_CAP):
        return state
    # Slot reserved — the try spans the prompt build too, so any raise before the
    # call releases it (no leaked reservation; fail-soft to unchanged state).
    try:
        prompt = _build_reflection_prompt(current_stage=state.stage, transcript=transcript, engine_scale=engine_scale)
        with throttle.background_slot() as granted:
            if granted:
                raw = provider.complete(prompt)
    except Exception:  # noqa: BLE001 — fail soft, leave state unchanged
        store.release_provider_slot(peer_id, today)  # no completed call → refund
        log.warning("relationship reflection provider error; state unchanged", exc_info=True)
        return state
    if not granted:
        store.release_provider_slot(peer_id, today)  # no call → refund
        raise _default_throttle.ThrottleDeferred("relationship reflection: no background slot")

    try:
        data = loads_whole(raw[raw.index("{"):raw.rindex("}") + 1])
    except Exception as exc:  # noqa: BLE001 — malformed → unchanged
        record_parse_failure(
            persona_dir, site="kindled_relationship", raw=raw, error=type(exc).__name__, keep_raw=False
        )
        return state

    # hard breach → immediate reset to stranger (the only multi-stage move)
    if bool(data.get("hard_breach")):
        state.stage = _HARD_BREACH_RESET
        state.trust_score = 0.0
        breach_note = (data.get("boundaries_seen") or ["hard breach"])[0]
        state.boundaries_seen = [*state.boundaries_seen, str(breach_note)][-20:]
        state.last_reflected_at = now.isoformat()
        persist_relationship_state(store, state, now)
        return state

    # ground the proposed evidence; drop ungrounded quotes + log rejections
    grounded = []
    for e in (data.get("evidence") or []):
        quote = str(e.get("quote", ""))
        if _is_grounded(quote, transcript):
            grounded.append(Evidence(
                quote=quote,
                turn_id=str(e.get("turn_id", "unknown")),
                supports=str(e.get("supports", "")),
            ))
        else:
            _log_rejection(persona_dir=persona_dir, peer_id=peer_id,
                           rejected_quote=quote, now=now)
    proposed = str(data.get("proposed_stage", state.stage))
    pi, ci = (STAGES.index(proposed) if proposed in STAGES else -1), STAGES.index(state.stage)
    # promotion requires ≥1 grounded evidence; regression does not
    if pi > ci and not grounded:
        proposed = state.stage  # refuse ungrounded promotion (no volume-alone)

    state.stage = _bounded_stage(state.stage, proposed)
    try:
        state.trust_score = max(0.0, min(1.0, float(data.get("trust_score", state.trust_score))))
    except (TypeError, ValueError):
        pass
    if isinstance(data.get("affinity_tags"), list):
        state.affinity_tags = [str(t) for t in data["affinity_tags"]][:12]
    if isinstance(data.get("boundaries_seen"), list):
        state.boundaries_seen = [str(b) for b in data["boundaries_seen"]][:20]
    if grounded:
        state.evidence = grounded[:10]

    # External regression signal — can only REGRESS, never promote.
    if regression_signal:
        try:
            hold_count = int(regression_signal.get("hold_count", 0))
            if hold_count >= _HOLD_REGRESS_THRESHOLD:
                ci2 = STAGES.index(state.stage)
                if ci2 > 0:
                    state.stage = STAGES[ci2 - 1]
        except Exception:  # noqa: BLE001 — fail-soft
            log.warning("regression signal apply error; ignoring", exc_info=True)

    state.last_reflected_at = now.isoformat()
    persist_relationship_state(store, state, now)

    # §14 wire-back: form a peer memory + feel something, fail-soft. Never on
    # the hard_breach path (handled by its own early return above).
    if mem_store is not None:
        try:
            memory_summary = str(data.get("memory_summary", "")).strip()
            if memory_summary and live:
                write_kindled_peer_memory(
                    mem_store, peer_id=peer_id, session_id=session_id,
                    speaker=persona_name, stage=state.stage,
                    content=memory_summary, emotions=_live_peer_values(data.get("emotion")),
                )
            elif memory_summary and engine_scale:
                # 0-10 values, but the engine is not reading (a switched persona whose state cannot be read, or one the
                # x10 fix rescaled before its switch-over), so the peer cap still holds her, as on today's path. The cap
                # and its bucket count on today's small scale, so the values go in at a tenth and are stored at 0-10.
                values = _check_peer_values(mem_store, _live_peer_values(data.get("emotion")))
                applied = apply_peer_emotion(store, peer_id, {k: v / 10.0 for k, v in values.items()}, now)
                write_kindled_peer_memory(
                    mem_store, peer_id=peer_id, session_id=session_id,
                    speaker=persona_name, stage=state.stage,
                    content=memory_summary, emotions={k: v * 10.0 for k, v in applied.items()},
                )
            elif memory_summary:
                emotion_raw = data.get("emotion")
                emotion_delta = (
                    {str(k): float(v) for k, v in emotion_raw.items()}
                    if isinstance(emotion_raw, dict) else {}
                )
                # Check the names BEFORE the cap (M1): apply_peer_emotion charges the
                # per-peer leaky bucket on raw magnitude, so a name her vocabulary
                # cannot hold, which the model invented, would consume headroom
                # while seeding no felt state.
                emotion_delta = _check_peer_values(mem_store, emotion_delta)
                applied = apply_peer_emotion(store, peer_id, emotion_delta, now)
                write_kindled_peer_memory(
                    mem_store, peer_id=peer_id, session_id=session_id,
                    speaker=persona_name, stage=state.stage,
                    content=memory_summary, emotions=applied,
                )
        except Exception:  # noqa: BLE001 — fail-soft; never break the tick
            log.warning("kindled peer memory/emotion write-back failed", exc_info=True)

    return state


_CADENCE_FILE = "relationship_cadence.json"


def load_reflection_cadence(persona_dir) -> dict:
    """Load the persisted reflection cadence state: {"last_run": iso|None, "peers": {peer_id: iso}}. A file written before
    each peer had its own time (#927) has no "peers"."""
    p = Path(persona_dir) / "kindled_link" / _CADENCE_FILE
    # Accepted (#838 B72, P4): a read that fails starts the last-run stamps anew; not saving would stop them with the fault.
    return read_json(p, default=lambda: {"last_run": None}, expect=dict, persona_dir=persona_dir)  # fail-soft: never-run


def _peer_times(state: dict) -> dict:
    peers = state.get("peers")
    return peers if isinstance(peers, dict) else {}


def reflection_is_due(persona_dir, peer_id: str, now: datetime, *, interval_hours: float = 24.0) -> bool:
    """Check if a reflection on this peer is due (wall-clock cadence, default 24h interval)."""
    state = load_reflection_cadence(persona_dir)
    last = _peer_times(state).get(peer_id) if "peers" in state else state.get("last_run")
    if not last:
        return True
    try:
        elapsed_h = (now - datetime.fromisoformat(last)).total_seconds() / 3600.0
    except (ValueError, TypeError):
        return True
    return abs(elapsed_h) >= interval_hours  # a last run that far ahead was by a wrong clock (#994)


def save_reflection_cadence(persona_dir, peer_id: str, now: datetime) -> None:
    """Persist this peer's time; the other peers keep theirs. `last_run` is still written for an older brain."""
    peers = _peer_times(load_reflection_cadence(persona_dir))
    write_json(
        Path(persona_dir) / "kindled_link" / _CADENCE_FILE,
        {"last_run": now.isoformat(), "peers": {**peers, peer_id: now.isoformat()}},
        indent=None,
        fsync=False,
    )


def _check_peer_values(mem_store, values: dict[str, float]) -> dict[str, float]:
    """The peer's feelings with each name checked against her vocabulary (`MemoryStore.checked_emotions`), before the cap charges them."""
    return mem_store.checked_emotions(values)


def apply_peer_emotion(store, peer_id: str, delta: dict[str, float], now: datetime) -> dict[str, float]:
    """Scale `delta` so the peer's cumulative windowed influence stays ≤ cap
    (parent §14.3, anti love-bomb). Returns the delta actually applied ({} if the
    peer is fully capped). The accumulator is updated by the applied magnitude.

    The cap is a decay leaky-bucket BY DESIGN (anti-burst-domination: a peer
    can never dominate her felt state at any instant). After partial decay a peer
    may re-engage, but the INSTANTANEOUS accumulated influence is always <= cap."""
    magnitude = sum(abs(v) for v in delta.values())
    # NaN/inf must NOT slip past (all NaN comparisons are False → it would apply
    # at full strength while the accumulator never charges = unbounded; stage-6 Major)
    if not math.isfinite(magnitude) or magnitude <= 0:
        return {}
    current = store.get_peer_emotion_accumulated(peer_id, now)
    headroom = max(0.0, dev_constants.KINDLED_LINK_PEER_EMOTION_WINDOW_CAP - current)
    if headroom <= 0:
        return {}
    scale = min(1.0, headroom / magnitude)
    applied = {k: v * scale for k, v in delta.items()}
    store.add_peer_emotion(peer_id, magnitude * scale, now)
    return applied


def write_kindled_peer_memory(
    mem_store, *, peer_id: str, session_id: str, speaker: str, stage: str,
    content: str, emotions: dict[str, float] | None = None,
) -> None:
    """Write a provenance-marked peer memory (parent §14). Permanently
    peer-sourced: recalled in user chat it surfaces as 'something a peer said',
    never as the user's words or as fact (see the _build_recall_block guard)."""
    from brain.memory.store import Memory
    seeded = dict(emotions or {}) or None  # `create` checks the names against her vocabulary
    mem = Memory.create_new(
        content=content, memory_type="kindled_peer", domain="kindled_peer",
        tags=["kindled_peer", f"peer:{peer_id}"], emotions=seeded,
        metadata={"peer_id": peer_id, "session_id": session_id,
                  "speaker": speaker, "relationship_stage": stage},
        # P3 retention rework, Change 1: a peer-relationship event, not the
        # near-0 the /10.0 default produced on a small or absent emotion vector.
        importance=5.0,
    )
    try:
        mem_store.create(mem)
    except Exception:  # noqa: BLE001 — fail-soft
        log.warning("kindled_peer memory write failed", exc_info=True)
