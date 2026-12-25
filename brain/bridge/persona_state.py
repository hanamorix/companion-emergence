"""Aggregator for the NellFace app's panel data.

The app's left panels (Inner Weather, Body, Recent Interior, Soul,
Connection) all consume real-time persona state. The data already
exists across many subsystems — emotions in the emotion engine,
body projected from them by body_state_from_short, interior in daemon_state.json, soul in
SoulStore, mode in BridgeState. This module composes them behind a
single dict so the bridge can serve them at one endpoint.

Design intent: the helper is FAIL-SOFT. Any subsystem that errors
contributes its empty/null value rather than raising — the panels
should degrade gracefully on a fresh persona dir or partial data.
The endpoint must return 200 even if half the brain hasn't booted
yet; the UI just shows missing pieces as empty.

Mode derivation is v1 minimal: "live" when the bridge is up and
the provider is reachable, "offline" otherwise. Provider-failover
("provider_down") becomes meaningful when the FailoverProvider lands;
until then, mode is binary.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain.body.session_hours import (
    compute_active_session_hours as _active_session_hours,  # noqa: F401
)

# Re-export the canonical helper so existing call sites in this module
# (and any external imports of the private name) keep working. The
# function moved to brain.body.session_hours so brain.tools.dispatch can
# import it without crossing into the bridge layer. See the new module's
# docstring for the migration context.
from brain.bridge import background_jobs, model_error, provider_auth
from brain.health.json_io import read_json, read_json_result
from brain.utils.log_throttle import warn_throttled

logger = logging.getLogger(__name__)

def _flag_failed(what: str) -> bool:
    """#367: the recovery-banner flags fail soft (False), but say why. They run
    on every /persona/state poll, so the warning is throttled."""
    warn_throttled(logger, f"persona_state:{what}", "recovery flag %s failed; reporting False", what)
    return False


def build_persona_state(persona_dir: Path, *, now: datetime | None = None) -> dict[str, Any]:
    """Aggregate persona state for the NellFace panels.

    Returns a dict with keys:
      - emotions: dict[str, float] — the emotion engine's short averages, sorted desc by intensity
      - feels_high: list[str] | None — the names (from the engine's read) that `engine.feels_high` answers True for,
        sorted by name, computed here so the app holds no fixed level of its own; None when the engine cannot be asked
      - body: dict | None — body state projected from the engine's short averages
      - interior: dict — last_dream / last_research / last_heartbeat themes
      - soul_highlight: dict | None — the newest crystallization (the stronger
        one of a tie), #637
      - soul_strongest: dict | None — the highest-resonance crystallization (the
        most recent of a tie), or None when it is soul_highlight itself
      - mode: "live" | "offline" — derived from data availability
      - persona: str — persona name (from persona_dir.name)
      - upload_max_bytes: int — the size cap POST /upload enforces now (#560)
      - background_jobs: list[{"name": str, "running_for_seconds": float}] —
        currently-running gated job/heartbeat names (ram-spike-fix INC-11),
        ordered LONGEST-RUNNING FIRST; [] when none are running
      - embedding_download_notice: {"state": "downloading" | "failed", "size_gb": float | None} | None, the memory-search
        model being downloaded by the bridge's background thread, or its download failed (#833)
      - rebuild_notice: {"reason", "log_path"} | None, why the persona's
        switch-over did not complete and the bridge started on the state
        saved before, while the persona is not switched over (Hana's point 5
        on #633); `log_path` is the runtime log holding the error
      - tunables_notice: {"kind", "line", "column", "reason"} | None — a
        tunables.toml that could not be read and was left as it is, until the
        user fixes it (#462)

    Never raises. Each subsystem failure contributes None / {} rather
    than propagating.
    """
    if now is None:
        now = datetime.now(UTC)
    persona_name = persona_dir.name
    connection = _build_connection(persona_dir)
    soul_highlight, soul_strongest = _build_soul(persona_dir)
    from brain import file_store, tunables

    return {
        "persona": persona_name,
        "emotions": _build_emotions(persona_dir),
        # The feeling names the engine calls high, for the app's expressions; None when the engine cannot be asked.
        "feels_high": _build_feels_high(persona_dir),
        "body": _build_body(persona_dir, now=now),
        "interior": _build_interior(persona_dir),
        "soul_highlight": soul_highlight,
        "soul_strongest": soul_strongest,
        "pending_writes": _build_pending_writes(persona_dir),
        # #925: the voice edits shown and not answered, with the fields of their event, so a reload of the app keeps them.
        "voice_edits_waiting": _build_voice_edits_waiting(persona_dir),
        # #936: the same for the cards of the messages she sent on her own, for a day.
        "messages_waiting": _build_messages_waiting(persona_dir, now=now),
        "connection": connection,
        "mode": "live",
        "recovering": _is_recovering(persona_dir),
        # #246: True while the brain's CLI login is expired (bridge-process state).
        "provider_auth_expired": provider_auth.state()["status"] == "expired",
        # #440: models the Claude CLI rejected (unknown, or not available to this account), limited to the ids the
        # jobs are configured with or run now, so a rejected id stays in the notice while its job runs the shipped
        # default instead. `failing_jobs` (#539) names the jobs whose rejected model IS that default. [] when none.
        "model_rejections": _model_rejections(),
        # Jobs now running their shipped default because the id they are configured with was rejected:
        # [{"job", "configured", "using"}], [] when none.
        "model_fallbacks": _model_fallbacks(),
        # #440: the chat model (as configured) when it was saved without the save-time check being able to confirm
        # it and no clean reply has arrived for it since. [] otherwise.
        "model_unconfirmed": _model_unconfirmed(),
        # #446: the model setting in tunables.toml that is not a usable model (the shipped default runs instead),
        # shown display-safe, else None. Only for a claude-cli persona.
        "model_unsupported": _model_unsupported(connection),
        # #560: the byte cap POST /upload enforces right now (`files.upload_max_bytes`), so the app holds no figure of its own.
        "upload_max_bytes": file_store.upload_max_bytes(),
        "felt_time_recovered": _felt_time_recovered(persona_dir),
        "narrative_memory_recovered": _narrative_memory_replayed(persona_dir),
        # ram-spike-fix INC-11 (spec §6, S15/S23/S38): gated jobs and/or the
        # heartbeat currently running in this bridge process, LONGEST-RUNNING
        # FIRST (owner-set layout, INC-11 follow-up); [] when none are. A
        # paused job is not a member (background_jobs module docstring).
        "background_jobs": [
            {"name": name, "running_for_seconds": round(elapsed, 3)}
            for name, elapsed in background_jobs.snapshot_with_elapsed()
        ],
        # #833: the memory-search model is downloading, or its download failed and it is not on this computer:
        # {"state": "downloading" | "failed", "size_gb": <float | None>}, else None. Read from the floor start-up's own state, stored nowhere.
        "embedding_download_notice": _build_embedding_download_notice(),
        # Hana's point 5 on #633: a switch-over that did not complete, persisted in the persona folder (`rebuild_notice.json`) by
        # whichever process found it, so the window shows it until the persona is switched over: {"reason": <one line>,
        # "log_path": <the runtime log holding the error>}, else None. A pure read; the notice is cleared by its writer, never here.
        "rebuild_notice": _build_rebuild_notice(persona_dir),
        # #462: a tunables.toml that could not be read, left as it is and persisted beside the file so EVERY bridge reports
        # it until the user fixes it: {"kind": "unreadable", "line": <int | None>, "column": <int | None>, "reason": <text>}, else None.
        "tunables_notice": tunables.current_notice(),
    }


def _build_rebuild_notice(persona_dir: Path) -> dict[str, str | None] | None:
    """The rebuild notice (`engine_files.read_rebuild_notice`) as `{"reason", "log_path"}`, or None when there is none.

    `log_path` is the runtime log every start-process and engine line about the failure went to (`paths.runtime_log_path`); it is
    None only if that path cannot be worked out (a failure of the home or log-folder lookup), and the reason is still sent, because a
    reason without a path says more than nothing (HRF red-team G1). The notice's writer identity (`pid`, `pid_token`) stays in the file (only the start process's writer reads it).
    Never raises: a failed read is None, with a warning.
    """
    try:
        from brain.emotion import engine_files

        notice = engine_files.read_rebuild_notice(persona_dir)
        if notice is None:
            return None
        try:
            from brain import paths

            log_path: str | None = str(paths.runtime_log_path(persona_dir.name))
        except Exception:  # noqa: BLE001
            logger.warning("persona_state: runtime log path unavailable for the rebuild notice", exc_info=True)
            log_path = None
        return {"reason": notice["reason"], "log_path": log_path}
    except Exception:  # noqa: BLE001
        logger.warning("persona_state: rebuild notice read failed", exc_info=True)
        return None


def _model_rejections() -> list[dict]:
    from brain.bridge.model_tier import (
        CLAUDE_TIERS,
        configured_job_models,
        jobs_on_default,
        model_for_tier,
    )

    # The ids run now are in the list too: a fallback can land on a rejected default that no job is set to (#539).
    ids = set(configured_job_models().values()) | {model_for_tier(job) for job in CLAUDE_TIERS}
    return [{**rec, "failing_jobs": jobs_on_default(rec["model"])} for rec in model_error.state(only=ids)]


def _model_fallbacks() -> list[dict]:
    """The jobs whose configured id Claude rejected, so they run their shipped default now."""
    from brain.bridge.model_tier import configured_job_models, model_for_tier

    try:
        return [
            {"job": job, "configured": configured, "using": using}
            for job, configured, using in (
                (job, configured, model_for_tier(job)) for job, configured in configured_job_models().items()
            )
            if using != configured
        ]
    except Exception:  # noqa: BLE001 - never breaks /persona/state
        logger.warning("persona_state: model_fallbacks failed", exc_info=True)
        return []


def _model_unconfirmed() -> list[str]:
    """The chat id as configured, when it was saved unchecked (only the Claude model picker ever marks one)."""
    from brain.bridge.model_tier import TIER_INTERACTIVE_CHAT, configured_job_models

    return model_error.unconfirmed(only={configured_job_models()[TIER_INTERACTIVE_CHAT]})


def _model_unsupported(connection: dict[str, Any]) -> str | None:
    # The model setting only matters for the claude-cli provider; ollama / fake ignore it.
    from brain.bridge.model_tier import TIER_INTERACTIVE_CHAT, unusable_setting_text

    if connection.get("provider") != "claude-cli":
        return None
    return unusable_setting_text(TIER_INTERACTIVE_CHAT)


def _is_recovering(persona_dir: Path) -> bool:
    """True iff orphan session buffers are present that aren't live
    in-memory sessions.

    Phase 3.A of the autonomous-memory work. Surfaces the dirty-shutdown
    recovery path to the UI so the user can see "your previous chat is
    still being saved" instead of "Nell forgot what we said." Without
    this signal, a hard-quit ingest failure is invisible until the
    next clean shutdown clears it.

    Detection: walks ``active_conversations/`` and returns True if any
    session-buffer dir's id is *not* in the live in-memory session
    registry. Live chats are buffered in the same place but their ids
    are tracked in ``brain.chat.session``; the difference is what tells
    us "this buffer is from a previous run, not the current one."

    Edges:
      - Fresh persona dir (no ``active_conversations/``) → False.
      - Bridge just started, recovery still in flight → True until
        supervisor's first tick drains the orphans.
      - User in the middle of a chat with no orphans → False
        (the live session is in the registry).

    Fail-soft: any exception (registry import error, disk read error)
    returns False so a half-booted brain doesn't pin the banner on.
    """
    try:
        from brain.chat.session import all_sessions

        ac_dir = persona_dir / "active_conversations"
        if not ac_dir.is_dir():
            return False
        live_sids = {s.session_id for s in all_sessions()}
        for entry in ac_dir.iterdir():
            if not entry.is_dir():
                continue
            if not (entry / "turns.jsonl").exists():
                continue
            if entry.name not in live_sids:
                return True
        return False
    except Exception:  # noqa: BLE001
        return _flag_failed("orphan_buffers")


def _narrative_memory_replayed(persona_dir: Path) -> bool:
    """True iff narrative-memory ArcsState was rebuilt from JSONL log on
    bridge startup (i.e. ``replayed=True`` on the recovered state).

    Phase 8.2 of the narrative-memory work — mirrors ``_felt_time_recovered``.
    Surfaces the recovery path to the frontend so a banner can fire on the
    next ``/persona/state`` poll. Once the supervisor's next arc-update pass
    runs, ``save_state`` persists a clean state file and the flag drops.

    Fail-soft: any exception (corrupt log, import error) returns False so a
    half-booted brain doesn't pin the banner on.
    """
    try:
        from brain.narrative_memory.state import load_or_recover

        return bool(load_or_recover(persona_dir).replayed)
    except Exception:  # noqa: BLE001
        return _flag_failed("narrative_memory_replayed")


def _build_embedding_download_notice() -> dict[str, Any] | None:
    """#833: `{"state": "downloading" | "failed", "size_gb": float | None}` while the bridge's background thread is fetching the
    memory-search model (or its last fetch failed and it is not on this computer), else None. A pure read
    (`floor_startup.embedding_download_notice`). Never raises: a failed read is None, with a throttled warning."""
    try:
        from brain.memory import floor_startup

        return floor_startup.embedding_download_notice()
    except Exception:  # noqa: BLE001
        warn_throttled(
            logger, "persona_state:embedding_download_notice", "embedding download notice failed; reporting None", exc_info=True
        )
        return None


def _felt_time_recovered(persona_dir: Path) -> bool:
    """True iff felt-time state was rebuilt from logs and no tick has run since.

    Reads the persisted state file directly to avoid the side effect of
    constructing a FeltTime instance just for this read. Once the
    supervisor's heartbeat-tick runs, replayed is cleared and the
    banner naturally drops on the next /persona/state poll.

    Fail-soft: returns False on any read or parse error so a half-booted
    brain doesn't pin the banner on permanently.
    """
    state_file = persona_dir / "felt_time_state.json"
    if not state_file.exists():
        return False
    try:
        return bool(json.loads(state_file.read_text(encoding="utf-8")).get("replayed", False))
    except Exception:  # noqa: BLE001
        return _flag_failed("felt_time_recovered")


def _sendable(rows: list[dict]) -> list[dict]:
    """The rows with "?" for half an emoji, which a model's JSON escape can leave in her words: the answer can't be encoded
    with one in it, and the whole state would fail with it."""
    return [
        {key: value.encode("utf-8", "replace").decode("utf-8") if isinstance(value, str) else value
         for key, value in row.items()}
        for row in rows
    ]


def _build_messages_waiting(persona_dir: Path, *, now: datetime) -> list[dict]:
    """`audit.waiting_messages`, or [] with a throttled warning when it can't be read."""
    try:
        from brain.initiate.audit import waiting_messages

        return _sendable(waiting_messages(persona_dir, now=now))
    except Exception:  # noqa: BLE001
        warn_throttled(logger, "persona_state:messages_waiting", "persona_state: messages_waiting read failed")
        return []


def _build_voice_edits_waiting(persona_dir: Path) -> list[dict]:
    """`voice_edit.waiting_proposals`, or [] with a throttled warning when it can't be read."""
    try:
        from brain.initiate.voice_edit import waiting_proposals

        return _sendable(waiting_proposals(persona_dir))
    except Exception:  # noqa: BLE001
        warn_throttled(logger, "persona_state:voice_edits_waiting", "persona_state: voice_edits_waiting read failed")
        return []


def _build_pending_writes(persona_dir: Path) -> list[dict]:
    """Pending file-write proposals awaiting the user's approve/decline.

    The consent gate for the file-write capability: ``propose_write`` queues
    a guarded write (writing nothing) and the frontend polls these so it can
    render a confirm card. Only ``pending`` rows that haven't expired surface
    here — ``list_pending`` already filters out resolved (committed / declined
    / refused / error) and TTL-expired records, so a card never lingers after
    the user acts or the 24h window lapses.

    Each row carries a content ``preview`` (capped at 2000 chars) plus a
    ``truncated`` flag so the card can show the gist without shipping a huge
    body over the wire.

    Fail-soft: any read error contributes ``[]`` rather than raising, matching
    the rest of this aggregator.
    """
    from brain.files import pending

    try:
        rows = pending.list_pending(persona_dir, now=datetime.now(UTC))
    except Exception:  # noqa: BLE001
        logger.warning("persona_state: pending_writes read failed", exc_info=True)
        return []
    out = []
    for r in rows:
        content = r.get("content", "")
        out.append(
            {
                "id": r["id"],
                "op": r["op"],
                "path": r["resolved_path"],
                "preview": content[:2000],
                "truncated": len(content) > 2000,
                "proposed_at": r["proposed_at"],
            }
        )
    return out


def _build_connection(persona_dir: Path) -> dict[str, Any]:
    """Provider + model + last-heartbeat — drives the Connection panel.

    Provider comes from persona_config (the operator-tier choice).
    Model: for a claude-cli persona, the id the chat job runs right now (the
    install-wide ``model.interactive_chat`` setting, or its fallback to the
    shipped default after a rejection) and ``model_choice``, the picker word that
    id means (sonnet / opus / haiku) or None for a custom id; both are None for
    any other provider (its own model is not a Claude id).
    Last-heartbeat-at comes from heartbeat_state.json — null when the
    heartbeat has never run.
    """
    out: dict[str, Any] = {
        "provider": None,
        "model": None,
        "model_choice": None,
        "last_heartbeat_at": None,
        "user_pronouns": None,
        "kindled_link_enabled": False,
        "kindled_relay_url": None,
        "notes_enabled": False,
        "notes_folder": None,
    }
    try:
        from brain.bridge.model_tier import TIER_INTERACTIVE_CHAT, choice_for, model_for_tier
        from brain.persona_config import PersonaConfig
        from brain.pronouns import preset_key_for

        cfg = PersonaConfig.load(persona_dir / "persona_config.json")
        out["provider"] = cfg.provider
        if cfg.provider == "claude-cli":
            chat_model = model_for_tier(TIER_INTERACTIVE_CHAT)
            out["model"] = chat_model
            out["model_choice"] = choice_for(chat_model)
        out["user_pronouns"] = preset_key_for(cfg.user_pronouns)
        out["kindled_link_enabled"] = cfg.kindled_link_enabled
        out["kindled_relay_url"] = cfg.kindled_relay_url
        out["notes_enabled"] = cfg.notes_enabled
        out["notes_folder"] = cfg.notes_folder
    except Exception:  # noqa: BLE001
        logger.warning("persona_state: persona_config read failed", exc_info=True)
    hb = read_json_result(persona_dir / "heartbeat_state.json", default=dict, expect=dict)
    if hb.outcome == "ok":  # missing or unreadable: left unset (the module reports an unreadable one)
        out["last_heartbeat_at"] = hb.data.get("last_tick_at")
    return out


def _build_emotions(persona_dir: Path) -> dict[str, float]:
    """The emotion engine's short averages, present zeros included, sorted by intensity, rounded for display."""
    try:
        from brain.emotion import engine

        # Readers show absent while a recovery rebuild is pending. Accepted edge: while a recovery rebuild is
        # pending or retrying, read() returns nothing and the panel shows no emotions.
        scores = engine.short_values(engine.engine_for(persona_dir).read())
        if not scores:
            return {}
        # Sort desc, round to 1 decimal for UI display
        return {
            name: round(value, 1)
            for name, value in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        }
    except Exception:  # noqa: BLE001
        logger.warning("persona_state: emotions aggregation failed", exc_info=True)
        return {}


def _build_feels_high(persona_dir: Path) -> list[str] | None:
    """The feeling names `engine.feels_high` answers True for, sorted (`[]` when none is high or the read is empty);
    None (with a warning) when the engine cannot be asked.

    The app's expressions read this instead of comparing the panel's numbers to levels of their own. Each
    name asks the engine's predicate, which reads the engine again (the accepted cost of the predicate's one-name signature,
    the same shape `_build_body` has).
    """
    try:
        from brain.emotion import engine

        live_engine = engine.engine_for(persona_dir)
        return sorted(name for name in live_engine.read() if live_engine.feels_high(name))
    except Exception:  # noqa: BLE001
        logger.warning("persona_state: feels_high aggregation failed", exc_info=True)
        return None


def _build_body(persona_dir: Path, *, now: datetime) -> dict | None:
    """Body block: the saved energy level plus the rest projected from the emotion engine's short averages
    (body_state_from_short). None on failure."""
    try:
        from brain.body.state import body_state_from_short
        from brain.emotion import engine
        from brain.felt_time.state import read_energy_level
        from brain.utils.memory import days_since_human

        live_engine = engine.engine_for(persona_dir)
        # Readers show absent while a recovery rebuild is pending. Accepted edge: while a recovery rebuild is
        # pending or retrying, read() returns nothing and the panel shows baselines.
        short = engine.short_values(live_engine.read())
        days = days_since_human(now=now, persona_dir=persona_dir)
        # session_hours from the active conversation buffer's
        # earliest entry — 0 when no session is open.
        session_hours = _active_session_hours(persona_dir, now=now)
        body = body_state_from_short(
            short,
            feels_high=live_engine.feels_high,
            session_hours=session_hours,
            energy=read_energy_level(persona_dir),
            days_since_contact=days,
            now=now,
        )
        return body.to_dict()
    except Exception:  # noqa: BLE001
        logger.warning("persona_state: body computation failed", exc_info=True)
        return None


def _strip_label(text: str | None, label: str) -> str | None:
    """Strip a leading section-label prefix from interior text.

    Dream/reflex/research themes are written by a model that sometimes
    self-narrates with a header (``"DREAM: I was back in..."``). The UI
    renders the section name above the text already, so the in-body
    prefix shows up twice. Strip it once at the data boundary so every
    consumer benefits.
    """
    if not text:
        return text
    pattern = re.compile(rf"^\s*{re.escape(label)}\s*[:\-—]\s*", re.IGNORECASE)
    return pattern.sub("", text, count=1).lstrip() or None


def _entry_iso_timestamp(entry: dict) -> str | None:
    """Pull the iso timestamp off a daemon_state ``last_*`` entry.

    Different writers use different field names — accept any of
    ``timestamp`` / ``ts`` / ``written_at`` / ``fired_at`` and
    return None if none parses.
    """
    for key in ("timestamp", "ts", "written_at", "fired_at"):
        raw = entry.get(key)
        if isinstance(raw, str) and raw:
            return raw
    return None


def _build_interior(persona_dir: Path) -> dict[str, Any]:
    """Recent interior — dream / research / heartbeat / reflex themes
    plus per-entry timestamps so the UI can render "X ago" badges.

    Reads daemon_state.json directly (no LLM call). Empty dict on
    failure; missing fields default to None.

    Output shape:
        {
          "dream":     {"summary": "...", "ts": "2026-...Z"} | null,
          "research":  {"summary": "...", "ts": "..."}        | null,
          "heartbeat": {"summary": "love 9/10", "ts": "..."}  | null,
          "reflex":    {"summary": "...", "ts": "..."}        | null,
        }
    """
    out: dict[str, Any] = {
        "dream": None,
        "research": None,
        "heartbeat": None,
        "reflex": None,
    }
    try:
        ds_path = persona_dir / "daemon_state.json"
        if not ds_path.exists():
            return out
        ds = read_json(ds_path, default=dict, expect=dict)
        if last_dream := ds.get("last_dream"):
            # Prefer the full summary over the 80-char theme slice; theme is
            # a hard-cut headline (``mem.content[:80]``) that lands
            # mid-sentence ("DREAM: I was back in every conversation —
            # not like" was the screenshot symptom). Reflex already used
            # ``summary``; dream is brought into line.
            dream_text = last_dream.get("summary") or last_dream.get("theme")
            summary = _strip_label(dream_text, "dream")
            if summary:
                out["dream"] = {"summary": summary, "ts": _entry_iso_timestamp(last_dream)}
        if last_research := ds.get("last_research"):
            research_text = last_research.get("summary") or last_research.get("theme")
            summary = _strip_label(research_text, "research")
            if summary:
                out["research"] = {"summary": summary, "ts": _entry_iso_timestamp(last_research)}
        if last_heartbeat := ds.get("last_heartbeat"):
            dom = last_heartbeat.get("dominant_emotion")
            intensity = last_heartbeat.get("intensity")
            if dom and intensity is not None:
                out["heartbeat"] = {
                    "summary": f"{dom} {intensity}/10",
                    "ts": _entry_iso_timestamp(last_heartbeat),
                }
        if last_reflex := ds.get("last_reflex"):
            summary = _strip_label(
                last_reflex.get("summary") or last_reflex.get("arc_name"),
                "reflex",
            )
            if summary:
                out["reflex"] = {"summary": summary, "ts": _entry_iso_timestamp(last_reflex)}
    except Exception:  # noqa: BLE001
        logger.warning("persona_state: interior read failed", exc_info=True)
    return out


def _soul_moment(c) -> dict:
    """One crystallization as the app shows it."""
    return {
        "id": c.id,
        "moment": c.moment,
        "love_type": c.love_type,
        "resonance": c.resonance,
        "crystallized_at": (
            c.crystallized_at.isoformat() if hasattr(c.crystallized_at, "isoformat") else str(c.crystallized_at)
        ),
        "why_it_matters": getattr(c, "why_it_matters", None),
    }


def _build_soul(persona_dir: Path) -> tuple[dict | None, dict | None]:
    """(highlight, strongest): the two crystallizations the Soul tab shows (#637).

    The highlight is the newest active crystallization (the stronger one of two crystallized at the same time), so the
    tab moves as the soul grows and the app's new-crystallization flash, which watches its id, fires. The strongest is
    the highest-resonance one (the most recent of a tie), or None when it is the highlight itself. Both None when the
    soul is empty or the read fails.
    """
    try:
        from brain.soul.store import SoulStore

        store = SoulStore(persona_dir / "crystallizations.db")
        try:
            actives = store.list_active()
        finally:
            store.close() if hasattr(store, "close") else None
        if not actives:
            return None, None
        newest = max(actives, key=lambda c: (c.crystallized_at, c.resonance))
        strongest = max(actives, key=lambda c: (c.resonance, c.crystallized_at))
        return _soul_moment(newest), (None if strongest.id == newest.id else _soul_moment(strongest))
    except Exception:  # noqa: BLE001
        logger.warning("persona_state: soul highlight read failed", exc_info=True)
        return None, None
