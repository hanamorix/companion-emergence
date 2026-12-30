"""Kindled-link supervisor tick (Phase 7a T6).

run_kindled_link_tick — the activation centrepiece:
  1. Cadence gate (persisted, 5-min interval).
  2. Recover half-finished drafts (re-gates, never blind-resends).
  3. Inbound poll+ingest — ALWAYS, even when disabled (D4).
  4. Autonomous outbound + autonomous start — ONLY if kindled_link_enabled (D1).
  5. Fault-isolated per-peer loop (one peer error cannot abort the tick).

All callables take explicit ``now`` — no internal clock.
"""
from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from brain.bridge import cli_throttle
from brain.kindled_link.audit import log_transport
from brain.kindled_link.cadence import save_tick_cadence, tick_is_due
from brain.kindled_link.gate import OutboundPayload
from brain.kindled_link.protocol import ROLE_INITIATOR
from brain.kindled_link.relationship import (
    reflection_is_due,
    run_relationship_reflection,
    save_reflection_cadence,
)
from brain.kindled_link.relay_client import RelayUnavailableError
from brain.kindled_link.session import open_session
from brain.kindled_link.session_engine import SessionEngine
from brain.kindled_link.transport import poll_and_ingest, send_message

log = logging.getLogger(__name__)


def _drain_pending_rotation_notices(
    store,
    relay_client,
    persona_dir: Path,
    now: datetime,
) -> None:
    """Post any queued pre-signed rotation notices to peer relay mailboxes.

    Fault-isolated: a failure for one peer does not abort the others.
    A notice that has expired (>7d since rotation) is dropped -- the peer
    must re-pair if they missed it. Until then a notice for a link that is not
    paired waits in the queue (#838 B103).
    """

    notices = store.pop_pending_rotation_notices()
    for notice_row in notices:
        peer_id = notice_row["peer_id"]
        try:
            env = json.loads(notice_row["envelope_json"])
        except (json.JSONDecodeError, KeyError):
            store.clear_rotation_notice(peer_id)
            continue
        # Check expiry before attempting relay
        try:
            exp_str = env.get("expires_at", "")
            exp = datetime.strptime(exp_str, "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=UTC
            )
            if now > exp:
                store.clear_rotation_notice(peer_id)
                log_transport(
                    persona_dir,
                    event="rotation_notice_expired",
                    peer_id=peer_id,
                    now=now,
                )
                continue
        except (ValueError, TypeError):
            store.clear_rotation_notice(peer_id)
            continue
        peer = store.get_peer(peer_id)
        if peer is None or peer["consent_state"] != "paired":
            continue
        try:
            relay_client.push(env)
            store.clear_rotation_notice(peer_id)
            log_transport(
                persona_dir,
                event="rotation_notice_sent",
                peer_id=peer_id,
                now=now,
            )
        except RelayUnavailableError as exc:
            log_transport(
                persona_dir,
                event="rotation_notice_queued",
                peer_id=peer_id,
                error=str(exc),
                now=now,
            )
        except Exception:  # noqa: BLE001 -- fault-isolated; leave in queue
            log.warning(
                "kindled tick: rotation notice send failed for %s", peer_id, exc_info=True
            )


def run_kindled_link_tick(
    persona_dir,
    *,
    store,
    identity,
    relay_client,
    provider,
    config,
    now: datetime,
    gate=None,
    throttle=None,
    mem_store=None,
) -> dict:
    """Drive one kindled-link tick.

    Returns a summary dict:
      ``{"skipped": True}``                    — cadence gate not yet due
      ``{"peers_processed": n, "inbound": …,
          "recovered": bool, "degraded": […]}`` — full tick ran
    """
    persona_dir = Path(persona_dir)

    # 1. Cadence gate
    if not tick_is_due(persona_dir, now):
        return {"skipped": True}

    # 2. Recover half-finished outbound drafts (re-gates each; never blind-resend)
    engine_kwargs: dict = {"store": store, "identity": identity, "provider": provider,
                           "persona_dir": persona_dir}
    if gate is not None:
        engine_kwargs["gate"] = gate
    if throttle is not None:
        engine_kwargs["throttle"] = throttle
    engine = SessionEngine(**engine_kwargs)

    # Single-clock: `today` is derived ONCE from `now` and threaded everywhere
    # (recover, _tick_peer, generate_draft, process_outbound).  No callee
    # recomputes its own `today`; _check_day enforces consistency at the send
    # boundary (T8 Part C — confirmed, no behaviour change needed).
    today = now.strftime("%Y-%m-%d")

    def _recovery_send_factory(peer_id: str, session_id: str):
        """Per-draft transmit closure for engine.recover — binds the draft's own
        peer/session so a re-gated 'send' reaches the right relay mailbox (T5/T6
        review: a single no-op send_fn silently dropped + mis-marked recovered
        sends)."""
        return _make_send_fn(
            store=store, identity=identity, relay_client=relay_client,
            peer_id=peer_id, session_id=session_id, now=now, persona_dir=persona_dir,
        )

    # 3. Inbound — ALWAYS (even when disabled — D4)
    inbound_summary = poll_and_ingest(
        store, identity, relay_client,
        persona_dir=persona_dir,
        now=now,
    )

    # Drain any pending rotation notices (fault-isolated).
    try:
        _drain_pending_rotation_notices(store, relay_client, persona_dir, now)
    except Exception:  # noqa: BLE001 -- fault-isolated; drain failure must not crash the tick
        log.warning("kindled tick: drain rotation notices failed", exc_info=True)

    degraded: list[str] = []
    peers_processed = 0
    any_recovered = False

    # 4. Recover + autonomous outbound + start — ONLY if enabled (D1). Recovery
    # re-gates half-finished drafts and may transmit, so it is gated too: when
    # disabled, pending drafts stay deferred (not sent), recovered on a later
    # enabled tick.
    if config.kindled_link_enabled:
        recovered_actions = engine.recover(
            now=now, today=today, send_fn_factory=_recovery_send_factory
        )
        any_recovered = any(a not in ("deferred",) for a in recovered_actions)
        for peer in store.list_paired_peers():
            peer_id = peer["peer_id"]
            cs = peer.get("consent_state", "")
            if cs in ("paused", "revoked", "blocked"):
                continue

            try:
                _tick_peer(
                    store=store,
                    identity=identity,
                    relay_client=relay_client,
                    engine=engine,
                    provider=provider,
                    peer_id=peer_id,
                    now=now,
                    today=today,
                    persona_dir=persona_dir,
                    mem_store=mem_store,
                )
                peers_processed += 1
            except Exception:  # noqa: BLE001 — fault-isolated per-peer
                log.warning("kindled tick: peer %s error", peer_id, exc_info=True)
                degraded.append(peer_id)

    # Recovery indicator (G2): when a half-finished draft was recovered, drop a
    # flag the panel reads (server.py /kindled-link/status). Stage-6 review: the
    # reader existed but nothing wrote it. Fail-soft — a missing flag only hides
    # the banner, never breaks the tick.
    if any_recovered:
        try:
            (persona_dir / "kindled_link").mkdir(parents=True, exist_ok=True)
            (persona_dir / "kindled_link" / "recovered.flag").write_text(
                now.isoformat(), encoding="utf-8")
        except Exception:  # noqa: BLE001 — fail-soft observability flag
            log.warning("kindled tick: could not write recovered.flag", exc_info=True)

    # 5. Persist cadence timestamp
    save_tick_cadence(persona_dir, now)

    return {
        "peers_processed": peers_processed,
        "inbound": inbound_summary,
        "recovered": any_recovered,
        "degraded": degraded,
    }


def _tick_peer(
    *,
    store,
    identity,
    relay_client,
    engine: SessionEngine,
    provider,
    peer_id: str,
    now: datetime,
    today: str,
    persona_dir: Path,
    mem_store=None,
) -> None:
    """Drive one tick cycle for a single paired peer.

    Checks for an active session with a fresh inbound → gated response.
    Falls back to autonomous START if no active session and can_start_session.
    Fires run_relationship_reflection when its cadence is due (provider call,
    gated by config.kindled_link_enabled — already true at this call site).
    """
    active_sess = store.get_active_session(peer_id)

    if active_sess is not None:
        session_id = active_sess["session_id"]
        # Check for fresh inbound (any inbound transcript entry we haven't replied to)
        transcript = store.recent_transcript(peer_id)
        has_fresh_inbound = any(
            row["direction"] == "inbound" for row in transcript
        )

        if has_fresh_inbound:
            transcript_summary = " | ".join(
                row["text"] for row in reversed(transcript)
            )
            send_fn = _make_send_fn(
                store=store, identity=identity, relay_client=relay_client,
                peer_id=peer_id, session_id=session_id,
                now=now, persona_dir=persona_dir,
            )
            # generate_draft reads relationship stage + ambient
            rel_row = store.get_relationship_row(peer_id)
            draft = engine.generate_draft(
                peer_id=peer_id,
                session_id=session_id,
                persona_voice="",
                ambient="",
                peer_stage=rel_row["stage"] if rel_row else "stranger",
                transcript_summary=transcript_summary,
                today=today,
            )
            if draft is not None:
                payload = OutboundPayload(body=draft)
                # Persist the draft as 'pending' BEFORE gating so (a) a crash
                # mid-gate leaves a recoverable row (recover reads 'pending'),
                # and (b) the gate outcome is recorded — a 'hold' row feeds the
                # holds panel (views.holds_status queries 'hold') and the H4
                # gradual-regression signal (_count_recent_holds). Stage-6 review:
                # the live path previously never persisted a draft, leaving
                # recover/holds/H4 structurally empty.
                draft_id = store.save_draft(
                    peer_id=peer_id, session_id=session_id,
                    payload_json=json.dumps({"body": draft}), now=now,
                )
                action = engine.process_outbound(
                    peer_id=peer_id,
                    session_id=session_id,
                    payload=payload,
                    reason="peer-response",
                    now=now,
                    today=today,
                    send_fn=send_fn,
                    transcript_summary=transcript_summary,
                )
                store.set_draft_status(draft_id, action)
        elif _should_open_first_content(store, peer_id, session_id):
            # Initiator-only, once-per-session autonomous opener.
            # Fires when: active session, no inbound, no prior outbound on this
            # session, and this side is the session INITIATOR.  Routes through
            # process_outbound (same privacy gate + pacing + caps as replies).
            send_fn = _make_send_fn(
                store=store, identity=identity, relay_client=relay_client,
                peer_id=peer_id, session_id=session_id,
                now=now, persona_dir=persona_dir,
            )
            rel_row = store.get_relationship_row(peer_id)
            draft = engine.generate_draft(
                peer_id=peer_id,
                session_id=session_id,
                persona_voice="",
                ambient="",
                peer_stage=rel_row["stage"] if rel_row else "stranger",
                transcript_summary="",  # stranger guidance → first-contact opener
                today=today,
            )
            if draft is not None:
                payload = OutboundPayload(body=draft)
                draft_id = store.save_draft(
                    peer_id=peer_id, session_id=session_id,
                    payload_json=json.dumps({"body": draft}), now=now,
                )
                action = engine.process_outbound(
                    peer_id=peer_id,
                    session_id=session_id,
                    payload=payload,
                    reason="autonomous-open",
                    now=now,
                    today=today,
                    send_fn=send_fn,
                    transcript_summary="",
                )
                store.set_draft_status(draft_id, action)
        return

    # No active session — try autonomous start
    if engine.can_start_session(peer_id, now):
        try:
            leg1 = open_session(store, identity, peer_id=peer_id, now=now)
            relay_client.push(leg1)
        except Exception:  # noqa: BLE001 — fault-isolated
            log.warning("kindled tick: open_session failed for %s", peer_id, exc_info=True)

    # Relationship reflection — run when cadence is due (provider call; caller
    # already confirmed config.kindled_link_enabled before entering _tick_peer).
    # #849: a refused slot is not a run, so the cadence is left alone and the
    # reflection stays due for the next tick.
    if reflection_is_due(persona_dir, peer_id, now) and cli_throttle.slot_available():
        try:
            transcript_rows = store.recent_transcript(peer_id)
            transcript_text = " | ".join(row["text"] for row in reversed(transcript_rows))
            hold_count = _count_recent_holds(store, peer_id)
            # session_id for the §14 peer-memory write-back: the most recent
            # transcript row's session, or "" if there is no transcript yet
            # (mem_store write is skipped anyway when memory_summary is empty).
            reflection_session_id = transcript_rows[0]["session_id"] if transcript_rows else ""
            run_relationship_reflection(
                store=store,
                provider=provider,
                peer_id=peer_id,
                transcript=transcript_text,
                now=now,
                today=today,
                regression_signal={"hold_count": hold_count},
                persona_dir=persona_dir,
                mem_store=mem_store,
                persona_name=persona_dir.name,
                session_id=reflection_session_id,
            )
            save_reflection_cadence(persona_dir, peer_id, now)
        except cli_throttle.ThrottleDeferred as exc:  # lost the slot after the check above
            log.info("kindled tick: reflection refused for %s, still due: %s", peer_id, exc)
        except Exception:  # noqa: BLE001 — fault-isolated; reflection is best-effort
            log.warning("kindled tick: reflection failed for %s", peer_id, exc_info=True)


def _should_open_first_content(store, peer_id: str, session_id: str) -> bool:
    """Return True iff this side is the INITIATOR and the opener has not yet
    been *sent* on this session.

    Idempotency gate: keys on a 'send'-status draft (meaning the message
    actually left), NOT on "any draft row".  A 'hold' or 'pending' draft means
    the privacy gate blocked the attempt → the opener has NOT been sent yet →
    this side should retry on the next tick.

    Why not "any draft row"? save_draft writes BEFORE process_outbound, so a
    gate HOLD leaves a terminal 'hold' row with no 'send' counterpart.
    engine.recover() only retries 'pending' rows (not 'hold'), so the old
    predicate permanently wedged the opener: hold draft exists → already_opened
    → never retried.  Since PrivacyGate fails-closed-to-hold (provider error,
    cap, conservative first-contact verdict), this was the COMMON case.

    Bounded retry is safe: each re-attempt goes through generate_draft
    (provider cap) + process_outbound (daily send cap + pacing cooldown), so
    retries cannot spam.  A new session_id always starts fresh (correct: each
    session gets exactly one opener attempt once sent).
    """
    sk = store.get_session_key(peer_id, session_id)
    if sk is None or sk["my_role"] != ROLE_INITIATOR:
        return False
    already_sent = store._conn.execute(
        "SELECT 1 FROM outbound_drafts"
        " WHERE peer_id = ? AND session_id = ? AND status = 'send' LIMIT 1",
        (peer_id, session_id),
    ).fetchone() is not None
    return not already_sent


def _count_recent_holds(store, peer_id: str) -> int:
    """Count 'hold'-status outbound drafts for a peer (fail-soft → 0).

    Delegates to store.count_holds_for_peer (the query lives in the store, not
    reached into via store._conn)."""
    try:
        return store.count_holds_for_peer(peer_id)
    except Exception:  # noqa: BLE001 — fail-soft; 0 means no regression pressure
        return 0


def _make_send_fn(*, store, identity, relay_client, peer_id, session_id, now, persona_dir):
    """Return a send_fn(OutboundPayload) closure bound to this peer/session."""
    def send_fn(payload: OutboundPayload) -> None:
        send_message(
            store, identity, relay_client,
            peer_id=peer_id,
            session_id=session_id,
            payload={"text": payload.body},
            now=now,
            persona_dir=persona_dir,
        )
    return send_fn
