"""Research — autonomous exploration of developed interests.

See docs/source-spec/2026-07-13-research-engine-redesign-design.md (the 2026-04-24 week-4 design it replaced was never
committed, #797).
This module ships the types + engine scaffold. run_tick body lands in Task 3.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from brain import dev_constants, prompt_strings
from brain.bridge.model_tier import TIER_BACKGROUND_CLASSIFIER, build_tier_provider
from brain.bridge.provider import LLMProvider
from brain.chat.voice import read_own_voice
from brain.dev_constants import MONOLOGUE_UNRETRIEVED_TYPES
from brain.engines._interests import (
    Interest,
    InterestSet,
    close_interest,
    interests_lock,
    keyword_in_words,
    spawn_interest,
    text_words,
)
from brain.engines.heartbeat import HeartbeatConfig
from brain.engines.research_notes import append_session_notes, read_notes_tail
from brain.engines.research_session import extract_felt_lines, parse_session_output
from brain.health.entries import Items, Parts
from brain.health.json_io import DryRunReads, Recovery, dry_kwargs, read_json_result, write_json
from brain.health.parse_failures import record_parse_failure
from brain.memory.store import Memory, MemoryStore
from brain.search.base import WebSearcher
from brain.utils.emotion import format_emotion_summary
from brain.utils.file_lock import file_lock
from brain.utils.llm_output import extract_json_object
from brain.utils.memory import days_since_human
from brain.utils.spline import monotone_spline
from brain.utils.time import iso_utc, parse_iso_utc

logger = logging.getLogger(__name__)

# What a dry run says when it skipped the first-tick seeding of interests (a model call that writes interests.json).
_SEEDING_SKIPPED_NOTE = "No interests are defined yet. A real run would first create some from voice.md. A dry run does not, so none are shown."

# Rows read per keyword, newest first, before the whole-word filter in `_memory_context` keeps three.
_KEYWORD_SEARCH_LIMIT = 200

# Stamped onto every research memory's metadata as "schema_version".
# 1 (implicit — the key is ABSENT) = the pre-redesign engine, whose "memory" was
# a whole self-contained vignette written per fire.
# 2 = the redesigned engine: the bulk lives in <persona_dir>/research/<id>.md and
# the memory is a short first-person reaction to a session.
# Bump on any change to the metadata shape or to what `content` means.
RESEARCH_SCHEMA_VERSION = 2

# Text externalized to prompt_strings.toml [engines.research] (issue #129 stage 1).
_TOPIC_OVERLAP_SYSTEM = prompt_strings.register("engines.research.topic_overlap_system")

# Text externalized to prompt_strings.toml [engines.research] (issue #129 stage 1).
_SELECT_SYSTEM = prompt_strings.register("engines.research.select_system")

# Text externalized to prompt_strings.toml [engines.research] (issue #129 stage 2c).
_TOPIC_OVERLAP_PROMPT_SEGMENTS = prompt_strings.register_segments(
    "engines.research.topic_overlap_prompt_segments"
)
_RENDER_SYSTEM_PROMPT_SEGMENTS = prompt_strings.register_segments(
    "engines.research.render_system_prompt_segments"
)
_RENDER_SYSTEM_PROMPT_SEGMENTS_LIVE = prompt_strings.register_segments(
    "engines.research.render_system_prompt_segments_live"
)


def opposing_threshold(opp: float) -> float:
    """The value a high opening feeling must be strictly above for the research gate, given `opp`.

    `opp` is the highest plain value (0-10) among the opposing feelings in the read (0 when none is present). The answer is
    the monotone cubic curve through `dev_constants.RESEARCH_GATE_OPPOSING_CURVE`, built at call time (seven points cost
    almost nothing). `feeling_half_passes` is its one caller outside tests.
    """
    return monotone_spline(dev_constants.RESEARCH_GATE_OPPOSING_CURVE)(opp)


def feeling_half_passes(values: Mapping[str, float], feels_high: Callable[[str], bool]) -> bool:
    """The research gate's feeling half: does an opening feeling in the read pass?

    `values` is the read as plain values (name -> 0-10); `feels_high(name)` is the caller's "high" test. opp is the highest
    value among `dev_constants.RESEARCH_GATE_OPPOSING_FEELINGS` present in `values` (a missing one counts as 0). The half
    passes when some name that is not opposing has a value strictly above `opposing_threshold(opp)` and `feels_high(name)`.
    The value test runs first, so `feels_high` is only asked about names that are above the threshold; the answer is the
    same in either order. `ResearchEngine.run_tick` and the research row of `scripts/measure_feels_high_thresholds.py` both
    call this one function; neither keeps its own copy of the loop.
    """
    opposing = dev_constants.RESEARCH_GATE_OPPOSING_FEELINGS
    threshold = opposing_threshold(max((values.get(n, 0.0) for n in opposing), default=0.0))
    return any(name not in opposing and value > threshold and feels_high(name) for name, value in values.items())


def _compute_topic_overlap_via_haiku(
    *,
    thread_topic: str,
    thread_summary: str,
    recent_conversation_excerpt: str,
    provider,
    user_name: str,
    persona_dir: Path | None = None,
) -> float:
    """Score how relevant a matured research thread is to recent conversation."""
    system = _TOPIC_OVERLAP_SYSTEM.format(user_name=user_name)
    seg = _TOPIC_OVERLAP_PROMPT_SEGMENTS
    prompt = (
        seg[0] + thread_topic + seg[1] + thread_summary + seg[2]
        + recent_conversation_excerpt + seg[3]
    )

    try:
        raw = provider.generate(prompt, system=system)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        logger.warning("topic_overlap haiku call failed (%s); returning 0.0", exc)
        return 0.0
    try:
        score = float(json.loads(extract_json_object(raw))["score"])
    except (ValueError, KeyError, TypeError) as exc:
        record_parse_failure(persona_dir, site="research_topic_overlap", raw=raw, error=str(exc))
        return 0.0
    return max(0.0, min(1.0, score))


# ---------- Types ----------


@dataclass(frozen=True)
class ResearchFire:
    """Record of one research firing."""

    interest_id: str
    topic: str
    fired_at: datetime  # tz-aware UTC
    trigger: str  # "manual" | "emotion_high" | "days_since_human"
    web_used: bool
    web_result_count: int
    output_memory_id: str | None  # None in dry-run
    extra: tuple[tuple[str, object], ...] = ()  # members this app does not know, written back as read (#838 3.13)

    def to_dict(self) -> dict:
        return {
            **dict(self.extra),
            "interest_id": self.interest_id,
            "topic": self.topic,
            "fired_at": iso_utc(self.fired_at),
            "trigger": self.trigger,
            "web_used": self.web_used,
            "web_result_count": self.web_result_count,
            "output_memory_id": self.output_memory_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> ResearchFire:
        return cls(
            interest_id=str(data["interest_id"]),
            topic=str(data["topic"]),
            fired_at=parse_iso_utc(data["fired_at"]),
            trigger=str(data["trigger"]),
            web_used=bool(data["web_used"]),
            web_result_count=int(data["web_result_count"]),
            output_memory_id=data.get("output_memory_id"),
            extra=tuple((k, v) for k, v in data.items() if k not in _FIRE_KEYS),
        )


_FIRE_KEYS = ("interest_id", "topic", "fired_at", "trigger", "web_used", "web_result_count", "output_memory_id")
# The entries of research_log.json (#838 3.13, 3.16): each fire, named by interest and time.
_FIRE_ENTRIES = Parts({"fires": Items(ResearchFire.from_dict, name=lambda raw: (raw["interest_id"], raw["fired_at"]))})


@dataclass(frozen=True)
class ResearchResult:
    """Outcome of a single research evaluation."""

    fired: ResearchFire | None
    would_fire: str | None  # dry-run only — topic that would fire
    reason: str | None
    # "not_due"|"no_eligible_interest"|"no_interests_defined"|"research_raised"
    # |"reflex_won_tie"|"deferred_chat_active"|"declined" (LLM select explicitly passed)
    dry_run: bool
    evaluated_at: datetime  # tz-aware UTC


# ---------- Engine ----------


@dataclass
class ResearchEngine:
    """Autonomous exploration of developed interests."""

    store: MemoryStore
    provider: LLMProvider
    searcher: WebSearcher
    persona_name: str
    persona_system_prompt: str
    interests_path: Path
    research_log_path: Path
    default_interests_path: Path

    pull_threshold: float = 6.0
    cooldown_hours: float = 24.0
    # The persona's `research_days_since_human_min` (HeartbeatConfig): its callers pass it; the default is the config's own.
    research_days_since_human_min: float = HeartbeatConfig.research_days_since_human_min

    def run_tick(
        self,
        *,
        trigger: str = "manual",
        dry_run: bool = False,
        emotion_state_override=None,
        days_since_human_override: float | None = None,
        dry_reads: DryRunReads | None = None,
    ) -> ResearchResult:
        """Evaluate triggers, select an interest, fire (or report would_fire).

        The brain owns topic selection — there is no force-research-this-topic
        bypass. Per principle audit 2026-04-25: the user can't tell the brain
        what to research; the brain decides from its own developed pull.

        A dry run reads without repairing (#838 S99): ``dry_reads`` is the command's collector (a dry run called without one makes
        its own). It also does not seed interests from voice.md (a model call that writes ``interests.json``; B11 Q3): the
        collector carries a note that says so.
        """
        now = datetime.now(UTC)
        reads = DryRunReads.of(dry_run, dry_reads, self.interests_path.parent)

        interests = InterestSet.load(
            self.interests_path,
            default_path=self.default_interests_path,
            persona_dir=self.interests_path.parent,
            **dry_kwargs(reads),
        )
        # An early check only: a log that can't be read stops the tick here, before the model call (and a dry run reports a
        # damaged one). The append below reads it again under its lock (#604). Cooldown logic is driven by
        # Interest.last_researched_at, not this log — the log is audit-trail only.
        ResearchLog.load(self.research_log_path, persona_dir=self.research_log_path.parent, **dry_kwargs(reads))

        if not interests.interests:
            if dry_run:
                if reads is not None and (self.interests_path.parent / "voice.md").exists():
                    reads.note(_SEEDING_SKIPPED_NOTE)
            elif self._seed_interests_from_voice():
                interests = InterestSet.load(
                    self.interests_path, default_path=self.default_interests_path, persona_dir=self.interests_path.parent
                )
        if not interests.interests:
            return ResearchResult(
                fired=None,
                would_fire=None,
                reason="no_interests_defined",
                dry_run=dry_run,
                evaluated_at=now,
            )

        # Gate: need a trigger signal (days-since-human, or the feeling half below).
        days_since = (
            days_since_human_override
            if days_since_human_override is not None
            else days_since_human(now, persona_dir=self.interests_path.parent, read_only=dry_run)
        )
        emo_state = emotion_state_override
        from brain.emotion import engine

        live_engine = engine.engine_for(self.interests_path.parent)
        # `live` selects Hana's research writer branch (the prompt segments, the felt-line extraction and the stored
        # research memory below; her B1 PR #686). It is not read for the emotion state, which always comes from the engine.
        live = live_engine.is_live()
        if emo_state is None:
            from brain.emotion.state import EmotionalState

            # Readers show absent while a recovery rebuild is pending. Accepted edge: while a recovery rebuild is
            # pending or retrying, read() returns nothing and the research gate sees no high feeling.
            # Built through the constructor, not `.set` (which drops zeros and raises on unknown names).
            emo_state = EmotionalState(emotions=engine.short_values(live_engine.read()))

        # The feeling half: an opening feeling (any name in the read that is not in RESEARCH_GATE_OPPOSING_FEELINGS) opens it when
        # the engine calls it high (`live_engine.feels_high`) and its plain value is strictly above the opposing-feelings
        # threshold; opposing feelings never open it. The rule is `feeling_half_passes`, shared with the measuring script.
        emotion_gate = feeling_half_passes(emo_state.emotions, live_engine.feels_high)

        gate_ok = days_since >= self.research_days_since_human_min or emotion_gate
        if not gate_ok:
            return ResearchResult(
                fired=None,
                would_fire=None,
                reason="not_due",
                dry_run=dry_run,
                evaluated_at=now,
            )

        # Select eligible interest — brain picks the highest-pull eligible one.
        eligible = interests.list_eligible(
            pull_threshold=self.pull_threshold,
            cooldown_hours=self.cooldown_hours,
            now=now,
        )
        winner = eligible[0] if eligible else None

        if winner is None:
            return ResearchResult(
                fired=None,
                would_fire=None,
                reason="no_eligible_interest",
                dry_run=dry_run,
                evaluated_at=now,
            )

        if dry_run:
            return ResearchResult(
                fired=None,
                would_fire=winner.topic,
                reason=None,
                dry_run=True,
                evaluated_at=now,
            )

        # Yield to active chat BEFORE any expensive I/O (web fetch + LLM).
        # A deferred tick does no work — no fetch, no LLM — and last_researched_at
        # is intentionally NOT updated so the same interest remains eligible on
        # the next cadence tick once chat is idle.
        from brain.bridge import (
            cli_throttle,  # local import: avoids a circular dependency on brain.bridge
        )

        with cli_throttle.background_slot() as slot:
            if not slot:
                return ResearchResult(
                    fired=None,
                    would_fire=None,
                    reason="deferred_chat_active",
                    dry_run=dry_run,
                    evaluated_at=now,
                )

            winner, why = self._select_interest(eligible, emo_state)
            if winner is None:
                return ResearchResult(
                    fired=None,
                    would_fire=None,
                    reason="declined",
                    dry_run=dry_run,
                    evaluated_at=now,
                )

            # Memory sweep: keyword-matched seed memories
            memory_context, context_ids = self._memory_context(winner)
            notes_tail = read_notes_tail(self.interests_path.parent, winner.id)

            # Web search (conditional on scope)
            web_results: list = []
            if winner.scope != "internal":
                try:
                    web_results = self.searcher.search(
                        query=f"{winner.topic} {' '.join(winner.related_keywords[:3])}",
                        limit=5,
                    )
                except Exception as exc:
                    logger.warning("searcher raised for %r: %s", winner.topic, exc)
                    web_results = []

            web_used = len(web_results) > 0

            prompt = self._render_prompt(
                winner, why, notes_tail, memory_context, web_results, emo_state, live=live
            )
            raw = self.provider.generate(prompt, system=self._render_system_prompt(live=live))
            felt: dict[str, float] | None = None
            rating: float | None = None
            reply = raw
            if live:
                reply, felt, rating = extract_felt_lines(raw)
                if felt is None or rating is None:
                    # A missing or broken felt line never fails the fire: the memory is still written.
                    record_parse_failure(
                        self.interests_path.parent,
                        site="research_felt",
                        raw=raw,
                        error="no readable "
                        + " or ".join(
                            name
                            for name, value in (("EMOTIONS", felt), ("ENGAGEMENT", rating))
                            if value is None
                        )
                        + " line at the end of the reply",
                    )
            session = parse_session_output(reply)

            # A reply with no memory or no verdict, with notes or without (#604), is a layout the parser did not read (the
            # prompt asks for all three every time): the memory, the close and the spawned topics of the fire are lost
            # without a trace unless it is recorded (#591). The fire itself carries on unchanged.
            if session.missing:
                record_parse_failure(
                    self.interests_path.parent,
                    site="research_session",
                    raw=raw,
                    error=(
                        "no NOTES marker, reply kept as notes"
                        if session.degraded and session.notes
                        else "no readable " + " or ".join(session.missing) + " section in the reply"
                    ),
                )

            if session.notes:
                try:
                    append_session_notes(
                        self.interests_path.parent, winner.id, session.notes, now=now
                    )
                except OSError as exc:
                    logger.warning("notes append failed for %r: %s", winner.id, exc)

            # Persist memory — only when the session actually produced one.
            # The degraded (no-markers) path still counts as a fire (notes may
            # have been captured above) but leaves output_memory_id None, and
            # is recorded as a parse failure above.
            # Fail-soft per spec §5.3: a create failure (SQLite lock past
            # busy_timeout, disk full, ...) must not abort the tick — the
            # cooldown burn + log append below still need to run, or the same
            # interest stays eligible and re-fires (a duplicate) next tick.
            mem_id = None
            if session.memory:
                try:
                    mem = build_research_memory(
                        content=session.memory,
                        interest_id=winner.id,
                        interest_topic=winner.topic,
                        scope=winner.scope,
                        web_urls=[r.url for r in web_results[:5]],
                        web_result_count=len(web_results),
                        web_used=web_used,
                        trigger=trigger,
                        provider_name=self.provider.name(),
                        searcher_name=self.searcher.name() if web_used else None,
                        emotions=felt or {},
                        engagement_rating=rating,
                    )
                    from brain.memory.pending import route_write

                    route_write(self.store, mem, source="research")
                    mem_id = mem.id
                except Exception as exc:
                    logger.warning("research memory create failed for %r: %s", winner.id, exc)

            # Update interest — status flips to dormant on 'close'; 'spawn'
            # keeps this thread going while seeding tangents below.
            # Applied to a fresh read under the lock: the model call above can take a while, and pass 2's spawn or the
            # heartbeat's bump may have saved the interests meanwhile (the winner's own pull_score included).
            with interests_lock(self.interests_path):
                interests = InterestSet.load(
                    self.interests_path, default_path=self.default_interests_path, persona_dir=self.interests_path.parent
                )
                current = next((i for i in interests.interests if i.id == winner.id), None)
                if current is not None:
                    if session.verdict == "close":
                        current = close_interest(current, pull_threshold=self.pull_threshold)
                    interests = interests.upsert(dataclasses.replace(current, last_researched_at=now))
                for topic in session.spawn_topics:
                    interests, _ = spawn_interest(
                        interests,
                        topic=topic,
                        keywords=(),
                        why=f"tangent from {winner.topic}",
                        origin="side_quest",
                        now=now,
                        pull_threshold=self.pull_threshold,
                    )
                interests.save(self.interests_path, persona_dir=self.interests_path.parent)

            # Append log
            fire = ResearchFire(
                interest_id=winner.id,
                topic=winner.topic,
                fired_at=now,
                trigger=trigger,
                web_used=web_used,
                web_result_count=len(web_results),
                output_memory_id=mem_id,
            )
            # On a fresh read under the log's lock, as for the interests above: the recovery job (which links old fires
            # under the same lock) or another process's tick may have saved the log during the model call (#604).
            with file_lock(self.research_log_path):
                log = ResearchLog.load(self.research_log_path, persona_dir=self.research_log_path.parent)
                log.appended(fire).save(self.research_log_path, persona_dir=self.research_log_path.parent)

            # The session ran, so the memories in its prompt were in front of her: one recall each (#587). After the
            # writes above and fail-soft, so a store error here can't cost the fire it follows.
            try:
                for mid in context_ids:
                    self.store.get(mid)
            except Exception as exc:  # noqa: BLE001
                logger.warning("research recall tick failed for %r: %s", winner.id, exc)

            # D-reflection Task 18: emit research_completion initiate candidate (gated).
            # Best-effort: gate/emit failure does NOT prevent the research fire.
            # Only meaningful when a memory actually exists to link/summarise.
            if mem_id is not None:
                user_name = "you"
                try:
                    from brain.persona_config import PersonaConfig

                    cfg = PersonaConfig.load(
                        self.interests_path.parent / "persona_config.json", persona_dir=self.interests_path.parent
                    )
                    user_name = cfg.user_name or user_name
                except Exception:
                    user_name = "you"

                _emit_research_candidate(
                    persona_dir=self.interests_path.parent,
                    interest=winner,
                    mem_id=mem_id,
                    summary_excerpt=session.memory[:1000],
                    provider=build_tier_provider(
                        self.interests_path.parent, TIER_BACKGROUND_CLASSIFIER
                    ),
                    user_name=user_name,
                    now=now,
                )

            return ResearchResult(
                fired=fire,
                would_fire=None,
                reason=None,
                dry_run=False,
                evaluated_at=now,
            )

    # ---- private helpers ----

    def _select_interest(
        self, eligible: list[Interest], emo_state
    ) -> tuple[Interest | None, str]:
        """LLM chooses among eligible (may decline). Fail-soft -> mechanical winner.

        Returns (winner_or_None, why). Explicit ``{"choice": null}`` is a real
        decline (None, why) — no fallback. ANY parse/call failure instead falls
        back to the mechanical highest-pull winner with an empty why.
        """
        top = eligible[:5]
        lines = []
        for i in top:
            tail = read_notes_tail(self.interests_path.parent, i.id, max_chars=600)
            mems = self._build_memory_context(i)
            lines.append(
                f"id: {i.id}\ntopic: {i.topic}\nnotes so far:\n{tail or '(none yet)'}\n"
                f"related memories:\n{mems[:400]}\n"
            )
        emo = format_emotion_summary(emo_state.emotions) or "(neutral)"
        prompt = (
            "=== Your open interests ===\n" + "\n---\n".join(lines)
            + f"\n\n=== How you feel right now ===\n{emo}\n\n"
            + 'Return: {"choice": "<id>" | null, "why": "<one sentence>"}'
        )
        try:
            raw = self.provider.generate(
                prompt, system=_SELECT_SYSTEM.format(persona_name=self.persona_name)
            )
        except (ValueError, KeyError, TypeError, OSError) as exc:
            logger.warning("research select failed (%s); mechanical fallback", exc)
            return eligible[0], ""
        try:
            data = json.loads(extract_json_object(raw), strict=False)
            why = str(data.get("why", "")).strip()[:280]
            choice = data.get("choice")
            if choice is None:
                return None, why
            for i in top:
                if i.id == str(choice):
                    return i, why
            return top[0], ""  # unknown id -> mechanical fallback
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            record_parse_failure(
                self.interests_path.parent, site="research_select", raw=raw, error=str(exc)
            )
            return eligible[0], ""

    def _seed_interests_from_voice(self) -> bool:
        """Bootstrap starter interests from voice.md when interests.json is empty.

        Reads voice.md (capped at 2000 chars), optionally includes up to 10 recent
        conversation memories, calls the provider to extract 5 topic strings as a
        JSON array, writes them as Interest records to interests_path.

        Returns True if at least one interest was written, False on any failure
        (missing file, LLM error, parse error).  Never raises.
        """
        from brain.utils.memory import list_conversation_memories

        voice_text = read_own_voice(self.interests_path.parent).strip()
        if not voice_text:
            return False

        # Gather recent conversation memories (fail-soft).
        convo_section = ""
        try:
            recent = list_conversation_memories(self.store, active_only=True, limit=10)
            if recent:
                lines = "\n".join(f"- {m.content[:140]}" for m in recent)
                convo_section = f"\n\nRecent conversations with the user:\n{lines}"
        except Exception:  # noqa: BLE001
            convo_section = ""

        prompt = (
            "Based on this companion's personality and voice, AND what has actually "
            "come up in conversation, suggest 5 specific topics they would genuinely "
            "find fascinating to research. Prefer topics grounded in the conversations "
            "when any exist. Return ONLY a JSON array of 5 short topic strings "
            "(2-5 words each), no explanation."
            f"\n\n{voice_text[:2000]}{convo_section}"
        )
        try:
            raw = self.provider.generate(prompt, system=None)
            # Harden JSON parsing: find first [ and last ], parse that slice
            start, end = raw.find("["), raw.rfind("]")
            if start == -1 or end <= start:
                return False
            topics = json.loads(raw[start : end + 1], strict=False)
            if not isinstance(topics, list):
                return False
            str_topics = [str(t).strip() for t in topics if str(t).strip()]
            if not str_topics:
                return False
            now = datetime.now(UTC)
            new_interests = [
                Interest(
                    id=f"boot-{abs(hash(t)):016x}",
                    topic=t,
                    pull_score=6.0,
                    scope="either",
                    related_keywords=(),
                    notes="bootstrapped from voice template",
                    first_seen=now,
                    last_fed=now,
                    last_researched_at=None,
                    feed_count=0,
                    source_types=("bootstrap",),
                )
                for t in str_topics
            ]
            # The model call is over: seed only if the list is still empty (pass 2's spawn may have added one meanwhile).
            with interests_lock(self.interests_path):
                current = InterestSet.load(
                    self.interests_path, default_path=self.default_interests_path, persona_dir=self.interests_path.parent
                )
                if current.interests:
                    return False
                dataclasses.replace(current, interests=tuple(new_interests)).save(
                    self.interests_path, persona_dir=self.interests_path.parent
                )
            logger.info(
                "research bootstrap: seeded %d interests from voice.md", len(new_interests)
            )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("research bootstrap: failed: %s", exc)
            return False

    def _build_memory_context(self, interest: Interest) -> str:
        """The formatted memory sweep for ``interest``; counts nothing as a recall (#587)."""
        return self._memory_context(interest)[0]

    def _memory_context(self, interest: Interest) -> tuple[str, list[str]]:
        """Keyword-seeded memory sweep. Returns the formatted string and the ids it holds.

        Uses direct text search rather than Hebbian spreading activation
        because the engine doesn't hold a HebbianMatrix. This gives a
        thematic slice through related memories — sufficient for Phase 1.

        Reads nothing as a recall (#587): the searches and the selection prompt
        put nothing in front of the kindled. The fire ticks the returned ids
        once its research session has run.
        """
        if not interest.related_keywords:
            mems = self.store.search_text(
                interest.topic, active_only=True, limit=5, bump=False, exclude_types=MONOLOGUE_UNRETRIEVED_TYPES
            )
        else:
            seed_ids: set[str] = set()
            for kw in interest.related_keywords[:5]:
                # The store's search is a substring one: "art" also finds "party". Keep the newest three that mention the
                # keyword by the heartbeat bump's rule (#887 review), out of enough rows that others don't crowd them out.
                hits = self.store.search_text(
                    kw, active_only=True, limit=_KEYWORD_SEARCH_LIMIT, bump=False, exclude_types=MONOLOGUE_UNRETRIEVED_TYPES
                )
                mentions = [m.id for m in hits if keyword_in_words(kw, text_words(m.content))]
                seed_ids.update(mentions[:3])
            mems = []
            for sid in list(seed_ids)[:20]:
                mem = self.store.get(sid, bump=False)
                if mem is not None:
                    mems.append(mem)
        mems = mems[:20]
        text = "\n".join(f"- {m.content[:140]}" for m in mems) or "(no prior memories on this topic)"
        return text, [m.id for m in mems]

    def _render_system_prompt(self, *, live: bool = False) -> str:
        seg = _RENDER_SYSTEM_PROMPT_SEGMENTS_LIVE if live else _RENDER_SYSTEM_PROMPT_SEGMENTS
        return seg[0] + self.persona_name + seg[1] + self.persona_name + seg[2]

    def _render_prompt(
        self,
        interest: Interest,
        why: str,
        notes_tail: str,
        memory_context: str,
        web_results: list,
        emo_state,
        *,
        live: bool = False,
    ) -> str:
        emo_summary = format_emotion_summary(emo_state.emotions) or "(neutral)"
        web_section = ""
        if web_results:
            excerpts = "\n".join(
                f"- {r.title}\n  {r.snippet}\n  [{r.url}]" for r in web_results[:5]
            )
            web_section = f"\nFresh findings from the web today:\n{excerpts}\n"
        why_line = f"Why today: {why}\n" if why else ""
        # The last line has to agree with the system prompt, or the two instructions contradict each other.
        last_line = (
            "Write NOTES / MEMORY / VERDICT, then EMOTIONS and ENGAGEMENT, now."
            if live
            else "Write NOTES / MEMORY / VERDICT now."
        )
        return (
            f"Topic: {interest.topic}\n"
            f"{why_line}"
            f"Keywords: {', '.join(interest.related_keywords)}\n"
            f"Your current emotional state:\n{emo_summary}\n\n"
            f"Your notes so far:\n{notes_tail or '(first session on this topic)'}\n\n"
            f"What your own memories say:\n{memory_context}\n"
            f"{web_section}\n"
            f"{last_line}"
        )


# ---------- Module-level helpers ----------


def build_research_memory(
    *,
    content: str,
    interest_id: str,
    interest_topic: str,
    scope: str,
    web_urls: list[str],
    web_result_count: int,
    web_used: bool,
    trigger: str,
    provider_name: str | None,
    searcher_name: str | None,
    emotions: dict[str, float] | None = None,
    engagement_rating: float | None = None,
) -> Memory:
    """Factory helper — Memory.create_new with research-specific metadata shape.

    Shared by the live fire and by the recovery of fires whose reply was not split (brain/engines/research_recovery.py),
    so both build the same fields.
    """
    metadata = {
        "schema_version": RESEARCH_SCHEMA_VERSION,
        "interest_id": interest_id,
        "interest_topic": interest_topic,
        "scope": scope,
        "web_used": web_used,
        "web_result_count": web_result_count,
        "web_urls": web_urls,
        "triggered_by": trigger,
        "provider": provider_name,
        "searcher": searcher_name,
    }
    if engagement_rating is not None:
        metadata["engagement_rating"] = engagement_rating
    return Memory.create_new(
        content=content,
        memory_type="research",
        domain="us",
        emotions=dict(emotions or {}),
        # P3 retention rework, Change 1: research is durable knowledge the
        # companion deliberately sought, not the ~0.0 the emotions={} default
        # would otherwise produce.
        importance=5.0,
        metadata=metadata,
    )


def _emit_research_candidate(
    *,
    persona_dir: Path,
    interest: Interest,
    mem_id: str,
    summary_excerpt: str,
    provider: LLMProvider,
    user_name: str,
    now: datetime,
) -> None:
    """Gate-check and emit a research_completion initiate candidate.

    Builds a minimal Protocol-satisfying adapter from the research fire data.
    Best-effort: any exception is logged at WARNING; the research fire
    already succeeded before this is called.

    Field mapping for ResearchThreadLike:
    - thread_id                = mem_id (the output memory id — unique per fire)
    - topic                    = interest.topic
    - maturity_score           = interest.pull_score / 10.0 (pull 6-10 → 0.6-1.0)
    - summary_excerpt          = first 1000 chars of generated research memory
    - linked_memory_ids        = [mem_id] (the output memory just written)
    - completed_at             = now
    - previously_linked_to_audit  = checked against existing research_completion candidates

    topic_overlap_score is computed via Haiku against the recent conversation
    excerpt before the research-completion gates run.
    """
    try:
        from brain.initiate.ambient import build_recent_conversation_excerpt
        from brain.initiate.emit import read_candidates
        from brain.initiate.new_sources import (
            check_shared_meta_gates,
            emit_research_completion_candidate,
            gate_research_completion,
            load_gate_thresholds,
            write_gate_rejection,
        )

        # Determine previously_linked_to_audit: True if a research_completion
        # candidate with the same source_id (mem_id) already exists in the queue.
        existing = read_candidates(persona_dir)
        prev_linked = any(
            c.source == "research_completion" and c.source_id == mem_id for c in existing
        )

        # Build a minimal Protocol-conformant adapter (inline dataclass).
        @dataclass
        class _ResearchThreadAdapter:
            thread_id: str
            topic: str
            maturity_score: float
            summary_excerpt: str
            linked_memory_ids: list[str]
            completed_at: datetime
            previously_linked_to_audit: bool

        thread = _ResearchThreadAdapter(
            thread_id=mem_id,
            topic=interest.topic,
            maturity_score=min(interest.pull_score / 10.0, 1.0),
            summary_excerpt=summary_excerpt,
            linked_memory_ids=[mem_id],
            completed_at=now,
            previously_linked_to_audit=prev_linked,
        )

        thresholds = load_gate_thresholds(persona_dir)

        preflight_ok, preflight_reason = gate_research_completion(
            persona_dir,
            thread=thread,
            now=now,
            topic_overlap_score=thresholds.research_topic_overlap_min,
            thresholds=thresholds,
        )
        if not preflight_ok:
            write_gate_rejection(
                persona_dir,
                ts=now,
                source="research_completion",
                source_id=mem_id,
                gate_name=preflight_reason or "unknown",
                threshold_value=0.0,
                observed_value=0.0,
            )
            return

        recent_excerpt = build_recent_conversation_excerpt(
            persona_dir,
            hours=48,
            max_chars=2000,
        )
        topic_overlap_score = _compute_topic_overlap_via_haiku(
            thread_topic=thread.topic,
            thread_summary=thread.summary_excerpt,
            recent_conversation_excerpt=recent_excerpt,
            provider=provider,
            user_name=user_name,
            persona_dir=persona_dir,
        )

        gate_ok, gate_reason = gate_research_completion(
            persona_dir,
            thread=thread,
            now=now,
            topic_overlap_score=topic_overlap_score,
            thresholds=thresholds,
        )
        if not gate_ok:
            write_gate_rejection(
                persona_dir,
                ts=now,
                source="research_completion",
                source_id=mem_id,
                gate_name=gate_reason or "unknown",
                threshold_value=0.0,
                observed_value=0.0,
            )
            return

        meta_ok, meta_reason = check_shared_meta_gates(
            persona_dir,
            source="research_completion",
            now=now,
            is_rest_state=False,
            thresholds=thresholds,
        )
        if not meta_ok:
            write_gate_rejection(
                persona_dir,
                ts=now,
                source="research_completion",
                source_id=mem_id,
                gate_name=meta_reason or "unknown",
                threshold_value=0.0,
                observed_value=0.0,
            )
            return

        emit_research_completion_candidate(
            persona_dir,
            thread=thread,
            topic_overlap_score=topic_overlap_score,
            now=now,
        )

    except Exception as exc:  # noqa: BLE001
        logger.warning("research fire: initiate candidate emit failed: %s", exc)


# ---------- Research log ----------


@dataclass(frozen=True)
class ResearchLog:
    """Fire-history log for one persona.

    Stored as a single JSON object ``{"version": 1, "fires": [...]}`` —
    atomic-rewrite, not append-only JSONL.  Corruption recovery delegates
    to ``read_json_result`` (HEAL) + ``.bak`` rotation; ``write_json`` keeps up
    to three rolling backups for the adaptive-treatment layer.
    """

    fires: tuple[ResearchFire, ...] = ()
    extra: tuple[tuple[str, object], ...] = ()  # the file's members this app does not know, written back as read

    @classmethod
    def load(cls, path: Path, *, dry_reads: DryRunReads | None = None, persona_dir: Path | None = None) -> ResearchLog:
        """Load the log; a damaged one is repaired fire by fire, log WARNING. With ``dry_reads`` (a ``--dry-run`` command's collector)
        nothing is written or healed: a damaged file is read from its backups and recorded in the collector."""
        def _default_factory() -> dict:
            return {"version": 1, "fires": []}

        _res = read_json_result(
            path,
            default=_default_factory,
            recover=Recovery.HEAL,
            entries=_FIRE_ENTRIES,
            dry_reads=dry_reads,
            persona_dir=persona_dir,
        )
        data, anomaly = _res.data, _res.anomaly
        if anomaly is not None:
            logger.warning(
                "ResearchLog anomaly detected: %s action=%s file=%s",
                anomaly.kind,
                anomaly.action,
                anomaly.file,
            )
        fires = tuple(ResearchFire.from_dict(f) for f in data["fires"])
        return cls(fires=fires, extra=tuple((k, v) for k, v in data.items() if k not in ("version", "fires")))

    def save(self, path: Path, *, persona_dir: Path | None = None) -> None:
        """Atomic save via .bak rotation (write_json)."""
        from brain.health.adaptive import compute_treatment
        payload = {**dict(self.extra), "version": 1, "fires": [f.to_dict() for f in self.fires]}
        treatment = compute_treatment(path.parent, path.name)
        write_json(path, payload, backups=treatment.backup_count, persona_dir=persona_dir)

    def appended(self, fire: ResearchFire) -> ResearchLog:
        return dataclasses.replace(self, fires=self.fires + (fire,))
